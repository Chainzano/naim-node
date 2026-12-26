#include "naim/planning/planner.h"

#include "naim/runtime/model_runtime_paths.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "naim/core/platform_compat.h"
#include "naim/planning/outbound_broker_compose_service.h"
#include "naim/runtime/infer_runtime_config.h"
#include "naim/security/crypto_utils.h"
#include "naim/state/worker_group_topology.h"

namespace naim {

namespace {

bool UsesLlamaReplicaRuntime(const DesiredState& state) {
  return state.inference.runtime_engine == "llama.cpp";
}

bool UsesVllmRuntime(const DesiredState& state) {
  return state.inference.runtime_engine == "vllm";
}

std::optional<ComposeVolume> BuildDirectModelCacheVolume(
    const DesiredState& state,
    const InstanceSpec& instance) {
  if (!(state.inference.runtime_engine == "llama.cpp" || UsesVllmRuntime(state)) ||
      (instance.role != InstanceRole::Infer &&
       instance.role != InstanceRole::Worker) ||
      !state.bootstrap_model.has_value() || !state.bootstrap_model->local_path.has_value() ||
      state.bootstrap_model->materialization_mode != "reference") {
    return std::nullopt;
  }
  const auto& model = *state.bootstrap_model;
  const std::string& local_path = *model.local_path;
  if (local_path.empty() || local_path.front() != '/') {
    return std::nullopt;
  }
  if (!model.source_node_name.has_value() || model.source_node_name->empty() ||
      *model.source_node_name == instance.node_name) {
    return ComposeVolume{local_path, local_path, true};
  }
  // On another node, hostd copies the model from the source node into the plane
  // shared disk of this node (HostdBootstrapModelArtifactSupport). The copy is
  // mounted at the same container path, so the runtime config does not change.
  const auto disk = std::find_if(state.disks.begin(), state.disks.end(), [&](const DiskSpec& value) {
    return value.kind == DiskKind::PlaneShared && value.node_name == instance.node_name;
  });
  if (disk == state.disks.end()) {
    throw std::runtime_error("plane '" + state.plane_name +
                             "' has no plane-shared disk for the model copy on node '" +
                             instance.node_name + "'");
  }
  const std::filesystem::path model_dir(
      UsesVllmRuntime(state)
          ? (std::filesystem::path(state.inference.models_root) / "vllm").generic_string()
          : state.inference.gguf_cache_dir);
  auto relative = model_dir.lexically_relative(std::filesystem::path(disk->container_path));
  if (relative.empty() || *relative.begin() == "..") {
    relative = UsesVllmRuntime(state) ? "models/vllm" : "models/gguf";
  }
  const std::string filename =
      model.target_filename.has_value() && !model.target_filename->empty()
          ? *model.target_filename
          : std::filesystem::path(local_path).filename().string();
  return ComposeVolume{
      (std::filesystem::path(disk->host_path) / relative / filename).generic_string(), local_path, true};
}

bool IsLoopbackHost(std::string_view host) {
  return host == "localhost" || host == "::1" || host == "0:0:0:0:0:0:0:1" ||
         host.starts_with("127.");
}

std::string HostFromUrl(std::string_view url) {
  const auto scheme = url.find("://");
  if (scheme != std::string_view::npos) {
    url.remove_prefix(scheme + 3);
  }
  url = url.substr(0, url.find('/'));
  const auto user_info = url.rfind('@');
  if (user_info != std::string_view::npos) {
    url.remove_prefix(user_info + 1);
  }
  if (url.starts_with('[')) {
    const auto close = url.find(']');
    return close == std::string_view::npos ? std::string{} : std::string(url.substr(1, close - 1));
  }
  return std::string(url.substr(0, url.find(':')));
}

// The explicit port of a URL, or an empty string.
std::string PortFromUrl(std::string_view url) {
  const auto scheme = url.find("://");
  if (scheme != std::string_view::npos) {
    url.remove_prefix(scheme + 3);
  }
  url = url.substr(0, url.find('/'));
  const auto user_info = url.rfind('@');
  if (user_info != std::string_view::npos) {
    url.remove_prefix(user_info + 1);
  }
  if (url.starts_with('[')) {
    const auto close = url.find(']');
    if (close == std::string_view::npos) {
      return {};
    }
    url.remove_prefix(close + 1);
  }
  const auto colon = url.find(':');
  if (colon == std::string_view::npos) {
    return {};
  }
  const auto port = url.substr(colon + 1);
  const bool digits = !port.empty() && std::all_of(port.begin(), port.end(), [](char ch) {
    return ch >= '0' && ch <= '9';
  });
  return digits ? std::string(port) : std::string{};
}

bool IsIpAddress(const std::string& host) {
  in6_addr address{};
  return inet_pton(AF_INET, host.c_str(), &address) == 1 ||
         inet_pton(AF_INET6, host.c_str(), &address) == 1;
}

bool IsDnsName(const std::string& host) {
  return !host.empty() && !IsLoopbackHost(host) && !IsIpAddress(host);
}

// The IP address for the alias controller.internal: Docker refuses a DNS name.
std::string ControllerInternalHost(const ComposeSettings& settings) {
  for (const auto& host : {settings.controller_internal_host, HostFromUrl(settings.controller_url)}) {
    if (IsIpAddress(host) && !IsLoopbackHost(host)) {
      return host;
    }
  }
  return {};
}

// A container uses the port of the controller URL of its node, also when the
// controller runs on the same computer. The agent uses 18080 for a URL without a
// port. Without an IP address a container finds the controller by its DNS name.
std::string ControllerUrlForNode(const std::string& value, const ComposeSettings& settings) {
  if (value != "http://controller.internal:18080") {
    return value;
  }
  const bool http = settings.controller_url.starts_with("http://");
  const std::string host = HostFromUrl(settings.controller_url);
  const std::string explicit_port = PortFromUrl(settings.controller_url);
  const std::string port = explicit_port.empty() ? "18080" : explicit_port;
  const std::string internal_host = ControllerInternalHost(settings);
  if (internal_host.empty()) {
    if (http && IsDnsName(host)) {
      return "http://" + host + ":" + port;
    }
    if (IsDnsName(settings.controller_internal_host)) {
      return "http://" + settings.controller_internal_host + ":" + port;
    }
  }
  const bool same_computer = http && IsLoopbackHost(host);
  return same_computer || (!host.empty() && host == internal_host)
             ? "http://controller.internal:" + port
             : value;
}

std::vector<std::string> DefaultComposeExtraHosts(const ComposeSettings& settings) {
  const std::string internal_host = ControllerInternalHost(settings);
  const std::string controller_alias = internal_host.empty()
      ? "controller.internal:host-gateway"
      : "controller.internal:" + internal_host;
  return {
      "host.docker.internal:host-gateway",
      controller_alias,
  };
}

std::optional<int> IntEnvValue(
    const std::map<std::string, std::string>& environment,
    const std::string& key) {
  const auto it = environment.find(key);
  if (it == environment.end() || it->second.empty()) {
    return std::nullopt;
  }
  return std::stoi(it->second);
}

int InferApiPort(const DesiredState& state, const InstanceSpec& instance) {
  return IntEnvValue(instance.environment, "NAIM_INFERENCE_PORT").value_or(state.inference.api_port);
}

int InferGatewayPort(const DesiredState& state, const InstanceSpec& instance) {
  return IntEnvValue(instance.environment, "NAIM_GATEWAY_PORT").value_or(state.gateway.listen_port);
}

bool IsManagedInferPublishedPort(
    const DesiredState& state,
    const InstanceSpec& instance,
    const PublishedPort& port) {
  if (instance.role != InstanceRole::Infer || port.host_port != port.container_port) {
    return false;
  }
  const int infer_api_port = InferApiPort(state, instance);
  const int infer_gateway_port = InferGatewayPort(state, instance);
  return port.host_port == infer_api_port || port.host_port == infer_gateway_port ||
         port.host_port == state.inference.api_port ||
         port.host_port == state.gateway.listen_port;
}

bool ContainsPublishedPort(
    const std::vector<PublishedPort>& ports,
    const PublishedPort& needle) {
  return std::find_if(
             ports.begin(),
             ports.end(),
             [&](const PublishedPort& port) {
               return port.host_ip == needle.host_ip &&
                      port.host_port == needle.host_port &&
                      port.container_port == needle.container_port;
             }) != ports.end();
}

void AppendUniquePublishedPort(
    std::vector<PublishedPort>* ports,
    const PublishedPort& port) {
  if (ports == nullptr || ContainsPublishedPort(*ports, port)) {
    return;
  }
  ports->push_back(port);
}

// GPUs of the workers on this node. With infer_instance_name, only the GPUs of
// the workers of that infer (one llama.cpp replica).
std::vector<std::string> LocalWorkerGpuDevices(
    const std::vector<InstanceSpec>& node_instances,
    const std::string& infer_instance_name = {}) {
  std::vector<std::string> gpu_devices;
  for (const auto& candidate : node_instances) {
    if (candidate.role != InstanceRole::Worker || !candidate.gpu_device.has_value() ||
        candidate.gpu_device->empty()) {
      continue;
    }
    // A worker without an owner infer serves any infer on its node.
    if (!infer_instance_name.empty()) {
      const auto owner = candidate.environment.find("NAIM_INFER_INSTANCE_NAME");
      if (owner != candidate.environment.end() && owner->second != infer_instance_name) {
        continue;
      }
    }
    if (std::find(gpu_devices.begin(), gpu_devices.end(), *candidate.gpu_device) !=
        gpu_devices.end()) {
      continue;
    }
    gpu_devices.push_back(*candidate.gpu_device);
  }
  return gpu_devices;
}

std::string JoinStrings(const std::vector<std::string>& values, std::string_view delimiter) {
  std::ostringstream joined;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      joined << delimiter;
    }
    joined << values[index];
  }
  return joined.str();
}

const DiskSpec& FindDiskByName(
    const std::vector<DiskSpec>& disks,
    const std::string& node_name,
    const std::string& disk_name) {
  const auto it = std::find_if(
      disks.begin(),
      disks.end(),
      [&](const DiskSpec& disk) {
        return disk.name == disk_name && disk.node_name == node_name;
      });
  if (it == disks.end()) {
    throw std::runtime_error("missing disk '" + disk_name + "' for node '" + node_name + "'");
  }
  return *it;
}

void RemoveServingAuthority(std::map<std::string, std::string>& environment) {
  for (const auto* name : {"NAIM_CONTROLLER_URL", "NAIM_HOSTD_CONTROLLER_URL",
                           "NAIM_PLANE_RUNTIME_TOKEN", "NAIM_SKILL_RUNNER_TOKEN",
                           "NAIM_INFER_KV_KEY",
                           "NAIM_KNOWLEDGE_SERVICE_TOKEN_FILE",
                           "NAIM_VOICE_MAKER_SERVICE_TOKEN_FILE"}) {
    environment.erase(name);
  }
}

// The skill runner starts bubblewrap for each program: it needs its own
// seccomp and AppArmor profiles (the default ones deny the namespace and mount
// calls of bubblewrap) and `systempaths=unconfined`, because the kernel lets
// a user namespace mount a new /proc only when no part of the current /proc
// is covered by another mount, and Docker covers some /proc paths. The
// program itself has no capabilities and its own seccomp filter.
void ApplySkillRunnerHardening(ComposeService& service) {
  service.program_sandbox = true;
  service.extra_hosts.clear();
  service.user = "18170:18170";
  service.read_only_root = true;
  service.tmpfs = {"/tmp:rw,nosuid,nodev"};
  service.cap_drop = {"ALL"};
  service.security_opts = {
      "no-new-privileges:true",
      "seccomp=/etc/naim/security/naim-skill-runner.seccomp.json",
      "apparmor=naim-skill-runner",
      "systempaths=unconfined",
  };
}

ComposeService BuildComposeService(
    const InstanceSpec& instance,
    const std::vector<DiskSpec>& disks,
    const std::vector<InstanceSpec>& node_instances,
    const DesiredState& state,
    const ComposeSettings& settings) {
  ComposeService service;
  service.name = instance.name;
  service.image = instance.image;
  service.command = instance.command;
  service.memory_limit_mb = instance.memory_limit_mb;
  service.memory_swap_limit_mb = instance.memory_swap_limit_mb;
  service.extra_hosts = DefaultComposeExtraHosts(settings);
  const bool use_llama_replicas = UsesLlamaReplicaRuntime(state);
  const bool use_vllm = UsesVllmRuntime(state);
  // vLLM engine processes exchange data through /dev/shm. Current vLLM checks
  // for at least 160 MiB at start, also with one GPU; the Docker default is
  // 64 MiB.
  if (use_vllm && instance.role == InstanceRole::Infer) {
    service.shm_size = "1g";
  }
  for (const auto& dependency : instance.depends_on) {
    const auto dependency_it = std::find_if(
        node_instances.begin(),
        node_instances.end(),
        [&](const InstanceSpec& candidate) { return candidate.name == dependency; });
    if (dependency_it != node_instances.end()) {
      service.depends_on.push_back(dependency);
    }
  }
  service.environment = instance.environment;
  if (const auto controller = service.environment.find("NAIM_CONTROLLER_URL");
      controller != service.environment.end()) {
    controller->second = ControllerUrlForNode(controller->second, settings);
  }
  service.environment["NAIM_PLANE_NAME"] = state.plane_name;
  service.environment["NAIM_PLANE_PROTECTED"] = state.protected_plane ? "1" : "0";
  if (instance.role == InstanceRole::Infer || instance.role == InstanceRole::Worker) {
    service.inference_component = instance.role == InstanceRole::Infer
        ? InferenceComponent::Model : InferenceComponent::Worker;
    service.extra_hosts.clear();
    RemoveServingAuthority(service.environment);
    // Only the Infer proxy needs the derived verification key. It never
    // receives the controller token and drops the key before model launch.
    if (instance.role == InstanceRole::Infer && state.protected_plane &&
        state.inference.runtime_engine == "llama.cpp" && state.inference.enable_prefix_caching) {
      const auto key = instance.environment.find("NAIM_INFER_KV_KEY");
      if (key != instance.environment.end()) service.environment.insert(*key);
    }
    service.environment["HOME"] = "/naim/private";
    service.environment["XDG_CACHE_HOME"] = "/naim/private/model-cache";
    service.environment["VLLM_CACHE_ROOT"] = "/naim/private/model-cache/vllm";
    service.environment["NAIM_MODEL_RUNTIME_CACHE"] = "/naim/private/model-cache";
    service.environment["CUDA_CACHE_PATH"] = "/naim/private/model-cache/cuda";
    for (const char* key : {"HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE",
                            "VLLM_NO_USAGE_STATS", "DO_NOT_TRACK"}) {
      service.environment[key] = "1";
    }
  } else if (instance.role == InstanceRole::Interaction) {
    service.inference_component = InferenceComponent::Interaction;
    service.environment["NAIM_INTERACTION_REQUIRE_TOKEN"] = "1";
  }
  if (instance.role == InstanceRole::App) {
    const auto app_name_it = service.environment.find("NAIM_APP_NAME");
    if (app_name_it != service.environment.end() && !app_name_it->second.empty()) {
      service.network_aliases.push_back("app-" + app_name_it->second);
    }
  }
  if (instance.role == InstanceRole::Browsing) {
    service.security_opts.push_back("no-new-privileges:true");
  }
  service.labels = instance.labels;
  if (instance.role == InstanceRole::Infer) {
    service.labels["io.naim.runtime-config-sha256"] = ComputeSha256Hex(
        RenderInferRuntimeConfigJsonForInstance(state, instance.name));
  }
  for (const auto& port : instance.published_ports) {
    if (IsManagedInferPublishedPort(state, instance, port)) {
      continue;
    }
    AppendUniquePublishedPort(&service.published_ports, port);
  }
  if (instance.role == InstanceRole::Infer ||
      instance.role == InstanceRole::Worker)
    service.gpu_backend = EffectiveNodeGpuBackend(state.inference, instance.node_name);
  service.gpu_device = instance.gpu_device;
  if (use_vllm && instance.role == InstanceRole::Infer) {
    service.gpu_devices = LocalWorkerGpuDevices(node_instances);
  } else if (use_llama_replicas && instance.role == InstanceRole::Infer) {
    // Each replica infer runs llama-server on the GPUs of its own workers. The
    // gateway infer has no workers and gets no GPU.
    service.gpu_devices = LocalWorkerGpuDevices(node_instances, instance.name);
  }
  if (!service.gpu_device.has_value() && !service.gpu_devices.empty()) {
    service.gpu_device = service.gpu_devices.front();
  }
  if (!service.gpu_device.has_value() && instance.role == InstanceRole::Infer &&
      !use_llama_replicas) {
    const auto local_gpu_worker = std::find_if(
        node_instances.begin(),
        node_instances.end(),
        [&](const InstanceSpec& candidate) {
          return candidate.role == InstanceRole::Worker &&
                 candidate.gpu_device.has_value();
        });
    if (local_gpu_worker != node_instances.end()) {
      service.gpu_device = local_gpu_worker->gpu_device;
    }
  }
  const bool vulkan = service.gpu_backend == "vulkan";
  const auto selected_devices =
      service.gpu_devices.empty() && service.gpu_device
          ? std::vector<std::string>{*service.gpu_device}
          : service.gpu_devices;
  const bool drm = vulkan && !selected_devices.empty() &&
                   std::all_of(selected_devices.begin(), selected_devices.end(),
                               [](const auto& device) {
                                 return device.starts_with("/dev/dri/renderD");
                               });
  if (service.gpu_device.has_value()) {
    service.environment["NAIM_GPU_DEVICE"] = *service.gpu_device;
    if (vulkan) {
      service.environment["NAIM_GPU_BACKEND"] = "vulkan";
    }
    service.use_nvidia_runtime =
        service.gpu_backend == "cuda" || (vulkan && !drm);
    if (service.use_nvidia_runtime) {
      service.environment["NVIDIA_DRIVER_CAPABILITIES"] =
          vulkan ? "compute,utility,graphics" : "compute,utility";
      if (vulkan) {
        // NVIDIA supports its EGL ICD for compute without an X11 display.
        service.environment["VK_DRIVER_FILES"] =
            "/runtime/vulkan/nvidia-headless-icd.json";
      }
      service.environment["NVIDIA_VISIBLE_DEVICES"] =
          service.gpu_devices.empty() ? *service.gpu_device
                                      : JoinStrings(service.gpu_devices, ",");
    } else if (service.gpu_backend == "rocm") {
      service.environment["ROCR_VISIBLE_DEVICES"] =
          service.gpu_devices.empty() ? *service.gpu_device
                                      : JoinStrings(service.gpu_devices, ",");
    }
  } else if ((use_llama_replicas || use_vllm) &&
             instance.role == InstanceRole::Infer && !vulkan) {
    service.use_nvidia_runtime = service.gpu_backend == "cuda";
    if (service.use_nvidia_runtime) {
      service.environment["NVIDIA_VISIBLE_DEVICES"] = "none";
      service.environment["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility";
    }
  }
  if (instance.role == InstanceRole::SkillRunner) {
    ApplySkillRunnerHardening(service);
  } else {
    service.security_opts.push_back(
        service.use_nvidia_runtime ? "apparmor=naim-gpu-runtime"
                                   : "apparmor=naim-container-runtime");
  }
  if (instance.role == InstanceRole::Infer) {
    service.healthcheck =
        "CMD-SHELL /runtime/infer/inferctl.sh probe-url "
        "http://127.0.0.1:$${NAIM_GATEWAY_PORT:-80}/health || "
        "/runtime/infer/inferctl.sh probe-url "
        "http://127.0.0.1:$${NAIM_INFERENCE_PORT:-8000}/health";
    service.healthcheck_interval_sec =
        std::max(1, state.inference.inference_healthcheck_interval_sec);
    service.healthcheck_retries =
        std::max(1, state.inference.inference_healthcheck_retries);
  } else if (instance.role == InstanceRole::App) {
    service.healthcheck =
        "CMD-SHELL curl -fsS http://127.0.0.1:$${PORT:-8080}/health >/dev/null";
  } else if (instance.role == InstanceRole::VoiceModule) {
    service.healthcheck =
        "CMD-SHELL curl -fsS http://127.0.0.1:$${NAIM_VOICE_MODULE_PORT:-18140}/health >/dev/null";
  } else if (instance.role == InstanceRole::VoiceMaker) {
    service.healthcheck =
        "CMD-SHELL curl -fsS http://127.0.0.1:$${NAIM_VOICE_MAKER_PORT:-18150}/health >/dev/null";
  } else {
    service.healthcheck = "CMD-SHELL test -f /tmp/naim-ready";
  }
  if (instance.role == InstanceRole::Infer) {
    const int infer_api_port = InferApiPort(state, instance);
    const int infer_gateway_port = InferGatewayPort(state, instance);
    AppendUniquePublishedPort(
        &service.published_ports,
        PublishedPort{"127.0.0.1", infer_api_port, infer_api_port});
    AppendUniquePublishedPort(
        &service.published_ports,
        PublishedPort{"127.0.0.1", infer_gateway_port, infer_gateway_port});
  }

  if (!instance.shared_disk_name.empty()) {
    const auto& shared_disk =
        FindDiskByName(disks, instance.node_name, instance.shared_disk_name);
    if (service.inference_component == InferenceComponent::Model ||
        service.inference_component == InferenceComponent::Worker) {
      // Model code must not read the plane snapshot or other service context.
      if (!state.bootstrap_model.has_value() || state.bootstrap_model->materialization_mode != "reference") {
        service.volumes.push_back({
            (std::filesystem::path(shared_disk.host_path) / "models").generic_string(),
            (std::filesystem::path(shared_disk.container_path) / "models").generic_string(), true});
      }
      service.volumes.push_back({
          naim::ModelRuntimePaths{}.ControlRoot(state.plane_name), state.control_root, false});
    } else if (instance.role != InstanceRole::VoiceMaker) {
      service.volumes.push_back({shared_disk.host_path, shared_disk.container_path, false});
    }
  }
  if (!instance.private_disk_name.empty()) {
    const auto& private_disk =
        FindDiskByName(disks, instance.node_name, instance.private_disk_name);
    service.volumes.push_back(
        ComposeVolume{private_disk.host_path, private_disk.container_path, false});
  }
  if (instance.role == InstanceRole::Infer || instance.role == InstanceRole::Worker ||
      instance.role == InstanceRole::VoiceMaker) {
    if (std::none_of(service.volumes.begin(), service.volumes.end(), [](const auto& volume) {
          return volume.target == "/naim/private";
        })) {
      service.volumes.push_back({naim::ModelRuntimePaths{}.DataRoot(state.plane_name, instance.name),
                                "/naim/private", false});
    }
  }
  if (const auto direct_model_cache = BuildDirectModelCacheVolume(state, instance);
      direct_model_cache.has_value()) {
    service.volumes.push_back(*direct_model_cache);
  }
  for (const auto& model_mount : instance.app_model_mounts) {
    if (!model_mount.host_path.empty() && !model_mount.mount_path.empty()) {
      service.volumes.push_back(
          ComposeVolume{model_mount.host_path, model_mount.mount_path, true});
    }
  }

  return service;
}

void AppendVoiceMakerServices(
    NodeComposePlan& plan, ComposeService model, const DesiredState& state) {
  const std::string public_name = model.name;
  const std::string model_name = public_name + "-model";
  if (std::any_of(state.instances.begin(), state.instances.end(), [&](const auto& value) {
        return value.name == model_name;
      })) {
    throw std::runtime_error("Voice Maker model service name conflicts with an instance");
  }
  ComposeService gateway;
  gateway.name = public_name;
  gateway.image = model.image;
  gateway.command = "python3 /runtime/voice-maker/gateway.py";
  gateway.voice_maker_component = VoiceMakerComponent::Gateway;
  gateway.depends_on = {model_name};
  gateway.published_ports = model.published_ports;
  gateway.network_aliases = model.network_aliases;
  gateway.security_opts = {"apparmor=naim-container-runtime"};
  gateway.labels = model.labels;
  gateway.labels["io.naim.voice-maker-component"] = "gateway";
  gateway.environment = {
      {"HOST", "0.0.0.0"}, {"PORT", "18150"},
      {"NAIM_PLANE_NAME", state.plane_name},
      {"NAIM_VOICE_MAKER_ENGINE", model.environment.contains("NAIM_VOICE_MAKER_ENGINE")
          ? model.environment.at("NAIM_VOICE_MAKER_ENGINE") : "qwen3-tts-vllm-omni"},
      {"NAIM_VOICE_MAKER_INTERNAL_URL", "http://" + model_name + ":18152"},
      {"QWEN3_TTS_BACKEND_URL", "http://" + model_name + ":18152"},
      {"NAIM_VOICE_MAKER_SERVICE_TOKEN_FILE",
       "/etc/naim/voice-maker/" + state.plane_name + "/active/token"}};
  gateway.volumes.push_back({
      "/etc/naim/voice-maker/" + state.plane_name + "/active",
      "/etc/naim/voice-maker/" + state.plane_name + "/active", true});
  gateway.healthcheck = "CMD-SHELL curl -fsS http://127.0.0.1:18150/health >/dev/null";
  model.name = model_name;
  model.voice_maker_component = VoiceMakerComponent::Model;
  model.command = "python3 /runtime/voice-maker/entrypoint.py";
  model.labels["io.naim.parent-instance"] = public_name;
  model.labels["io.naim.voice-maker-component"] = "model";
  model.published_ports.clear();
  model.network_aliases.clear();
  model.extra_hosts.clear();
  RemoveServingAuthority(model.environment);
  model.environment["HOST"] = "0.0.0.0";
  model.environment["PORT"] = "18152";
  model.environment["NAIM_VOICE_MAKER_INTERNAL_PORT"] = "18153";
  model.environment["HOME"] = "/naim/private";
  model.environment["XDG_CACHE_HOME"] = "/naim/private/model-cache";
  model.environment["VLLM_CACHE_ROOT"] = "/naim/private/model-cache/vllm";
  model.environment["CUDA_CACHE_PATH"] = "/naim/private/model-cache/cuda";
  for (const char* key : {"HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "TRANSFORMERS_OFFLINE",
                          "VLLM_NO_USAGE_STATS", "DO_NOT_TRACK"}) {
    model.environment[key] = "1";
  }
  model.healthcheck = "CMD-SHELL curl -fsS http://127.0.0.1:18152/health >/dev/null";
  plan.services.push_back(std::move(model));
  plan.services.push_back(std::move(gateway));
}

// The services of the plane links of this node (see PlaneLinkSpec). On the
// gateway node, the link-out service has the name of the replica, so the
// gateway infer calls it as a local replica. On the replica node, the link-in
// service publishes the replica port on the link address of the node.
//
// A link service exists only with its infer on the node: link-out with the
// gateway infer, link-in with the replica. A stopped or deleted plane has no
// instances, so its node plans have no link services, and they need no key.
void AppendPlaneLinkServices(NodeComposePlan& plan, const DesiredState& state) {
  // The infer on this node that the link service belongs to. Its image runs on
  // this node; a replica on another node can have the image of another backend.
  const auto infer_on_node = [&](const auto& matches) -> const InstanceSpec* {
    const auto it = std::find_if(state.instances.begin(), state.instances.end(),
                                 [&](const InstanceSpec& instance) {
                                   return instance.role == InstanceRole::Infer &&
                                          instance.node_name == plan.node_name &&
                                          matches(instance);
                                 });
    return it == state.instances.end() ? nullptr : &*it;
  };
  for (const auto& link : state.plane_links) {
    const bool out = link.from_node == plan.node_name;
    if (!out && link.to_node != plan.node_name) continue;
    const InstanceSpec* const local_infer =
        out ? infer_on_node([](const InstanceSpec& instance) {
                return instance.environment.count("NAIM_REPLICA_UPSTREAMS") > 0;
              })
            : infer_on_node(
                  [&](const InstanceSpec& instance) { return instance.name == link.name; });
    if (local_infer == nullptr) continue;
    if (link.port <= 0 || local_infer->image.empty())
      throw std::runtime_error("plane link '" + link.name + "' has no port or image");
    const std::string port = std::to_string(link.port);
    ComposeService service;
    service.inference_component = InferenceComponent::Link;
    service.image = local_infer->image;
    if (out) {
      service.name = link.name;
      service.command = "/runtime/bin/naim-plane-link out --listen-port " + port +
                        " --target " +
                        (link.to_address.empty() ? link.to_node : link.to_address) + ":" + port;
    } else {
      service.name = "link-" + link.name;
      service.depends_on = {link.name};
      service.command = "/runtime/bin/naim-plane-link in --listen-port " + port +
                        " --target " + link.name + ":" + port;
      // Without the link address, hostd stops the apply with an error (see
      // HostdDesiredStateApplySupport::RequireNodeComposePlan).
      if (!link.to_address.empty())
        service.published_ports.push_back({link.to_address, link.port, link.port});
    }
    service.environment = {{"NAIM_PLANE_NAME", state.plane_name},
                           {"NAIM_PLANE_LINK_KEY", link.key}};
    service.labels = {{"io.naim.plane-link", out ? "out" : "in"},
                      {"io.naim.plane-link-replica", link.name}};
    service.user = "10005:10005";
    service.read_only_root = true;
    service.tmpfs = {"/tmp:rw,nosuid,nodev"};
    service.cap_drop = {"ALL"};
    service.security_opts = {"no-new-privileges:true", "apparmor=naim-container-runtime"};
    service.healthcheck = "CMD-SHELL test -f /tmp/naim-ready";
    plan.services.push_back(std::move(service));
  }
}

}  // namespace

std::vector<NodeComposePlan> BuildNodeComposePlans(
    const DesiredState& state,
    const ComposeSettings& settings) {
  std::vector<NodeComposePlan> plans;
  plans.reserve(state.nodes.size());

  for (const auto& node : state.nodes) {
    NodeComposePlan plan;
    plan.plane_name = state.plane_name;
    plan.node_name = node.name;
    plan.logging = settings.logging;
    std::vector<InstanceSpec> node_instances;

    for (const auto& disk : state.disks) {
      if (disk.node_name == node.name) {
        plan.disks.push_back(disk);
      }
    }

    for (const auto& instance : state.instances) {
      if (instance.node_name == node.name) {
        node_instances.push_back(instance);
      }
    }

    for (const auto& instance : node_instances) {
      auto service = BuildComposeService(instance, state.disks, node_instances, state, settings);
      if (instance.role == InstanceRole::VoiceMaker) {
        AppendVoiceMakerServices(plan, std::move(service), state);
      } else {
        plan.services.push_back(std::move(service));
      }
    }
    AppendPlaneLinkServices(plan, state);
    if (auto broker = OutboundBrokerComposeService(state).BuildForNode(node.name)) {
      plan.services.push_back(std::move(*broker));
    }

    for (const auto& instance : node_instances) {
      if (instance.role != InstanceRole::Infer && instance.role != InstanceRole::Worker) continue;
      if (instance.shared_disk_name.empty())
        throw std::runtime_error("The private model edge needs its managed artifact disk");
      const auto target = naim::ModelRuntimePaths{}.ControlRoot(state.plane_name);
      auto seed = std::find_if(plan.model_control_seeds.begin(), plan.model_control_seeds.end(),
          [&](const auto& value) { return value.target_root == target; });
      if (seed == plan.model_control_seeds.end()) {
        plan.model_control_seeds.push_back({target, {}, {}});
        seed = std::prev(plan.model_control_seeds.end());
      }
      if (instance.role == InstanceRole::Infer) {
        auto config = nlohmann::json::parse(RenderInferRuntimeConfigJsonForInstance(state, instance.name));
        // The model does not need controller credentials or writable shared caches.
        // All generation, model identity, GPU and protocol fields remain unchanged.
        config["control"]["controller_url"] = "http://127.0.0.1:1";
        if (state.bootstrap_model.has_value() && state.bootstrap_model->materialization_mode == "reference")
          config["inference"]["models_root"] = "/naim/private/model-artifacts";
        config["inference"]["model_cache_dir"] = "/naim/private/model-cache";
        config["inference"]["gguf_cache_dir"] = "/naim/private/gguf-cache";
        config["inference"]["infer_log_dir"] = "/naim/private/infer-logs";
        config["inference"]["runtime_log_dir"] = "/naim/private/infer-logs";
        seed->runtime_configs.emplace(instance.name, config.dump(2));
      }
    }
    plans.push_back(std::move(plan));
  }

  return plans;
}

std::optional<NodeComposePlan> FindNodeComposePlan(
    const DesiredState& state,
    const std::string& node_name,
    const ComposeSettings& settings) {
  const auto plans = BuildNodeComposePlans(state, settings);
  const auto it = std::find_if(
      plans.begin(),
      plans.end(),
      [&](const NodeComposePlan& plan) { return plan.node_name == node_name; });
  if (it == plans.end()) {
    return std::nullopt;
  }
  return *it;
}

std::string ToString(InstanceRole role) {
  switch (role) {
    case InstanceRole::Infer:
      return "infer";
    case InstanceRole::Worker:
      return "worker";
    case InstanceRole::App:
      return "app";
    case InstanceRole::Skills:
      return "skills";
    case InstanceRole::Browsing:
      return "webgateway";
    case InstanceRole::Interaction:
      return "interaction";
    case InstanceRole::VoiceModule:
      return "voice-module";
    case InstanceRole::VoiceMaker:
      return "voice-maker";
    case InstanceRole::SkillRunner:
      return "skill-runner";
    case InstanceRole::Office:
      return "office";
  }
  return "unknown";
}

std::string ToString(DiskKind kind) {
  switch (kind) {
    case DiskKind::PlaneShared:
      return "plane-shared";
    case DiskKind::InferPrivate:
      return "infer-private";
    case DiskKind::WorkerPrivate:
      return "worker-private";
    case DiskKind::AppPrivate:
      return "app-private";
    case DiskKind::SkillsPrivate:
      return "skills-private";
    case DiskKind::BrowsingPrivate:
      return "webgateway-private";
    case DiskKind::InteractionPrivate:
      return "interaction-private";
    case DiskKind::VoiceModulePrivate:
      return "voice-module-private";
    case DiskKind::VoiceMakerPrivate:
      return "voice-maker-private";
    case DiskKind::OfficePrivate:
      return "office-private";
  }
  return "unknown";
}

std::string ToString(GpuShareMode mode) {
  switch (mode) {
    case GpuShareMode::Exclusive:
      return "exclusive";
    case GpuShareMode::Shared:
      return "shared";
    case GpuShareMode::BestEffort:
      return "best-effort";
  }
  return "unknown";
}

GpuShareMode ParseGpuShareMode(const std::string& value) {
  if (value == "exclusive") {
    return GpuShareMode::Exclusive;
  }
  if (value == "shared") {
    return GpuShareMode::Shared;
  }
  if (value == "best-effort") {
    return GpuShareMode::BestEffort;
  }
  throw std::runtime_error("unknown gpu share mode '" + value + "'");
}

std::string ToString(PlacementMode mode) {
  switch (mode) {
    case PlacementMode::Manual:
      return "manual";
    case PlacementMode::Auto:
      return "auto";
    case PlacementMode::Movable:
      return "movable";
  }
  return "unknown";
}

PlacementMode ParsePlacementMode(const std::string& value) {
  if (value == "manual") {
    return PlacementMode::Manual;
  }
  if (value == "auto") {
    return PlacementMode::Auto;
  }
  if (value == "movable") {
    return PlacementMode::Movable;
  }
  throw std::runtime_error("unknown placement mode '" + value + "'");
}

std::string ToString(PlaneMode mode) {
  switch (mode) {
    case PlaneMode::Compute:
      return "compute";
    case PlaneMode::Llm:
      return "llm";
  }
  return "compute";
}

PlaneMode ParsePlaneMode(const std::string& value) {
  if (value == "compute" || value.empty()) {
    return PlaneMode::Compute;
  }
  if (value == "llm") {
    return PlaneMode::Llm;
  }
  throw std::runtime_error("unknown plane mode '" + value + "'");
}

std::string ToString(HostExecutionMode mode) {
  switch (mode) {
    case HostExecutionMode::InferOnly:
      return "infer-only";
    case HostExecutionMode::WorkerOnly:
      return "worker-only";
    case HostExecutionMode::Mixed:
      return "mixed";
  }
  return "mixed";
}

HostExecutionMode ParseHostExecutionMode(const std::string& value) {
  if (value == "infer-only") {
    return HostExecutionMode::InferOnly;
  }
  if (value == "worker-only") {
    return HostExecutionMode::WorkerOnly;
  }
  if (value == "mixed" || value.empty()) {
    return HostExecutionMode::Mixed;
  }
  throw std::runtime_error("unknown host execution mode '" + value + "'");
}

}  // namespace naim
