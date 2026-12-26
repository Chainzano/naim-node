#include "naim/state/desired_state_v2_renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "naim/runtime/infer_runtime_config.h"
#include "naim/state/desired_state_v2_validator.h"
#include "naim/state/state_json_settings_codecs.h"
#include "naim/state/worker_group_topology.h"

namespace naim {

namespace {

constexpr std::string_view kDesiredStateV2BundlePrefix = "bundle://";
constexpr int kDefaultSharedDiskSizeGb = 40;
constexpr int kDefaultInferPrivateDiskSizeGb = 12;
constexpr int kDefaultWorkerPrivateDiskSizeGb = 2;
constexpr int kDefaultAppPrivateDiskSizeGb = 8;
constexpr int kDefaultSkillsPrivateDiskSizeGb = 1;
constexpr int kDefaultWebGatewayPrivateDiskSizeGb = 1;
constexpr int kDefaultInteractionPrivateDiskSizeGb = 1;
constexpr int kDefaultVoiceModulePrivateDiskSizeGb = 1;
constexpr int kSkillsContainerPort = 18120;
constexpr int kSkillsPublishedPortBase = 24000;
constexpr int kSkillsPublishedPortSpan = 10000;
constexpr int kSkillRunnerContainerPort = 18140;
// Below the ranges of the other plane services, so a runner port cannot take
// the port of another service on the same node.
constexpr int kSkillRunnerPublishedPortBase = 23000;
constexpr int kSkillRunnerPublishedPortSpan = 1000;
constexpr int kSkillRunnerMemoryLimitMb = 2048;
constexpr int kSkillRunnerJobs = 2;
constexpr int kWebGatewayContainerPort = 18130;
constexpr int kWebGatewayPublishedPortBase = 34000;
constexpr int kWebGatewayPublishedPortSpan = 10000;
constexpr int kInteractionContainerPort = 18110;
constexpr int kInteractionPublishedPortBase = 44000;
constexpr int kInteractionPublishedPortSpan = 10000;
// A sparse image: the office database of a busy office (SampleApp) keeps about
// 500 MiB of ended goals (OfficeStore::kEndedGoalKeepMs).
constexpr int kDefaultOfficePrivateDiskSizeGb = 4;
constexpr int kOfficeContainerPort = 18160;
// Below the skill runner range and above the usual model server ports.
constexpr int kOfficePublishedPortBase = 22000;
constexpr int kOfficePublishedPortSpan = 1000;
constexpr int kVoiceModuleContainerPort = 18140;
constexpr int kVoiceModulePublishedPortBase = 54000;
constexpr int kVoiceModulePublishedPortSpan = 10000;
constexpr int kDefaultVoiceMakerPrivateDiskSizeGb = 8;
constexpr int kVoiceMakerContainerPort = 18150;
constexpr int kVoiceMakerPublishedPortBase = 55000;
constexpr int kVoiceMakerPublishedPortSpan = 10000;
constexpr double kDefaultVoiceModuleGpuFraction = 0.2;
constexpr int kDefaultVoiceModuleGpuPriority = 50;
constexpr double kDefaultVoiceMakerGpuFraction = 0.25;
constexpr int kDefaultVoiceMakerGpuPriority = 45;
constexpr double kGpuFractionEpsilon = 1e-9;
constexpr double kVllmSharedGpuSafetyFraction = 0.05;
constexpr double kMinimumWorkerGpuFraction = 0.01;
constexpr std::string_view kTurboQuantDefaultCacheTypeK = "turbo4";
constexpr std::string_view kTurboQuantDefaultCacheTypeV = "turbo4";
constexpr std::string_view kVllmTurboQuantDefaultKvCacheDtype = "turboquant_k8v4";

bool HasExplicitPrivateStorage(const nlohmann::json& service_json) {
  return service_json.contains("storage") && service_json.at("storage").is_object();
}

std::string LlamaRuntimeFlavor(const DesiredState& state) {
  const bool llama_turboquant =
      state.inference.runtime_engine == "llama.cpp" && state.turboquant.has_value() &&
      state.turboquant->enabled;
  return llama_turboquant ? "turboquant" : "default";
}

bool IsVllmTurboQuantKvCacheDtype(const std::string& value) {
  return value == "turboquant_3bit_nc" || value == "turboquant_4bit_nc" ||
         value == "turboquant_k3v4_nc" || value == "turboquant_k8v4";
}

struct VoiceGpuHost {
  std::string node_name;
  std::string gpu_device;
  double allocated_fraction = 0.0;
  int allocated_memory_cap_mb = 0;
  std::string first_worker_name;
};

bool IsGpuSchedulingConsumer(InstanceRole role) {
  return role == InstanceRole::Worker ||
         role == InstanceRole::VoiceModule ||
         role == InstanceRole::VoiceMaker;
}

bool IsSpecializedGpuConsumer(InstanceRole role) {
  return role == InstanceRole::VoiceModule ||
         role == InstanceRole::VoiceMaker;
}

std::optional<VoiceGpuHost> SelectVoiceGpuHost(const DesiredState& state) {
  std::map<std::pair<std::string, std::string>, VoiceGpuHost> hosts;
  for (const auto& instance : state.instances) {
    if (instance.role != InstanceRole::Worker || !instance.gpu_device.has_value() ||
        instance.gpu_device->empty()) {
      continue;
    }
    // Voice images have no backend variants: they are built for the backend of
    // the plane, so a node of runtime.gpu_backend_by_node cannot run them.
    if (EffectiveNodeGpuBackend(state.inference, instance.node_name) !=
        state.inference.gpu_backend) {
      continue;
    }
    auto& host = hosts[{instance.node_name, *instance.gpu_device}];
    if (host.node_name.empty()) {
      host.node_name = instance.node_name;
      host.gpu_device = *instance.gpu_device;
      host.first_worker_name = instance.name;
    }
    host.allocated_fraction += instance.gpu_fraction;
    host.allocated_memory_cap_mb += instance.memory_cap_mb.value_or(0);
  }
  for (const auto& instance : state.instances) {
    if (!IsSpecializedGpuConsumer(instance.role) ||
        !instance.gpu_device.has_value() ||
        instance.gpu_device->empty()) {
      continue;
    }
    const auto host_it = hosts.find({instance.node_name, *instance.gpu_device});
    if (host_it == hosts.end()) {
      continue;
    }
    host_it->second.allocated_fraction += instance.gpu_fraction;
    host_it->second.allocated_memory_cap_mb += instance.memory_cap_mb.value_or(0);
  }

  std::optional<VoiceGpuHost> best;
  for (const auto& [_, host] : hosts) {
    if (!best.has_value() ||
        host.allocated_fraction < best->allocated_fraction ||
        (host.allocated_fraction == best->allocated_fraction &&
         host.allocated_memory_cap_mb < best->allocated_memory_cap_mb) ||
        (host.allocated_fraction == best->allocated_fraction &&
         host.allocated_memory_cap_mb == best->allocated_memory_cap_mb &&
         std::tie(host.node_name, host.gpu_device, host.first_worker_name) <
             std::tie(best->node_name, best->gpu_device, best->first_worker_name))) {
      best = host;
    }
  }
  return best;
}

std::optional<int> GpuMemoryCapacityMb(
    const DesiredState& state,
    const std::string& node_name,
    const std::string& gpu_device) {
  const auto node_it = std::find_if(
      state.nodes.begin(),
      state.nodes.end(),
      [&](const NodeInventory& node) { return node.name == node_name; });
  if (node_it == state.nodes.end()) {
    return std::nullopt;
  }
  const auto memory_it = node_it->gpu_memory_mb.find(gpu_device);
  if (memory_it == node_it->gpu_memory_mb.end()) {
    return std::nullopt;
  }
  return memory_it->second;
}

// a to z, then aa, ab and so on.
std::string BuildLetterSuffix(int index) {
  std::string suffix;
  for (; index >= 0; index = index / 26 - 1) {
    suffix.insert(suffix.begin(), static_cast<char>('a' + index % 26));
  }
  return suffix;
}

}  // namespace

DesiredState DesiredStateV2Renderer::Render(const nlohmann::json& value) {
  DesiredStateV2Validator::ValidateOrThrow(value);
  return DesiredStateV2Renderer(value).RenderState();
}

DesiredStateV2Renderer::DesiredStateV2Renderer(const nlohmann::json& value)
    : value_(value),
      infer_json_(
          value.contains("infer") && value.at("infer").is_object() ? value.at("infer")
                                                                    : nlohmann::json::object()),
      worker_json_(
          value.contains("worker") && value.at("worker").is_object() ? value.at("worker")
                                                                      : nlohmann::json::object()),
      resources_json_(
          value.contains("resources") && value.at("resources").is_object()
              ? value.at("resources")
              : nlohmann::json::object()),
      worker_resources_json_(
          resources_json_.contains("worker") && resources_json_.at("worker").is_object()
              ? resources_json_.at("worker")
              : nlohmann::json::object()),
      voice_module_resources_json_(
          resources_json_.contains("voice_module") &&
                  resources_json_.at("voice_module").is_object()
              ? resources_json_.at("voice_module")
              : (resources_json_.contains("voice_listener") &&
                         resources_json_.at("voice_listener").is_object()
                     ? resources_json_.at("voice_listener")
                     : nlohmann::json::object())),
      voice_maker_resources_json_(
          resources_json_.contains("voice_maker") &&
                  resources_json_.at("voice_maker").is_object()
              ? resources_json_.at("voice_maker")
              : nlohmann::json::object()),
      app_json_(nlohmann::json::object()),
      skills_json_(
          value.contains("skills") && value.at("skills").is_object() ? value.at("skills")
                                                                      : nlohmann::json::object()),
      browsing_json_(
          value.contains("webgateway") && value.at("webgateway").is_object()
              ? value.at("webgateway")
              : (value.contains("browsing") && value.at("browsing").is_object() ? value.at("browsing")
                                                                                 : nlohmann::json::object())),
      knowledge_json_(
          value.contains("knowledge") && value.at("knowledge").is_object()
              ? value.at("knowledge")
              : nlohmann::json::object()),
      features_json_(
          value.contains("features") && value.at("features").is_object() ? value.at("features")
                                                                          : nlohmann::json::object()) {
  if (value.contains("apps") && value.at("apps").is_array()) {
    for (const auto& item : value.at("apps")) {
      if (item.is_object()) {
        apps_json_.push_back(item);
      }
    }
  } else if (value.contains("app") && value.at("app").is_object()) {
    apps_json_.push_back(value.at("app"));
  }

  if (!apps_json_.empty()) {
    const auto primary_it = std::find_if(
        apps_json_.begin(),
        apps_json_.end(),
        [](const nlohmann::json& app_json) {
          return app_json.value("primary", false);
        });
    app_json_ = primary_it != apps_json_.end() ? *primary_it : apps_json_.front();
  } else {
    app_json_ = nlohmann::json::object();
  }

  const auto maglev_service =
      features_json_.contains("maglev_service") && features_json_.at("maglev_service").is_object()
          ? features_json_.at("maglev_service")
          : nlohmann::json::object();
  if (maglev_service.value("enabled", false)) {
    const auto existing = std::find_if(
        apps_json_.begin(),
        apps_json_.end(),
        [](const nlohmann::json& app_json) {
          return app_json.value("name", std::string{}) == "maglev-service";
        });
    if (existing == apps_json_.end()) {
      apps_json_.push_back(nlohmann::json{
          {"name", "maglev-service"},
          {"primary", false},
          {"enabled", true},
          {"image", maglev_service.value("image", std::string("naim/maglev-service:dev"))},
          {"start", nlohmann::json{{"type", "command"},
                                    {"command",
                                     maglev_service.value(
                                         "command",
                                         std::string("python3 /runtime/maglev-service/server.py"))}}},
          {"publish", nlohmann::json::array()},
          {"storage", nlohmann::json{{"mount_path", "/naim/private"}, {"size_gb", 1}}},
      });
    }
  }
}

DesiredState DesiredStateV2Renderer::RenderState() {
  RenderIdentity();
  RenderPlacement();
  RenderFeatures();
  RenderHooks();
  RenderModel();
  RenderInteraction();
  RenderRuntime();
  RenderNodes();
  NormalizeVllmParallelismWithTopology();
  RenderWorkerGroup();
  RenderSharedDisk();
  RenderInferInstance();
  RenderWorkerInstances();
  RenderAppInstance();
  RenderSkillsInstance();
  RenderSkillRunnerInstance();
  RenderWebGatewayInstance();
  RenderInteractionInstance();
  RenderVoiceModuleInstance();
  RenderVoiceMakerInstance();
  RenderOfficeInstance();
  NormalizeGpuResourceSharing();
  return state_;
}

void DesiredStateV2Renderer::RenderIdentity() {
  state_.plane_name = value_.at("plane_name").get<std::string>();
  state_.plane_shared_disk_name = BuildPlaneSharedDiskName();
  state_.control_root = "/naim/shared/control/" + state_.plane_name;
  state_.plane_mode = ParsePlaneMode(value_.value("plane_mode", std::string("llm")));
  state_.protected_plane = value_.value("protected", false);
  state_.district = value_.value("district", std::string{});
  // The controller realizes the `models` entries as member planes; this
  // plane keeps the list so that the v2 projection returns it unchanged.
  if (value_.contains("models") && !value_.at("models").empty())
    state_.model_members_json = value_.at("models").dump();
  if (value_.contains("office") && value_.at("office").is_object())
    state_.office_json = value_.at("office").dump();
  state_.parent_plane = value_.value("parent_plane", std::string{});
  if (skills_json_.value("enabled", false)) {
    // The validator has checked the fields; the state JSON codec reads them.
    SkillsSettings skills_settings = StateJsonSettingsCodecs::SkillsSettingsFromJson(skills_json_);
    skills_settings.enabled = true;
    state_.skills = std::move(skills_settings);
  }
  if (browsing_json_.value("enabled", false)) {
    BrowsingSettings browsing_settings;
    browsing_settings.enabled = true;
    if (browsing_json_.contains("policy") && browsing_json_.at("policy").is_object()) {
      BrowsingPolicySettings policy;
      const auto& policy_json = browsing_json_.at("policy");
      policy.cef_enabled =
          policy_json.value("cef_enabled", policy.cef_enabled);
      policy.browser_session_enabled =
          policy_json.value("browser_session_enabled", policy.browser_session_enabled);
      policy.rendered_browser_enabled =
          policy_json.value("rendered_browser_enabled", policy.rendered_browser_enabled);
      policy.login_enabled =
          policy_json.value("login_enabled", policy.login_enabled);
      policy.response_review_enabled =
          policy_json.value("response_review_enabled", policy.response_review_enabled);
      policy.policy_version =
          policy_json.value("policy_version", policy.policy_version);
      policy.max_search_results =
          policy_json.value("max_search_results", policy.max_search_results);
      policy.max_fetch_bytes =
          policy_json.value("max_fetch_bytes", policy.max_fetch_bytes);
      policy.max_browser_sessions = policy_json.value(
          "max_browser_sessions", policy.max_browser_sessions);
      policy.browser_session_idle_timeout_seconds =
          policy_json.value("browser_session_idle_timeout_seconds",
                            policy.browser_session_idle_timeout_seconds);
      if (policy_json.contains("allowed_domains") && policy_json.at("allowed_domains").is_array()) {
        for (const auto& item : policy_json.at("allowed_domains")) {
          if (item.is_string()) {
            policy.allowed_domains.push_back(item.get<std::string>());
          }
        }
      }
      if (policy_json.contains("blocked_domains") && policy_json.at("blocked_domains").is_array()) {
        for (const auto& item : policy_json.at("blocked_domains")) {
          if (item.is_string()) {
            policy.blocked_domains.push_back(item.get<std::string>());
          }
        }
      }
      if (policy_json.contains("blocked_targets") && policy_json.at("blocked_targets").is_array()) {
        for (const auto& item : policy_json.at("blocked_targets")) {
          if (item.is_string()) {
            policy.blocked_targets.push_back(item.get<std::string>());
          }
        }
      }
      browsing_settings.policy = std::move(policy);
    }
    if (browsing_json_.contains("outbound_broker") &&
        browsing_json_.at("outbound_broker").is_object()) {
      browsing_settings.outbound_broker = StateJsonSettingsCodecs::OutboundBrokerSettingsFromJson(
          browsing_json_.at("outbound_broker"));
    }
    state_.browsing = std::move(browsing_settings);
  }
  if (knowledge_json_.value("enabled", false)) {
    KnowledgeSettings knowledge_settings;
    knowledge_settings.enabled = true;
    knowledge_settings.service_id =
        knowledge_json_.value("service_id", knowledge_settings.service_id);
    knowledge_settings.selection_mode =
        knowledge_json_.value("selection_mode", knowledge_settings.selection_mode);
    if (knowledge_json_.contains("selected_knowledge_ids") &&
        knowledge_json_.at("selected_knowledge_ids").is_array()) {
      for (const auto& item : knowledge_json_.at("selected_knowledge_ids")) {
        if (item.is_string()) {
          knowledge_settings.selected_knowledge_ids.push_back(item.get<std::string>());
        }
      }
    }
    if (knowledge_json_.contains("context_policy") &&
        knowledge_json_.at("context_policy").is_object()) {
      const auto& policy = knowledge_json_.at("context_policy");
      knowledge_settings.context_policy.include_graph =
          policy.value("include_graph", knowledge_settings.context_policy.include_graph);
      knowledge_settings.context_policy.max_graph_depth =
          policy.value("max_graph_depth", knowledge_settings.context_policy.max_graph_depth);
      knowledge_settings.context_policy.token_budget =
          policy.value("token_budget", knowledge_settings.context_policy.token_budget);
    }
    state_.knowledge = std::move(knowledge_settings);
  }
}

void DesiredStateV2Renderer::RenderPlacement() {
  if (!value_.contains("placement") || !value_.at("placement").is_object()) {
    return;
  }
  const auto& placement = value_.at("placement");
  const std::string execution_node = placement.value("execution_node", std::string{});
  if (!execution_node.empty()) {
    state_.placement_target = "node:" + execution_node;
  }
  if (placement.contains("app_host") && placement.at("app_host").is_object()) {
    ExternalAppHostConfig app_host;
    const auto& app_host_json = placement.at("app_host");
    app_host.address = app_host_json.value("address", std::string{});
    if (app_host_json.contains("ssh_key_path") && app_host_json.at("ssh_key_path").is_string()) {
      app_host.ssh_key_path = app_host_json.at("ssh_key_path").get<std::string>();
    }
    if (app_host_json.contains("username") && app_host_json.at("username").is_string()) {
      app_host.username = app_host_json.at("username").get<std::string>();
    }
    if (app_host_json.contains("password") && app_host_json.at("password").is_string()) {
      app_host.password = app_host_json.at("password").get<std::string>();
    }
    state_.app_host = std::move(app_host);
  }
}

void DesiredStateV2Renderer::RenderFeatures() {
  if (features_json_.contains("turboquant") &&
      features_json_.at("turboquant").is_object()) {
    const auto& turboquant_json = features_json_.at("turboquant");
    if (turboquant_json.value("enabled", false)) {
      TurboQuantFeatureSpec turboquant;
      turboquant.enabled = true;
      turboquant.cache_type_k = turboquant_json.value(
          "cache_type_k",
          std::string(kTurboQuantDefaultCacheTypeK));
      turboquant.cache_type_v = turboquant_json.value(
          "cache_type_v",
          std::string(kTurboQuantDefaultCacheTypeV));
      state_.turboquant = std::move(turboquant);
    }
  }
  if (features_json_.contains("context_compression") &&
      features_json_.at("context_compression").is_object()) {
    const auto& context_compression_json = features_json_.at("context_compression");
    if (context_compression_json.value("enabled", false)) {
      ContextCompressionFeatureSpec context_compression;
      context_compression.enabled = true;
      context_compression.mode = context_compression_json.value(
          "mode",
          context_compression.mode);
      context_compression.target = context_compression_json.value(
          "target",
          context_compression.target);
      context_compression.memory_priority = context_compression_json.value(
          "memory_priority",
          context_compression.memory_priority);
      state_.context_compression = std::move(context_compression);
    }
  }
  if (features_json_.contains("tool_disclosure") &&
      features_json_.at("tool_disclosure").is_object()) {
    const auto& value = features_json_.at("tool_disclosure");
    if (value.value("enabled", false)) {
      ToolDisclosureFeatureSpec feature;
      feature.enabled = true;
      feature.minimum_schema_bytes = value.value("minimum_schema_bytes", feature.minimum_schema_bytes);
      state_.tool_disclosure = feature;
    }
  }
  if (features_json_.contains("voice_listener") &&
      features_json_.at("voice_listener").is_object()) {
    const auto& voice_json = features_json_.at("voice_listener");
    if (voice_json.value("enabled", false)) {
      VoiceListenerFeatureSpec voice_listener;
      voice_listener.enabled = true;
      voice_listener.wake_phrase = voice_json.value("wake_phrase", voice_listener.wake_phrase);
      voice_listener.language = voice_json.value("language", voice_listener.language);
      if (voice_json.contains("image") && voice_json.at("image").is_string()) {
        voice_listener.image = voice_json.at("image").get<std::string>();
      }
      if (voice_json.contains("model") && voice_json.at("model").is_object()) {
        const auto& model_json = voice_json.at("model");
        const nlohmann::json source_json =
            model_json.contains("source") && model_json.at("source").is_object()
                ? model_json.at("source")
                : nlohmann::json::object();
        voice_listener.model.name = model_json.value("name", std::string("whisper"));
        voice_listener.model.source_path = source_json.value("path", std::string{});
        voice_listener.model.source_node_name = source_json.value("node", std::string{});
        if (source_json.contains("paths") && source_json.at("paths").is_array()) {
          voice_listener.model.source_paths =
              source_json.at("paths").get<std::vector<std::string>>();
        }
        if (voice_listener.model.source_paths.empty() &&
            !voice_listener.model.source_path.empty()) {
          voice_listener.model.source_paths.push_back(voice_listener.model.source_path);
        }
        voice_listener.model.mount_path =
            model_json.value("mount_path", std::string("/models/whisper/model.bin"));
        voice_listener.model.env_var =
            model_json.value("env", std::string("WHISPER_MODEL_PATH"));
        voice_listener.model.required = model_json.value("required", true);
      }
      state_.voice_listener = std::move(voice_listener);
    }
  }
  if (features_json_.contains("voice_maker") &&
      features_json_.at("voice_maker").is_object()) {
    const auto& voice_json = features_json_.at("voice_maker");
    if (voice_json.value("enabled", false)) {
      VoiceMakerFeatureSpec voice_maker;
      voice_maker.enabled = true;
      voice_maker.prewarm = voice_json.value("prewarm", voice_maker.prewarm);
      voice_maker.prewarm_profile =
          voice_json.value("prewarm_profile", voice_maker.prewarm_profile);
      voice_maker.engine = voice_json.value("engine", voice_maker.engine);
      voice_maker.language = voice_json.value("language", voice_maker.language);
      voice_maker.voice_profile =
          voice_json.value("voice_profile", voice_maker.voice_profile);
      if (voice_json.contains("supported_languages") &&
          voice_json.at("supported_languages").is_array()) {
        voice_maker.supported_languages =
            voice_json.at("supported_languages").get<std::vector<std::string>>();
      }
      voice_maker.codec_chunk_frames =
          voice_json.value("codec_chunk_frames", voice_maker.codec_chunk_frames);
      voice_maker.initial_codec_chunk_frames = voice_json.value(
          "initial_codec_chunk_frames", voice_maker.initial_codec_chunk_frames);
      if (voice_json.contains("codec_chunk_ramp") &&
          voice_json.at("codec_chunk_ramp").is_array()) {
        voice_maker.codec_chunk_ramp =
            voice_json.at("codec_chunk_ramp").get<std::vector<int>>();
      }
      voice_maker.codec_left_context_frames = voice_json.value(
          "codec_left_context_frames", voice_maker.codec_left_context_frames);
      voice_maker.active_stream_window =
          voice_json.value("active_stream_window", voice_maker.active_stream_window);
      voice_maker.max_num_seqs =
          voice_json.value("max_num_seqs", voice_maker.max_num_seqs);
      if (voice_json.contains("stage_kv_cache_memory_mb") &&
          voice_json.at("stage_kv_cache_memory_mb").is_object()) {
        voice_maker.stage_kv_cache_memory_mb =
            voice_json.at("stage_kv_cache_memory_mb")
                .get<std::map<std::string, int>>();
      }
      voice_maker.output_format = voice_json.value("format", voice_maker.output_format);
      if (voice_json.contains("image") && voice_json.at("image").is_string()) {
        voice_maker.image = voice_json.at("image").get<std::string>();
      }
      if (voice_json.contains("model") && voice_json.at("model").is_object()) {
        const auto& model_json = voice_json.at("model");
        const nlohmann::json source_json =
            model_json.contains("source") && model_json.at("source").is_object()
                ? model_json.at("source")
                : nlohmann::json::object();
        voice_maker.model.name = model_json.value("name", std::string("qwen3-tts"));
        voice_maker.model.source_path = source_json.value("path", std::string{});
        voice_maker.model.source_node_name = source_json.value("node", std::string{});
        if (source_json.contains("paths") && source_json.at("paths").is_array()) {
          voice_maker.model.source_paths =
              source_json.at("paths").get<std::vector<std::string>>();
        }
        if (voice_maker.model.source_paths.empty() &&
            !voice_maker.model.source_path.empty()) {
          voice_maker.model.source_paths.push_back(voice_maker.model.source_path);
        }
        voice_maker.model.mount_path =
            model_json.value("mount_path", std::string("/models/qwen3-tts"));
        voice_maker.model.env_var =
            model_json.value("env", std::string("QWEN3_TTS_MODEL_PATH"));
        voice_maker.model.required = model_json.value("required", true);
      }
      state_.voice_maker = std::move(voice_maker);
    }
  }
  if (features_json_.contains("secured_connection") &&
      features_json_.at("secured_connection").is_object()) {
    const auto& secured_json = features_json_.at("secured_connection");
    if (secured_json.value("enabled", false)) {
      SecuredConnectionFeatureSpec secured_connection;
      secured_connection.enabled = true;
      if (secured_json.contains("user_ids") && secured_json.at("user_ids").is_array()) {
        secured_connection.user_ids =
            secured_json.at("user_ids").get<std::vector<std::string>>();
      }
      state_.secured_connection = std::move(secured_connection);
      state_.protected_plane = true;
    }
  }
}

void DesiredStateV2Renderer::RenderHooks() {
  if (!value_.contains("hooks") || !value_.at("hooks").is_object()) {
    return;
  }
  const auto& hooks = value_.at("hooks");
  if (hooks.contains("post_deploy_script") && !hooks.at("post_deploy_script").is_null()) {
    state_.post_deploy_script =
        StripBundleRefPrefix(hooks.at("post_deploy_script").get<std::string>());
  }
}

void DesiredStateV2Renderer::RenderModel() {
  if (!value_.contains("model") || !value_.at("model").is_object()) {
    return;
  }

  BootstrapModelSpec model;
  const auto& model_json = value_.at("model");
  if (model_json.contains("source") && model_json.at("source").is_object()) {
    const auto& source = model_json.at("source");
    const std::string source_type = source.value("type", "");
    if (source_type == "catalog" || source_type == "huggingface" ||
        source_type == "library") {
      model.model_id = source.value("ref", "");
    } else if (source_type == "local") {
      model.model_id = source.value("ref", source.value("path", ""));
      if (source.contains("path") && source.at("path").is_string()) {
        model.local_path = source.at("path").get<std::string>();
      }
    } else if (source_type == "url") {
      model.model_id = source.value("ref", "");
      if (source.contains("url") && source.at("url").is_string()) {
        model.source_url = source.at("url").get<std::string>();
      }
      if (source.contains("urls") && source.at("urls").is_array()) {
        model.source_urls = source.at("urls").get<std::vector<std::string>>();
      }
    }
  }

  if (model_json.contains("materialization") && model_json.at("materialization").is_object()) {
    const auto& materialization = model_json.at("materialization");
    model.materialization_mode = materialization.value(
        "mode",
        model.local_path.has_value() ? std::string("reference") : std::string("copy"));
    if (materialization.contains("local_path") && materialization.at("local_path").is_string()) {
      model.local_path = materialization.at("local_path").get<std::string>();
    }
    if (materialization.contains("source_node_name") &&
        materialization.at("source_node_name").is_string()) {
      model.source_node_name = materialization.at("source_node_name").get<std::string>();
    }
    if (materialization.contains("source_paths") &&
        materialization.at("source_paths").is_array()) {
      model.source_paths = materialization.at("source_paths").get<std::vector<std::string>>();
    }
    if (materialization.contains("source_format") &&
        materialization.at("source_format").is_string()) {
      model.source_format = materialization.at("source_format").get<std::string>();
    }
    if (materialization.contains("source_quantization") &&
        materialization.at("source_quantization").is_string()) {
      model.source_quantization =
          materialization.at("source_quantization").get<std::string>();
    }
    if (materialization.contains("desired_output_format") &&
        materialization.at("desired_output_format").is_string()) {
      model.desired_output_format =
          materialization.at("desired_output_format").get<std::string>();
    }
    if (materialization.contains("quantization") &&
        materialization.at("quantization").is_string()) {
      model.quantization = materialization.at("quantization").get<std::string>();
    }
    model.keep_source = materialization.value("keep_source", model.keep_source);
    if (materialization.contains("writeback") &&
        materialization.at("writeback").is_object()) {
      const auto& writeback = materialization.at("writeback");
      model.writeback_enabled = writeback.value("enabled", model.writeback_enabled);
      model.writeback_if_missing = writeback.value("if_missing", model.writeback_if_missing);
      if (writeback.contains("target_node_name") &&
          writeback.at("target_node_name").is_string()) {
        model.writeback_target_node_name =
            writeback.at("target_node_name").get<std::string>();
      }
    }
  }

  if (!model_json.value("served_model_name", std::string{}).empty()) {
    model.served_model_name = model_json.at("served_model_name").get<std::string>();
  }
  if (model_json.contains("target_filename") && model_json.at("target_filename").is_string()) {
    model.target_filename = model_json.at("target_filename").get<std::string>();
  }
  if (model_json.contains("sha256") && model_json.at("sha256").is_string()) {
    model.sha256 = model_json.at("sha256").get<std::string>();
  }
  state_.bootstrap_model = std::move(model);
}

void DesiredStateV2Renderer::RenderInteraction() {
  if (!value_.contains("interaction") || !value_.at("interaction").is_object()) {
    return;
  }

  const auto& interaction_json = value_.at("interaction");
  InteractionSettings interaction =
      StateJsonSettingsCodecs::InteractionSettingsFromJson(interaction_json);
  if (interaction.default_response_language.empty()) {
    interaction.default_response_language = "en";
  }
  if (interaction.supported_response_languages.empty()) {
    interaction.supported_response_languages = {"en", "es", "pt", "zh"};
  }
  if (!interaction.completion_policy.has_value()) {
    interaction.completion_policy = DefaultCompletionPolicy();
  }
  if (!interaction.long_completion_policy.has_value()) {
    interaction.long_completion_policy = DefaultLongCompletionPolicy();
  }
  state_.interaction = std::move(interaction);
}

void DesiredStateV2Renderer::RenderRuntime() {
  const auto& runtime_json = value_.at("runtime");
  state_.inference.runtime_engine = runtime_json.value("engine", std::string("llama.cpp"));
  state_.inference.gpu_backend =
      runtime_json.value("gpu_backend", state_.inference.gpu_backend);
  state_.inference.gpu_backend_by_node =
      runtime_json.value("gpu_backend_by_node", nlohmann::json::object())
          .get<std::map<std::string, std::string>>();
  state_.inference.infer_backend_images =
      infer_json_.value("backend_images", nlohmann::json::object())
          .get<std::map<std::string, std::string>>();
  state_.inference.worker_backend_images =
      worker_json_.value("backend_images", nlohmann::json::object())
          .get<std::map<std::string, std::string>>();
  state_.inference.data_parallel_mode =
      runtime_json.value("data_parallel_mode", state_.inference.data_parallel_mode);
  state_.inference.data_parallel_lb_mode =
      runtime_json.value("data_parallel_lb_mode", state_.inference.data_parallel_lb_mode);
  // llama.cpp planes are replicas and have no distributed backend.
  state_.inference.distributed_backend =
      state_.inference.runtime_engine == "llama.cpp"
          ? std::string{}
          : runtime_json.value("distributed_backend", std::string("mp"));
  state_.inference.worker_selection_policy = "prefer-free-then-share";
  state_.inference.net_if = "eth0";
  state_.inference.models_root = "/naim/shared/models";
  state_.inference.model_cache_dir = "/naim/shared/models/cache";
  state_.inference.runtime_log_dir = "/naim/shared/logs/infer";
  state_.inference.max_model_len =
      runtime_json.value("max_model_len", state_.inference.max_model_len);
  state_.inference.llama_ctx_size =
      runtime_json.value("llama_ctx_size", state_.inference.llama_ctx_size);
  state_.inference.max_num_seqs =
      runtime_json.value("max_num_seqs", state_.inference.max_num_seqs);
  state_.inference.max_num_batched_tokens = runtime_json.value(
      "max_num_batched_tokens", state_.inference.max_num_batched_tokens);
  state_.inference.gpu_memory_utilization =
      runtime_json.value("gpu_memory_utilization", state_.inference.gpu_memory_utilization);
  state_.inference.kv_cache_memory_bytes =
      runtime_json.value("kv_cache_memory_bytes", state_.inference.kv_cache_memory_bytes);
  state_.inference.tensor_parallel_size =
      runtime_json.value("tensor_parallel_size", state_.inference.tensor_parallel_size);
  state_.inference.pipeline_parallel_size =
      runtime_json.value("pipeline_parallel_size", state_.inference.pipeline_parallel_size);
  state_.inference.enable_expert_parallel =
      runtime_json.value("enable_expert_parallel", state_.inference.enable_expert_parallel);
  state_.inference.enforce_eager =
      runtime_json.value("enforce_eager", state_.inference.enforce_eager);
  state_.inference.dtype =
      runtime_json.value("dtype", state_.inference.dtype);
  state_.inference.tokenizer_mode =
      runtime_json.value("tokenizer_mode", state_.inference.tokenizer_mode);
  if (runtime_json.contains("quantization") && !runtime_json.at("quantization").is_null()) {
    state_.inference.quantization = runtime_json.at("quantization").get<std::string>();
  }
  if (runtime_json.contains("quantization_config") &&
      !runtime_json.at("quantization_config").is_null()) {
    state_.inference.quantization_config =
        runtime_json.at("quantization_config").get<std::string>();
  }
  state_.inference.kv_cache_dtype =
      runtime_json.value("kv_cache_dtype", state_.inference.kv_cache_dtype);
  state_.inference.calculate_kv_scales =
      runtime_json.value("calculate_kv_scales", state_.inference.calculate_kv_scales);
  state_.inference.enable_prefix_caching =
      runtime_json.value("enable_prefix_caching", state_.inference.enable_prefix_caching);
  state_.inference.prefix_match_unit =
      runtime_json.value("prefix_match_unit", state_.inference.prefix_match_unit);
  if (runtime_json.contains("speculative_config") &&
      runtime_json.at("speculative_config").is_object()) {
    state_.inference.speculative_config_json =
        runtime_json.at("speculative_config").dump();
  }
  if (runtime_json.contains("compilation_config") &&
      runtime_json.at("compilation_config").is_object()) {
    state_.inference.compilation_config_json =
        runtime_json.at("compilation_config").dump();
  }
  state_.inference.reasoning_parser =
      runtime_json.value("reasoning_parser", state_.inference.reasoning_parser);
  state_.inference.reasoning_end_text = runtime_json.value(
      "reasoning_end_text", state_.inference.reasoning_end_text);
  state_.inference.tool_call_parser =
      runtime_json.value("tool_call_parser", state_.inference.tool_call_parser);
  state_.inference.enable_auto_tool_choice =
      runtime_json.value("enable_auto_tool_choice", state_.inference.enable_auto_tool_choice);
  state_.inference.language_model_only =
      runtime_json.value("language_model_only", state_.inference.language_model_only);
  state_.inference.vllm_fp8_scale_artifact =
      runtime_json.value("vllm_fp8_scale_artifact", state_.inference.vllm_fp8_scale_artifact);
  state_.inference.vllm_fp8_scale_policy =
      runtime_json.value("vllm_fp8_scale_policy", state_.inference.vllm_fp8_scale_policy);
  state_.inference.vllm_tuned_config_folder =
      runtime_json.value("vllm_tuned_config_folder", state_.inference.vllm_tuned_config_folder);
  state_.inference.moe_backend =
      runtime_json.value("moe_backend", state_.inference.moe_backend);
  state_.inference.attention_backend =
      runtime_json.value("attention_backend", state_.inference.attention_backend);
  state_.inference.gdn_prefill_backend =
      runtime_json.value("gdn_prefill_backend", state_.inference.gdn_prefill_backend);
  state_.inference.flashinfer_sampler =
      runtime_json.value("flashinfer_sampler", state_.inference.flashinfer_sampler);
  state_.inference.flashinfer_autotune =
      runtime_json.value("flashinfer_autotune", state_.inference.flashinfer_autotune);
  state_.inference.trust_remote_code =
      runtime_json.value("trust_remote_code", state_.inference.trust_remote_code);
  state_.inference.reasoning_parser =
      runtime_json.value("reasoning_parser", state_.inference.reasoning_parser);
  state_.inference.reasoning_end_text = runtime_json.value(
      "reasoning_end_text", state_.inference.reasoning_end_text);
  state_.inference.tool_call_parser =
      runtime_json.value("tool_call_parser", state_.inference.tool_call_parser);
  state_.inference.enable_auto_tool_choice =
      runtime_json.value("enable_auto_tool_choice", state_.inference.enable_auto_tool_choice);
  state_.inference.language_model_only =
      runtime_json.value("language_model_only", state_.inference.language_model_only);

  const nlohmann::json network_json =
      value_.contains("network") && value_.at("network").is_object() ? value_.at("network")
                                                                      : nlohmann::json::object();
  state_.gateway.listen_host = network_json.value("listen_host", std::string("0.0.0.0"));
  state_.gateway.listen_port = network_json.value("gateway_port", state_.gateway.listen_port);
  state_.gateway.server_name = network_json.value("server_name", state_.gateway.server_name);
  state_.inference.api_port = network_json.value("inference_port", state_.inference.api_port);
  state_.inference.rendezvous_port =
      network_json.value("rendezvous_port", state_.inference.rendezvous_port);
  NormalizeInferenceSettings();
}

// The plane services run on the execution node. placement.services can put a
// service, and placement.worker_nodes a worker, on another node.
void DesiredStateV2Renderer::RenderNodes() {
  std::vector<std::string> node_names;
  constexpr std::string_view kNodePrefix = "node:";
  if (state_.placement_target.has_value() &&
      state_.placement_target->rfind(kNodePrefix, 0) == 0) {
    node_names.push_back(state_.placement_target->substr(kNodePrefix.size()));
  } else {
    node_names.push_back("local-hostd");
  }
  const auto add_node = [&](const std::string& name) {
    if (std::find(node_names.begin(), node_names.end(), name) == node_names.end()) {
      node_names.push_back(name);
    }
  };
  for (const auto& node_name : WorkerNodesJson()) {
    add_node(node_name.get<std::string>());
  }
  for (const auto& [service, node_name] : ServiceNodesJson().items()) {
    (void)service;
    add_node(node_name.get<std::string>());
  }
  for (const auto& node_name : node_names) {
    NodeInventory node;
    node.name = node_name;
    node.platform = "linux";
    node.execution_mode = HostExecutionMode::Mixed;
    state_.nodes.push_back(std::move(node));
  }
}

void DesiredStateV2Renderer::RenderWorkerGroup() {
  state_.inference.primary_infer_node = InferEnabled() ? ResolveInferNodeName() : DefaultNodeName();
  state_.worker_group.group_id = state_.plane_name + "-workers";
  state_.worker_group.infer_instance_name = InferEnabled() ? BuildInferInstanceName() : "";
  state_.worker_group.distributed_backend = state_.inference.distributed_backend;
  state_.worker_group.rendezvous_host = state_.worker_group.infer_instance_name;
  state_.worker_group.rendezvous_port = state_.inference.rendezvous_port;
  state_.worker_group.expected_workers = ExpectedWorkers();
  state_.worker_group.worker_selection_policy = "prefer-free-then-share";
  state_.inference.worker_group_id = state_.worker_group.group_id;
}

void DesiredStateV2Renderer::RenderSharedDisk() {
  std::set<std::string> shared_disk_nodes;
  shared_disk_nodes.insert(SharedDiskNodeName());
  for (const auto& node : state_.nodes) {
    shared_disk_nodes.insert(node.name);
  }

  for (const auto& node_name : shared_disk_nodes) {
    DiskSpec plane_shared_disk;
    plane_shared_disk.name = state_.plane_shared_disk_name;
    plane_shared_disk.kind = DiskKind::PlaneShared;
    plane_shared_disk.plane_name = state_.plane_name;
    plane_shared_disk.owner_name = state_.plane_name;
    plane_shared_disk.node_name = node_name;
    plane_shared_disk.host_path = BuildPlaneSharedHostPath();
    plane_shared_disk.container_path = "/naim/shared";
    plane_shared_disk.size_gb = resources_json_.value("shared_disk_gb", kDefaultSharedDiskSizeGb);
    state_.disks.push_back(std::move(plane_shared_disk));
  }
}

void DesiredStateV2Renderer::RenderInferInstance() {
  if (!InferEnabled()) {
    return;
  }

  // llama.cpp: one gateway infer and one llama-server infer for each replica.
  const int infer_count =
      state_.inference.runtime_engine == "llama.cpp" ? InferReplicaCount() + 1 : 1;
  std::vector<InstanceSpec> rendered_infers;
  rendered_infers.reserve(infer_count);

  for (int infer_index = 0; infer_index < infer_count; ++infer_index) {
    InstanceSpec infer;
    const bool has_private_storage = HasExplicitPrivateStorage(infer_json_);
    infer.name = BuildInferInstanceName(infer_index);
    infer.role = InstanceRole::Infer;
    infer.plane_name = state_.plane_name;
    infer.node_name = ResolveInferNodeName(infer_index);
    infer.image = NodeBackendImage(
        state_.inference,
        state_.inference.infer_backend_images,
        infer.node_name,
        infer_json_.value(
            "image",
            state_.inference.runtime_engine == "vllm" ? std::string("naim/vllm-runtime:dev")
                                                      : std::string("naim/infer-runtime:dev")));
    infer.command =
        BuildCommandFromStartSpec(infer_json_.value("start", nlohmann::json::object()),
                                  "/runtime/bin/naim-inferctl container-boot");
    infer.private_disk_name =
        has_private_storage && InstanceNeedsPrivateDisk(infer.role) ? infer.name + "-private" : "";
    infer.shared_disk_name =
        InstanceNeedsSharedDiskMount(infer.role) ? state_.plane_shared_disk_name : "";
    infer.private_disk_size_gb = has_private_storage
                                     ? ExtractPrivateDiskSizeGb(
                                           infer_json_, kDefaultInferPrivateDiskSizeGb)
                                     : 0;
    infer.environment = {
        {"NAIM_PLANE_NAME", state_.plane_name},
        {"NAIM_INSTANCE_NAME", infer.name},
        {"NAIM_INSTANCE_ROLE", "infer"},
        {"NAIM_INSTANCE_SUBROLE",
         infer_index == 0 && infer_count > 1 ? "aggregator" : "infer"},
        {"NAIM_NODE_NAME", infer.node_name},
        {"NAIM_INFER_RUNTIME_BACKEND", DefaultInferRuntimeBackend()},
        {"NAIM_LLAMA_RUNTIME_FLAVOR", LlamaRuntimeFlavor(state_)},
        {"NAIM_CONTROLLER_URL", "http://controller.internal:18080"},
        {"NAIM_CONTROL_ROOT", state_.control_root},
        {"NAIM_INFER_RUNTIME_CONFIG",
         InferRuntimeConfigControlPath(state_.control_root, infer.name)},
        {"NAIM_INFERENCE_PORT", std::to_string(BuildInferApiPort(infer_index))},
        {"NAIM_GATEWAY_PORT", std::to_string(BuildInferGatewayPort(infer_index))},
        {"NAIM_LLAMA_PORT", std::to_string(BuildInferLlamaPort(infer_index))},
        {"NAIM_SHARED_DISK_PATH", "/naim/shared"},
    };
    if (!infer.private_disk_name.empty()) {
      infer.environment["NAIM_PRIVATE_DISK_PATH"] = "/naim/private";
    }
    if (infer_json_.contains("env") && infer_json_.at("env").is_object()) {
      const auto custom_env = infer_json_.at("env").get<std::map<std::string, std::string>>();
      for (const auto& [key, value] : custom_env) {
        infer.environment[key] = value;
      }
    }
    infer.labels = {
        {"naim.plane", state_.plane_name},
        {"naim.role", "infer"},
        {"naim.subrole", infer_index == 0 && infer_count > 1 ? "aggregator" : "infer"},
        {"naim.node", infer.node_name},
    };
    if (infer_json_.contains("publish") && infer_json_.at("publish").is_array()) {
      for (const auto& port_json : infer_json_.at("publish")) {
        infer.published_ports.push_back(PublishedPort{
            port_json.value("host_ip", std::string("127.0.0.1")),
            port_json.value("host_port", 0),
            port_json.value("container_port", 0),
        });
      }
    }
    if (infer_index > 0 && !state_.inference.speculative_config_json.empty() &&
        nlohmann::json::parse(state_.inference.speculative_config_json).value("method", "") ==
            "auto") {
      infer.labels["naim.draft-replica-index"] = std::to_string(infer_index - 1);
    }
    infer_names_.push_back(infer.name);
    rendered_infers.push_back(std::move(infer));
  }

  if (rendered_infers.size() > 1 &&
      rendered_infers.front().environment.count("NAIM_REPLICA_UPSTREAMS") == 0) {
    rendered_infers.front().environment["NAIM_REPLICA_UPSTREAMS"] =
        BuildReplicaUpstreams(rendered_infers);
  }

  for (const auto& infer : rendered_infers) {
    state_.instances.push_back(infer);

    if (!infer.private_disk_name.empty()) {
      DiskSpec infer_private_disk;
      infer_private_disk.name = infer.private_disk_name;
      infer_private_disk.kind = DiskKind::InferPrivate;
      infer_private_disk.plane_name = state_.plane_name;
      infer_private_disk.owner_name = infer.name;
      infer_private_disk.node_name = infer.node_name;
      infer_private_disk.host_path = BuildInstancePrivateHostPath(infer.name);
      infer_private_disk.container_path =
          ExtractPrivateMountPath(infer_json_, "/naim/private");
      infer_private_disk.size_gb = infer.private_disk_size_gb;
      state_.disks.push_back(std::move(infer_private_disk));
    }
  }
}

void DesiredStateV2Renderer::RenderWorkerInstances() {
  const int total_workers = WorkerCount();

  for (int worker_index = 0; worker_index < total_workers; ++worker_index) {
    InstanceSpec worker;
    worker.name = BuildWorkerName(worker_index, total_workers);
    worker.role = InstanceRole::Worker;
    worker.plane_name = state_.plane_name;
    worker.node_name = ResolveWorkerNodeName(worker_index);
    worker.gpu_device = ResolveWorkerGpuDevice(worker_index);
    worker.image = NodeBackendImage(
        state_.inference,
        state_.inference.worker_backend_images,
        worker.node_name,
        worker_json_.value(
            "image",
            state_.inference.runtime_engine == "vllm" ? std::string("naim/vllm-runtime:dev")
                                                      : std::string("naim/worker-runtime:dev")));
    const std::string default_worker_command =
        state_.inference.runtime_engine == "vllm"
            ? std::string("/runtime/bin/naim-inferctl vllm-worker")
            : std::string("/runtime/bin/naim-workerd");
    worker.command =
        BuildCommandFromStartSpec(worker_json_.value("start", nlohmann::json::object()),
                                  default_worker_command);
    worker.private_disk_name = worker.name + "-private";
    worker.shared_disk_name = state_.plane_shared_disk_name;
    worker.placement_mode =
        ParsePlacementMode(worker_resources_json_.value("placement_mode", std::string("auto")));
    worker.share_mode =
        ParseGpuShareMode(worker_resources_json_.value("share_mode", std::string("exclusive")));
    worker.gpu_fraction = worker_resources_json_.value("gpu_fraction", 1.0);
    worker.memory_cap_mb = worker_resources_json_.contains("memory_cap_mb")
                               ? std::optional<int>(worker_resources_json_.at("memory_cap_mb").get<int>())
                               : std::nullopt;
    worker.private_disk_size_gb =
        ExtractPrivateDiskSizeGb(worker_json_, kDefaultWorkerPrivateDiskSizeGb);
    worker.environment = {
        {"NAIM_PLANE_NAME", state_.plane_name},
        {"NAIM_INSTANCE_NAME", worker.name},
        {"NAIM_INSTANCE_ROLE", "worker"},
        {"NAIM_NODE_NAME", worker.node_name},
        {"NAIM_WORKER_BOOT_MODE", DefaultWorkerBootMode()},
        {"NAIM_INFER_INSTANCE_NAME", InferInstanceNameForWorker(worker_index)},
        {"NAIM_CONTROL_ROOT", state_.control_root},
        {"NAIM_DISTRIBUTED_BACKEND", state_.inference.distributed_backend},
        {"NAIM_LLAMA_RUNTIME_FLAVOR", LlamaRuntimeFlavor(state_)},
        {"NAIM_SHARED_DISK_PATH", "/naim/shared"},
        {"NAIM_PRIVATE_DISK_PATH", "/naim/private"},
        {"NAIM_WORKER_RUNTIME_STATUS_PATH", "/naim/private/worker-runtime-status.json"},
    };
    if (state_.inference.runtime_engine == "vllm" &&
        state_.inference.distributed_backend == "ray") {
      worker.environment["NAIM_VLLM_RAY_ADDRESS"] =
          BuildInferInstanceName() + ":" + std::to_string(state_.inference.rendezvous_port);
      worker.environment["NAIM_VLLM_RAY_PORT"] =
          std::to_string(state_.inference.rendezvous_port);
    }
    if (worker_json_.contains("env") && worker_json_.at("env").is_object()) {
      const auto custom_env = worker_json_.at("env").get<std::map<std::string, std::string>>();
      for (const auto& [key, value] : custom_env) {
        worker.environment[key] = value;
      }
    }
    worker.labels = {
        {"naim.plane", state_.plane_name},
        {"naim.role", "worker"},
        {"naim.node", worker.node_name},
    };
    // The worker holds the GPU of the plane; the infer process uses it.
    worker.labels["naim.resource.role"] = "gpu-slot";
    if (worker_json_.contains("publish") && worker_json_.at("publish").is_array()) {
      for (const auto& port_json : worker_json_.at("publish")) {
        worker.published_ports.push_back(PublishedPort{
            port_json.value("host_ip", std::string("127.0.0.1")),
            port_json.value("host_port", 0),
            port_json.value("container_port", 0),
        });
      }
    }
    state_.instances.push_back(worker);

    if (state_.inference.runtime_engine == "llama.cpp" ||
        state_.inference.runtime_engine == "vllm") {
      WorkerGroupMemberSpec member;
      member.name = worker.name;
      member.infer_instance_name = InferInstanceNameForWorker(worker_index);
      member.node_name = worker.node_name;
      member.gpu_device = worker.gpu_device.value_or("");
      member.rank = worker_index;
      member.replica_group_id = member.infer_instance_name.empty() ? worker.name : member.infer_instance_name;
      const int replica_groups = std::max(1, InferReplicaCount());
      const int workers_per_replica = std::max(1, total_workers / replica_groups);
      member.replica_index = std::min(replica_groups - 1, worker_index / workers_per_replica);
      member.replica_size = workers_per_replica;
      member.replica_leader = (worker_index % workers_per_replica) == 0;
      member.data_parallel_rank = member.replica_index;
      member.data_parallel_size = replica_groups;
      member.data_parallel_size_local = 1;
      member.data_parallel_start_rank = member.replica_index;
      member.data_parallel_api_endpoint = false;
      member.gpu_fraction = worker.gpu_fraction;
      member.share_mode = worker.share_mode;
      member.priority = worker.priority;
      member.preemptible = worker.preemptible;
      member.memory_cap_mb = worker.memory_cap_mb;
      member.enabled = true;
      member.leader = member.replica_leader && member.replica_index == 0;
      state_.worker_group.members.push_back(std::move(member));
    }

    DiskSpec worker_private_disk;
    worker_private_disk.name = worker.private_disk_name;
    worker_private_disk.kind = DiskKind::WorkerPrivate;
    worker_private_disk.plane_name = state_.plane_name;
    worker_private_disk.owner_name = worker.name;
    worker_private_disk.node_name = worker.node_name;
    worker_private_disk.host_path = BuildInstancePrivateHostPath(worker.name);
    worker_private_disk.container_path =
        ExtractPrivateMountPath(worker_json_, "/naim/private");
    worker_private_disk.size_gb = worker.private_disk_size_gb;
    state_.disks.push_back(std::move(worker_private_disk));
  }
}

void DesiredStateV2Renderer::RenderAppInstance() {
  if (apps_json_.empty()) {
    return;
  }

  const bool has_primary_field = std::any_of(
      apps_json_.begin(),
      apps_json_.end(),
      [](const nlohmann::json& app_json) {
        return app_json.contains("primary");
      });
  for (std::size_t index = 0; index < apps_json_.size(); ++index) {
    const auto& app_entry = apps_json_.at(index);
    if (!app_entry.value("enabled", true)) {
      continue;
    }

    const bool primary = app_entry.value("primary", false) || (!has_primary_field && index == 0);
    const std::string app_name =
        app_entry.value("name", primary ? std::string("primary")
                                        : "app-" + std::to_string(index));

    InstanceSpec app;
    app.name = BuildAppInstanceName(app_name, primary);
    app.role = InstanceRole::App;
    app.plane_name = state_.plane_name;
    app.node_name = ResolveAppNodeName();
    app.image = app_entry.value("image", std::string{});
    if (app_entry.contains("memory_limit_mb")) {
      app.memory_limit_mb = app_entry.at("memory_limit_mb").get<int>();
    }
    if (app_entry.contains("memory_swap_limit_mb")) {
      app.memory_swap_limit_mb = app_entry.at("memory_swap_limit_mb").get<int>();
    }
    if (app_entry.contains("start") && app_entry.at("start").is_object()) {
      const auto& start = app_entry.at("start");
      const auto start_type = start.value("type", std::string("command"));
      if (start_type == "script") {
        app.command = BuildAppCommandFromScriptRef(start.value("script_ref", std::string{}));
      } else {
        app.command = start.value("command", std::string{});
      }
    }
    app.private_disk_name = app.name + "-private";
    app.shared_disk_name = state_.plane_shared_disk_name;
    if (!infer_names_.empty()) {
      app.depends_on.push_back(infer_names_.front());
    }
    if (state_.voice_listener.has_value() && state_.voice_listener->enabled) {
      app.depends_on.push_back(BuildVoiceModuleInstanceName());
      app.environment["NAIM_VOICE_LISTENER_BASE"] =
          "http://" + BuildVoiceModuleInstanceName() + ":" +
          std::to_string(kVoiceModuleContainerPort) + "/v1";
      app.environment["NAIM_VOICE_LISTENER_WAKE_PHRASE"] = state_.voice_listener->wake_phrase;
    }
    if (state_.voice_maker.has_value() && state_.voice_maker->enabled) {
      app.depends_on.push_back(BuildVoiceMakerInstanceName());
      app.environment["NAIM_VOICE_MAKER_BASE"] =
          "http://" + BuildVoiceMakerInstanceName() + ":" +
          std::to_string(kVoiceMakerContainerPort) + "/v1";
    }
    if (app_entry.contains("env") && app_entry.at("env").is_object()) {
      const auto app_env = app_entry.at("env").get<std::map<std::string, std::string>>();
      app.environment.insert(app_env.begin(), app_env.end());
    }
    app.environment["NAIM_APP_NAME"] = app_name;
    app.environment["NAIM_APP_PRIMARY"] = primary ? "true" : "false";
    if (app_name == "maglev-service") {
      const auto maglev_service_json =
          features_json_.contains("maglev_service") && features_json_.at("maglev_service").is_object()
              ? features_json_.at("maglev_service")
              : nlohmann::json::object();
      const std::string model_base_url =
          !infer_names_.empty()
              ? "http://" + infer_names_.front() + ":" + std::to_string(state_.inference.api_port) + "/v1"
              : "";
      app.environment["MAGLEV_SERVICE_MODE"] = "discovery-helper";
      app.environment["MAGLEV_SERVICE_SCHEMA"] = "maglev.service.discovery.v1";
      app.environment["MAGLEV_SERVICE_PLANE_NAME"] = state_.plane_name;
      app.environment["MAGLEV_SERVICE_MODEL_BASE_URL"] =
          maglev_service_json.value("model_base_url", model_base_url);
      app.environment["MAGLEV_SERVICE_SERVED_MODEL_NAME"] =
          state_.bootstrap_model.has_value() && state_.bootstrap_model->served_model_name.has_value()
              ? *state_.bootstrap_model->served_model_name
              : state_.plane_name;
      app.environment["MAGLEV_SERVICE_CONTEXT_WINDOW"] =
          std::to_string(state_.inference.max_model_len);
      app.environment["MAGLEV_SERVICE_MODEL_FAMILY"] =
          maglev_service_json.value("model_family", std::string{});
      app.environment["MAGLEV_SERVICE_RUNTIME_PROFILE"] =
          maglev_service_json.value("runtime_profile", state_.inference.runtime_engine);
      app.environment["MAGLEV_SERVICE_LANGUAGE_MODEL_ONLY"] =
          state_.inference.language_model_only ? "true" : "false";
      app.environment["MAGLEV_SERVICE_REASONING_PARSER"] = state_.inference.reasoning_parser;
      app.environment["MAGLEV_SERVICE_TOOL_CALL_PARSER"] = state_.inference.tool_call_parser;
      app.environment["MAGLEV_SERVICE_TOOL_AUTO_CHOICE"] =
          state_.inference.enable_auto_tool_choice ? "true" : "false";
      app.environment["MAGLEV_SERVICE_MODALITIES"] =
          maglev_service_json.value("modalities", std::string("text"));
      app.environment["MAGLEV_SERVICE_ACTIVE_MODALITIES"] =
          maglev_service_json.value("active_modalities", std::string("text"));
      app.environment["MAGLEV_SERVICE_VISION_AVAILABLE"] =
          maglev_service_json.value("vision_available", false) ? "true" : "false";
      app.environment["MAGLEV_SERVICE_VISION_ENABLED"] =
          maglev_service_json.value("vision_enabled", false) ? "true" : "false";
      app.environment["MAGLEV_SERVICE_IMAGE_PAYLOAD_LIMIT_BYTES"] =
          std::to_string(maglev_service_json.value("image_payload_limit_bytes", 0));
      app.environment["MAGLEV_SERVICE_VIDEO_PAYLOAD_LIMIT_BYTES"] =
          std::to_string(maglev_service_json.value("video_payload_limit_bytes", 0));
      app.environment["MAGLEV_SERVICE_VISUAL_CONTEXT_WINDOW"] =
          std::to_string(maglev_service_json.value("visual_context_window", 0));
      app.environment["MAGLEV_SERVICE_DISCOVERY_TTL_SECONDS"] =
          std::to_string(maglev_service_json.value("ttl_seconds", 120));
      app.environment["MAGLEV_SERVICE_STATE_PATH"] = "/naim/private/discovery-state.json";
      app.environment["MAGLEV_SERVICE_CONTROL_ROOT"] = state_.control_root;
    }
    if (app_entry.contains("models") && app_entry.at("models").is_array()) {
      for (const auto& model_entry : app_entry.at("models")) {
        const auto& source = model_entry.at("source");
        AppModelMountSpec model_mount;
        model_mount.name = model_entry.value("name", std::string{});
        model_mount.source_path = source.value("path", std::string{});
        model_mount.source_node_name = source.value("node", std::string{});
        if (source.contains("paths") && source.at("paths").is_array()) {
          model_mount.source_paths = source.at("paths").get<std::vector<std::string>>();
        }
        if (model_mount.source_paths.empty()) {
          model_mount.source_paths.push_back(model_mount.source_path);
        }
        model_mount.mount_path = model_entry.value("mount_path", std::string{});
        model_mount.env_var = model_entry.value("env", std::string{});
        model_mount.required = model_entry.value("required", true);
        model_mount.host_path = BuildAppModelHostPath(
            app.name,
            model_mount.name,
            model_mount.mount_path,
            model_mount.source_path);
        if (!model_mount.env_var.empty()) {
          app.environment[model_mount.env_var] = model_mount.mount_path;
        }
        app.app_model_mounts.push_back(std::move(model_mount));
      }
    }
    app.labels = {
        {"naim.plane", state_.plane_name},
        {"naim.role", "app"},
        {"naim.node", app.node_name},
        {"naim.app_name", app_name},
        {"naim.app_primary", primary ? "true" : "false"},
    };
    if (app_entry.contains("publish") && app_entry.at("publish").is_array()) {
      for (const auto& port_json : app_entry.at("publish")) {
        app.published_ports.push_back(PublishedPort{
            port_json.value("host_ip", std::string("127.0.0.1")),
            port_json.value("host_port", 0),
            port_json.value("container_port", 0),
        });
      }
    }
    if (primary) {
      ApplyExternalAppHostMetadata(&app, "app");
    }

    const int app_private_disk_size_gb =
        ExtractPrivateDiskSizeGb(app_entry, kDefaultAppPrivateDiskSizeGb);
    const std::string app_private_mount_path =
        ExtractPrivateMountPath(app_entry, "/naim/private");
    app.private_disk_size_gb = app_private_disk_size_gb;
    state_.instances.push_back(app);

    DiskSpec app_private_disk;
    app_private_disk.name = app.private_disk_name;
    app_private_disk.kind = DiskKind::AppPrivate;
    app_private_disk.plane_name = state_.plane_name;
    app_private_disk.owner_name = app.name;
    app_private_disk.node_name = app.node_name;
    app_private_disk.host_path = BuildInstancePrivateHostPath(app.name);
    app_private_disk.container_path = app_private_mount_path;
    app_private_disk.size_gb = app_private_disk_size_gb;
    state_.disks.push_back(std::move(app_private_disk));
  }
}

void DesiredStateV2Renderer::RenderSkillsInstance() {
  if (!skills_json_.value("enabled", false)) {
    return;
  }

  InstanceSpec skills;
  skills.name = BuildSkillsInstanceName();
  skills.role = InstanceRole::Skills;
  skills.plane_name = state_.plane_name;
  skills.node_name = ResolveServiceNodeName("skills", ResolveAppNodeName());
  skills.image = skills_json_.value("image", std::string("naim/skills-runtime:dev"));
  skills.command =
      BuildCommandFromStartSpec(skills_json_.value("start", nlohmann::json::object()),
                                "/runtime/bin/naim-skillsd");
  skills.private_disk_name = skills.name + "-private";
  skills.shared_disk_name =
      InstanceNeedsSharedDiskMount(skills.role) ? state_.plane_shared_disk_name : "";
  skills.private_disk_size_gb =
      ExtractPrivateDiskSizeGb(skills_json_, kDefaultSkillsPrivateDiskSizeGb);
  skills.environment = {
      {"NAIM_PLANE_NAME", state_.plane_name},
      {"NAIM_INSTANCE_NAME", skills.name},
      {"NAIM_INSTANCE_ROLE", "skills"},
      {"NAIM_NODE_NAME", skills.node_name},
      {"NAIM_PRIVATE_DISK_PATH", "/naim/private"},
      {"NAIM_SKILLS_PORT", std::to_string(kSkillsContainerPort)},
      {"NAIM_SKILLS_DB_PATH", "/naim/private/skills.sqlite"},
      {"NAIM_SKILLS_RUNTIME_STATUS_PATH", "/naim/private/skills-runtime-status.json"},
      {"NAIM_CONTROLLER_URL", "http://controller.internal:18080"},
      {"NAIM_CONTROL_ROOT", state_.control_root},
  };
  if (skills_json_.contains("env") && skills_json_.at("env").is_object()) {
    const auto custom_env = skills_json_.at("env").get<std::map<std::string, std::string>>();
    for (const auto& [key, value] : custom_env) {
      skills.environment[key] = value;
    }
  }
  skills.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "skills"},
      {"naim.node", skills.node_name},
  };
  if (skills_json_.contains("publish") && skills_json_.at("publish").is_array()) {
    for (const auto& port_json : skills_json_.at("publish")) {
      skills.published_ports.push_back(PublishedPort{
          port_json.value("host_ip", std::string("127.0.0.1")),
          port_json.value("host_port", 0),
          port_json.value("container_port", 0),
      });
    }
  }
  if (skills.published_ports.empty()) {
    skills.published_ports.push_back(PublishedPort{
        "127.0.0.1",
        BuildSkillsHostPort(),
        kSkillsContainerPort,
    });
  }
  ApplyExternalAppHostMetadata(&skills, "skills-follow-app");
  state_.instances.push_back(skills);

  DiskSpec skills_private_disk;
  skills_private_disk.name = skills.private_disk_name;
  skills_private_disk.kind = DiskKind::SkillsPrivate;
  skills_private_disk.plane_name = state_.plane_name;
  skills_private_disk.owner_name = skills.name;
  skills_private_disk.node_name = skills.node_name;
  skills_private_disk.host_path = BuildInstancePrivateHostPath(skills.name);
  skills_private_disk.container_path =
      ExtractPrivateMountPath(skills_json_, "/naim/private");
  skills_private_disk.size_gb = skills.private_disk_size_gb;
  state_.disks.push_back(std::move(skills_private_disk));
}

// The program skill executor of the plane. It runs next to skills-<plane>,
// has no disks and gets the plane runtime token from the controller in the
// host assignment, not from the desired state.
void DesiredStateV2Renderer::RenderSkillRunnerInstance() {
  if (!state_.skills.has_value() || !state_.skills->programs_enabled) {
    return;
  }
  const auto skills = std::find_if(
      state_.instances.begin(), state_.instances.end(),
      [](const InstanceSpec& instance) { return instance.role == InstanceRole::Skills; });
  if (skills == state_.instances.end()) {
    throw std::runtime_error("skills.programs requires the skills service");
  }
  InstanceSpec runner;
  runner.name = BuildSkillRunnerInstanceName();
  runner.role = InstanceRole::SkillRunner;
  runner.plane_name = state_.plane_name;
  runner.node_name = skills->node_name;
  runner.image = state_.skills->program_runner_image;
  runner.command = "python3 -m naim_skill_runner serve --host 0.0.0.0 --port " +
                   std::to_string(kSkillRunnerContainerPort);
  runner.memory_limit_mb = kSkillRunnerMemoryLimitMb;
  runner.environment = {
      {"NAIM_PLANE_NAME", state_.plane_name},
      {"NAIM_INSTANCE_NAME", runner.name},
      {"NAIM_INSTANCE_ROLE", "skill-runner"},
      {"NAIM_NODE_NAME", runner.node_name},
      {"NAIM_SKILL_RUNNER_REQUIRE_CGROUP", "1"},
      {"NAIM_SKILL_RUNNER_JOBS", std::to_string(kSkillRunnerJobs)},
  };
  runner.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "skill-runner"},
      {"naim.node", runner.node_name},
  };
  runner.published_ports.push_back(PublishedPort{
      "127.0.0.1",
      BuildSkillRunnerHostPort(),
      kSkillRunnerContainerPort,
  });
  state_.instances.push_back(std::move(runner));
}

void DesiredStateV2Renderer::RenderWebGatewayInstance() {
  if (!browsing_json_.value("enabled", false)) {
    return;
  }

  InstanceSpec browsing;
  browsing.name = BuildWebGatewayInstanceName();
  browsing.role = InstanceRole::Browsing;
  browsing.plane_name = state_.plane_name;
  // The interaction service calls the web gateway by its container name.
  browsing.node_name = ResolveInferNodeName();
  browsing.image =
      browsing_json_.value("image", std::string("naim/webgateway-runtime:dev"));
  browsing.command =
      BuildCommandFromStartSpec(browsing_json_.value("start", nlohmann::json::object()),
                                "/runtime/bin/naim-webgatewayd");
  browsing.private_disk_name = browsing.name + "-private";
  browsing.shared_disk_name =
      InstanceNeedsSharedDiskMount(browsing.role) ? state_.plane_shared_disk_name : "";
  browsing.private_disk_size_gb =
      ExtractPrivateDiskSizeGb(browsing_json_, kDefaultWebGatewayPrivateDiskSizeGb);
  browsing.environment = {
      {"NAIM_PLANE_NAME", state_.plane_name},
      {"NAIM_INSTANCE_NAME", browsing.name},
      {"NAIM_INSTANCE_ROLE", "webgateway"},
      {"NAIM_NODE_NAME", browsing.node_name},
      {"NAIM_PRIVATE_DISK_PATH", "/naim/private"},
      {"NAIM_WEBGATEWAY_PORT", std::to_string(kWebGatewayContainerPort)},
      {"NAIM_WEBGATEWAY_RUNTIME_STATUS_PATH", "/naim/private/webgateway-runtime-status.json"},
      {"NAIM_WEBGATEWAY_STATE_ROOT", "/naim/private/sessions"},
      {"NAIM_WEBGATEWAY_POLICY_JSON",
       browsing_json_.contains("policy") && browsing_json_.at("policy").is_object()
           ? browsing_json_.at("policy").dump()
           : nlohmann::json::object().dump()},
      {"NAIM_CONTROLLER_URL", "http://controller.internal:18080"},
      {"NAIM_CONTROL_ROOT", state_.control_root},
  };
  if (browsing_json_.contains("env") && browsing_json_.at("env").is_object()) {
    const auto custom_env = browsing_json_.at("env").get<std::map<std::string, std::string>>();
    for (const auto& [key, value] : custom_env) {
      browsing.environment[key] = value;
    }
  }
  browsing.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "webgateway"},
      {"naim.node", browsing.node_name},
  };
  if (browsing_json_.contains("publish") && browsing_json_.at("publish").is_array()) {
    for (const auto& port_json : browsing_json_.at("publish")) {
      browsing.published_ports.push_back(PublishedPort{
          port_json.value("host_ip", std::string("127.0.0.1")),
          port_json.value("host_port", 0),
          port_json.value("container_port", 0),
      });
    }
  }
  if (browsing.published_ports.empty()) {
    browsing.published_ports.push_back(PublishedPort{
        "127.0.0.1",
        BuildWebGatewayHostPort(),
        kWebGatewayContainerPort,
    });
  }
  state_.instances.push_back(browsing);

  DiskSpec browsing_private_disk;
  browsing_private_disk.name = browsing.private_disk_name;
  browsing_private_disk.kind = DiskKind::BrowsingPrivate;
  browsing_private_disk.plane_name = state_.plane_name;
  browsing_private_disk.owner_name = browsing.name;
  browsing_private_disk.node_name = browsing.node_name;
  browsing_private_disk.host_path = BuildInstancePrivateHostPath(browsing.name);
  browsing_private_disk.container_path =
      ExtractPrivateMountPath(browsing_json_, "/naim/private");
  browsing_private_disk.size_gb = browsing.private_disk_size_gb;
  state_.disks.push_back(std::move(browsing_private_disk));
}

void DesiredStateV2Renderer::RenderVoiceModuleInstance() {
  if (!state_.voice_listener.has_value() || !state_.voice_listener->enabled) {
    return;
  }

  const auto& config = *state_.voice_listener;
  const bool gpu_enabled = VoiceModuleGpuEnabled();
  const auto voice_gpu_host = gpu_enabled ? SelectVoiceGpuHost(state_) : std::nullopt;
  if (gpu_enabled && !voice_gpu_host.has_value()) {
    throw std::runtime_error(
        "desired-state v2 resources.voice_module requires a worker with gpu_device on a node of runtime.gpu_backend");
  }
  InstanceSpec voice;
  voice.name = BuildVoiceModuleInstanceName();
  voice.role = InstanceRole::VoiceModule;
  voice.plane_name = state_.plane_name;
  voice.node_name = voice_gpu_host.has_value() ? voice_gpu_host->node_name : ResolveAppNodeName();
  voice.image = config.image.has_value() && !config.image->empty()
                    ? *config.image
                    : std::string("naim/voice-module:dev");
  const nlohmann::json voice_json =
      features_json_.contains("voice_listener") &&
              features_json_.at("voice_listener").is_object()
          ? features_json_.at("voice_listener")
          : nlohmann::json::object();
  voice.command = BuildCommandFromStartSpec(
      voice_json.value("start", nlohmann::json::object()),
      "/runtime/bin/naim-voice-moduled");
  voice.private_disk_name = voice.name + "-private";
  voice.shared_disk_name =
      InstanceNeedsSharedDiskMount(voice.role) ? state_.plane_shared_disk_name : "";
  voice.private_disk_size_gb =
      ExtractPrivateDiskSizeGb(voice_json, kDefaultVoiceModulePrivateDiskSizeGb);
  if (voice_gpu_host.has_value()) {
    const auto& resources = VoiceModuleResources();
    voice.gpu_device = voice_gpu_host->gpu_device;
    voice.placement_mode = PlacementMode::Manual;
    voice.share_mode =
        ParseGpuShareMode(resources.value("share_mode", std::string("shared")));
    voice.gpu_fraction =
        resources.value("gpu_fraction", kDefaultVoiceModuleGpuFraction);
    voice.priority = resources.value("priority", kDefaultVoiceModuleGpuPriority);
    voice.preemptible =
        resources.value("preemptible", voice.share_mode == GpuShareMode::BestEffort);
    voice.memory_cap_mb = resources.contains("memory_cap_mb")
                              ? std::optional<int>(resources.at("memory_cap_mb").get<int>())
                              : std::nullopt;
  }
  voice.environment = {
      {"NAIM_PLANE_NAME", state_.plane_name},
      {"NAIM_INSTANCE_NAME", voice.name},
      {"NAIM_INSTANCE_ROLE", "voice-module"},
      {"NAIM_NODE_NAME", voice.node_name},
      {"NAIM_PRIVATE_DISK_PATH", "/naim/private"},
      {"NAIM_VOICE_MODULE_PORT", std::to_string(kVoiceModuleContainerPort)},
      {"NAIM_VOICE_MODULE_RUNTIME_STATUS_PATH", "/naim/private/voice-module-runtime-status.json"},
      {"NAIM_VOICE_LISTENER_WAKE_PHRASE", config.wake_phrase},
      {"VOICE_LISTENER_WAKE_PHRASE", config.wake_phrase},
      {"VOICE_ASR_LANGUAGE", config.language},
      {"HOST", "0.0.0.0"},
      {"PORT", std::to_string(kVoiceModuleContainerPort)},
      {"NAIM_CONTROLLER_URL", "http://controller.internal:18080"},
      {"NAIM_CONTROL_ROOT", state_.control_root},
  };
  if (voice_json.contains("env") && voice_json.at("env").is_object()) {
    const auto custom_env = voice_json.at("env").get<std::map<std::string, std::string>>();
    for (const auto& [key, value] : custom_env) {
      voice.environment[key] = value;
    }
  }
  AppModelMountSpec model_mount = config.model;
  if (model_mount.name.empty()) {
    model_mount.name = "whisper";
  }
  if (model_mount.mount_path.empty()) {
    model_mount.mount_path = "/models/whisper/model.bin";
  }
  if (model_mount.env_var.empty()) {
    model_mount.env_var = "WHISPER_MODEL_PATH";
  }
  if (model_mount.source_paths.empty() && !model_mount.source_path.empty()) {
    model_mount.source_paths.push_back(model_mount.source_path);
  }
  model_mount.host_path = BuildAppModelHostPath(
      voice.name,
      model_mount.name,
      model_mount.mount_path,
      model_mount.source_path);
  voice.environment[model_mount.env_var] = model_mount.mount_path;
  voice.app_model_mounts.push_back(std::move(model_mount));
  voice.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "voice-module"},
      {"naim.node", voice.node_name},
  };
  if (voice_json.contains("publish") && voice_json.at("publish").is_array()) {
    for (const auto& port_json : voice_json.at("publish")) {
      voice.published_ports.push_back(PublishedPort{
          port_json.value("host_ip", std::string("127.0.0.1")),
          port_json.value("host_port", 0),
          port_json.value("container_port", 0),
      });
    }
  }
  if (voice.published_ports.empty()) {
    voice.published_ports.push_back(PublishedPort{
        "127.0.0.1",
        BuildVoiceModuleHostPort(),
        kVoiceModuleContainerPort,
    });
  }
  state_.instances.push_back(voice);

  DiskSpec voice_private_disk;
  voice_private_disk.name = voice.private_disk_name;
  voice_private_disk.kind = DiskKind::VoiceModulePrivate;
  voice_private_disk.plane_name = state_.plane_name;
  voice_private_disk.owner_name = voice.name;
  voice_private_disk.node_name = voice.node_name;
  voice_private_disk.host_path = BuildInstancePrivateHostPath(voice.name);
  voice_private_disk.container_path =
      ExtractPrivateMountPath(voice_json, "/naim/private");
  voice_private_disk.size_gb = voice.private_disk_size_gb;
  state_.disks.push_back(std::move(voice_private_disk));
}

void DesiredStateV2Renderer::RenderVoiceMakerInstance() {
  if (!state_.voice_maker.has_value() || !state_.voice_maker->enabled) {
    return;
  }

  const auto& config = *state_.voice_maker;
  const bool gpu_enabled = VoiceMakerGpuEnabled();
  const auto voice_gpu_host = gpu_enabled ? SelectVoiceGpuHost(state_) : std::nullopt;
  if (gpu_enabled && !voice_gpu_host.has_value()) {
    throw std::runtime_error(
        "desired-state v2 resources.voice_maker requires a worker with gpu_device on a node of runtime.gpu_backend");
  }
  InstanceSpec voice;
  voice.name = BuildVoiceMakerInstanceName();
  voice.role = InstanceRole::VoiceMaker;
  voice.plane_name = state_.plane_name;
  voice.node_name = voice_gpu_host.has_value() ? voice_gpu_host->node_name : ResolveAppNodeName();
  voice.image = config.image.has_value() && !config.image->empty()
                    ? *config.image
                    : std::string("naim/voice-maker:dev");
  const nlohmann::json voice_json =
      features_json_.contains("voice_maker") &&
              features_json_.at("voice_maker").is_object()
          ? features_json_.at("voice_maker")
          : nlohmann::json::object();
  const auto private_mount_path =
      ExtractPrivateMountPath(voice_json, "/naim/private");
  voice.command = BuildCommandFromStartSpec(
      voice_json.value("start", nlohmann::json::object()),
      "python3 /runtime/voice-maker/entrypoint.py");
  voice.private_disk_name = voice.name + "-private";
  voice.shared_disk_name =
      InstanceNeedsSharedDiskMount(voice.role) ? state_.plane_shared_disk_name : "";
  voice.private_disk_size_gb =
      ExtractPrivateDiskSizeGb(voice_json, kDefaultVoiceMakerPrivateDiskSizeGb);
  if (voice_gpu_host.has_value()) {
    const auto& resources = VoiceMakerResources();
    voice.gpu_device = voice_gpu_host->gpu_device;
    voice.placement_mode = PlacementMode::Manual;
    voice.share_mode =
        ParseGpuShareMode(resources.value("share_mode", std::string("shared")));
    voice.gpu_fraction =
        resources.value("gpu_fraction", kDefaultVoiceMakerGpuFraction);
    voice.priority = resources.value("priority", kDefaultVoiceMakerGpuPriority);
    voice.preemptible =
        resources.value("preemptible", voice.share_mode == GpuShareMode::BestEffort);
    voice.memory_cap_mb = resources.contains("memory_cap_mb")
                              ? std::optional<int>(resources.at("memory_cap_mb").get<int>())
                              : std::nullopt;
  }
  if (voice_json.contains("env") && voice_json.at("env").is_object()) {
    voice.environment = voice_json.at("env").get<std::map<std::string, std::string>>();
  }
  voice.environment.insert_or_assign("NAIM_PLANE_NAME", state_.plane_name);
  voice.environment.insert_or_assign("NAIM_INSTANCE_NAME", voice.name);
  voice.environment.insert_or_assign("NAIM_INSTANCE_ROLE", "voice-maker");
  voice.environment.insert_or_assign("NAIM_NODE_NAME", voice.node_name);
  voice.environment.insert_or_assign("NAIM_PRIVATE_DISK_PATH", "/naim/private");
  voice.environment.insert_or_assign(
      "NAIM_VOICE_MAKER_PORT", std::to_string(kVoiceMakerContainerPort));
  voice.environment.insert_or_assign(
      "NAIM_VOICE_MAKER_RUNTIME_STATUS_PATH",
      "/naim/private/voice-maker-runtime-status.json");
  voice.environment.insert_or_assign(
      "NAIM_VOICE_MAKER_PREWARM", config.prewarm ? "1" : "0");
  voice.environment.insert_or_assign(
      "NAIM_VOICE_MAKER_PREWARM_PROFILE", config.prewarm_profile);
  voice.environment.insert_or_assign("NAIM_VOICE_MAKER_ENGINE", config.engine);
  voice.environment.insert_or_assign("NAIM_VOICE_MAKER_LANGUAGE", config.language);
  voice.environment.insert_or_assign("NAIM_VOICE_MAKER_OUTPUT_FORMAT", config.output_format);
  voice.environment.insert_or_assign("QWEN3_TTS_VOICE_PROFILE", config.voice_profile);
  if (voice.gpu_fraction > 0.0) {
    voice.environment.insert_or_assign(
        "QWEN3_TTS_TOTAL_GPU_MEMORY_UTILIZATION",
        std::to_string(voice.gpu_fraction));
  }
  voice.environment.insert_or_assign("VLLM_USE_FLASHINFER_SAMPLER", "0");
  voice.environment.insert_or_assign(
      "QWEN3_TTS_CUSTOM_VOICE_DIR",
      private_mount_path + "/voice-profiles/precomputed");
  voice.environment.insert_or_assign(
      "SPEAKER_SAMPLES_DIR",
      private_mount_path + "/voice-profiles/uploaded");
  std::string supported_languages;
  for (const auto& language : config.supported_languages) {
    if (!supported_languages.empty()) {
      supported_languages += ',';
    }
    supported_languages += language;
  }
  voice.environment.insert_or_assign(
      "QWEN3_TTS_SUPPORTED_LANGUAGES", supported_languages);
  voice.environment.insert_or_assign(
      "QWEN3_TTS_CODEC_CHUNK_FRAMES", std::to_string(config.codec_chunk_frames));
  voice.environment.insert_or_assign(
      "QWEN3_TTS_INITIAL_CODEC_CHUNK_FRAMES",
      std::to_string(config.initial_codec_chunk_frames));
  voice.environment.insert_or_assign(
      "QWEN3_TTS_CODEC_CHUNK_RAMP",
      nlohmann::json(config.codec_chunk_ramp).dump());
  voice.environment.insert_or_assign(
      "QWEN3_TTS_CODEC_LEFT_CONTEXT_FRAMES",
      std::to_string(config.codec_left_context_frames));
  voice.environment.insert_or_assign(
      "QWEN3_TTS_ACTIVE_STREAM_WINDOW", std::to_string(config.active_stream_window));
  voice.environment.insert_or_assign(
      "QWEN3_TTS_MAX_NUM_SEQS", std::to_string(config.max_num_seqs));
  voice.environment.insert_or_assign(
      "QWEN3_TTS_STAGE_KV_CACHE_MEMORY_MB",
      nlohmann::json(config.stage_kv_cache_memory_mb).dump());
  voice.environment.insert_or_assign("HOST", "0.0.0.0");
  voice.environment.insert_or_assign("PORT", std::to_string(kVoiceMakerContainerPort));
  voice.environment.insert_or_assign("NAIM_CONTROLLER_URL", "http://controller.internal:18080");
  voice.environment.insert_or_assign("NAIM_CONTROL_ROOT", state_.control_root);
  AppModelMountSpec model_mount = config.model;
  if (model_mount.name.empty()) {
    model_mount.name = "qwen3-tts";
  }
  if (model_mount.mount_path.empty()) {
    model_mount.mount_path = "/models/qwen3-tts";
  }
  if (model_mount.env_var.empty()) {
    model_mount.env_var = "QWEN3_TTS_MODEL_PATH";
  }
  if (model_mount.source_paths.empty() && !model_mount.source_path.empty()) {
    model_mount.source_paths.push_back(model_mount.source_path);
  }
  model_mount.host_path = BuildAppModelHostPath(
      voice.name,
      model_mount.name,
      model_mount.mount_path,
      model_mount.source_path);
  voice.environment[model_mount.env_var] = model_mount.mount_path;
  voice.app_model_mounts.push_back(std::move(model_mount));
  voice.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "voice-maker"},
      {"naim.node", voice.node_name},
  };
  if (voice_json.contains("publish") && voice_json.at("publish").is_array()) {
    for (const auto& port_json : voice_json.at("publish")) {
      voice.published_ports.push_back(PublishedPort{
          port_json.value("host_ip", std::string("127.0.0.1")),
          port_json.value("host_port", 0),
          port_json.value("container_port", 0),
      });
    }
  }
  if (voice.published_ports.empty()) {
    voice.published_ports.push_back(PublishedPort{
        "127.0.0.1",
        BuildVoiceMakerHostPort(),
        kVoiceMakerContainerPort,
    });
  }
  state_.instances.push_back(voice);

  DiskSpec voice_private_disk;
  voice_private_disk.name = voice.private_disk_name;
  voice_private_disk.kind = DiskKind::VoiceMakerPrivate;
  voice_private_disk.plane_name = state_.plane_name;
  voice_private_disk.owner_name = voice.name;
  voice_private_disk.node_name = voice.node_name;
  voice_private_disk.host_path = BuildInstancePrivateHostPath(voice.name);
  voice_private_disk.container_path = private_mount_path;
  voice_private_disk.size_gb = voice.private_disk_size_gb;
  state_.disks.push_back(std::move(voice_private_disk));
}

void DesiredStateV2Renderer::RenderInteractionInstance() {
  if (state_.plane_mode != PlaneMode::Llm) {
    return;
  }

  InstanceSpec interaction;
  interaction.name = BuildInteractionInstanceName();
  interaction.role = InstanceRole::Interaction;
  interaction.plane_name = state_.plane_name;
  // The interaction service calls the gateway infer by its container name.
  interaction.node_name = ResolveInferNodeName();
  interaction.image =
      state_.interaction.has_value() && state_.interaction->image.has_value()
          ? *state_.interaction->image
          : std::string("naim/interaction-runtime:dev");
  interaction.command = "/runtime/bin/naim-interactiond";
  interaction.private_disk_name = interaction.name + "-private";
  interaction.shared_disk_name =
      InstanceNeedsSharedDiskMount(interaction.role) ? state_.plane_shared_disk_name : "";
  interaction.private_disk_size_gb = kDefaultInteractionPrivateDiskSizeGb;
  interaction.depends_on.push_back(BuildInferInstanceName());
  interaction.environment = {
      {"NAIM_PLANE_NAME", state_.plane_name},
      {"NAIM_INSTANCE_NAME", interaction.name},
      {"NAIM_INSTANCE_ROLE", "interaction"},
      {"NAIM_NODE_NAME", interaction.node_name},
      {"NAIM_PRIVATE_DISK_PATH", "/naim/private"},
      {"NAIM_INTERACTION_PORT", std::to_string(kInteractionContainerPort)},
      {"NAIM_INTERACTION_RUNTIME_STATUS_PATH", "/naim/private/interaction-runtime-status.json"},
      {"NAIM_INTERACTION_UPSTREAM_BASE",
       "http://" + BuildInferInstanceName() + ":" +
           std::to_string(state_.gateway.listen_port) + "/v1"},
      {"NAIM_CONTROLLER_URL", "http://controller.internal:18080"},
      {"NAIM_CONTROL_ROOT", state_.control_root},
  };
  const auto interaction_json = value_.value("interaction", nlohmann::json::object());
  if (interaction_json.contains("env") && interaction_json.at("env").is_object()) {
    const auto custom_env = interaction_json.at("env").get<std::map<std::string, std::string>>();
    for (const auto& [key, value] : custom_env) {
      interaction.environment[key] = value;
    }
  }
  if (browsing_json_.value("enabled", false)) {
    interaction.environment["NAIM_WEBGATEWAY_BASE_URL"] =
        "http://" + BuildWebGatewayInstanceName() + ":" +
        std::to_string(kWebGatewayContainerPort) + "/v1/webgateway";
    interaction.depends_on.push_back(BuildWebGatewayInstanceName());
  }
  interaction.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "interaction"},
      {"naim.node", interaction.node_name},
  };
  interaction.published_ports.push_back(PublishedPort{
      "0.0.0.0",
      BuildInteractionHostPort(),
      kInteractionContainerPort,
  });
  state_.instances.push_back(interaction);

  DiskSpec interaction_private_disk;
  interaction_private_disk.name = interaction.private_disk_name;
  interaction_private_disk.kind = DiskKind::InteractionPrivate;
  interaction_private_disk.plane_name = state_.plane_name;
  interaction_private_disk.owner_name = interaction.name;
  interaction_private_disk.node_name = interaction.node_name;
  interaction_private_disk.host_path = BuildInstancePrivateHostPath(interaction.name);
  interaction_private_disk.container_path = "/naim/private";
  interaction_private_disk.size_gb = interaction.private_disk_size_gb;
  state_.disks.push_back(std::move(interaction_private_disk));
}

void DesiredStateV2Renderer::RenderOfficeInstance() {
  if (state_.plane_mode != PlaneMode::Llm || state_.office_json.empty()) {
    return;
  }
  auto office_json = nlohmann::json::parse(state_.office_json);
  if (!office_json.value("enabled", false)) {
    return;
  }
  // The office shows a room for each module of the plane.
  std::vector<std::string> modules{"infer", "interaction"};
  for (const auto& instance : state_.instances) {
    const char* module = instance.role == InstanceRole::Skills        ? "skills"
                         : instance.role == InstanceRole::Browsing    ? "webgateway"
                         : instance.role == InstanceRole::VoiceModule ? "voice"
                         : instance.role == InstanceRole::VoiceMaker  ? "voice"
                                                                      : nullptr;
    if (module != nullptr &&
        std::find(modules.begin(), modules.end(), module) == modules.end()) {
      modules.emplace_back(module);
    }
  }
  if (state_.knowledge.has_value() && state_.knowledge->enabled) {
    modules.emplace_back("knowledge");
  }
  std::string module_list;
  for (const auto& module : modules) {
    module_list += (module_list.empty() ? "" : ",") + module;
  }

  InstanceSpec office;
  office.name = BuildOfficeInstanceName();
  office.role = InstanceRole::Office;
  office.plane_name = state_.plane_name;
  office.node_name = ResolveServiceNodeName("office", ResolveInferNodeName());
  office.image = office_json.value("image", std::string("naim/skills-runtime:dev"));
  office.command = "/runtime/bin/naim-officed";
  office.private_disk_name = office.name + "-private";
  office.private_disk_size_gb = kDefaultOfficePrivateDiskSizeGb;
  office.depends_on.push_back(BuildInteractionInstanceName());
  // The service reads only the agent settings; the image is a plane setting.
  office_json.erase("image");
  office_json.erase("enabled");
  office.environment = {
      {"NAIM_PLANE_NAME", state_.plane_name},
      {"NAIM_INSTANCE_NAME", office.name},
      {"NAIM_INSTANCE_ROLE", "office"},
      {"NAIM_NODE_NAME", office.node_name},
      {"NAIM_PRIVATE_DISK_PATH", "/naim/private"},
      {"NAIM_OFFICE_PORT", std::to_string(kOfficeContainerPort)},
      {"NAIM_OFFICE_DB_PATH", "/naim/private/office.sqlite"},
      {"NAIM_OFFICE_RUNTIME_STATUS_PATH", "/naim/private/office-runtime-status.json"},
      {"NAIM_OFFICE_CONFIG_JSON", office_json.dump()},
      {"NAIM_OFFICE_MODULES", module_list},
      {"NAIM_CONTROLLER_URL", "http://controller.internal:18080"},
      {"NAIM_CONTROL_ROOT", state_.control_root},
  };
  office.labels = {
      {"naim.plane", state_.plane_name},
      {"naim.role", "office"},
      {"naim.node", office.node_name},
  };
  office.published_ports.push_back(PublishedPort{
      "0.0.0.0",
      BuildOfficeHostPort(),
      kOfficeContainerPort,
  });
  state_.instances.push_back(office);

  DiskSpec office_private_disk;
  office_private_disk.name = office.private_disk_name;
  office_private_disk.kind = DiskKind::OfficePrivate;
  office_private_disk.plane_name = state_.plane_name;
  office_private_disk.owner_name = office.name;
  office_private_disk.node_name = office.node_name;
  office_private_disk.host_path = BuildInstancePrivateHostPath(office.name);
  office_private_disk.container_path = "/naim/private";
  office_private_disk.size_gb = office.private_disk_size_gb;
  state_.disks.push_back(std::move(office_private_disk));
}

bool DesiredStateV2Renderer::InferEnabled() const {
  return infer_json_.value(
      "enabled",
      state_.plane_mode == PlaneMode::Llm || state_.inference.runtime_engine == "llama.cpp");
}

int DesiredStateV2Renderer::InferReplicaCount() const {
  if (state_.inference.runtime_engine != "llama.cpp") {
    return 1;
  }
  return std::max(1, infer_json_.value("replicas", 1));
}

int DesiredStateV2Renderer::WorkerCount() const {
  return value_.at("runtime").value("workers", 1);
}

int DesiredStateV2Renderer::ExpectedWorkers() const {
  return std::max(1, WorkerCount());
}

const nlohmann::json& DesiredStateV2Renderer::VoiceModuleResources() const {
  return voice_module_resources_json_;
}

bool DesiredStateV2Renderer::VoiceModuleGpuEnabled() const {
  const auto& resources = VoiceModuleResources();
  if (resources.empty()) {
    return false;
  }
  if (resources.contains("gpu_enabled")) {
    return resources.value("gpu_enabled", false);
  }
  if (resources.contains("enabled")) {
    return resources.value("enabled", false);
  }
  return resources.contains("share_mode") || resources.contains("gpu_fraction") ||
      resources.contains("memory_cap_mb") || resources.contains("priority") ||
      resources.contains("preemptible");
}

const nlohmann::json& DesiredStateV2Renderer::VoiceMakerResources() const {
  return voice_maker_resources_json_;
}

bool DesiredStateV2Renderer::VoiceMakerGpuEnabled() const {
  const auto& resources = VoiceMakerResources();
  if (resources.empty()) {
    return false;
  }
  if (resources.contains("gpu_enabled")) {
    return resources.value("gpu_enabled", false);
  }
  if (resources.contains("enabled")) {
    return resources.value("enabled", false);
  }
  return resources.contains("share_mode") || resources.contains("gpu_fraction") ||
      resources.contains("memory_cap_mb") || resources.contains("priority") ||
      resources.contains("preemptible");
}

bool DesiredStateV2Renderer::HasExternalAppHost() const {
  return state_.app_host.has_value() && !state_.app_host->address.empty();
}

std::string DesiredStateV2Renderer::ExternalAppHostAuthMode() const {
  if (!HasExternalAppHost()) {
    return "none";
  }
  if (state_.app_host->ssh_key_path.has_value() && !state_.app_host->ssh_key_path->empty()) {
    return "ssh-key";
  }
  if (state_.app_host->username.has_value() && state_.app_host->password.has_value() &&
      !state_.app_host->username->empty() && !state_.app_host->password->empty()) {
    return "password";
  }
  return "unknown";
}

std::string DesiredStateV2Renderer::ResolveInferNodeName() const {
  return ResolveInferNodeName(0);
}

std::string DesiredStateV2Renderer::ResolveInferNodeName(int infer_index) const {
  // A llama.cpp replica infer runs on the node of its workers, because it uses
  // their GPUs directly.
  if (infer_index > 0) {
    const int replica_index = infer_index - 1;
    const int workers_per_replica = std::max(1, WorkerCount() / InferReplicaCount());
    const int worker_index = std::min(WorkerCount() - 1, replica_index * workers_per_replica);
    return ResolveWorkerNodeName(worker_index);
  }
  return DefaultNodeName();
}

std::string DesiredStateV2Renderer::ResolveAppNodeName() const {
  return ResolveServiceNodeName("app", ResolveInferNodeName());
}

// The node of placement.services.<service>, or the default node.
std::string DesiredStateV2Renderer::ResolveServiceNodeName(
    const std::string& service,
    const std::string& default_node) const {
  const auto& services = ServiceNodesJson();
  if (services.contains(service)) {
    return services.at(service).get<std::string>();
  }
  return default_node;
}

const nlohmann::json& DesiredStateV2Renderer::ServiceNodesJson() const {
  static const nlohmann::json kNoServiceNodes = nlohmann::json::object();
  if (!value_.contains("placement") || !value_.at("placement").is_object() ||
      !value_.at("placement").contains("services")) {
    return kNoServiceNodes;
  }
  return value_.at("placement").at("services");
}

std::string DesiredStateV2Renderer::ResolveWorkerNodeName(int worker_index) const {
  const auto& worker_nodes = WorkerNodesJson();
  if (worker_index < static_cast<int>(worker_nodes.size())) {
    return worker_nodes.at(worker_index).get<std::string>();
  }
  return DefaultNodeName();
}

const nlohmann::json& DesiredStateV2Renderer::WorkerNodesJson() const {
  static const nlohmann::json kNoWorkerNodes = nlohmann::json::array();
  if (!value_.contains("placement") || !value_.at("placement").is_object() ||
      !value_.at("placement").contains("worker_nodes")) {
    return kNoWorkerNodes;
  }
  return value_.at("placement").at("worker_nodes");
}

std::optional<std::string> DesiredStateV2Renderer::ResolveWorkerGpuDevice(int worker_index) const {
  if (worker_json_.contains("gpu_devices") && worker_json_.at("gpu_devices").is_array() &&
      worker_index < static_cast<int>(worker_json_.at("gpu_devices").size())) {
    return worker_json_.at("gpu_devices").at(worker_index).get<std::string>();
  }
  if (worker_json_.contains("gpu_device") && worker_json_.at("gpu_device").is_string()) {
    return worker_json_.at("gpu_device").get<std::string>();
  }
  return std::nullopt;
}

std::vector<std::pair<std::string, std::string>> DesiredStateV2Renderer::ResolveWorkerGpuSlots()
    const {
  std::vector<std::pair<std::string, std::string>> slots;
  for (int worker_index = 0; worker_index < WorkerCount(); ++worker_index) {
    const auto gpu_device = ResolveWorkerGpuDevice(worker_index);
    if (!gpu_device.has_value() || gpu_device->empty()) {
      continue;
    }
    const std::pair<std::string, std::string> slot{
        ResolveWorkerNodeName(worker_index),
        *gpu_device,
    };
    if (std::find(slots.begin(), slots.end(), slot) == slots.end()) {
      slots.push_back(slot);
    }
  }
  return slots;
}

std::string DesiredStateV2Renderer::DefaultNodeName() const {
  if (state_.nodes.empty()) {
    throw std::runtime_error("desired-state v2 renderer requires at least one node");
  }
  return state_.nodes.front().name;
}

std::string DesiredStateV2Renderer::SharedDiskNodeName() const {
  if (InferEnabled()) {
    return ResolveInferNodeName();
  }
  return DefaultNodeName();
}

std::string DesiredStateV2Renderer::StripBundleRefPrefix(const std::string& value) const {
  if (value.rfind(kDesiredStateV2BundlePrefix.data(), 0) == 0) {
    return value.substr(kDesiredStateV2BundlePrefix.size());
  }
  return value;
}

std::string DesiredStateV2Renderer::BuildWorkerName(int index, int total_workers) const {
  if (total_workers <= 1) {
    return "worker-" + state_.plane_name;
  }
  return "worker-" + state_.plane_name + "-" + BuildLetterSuffix(index);
}

std::string DesiredStateV2Renderer::BuildPlaneSharedDiskName() const {
  return "plane-" + state_.plane_name + "-shared";
}

std::string DesiredStateV2Renderer::BuildInferInstanceName(int infer_index) const {
  if (infer_index == 0) {
    return "infer-" + state_.plane_name;
  }
  return "infer-" + state_.plane_name + "-" + BuildLetterSuffix(infer_index - 1);
}

int DesiredStateV2Renderer::BuildInferApiPort(int infer_index) const {
  return state_.inference.api_port + infer_index;
}

int DesiredStateV2Renderer::BuildInferGatewayPort(int infer_index) const {
  return state_.gateway.listen_port + infer_index;
}

int DesiredStateV2Renderer::BuildInferLlamaPort(int infer_index) const {
  return state_.inference.llama_port + infer_index;
}

std::string DesiredStateV2Renderer::BuildReplicaUpstreams(
    const std::vector<InstanceSpec>& infer_instances) const {
  if (infer_instances.size() <= 1) {
    return {};
  }
  // A replica on another node has the same name: there, the link-out service
  // of the plane link has it (see PlaneLinkSpec).
  std::vector<std::string> upstreams;
  upstreams.reserve(infer_instances.size() - 1);
  for (std::size_t index = 1; index < infer_instances.size(); ++index) {
    const auto& infer = infer_instances[index];
    const auto port_it = infer.environment.find("NAIM_GATEWAY_PORT");
    const int port = port_it == infer.environment.end() ? state_.gateway.listen_port
                                                        : std::stoi(port_it->second);
    upstreams.push_back("http://" + infer.name + ":" + std::to_string(port));
  }
  std::string result;
  for (std::size_t index = 0; index < upstreams.size(); ++index) {
    if (index > 0) {
      result += ",";
    }
    result += upstreams[index];
  }
  return result;
}

std::string DesiredStateV2Renderer::InferInstanceNameForWorker(int worker_index) const {
  if (infer_names_.size() <= 1) {
    return BuildInferInstanceName();
  }
  const int workers_per_replica = std::max(1, WorkerCount() / InferReplicaCount());
  const int replica_index = std::min(InferReplicaCount() - 1, worker_index / workers_per_replica);
  const int infer_index = std::min(static_cast<int>(infer_names_.size()) - 1, replica_index + 1);
  return infer_names_.at(infer_index);
}

std::string DesiredStateV2Renderer::BuildAppInstanceName() const {
  return "app-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildAppInstanceName(
    const std::string& app_name,
    bool primary) const {
  if (primary) {
    return BuildAppInstanceName();
  }
  return "app-" + state_.plane_name + "-" + NormalizeAppNameToken(app_name);
}

std::string DesiredStateV2Renderer::BuildSkillsInstanceName() const {
  return "skills-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildSkillRunnerInstanceName() const {
  return "skill-runner-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildWebGatewayInstanceName() const {
  return "webgateway-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildInteractionInstanceName() const {
  return "interaction-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildOfficeInstanceName() const {
  return "office-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildVoiceModuleInstanceName() const {
  return "voice-module-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildVoiceMakerInstanceName() const {
  return "voice-maker-" + state_.plane_name;
}

std::string DesiredStateV2Renderer::BuildPlaneSharedHostPath() const {
  return "/var/lib/naim/disks/planes/" + state_.plane_name + "/shared";
}

std::string DesiredStateV2Renderer::BuildInstancePrivateHostPath(
    const std::string& instance_name) const {
  return "/var/lib/naim/disks/instances/" + instance_name + "/private";
}

std::string DesiredStateV2Renderer::BuildAppModelHostPath(
    const std::string& instance_name,
    const std::string& model_name,
    const std::string& mount_path,
    const std::string& source_path) const {
  std::string filename = std::filesystem::path(mount_path).filename().string();
  if (filename.empty()) {
    filename = std::filesystem::path(source_path).filename().string();
  }
  if (filename.empty()) {
    filename = "model";
  }
  return BuildPlaneSharedHostPath() + "/app-models/" + instance_name + "/" +
         NormalizeAppNameToken(model_name) + "/" + filename;
}

std::string DesiredStateV2Renderer::BuildAppCommandFromScriptRef(
    const std::string& script_ref) const {
  if (script_ref.empty()) {
    return {};
  }
  if (script_ref.front() == '/') {
    return script_ref;
  }
  const std::string stripped = StripBundleRefPrefix(script_ref);
  const auto slash = stripped.find_last_of('/');
  const std::string filename =
      slash == std::string::npos ? stripped : stripped.substr(slash + 1);
  return "/app/" + filename;
}

std::string DesiredStateV2Renderer::NormalizeAppNameToken(const std::string& value) {
  std::string token;
  token.reserve(value.size());
  for (char ch : value) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) {
      token.push_back(ch);
      continue;
    }
    if (ch >= 'A' && ch <= 'Z') {
      token.push_back(static_cast<char>(ch - 'A' + 'a'));
      continue;
    }
    if (ch == '-' || ch == '_') {
      token.push_back('-');
    }
  }
  while (!token.empty() && token.front() == '-') {
    token.erase(token.begin());
  }
  while (!token.empty() && token.back() == '-') {
    token.pop_back();
  }
  return token.empty() ? std::string("extra") : token;
}

std::string DesiredStateV2Renderer::BuildCommandFromStartSpec(
    const nlohmann::json& start,
    const std::string& default_command) const {
  if (!start.is_object()) {
    return default_command;
  }
  const auto start_type = start.value("type", std::string("command"));
  if (start_type == "script") {
    return BuildAppCommandFromScriptRef(start.value("script_ref", std::string{}));
  }
  const auto command = start.value("command", std::string{});
  return command.empty() ? default_command : command;
}

void DesiredStateV2Renderer::ApplyExternalAppHostMetadata(
    InstanceSpec* instance,
    const std::string& binding) const {
  if (instance == nullptr || !HasExternalAppHost()) {
    return;
  }
  instance->environment["NAIM_DEPLOYMENT_TARGET"] = "external-app-host";
  instance->environment["NAIM_EXTERNAL_APP_HOST_ADDRESS"] = state_.app_host->address;
  instance->environment["NAIM_EXTERNAL_APP_HOST_AUTH_MODE"] = ExternalAppHostAuthMode();
  instance->environment["NAIM_EXTERNAL_APP_HOST_BINDING"] = binding;
  instance->labels["naim.deployment.target"] = "external-app-host";
  instance->labels["naim.external_app_host.address"] = state_.app_host->address;
  instance->labels["naim.external_app_host.auth_mode"] = ExternalAppHostAuthMode();
  instance->labels["naim.external_app_host.binding"] = binding;
}

int DesiredStateV2Renderer::BuildSkillsHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildSkillsInstanceName()) % kSkillsPublishedPortSpan;
  return kSkillsPublishedPortBase + static_cast<int>(offset);
}

int DesiredStateV2Renderer::BuildSkillRunnerHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildSkillRunnerInstanceName()) %
      kSkillRunnerPublishedPortSpan;
  return kSkillRunnerPublishedPortBase + static_cast<int>(offset);
}

int DesiredStateV2Renderer::BuildWebGatewayHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildWebGatewayInstanceName()) %
      kWebGatewayPublishedPortSpan;
  return kWebGatewayPublishedPortBase + static_cast<int>(offset);
}

int DesiredStateV2Renderer::BuildInteractionHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildInteractionInstanceName()) %
      kInteractionPublishedPortSpan;
  return kInteractionPublishedPortBase + static_cast<int>(offset);
}

int DesiredStateV2Renderer::BuildOfficeHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildOfficeInstanceName()) %
      kOfficePublishedPortSpan;
  return kOfficePublishedPortBase + static_cast<int>(offset);
}

int DesiredStateV2Renderer::BuildVoiceModuleHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildVoiceModuleInstanceName()) %
      kVoiceModulePublishedPortSpan;
  return kVoiceModulePublishedPortBase + static_cast<int>(offset);
}

int DesiredStateV2Renderer::BuildVoiceMakerHostPort() const {
  const uint32_t offset =
      StablePortHash(state_.plane_name + ":" + BuildVoiceMakerInstanceName()) %
      kVoiceMakerPublishedPortSpan;
  return kVoiceMakerPublishedPortBase + static_cast<int>(offset);
}

std::string DesiredStateV2Renderer::DefaultInferRuntimeBackend() const {
  if (state_.inference.runtime_engine == "vllm") {
    return "vllm";
  }
  if (state_.inference.runtime_engine == "llama.cpp") {
    return "llama-server";
  }
  return "auto";
}

std::string DesiredStateV2Renderer::DefaultWorkerBootMode() const {
  if (state_.inference.runtime_engine == "vllm") {
    return state_.inference.distributed_backend == "ray" ? "vllm-ray" : "vllm-slot";
  }
  return "llama-idle";
}

void DesiredStateV2Renderer::NormalizeVllmParallelismWithTopology() {
  if (state_.inference.runtime_engine != "vllm") {
    return;
  }

  const auto slots = ResolveWorkerGpuSlots();
  if (slots.empty()) {
    return;
  }

  const int unique_gpu_slots = static_cast<int>(slots.size());
  if (state_.inference.pipeline_parallel_size > unique_gpu_slots) {
    state_.inference.pipeline_parallel_size = unique_gpu_slots;
  }
  const int pipeline_parallel_size =
      std::max(1, state_.inference.pipeline_parallel_size);
  const int max_tensor_parallel_size =
      std::max(1, unique_gpu_slots / pipeline_parallel_size);
  if (state_.inference.tensor_parallel_size > max_tensor_parallel_size) {
    state_.inference.tensor_parallel_size = max_tensor_parallel_size;
  }
}

void DesiredStateV2Renderer::NormalizeGpuResourceSharing() {
  struct Group {
    std::vector<std::size_t> worker_indices;
    std::vector<std::size_t> specialized_indices;
  };

  std::map<std::pair<std::string, std::string>, Group> groups;
  for (std::size_t index = 0; index < state_.instances.size(); ++index) {
    const auto& instance = state_.instances[index];
    if (!IsGpuSchedulingConsumer(instance.role) ||
        !instance.gpu_device.has_value() ||
        instance.gpu_device->empty()) {
      continue;
    }
    auto& group = groups[{instance.node_name, *instance.gpu_device}];
    if (instance.role == InstanceRole::Worker) {
      group.worker_indices.push_back(index);
    } else if (IsSpecializedGpuConsumer(instance.role)) {
      group.specialized_indices.push_back(index);
    }
  }

  double vllm_gpu_memory_utilization_cap = 1.0;
  for (const auto& [key, group] : groups) {
    const auto& [node_name, gpu_device] = key;
    double specialized_fraction = 0.0;
    int specialized_memory_cap_mb = 0;
    for (const std::size_t index : group.specialized_indices) {
      const auto& instance = state_.instances[index];
      specialized_fraction += instance.gpu_fraction;
      specialized_memory_cap_mb += instance.memory_cap_mb.value_or(0);
    }

    if (specialized_fraction > kGpuFractionEpsilon &&
        state_.inference.runtime_engine == "vllm") {
      const double cap =
          std::max(0.1, 1.0 - specialized_fraction - kVllmSharedGpuSafetyFraction);
      vllm_gpu_memory_utilization_cap =
          std::min(vllm_gpu_memory_utilization_cap, cap);
    }

    const bool needs_soft_share =
        group.worker_indices.size() + group.specialized_indices.size() > 1 ||
        specialized_fraction > kGpuFractionEpsilon;
    if (!needs_soft_share || group.worker_indices.empty()) {
      continue;
    }

    double worker_fraction_total = 0.0;
    for (const std::size_t index : group.worker_indices) {
      worker_fraction_total += state_.instances[index].gpu_fraction;
    }
    const double available_worker_fraction =
        std::max(0.0, 1.0 - specialized_fraction);
    const bool worker_fraction_exceeds_budget =
        worker_fraction_total > available_worker_fraction + kGpuFractionEpsilon;

    for (const std::size_t index : group.worker_indices) {
      auto& worker = state_.instances[index];
      if (needs_soft_share) {
        worker.share_mode = GpuShareMode::Shared;
      }
      if (worker_fraction_exceeds_budget ||
          worker.gpu_fraction <= 0.0 ||
          worker.share_mode == GpuShareMode::Exclusive) {
        const double equal_fraction =
            available_worker_fraction / static_cast<double>(group.worker_indices.size());
        worker.gpu_fraction =
            available_worker_fraction >=
                    kMinimumWorkerGpuFraction * static_cast<double>(group.worker_indices.size())
                ? std::max(kMinimumWorkerGpuFraction, equal_fraction)
                : equal_fraction;
      }
    }

    const auto capacity_mb = GpuMemoryCapacityMb(state_, node_name, gpu_device);
    if (!capacity_mb.has_value()) {
      continue;
    }
    const int available_worker_memory_mb =
        std::max(0, *capacity_mb - specialized_memory_cap_mb);
    int worker_memory_total_mb = 0;
    bool missing_worker_memory_cap = false;
    for (const std::size_t index : group.worker_indices) {
      const auto& worker = state_.instances[index];
      if (worker.memory_cap_mb.has_value()) {
        worker_memory_total_mb += *worker.memory_cap_mb;
      } else {
        missing_worker_memory_cap = true;
      }
    }
    if (missing_worker_memory_cap ||
        worker_memory_total_mb > available_worker_memory_mb) {
      const int worker_memory_cap_mb =
          available_worker_memory_mb / static_cast<int>(group.worker_indices.size());
      for (const std::size_t index : group.worker_indices) {
        state_.instances[index].memory_cap_mb = std::max(1, worker_memory_cap_mb);
      }
    }
  }

  if (state_.inference.runtime_engine == "vllm" &&
      state_.inference.gpu_memory_utilization > vllm_gpu_memory_utilization_cap) {
    state_.inference.gpu_memory_utilization = vllm_gpu_memory_utilization_cap;
  }

  for (auto& member : state_.worker_group.members) {
    const auto instance_it = std::find_if(
        state_.instances.begin(),
        state_.instances.end(),
        [&](const InstanceSpec& instance) {
          return instance.role == InstanceRole::Worker &&
                 instance.name == member.name;
        });
    if (instance_it == state_.instances.end()) {
      continue;
    }
    member.gpu_fraction = instance_it->gpu_fraction;
    member.share_mode = instance_it->share_mode;
    member.priority = instance_it->priority;
    member.preemptible = instance_it->preemptible;
    member.memory_cap_mb = instance_it->memory_cap_mb;
  }
}

void DesiredStateV2Renderer::NormalizeInferenceSettings() {
  auto& settings = state_.inference;
  if (settings.worker_group_id.empty()) {
    settings.worker_group_id = "default-worker-group";
  }
  if (settings.runtime_engine == "llama.cpp") {
    settings.distributed_backend.clear();
  } else if (settings.distributed_backend.empty()) {
    settings.distributed_backend = "mp";
  }
  if (settings.runtime_engine == "vllm" && settings.kv_cache_dtype == "auto" &&
      state_.turboquant.has_value() && state_.turboquant->enabled) {
    settings.kv_cache_dtype = std::string(kVllmTurboQuantDefaultKvCacheDtype);
  }
  if (settings.runtime_engine == "vllm" &&
      IsVllmTurboQuantKvCacheDtype(settings.kv_cache_dtype)) {
    settings.calculate_kv_scales = false;
    settings.vllm_fp8_scale_artifact.clear();
    settings.vllm_fp8_scale_policy = "disabled";
    if (settings.attention_backend == "TRITON_ATTN") {
      settings.attention_backend = "auto";
    }
  }
  if (settings.quantization == "auto") {
    settings.quantization.clear();
  }
  if (settings.vllm_fp8_scale_policy.empty()) {
    settings.vllm_fp8_scale_policy = "disabled";
  }
  if (settings.data_parallel_mode.empty()) {
    settings.data_parallel_mode = kDataParallelModeOff;
  }
  if (settings.data_parallel_lb_mode.empty()) {
    settings.data_parallel_lb_mode = kDataParallelLbModeExternal;
  }
  if (settings.worker_selection_policy.empty()) {
    settings.worker_selection_policy = "prefer-free-then-share";
  }
  if (settings.model_cache_dir.empty()) {
    settings.model_cache_dir = settings.gguf_cache_dir;
  }
  if (settings.gguf_cache_dir.empty()) {
    settings.gguf_cache_dir = settings.model_cache_dir;
  }
  if (settings.runtime_log_dir.empty()) {
    settings.runtime_log_dir = settings.infer_log_dir;
  }
  if (settings.infer_log_dir.empty()) {
    settings.infer_log_dir = settings.runtime_log_dir;
  }
  if (settings.api_port <= 0) {
    settings.api_port = settings.llama_port;
  }
  if (settings.llama_port <= 0) {
    settings.llama_port = settings.api_port;
  }
  if (settings.max_model_len <= 0) {
    settings.max_model_len = settings.llama_ctx_size;
  }
  if (settings.llama_ctx_size <= 0) {
    settings.llama_ctx_size = settings.max_model_len;
  }
}

int DesiredStateV2Renderer::ExtractPrivateDiskSizeGb(
    const nlohmann::json& service_json,
    int default_size_gb) const {
  if (HasExplicitPrivateStorage(service_json)) {
    return service_json.at("storage").value("size_gb", default_size_gb);
  }
  return default_size_gb;
}

std::string DesiredStateV2Renderer::ExtractPrivateMountPath(
    const nlohmann::json& service_json,
    const std::string& default_mount_path) const {
  if (HasExplicitPrivateStorage(service_json)) {
    return service_json.at("storage").value("mount_path", default_mount_path);
  }
  return default_mount_path;
}

InteractionSettings::CompletionPolicy DesiredStateV2Renderer::DefaultCompletionPolicy() const {
  InteractionSettings::CompletionPolicy policy;
  policy.response_mode = "normal";
  policy.max_tokens = 512;
  policy.max_continuations = 0;
  policy.max_total_completion_tokens = 512;
  policy.max_elapsed_time_ms = 30000;
  return policy;
}

InteractionSettings::CompletionPolicy DesiredStateV2Renderer::DefaultLongCompletionPolicy() const {
  InteractionSettings::CompletionPolicy policy;
  policy.response_mode = "very_long";
  policy.max_tokens = 1024;
  policy.max_continuations = 6;
  policy.max_total_completion_tokens = 6144;
  policy.max_elapsed_time_ms = 120000;
  policy.semantic_goal =
      "complete the requested artifact fully before emitting [[TASK_COMPLETE]]";
  return policy;
}

}  // namespace naim
