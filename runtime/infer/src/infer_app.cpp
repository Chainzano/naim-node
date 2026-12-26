#include "naim/runtime/draft_policy.h"
#include "naim/runtime/infer/app/infer_app.h"
#include "naim/runtime/infer/app/infer_cli_output_support.h"
#include "naim/runtime/infer/app/infer_command_line.h"
#include "naim/runtime/infer/app/infer_model_cache_support.h"
#include "naim/runtime/infer/app/infer_status_support.h"
#include "naim/runtime/infer/http/infer_http_types.h"
#include "naim/runtime/infer/http/local_http_server.h"
#include "naim/runtime/infer/platform/infer_signal_service.h"
#include "naim/runtime/infer/runtime/infer_control_support.h"
#include "naim/runtime/infer/runtime/infer_prewarm_support.h"
#include "naim/runtime/infer/runtime/infer_readiness_policy.h"
#include "naim/runtime/infer/runtime/infer_replica_support.h"
#include "naim/runtime/infer/runtime/infer_runtime_support.h"
#include "naim/runtime/infer/runtime/infer_runtime_types.h"
#include "naim/runtime/infer/runtime/llama_library_engine.h"
#include "naim/runtime/infer/runtime/llama_prompt_cache_policy.h"
#include "naim/runtime/infer/runtime/llama_server_runtime.h"
#include "naim/runtime/infer/runtime/local_runtime.h"
#include "naim/runtime/infer/runtime/vllm_launch_argument_builder.h"
#include "naim/runtime/infer/runtime/vllm_runtime.h"
#include "naim/runtime/model_adapter.h"
#include "naim/runtime/prompt_token_budget.h"
#include "naim/runtime/prompt_token_budget_error.h"
#include "naim/runtime/runtime_status.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <syncstream>
#include <condition_variable>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <llama-cpp.h>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

using InferSignalService = naim::infer::InferSignalService;
using InferCommandLineOptions = naim::infer::InferCommandLineOptions;
using LlamaLibraryEngine = naim::infer::LlamaLibraryEngine;
using LlamaServerRuntime = naim::infer::LlamaServerRuntime;
using RuntimeConfig = naim::infer::RuntimeConfig;
using VllmRuntime = naim::infer::VllmRuntime;
using naim::infer::IsVllmTurboQuantKvCacheDtype;
using RuntimeProfile = naim::infer::control_support::RuntimeProfile;
using HttpRequest = naim::infer::HttpRequest;
using LocalRuntime = naim::infer::LocalRuntime;
using SimpleResponse = naim::infer::SimpleResponse;
using UpstreamTarget = naim::infer::UpstreamTarget;
using ControlPaths = naim::infer::control_support::ControlPaths;
namespace cli_output_support = naim::infer::cli_output_support;
namespace model_cache_support = naim::infer::model_cache_support;
namespace status_support = naim::infer::status_support;
namespace prewarm_support = naim::infer::prewarm_support;
namespace replica_support = naim::infer::replica_support;

struct AssistantTextFilterState {
  std::string raw_text;
  std::string emitted_text;
};

json LoadWorkerGroupStatus(const RuntimeConfig& config);
std::string Trim(const std::string& value);
std::string JsonString(const json& object, const char* key);
std::string Lowercase(std::string value);

void SendResponse(int client_fd, const SimpleResponse& response);

[[noreturn]] void Throw(const std::string& message) {
  throw std::runtime_error(message);
}

std::string ExpandUserPath(const std::string& value) {
  if (value.empty() || value[0] != '~') {
    return value;
  }
  const char* home = std::getenv("HOME");
  if (home == nullptr || std::strlen(home) == 0) {
    return value;
  }
  if (value == "~") {
    return home;
  }
  if (value.size() > 1 && value[1] == '/') {
    return std::string(home) + value.substr(1);
  }
  return value;
}

json LoadJsonFile(const fs::path& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    Throw("failed to open json file: " + path.string());
  }
  json value;
  input >> value;
  return value;
}

UpstreamTarget ParseHttpUrl(const std::string& url) {
  constexpr std::string_view kHttpPrefix = "http://";
  if (url.rfind(std::string(kHttpPrefix), 0) != 0) {
    Throw("unsupported url (expected http://): " + url);
  }
  std::string remainder = url.substr(kHttpPrefix.size());
  const std::size_t slash = remainder.find('/');
  const std::string authority =
      slash == std::string::npos ? remainder : remainder.substr(0, slash);
  const std::size_t colon = authority.rfind(':');
  if (authority.empty()) {
    Throw("http url is missing host: " + url);
  }
  UpstreamTarget target;
  if (colon == std::string::npos) {
    target.host = authority;
    target.port = 80;
  } else {
    target.host = authority.substr(0, colon);
    target.port = std::stoi(authority.substr(colon + 1));
  }
  return target;
}

std::vector<std::string> ObservedRuntimeUpstreamBaseUrls(const RuntimeConfig& config) {
  if (!config.replica_upstreams.empty()) {
    return config.replica_upstreams;
  }
  const auto ready_leaders = prewarm_support::ObservedReadyReplicaLeaderBaseUrls(config);
  if (!ready_leaders.empty()) {
    return ready_leaders;
  }
  if (config.runtime_engine == "llama.cpp") {
    return {"http://127.0.0.1:" + std::to_string(config.llama_port)};
  }
  return {"http://127.0.0.1:" + std::to_string(config.api_port)};
}

std::optional<std::string> ResolveRuntimeObservedUpstreamBaseUrl(const RuntimeConfig& config) {
  const auto base_urls = ObservedRuntimeUpstreamBaseUrls(config);
  if (!base_urls.empty()) {
    return base_urls.front();
  }
  return std::nullopt;
}

bool ProbeUrl(const std::string& url);

constexpr auto kReplicaProbeInterval = std::chrono::seconds(2);
constexpr auto kReplicaProbeTimeout = std::chrono::seconds(1);
constexpr std::size_t kMaxProbeBodyBytes = 65536;
constexpr auto kGpuDevicesPath = "/__naim/internal/gpu_devices";
constexpr std::size_t kMaxWorkerPhysicalDevices = 128;

std::vector<std::string> ParseGpuDeviceIds(const std::string& body) {
  const auto reply = json::parse(body, nullptr, false);
  if (!reply.is_object() || !reply.contains("devices")) return {};
  const auto& devices = reply.at("devices");
  if (!devices.is_array() || devices.size() > kMaxWorkerPhysicalDevices) return {};
  std::vector<std::string> ids;
  for (const auto& device : devices) {
    if (!device.is_string()) return {};
    const auto& id = device.get_ref<const std::string&>();
    if (id.size() != 64 || id.find_first_not_of("0123456789abcdef") != std::string::npos) {
      return {};
    }
    ids.push_back(id);
  }
  return ids;
}

bool HasModelList(std::string_view body) {
  const json payload = json::parse(body, nullptr, false);
  if (!payload.is_object()) {
    return false;
  }
  for (const auto* key : {"data", "models"}) {
    if (const auto entry = payload.find(key); entry != payload.end() && entry->is_array()) {
      return !entry->empty();
    }
  }
  return false;
}

std::size_t WriteProbeBody(char* data, std::size_t size, std::size_t count, void* receiver) {
  auto& body = *static_cast<std::string*>(receiver);
  const std::size_t bytes = size * count;
  if (bytes > kMaxProbeBodyBytes - body.size()) {
    return 0;
  }
  body.append(data, bytes);
  return bytes;
}

bool ProbeReplicaRoute(CURL* curl,
                       const std::string& url,
                       std::chrono::steady_clock::time_point deadline,
                       std::string* body) {
  const auto left = std::chrono::ceil<std::chrono::milliseconds>(
      deadline - std::chrono::steady_clock::now());
  if (left.count() <= 0) {
    return false;
  }

  body->clear();
  const auto timeout_ms = static_cast<long>(left.count());
  long status = 0;
  return curl_easy_setopt(curl, CURLOPT_URL, url.c_str()) == CURLE_OK &&
         curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeout_ms) == CURLE_OK &&
         curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, timeout_ms) == CURLE_OK &&
         curl_easy_setopt(curl, CURLOPT_WRITEDATA, body) == CURLE_OK &&
         curl_easy_perform(curl) == CURLE_OK &&
         curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status) == CURLE_OK &&
         status == 200;
}

bool ProbeReplica(const std::string& upstream, std::vector<std::string>& gpu_devices) {
  // A synchronous DNS resolver cannot honor a timeout with NOSIGNAL enabled.
  static const bool curl_ready = [] {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
      return false;
    }
    const auto* version = curl_version_info(CURLVERSION_NOW);
    return version != nullptr && (version->features & CURL_VERSION_ASYNCHDNS) != 0;
  }();
  if (!curl_ready) {
    return false;
  }

  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), curl_easy_cleanup);
  if (!curl || curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L) != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_PROXY, "") != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http") != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, WriteProbeBody) != CURLE_OK) {
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() + kReplicaProbeTimeout;
  const auto last = upstream.find_last_not_of('/');
  const std::string base = upstream.substr(0, last + 1);
  std::string body;
  if (!ProbeReplicaRoute(curl.get(), base + "/health", deadline, &body) ||
      !ProbeReplicaRoute(curl.get(), base + "/v1/models", deadline, &body) ||
      !HasModelList(body)) {
    return false;
  }
  // Optional data. A missing topology must not change worker readiness.
  const auto topology_deadline =
      std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(100));
  if (ProbeReplicaRoute(curl.get(), base + kGpuDevicesPath, topology_deadline, &body)) {
    gpu_devices = ParseGpuDeviceIds(body);
  }
  return true;
}

// The gateway starts one probe worker for each configured replica.
class ReplicaHealth final {
 public:
  static const ReplicaHealth& For(const std::vector<std::string>& upstreams) {
    static const ReplicaHealth instance(upstreams);
    return instance;
  }

  replica_support::ReplicaHealthSnapshot Snapshot() const {
    const auto now = std::chrono::steady_clock::now();
    const std::lock_guard lock(mutex_);
    replica_support::ReplicaHealthSnapshot snapshot;
    for (std::size_t index = 0; index < observations_.size(); ++index) {
      const auto& observation = observations_[index];
      if (observation.unix_ms == 0 ||
          now - observation.checked_at >= replica_support::kReplicaHealthMaxAge) {
        continue;
      }
      ++snapshot.observed_replicas;
      if (snapshot.observed_at_unix_ms == 0 ||
          observation.unix_ms < snapshot.observed_at_unix_ms) {
        snapshot.observed_at_unix_ms = observation.unix_ms;
      }
      if (observation.healthy) {
        snapshot.ready_upstreams.push_back(upstreams_[index]);
        if (!observation.gpu_devices.empty()) {
          snapshot.gpu_devices.emplace(upstreams_[index], observation.gpu_devices);
        }
      }
    }
    return snapshot;
  }

  ~ReplicaHealth() {
    for (auto& worker : workers_) {
      worker.request_stop();
    }
  }

 private:
  struct Observation {
    std::chrono::steady_clock::time_point checked_at{};
    std::int64_t unix_ms = 0;
    bool healthy = false;
    std::vector<std::string> gpu_devices;
  };

  explicit ReplicaHealth(std::vector<std::string> upstreams)
      : upstreams_(std::move(upstreams)), observations_(upstreams_.size()) {
    workers_.reserve(upstreams_.size());
    for (std::size_t index = 0; index < upstreams_.size(); ++index) {
      workers_.emplace_back([this, index](std::stop_token stop) { Run(index, stop); });
    }
  }

  void Run(std::size_t index, std::stop_token stop) {
    while (!stop.stop_requested()) {
      std::vector<std::string> gpu_devices;
      const bool healthy = ProbeReplica(upstreams_[index], gpu_devices);
      const auto checked_at = std::chrono::steady_clock::now();
      const auto unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch()).count();
      bool changed = false;
      {
        const std::lock_guard lock(mutex_);
        auto& observation = observations_[index];
        changed = healthy != observation.healthy || observation.unix_ms == 0;
        observation = {checked_at, unix_ms, healthy, std::move(gpu_devices)};
      }
      if (changed) {
        std::cerr << "[naim-infer] replica " << upstreams_[index] << " is "
                  << (healthy ? "available" : "unavailable") << std::endl;
      }
      std::unique_lock lock(mutex_);
      wait_.wait_for(lock, stop, kReplicaProbeInterval, [] { return false; });
    }
  }

  const std::vector<std::string> upstreams_;
  std::vector<Observation> observations_;
  mutable std::mutex mutex_;
  std::condition_variable_any wait_;
  std::vector<std::jthread> workers_;
};

std::optional<UpstreamTarget> ResolveRuntimeUpstreamTarget(const RuntimeConfig& config) {
  if (!config.replica_upstreams.empty()) {
    static std::atomic<std::uint64_t> next_replica{0};
    const auto snapshot = ReplicaHealth::For(config.replica_upstreams).Snapshot();
    if (snapshot.ready_upstreams.empty()) {
      return std::nullopt;
    }
    const std::uint64_t slot = next_replica.fetch_add(1, std::memory_order_relaxed);
    return ParseHttpUrl(snapshot.ready_upstreams[slot % snapshot.ready_upstreams.size()]);
  }
  const auto observed_base_urls = prewarm_support::ObservedReadyReplicaLeaderBaseUrls(config);
  const auto routable_base_urls =
      prewarm_support::FilterPrewarmedReplicaBaseUrls(config, observed_base_urls);
  if (!routable_base_urls.empty()) {
    static std::atomic<std::uint64_t> next_replica{0};
    const std::uint64_t slot = next_replica.fetch_add(1, std::memory_order_relaxed);
    const std::string& base_url =
        routable_base_urls[slot % routable_base_urls.size()];
    return ParseHttpUrl(base_url);
  }
  if (!observed_base_urls.empty()) {
    return std::nullopt;
  }
  const auto base_url = ResolveRuntimeObservedUpstreamBaseUrl(config);
  if (!base_url.has_value()) {
    return std::nullopt;
  }
  return ParseHttpUrl(*base_url);
}

int ConnectTcpHost(const std::string& host, int port) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;

  addrinfo* results = nullptr;
  const std::string service = std::to_string(port);
  const int rc = getaddrinfo(host.c_str(), service.c_str(), &hints, &results);
  if (rc != 0) {
    return -1;
  }

  int fd = -1;
  for (addrinfo* current = results; current != nullptr; current = current->ai_next) {
    fd = socket(current->ai_family, current->ai_socktype, current->ai_protocol);
    if (fd < 0) {
      continue;
    }
    if (connect(fd, current->ai_addr, current->ai_addrlen) == 0) {
      break;
    }
    close(fd);
    fd = -1;
  }

  freeaddrinfo(results);
  return fd;
}

std::string UpdateAssistantTextFilter(
    AssistantTextFilterState& state,
    const std::string& appended_piece,
    const naim::runtime::ModelIdentity& model_identity) {
  if (!appended_piece.empty()) {
    state.raw_text += appended_piece;
  }
  const std::string sanitized =
      naim::runtime::ModelAdapter::SanitizeVisibleText(state.raw_text, model_identity);
  if (sanitized.size() < state.emitted_text.size()) {
    return "";
  }
  if (sanitized.compare(0, state.emitted_text.size(), state.emitted_text) != 0) {
    state.emitted_text = sanitized;
    return sanitized;
  }
  const std::string delta = sanitized.substr(state.emitted_text.size());
  state.emitted_text = sanitized;
  return delta;
}

template <typename T>
T Require(const json& object, const char* key, const char* context) {
  if (!object.contains(key)) {
    Throw(std::string("missing ") + context + "." + key);
  }
  try {
    return object.at(key).get<T>();
  } catch (const std::exception&) {
    Throw(std::string("invalid ") + context + "." + key);
  }
}

RuntimeConfig LoadRuntimeConfig(const std::string& path_str) {
  const fs::path path(path_str);
  if (!fs::exists(path)) {
    Throw("config not found: " + path.string());
  }
  const json root = LoadJsonFile(path);
  const json plane = Require<json>(root, "plane", "root");
  const json control = Require<json>(root, "control", "root");
  const json inference = Require<json>(root, "inference", "root");
  const json gateway = Require<json>(root, "gateway", "root");

  RuntimeConfig config;
  config.raw = root;
  config.instance_name =
      root.value("instance", json::object()).value("name", std::string{});
  config.protected_plane = plane.value("protected", false);
  config.plane_name = Require<std::string>(plane, "name", "plane");
  config.control_root = Require<std::string>(control, "root", "control");
  config.controller_url = Require<std::string>(control, "controller_url", "control");
  config.primary_infer_node =
      Require<std::string>(inference, "primary_infer_node", "inference");
  config.gpu_backend = inference.value("gpu_backend", config.gpu_backend);
  config.runtime_engine =
      inference.value("runtime_engine", config.runtime_engine);
  config.runtime_flavor =
      inference.value("runtime_flavor", config.runtime_flavor);
  config.distributed_backend =
      inference.value("distributed_backend", config.distributed_backend);
  config.data_parallel_mode =
      inference.value("data_parallel_mode", config.data_parallel_mode);
  config.data_parallel_lb_mode =
      inference.value("data_parallel_lb_mode", config.data_parallel_lb_mode);
  config.api_server_count =
      inference.value("api_server_count", config.api_server_count);
  config.worker_group = root.value("worker_group", json::object());
  config.net_if = Require<std::string>(inference, "net_if", "inference");
  config.models_root =
      ExpandUserPath(Require<std::string>(inference, "models_root", "inference"));
  config.model_cache_dir =
      ExpandUserPath(inference.value("model_cache_dir", config.models_root));
  config.gguf_cache_dir =
      ExpandUserPath(Require<std::string>(inference, "gguf_cache_dir", "inference"));
  config.infer_log_dir = ExpandUserPath(Require<std::string>(inference, "infer_log_dir", "inference"));
  config.api_port = inference.value("api_port", config.api_port);
  config.llama_port = Require<int>(inference, "llama_port", "inference");
  config.max_model_len = inference.value("max_model_len", config.max_model_len);
  config.tensor_parallel_size =
      inference.value("tensor_parallel_size", config.tensor_parallel_size);
  config.pipeline_parallel_size =
      inference.value("pipeline_parallel_size", config.pipeline_parallel_size);
  config.enable_expert_parallel =
      inference.value("enable_expert_parallel", config.enable_expert_parallel);
  config.max_num_seqs = inference.value("max_num_seqs", config.max_num_seqs);
  config.max_num_batched_tokens = inference.value(
      "max_num_batched_tokens", config.max_num_batched_tokens);
  config.gpu_memory_utilization =
      inference.value("gpu_memory_utilization", config.gpu_memory_utilization);
  config.kv_cache_memory_bytes =
      inference.value("kv_cache_memory_bytes", config.kv_cache_memory_bytes);
  config.enforce_eager = inference.value("enforce_eager", config.enforce_eager);
  config.dtype = inference.value("dtype", config.dtype);
  config.tokenizer_mode =
      inference.value("tokenizer_mode", config.tokenizer_mode);
  config.quantization = inference.value("quantization", config.quantization);
  if (config.quantization == "auto") {
    config.quantization.clear();
  }
  config.quantization_config =
      ExpandUserPath(inference.value("quantization_config", config.quantization_config));
  config.kv_cache_dtype =
      inference.value("kv_cache_dtype", config.kv_cache_dtype);
  config.calculate_kv_scales =
      inference.value("calculate_kv_scales", config.calculate_kv_scales);
  config.enable_prefix_caching =
      inference.value("enable_prefix_caching", config.enable_prefix_caching);
  config.prefix_match_unit =
      inference.value("prefix_match_unit", config.prefix_match_unit);
  config.speculative_config =
      inference.value("speculative_config", config.speculative_config);
  config.compilation_config =
      inference.value("compilation_config", config.compilation_config);
  config.reasoning_parser =
      inference.value("reasoning_parser", config.reasoning_parser);
  config.reasoning_end_text =
      inference.value("reasoning_end_text", config.reasoning_end_text);
  config.tool_call_parser =
      inference.value("tool_call_parser", config.tool_call_parser);
  config.enable_auto_tool_choice =
      inference.value("enable_auto_tool_choice", config.enable_auto_tool_choice);
  config.language_model_only =
      inference.value("language_model_only", config.language_model_only);
  config.vllm_fp8_scale_artifact =
      ExpandUserPath(inference.value("vllm_fp8_scale_artifact", config.vllm_fp8_scale_artifact));
  config.vllm_fp8_scale_policy =
      inference.value("vllm_fp8_scale_policy", config.vllm_fp8_scale_policy);
  config.vllm_tuned_config_folder =
      ExpandUserPath(inference.value("vllm_tuned_config_folder", config.vllm_tuned_config_folder));
  config.moe_backend =
      inference.value("moe_backend", config.moe_backend);
  config.attention_backend =
      inference.value("attention_backend", config.attention_backend);
  config.gdn_prefill_backend =
      inference.value("gdn_prefill_backend", config.gdn_prefill_backend);
  config.flashinfer_sampler =
      inference.value("flashinfer_sampler", config.flashinfer_sampler);
  config.flashinfer_autotune =
      inference.value("flashinfer_autotune", config.flashinfer_autotune);
  config.trust_remote_code =
      inference.value("trust_remote_code", config.trust_remote_code);
  config.reasoning_parser =
      inference.value("reasoning_parser", config.reasoning_parser);
  config.reasoning_end_text =
      inference.value("reasoning_end_text", config.reasoning_end_text);
  config.tool_call_parser =
      inference.value("tool_call_parser", config.tool_call_parser);
  config.enable_auto_tool_choice =
      inference.value("enable_auto_tool_choice", config.enable_auto_tool_choice);
  config.language_model_only =
      inference.value("language_model_only", config.language_model_only);
  config.llama_ctx_size = inference.value("llama_ctx_size", config.llama_ctx_size);
  config.llama_threads = inference.value("llama_threads", config.llama_threads);
  config.llama_gpu_layers = inference.value("llama_gpu_layers", config.llama_gpu_layers);
  config.gateway_listen_host = Require<std::string>(gateway, "listen_host", "gateway");
  config.gateway_listen_port = Require<int>(gateway, "listen_port", "gateway");
  config.gateway_server_name = Require<std::string>(gateway, "server_name", "gateway");
  for (const auto& upstream : root.value("replica_upstreams", json::array())) {
    if (upstream.is_string() && !upstream.get<std::string>().empty()) {
      config.replica_upstreams.push_back(upstream.get<std::string>());
    }
  }
  if (config.protected_plane && config.runtime_engine == "llama.cpp" &&
      config.enable_prefix_caching && config.replica_upstreams.empty()) {
    const char* key = std::getenv("NAIM_INFER_KV_KEY");
    config.user_kv_slots = std::make_shared<naim::infer::UserKvSlots>(
        config.max_num_seqs, key ? key : "");
    // The local model process does not need the verification key.
    unsetenv("NAIM_INFER_KV_KEY");
  }
  if (config.runtime_engine == "llama.cpp" && !config.speculative_config.empty()) {
    naim::runtime::ValidateDraftConfig(config.speculative_config);
    if (config.speculative_config.at("method") == "auto" &&
        config.speculative_config.at("replica_profiles").size() != config.replica_upstreams.size()) {
      Throw("Auto drafting requires one profile per upstream");
    }
  }
  const int devices = inference.value("prefill_devices", 0);
  if (devices < 0 || devices > 1024) {
    throw std::invalid_argument("invalid prefill_devices");
  }
  config.prefill_devices = static_cast<std::size_t>(devices);
  config.trace_inference = inference.value("trace_inference", false);
  config.gpu_nodes = Require<json>(root, "gpu_nodes", "root");
  config.serving_workers = root.value("serving_workers", config.gpu_nodes);
  return config;
}

json LoadProfiles(const std::string& path_str) {
  return naim::infer::control_support::LoadProfiles(path_str);
}

RuntimeProfile ResolveProfile(const json& profiles_json, const std::string& name) {
  return naim::infer::control_support::ResolveProfile(profiles_json, name);
}

RuntimeProfile ResolveRequestedProfile(
    const RuntimeConfig& config,
    const json& profiles_json,
    const std::string& requested_name) {
  if (!requested_name.empty()) {
    return ResolveProfile(profiles_json, requested_name);
  }
  const json active_model = naim::infer::control_support::LoadActiveModel(config);
  const std::string active_runtime_profile =
      active_model.value("runtime_profile", std::string{});
  if (!active_runtime_profile.empty()) {
    return ResolveProfile(profiles_json, active_runtime_profile);
  }
  const json profiles = profiles_json.value("profiles", json::object());
  if (profiles.contains("default") && profiles.at("default").is_object()) {
    return ResolveProfile(profiles_json, "default");
  }
  if (!profiles.empty()) {
    return ResolveProfile(profiles_json, profiles.begin().key());
  }
  Throw("runtime profiles are empty");
}

ControlPaths BuildControlPaths(const RuntimeConfig& config) {
  return naim::infer::control_support::BuildControlPaths(config);
}

json LoadWorkerGroupStatus(const RuntimeConfig& config) {
  return naim::infer::control_support::LoadWorkerGroupStatus(config);
}

json LoadActiveModel(const RuntimeConfig& config) {
  return naim::infer::control_support::LoadActiveModel(config);
}

std::string ResolveVllmMoeTunerScript() {
  const std::array<std::string, 2> candidates{
      "/runtime/infer/vllm/naim_vllm_moe_config_tuner.py",
      "runtime/infer/vllm/naim_vllm_moe_config_tuner.py",
  };
  for (const auto& candidate : candidates) {
    if (fs::exists(candidate)) {
      return candidate;
    }
  }
  return candidates.front();
}

std::string ResolveModelPathForVllmMoeTuner(
    const RuntimeConfig& config,
    const InferCommandLineOptions& args) {
  if (!args.local_model_path.empty()) {
    return ExpandUserPath(args.local_model_path);
  }
  const json active_model = LoadActiveModel(config);
  const std::array<std::string, 4> candidate_keys{
      "cached_runtime_model_path",
      "runtime_model_path",
      "cached_local_model_path",
      "model_path",
  };
  for (const auto& key : candidate_keys) {
    const std::string value = active_model.value(key, std::string{});
    if (!value.empty()) {
      return ExpandUserPath(value);
    }
  }
  Throw("tune-vllm-moe-config requires an active model or --local-model-path");
}

int RunProcess(const std::vector<std::string>& command) {
  if (command.empty()) {
    Throw("cannot run empty command");
  }
  const pid_t pid = fork();
  if (pid < 0) {
    Throw(std::string("fork failed: ") + std::strerror(errno));
  }
  if (pid == 0) {
    std::vector<char*> argv;
    argv.reserve(command.size() + 1);
    for (const auto& item : command) {
      argv.push_back(const_cast<char*>(item.c_str()));
    }
    argv.push_back(nullptr);
    execvp(argv.front(), argv.data());
    std::cerr << "exec failed for " << command.front() << ": " << std::strerror(errno) << "\n";
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno == EINTR) {
      continue;
    }
    Throw(std::string("waitpid failed: ") + std::strerror(errno));
  }
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  if (WIFSIGNALED(status)) {
    return 128 + WTERMSIG(status);
  }
  return 1;
}

int TuneVllmMoeConfig(const RuntimeConfig& config, const InferCommandLineOptions& args) {
  if (config.runtime_engine != "vllm") {
    Throw("tune-vllm-moe-config is supported only for runtime_engine=vllm");
  }
  const std::string output_dir =
      args.output_dir.empty() ? config.vllm_tuned_config_folder : ExpandUserPath(args.output_dir);
  if (output_dir.empty()) {
    Throw("tune-vllm-moe-config requires runtime.vllm_tuned_config_folder or --output-dir");
  }
  const std::string model_path = ResolveModelPathForVllmMoeTuner(config, args);
  std::vector<std::string> command{
      "/usr/bin/env",
      "python3",
      ResolveVllmMoeTunerScript(),
      "--output-dir",
      output_dir,
      "--model-path",
      model_path,
      "--dtype",
      "fp8_w8a8",
  };
  if (!args.batch_sizes.empty()) {
    command.push_back("--batch-sizes");
    command.push_back(args.batch_sizes);
  }
  if (args.warmup > 0) {
    command.push_back("--warmup");
    command.push_back(std::to_string(args.warmup));
  }
  if (args.iterations > 0) {
    command.push_back("--iterations");
    command.push_back(std::to_string(args.iterations));
  }
  std::cout << "tune-vllm-moe-config:\n"
            << "  output_dir=" << output_dir << "\n"
            << "  model_path=" << model_path << "\n";
  return RunProcess(command);
}

json LoadGatewayPlan(const RuntimeConfig& config) {
  return naim::infer::control_support::LoadGatewayPlan(config);
}

json LoadRegistry(const RuntimeConfig& config) {
  return naim::infer::control_support::LoadRegistry(config);
}

int EnabledGpuNodeCount(const RuntimeConfig& config) {
  return naim::infer::control_support::EnabledGpuNodeCount(config);
}

std::string RuntimeUpstreamHealthUrl(const RuntimeConfig& config) {
  const auto base_url = ResolveRuntimeObservedUpstreamBaseUrl(config);
  return base_url.has_value() ? *base_url + "/health" : std::string{};
}

std::string RuntimeUpstreamModelsUrl(const RuntimeConfig& config) {
  const auto base_url = ResolveRuntimeObservedUpstreamBaseUrl(config);
  return base_url.has_value() ? *base_url + "/v1/models" : std::string{};
}

std::string RuntimeGatewayHealthUrl(const RuntimeConfig& config) {
  return "http://127.0.0.1:" + std::to_string(config.gateway_listen_port) + "/health";
}

naim::RuntimeStatus BuildRuntimeStatus(
    const RuntimeConfig& config,
    const std::string& backend,
    const std::string& phase,
    bool inference_ready,
    bool gateway_ready,
    int supervisor_pid,
    const std::string& started_at,
    const std::optional<std::uint64_t>& kv_cache_bytes,
    const replica_support::ReplicaHealthSnapshot& replica_health) {
  const json registry = LoadRegistry(config);
  const json active_model = LoadActiveModel(config);
  const json gateway_plan = LoadGatewayPlan(config);
  const auto topology = replica_support::InspectReplicaTopology(config, inference_ready, replica_health);
  naim::RuntimeStatus status;
  status.plane_name = config.plane_name;
  status.control_root = config.control_root;
  status.controller_url = config.controller_url;
  status.primary_infer_node = config.primary_infer_node;
  if (const char* instance_name = std::getenv("NAIM_INSTANCE_NAME")) {
    status.instance_name = instance_name;
  }
  if (const char* instance_role = std::getenv("NAIM_INSTANCE_ROLE")) {
    status.instance_role = instance_role;
  }
  if (const char* node_name = std::getenv("NAIM_NODE_NAME")) {
    status.node_name = node_name;
  }
  status.runtime_backend = backend;
  status.runtime_phase = phase;
  status.data_parallel_mode = topology.data_parallel_mode;
  status.data_parallel_lb_mode = topology.data_parallel_lb_mode;
  status.data_parallel_size = topology.data_parallel_size;
  status.data_parallel_size_local_max = topology.data_parallel_size_local_max;
  status.replica_health_managed = !config.replica_upstreams.empty();
  status.replica_health_unix_ms = replica_health.observed_at_unix_ms;
  status.user_kv_isolation = config.user_kv_slots != nullptr;
  status.replica_groups_expected = topology.replica_groups_expected;
  status.replica_groups_ready = topology.replica_groups_ready;
  status.replica_groups_degraded = topology.replica_groups_degraded;
  status.api_endpoints_expected = topology.api_endpoints_expected;
  status.api_endpoints_ready = topology.api_endpoints_ready;
  status.enabled_gpu_nodes = EnabledGpuNodeCount(config);
  status.registry_entries = topology.ready_worker_members > 0
                                ? topology.ready_worker_members
                                : static_cast<int>(registry.value("entries", json::array()).size());
  status.supervisor_pid = supervisor_pid;
  status.runtime_pid = supervisor_pid;
  status.engine_pid = supervisor_pid;
  status.active_model_id = active_model.value("model_id", std::string{});
  status.active_served_model_name =
      active_model.value("served_model_name", std::string{});
  status.active_runtime_profile =
      active_model.value("runtime_profile", std::string{});
  status.runtime_quantization = config.quantization;
  status.runtime_quantization_config = config.quantization_config;
  status.kv_cache_dtype = config.kv_cache_dtype;
  status.calculate_kv_scales = config.calculate_kv_scales;
  status.reasoning_parser = config.reasoning_parser;
  status.tool_call_parser = config.tool_call_parser;
  status.enable_auto_tool_choice = config.enable_auto_tool_choice;
  status.language_model_only = config.language_model_only;
  status.vllm_fp8_scale_artifact = config.vllm_fp8_scale_artifact;
  status.vllm_fp8_scale_policy = config.vllm_fp8_scale_policy;
  status.vllm_tuned_config_folder = config.vllm_tuned_config_folder;
  status.reasoning_parser = config.reasoning_parser;
  status.tool_call_parser = config.tool_call_parser;
  status.enable_auto_tool_choice = config.enable_auto_tool_choice;
  status.language_model_only = config.language_model_only;
  if (config.runtime_engine == "vllm") {
    status.turboquant_enabled = IsVllmTurboQuantKvCacheDtype(config.kv_cache_dtype);
    if (status.turboquant_enabled) {
      status.active_cache_type_k = config.kv_cache_dtype;
      status.active_cache_type_v = config.kv_cache_dtype;
    }
  } else {
    status.turboquant_enabled = active_model.value("turboquant_enabled", false);
    status.active_cache_type_k =
        active_model.value("active_cache_type_k", std::string{});
    status.active_cache_type_v =
        active_model.value("active_cache_type_v", std::string{});
  }
  status.cached_local_model_path =
      active_model.value(
          "cached_runtime_model_path",
          active_model.value("cached_local_model_path", std::string{}));
  status.model_path = status.cached_local_model_path;
  status.gateway_listen =
      config.gateway_listen_host + ":" + std::to_string(config.gateway_listen_port);
  status.upstream_models_url = RuntimeUpstreamModelsUrl(config);
  status.inference_health_url = RuntimeUpstreamHealthUrl(config);
  status.gateway_health_url = RuntimeGatewayHealthUrl(config);
  status.started_at = started_at;
  status.last_activity_at = started_at;
  status.kv_cache_bytes = kv_cache_bytes;
  const bool replica_topology_ready =
      topology.replica_groups_expected == 0 ||
      topology.replica_groups_ready >= topology.replica_groups_expected;
  const bool required_topology_ready =
      !RuntimeStatusRequiresReplicaTopologyReady(config, backend) ||
      replica_topology_ready;
  status.active_model_ready = !active_model.empty();
  status.gateway_plan_ready = !gateway_plan.empty();
  status.inference_ready = inference_ready;
  status.gateway_ready = gateway_ready;
  status.launch_ready = status.active_model_ready && status.inference_ready &&
                        status.gateway_ready && required_topology_ready;
  status.ready = status.launch_ready;
  for (const auto& entry : registry.value("entries", json::array())) {
    if (entry.is_object() && entry.contains("alias")) {
      const std::string alias = entry.at("alias").get<std::string>();
      if (!alias.empty()) {
        status.aliases.push_back(alias);
      }
    }
  }
  std::sort(status.aliases.begin(), status.aliases.end());
  return status;
}

void WriteRuntimeStatus(
    const RuntimeConfig& config,
    const std::string& backend,
    const std::string& phase,
    bool inference_ready,
    bool gateway_ready,
    int supervisor_pid,
    const std::string& started_at,
    const std::optional<std::uint64_t>& kv_cache_bytes,
    const replica_support::ReplicaHealthSnapshot& replica_health) {
  naim::SaveRuntimeStatusJson(
      BuildRuntimeStatus(
          config,
          backend,
          phase,
          inference_ready,
          gateway_ready,
          supervisor_pid,
          started_at,
          kv_cache_bytes,
          replica_health),
      BuildControlPaths(config).runtime_status_path.string());
}

std::string SafeServedModelName(const std::string& model_id) {
  const std::size_t slash = model_id.find_last_of('/');
  return slash == std::string::npos ? model_id : model_id.substr(slash + 1);
}

json BuildModelListPayload(const RuntimeConfig& config) {
  const json active_model = LoadActiveModel(config);
  const std::optional<naim::RuntimeStatus> runtime_status =
      naim::LoadRuntimeStatusJson(BuildControlPaths(config).runtime_status_path.string());
  const std::string owner =
      runtime_status.has_value() &&
              runtime_status->runtime_backend.rfind("llama", 0) == 0
          ? "naim-llama-runtime"
          : "naim-embedded-runtime";
  json data = json::array();
  const std::string model_id = active_model.value("model_id", std::string{});
  if (!model_id.empty()) {
    data.push_back(json{
        {"id", active_model.value("served_model_name", SafeServedModelName(model_id))},
        {"object", "model"},
        {"created", 0},
        {"owned_by", owner},
        {"root", model_id},
    });
  }
  return json{{"object", "list"}, {"data", data}};
}

void TouchReadyFile() {
  std::ofstream("/tmp/naim-ready") << "ready\n";
}

std::string UtcNowIso() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
  gmtime_r(&time, &tm);
  std::ostringstream out;
  out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
  return out.str();
}

std::string StartupDoctorChecks() {
  if (const char* checks = std::getenv("NAIM_INFER_STARTUP_DOCTOR_CHECKS")) {
    if (*checks != '\0') {
      return checks;
    }
  }
  return "config,filesystem,tools,gateway";
}

int CreateListenSocket(const std::string& host, int port) {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    Throw("socket failed");
  }
  int opt = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else {
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
      close(fd);
      Throw("invalid listen host: " + host);
    }
  }
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string message = "bind failed on " + host + ":" + std::to_string(port) +
                                " errno=" + std::to_string(errno);
    close(fd);
    Throw(message);
  }
  if (listen(fd, 128) != 0) {
    close(fd);
    Throw("listen failed");
  }
  return fd;
}

SimpleResponse BuildHealthResponse(const std::string& service_name) {
  return SimpleResponse{200, "application/json", json{{"status", "ok"}, {"service", service_name}}.dump()};
}

SimpleResponse BuildJsonResponse(int status_code, json body) {
  return SimpleResponse{status_code, "application/json", body.dump()};
}

std::string Trim(const std::string& value) {
  std::size_t start = 0;
  while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start])) != 0) {
    ++start;
  }
  std::size_t end = value.size();
  while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
    --end;
  }
  return value.substr(start, end - start);
}

std::string Lowercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return value;
}

std::optional<std::string> ResolveGgufPath(const json& active_model) {
  const std::string cached_path =
      active_model.value(
          "cached_runtime_model_path",
          active_model.value("cached_local_model_path", std::string{}));
  if (cached_path.empty()) {
    return std::nullopt;
  }
  const fs::path path(ExpandUserPath(cached_path));
  if (fs::is_regular_file(path) && path.extension() == ".gguf") {
    return path.string();
  }
  if (!fs::exists(path) || !fs::is_directory(path)) {
    return std::nullopt;
  }
  std::vector<fs::path> candidates;
  for (const auto& entry : fs::recursive_directory_iterator(path)) {
    if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
      candidates.push_back(entry.path());
    }
  }
  if (candidates.empty()) {
    return std::nullopt;
  }
  std::sort(candidates.begin(), candidates.end());
  return candidates.front().string();
}

std::string JsonString(const json& object, const char* key) {
  if (!object.contains(key) || object.at(key).is_null()) {
    return {};
  }
  if (object.at(key).is_string()) {
    return object.at(key).get<std::string>();
  }
  return object.at(key).dump();
}

std::string CompletionPromptFromRequest(const RuntimeConfig& config, const HttpRequest& request) {
  if (request.body.empty()) {
    Throw("request body is empty");
  }
  const json payload = json::parse(request.body);
  if (request.path == "/v1/completions") {
    const std::string prompt = JsonString(payload, "prompt");
    if (prompt.empty()) {
      Throw("completion request is missing prompt");
    }
    return prompt;
  }
  if (request.path == "/v1/chat/completions") {
    if (!payload.contains("messages") || !payload.at("messages").is_array()) {
      Throw("chat completion request is missing messages");
    }
    const json active_model = LoadActiveModel(config);
    const std::string result = naim::runtime::ModelAdapter::BuildLegacyChatPrompt(
        payload, naim::runtime::ModelAdapter::IdentityFromActiveModelJson(active_model));
    if (result.empty()) {
      Throw("chat completion request contains no usable messages");
    }
    return result;
  }
  Throw("unsupported inference path: " + request.path);
}

int MaxTokensFromRequest(const HttpRequest& request) {
  if (request.body.empty()) {
    return 64;
  }
  const json payload = json::parse(request.body);
  return payload.value("max_tokens", payload.value("max_completion_tokens", 64));
}

SimpleResponse BuildCompletionResponse(
    const RuntimeConfig& config,
    const HttpRequest& request,
    const LlamaLibraryEngine::GenerationResult& result) {
  const json active_model = LoadActiveModel(config);
  const naim::runtime::ModelIdentity model_identity =
      naim::runtime::ModelAdapter::IdentityFromActiveModelJson(active_model);
  const std::string served_model_name =
      active_model.value("served_model_name", active_model.value("model_id", std::string{"(unknown)"}));
  if (request.path == "/v1/chat/completions") {
    return BuildJsonResponse(
        200,
        json{
            {"id", "chatcmpl-naim"},
            {"object", "chat.completion"},
            {"model", served_model_name},
            {"choices",
             json::array({json{
                 {"index", 0},
                 {"message",
                  json{{"role", "assistant"},
                       {"content", naim::runtime::ModelAdapter::SanitizeVisibleText(
                                       result.text,
                                       model_identity)}}},
                 {"finish_reason", result.finish_reason},
             }})},
            {"usage",
             json{{"prompt_tokens", result.prompt_tokens},
                  {"completion_tokens", result.completion_tokens},
                  {"total_tokens", result.prompt_tokens + result.completion_tokens}}},
        });
  }
  return BuildJsonResponse(
      200,
      json{
          {"id", "cmpl-naim"},
          {"object", "text_completion"},
          {"model", served_model_name},
          {"choices",
           json::array({json{
               {"index", 0},
               {"text", result.text},
               {"finish_reason", result.finish_reason},
           }})},
          {"usage",
           json{{"prompt_tokens", result.prompt_tokens},
                {"completion_tokens", result.completion_tokens},
                {"total_tokens", result.prompt_tokens + result.completion_tokens}}},
      });
}

json ParseRequestPayload(const HttpRequest& request) {
  if (request.body.empty()) {
    return json::object();
  }
  return json::parse(request.body);
}

bool RequestWantsStream(const HttpRequest& request) {
  if (request.path != "/v1/chat/completions" || request.method != "POST") {
    return false;
  }
  const json payload = ParseRequestPayload(request);
  return payload.value("stream", false);
}

bool SendAll(int fd, std::string_view payload) {
  const char* data = payload.data();
  std::size_t remaining = payload.size();
  while (remaining > 0) {
    const ssize_t written = send(fd, data, remaining, MSG_NOSIGNAL);
    if (written <= 0) {
      return false;
    }
    data += written;
    remaining -= static_cast<std::size_t>(written);
  }
  return true;
}

// A client that closes right after a complete response (for example a
// readiness probe) can close before the upstream end of stream arrives. The
// upstream gets this time to send more bytes or its end of stream before the
// close counts as an early end.
constexpr int kClientCloseUpstreamGraceMs = 100;

bool UpstreamReadableWithin(int upstream_fd, int timeout_ms) {
  pollfd event{upstream_fd, POLLIN, 0};
  int ready = 0;
  do {
    ready = poll(&event, 1, timeout_ms);
  } while (ready < 0 && errno == EINTR);
  return ready != 0;
}

// Waits until the upstream socket is readable. Returns false when the client
// closed its connection and the upstream stayed silent for the grace time.
// The caller then closes the upstream socket, so vLLM sees the disconnect and
// aborts the generation. Readable upstream data or end of stream goes first:
// a client that closes after a complete response is not an early end, and a
// closed client of a running stream makes the next send fail. A client that
// sends more bytes after its complete request is not watched any more.
bool WaitForUpstreamWhileClientConnected(int upstream_fd, int* client_fd) {
  while (*client_fd >= 0) {
    std::array<pollfd, 2> events{{{upstream_fd, POLLIN, 0}, {*client_fd, POLLIN, 0}}};
    const int ready = poll(events.data(), events.size(), -1);
    if (ready < 0 && errno == EINTR) continue;
    if (ready < 0) return true;  // recv() on the upstream reports the error.
    if (events[0].revents != 0) return true;
    bool client_closed = (events[1].revents & (POLLHUP | POLLERR | POLLNVAL)) != 0;
    if (!client_closed && (events[1].revents & POLLIN) != 0) {
      char byte = 0;
      const ssize_t peeked = recv(*client_fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
      client_closed = peeked == 0 ||
          (peeked < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
      if (peeked > 0) *client_fd = -1;
    }
    if (client_closed)
      return UpstreamReadableWithin(upstream_fd, kClientCloseUpstreamGraceMs);
  }
  return true;
}

std::string ForceConnectionClose(const std::string& request_text) {
  const std::size_t headers_end = request_text.find("\r\n\r\n");
  if (headers_end == std::string::npos) {
    return request_text;
  }
  const std::string header_text = request_text.substr(0, headers_end);
  const std::string body = request_text.substr(headers_end + 4);
  std::stringstream stream(header_text);
  std::string first_line;
  std::getline(stream, first_line);
  if (!first_line.empty() && first_line.back() == '\r') {
    first_line.pop_back();
  }

  std::ostringstream out;
  out << first_line << "\r\n";
  bool wrote_connection_header = false;
  std::string line;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos) {
      out << line << "\r\n";
      continue;
    }
    const std::string key = Lowercase(Trim(line.substr(0, colon)));
    if (key == "connection") {
      out << "Connection: close\r\n";
      wrote_connection_header = true;
      continue;
    }
    out << line << "\r\n";
  }
  if (!wrote_connection_header) {
    out << "Connection: close\r\n";
  }
  out << "\r\n" << body;
  return out.str();
}

std::string BuildUpstreamRequest(
    const HttpRequest& request,
    const UpstreamTarget& upstream) {
  std::ostringstream out;
  out << request.method << " " << request.path << " HTTP/1.1\r\n";
  out << "Host: " << upstream.host << "\r\n";
  bool wrote_content_type = false;
  for (const auto& [key, value] : request.headers) {
    if (key == "host" || key == "connection" || key == "content-length") {
      continue;
    }
    if (key == "content-type") {
      wrote_content_type = true;
    }
    out << key << ": " << value << "\r\n";
  }
  if (!request.body.empty()) {
    if (!wrote_content_type) {
      out << "content-type: application/json\r\n";
    }
    out << "content-length: " << request.body.size() << "\r\n";
  }
  out << "connection: close\r\n\r\n";
  out << request.body;
  return out.str();
}

std::optional<SimpleResponse> ParseUpstreamResponse(const std::string& response) {
  const std::size_t line_end = response.find("\r\n");
  if (line_end == std::string::npos) {
    return std::nullopt;
  }
  std::stringstream status_stream(response.substr(0, line_end));
  std::string http_version;
  int status_code = 0;
  status_stream >> http_version >> status_code;
  if (status_code <= 0) {
    return std::nullopt;
  }

  const std::size_t headers_end = response.find("\r\n\r\n");
  if (headers_end == std::string::npos) {
    return std::nullopt;
  }

  std::string content_type = "application/json";
  std::size_t offset = line_end + 2;
  while (offset < headers_end) {
    const std::size_t next = response.find("\r\n", offset);
    if (next == std::string::npos || next > headers_end) {
      break;
    }
    const std::string line = response.substr(offset, next - offset);
    const std::size_t colon = line.find(':');
    if (colon != std::string::npos) {
      const std::string key = Lowercase(Trim(line.substr(0, colon)));
      if (key == "content-type") {
        content_type = Trim(line.substr(colon + 1));
      }
    }
    offset = next + 2;
  }

  return SimpleResponse{
      status_code,
      content_type,
      response.substr(headers_end + 4),
  };
}

// The timings object of the last chunk of a llama-server chat stream, or "".
std::string StreamTimings(const std::string& tail) {
  const auto at = tail.rfind("\"timings\":");
  if (at == std::string::npos) {
    return {};
  }
  const auto begin = tail.rfind("data: ", at);
  const auto end = tail.find('\n', at);
  if (begin == std::string::npos || end == std::string::npos) {
    return {};
  }
  const auto chunk = json::parse(tail.substr(begin + 6, end - begin - 6), nullptr, false);
  return chunk.is_object() && chunk.contains("timings") ? chunk.at("timings").dump()
                                                        : std::string{};
}

constexpr auto kKvProbePath = "/__naim/internal/kv_slots";

std::int64_t RetainedPromptTokenCount(const std::string& timings_json) {
  const auto timing = naim::infer::ReplicaAffinityRouter::ParseTimings(timings_json);
  if (!timing || timing->prompt_tokens > INT64_MAX - timing->cached_tokens) return 0;
  return timing->prompt_tokens + timing->cached_tokens;
}

bool ProxyHttpRequest(
    const RuntimeConfig& config,
    int client_fd,
    const std::string& request_data,
    const UpstreamTarget& upstream,
    std::string* timings_json,
    bool* response_started,
    HttpRequest* parsed_request,
    nlohmann::ordered_json* parsed_body) {
  if (response_started != nullptr) {
    *response_started = false;
  }
  const auto mark_response_started = [&] {
    if (response_started != nullptr) {
      *response_started = true;
    }
  };
  const auto send_response = [&](const SimpleResponse& response) {
    mark_response_started();
    SendResponse(client_fd, response);
  };

  using PhaseClock = std::chrono::steady_clock;
  const auto worker_start = PhaseClock::now();
  std::int64_t slot_wait_us = 0;
  HttpRequest request = parsed_request ? std::move(*parsed_request)
                                       : naim::infer::runtime_support::ParseHttpRequest(request_data);
  // The interaction layer sets this flag only for a requested reasoning trace
  // on a plane that allows it.
  std::unique_ptr<naim::infer::UserKvSlots::Lease> kv_lease;
  if (request.path == kGpuDevicesPath) {
    // Replica health uses this route on the worker. Block it on the public
    // gateway. Return only physical identifiers for comparing device sets.
    if (request.method == "GET" && config.replica_upstreams.empty() &&
        !config.gpu_device_ids.empty()) {
      send_response(BuildJsonResponse(200, {{"devices", config.gpu_device_ids}}));
    } else {
      send_response(BuildJsonResponse(404, {{"error", "unknown route"}}));
    }
    return true;
  }
  if (request.path == kKvProbePath) {
    // The router sends the signed probe directly to a protected worker.
    // Never proxy this route or disclose an unsigned worker snapshot.
    if (!config.protected_plane || !config.user_kv_slots ||
        request.method != "POST" || request.body.size() > 32768) {
      send_response(BuildJsonResponse(404, {{"error", "unknown route"}}));
    } else {
      const auto probe = nlohmann::ordered_json::parse(request.body, nullptr, false);
      const auto feedback = config.user_kv_slots->Query(probe);
      if (feedback) {
        send_response(BuildJsonResponse(200, *feedback));
      } else {
        send_response(BuildJsonResponse(403, {{"error", "invalid KV scope"}}));
      }
    }
    return true;
  }

  const bool read_request = request.method == "GET" || request.method == "HEAD";
  const bool protected_worker = config.protected_plane && config.runtime_engine == "llama.cpp" &&
                                config.replica_upstreams.empty();
  const bool read_route = request.path == "/health" || request.path == "/v1/models" ||
                          request.path == "/props";
  const bool post_route = request.method == "POST" &&
      (request.path == "/v1/chat/completions" || request.path == "/tokenize" ||
       request.path == "/detokenize" || request.path == "/apply-template");
  if ((protected_worker && read_request && !read_route) ||
      (config.user_kv_slots && !read_request && !post_route)) {
    send_response(BuildJsonResponse(403, {{"error", "unsupported protected runtime route"}}));
    return true;
  }
  bool wants_stream = false;
  bool keep_reasoning = false;
  if (request.method == "POST" && request.path == "/v1/chat/completions") {
    // Schema property order changes the grammar used for constrained decoding.
    auto payload = parsed_body ? std::move(*parsed_body)
                               : nlohmann::ordered_json::parse(request.body);
    wants_stream = payload.value("stream", false);
    const int limit = payload.value("__naim_max_prompt_tokens", 0);
    payload.erase("__naim_max_prompt_tokens");
    keep_reasoning = payload.contains("__naim_include_reasoning") &&
                     payload.at("__naim_include_reasoning") == true;
    payload.erase("__naim_include_reasoning");
    if (config.user_kv_slots) {
      // A child generation would occupy an unleased slot.
      if ((payload.contains("n") && payload.at("n") != 1) ||
          (payload.contains("n_cmpl") && payload.at("n_cmpl") != 1)) {
        send_response(BuildJsonResponse(400, {{"error", "one completion required per slot"}}));
        return true;
      }
    } else if (config.replica_upstreams.empty()) {
      payload.erase("__naim_kv_scope");
      payload.erase("__naim_kv_proof");
    }
    if (limit > 0) {
      auto token_request = request;
      token_request.path = "/tokenize";
      nlohmann::ordered_json tokenize = {{"messages", payload.at("messages")},
                       {"add_generation_prompt", true}};
      for (const auto* field :
           {"model", "tools", "chat_template_kwargs", "chat_template",
            "continue_final_message", "add_special_tokens"})
        if (payload.contains(field)) tokenize[field] = payload.at(field);
      token_request.body = tokenize.dump();
      auto counted = naim::infer::runtime_support::ForwardHttpRequest(
          token_request, upstream);
      auto result =
          counted ? json::parse(counted->body, nullptr, false) : json();
      if (!counted || counted->status_code != 200 || !result.is_object() ||
          !result.contains("count") ||
          !result.at("count").is_number_integer()) {
        send_response(BuildJsonResponse(
            503, {{"error", {{"code", "token_count_unavailable"}, {"retryable", true}}}}));
        return true;
      }
      const auto count = result.at("count").get<std::int64_t>();
      const auto maximum =
          result.contains("max_model_len") &&
                  result.at("max_model_len").is_number_integer()
              ? result.at("max_model_len").get<std::int64_t>()
              : config.max_model_len;
      const auto output = payload.value("max_tokens", 512);
      if (count < 0 || maximum <= 0 || output <= 0) {
        send_response(BuildJsonResponse(
            503, {{"error", {{"code", "token_count_unavailable"}, {"retryable", true}}}}));
        return true;
      }
      if (count > limit || count + output + 256 > maximum) {
        const json details{{"prompt_tokens", count},
                           {"max_prompt_tokens", limit},
                           {"max_model_len", maximum},
                           {"max_tokens", output}};
        send_response(BuildJsonResponse(
            400, {{"error", {{"code", "context_length_exceeded"},
                              {"retryable", false},
                              {"details", details}}}}));
        return true;
      }
    }
    // A rejected preflight never touches the generation slot.
    if (config.user_kv_slots) {
      const auto slot_start = PhaseClock::now();
      kv_lease = config.user_kv_slots->Acquire(payload, [client_fd] {
        pollfd event{client_fd, POLLRDHUP, 0};
        return poll(&event, 1, 0) > 0 &&
               (event.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) != 0;
      });
      if (!kv_lease) return false;
      slot_wait_us = std::chrono::duration_cast<std::chrono::microseconds>(
                         PhaseClock::now() - slot_start).count();
    }
    naim::infer::LlamaPromptCachePolicy{}.ApplyToRequest(config, &payload);
    request.body = payload.dump();
  }
  // The interaction layer has applied the plane policy for this request.
  // Model launch metadata must not replace that per-request decision here.
  if (request.method == "POST" && request.path == "/v1/chat/completions" &&
      !wants_stream) {
    const auto engine_start = PhaseClock::now();
    auto response = naim::infer::runtime_support::ForwardHttpRequest(
        request,
        upstream,
        client_fd);
    if (!response.has_value()) {
      return false;
    }
    const auto engine_end = PhaseClock::now();
    if (response->content_type.starts_with("application/json")) {
      try {
        json payload = json::parse(response->body);
        if (payload.contains("timings") && payload.at("timings").is_object()) {
          auto& timing = payload["timings"];
          if (config.trace_inference && config.user_kv_slots) {
            const auto us = [](auto a, auto b) {
              return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
            };
            json trace{{"slot_us", slot_wait_us},
                       {"worker_prepare_us", us(worker_start, engine_start) - slot_wait_us},
                       {"engine_http_us", us(engine_start, engine_end)}};
            for (const char* name : {"prompt_n", "prompt_ms", "predicted_ms", "cache_n",
                                     "naim_engine_queue_ms", "naim_engine_launch_to_prompt_ms",
                                     "naim_engine_prompt_to_decode_ms", "naim_engine_tail_ms",
                                     "naim_engine_prefill_batches", "naim_engine_prompt_checkpoints",
                                     "naim_engine_prompt_checkpoint_ms", "naim_engine_total_ms"}) {
              if (timing.contains(name) && timing.at(name).is_number()) trace[name] = timing.at(name);
            }
            std::osyncstream(std::clog) << "[naim-worker-perf] " << trace.dump() << std::endl;
          }
          // Instrumentation is local. Preserve the existing public timing schema.
          for (auto it = timing.begin(); it != timing.end();) {
            if (it.key().starts_with("naim_engine_")) it = timing.erase(it);
            else ++it;
          }
        }
        if (kv_lease && response->status_code == 200 && payload.contains("choices") &&
            payload.at("choices").is_array() && !payload.at("choices").empty() &&
            !payload.contains("error")) {
          kv_lease->Commit(payload.contains("timings")
                               ? RetainedPromptTokenCount(payload.at("timings").dump())
                               : 0);
        }
        if (timings_json != nullptr && payload.contains("timings")) {
          *timings_json = payload.at("timings").dump();
        }
        naim::runtime::ModelAdapter::SanitizeChatCompletionPayload(
            &payload,
            naim::runtime::ModelAdapter::IdentityFromActiveModelJson(
                LoadActiveModel(config)),
            keep_reasoning);
        response->body = payload.dump();
      } catch (const std::exception&) {
      }
    }
    send_response(*response);
    return true;
  }

  const int upstream_fd = ConnectTcpHost(upstream.host, upstream.port);
  if (upstream_fd < 0) {
    std::cerr << "[naim-infer] proxy connect failed upstream="
              << upstream.host << ":" << upstream.port << std::endl;
    return false;
  }

  const std::string proxied_request =
      request.method == "POST" && request.path == "/v1/chat/completions"
          ? BuildUpstreamRequest(request, upstream)
          : ForceConnectionClose(request_data);
  if (!SendAll(upstream_fd, proxied_request)) {
    std::cerr << "[naim-infer] proxy send failed upstream="
              << upstream.host << ":" << upstream.port << std::endl;
    shutdown(upstream_fd, SHUT_RDWR);
    close(upstream_fd);
    return false;
  }

  std::array<char, 8192> buffer{};
  bool received_any_response = false;
  std::string stream_tail;
  int watched_client_fd = client_fd;
  while (true) {
    if (!WaitForUpstreamWhileClientConnected(upstream_fd, &watched_client_fd)) {
      std::cerr << "[naim-infer] proxy client closed; upstream request closed upstream="
                << upstream.host << ":" << upstream.port << std::endl;
      shutdown(upstream_fd, SHUT_RDWR);
      close(upstream_fd);
      return false;
    }
    const ssize_t read_count = recv(upstream_fd, buffer.data(), buffer.size(), 0);
    if (read_count < 0) {
      std::cerr << "[naim-infer] proxy recv failed upstream="
                << upstream.host << ":" << upstream.port
                << " errno=" << errno << std::endl;
      shutdown(upstream_fd, SHUT_RDWR);
      close(upstream_fd);
      return false;
    }
    if (read_count == 0) {
      break;
    }
    received_any_response = true;
    if (timings_json != nullptr || kv_lease) {
      // The last stream chunk has the timings; keep a bounded tail.
      stream_tail.append(buffer.data(), static_cast<std::size_t>(read_count));
      if (stream_tail.size() > 65536) {
        stream_tail.erase(0, stream_tail.size() - 32768);
      }
    }
    mark_response_started();
    if (!SendAll(client_fd, std::string_view(buffer.data(), static_cast<std::size_t>(read_count)))) {
      std::cerr << "[naim-infer] proxy send-to-client failed upstream="
                << upstream.host << ":" << upstream.port << std::endl;
      shutdown(upstream_fd, SHUT_RDWR);
      close(upstream_fd);
      return false;
    }
  }

  shutdown(upstream_fd, SHUT_RDWR);
  close(upstream_fd);
  const auto final_timings = StreamTimings(stream_tail);
  if (kv_lease && stream_tail.find("data: [DONE]") != std::string::npos &&
      !final_timings.empty()) {
    kv_lease->Commit(RetainedPromptTokenCount(final_timings));
  }
  if (timings_json != nullptr) {
    *timings_json = final_timings;
  }
  if (!received_any_response) {
    const std::size_t line_end = request_data.find("\r\n");
    const std::string request_line =
        line_end == std::string::npos ? request_data : request_data.substr(0, line_end);
    std::cerr << "[naim-infer] proxy received no response upstream="
              << upstream.host << ":" << upstream.port
              << " request=" << request_line << std::endl;
  }
  return received_any_response;
}

std::optional<SimpleResponse> ForwardHttpRequest(
    const HttpRequest& request,
    const UpstreamTarget& upstream,
    int client_fd) {
  const int upstream_fd = ConnectTcpHost(upstream.host, upstream.port);
  if (upstream_fd < 0) {
    std::cerr << "[naim-infer] forward connect failed upstream="
              << upstream.host << ":" << upstream.port << std::endl;
    return std::nullopt;
  }

  const std::string proxied_request = BuildUpstreamRequest(request, upstream);
  if (!SendAll(upstream_fd, proxied_request)) {
    std::cerr << "[naim-infer] forward send failed upstream="
              << upstream.host << ":" << upstream.port << std::endl;
    shutdown(upstream_fd, SHUT_RDWR);
    close(upstream_fd);
    return std::nullopt;
  }

  std::string response;
  std::array<char, 8192> buffer{};
  while (true) {
    if (!WaitForUpstreamWhileClientConnected(upstream_fd, &client_fd)) {
      std::cerr << "[naim-infer] forward client closed; upstream request closed upstream="
                << upstream.host << ":" << upstream.port << std::endl;
      shutdown(upstream_fd, SHUT_RDWR);
      close(upstream_fd);
      return std::nullopt;
    }
    const ssize_t read_count = recv(upstream_fd, buffer.data(), buffer.size(), 0);
    if (read_count < 0) {
      std::cerr << "[naim-infer] forward recv failed upstream="
                << upstream.host << ":" << upstream.port
                << " errno=" << errno << std::endl;
      shutdown(upstream_fd, SHUT_RDWR);
      close(upstream_fd);
      return std::nullopt;
    }
    if (read_count == 0) {
      break;
    }
    response.append(buffer.data(), static_cast<std::size_t>(read_count));
  }

  shutdown(upstream_fd, SHUT_RDWR);
  close(upstream_fd);
  return ParseUpstreamResponse(response);
}

bool SendSseHeaders(int client_fd) {
  std::ostringstream out;
  out << "HTTP/1.1 200 OK\r\n";
  out << "Content-Type: text/event-stream\r\n";
  out << "Cache-Control: no-cache\r\n";
  out << "Connection: close\r\n";
  out << "X-Accel-Buffering: no\r\n\r\n";
  return SendAll(client_fd, out.str());
}

bool IsUtf8ContinuationByte(unsigned char value) {
  return (value & 0xC0) == 0x80;
}

std::size_t Utf8SequenceLength(unsigned char lead) {
  if ((lead & 0x80) == 0) {
    return 1;
  }
  if ((lead & 0xE0) == 0xC0) {
    return 2;
  }
  if ((lead & 0xF0) == 0xE0) {
    return 3;
  }
  if ((lead & 0xF8) == 0xF0) {
    return 4;
  }
  return 0;
}

std::size_t ValidUtf8PrefixLength(const std::string& value) {
  std::size_t index = 0;
  while (index < value.size()) {
    const unsigned char lead = static_cast<unsigned char>(value[index]);
    const std::size_t sequence_length = Utf8SequenceLength(lead);
    if (sequence_length == 0) {
      break;
    }
    if (index + sequence_length > value.size()) {
      break;
    }
    bool valid = true;
    for (std::size_t offset = 1; offset < sequence_length; ++offset) {
      if (!IsUtf8ContinuationByte(static_cast<unsigned char>(value[index + offset]))) {
        valid = false;
        break;
      }
    }
    if (!valid) {
      break;
    }
    index += sequence_length;
  }
  return index;
}

bool CanEncodeJsonUtf8(const std::string& value) {
  try {
    json payload{{"delta", value}};
    static_cast<void>(payload.dump());
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool SendSseEvent(int client_fd, const std::string& event_name, const json& payload) {
  std::ostringstream frame;
  frame << "event: " << event_name << "\n";
  std::stringstream lines(payload.dump().append("\n"));
  std::string line;
  while (std::getline(lines, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    frame << "data: " << line << "\n";
  }
  frame << "\n";
  return SendAll(client_fd, frame.str());
}

bool SendSseDone(int client_fd) {
  return SendAll(client_fd, "data: [DONE]\n\n");
}

void SendErrorResponse(
    int client_fd,
    int status_code,
    const std::string& message) {
  const SimpleResponse response = BuildJsonResponse(
      status_code,
      json{{"status", "error"}, {"message", message}});
  SendResponse(client_fd, response);
}

void HandleStreamingChatRequest(
    int client_fd,
    const RuntimeConfig& config,
    const HttpRequest& request,
    LlamaLibraryEngine* engine) {
  if (engine == nullptr) {
    SendErrorResponse(client_fd, 503, "llama engine is not loaded");
    return;
  }
  bool sse_started = false;
  try {
    const std::string prompt = CompletionPromptFromRequest(config, request);
    const int max_tokens = MaxTokensFromRequest(request);
    const json active_model = LoadActiveModel(config);
    const std::string served_model_name =
        active_model.value(
            "served_model_name",
            active_model.value("model_id", std::string{"(unknown)"}));
    const naim::runtime::ModelIdentity model_identity =
        naim::runtime::ModelAdapter::IdentityFromActiveModelJson(active_model);
    if (!SendSseHeaders(client_fd)) {
      return;
    }
    sse_started = true;
    const auto started_at = std::chrono::steady_clock::now();
    std::string pending_utf8;
    AssistantTextFilterState filter_state;
    const auto emit_delta = [&](const std::string& chunk) {
      if (chunk.empty()) {
        return;
      }
      SendSseEvent(
          client_fd,
          "delta",
          json{
              {"model", served_model_name},
              {"delta", chunk},
          });
    };
    const auto flush_pending = [&](bool final_flush) {
      while (!pending_utf8.empty()) {
        if (CanEncodeJsonUtf8(pending_utf8)) {
          emit_delta(UpdateAssistantTextFilter(filter_state, pending_utf8, model_identity));
          pending_utf8.clear();
          return;
        }
        const std::size_t valid_prefix_length = ValidUtf8PrefixLength(pending_utf8);
        if (valid_prefix_length > 0) {
          std::string prefix = pending_utf8.substr(0, valid_prefix_length);
          while (!prefix.empty() && !CanEncodeJsonUtf8(prefix)) {
            prefix.pop_back();
          }
          if (!prefix.empty()) {
            emit_delta(UpdateAssistantTextFilter(filter_state, prefix, model_identity));
            pending_utf8.erase(0, prefix.size());
            continue;
          }
        }
        if (!final_flush) {
          return;
        }
        emit_delta(UpdateAssistantTextFilter(filter_state, "?", model_identity));
        pending_utf8.erase(0, 1);
      }
    };
    const auto result = engine->GenerateTextStream(
        prompt,
        max_tokens,
        [&](const std::string& piece) {
          if (piece.empty()) {
            return;
          }
          pending_utf8 += piece;
          flush_pending(false);
        });
    flush_pending(true);
    const auto finished_at = std::chrono::steady_clock::now();
    const auto latency_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                finished_at - started_at)
                                .count();
    SendSseEvent(
        client_fd,
        "complete",
        json{
            {"model", served_model_name},
            {"finish_reason", result.finish_reason},
            {"latency_ms", latency_ms},
            {"usage",
             json{{"prompt_tokens", result.prompt_tokens},
                  {"completion_tokens", result.completion_tokens},
                  {"total_tokens", result.prompt_tokens + result.completion_tokens}}},
        });
    SendSseDone(client_fd);
  } catch (const std::exception& error) {
    if (sse_started) {
      try {
        SendSseEvent(
            client_fd,
            "error",
            json{
                {"message", error.what()},
            });
        SendSseDone(client_fd);
      } catch (const std::exception&) {
      }
    } else {
      SendErrorResponse(client_fd, 400, error.what());
    }
  }
}

SimpleResponse HandleLocalRequest(
    const RuntimeConfig& config,
    const HttpRequest& request,
    const std::string& service_name,
    LlamaLibraryEngine* engine) {
  if (request.path == "/health") {
    return BuildHealthResponse(service_name);
  }
  if (request.path == "/v1/models") {
    return SimpleResponse{200, "application/json", BuildModelListPayload(config).dump()};
  }
  if ((request.path == "/v1/completions" || request.path == "/v1/chat/completions") &&
      request.method == "POST") {
    if (engine == nullptr) {
      return BuildJsonResponse(503, json{{"status", "unavailable"}, {"reason", "llama engine is not loaded"}});
    }
    try {
      const std::string prompt = CompletionPromptFromRequest(config, request);
      const int max_tokens = MaxTokensFromRequest(request);
      return BuildCompletionResponse(config, request, engine->GenerateText(prompt, max_tokens));
    } catch (const std::exception& error) {
      return BuildJsonResponse(400, json{{"status", "bad_request"}, {"error", error.what()}});
    }
  }
  return BuildJsonResponse(404, json{{"status", "not_found"}, {"path", request.path}});
}

void SendResponse(int client_fd, const SimpleResponse& response) {
  std::ostringstream out;
  out << "HTTP/1.1 " << response.status_code
      << (response.status_code == 200 ? " OK" : response.status_code == 404 ? " Not Found" : " Error")
      << "\r\n";
  out << "Content-Type: " << response.content_type << "\r\n";
  out << "Content-Length: " << response.body.size() << "\r\n";
  out << "Connection: close\r\n\r\n";
  out << response.body;
  const std::string payload = out.str();
  const char* data = payload.c_str();
  std::size_t remaining = payload.size();
  while (remaining > 0) {
    const ssize_t written = send(client_fd, data, remaining, MSG_NOSIGNAL);
    if (written <= 0) {
      break;
    }
    data += written;
    remaining -= static_cast<std::size_t>(written);
  }
}

HttpRequest ParseHttpRequest(const std::string& request_text) {
  HttpRequest request;
  const std::size_t headers_end = request_text.find("\r\n\r\n");
  const std::string header_text =
      headers_end == std::string::npos ? request_text : request_text.substr(0, headers_end);
  request.body = headers_end == std::string::npos ? std::string{} : request_text.substr(headers_end + 4);
  const std::size_t line_end = header_text.find("\r\n");
  const std::string first_line =
      line_end == std::string::npos ? header_text : header_text.substr(0, line_end);
  std::stringstream stream(first_line);
  stream >> request.method >> request.path;
  if (request.path.empty()) {
    request.path = "/";
  }

  std::size_t offset = line_end == std::string::npos ? header_text.size() : line_end + 2;
  while (offset < header_text.size()) {
    const std::size_t next = header_text.find("\r\n", offset);
    const std::string line = header_text.substr(offset, next == std::string::npos ? std::string::npos : next - offset);
    const std::size_t colon = line.find(':');
    if (colon != std::string::npos) {
      request.headers.emplace(
          Lowercase(Trim(line.substr(0, colon))),
          Trim(line.substr(colon + 1)));
    }
    if (next == std::string::npos) {
      break;
    }
    offset = next + 2;
  }
  return request;
}

bool ProbeUrl(const std::string& url) {
  constexpr std::string_view kHttpPrefix = "http://";
  if (url.rfind(std::string(kHttpPrefix), 0) != 0) {
    return false;
  }
  std::string remainder = url.substr(kHttpPrefix.size());
  const std::size_t slash = remainder.find('/');
  const std::string path = slash == std::string::npos ? "/" : remainder.substr(slash);
  const UpstreamTarget target = ParseHttpUrl(url);

  const int fd = ConnectTcpHost(target.host, target.port);
  if (fd < 0) {
    return false;
  }

  const std::string request =
      "GET " + path + " HTTP/1.1\r\nHost: " + target.host + "\r\nConnection: close\r\n\r\n";
  if (send(fd, request.c_str(), request.size(), MSG_NOSIGNAL) < 0) {
    close(fd);
    return false;
  }
  std::array<char, 1024> buffer{};
  const ssize_t read_count = recv(fd, buffer.data(), buffer.size() - 1, 0);
  close(fd);
  if (read_count <= 0) {
    return false;
  }
  const std::string response(buffer.data(), static_cast<std::size_t>(read_count));
  return response.rfind("HTTP/1.1 200", 0) == 0 || response.rfind("HTTP/1.0 200", 0) == 0;
}

bool ProbeModelsUrl(const std::string& url) {
  constexpr std::string_view kHttpPrefix = "http://";
  if (url.rfind(std::string(kHttpPrefix), 0) != 0) {
    return false;
  }
  const UpstreamTarget target = ParseHttpUrl(url);
  const int fd = ConnectTcpHost(target.host, target.port);
  if (fd < 0) {
    return false;
  }

  const std::string request =
      "GET /v1/models HTTP/1.1\r\nHost: " + target.host +
      "\r\nConnection: close\r\n\r\n";
  if (send(fd, request.c_str(), request.size(), MSG_NOSIGNAL) < 0) {
    close(fd);
    return false;
  }

  std::string response;
  std::array<char, 4096> buffer{};
  while (true) {
    const ssize_t read_count = recv(fd, buffer.data(), buffer.size(), 0);
    if (read_count <= 0) {
      break;
    }
    response.append(buffer.data(), static_cast<std::size_t>(read_count));
    if (response.size() > 65536) {
      break;
    }
  }
  close(fd);
  if (!(response.rfind("HTTP/1.1 200", 0) == 0 || response.rfind("HTTP/1.0 200", 0) == 0)) {
    return false;
  }
  const std::size_t body_pos = response.find("\r\n\r\n");
  if (body_pos == std::string::npos) {
    return false;
  }
  return HasModelList(std::string_view(response).substr(body_pos + 4));
}

bool HasResolvableGgufModel(const RuntimeConfig& config) {
  const json active_model = LoadActiveModel(config);
  return active_model.is_object() && ResolveGgufPath(active_model).has_value();
}

int LaunchEmbeddedRuntime(
    const RuntimeConfig& config,
    const std::string& backend,
    InferSignalService& signal_service) {
  LocalRuntime runtime(config, backend, UtcNowIso(), nullptr, signal_service);
  return runtime.Run();
}

int LaunchLlamaRuntime(const RuntimeConfig& config, InferSignalService& signal_service) {
  const json active_model = LoadActiveModel(config);
  if (active_model.empty()) {
    Throw("llama backend requires an active model");
  }
  auto engine = std::make_unique<LlamaLibraryEngine>(config, active_model);
  LocalRuntime runtime(config, "llama", UtcNowIso(), std::move(engine), signal_service);
  return runtime.Run();
}

// A llama.cpp plane has one gateway infer and one llama-server infer for each
// replica. The gateway gets the replica upstreams and runs no model engine.
int LaunchLlamaServerRuntime(
    const RuntimeConfig& config,
    InferSignalService& signal_service) {
  if (!config.replica_upstreams.empty()) {
    LocalRuntime runtime(
        config,
        "llama-gateway",
        UtcNowIso(),
        nullptr,
        signal_service,
        true);
    return runtime.Run();
  }
  LlamaServerRuntime runtime(config, UtcNowIso(), signal_service);
  return runtime.Run();
}

int LaunchVllmRuntime(const RuntimeConfig& config, InferSignalService& signal_service) {
  VllmRuntime runtime(config, UtcNowIso(), signal_service);
  return runtime.Run();
}

int RunVllmWorkerSlot(InferSignalService& signal_service) {
  signal_service.RegisterHandlers();
  TouchReadyFile();
  while (!signal_service.StopRequested()) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  return 0;
}

int LaunchRuntime(
    const RuntimeConfig& config,
    const std::string& requested_backend,
    InferSignalService& signal_service) {
  if (requested_backend == "embedded") {
    return LaunchEmbeddedRuntime(config, "embedded", signal_service);
  }
  if (requested_backend == "llama") {
    return LaunchLlamaRuntime(config, signal_service);
  }
  // llama-rpc-head is the old backend name of stored llama.cpp planes.
  if (requested_backend == "llama-server" || requested_backend == "llama-rpc-head") {
    return LaunchLlamaServerRuntime(config, signal_service);
  }
  if (requested_backend == "vllm") {
    return LaunchVllmRuntime(config, signal_service);
  }
  if (requested_backend != "auto") {
    Throw("unsupported backend: " + requested_backend);
  }
  if (config.runtime_engine == "llama.cpp") {
    return LaunchLlamaServerRuntime(config, signal_service);
  }
  if (config.runtime_engine == "vllm") {
    return LaunchVllmRuntime(config, signal_service);
  }
  const json active_model = LoadActiveModel(config);
  if (active_model.empty()) {
    std::cout << "[naim-inferctl] auto backend fallback to embedded: no active model\n";
    return LaunchEmbeddedRuntime(config, "embedded", signal_service);
  }
  if (!HasResolvableGgufModel(config)) {
    std::cout << "[naim-inferctl] auto backend fallback to embedded: active model has no local GGUF\n";
    return LaunchEmbeddedRuntime(config, "embedded", signal_service);
  }
  return LaunchLlamaRuntime(config, signal_service);
}

void PrintJsonOrEmpty(const json& value) {
  if (value.empty()) {
    std::cout << "(empty)\n";
    return;
  }
  std::cout << value.dump(2) << "\n";
}

}  // namespace

namespace naim::infer::runtime_support {

int CreateListenSocket(const std::string& host, int port) {
  return ::CreateListenSocket(host, port);
}

std::optional<UpstreamTarget> ResolveRuntimeUpstreamTarget(const RuntimeConfig& config) {
  return ::ResolveRuntimeUpstreamTarget(config);
}

replica_support::ReplicaHealthSnapshot SnapshotReplicaHealth(const RuntimeConfig& config) {
  if (config.replica_upstreams.empty()) {
    return {};
  }
  return ReplicaHealth::For(config.replica_upstreams).Snapshot();
}

ReplicaAffinityRouter::KvFeedback QueryReplicaKvSlots(
    const RuntimeConfig& config, const nlohmann::ordered_json& parsed_body,
    const std::vector<std::string>& candidates,
    const std::vector<ReplicaAffinityRouter::PrefixPoint>& points) {
  ReplicaAffinityRouter::KvFeedback result;
  if (!config.protected_plane || config.runtime_engine != "llama.cpp" ||
      !config.enable_prefix_caching || candidates.empty() ||
      points.empty() || points.size() > 1024 || !parsed_body.is_object()) {
    return result;
  }
  const auto scope = parsed_body.find("__naim_kv_scope");
  const auto proof = parsed_body.find("__naim_kv_proof");
  if (scope == parsed_body.end() || !scope->is_string() ||
      proof == parsed_body.end() || !proof->is_string() ||
      scope->get_ref<const std::string&>().size() != 64 ||
      proof->get_ref<const std::string&>().size() != 64 ||
      (parsed_body.contains("cache_prompt") && parsed_body.at("cache_prompt") != true)) {
    return result;
  }
  json prefixes = json::array();
  for (const auto& point : points) prefixes.push_back(point.hash);
  const auto body = json{{"__naim_kv_scope", *scope}, {"__naim_kv_proof", *proof},
                         {"prefixes", std::move(prefixes)}}.dump();

  // Health probes initialize curl before they mark a candidate ready.
  // Limit the full lookup across all candidates. Scheduling is valid
  // with an incomplete response. The generation timeout stays separate.
  const std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), curl_easy_cleanup);
  if (!curl || curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L) != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_PROXY, "") != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http") != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, WriteProbeBody) != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.c_str()) != CURLE_OK ||
      curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size())) != CURLE_OK) {
    return result;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
  for (const auto& upstream : candidates) {
    if (std::chrono::steady_clock::now() >= deadline) break;
    const auto base = upstream.substr(0, upstream.find_last_not_of('/') + 1);
    std::string response;
    if (!ProbeReplicaRoute(curl.get(), base + kKvProbePath, deadline, &response)) continue;
    const auto snapshot = json::parse(response, nullptr, false);
    if (!snapshot.is_object()) continue;
    const auto count = [&](const char* key, std::uint64_t limit) -> std::optional<std::uint64_t> {
      const auto field = snapshot.find(key);
      if (field == snapshot.end() || !field->is_number_unsigned()) return std::nullopt;
      const auto value = field->get<std::uint64_t>();
      return value <= limit ? std::optional{value} : std::nullopt;
    };
    const auto free_slots = count("free_slots", std::max(config.max_num_seqs, 1));
    const auto warm = count("warm_prefix_count", points.size());
    const auto busy = count("busy_prefix_count", points.size());
    const auto measured = count("previous_prompt_tokens", INT64_MAX);
    if (!free_slots || !warm || !busy || !measured) continue;
    if ((*warm > 0 && (*free_slots == 0 || *measured == 0)) ||
        (*warm == 0 && *measured > 0)) {
      continue;
    }
    const auto bytes = [&](std::uint64_t matched) {
      return matched > 0 ? points[matched - 1].bytes : 0;
    };
    result.emplace(upstream, ReplicaAffinityRouter::SlotFeedback{
        static_cast<int>(*free_slots), bytes(*warm), bytes(*busy),
        static_cast<std::int64_t>(*measured)});
  }
  return result;
}

UpstreamTarget ParseUpstreamUrl(const std::string& url) {
  return ::ParseHttpUrl(url);
}

bool ProxyHttpRequest(
    const RuntimeConfig& config,
    int client_fd,
    const std::string& request_data,
    const UpstreamTarget& upstream,
    std::string* timings_json,
    bool* response_started,
    HttpRequest* parsed_request,
    nlohmann::ordered_json* parsed_body) {
  return ::ProxyHttpRequest(config, client_fd, request_data, upstream, timings_json,
                            response_started, parsed_request, parsed_body);
}

std::optional<SimpleResponse> ForwardHttpRequest(
    const HttpRequest& request,
    const UpstreamTarget& upstream,
    int client_fd) {
  return ::ForwardHttpRequest(request, upstream, client_fd);
}

namespace {
class WorkerPromptTokenizer final : public naim::runtime::PromptTokenizer {
 public:
  WorkerPromptTokenizer(const UpstreamTarget& upstream, int client_fd)
      : upstream_(upstream), client_fd_(client_fd) {}

  json Tokenize(const json& input) const override {
    if (input.contains("messages")) {
      // Use the generation tokenizer, including media and special-token policy.
      const auto response = ForwardHttpRequest(
          HttpRequest{"POST", "/v1/chat/completions/input_tokens", {}, input.dump()},
          upstream_, client_fd_);
      if (response && response->status_code == 200) {
        const auto count = json::parse(response->body).at("input_tokens");
        if (!count.is_number_integer() || count <= 0)
          throw std::runtime_error("invalid worker token count");
        return {{"count", count}};
      }
      if (!response || response->status_code != 404)
        throw std::runtime_error("worker token measurement failed");
    }
    return Send("POST", "/tokenize", input.dump());
  }

  json ApplyTemplate(const json& input) const override {
    return Send("POST", "/apply-template", input.dump());
  }

  json Properties() const override {
    return Send("GET", "/props", "");
  }

 private:
  json Send(const char* method, const char* path, std::string body) const {
    const auto response =
        ForwardHttpRequest(HttpRequest{method, path, {}, std::move(body)},
                           upstream_, client_fd_);
    if (!response || response->status_code != 200)
      throw std::runtime_error("worker tokenizer endpoint unavailable");
    return json::parse(response->body);
  }

  const UpstreamTarget& upstream_;
  int client_fd_;
};
}  // namespace

std::optional<SimpleResponse> MeasureLlamaChatTokens(
    const HttpRequest& request, const UpstreamTarget& upstream, int client_fd,
    std::atomic<bool>& render_first) {
  if (request.method != "POST" || request.path != "/tokenize")
    return std::nullopt;
  const auto input = json::parse(request.body, nullptr, false);
  if (!input.is_object() || input.contains("content") ||
      !input.contains("messages") || !input.at("messages").is_array())
    return std::nullopt;
  try {
    const WorkerPromptTokenizer tokenizer(upstream, client_fd);
    const auto measured = naim::runtime::PromptTokenBudget(tokenizer).Measure(
        input, 0, &render_first);
    return BuildJsonResponse(200, {{"count", measured.count},
                                   {"max_model_len", measured.model_context}});
  } catch (const naim::runtime::PromptTokenBudgetError& error) {
    return BuildJsonResponse(error.status_code, error.payload);
  }
}

void SendErrorResponse(int client_fd, int status_code, const std::string& message) {
  ::SendErrorResponse(client_fd, status_code, message);
}

bool RequestWantsStream(const HttpRequest& request) {
  return ::RequestWantsStream(request);
}

void HandleStreamingChatRequest(
    int client_fd,
    const RuntimeConfig& config,
    const HttpRequest& request,
    LlamaLibraryEngine* engine) {
  ::HandleStreamingChatRequest(client_fd, config, request, engine);
}

SimpleResponse HandleLocalRequest(
    const RuntimeConfig& config,
    const HttpRequest& request,
    const std::string& service_name,
    LlamaLibraryEngine* engine) {
  return ::HandleLocalRequest(config, request, service_name, engine);
}

void SendResponse(int client_fd, const SimpleResponse& response) {
  ::SendResponse(client_fd, response);
}

HttpRequest ParseHttpRequest(const std::string& request_text) {
  return ::ParseHttpRequest(request_text);
}

bool ProbeUrl(const std::string& url) {
  return ::ProbeUrl(url);
}

bool ProbeModelsUrl(const std::string& url) {
  return ::ProbeModelsUrl(url);
}

std::string RuntimeUpstreamHealthUrl(const RuntimeConfig& config) {
  return ::RuntimeUpstreamHealthUrl(config);
}

std::string RuntimeUpstreamModelsUrl(const RuntimeConfig& config) {
  return ::RuntimeUpstreamModelsUrl(config);
}

std::string RuntimeGatewayHealthUrl(const RuntimeConfig& config) {
  return ::RuntimeGatewayHealthUrl(config);
}

nlohmann::json LoadWorkerGroupStatus(const RuntimeConfig& config) {
  return ::LoadWorkerGroupStatus(config);
}

void TouchReadyFile() {
  ::TouchReadyFile();
}

void WriteInferRuntimeStatus(
    const RuntimeConfig& config,
    const std::string& backend,
    const std::string& phase,
    bool inference_ready,
    bool gateway_ready,
    int supervisor_pid,
    const std::string& started_at,
    const std::optional<std::uint64_t>& kv_cache_bytes,
    const replica_support::ReplicaHealthSnapshot& replica_health) {
  ::WriteRuntimeStatus(
      config,
      backend,
      phase,
      inference_ready,
      gateway_ready,
      supervisor_pid,
      started_at,
      kv_cache_bytes,
      replica_health);
}

}  // namespace naim::infer::runtime_support

namespace naim::infer {

InferApp::InferApp(int argc, char** argv) : argc_(argc), argv_(argv) {}

int InferApp::Run() {
  try {
    InferSignalService signal_service;
    const InferCommandLineOptions args = InferCommandLine().Parse(argc_, argv_);
    if (args.command == "probe-url") {
      return ProbeUrl(args.probe_url) ? 0 : 1;
    }

    if (args.command == "list-profiles") {
      cli_output_support::PrintListProfiles(LoadProfiles(args.profiles_path));
      return 0;
    }
    if (args.command == "vllm-worker") {
      return RunVllmWorkerSlot(signal_service);
    }

    const RuntimeConfig config = LoadRuntimeConfig(args.config_path);
    const json profiles_json = LoadProfiles(args.profiles_path);

    if (args.command == "show-config") {
      std::cout << config.raw.dump(2) << "\n";
      return 0;
    }
    if (args.command == "show-active-model") {
      PrintJsonOrEmpty(LoadActiveModel(config));
      return 0;
    }
    if (args.command == "validate-config") {
      cli_output_support::PrintConfigSummary(config);
      return 0;
    }
    if (args.command == "prepare-runtime") {
      cli_output_support::PrintPrepareRuntime(config, args.apply);
      return 0;
    }
    if (args.command == "bootstrap-runtime") {
      cli_output_support::BootstrapRuntime(
          config,
          ResolveRequestedProfile(config, profiles_json, args.profile),
          args.apply);
      return 0;
    }
    if (args.command == "runtime-assets-status") {
      return cli_output_support::PrintRuntimeAssetsStatus(config);
    }
    if (args.command == "preload-model") {
      model_cache_support::PreloadModel(config, args, args.apply);
      return 0;
    }
    if (args.command == "cache-status") {
      return model_cache_support::CacheStatus(config, args);
    }
    if (args.command == "switch-model") {
      model_cache_support::SwitchModel(
          config,
          ResolveRequestedProfile(config, profiles_json, args.profile),
          args,
          args.apply);
      return 0;
    }
    if (args.command == "tune-vllm-moe-config") {
      return TuneVllmMoeConfig(config, args);
    }
    if (args.command == "gateway-plan") {
      status_support::PrintGatewayPlan(config, args.apply);
      return 0;
    }
    if (args.command == "gateway-status") {
      return status_support::PrintGatewayStatus(config);
    }
    if (args.command == "status") {
      return status_support::PrintStatus(config, args.backend, args.apply);
    }
    if (args.command == "stop") {
      status_support::StopRuntime(config, args.apply, args.backend);
      return 0;
    }
    if (args.command == "plan-launch") {
      cli_output_support::PrintLaunchPlan(config);
      return 0;
    }
    if (args.command == "doctor") {
      return status_support::RunDoctor(config, args.checks);
    }
    if (args.command == "bootstrap-dry-run") {
      cli_output_support::PrintConfigSummary(config);
      cli_output_support::BootstrapRuntime(
          config,
          ResolveRequestedProfile(config, profiles_json, args.profile),
          args.apply);
      const int doctor_rc = status_support::RunDoctor(config, args.checks);
      cli_output_support::PrintLaunchPlan(config);
      status_support::PrintGatewayPlan(config, args.apply);
      status_support::PrintStatus(config, args.backend, args.apply);
      return doctor_rc;
    }
    if (args.command == "container-boot") {
      cli_output_support::BootstrapRuntime(
          config,
          ResolveRequestedProfile(config, profiles_json, args.profile),
          true);
      const int doctor_rc = status_support::RunDoctor(config, StartupDoctorChecks());
      if (doctor_rc != 0) {
        return doctor_rc;
      }
      const int topology_rc = status_support::RunDoctor(config, "topology");
      if (topology_rc != 0) {
        std::cerr << "[naim-infer] worker group topology is still bootstrapping; "
                     "continuing startup\n";
      }
      status_support::PrintGatewayPlan(config, true);
      cli_output_support::PrintLaunchPlan(config);
      status_support::PrintStatus(config, args.backend, true);
      return LaunchRuntime(config, args.backend, signal_service);
    }
    if (args.command == "launch-embedded-runtime") {
      return LaunchEmbeddedRuntime(config, "embedded", signal_service);
    }
    if (args.command == "launch-runtime") {
      return LaunchRuntime(config, args.backend, signal_service);
    }

    Throw("unsupported command: " + args.command);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}

}  // namespace naim::infer
