#include "naim/runtime/infer/runtime/local_runtime.h"

#include <chrono>
#include <exception>
#include <iostream>
#include <thread>
#include <unistd.h>

#include "naim/runtime/infer/runtime/infer_prewarm_support.h"
#include "naim/runtime/infer/runtime/infer_readiness_policy.h"
#include "naim/runtime/infer/runtime/infer_replica_support.h"
#include "naim/runtime/infer/runtime/infer_runtime_support.h"

namespace naim::infer {

namespace {

std::string UpstreamBaseUrl(const UpstreamTarget& upstream) {
  return "http://" + upstream.host + ":" + std::to_string(upstream.port);
}

}  // namespace

LocalRuntime::LocalRuntime(
    const RuntimeConfig& config,
    std::string backend,
    std::string started_at,
    std::unique_ptr<LlamaLibraryEngine> engine,
    InferSignalService& signal_service,
    bool dynamic_upstream,
    std::optional<UpstreamTarget> upstream,
    std::function<std::optional<std::uint64_t>()> kv_cache_bytes_provider)
    : config_(config),
      backend_(std::move(backend)),
      started_at_(std::move(started_at)),
      engine_(std::move(engine)),
      signal_service_(signal_service),
      dynamic_upstream_(dynamic_upstream),
      upstream_(std::move(upstream)),
      kv_cache_bytes_provider_(std::move(kv_cache_bytes_provider)),
      inference_server_(
          config.raw.contains("inference")
              ? config.raw.at("inference").value("api_listen_host", "0.0.0.0")
              : "0.0.0.0",
          config.api_port,
          "naim-inference-local",
          config,
          engine_.get(),
          signal_service_,
          dynamic_upstream_,
          upstream_,
          backend_ == "llama-server"),
      gateway_server_(
          config.gateway_listen_host,
          config.gateway_listen_port,
          "naim-gateway-local",
          config,
          engine_.get(),
          signal_service_,
          dynamic_upstream_,
          upstream_,
          backend_ == "llama-server") {}

int LocalRuntime::Run() {
  signal_service_.RegisterHandlers();
  prewarm_support::ResetPrewarmState(config_);
  WriteCurrentRuntimeStatus("starting");
  inference_server_.Start();
  while (!signal_service_.StopRequested() && !EnsureReplicaLeadersPrewarmed()) {
    std::this_thread::sleep_for(std::chrono::seconds(2));
    WriteCurrentRuntimeStatus("starting");
  }
  if (signal_service_.StopRequested()) {
    WriteCurrentRuntimeStatus("stopping");
    inference_server_.Stop();
    WriteCurrentRuntimeStatus("stopped");
    return 0;
  }
  gateway_server_.Start();
  runtime_support::TouchReadyFile();
  WriteCurrentRuntimeStatus("running");
  // The local engine (vLLM) is checked every 5 s; 6 failed checks in a row
  // (30 s) stop the runtime, so the container restarts with a new engine.
  constexpr auto kUpstreamCheckInterval = std::chrono::seconds(5);
  UpstreamHealthWatch upstream_watch(6);
  auto next_upstream_check =
      std::chrono::steady_clock::now() + kUpstreamCheckInterval;
  while (!signal_service_.StopRequested()) {
    EnsureReplicaLeadersPrewarmed();
    WriteCurrentRuntimeStatus("running");
    if (upstream_.has_value() &&
        std::chrono::steady_clock::now() >= next_upstream_check) {
      next_upstream_check =
          std::chrono::steady_clock::now() + kUpstreamCheckInterval;
      if (upstream_watch.Observe(runtime_support::ProbeUrl(
              UpstreamBaseUrl(*upstream_) + "/health"))) {
        std::cerr << "[naim-inferctl] the model engine failed "
                  << upstream_watch.failures()
                  << " health checks in a row; stopping for a restart"
                  << std::endl;
        WriteCurrentRuntimeStatus("failed");
        gateway_server_.Stop();
        inference_server_.Stop();
        return 1;
      }
    }
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
  WriteCurrentRuntimeStatus("stopping");
  gateway_server_.Stop();
  inference_server_.Stop();
  WriteCurrentRuntimeStatus("stopped");
  return 0;
}

bool LocalRuntime::WorkerGroupReady() const {
  return true;
}

bool LocalRuntime::InferenceReady() const {
  if (!WorkerGroupReady()) {
    return false;
  }
  if (upstream_.has_value()) {
    const std::string base_url = UpstreamBaseUrl(*upstream_);
    return runtime_support::ProbeUrl(base_url + "/health") &&
           runtime_support::ProbeModelsUrl(base_url + "/v1/models");
  }
  if (dynamic_upstream_) {
    const std::string health_url = runtime_support::RuntimeUpstreamHealthUrl(config_);
    const std::string models_url = runtime_support::RuntimeUpstreamModelsUrl(config_);
    return !health_url.empty() && !models_url.empty() && runtime_support::ProbeUrl(health_url) &&
           runtime_support::ProbeModelsUrl(models_url);
  }
  const std::string base_url = "http://127.0.0.1:" + std::to_string(config_.api_port);
  return runtime_support::ProbeUrl(base_url + "/health") &&
         runtime_support::ProbeModelsUrl(base_url + "/v1/models");
}

bool LocalRuntime::GatewayReady() const {
  // For a replica gateway /health reports model availability, not liveness
  // of the listener. Keep it running when all upstreams are unavailable.
  if (!config_.replica_upstreams.empty()) {
    return gateway_server_.Running();
  }
  return runtime_support::ProbeUrl(runtime_support::RuntimeGatewayHealthUrl(config_));
}

bool LocalRuntime::EnsureReplicaLeadersPrewarmed() const {
  if (!dynamic_upstream_ && !upstream_.has_value()) {
    return true;
  }
  if (!config_.replica_upstreams.empty()) {
    return true;
  }
  if (!InferenceReady()) {
    return false;
  }
  const auto prewarm_state = prewarm_support::PrewarmReadyReplicaLeaders(config_);
  return prewarm_state.ready_upstreams == 0 ||
         prewarm_state.prewarmed_upstreams >= prewarm_state.ready_upstreams;
}

void LocalRuntime::WriteCurrentRuntimeStatus(const std::string& phase) const {
  const bool running = phase == "running";
  const bool uses_replica_health = !config_.replica_upstreams.empty();
  replica_support::ReplicaHealthSnapshot health;
  if (uses_replica_health) {
    if (running) {
      health = runtime_support::SnapshotReplicaHealth(config_);
    }
    try {
      replica_support::SaveReplicaHealthSnapshot(config_, health);
    } catch (const std::exception& error) {
      // The gateway can still route from the in-process snapshot.
      std::cerr << "[naim-infer] " << error.what() << '\n';
    }
  }
  const bool inference_ready =
      running && (uses_replica_health ? !health.ready_upstreams.empty() : InferenceReady());
  const bool gateway_ready = running && GatewayReady();
  const std::optional<std::uint64_t> kv_cache_bytes =
      kv_cache_bytes_provider_ ? kv_cache_bytes_provider_() : std::nullopt;
  runtime_support::WriteInferRuntimeStatus(
      config_,
      backend_,
      phase,
      inference_ready,
      gateway_ready,
      static_cast<int>(getpid()),
      started_at_,
      kv_cache_bytes,
      health);
}

}  // namespace naim::infer
