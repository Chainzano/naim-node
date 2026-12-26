#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "naim/runtime/infer/http/infer_http_types.h"
#include "naim/runtime/infer/runtime/infer_replica_support.h"
#include "naim/runtime/infer/runtime/infer_runtime_types.h"
#include "naim/runtime/infer/runtime/llama_library_engine.h"
#include "naim/runtime/infer/runtime/replica_affinity_router.h"

namespace naim::infer::runtime_support {

int CreateListenSocket(const std::string& host, int port);
std::optional<UpstreamTarget> ResolveRuntimeUpstreamTarget(const RuntimeConfig& config);
// Replica probes are local to the running gateway. Unknown or stale replicas are not ready.
replica_support::ReplicaHealthSnapshot SnapshotReplicaHealth(const RuntimeConfig& config);
UpstreamTarget ParseUpstreamUrl(const std::string& url);
ReplicaAffinityRouter::KvFeedback QueryReplicaKvSlots(
    const RuntimeConfig& config, const nlohmann::ordered_json& parsed_body,
    const std::vector<std::string>& candidates,
    const std::vector<ReplicaAffinityRouter::PrefixPoint>& points);

// timings_json, when set, gets the llama-server timings object of a chat
// response (empty when the response has none). response_started, when set,
// reports whether the proxy started writing a response to the client.
bool ProxyHttpRequest(
    const RuntimeConfig& config,
    int client_fd,
    const std::string& request_data,
    const UpstreamTarget& upstream,
    std::string* timings_json = nullptr,
    bool* response_started = nullptr,
    HttpRequest* parsed_request = nullptr,
    nlohmann::ordered_json* parsed_body = nullptr);
// A valid client_fd is watched while the upstream works. When that client
// closes, the upstream connection closes and the result is empty.
std::optional<SimpleResponse> ForwardHttpRequest(
    const HttpRequest& request,
    const UpstreamTarget& upstream,
    int client_fd = -1);
// A llama-server worker counts chat input here. Raw tokenization is proxied.
std::optional<SimpleResponse> MeasureLlamaChatTokens(
    const HttpRequest& request, const UpstreamTarget& upstream, int client_fd,
    std::atomic<bool>& render_first);
void SendErrorResponse(int client_fd, int status_code, const std::string& message);
bool RequestWantsStream(const HttpRequest& request);
void HandleStreamingChatRequest(
    int client_fd,
    const RuntimeConfig& config,
    const HttpRequest& request,
    LlamaLibraryEngine* engine);
SimpleResponse HandleLocalRequest(
    const RuntimeConfig& config,
    const HttpRequest& request,
    const std::string& service_name,
    LlamaLibraryEngine* engine);
void SendResponse(int client_fd, const SimpleResponse& response);
HttpRequest ParseHttpRequest(const std::string& request_text);
bool ProbeUrl(const std::string& url);
bool ProbeModelsUrl(const std::string& url);
std::string RuntimeUpstreamHealthUrl(const RuntimeConfig& config);
std::string RuntimeUpstreamModelsUrl(const RuntimeConfig& config);
std::string RuntimeGatewayHealthUrl(const RuntimeConfig& config);
nlohmann::json LoadWorkerGroupStatus(const RuntimeConfig& config);
void TouchReadyFile();
void WriteInferRuntimeStatus(
    const RuntimeConfig& config,
    const std::string& backend,
    const std::string& phase,
    bool inference_ready,
    bool gateway_ready,
    int supervisor_pid,
    const std::string& started_at,
    const std::optional<std::uint64_t>& kv_cache_bytes = std::nullopt,
    const replica_support::ReplicaHealthSnapshot& replica_health = {});

}  // namespace naim::infer::runtime_support
