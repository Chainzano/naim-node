#include "naim/api/interaction/interaction_http_support.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "naim/control/host/runtime_proxy_queue.h"
#include "naim/control/host/runtime_proxy_stream.h"
#include "naim/control/infra/controller_composition_support.h"
#include "naim/control/infra/service_outcome_code.h"
#include "naim/control/interaction/interaction_payload_builder.h"
#include "naim/control/interaction/interaction_runtime_request_codec.h"
#include "naim/control/skills/plane_skills_service.h"
#include "naim/http/http_message_support.h"

namespace naim::controller {

using nlohmann::json;

namespace {
constexpr auto kHostdRuntimeProxyWait = std::chrono::seconds(95);

std::string TrimAscii(std::string value) {
  const auto begin = std::find_if(
      value.begin(),
      value.end(),
      [](unsigned char ch) { return std::isspace(ch) == 0; });
  const auto end = std::find_if(
      value.rbegin(),
      value.rend(),
      [](unsigned char ch) { return std::isspace(ch) == 0; }).base();
  if (begin >= end) {
    return {};
  }
  return std::string(begin, end);
}

std::string LowercaseAscii(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  return value;
}

}  // namespace

InteractionHttpSupport::InteractionHttpSupport(
    const naim::controller::ControllerRuntimeSupportService& runtime_support_service,
    const naim::controller::DesiredStatePolicyService& desired_state_policy_service,
    const naim::controller::InteractionRuntimeSupportService& interaction_runtime_support_service,
    const ControlSettings& settings,
    const TelemetryLiveStore* telemetry)
    : runtime_support_service_(runtime_support_service),
      desired_state_policy_service_(desired_state_policy_service),
      interaction_runtime_support_service_(interaction_runtime_support_service),
      settings_(settings),
      telemetry_(telemetry) {}

HttpResponse InteractionHttpSupport::BuildJsonResponse(
    int status_code,
    const json& payload,
    const std::map<std::string, std::string>& headers) const {
  return naim::controller::HttpMessageSupport::BuildJsonResponse(
      status_code,
      payload,
      headers);
}

std::string InteractionHttpSupport::BuildInteractionUpstreamBody(
    const naim::controller::PlaneInteractionResolution& resolution,
    json payload,
    bool force_stream,
    const naim::controller::ResolvedInteractionPolicy& resolved_policy,
    bool structured_output_json) const {
  return naim::controller::BuildInteractionUpstreamBodyPayload(
      resolution, std::move(payload), force_stream, resolved_policy, structured_output_json);
}

std::string InteractionHttpSupport::BuildInteractionRuntimeRequestBody(
    const naim::controller::PlaneInteractionResolution& resolution,
    json payload,
    bool force_stream,
    const naim::controller::ResolvedInteractionPolicy& resolved_policy,
    bool structured_output_json) const {
  return naim::controller::InteractionRuntimeRequestCodec{}.Serialize(
      naim::controller::InteractionRuntimeExecutionRequest{
          resolution.desired_state,
          resolution.status_payload,
          std::move(payload),
          resolved_policy,
          structured_output_json,
          force_stream,
          resolution.request_kv_scope,
      });
}

std::optional<std::string> InteractionHttpSupport::FindInferInstanceName(
    const naim::DesiredState& desired_state) const {
  return interaction_runtime_support_service_.FindInferInstanceName(desired_state);
}

std::vector<naim::RuntimeProcessStatus> InteractionHttpSupport::ParseInstanceRuntimeStatuses(
    const naim::HostObservation& observation) const {
  return runtime_support_service_.ParseInstanceRuntimeStatuses(observation);
}

bool InteractionHttpSupport::ObservationMatchesPlane(
    const naim::HostObservation& observation,
    const std::string& plane_name) const {
  return plane_observation_matcher_.ObservationMatchesPlane(observation, plane_name);
}

std::optional<naim::RuntimeStatus> InteractionHttpSupport::BuildPlaneScopedRuntimeStatus(
    const naim::DesiredState& desired_state,
    const naim::HostObservation& observation) const {
  return interaction_runtime_support_service_.BuildPlaneScopedRuntimeStatus(
      desired_state,
      observation,
      [&](const naim::HostObservation& current_observation) {
        return runtime_support_service_.ParseInstanceRuntimeStatuses(current_observation);
      });
}

std::optional<naim::controller::ControllerEndpointTarget>
InteractionHttpSupport::ParseInteractionTarget(
    const std::string& gateway_listen,
    int fallback_port) const {
  return interaction_runtime_support_service_.ParseInteractionTarget(
      gateway_listen,
      fallback_port);
}

std::optional<naim::controller::ControllerEndpointTarget>
InteractionHttpSupport::ResolvePlaneLocalInteractionTarget(
    const naim::DesiredState& desired_state) const {
  return interaction_runtime_support_service_.ResolvePlaneLocalInteractionTarget(
      desired_state);
}

int InteractionHttpSupport::CountReadyWorkerMembers(
    naim::ControllerStore& store,
    const naim::DesiredState& desired_state) const {
  return interaction_runtime_support_service_.CountReadyWorkerMembers(
      store,
      desired_state,
      [&](const naim::HostObservation& observation) {
        return runtime_support_service_.ParseInstanceRuntimeStatuses(observation);
      });
}

bool InteractionHttpSupport::ProbeControllerTargetOk(
    const std::optional<naim::controller::ControllerEndpointTarget>& target,
    const std::string& path) const {
  return interaction_runtime_support_service_.ProbeControllerTargetOk(target, path);
}

std::optional<std::string> InteractionHttpSupport::DescribeUnsupportedControllerLocalRuntime(
    const naim::DesiredState& desired_state,
    const std::string& node_name) const {
  return desired_state_policy_service_.DescribeUnsupportedControllerLocalRuntime(
      desired_state,
      node_name);
}

HttpResponse InteractionHttpSupport::SendControllerHttpRequest(
    const naim::controller::ControllerEndpointTarget& target,
    const std::string& method,
    const std::string& path,
    const std::string& body,
    const std::vector<std::pair<std::string, std::string>>& headers) const {
  return naim::SendControllerHttpRequest(target, method, path, body, headers);
}

HttpResponse InteractionHttpSupport::SendRuntimeHttpRequest(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::controller::ControllerEndpointTarget& target,
    const std::string& method,
    const std::string& path,
    const std::string& body,
    const std::string& request_id,
    const std::vector<std::pair<std::string, std::string>>& headers) const {
  auto effective_headers = headers;
  if (!target.direct_proxy_token.empty()) {
    effective_headers.emplace_back(
        "X-Naim-Interaction-Direct-Proxy-Token",
        target.direct_proxy_token);
  }
  const auto started_at = std::chrono::steady_clock::now();
  auto annotate_response = [&](HttpResponse response) {
    response.headers["x-naim-controller-runtime-route-mode"] =
        target.route_mode.empty() ? std::string("direct-runtime") : target.route_mode;
    response.headers["x-naim-controller-runtime-direct"] =
        target.route_via_hostd_proxy ? "false" : "true";
    response.headers["x-naim-controller-runtime-target-node"] = target.node_name;
    response.headers["x-naim-controller-runtime-total-ms"] =
        std::to_string(static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started_at)
                .count()));
    return response;
  };
  if (target.route_via_hostd_proxy) {
    return annotate_response(SendHostdRuntimeProxyRequest(
        resolution, HostdRuntimeRequest(
                        resolution, target, method, path, body, request_id, effective_headers)));
  }
  return annotate_response(
      SendControllerHttpRequest(target, method, path, body, effective_headers));
}

naim::controller::RuntimeProxyRequest InteractionHttpSupport::HostdRuntimeRequest(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::controller::ControllerEndpointTarget& target,
    const std::string& method,
    const std::string& path,
    const std::string& body,
    const std::string& request_id,
    const std::vector<std::pair<std::string, std::string>>& headers) {
  naim::controller::RuntimeProxyRequest request;
  request.target = target;
  request.method = method;
  request.path = path;
  request.body = body;
  request.headers = headers;
  request.policy = "runtime";
  request.queue_name = resolution.desired_state.plane_name;
  request.request_id = request_id;
  request.subject = "runtime";
  request.superseded_message = "superseded runtime HTTP proxy request";
  request.decode_chunks = true;
  request.timeout = kHostdRuntimeProxyWait;
  return request;
}

HttpResponse InteractionHttpSupport::SendHostdRuntimeProxyRequest(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::controller::RuntimeProxyRequest& request) const {
  const auto result = naim::controller::RuntimeProxyQueue(resolution.db_path).Send(request);
  if (const auto* local = result.local()) {
    return BuildJsonResponse(
        naim::controller::ServiceOutcomeCode::Of(local->outcome), local->payload, {});
  }
  return result.AsAnswer();
}

naim::controller::InteractionStreamingUpstreamConnection
InteractionHttpSupport::OpenRuntimeStream(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::controller::ControllerEndpointTarget& target,
    const std::string& request_id, const std::string& body) const {
  std::vector<std::pair<std::string, std::string>> headers{
      {"Accept", "text/event-stream"}, {"X-Naim-Request-Id", request_id}};
  if (!target.direct_proxy_token.empty())
    headers.emplace_back("X-Naim-Interaction-Direct-Proxy-Token",
                         target.direct_proxy_token);
  if (!target.route_via_hostd_proxy)
    return naim::OpenInteractionStreamRequest(target, request_id, body,
                                              "/v1/chat/completions", headers);
  auto request = HostdRuntimeRequest(
      resolution, target, "POST", "/v1/chat/completions", body, request_id, headers);
  request.superseded_message = "superseded runtime stream";
  const auto stream =
      std::make_shared<naim::controller::RuntimeProxyStream>(resolution.db_path, request);
  auto read = [stream] { return stream->Read(); };
  auto close = [stream] { stream->Close(); };
  try {
    std::string wire;
    std::size_t end = std::string::npos;
    while ((end = wire.find("\r\n\r\n")) == std::string::npos) {
      if (wire.size() > 65536)
        throw std::runtime_error("runtime response headers exceed limit");
      auto chunk = read();
      if (chunk.empty())
        throw std::runtime_error("runtime stream ended before headers");
      wire += chunk;
    }
    // Parse only transport headers. SSE decoding remains in the shared
    // interaction parser.
    std::istringstream input(wire.substr(0, end));
    std::string protocol, line;
    int status = 0;
    input >> protocol >> status;
    std::getline(input, line);
    std::map<std::string, std::string> response_headers;
    while (std::getline(input, line)) {
      auto colon = line.find(':');
      if (colon != line.npos)
        response_headers[LowercaseAscii(TrimAscii(line.substr(0, colon)))] =
            TrimAscii(line.substr(colon + 1));
    }
    if (status != 200 || response_headers["content-type"].find(
                             "text/event-stream") == std::string::npos)
      throw naim::controller::InteractionUpstreamHttpError(
          status ? status : 502, "{}");
    return {LowercaseAscii(response_headers["transfer-encoding"]).contains("chunked"),
            std::move(response_headers), wire.substr(end + 4), read, close};
  } catch (...) {
    close();
    throw;
  }
}

void InteractionHttpSupport::SendHttpResponse(
    naim::platform::SocketHandle client_fd,
    const HttpResponse& response) const {
  naim::controller::ControllerNetworkManager::SendHttpResponse(client_fd, response);
}

void InteractionHttpSupport::ShutdownAndCloseSocket(
    naim::platform::SocketHandle client_fd) const {
  naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
}

bool InteractionHttpSupport::SendSseHeaders(
    naim::platform::SocketHandle client_fd,
    const std::map<std::string, std::string>& headers) const {
  return naim::controller::ControllerNetworkManager::SendSseHeaders(client_fd, headers);
}

bool InteractionHttpSupport::SendAll(
    naim::platform::SocketHandle fd,
    const std::string& payload) const {
  return naim::controller::ControllerNetworkManager::SendAll(fd, payload);
}

}  // namespace naim::controller
