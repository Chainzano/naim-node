#include "naim/runtime/interaction/interaction_runtime_server.h"
#include "naim/control/interaction/interaction_upstream_event_parser.h"
#include "naim/control/interaction/provided_context_policy.h"
#include "naim/http/scoped_interaction_client_cancellation.h"

#include "naim/control/interaction/interaction_upstream_event_parser.h"
#include "naim/control/interaction/provided_context_policy.h"
#include "naim/http/scoped_interaction_client_cancellation.h"
#include "naim/runtime/interaction/interaction_prompt_budget.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <csignal>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <thread>

#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_context_compression_service.h"
#include "naim/control/interaction/interaction_payload_builder.h"
#include "naim/control/interaction/interaction_response_features.h"
#include "naim/control/interaction/interaction_runtime_request_codec.h"
#include "naim/control/interaction/interaction_text_post_processor.h"
#include "naim/control/skills/plane_skills_service.h"
#include "naim/http/controller_http_server_support.h"
#include "naim/http/controller_network_manager.h"
#include "naim/runtime/interaction/tool_disclosure_service.h"
#include "naim/runtime/runtime_status.h"
#include "naim/state/plane_runtime_token.h"
#include "naim/control/interaction/interaction_kv_scope.h"
#include "naim/state/state_json.h"

namespace naim::interaction_runtime {

namespace {

std::atomic<bool>* g_stop_requested = nullptr;
constexpr const char* kSkillsSystemInstructionPayloadKey =
    "_naim_skills_system_instruction";
constexpr const char* kAppliedSkillsPayloadKey = "_naim_applied_skills";
constexpr const char* kSkillsSessionIdPayloadKey = "_naim_skills_session_id";
constexpr const char* kSkillResolutionModePayloadKey = "_naim_skill_resolution_mode";
constexpr const char* kBrowsingSystemInstructionPayloadKey =
    "_naim_browsing_system_instruction";
constexpr const char* kBrowsingSummaryPayloadKey = "_naim_browsing_summary";
constexpr const char* kWebGatewayContextPayloadKey = "_naim_webgateway_context";
constexpr const char* kWebGatewayPolicyPayloadKey = "_naim_webgateway_policy";
constexpr const char* kWebGatewayReviewPayloadKey = "_naim_webgateway_review";

void SignalHandler(int) {
  if (g_stop_requested != nullptr) {
    g_stop_requested->store(true);
  }
}

std::string LowercaseCopy(std::string value) {
  for (char& ch : value) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return value;
}

bool RequestWantsStream(const HttpRequest& request) {
  if (request.path == "/v1/chat/completions/stream") {
    return true;
  }
  try {
    const auto wrapped_request =
        naim::controller::InteractionRuntimeRequestCodec{}.Deserialize(request.body);
    return wrapped_request.force_stream;
  } catch (const std::exception&) {
  }
  try {
    const auto payload = nlohmann::json::parse(request.body);
    return payload.is_object() && payload.value("stream", false);
  } catch (const std::exception&) {
  }
  return false;
}

bool DirectProxyTokenMatches(
    const HttpRequest& request,
    const std::string& expected_token) {
  if (expected_token.empty()) {
    return true;
  }
  const auto it = request.headers.find("x-naim-interaction-direct-proxy-token");
  return it != request.headers.end() &&
         naim::PlaneRuntimeTokenMatches(it->second, expected_token);
}

std::optional<std::string> FindRequestHeader(
    const HttpRequest& request,
    const std::string& key) {
  const auto it = request.headers.find(LowercaseCopy(key));
  if (it == request.headers.end() || it->second.empty()) {
    return std::nullopt;
  }
  return it->second;
}

bool HasExplicitSkillIds(const nlohmann::json& payload) {
  return payload.contains("skill_ids") && payload.at("skill_ids").is_array() &&
         !payload.at("skill_ids").empty();
}


int ParsePositiveIntOr(const std::string& value, int fallback) {
  try {
    const int parsed = std::stoi(value);
    return parsed > 0 ? parsed : fallback;
  } catch (const std::exception&) {
    return fallback;
  }
}

std::string ReadJsonStringOrDefault(
    const nlohmann::json& payload,
    const std::string& key,
    std::string default_value = {}) {
  const auto it = payload.find(key);
  if (it == payload.end() || it->is_null() || !it->is_string()) {
    return default_value;
  }
  return it->get<std::string>();
}

std::string LastUserMessageContent(
    const naim::controller::InteractionRequestContext& context) {
  if (!context.payload.contains("messages") ||
      !context.payload.at("messages").is_array()) {
    return "";
  }
  const auto& messages = context.payload.at("messages");
  for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
    if (it->is_object() && it->value("role", std::string{}) == "user" &&
        it->contains("content") && it->at("content").is_string()) {
      return it->at("content").get<std::string>();
    }
  }
  return "";
}

nlohmann::json ConversationSlice(
    const naim::controller::InteractionRequestContext& context) {
  if (context.payload.contains("messages") &&
      context.payload.at("messages").is_array()) {
    return context.payload.at("messages");
  }
  return nlohmann::json::array();
}

std::string ReadPersistedBrowsingMode(
    const naim::controller::InteractionRequestContext& context) {
  const nlohmann::json& state =
      context.payload.contains(naim::controller::kInteractionSessionContextStatePayloadKey) &&
              context.payload.at(naim::controller::kInteractionSessionContextStatePayloadKey)
                  .is_object()
          ? context.payload.at(naim::controller::kInteractionSessionContextStatePayloadKey)
          : context.session_context_state;
  if (!state.is_object()) {
    return "auto";
  }
  const std::string mode = state.value("browsing_mode", std::string{});
  if (mode == "enabled" || mode == "disabled") {
    return mode;
  }
  return "auto";
}

nlohmann::json BuildDisabledWebGatewayContext() {
  return nlohmann::json{
      {"mode", "disabled"},
      {"mode_source", "default_off"},
      {"plane_enabled", false},
      {"ready", false},
      {"session_backend", "broker_fallback"},
      {"rendered_browser_enabled", true},
      {"rendered_browser_ready", false},
      {"login_enabled", false},
      {"toggle_only", false},
      {"decision", "disabled"},
      {"reason", "web_mode_disabled"},
      {"lookup_state", "disabled"},
      {"lookup_attempted", false},
      {"lookup_required", false},
      {"evidence_attached", false},
      {"searches", nlohmann::json::array()},
      {"sources", nlohmann::json::array()},
      {"errors", nlohmann::json::array()},
      {"refusal", nullptr},
      {"response_policy", nlohmann::json::object()},
  };
}

nlohmann::json BuildUnavailableWebGatewayContext(
    const std::string& reason,
    const std::string& error_message) {
  nlohmann::json context = BuildDisabledWebGatewayContext();
  context["mode"] = "enabled";
  context["mode_source"] = "webgateway_unreachable";
  context["plane_enabled"] = true;
  context["decision"] = "unavailable";
  context["reason"] = reason.empty() ? "webgateway_unavailable" : reason;
  context["lookup_state"] = "required_but_unavailable";
  context["lookup_attempted"] = false;
  context["lookup_required"] = true;
  context["response_policy"] = nlohmann::json{
      {"must_disclose_web_unavailable", true},
      {"must_not_suggest_local_access", false},
      {"must_refuse_upload", false},
      {"must_use_only_evidence", false},
      {"must_not_claim_unverified_web_lookup", true},
      {"blocked_reason", nullptr},
      {"unavailable_disclaimer",
       "Web browsing was unavailable for this request, so I could not verify fresh public sources online."},
  };
  if (!error_message.empty()) {
    context["errors"] = nlohmann::json::array(
        {nlohmann::json{{"code", reason.empty() ? "webgateway_unavailable" : reason},
                        {"message", error_message}}});
  }
  return context;
}

void ApplyWebGatewayPayload(
    naim::controller::InteractionRequestContext* context,
    const nlohmann::json& webgateway_context,
    const nlohmann::json& response_policy,
    const std::string& model_instruction,
    const std::optional<std::string>& refusal,
    const std::string& decision) {
  if (context == nullptr) {
    return;
  }
  if (!model_instruction.empty()) {
    context->payload[kBrowsingSystemInstructionPayloadKey] = model_instruction;
  }
  context->payload[kBrowsingSummaryPayloadKey] = webgateway_context;
  context->payload[kWebGatewayContextPayloadKey] = webgateway_context;
  context->payload[kWebGatewayPolicyPayloadKey] = response_policy;
  context->payload[kWebGatewayReviewPayloadKey] =
      nlohmann::json{
          {"decision", decision},
          {"response_policy", response_policy},
          {"evidence_sources",
           webgateway_context.value("sources", nlohmann::json::array())},
          {"refusal", refusal.has_value() ? nlohmann::json(*refusal) : nlohmann::json(nullptr)},
      };
}

std::optional<std::string> ExtractAssistantContent(const nlohmann::json& payload) {
  if (!payload.is_object() || !payload.contains("choices") ||
      !payload.at("choices").is_array() || payload.at("choices").empty() ||
      !payload.at("choices").at(0).is_object()) {
    return std::nullopt;
  }
  const auto& choice = payload.at("choices").at(0);
  if (choice.contains("message") && choice.at("message").is_object() &&
      choice.at("message").contains("content") &&
      choice.at("message").at("content").is_string()) {
    return choice.at("message").at("content").get<std::string>();
  }
  if (choice.contains("text") && choice.at("text").is_string()) {
    return choice.at("text").get<std::string>();
  }
  return std::nullopt;
}

void SetAssistantContent(nlohmann::json* payload, const std::string& content) {
  if (payload == nullptr || !payload->is_object() || !payload->contains("choices") ||
      !payload->at("choices").is_array() || payload->at("choices").empty() ||
      !payload->at("choices").at(0).is_object()) {
    return;
  }
  auto& choice = payload->at("choices").at(0);
  if (choice.contains("message") && choice.at("message").is_object()) {
    choice.at("message")["content"] = content;
    return;
  }
  if (choice.contains("text")) {
    choice["text"] = content;
  }
}

void SetNoResolvedSkills(naim::controller::InteractionRequestContext* context) {
  if (context == nullptr) {
    return;
  }
  context->payload[kAppliedSkillsPayloadKey] = nlohmann::json::array();
  context->payload[kSkillResolutionModePayloadKey] = "none";
}

std::vector<std::pair<std::string, std::string>> JsonHeaders() {
  return {{"Accept", "application/json"}, {"Content-Type", "application/json"}};
}

struct DisclosureResult {
  std::string body;
  std::optional<HttpResponse> completed;
  std::optional<HttpResponse> rejected;
  bool active = false;
};

DisclosureResult ResolveToolDisclosure(
    const std::string& body,
    const naim::DesiredState& state,
    const naim::controller::ControllerEndpointTarget& upstream) {
  DisclosureResult result{body, std::nullopt, std::nullopt, false};
  const auto request = nlohmann::json::parse(body, nullptr, false);
  const bool enabled = state.tool_disclosure.has_value() &&
                       state.tool_disclosure->enabled;
  const int minimum = enabled ? state.tool_disclosure->minimum_schema_bytes : 12288;
  ToolDisclosureService disclosure(request, enabled, minimum);
  if (!disclosure.active()) return result;
  auto initial_body = disclosure.initial_request().dump();
  result.rejected = InteractionPromptBudget{upstream}.Prepare(&initial_body);
  if (result.rejected) return result;
  const HttpResponse first = SendControllerHttpRequest(
      upstream, "POST", "/chat/completions", initial_body,
      {{"Accept", "application/json"}});
  if (first.status_code != 200) return result;
  const auto payload = nlohmann::json::parse(first.body, nullptr, false);
  if (!payload.is_object() || !payload.contains("choices") ||
      !payload.at("choices").is_array() || payload.at("choices").empty()) return result;
  const auto& first_choice = payload.at("choices").at(0);
  if (!first_choice.is_object() || !first_choice.contains("message") ||
      !first_choice.at("message").is_object()) return result;
  const auto& first_message = first_choice.at("message");
  if (!disclosure.IsInternalCall(payload) &&
      first_message.contains("tool_calls") &&
      first_message.at("tool_calls").is_array() &&
      !first_message.at("tool_calls").empty()) return result;
  if (!disclosure.IsInternalCall(payload)) {
    if (!first_message.contains("content") ||
        !first_message.at("content").is_string() ||
        first_message.at("content").get<std::string>().empty()) return result;
    result.completed = first;
    result.active = true;
    return result;
  }
  const auto continuation = disclosure.ContinueAfter(payload);
  if (!continuation.has_value()) return result;
  result.body = continuation->dump();
  result.active = *continuation != disclosure.original_request();
  return result;
}

nlohmann::json DisclosureSseChunk(const nlohmann::json& response) {
  const auto& choice = response.at("choices").at(0);
  const auto& message = choice.at("message");
  nlohmann::json delta = {{"role", "assistant"}};
  if (message.contains("content")) delta["content"] = message.at("content");
  if (message.contains("tool_calls")) delta["tool_calls"] = message.at("tool_calls");
  nlohmann::json chunk = {
      {"id", response.value("id", std::string{})},
      {"model", response.value("model", std::string{})},
      {"choices", nlohmann::json::array({nlohmann::json{
          {"index", 0}, {"delta", delta},
          {"finish_reason", choice.value("finish_reason", std::string("stop"))}}})}};
  if (response.contains("usage")) chunk["usage"] = response.at("usage");
  return chunk;
}

std::map<std::string, std::string> BuildCompressionHeaders(
    const naim::controller::InteractionRequestContext& request_context) {
  std::map<std::string, std::string> headers;
  if (!request_context.payload.contains(naim::controller::kInteractionSessionContextStatePayloadKey) ||
      !request_context.payload.at(naim::controller::kInteractionSessionContextStatePayloadKey)
           .is_object()) {
    return headers;
  }
  const auto& context_state =
      request_context.payload.at(naim::controller::kInteractionSessionContextStatePayloadKey);
  if (!context_state.contains("context_compression") ||
      !context_state.at("context_compression").is_object()) {
    return headers;
  }
  const auto& compression = context_state.at("context_compression");
  headers["x-naim-context-compression-enabled"] =
      compression.value("enabled", false) ? "true" : "false";
  headers["x-naim-context-compression-status"] =
      compression.value("status", std::string("none"));
  headers["x-naim-dialog-estimate-before"] =
      std::to_string(compression.value("dialog_estimate_before", 0));
  headers["x-naim-dialog-estimate-after"] =
      std::to_string(compression.value("dialog_estimate_after", 0));
  headers["x-naim-context-compression-ratio"] =
      std::to_string(compression.value("compression_ratio", 1.0));
  return headers;
}

void AddRuntimeTelemetryHeaders(
    HttpResponse* response,
    bool local_raw_execution,
    int skills_resolve_ms,
    int context_compression_ms,
    int prompt_build_ms,
    int local_runtime_ms) {
  if (response == nullptr) {
    return;
  }
  response->headers["x-naim-local-raw-execution"] =
      local_raw_execution ? "true" : "false";
  response->headers["x-naim-skills-resolve-ms"] =
      std::to_string(skills_resolve_ms);
  response->headers["x-naim-context-compression-ms"] =
      std::to_string(context_compression_ms);
  response->headers["x-naim-prompt-build-ms"] = std::to_string(prompt_build_ms);
  response->headers["x-naim-runtime-local-execution-ms"] =
      std::to_string(local_runtime_ms);
}

HttpResponse SanitizeJsonChatResponse(HttpResponse response, bool machine_contract) {
  if (machine_contract) {
    return response;
  }
  if (response.status_code < 200 || response.status_code >= 300 || response.body.empty()) {
    return response;
  }
  nlohmann::json payload = nlohmann::json::parse(response.body, nullptr, false);
  if (payload.is_discarded() || !payload.is_object()) {
    return response;
  }
  const naim::controller::InteractionTextPostProcessor post_processor;
  if (payload.contains("choices") && payload.at("choices").is_array() &&
      !payload.at("choices").empty() && payload.at("choices").at(0).is_object()) {
    auto& first_choice = payload.at("choices").at(0);
    if (first_choice.contains("message") && first_choice.at("message").is_object()) {
      auto& message = first_choice.at("message");
      if (message.contains("content") && !message.at("content").is_null()) {
        message["content"] = post_processor.ExtractInteractionText(
            nlohmann::json{{"choices", nlohmann::json::array({first_choice})}});
        response.body = payload.dump();
      }
      return response;
    }
    if (first_choice.contains("text") && first_choice.at("text").is_string()) {
      first_choice["text"] = post_processor.SanitizeInteractionText(
          first_choice.at("text").get<std::string>());
      response.body = payload.dump();
    }
  }
  return response;
}

bool HasStructuredOutputContract(const nlohmann::json& payload) {
  return (payload.contains("response_format") &&
          payload.at("response_format").is_object()) ||
         (payload.contains("structured_outputs") &&
          (payload.at("structured_outputs").is_object() ||
           payload.at("structured_outputs").is_string()));
}

}  // namespace

InteractionRuntimeServer::InteractionRuntimeServer(InteractionRuntimeConfig config)
    : config_(std::move(config)) {}

InteractionRuntimeServer::~InteractionRuntimeServer() {
  RequestStop();
}

int InteractionRuntimeServer::Run() {
  std::filesystem::create_directories(config_.status_path.parent_path());
  WriteRuntimeStatus("starting", false);
  SetReadyFile(false);

  g_stop_requested = &stop_requested_;
  std::signal(SIGINT, SignalHandler);
  std::signal(SIGTERM, SignalHandler);

  listen_fd_ = naim::controller::ControllerNetworkManager::CreateListenSocket(
      config_.listen_host,
      config_.port);
  WriteRuntimeStatus("running", true);
  SetReadyFile(true);

  try {
    AcceptLoop();
  } catch (...) {
    WriteRuntimeStatus("stopped", false);
    SetReadyFile(false);
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(listen_fd_);
    listen_fd_ = naim::platform::kInvalidSocket;
    throw;
  }

  WriteRuntimeStatus("stopped", false);
  SetReadyFile(false);
  naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(listen_fd_);
  listen_fd_ = naim::platform::kInvalidSocket;
  return 0;
}

void InteractionRuntimeServer::RequestStop() {
  const bool was_requested = stop_requested_.exchange(true);
  if (!was_requested && naim::platform::IsSocketValid(listen_fd_)) {
    WriteRuntimeStatus("stopping", false);
    SetReadyFile(false);
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(listen_fd_);
  }
}

void InteractionRuntimeServer::AcceptLoop() {
  while (!stop_requested_.load()) {
    const auto client_fd = accept(listen_fd_, nullptr, nullptr);
    if (!naim::platform::IsSocketValid(client_fd)) {
      if (stop_requested_.load() || naim::platform::LastSocketErrorWasInterrupted()) {
        continue;
      }
      throw std::runtime_error(
          "accept failed: " + naim::controller::ControllerNetworkManager::SocketErrorMessage());
    }
    if (!connection_limiter_.TryAcquire()) {
      naim::controller::ControllerNetworkManager::SendHttpResponse(
          client_fd,
          BuildJsonResponse(
              503,
              nlohmann::json{{"error", "connection_limit_reached"},
                             {"message", "too many concurrent connections"}}));
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(
          client_fd);
      continue;
    }
    std::thread([this, client_fd]() {
      naim::core::ActiveConnectionScope connection_scope(&connection_limiter_);
      HandleClient(client_fd);
    }).detach();
  }
}

void InteractionRuntimeServer::HandleClient(naim::platform::SocketHandle client_fd) {
  const auto read_result = naim::core::ReadBoundedHttpRequest(
      client_fd, naim::core::BoundedHttpReadLimits{},
      [](const std::string &request_data) {
        return naim::controller::ControllerHttpServerSupport::
            ExpectedRequestBytes(request_data);
      });
  if (read_result.status != naim::core::BoundedHttpReadStatus::complete) {
    const int status_code =
        naim::core::BoundedHttpReadStatusCode(read_result.status);
    if (status_code != 0) {
      naim::controller::ControllerNetworkManager::SendHttpResponse(
          client_fd,
          BuildJsonResponse(status_code,
                            nlohmann::json{{"error", "invalid_http_request"},
                                           {"message", read_result.message}}));
    }
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }

  try {
    const HttpRequest request =
        naim::controller::ControllerHttpServerSupport::ParseHttpRequest(
            read_result.request_data);
    if (request.method == "POST" &&
        (request.path == "/v1/chat/completions" ||
         request.path == "/v1/chat/completions/stream")) {
      if (RequestWantsStream(request)) {
        ExecuteStream(client_fd, request);
        return;
      }
    }
    std::optional<ScopedInteractionClientCancellation> cancellation;
    if (request.method == "POST" &&
        (request.path == "/v1/chat/completions" ||
         request.path == "/v1/chat/completions/prepare"))
      cancellation.emplace(client_fd);
    naim::controller::ControllerNetworkManager::SendHttpResponse(
        client_fd,
        HandleRequest(request));
  } catch (const std::exception& error) {
    naim::controller::ControllerNetworkManager::SendHttpResponse(
        client_fd,
        BuildJsonResponse(
            500,
            nlohmann::json{
                {"error", "internal_error"},
                {"message", error.what()},
            }));
  }
  naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
}

HttpResponse InteractionRuntimeServer::HandleRequest(const HttpRequest& request) {
  if (request.method == "GET") {
    return HandleGet(request);
  }
  if (request.method == "POST") {
    return HandlePost(request);
  }
  return BuildJsonResponse(
      405,
      nlohmann::json{{"error", "method_not_allowed"}, {"message", "method not allowed"}});
}

HttpResponse InteractionRuntimeServer::HandleGet(const HttpRequest& request) {
  const auto parts = SplitPath(request.path);
  if (parts.size() == 1 && parts[0] == "health") {
    return BuildJsonResponse(200, nlohmann::json{{"ok", true}, {"ready", true}});
  }
  if (parts.size() == 2 && parts[0] == "v1" && parts[1] == "models") {
    if (!DirectProxyTokenMatches(request, config_.direct_proxy_token)) {
      return BuildJsonResponse(
          401,
          nlohmann::json{
              {"error", "unauthorized"},
              {"message", "interaction runtime requires controller direct proxy token"}});
    }
    return SendControllerHttpRequest(UpstreamTarget(), "GET", "/models");
  }
  return BuildJsonResponse(
      404,
      nlohmann::json{{"error", "not_found"}, {"message", "route not found"}});
}

HttpResponse InteractionRuntimeServer::HandlePost(const HttpRequest& request) {
  if (request.path == "/v1/chat/completions" ||
      request.path == "/v1/chat/completions/stream" ||
      request.path == "/v1/chat/completions/prepare") {
    if (!DirectProxyTokenMatches(request, config_.direct_proxy_token)) {
      return BuildJsonResponse(
          401,
          nlohmann::json{
              {"error", "unauthorized"},
              {"message", "interaction runtime requires controller direct proxy token"}});
    }
    return request.path == "/v1/chat/completions/prepare"
               ? PrepareConversation(request)
               : ExecuteNonStream(request);
  }
  return BuildJsonResponse(
      404,
      nlohmann::json{{"error", "not_found"}, {"message", "route not found"}});
}

HttpResponse
InteractionRuntimeServer::PrepareConversation(const HttpRequest &request) {
  if (ShouldProxyRawRequestThroughController(request))
    return ProxyRawRequestThroughController(
        request, "/api/v1/planes/" + config_.plane_name +
                     "/interaction/chat/completions/prepare");
  auto wrapped = TryBuildWrappedRuntimeExecution(request);
  if (!wrapped) {
    const auto payload = nlohmann::json::parse(request.body);
    if (!naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(payload))
      return BuildJsonResponse(400, {{"error", "provided_context_required"}});
    wrapped = BuildDirectRuntimeExecution(request);
  }
  auto &execution = *wrapped;
  if (!naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          execution.request_context.payload) ||
      execution.force_stream ||
      execution.request_context.payload.value("stream", false) ||
      execution.request_context.payload.contains("stream_options"))
    return BuildJsonResponse(400, {{"error", "provided_preparation_required"}});
  const auto body = naim::controller::BuildInteractionUpstreamBodyPayload(
      execution.resolution, execution.request_context.payload, false,
      execution.resolved_policy, execution.structured_output_json);
  return InteractionPromptBudget{UpstreamTarget()}.Inspect(body);
}

HttpResponse InteractionRuntimeServer::ExecuteNonStream(const HttpRequest& request) {
  if (ShouldProxyRawRequestThroughController(request)) {
    return ProxyRawRequestThroughController(
        request,
        "/api/v1/planes/" + config_.plane_name + "/interaction/chat/completions");
  }
  const auto local_started_at = std::chrono::steady_clock::now();
  auto execution = BuildRuntimeExecution(request);
  if (naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(execution.request_context.payload)) {
    auto body = naim::controller::BuildInteractionUpstreamBodyPayload(
        execution.resolution, execution.request_context.payload, false,
        execution.resolved_policy, execution.structured_output_json);
    // No browsing, compression, profile or tool-disclosure callback runs in
    // this stateless path. The controller requires this downstream ack.
    if (const auto error = InteractionPromptBudget{UpstreamTarget()}.Prepare(&body)) return *error;
    auto response = SendControllerHttpRequest(UpstreamTarget(), "POST", "/chat/completions", body,
                                              {{"Accept", "application/json"}});
    response.headers["x-naim-context-mode"] = "provided_only";
    return SanitizeJsonChatResponse(std::move(response), execution.structured_output_json);
  }
  const auto browsing_started_at = std::chrono::steady_clock::now();
  const int browsing_resolve_ms =
      ResolvePlaneOwnedBrowsing(execution.resolution, &execution.request_context);
  const auto browsing_finished_at = std::chrono::steady_clock::now();
  const auto browsing_context = execution.request_context.payload.value(
      kWebGatewayContextPayloadKey, nlohmann::json::object());
  const auto lookup_state = browsing_context.value("lookup_state", std::string("disabled"));
  if (lookup_state == "blocked") {
    return BuildJsonResponse(
        403, nlohmann::json{{"error", "webgateway_request_blocked"},
                            {"message", "WebGateway policy blocked this browsing request"},
                            {"retryable", false}, {"webgateway", browsing_context}});
  }
  if (lookup_state == "required_but_unavailable") {
    return BuildJsonResponse(
        503, nlohmann::json{{"error", "webgateway_required_unavailable"},
                            {"message", "Required WebGateway evidence is unavailable"},
                            {"retryable", true}, {"webgateway", browsing_context}});
  }
  const auto compression_started_at = std::chrono::steady_clock::now();
  naim::controller::InteractionContextCompressionService().Apply(
      execution.resolution,
      &execution.request_context);
  const auto compression_finished_at = std::chrono::steady_clock::now();
  const auto prompt_started_at = std::chrono::steady_clock::now();
  const std::string upstream_body = naim::controller::BuildInteractionUpstreamBodyPayload(
      execution.resolution,
      execution.request_context.payload,
      execution.force_stream,
      execution.resolved_policy,
      execution.structured_output_json);
  const auto prompt_finished_at = std::chrono::steady_clock::now();
  auto disclosure = ResolveToolDisclosure(
      upstream_body, execution.resolution.desired_state, UpstreamTarget());
  if (disclosure.rejected) return *disclosure.rejected;
  if (!disclosure.completed) {
    if (const auto error = InteractionPromptBudget{UpstreamTarget()}.Prepare(&disclosure.body)) return *error;
  }
  HttpResponse response = disclosure.completed.has_value()
      ? *disclosure.completed
      : SendControllerHttpRequest(
            UpstreamTarget(), "POST", "/chat/completions", disclosure.body,
            {{"Accept", "application/json"}});
  response.headers["x-naim-tool-disclosure"] = disclosure.active ? "active" : "off";
  ReviewPlaneOwnedBrowsingResponse(
      execution.resolution,
      execution.request_context,
      &response);
  for (const auto& [name, value] : BuildCompressionHeaders(execution.request_context)) {
    response.headers[name] = value;
  }
  response.headers["x-naim-webgateway-resolve-ms"] =
      std::to_string(browsing_resolve_ms);
  response.headers["x-naim-webgateway-total-ms"] =
      std::to_string(static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              browsing_finished_at - browsing_started_at)
              .count()));
  AddRuntimeTelemetryHeaders(
      &response,
      execution.local_raw_execution,
      execution.skills_resolve_ms,
      static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                           compression_finished_at - compression_started_at)
                           .count()),
      static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                           prompt_finished_at - prompt_started_at)
                           .count()),
      static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                           prompt_finished_at - local_started_at)
                           .count()));
  return SanitizeJsonChatResponse(std::move(response), execution.structured_output_json);
}

void InteractionRuntimeServer::ExecuteStream(
    naim::platform::SocketHandle client_fd,
    const HttpRequest& request) {
  if (!DirectProxyTokenMatches(request, config_.direct_proxy_token)) {
    naim::controller::ControllerNetworkManager::SendHttpResponse(
        client_fd,
        BuildJsonResponse(
            401,
            nlohmann::json{
                {"error", "unauthorized"},
                {"message", "interaction runtime requires controller direct proxy token"}}));
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  ScopedInteractionClientCancellation cancellation(client_fd);
  if (ShouldProxyRawRequestThroughController(request)) {
    ProxyRawStreamThroughController(
        client_fd,
        request,
        "/api/v1/planes/" + config_.plane_name + "/interaction/chat/completions/stream");
    return;
  }
  const auto local_started_at = std::chrono::steady_clock::now();
  auto execution = BuildRuntimeExecution(request);
  if (naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(execution.request_context.payload)) {
    auto body = naim::controller::BuildInteractionUpstreamBodyPayload(
        execution.resolution, execution.request_context.payload, true,
        execution.resolved_policy, execution.structured_output_json);
    if (const auto error = InteractionPromptBudget{UpstreamTarget()}.Prepare(&body)) {
      naim::controller::ControllerNetworkManager::SendHttpResponse(client_fd, *error);
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
      return;
    }
    auto upstream = OpenInteractionStreamRequest(UpstreamTarget(), "provided-context", body, "/chat/completions");
    try {
      if (!naim::controller::ControllerNetworkManager::SendSseHeaders(client_fd, {{"x-naim-context-mode", "provided_only"}}))
        throw std::runtime_error("The provided-context stream client closed");
      std::string transport_buffer = std::move(upstream.initial_body);
      bool finished = false;
      for (;;) {
        std::string data;
        if (upstream.chunked_transfer)
          naim::controller::InteractionUpstreamEventParser{}.DecodeAvailableChunkedHttpBody(transport_buffer, &data, &finished);
        else data.swap(transport_buffer);
        if (!data.empty() && !naim::controller::ControllerNetworkManager::SendAll(client_fd, data)) break;
        if (finished) break;
        const auto chunk = upstream.read_next_chunk();
        if (chunk.empty()) break;
        transport_buffer += chunk;
      }
    } catch (...) {
      if (upstream.close) upstream.close();
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
      return;
    }
    if (upstream.close) upstream.close();
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  execution.force_stream = true;
  const auto browsing_started_at = std::chrono::steady_clock::now();
  const int browsing_resolve_ms =
      ResolvePlaneOwnedBrowsing(execution.resolution, &execution.request_context);
  const auto browsing_finished_at = std::chrono::steady_clock::now();
  const auto browsing_context = execution.request_context.payload.value(
      kWebGatewayContextPayloadKey, nlohmann::json::object());
  const auto lookup_state = browsing_context.value("lookup_state", std::string("disabled"));
  if (lookup_state == "blocked" || lookup_state == "required_but_unavailable") {
    const bool unavailable = lookup_state == "required_but_unavailable";
    if (naim::controller::ControllerNetworkManager::SendSseHeaders(client_fd, {})) {
      const nlohmann::json error = {
          {"error", {{"code", unavailable ? "webgateway_required_unavailable"
                                               : "webgateway_request_blocked"},
                     {"message", unavailable ? "Required WebGateway evidence is unavailable"
                                              : "WebGateway policy blocked this browsing request"},
                     {"retryable", unavailable}}},
          {"webgateway", browsing_context}};
      naim::controller::ControllerNetworkManager::SendAll(
          client_fd, "data: " + error.dump() + "\n\ndata: [DONE]\n\n");
    }
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  const auto compression_started_at = std::chrono::steady_clock::now();
  naim::controller::InteractionContextCompressionService().Apply(
      execution.resolution,
      &execution.request_context);
  const auto compression_finished_at = std::chrono::steady_clock::now();
  const auto prompt_started_at = std::chrono::steady_clock::now();
  const bool review_before_publish =
      execution.request_context.payload.contains(kWebGatewayReviewPayloadKey) &&
      execution.request_context.payload.at(kWebGatewayReviewPayloadKey).is_object() &&
      lookup_state != "disabled" && lookup_state != "disabled_by_user" &&
      lookup_state != "enabled_not_needed" && lookup_state != "enabled_toggle_only" &&
      !execution.structured_output_json;
  if (review_before_publish) {
    std::string reviewed_body = naim::controller::BuildInteractionUpstreamBodyPayload(
        execution.resolution, execution.request_context.payload, false,
        execution.resolved_policy, false);
    const auto budget_error = InteractionPromptBudget{UpstreamTarget()}.Prepare(&reviewed_body);
    HttpResponse reviewed_response = budget_error ? *budget_error : SendControllerHttpRequest(
        UpstreamTarget(), "POST", "/chat/completions", reviewed_body,
        {{"Accept", "application/json"}});
    ReviewPlaneOwnedBrowsingResponse(
        execution.resolution, execution.request_context, &reviewed_response);
    if (!naim::controller::ControllerNetworkManager::SendSseHeaders(client_fd, {})) {
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
      return;
    }
    if (reviewed_response.status_code != 200) {
      const auto error_payload = nlohmann::json::parse(
          reviewed_response.body, nullptr, false);
      const nlohmann::json safe_error = error_payload.is_object()
          ? error_payload
          : nlohmann::json{{"error", "webgateway_review_failed"}, {"retryable", true}};
      naim::controller::ControllerNetworkManager::SendAll(
          client_fd, "data: " + safe_error.dump() + "\n\ndata: [DONE]\n\n");
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
      return;
    }
    const auto reviewed_payload = nlohmann::json::parse(
        reviewed_response.body, nullptr, false);
    const auto content = reviewed_payload.is_object()
        ? ExtractAssistantContent(reviewed_payload)
        : std::optional<std::string>{};
    if (!content.has_value()) {
      const nlohmann::json error = {
          {"error", "webgateway_review_invalid_response"}, {"retryable", true}};
      naim::controller::ControllerNetworkManager::SendAll(
          client_fd, "data: " + error.dump() + "\n\ndata: [DONE]\n\n");
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
      return;
    }
    nlohmann::json chunk = {
        {"model", reviewed_payload.value("model", std::string{})},
        {"choices", nlohmann::json::array({nlohmann::json{
             {"index", 0}, {"delta", {{"content", *content}}}, {"finish_reason", "stop"}}})}};
    if (reviewed_payload.contains("usage")) chunk["usage"] = reviewed_payload["usage"];
    naim::controller::ControllerNetworkManager::SendAll(
        client_fd, "data: " + chunk.dump() + "\n\ndata: [DONE]\n\n");
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  const std::string upstream_body = naim::controller::BuildInteractionUpstreamBodyPayload(
      execution.resolution,
      execution.request_context.payload,
      true,
      execution.resolved_policy,
      execution.structured_output_json);
  const auto prompt_finished_at = std::chrono::steady_clock::now();
  auto disclosure = ResolveToolDisclosure(
      upstream_body, execution.resolution.desired_state, UpstreamTarget());
  if (disclosure.rejected) {
    naim::controller::ControllerNetworkManager::SendHttpResponse(client_fd, *disclosure.rejected);
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  if (disclosure.completed.has_value()) {
    const auto payload = nlohmann::json::parse(disclosure.completed->body, nullptr, false);
    if (payload.is_object() && payload.contains("choices") &&
        payload.at("choices").is_array() && !payload.at("choices").empty() &&
        payload.at("choices").at(0).is_object() &&
        payload.at("choices").at(0).contains("message")) {
      auto headers = BuildCompressionHeaders(execution.request_context);
      headers["x-naim-tool-disclosure"] = "active";
      if (naim::controller::ControllerNetworkManager::SendSseHeaders(client_fd, headers)) {
        naim::controller::ControllerNetworkManager::SendAll(
            client_fd, "data: " + DisclosureSseChunk(payload).dump() +
                           "\n\ndata: [DONE]\n\n");
      }
      naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
      return;
    }
  }
  if (const auto error = InteractionPromptBudget{UpstreamTarget()}.Prepare(&disclosure.body)) {
    naim::controller::ControllerNetworkManager::SendHttpResponse(client_fd, *error);
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  auto stream_body = nlohmann::json::parse(disclosure.body, nullptr, false);
  if (stream_body.is_object()) stream_body["stream"] = true;
  auto upstream = OpenInteractionStreamRequest(
      UpstreamTarget(),
      "interaction-runtime",
      stream_body.is_object() ? stream_body.dump() : upstream_body,
      "/chat/completions");
  auto response_headers = BuildCompressionHeaders(execution.request_context);
  response_headers["x-naim-tool-disclosure"] = disclosure.active ? "active" : "off";
  response_headers["x-naim-local-raw-execution"] =
      execution.local_raw_execution ? "true" : "false";
  response_headers["x-naim-skills-resolve-ms"] =
      std::to_string(execution.skills_resolve_ms);
  response_headers["x-naim-webgateway-resolve-ms"] =
      std::to_string(browsing_resolve_ms);
  response_headers["x-naim-webgateway-total-ms"] =
      std::to_string(static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              browsing_finished_at - browsing_started_at)
              .count()));
  response_headers["x-naim-context-compression-ms"] =
      std::to_string(static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              compression_finished_at - compression_started_at)
              .count()));
  response_headers["x-naim-prompt-build-ms"] =
      std::to_string(static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              prompt_finished_at - prompt_started_at)
              .count()));
  response_headers["x-naim-runtime-local-execution-ms"] =
      std::to_string(static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              prompt_finished_at - local_started_at)
              .count()));
  if (!naim::controller::ControllerNetworkManager::SendSseHeaders(
          client_fd,
          response_headers)) {
    upstream.close();
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  if (!upstream.initial_body.empty() &&
      !naim::controller::ControllerNetworkManager::SendAll(client_fd, upstream.initial_body)) {
    upstream.close();
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  while (true) {
    const std::string chunk = upstream.read_next_chunk();
    if (chunk.empty()) {
      break;
    }
    if (!naim::controller::ControllerNetworkManager::SendAll(client_fd, chunk)) {
      break;
    }
  }
  upstream.close();
  naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
}

bool InteractionRuntimeServer::ShouldProxyRawRequestThroughController(
    const HttpRequest& request) const {
  if (TryBuildWrappedRuntimeExecution(request).has_value()) {
    return false;
  }
  if (config_.controller_url.empty()) {
    return false;
  }
  if (!HasLocalPlaneStateSnapshot()) {
    return true;
  }
  // The client of a provided-only request supplies all of the context, so the
  // runtime runs it locally. The controller adds the plane skill index and
  // runs the plane tools, so other direct requests of a plane with skills go
  // through it.
  const auto payload = nlohmann::json::parse(request.body, nullptr, false);
  if (payload.is_object() &&
      naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(payload)) {
    return false;
  }
  return PlaneHasSkills();
}

bool InteractionRuntimeServer::PlaneHasSkills() const {
  try {
    const auto snapshot = LoadPlaneStatePayloadFromSnapshot();
    const auto& skills = snapshot.at("desired_state").at("skills");
    return skills.value("enabled", false) &&
           !skills.value("factory_skill_ids", nlohmann::json::array()).empty();
  } catch (const std::exception&) {
    return false;
  }
}

void InteractionRuntimeServer::AddControllerProxyCredentials(
    const HttpRequest& request,
    std::vector<std::pair<std::string, std::string>>* headers) const {
  if (const auto token = FindRequestHeader(request, "x-naim-session-token");
      token.has_value()) {
    headers->emplace_back("X-Naim-Session-Token", *token);
    return;
  }
  // A client of the direct runtime route proved itself with the plane token.
  if (config_.direct_proxy_token.empty()) {
    return;
  }
  headers->emplace_back("Authorization", "Bearer " + config_.direct_proxy_token);
  headers->emplace_back("X-Naim-Plane-Runtime-Role", "interaction");
  headers->emplace_back("X-Naim-Plane-Runtime-Plane", config_.plane_name);
  headers->emplace_back("X-Naim-Plane-Runtime-Instance", config_.instance_name);
  headers->emplace_back("X-Naim-Plane-Runtime-Node", config_.node_name);
}

bool InteractionRuntimeServer::HasLocalPlaneStateSnapshot() const {
  try {
    const auto snapshot = LoadPlaneStatePayloadFromSnapshot();
    return snapshot.is_object() && snapshot.contains("desired_state") &&
           snapshot.at("desired_state").is_object();
  } catch (const std::exception&) {
    return false;
  }
}

HttpResponse InteractionRuntimeServer::ProxyRawRequestThroughController(
    const HttpRequest& request,
    const std::string& controller_path) const {
  const auto started_at = std::chrono::steady_clock::now();
  std::vector<std::pair<std::string, std::string>> headers{
      {"Accept", "application/json"},
      {"Content-Type", "application/json"},
  };
  AddControllerProxyCredentials(request, &headers);
  if (const auto request_id = FindRequestHeader(request, "x-naim-request-id");
      request_id.has_value()) {
    headers.emplace_back("X-Naim-Request-Id", *request_id);
  }
  HttpResponse response = SendControllerHttpRequest(
      ParseControllerEndpointTarget(config_.controller_url),
      "POST",
      controller_path,
      request.body,
      headers);
  response.headers["x-naim-local-raw-execution"] = "false";
  response.headers["x-naim-controller-proxy-fallback-ms"] =
      std::to_string(static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - started_at)
              .count()));
  return response;
}

void InteractionRuntimeServer::ProxyRawStreamThroughController(
    naim::platform::SocketHandle client_fd,
    const HttpRequest& request,
    const std::string& controller_path) const {
  std::vector<std::pair<std::string, std::string>> headers{
      {"Accept", "text/event-stream"},
      {"Content-Type", "application/json"},
  };
  const std::string request_id =
      FindRequestHeader(request, "x-naim-request-id").value_or("interaction-runtime");
  AddControllerProxyCredentials(request, &headers);
  auto upstream = OpenInteractionStreamRequest(
      ParseControllerEndpointTarget(config_.controller_url),
      request_id,
      request.body,
      controller_path,
      headers);
  if (!naim::controller::ControllerNetworkManager::SendSseHeaders(client_fd, {})) {
    upstream.close();
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  if (!upstream.initial_body.empty() &&
      !naim::controller::ControllerNetworkManager::SendAll(client_fd, upstream.initial_body)) {
    upstream.close();
    naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
    return;
  }
  while (true) {
    const std::string chunk = upstream.read_next_chunk();
    if (chunk.empty()) {
      break;
    }
    if (!naim::controller::ControllerNetworkManager::SendAll(client_fd, chunk)) {
      break;
    }
  }
  upstream.close();
  naim::controller::ControllerNetworkManager::ShutdownAndCloseSocket(client_fd);
}

InteractionRuntimeServer::RuntimeExecution
InteractionRuntimeServer::BuildRuntimeExecution(const HttpRequest& request) const {
  if (const auto wrapped = TryBuildWrappedRuntimeExecution(request);
      wrapped.has_value()) {
    return *wrapped;
  }
  return BuildDirectRuntimeExecution(request);
}

std::optional<InteractionRuntimeServer::RuntimeExecution>
InteractionRuntimeServer::TryBuildWrappedRuntimeExecution(
    const HttpRequest& http_request) const {
  const auto& body = http_request.body;
  if (body.empty()) {
    return std::nullopt;
  }
  const auto envelope = nlohmann::json::parse(body, nullptr, false);
  if (!envelope.is_object() || !envelope.contains("desired_state") ||
      !envelope.at("desired_state").is_object()) {
    return std::nullopt;
  }
  // Once an envelope is recognized, invalid provided context must not fall
  // back to a different execution path.
  const auto request =
      naim::controller::InteractionRuntimeRequestCodec{}.Deserialize(body);
  // The envelope comes from the controller (the runtime token): its payload
  // carries the internal keys of the controller resolution. A raw client
  // request goes through BuildDirectRuntimeExecution and its client check.
  naim::controller::ProvidedContextPolicy{}.ValidateControllerPayload(request.payload);
  RuntimeExecution execution;
  execution.resolution.desired_state = request.desired_state;
  execution.resolution.status_payload = request.status_payload;
  // The scope is trusted only on the controller-authenticated path.
  if (!config_.direct_proxy_token.empty() &&
      DirectProxyTokenMatches(http_request, config_.direct_proxy_token) &&
      request.desired_state.plane_name == config_.plane_name) {
    execution.resolution.request_kv_scope = request.request_kv_scope;
    execution.resolution.request_kv_proof = naim::controller::SignInteractionKvScope(
        request.desired_state, config_.direct_proxy_token, request.request_kv_scope);
  }
  execution.request_context.original_payload = request.payload;
  execution.request_context.payload = request.payload;
  execution.request_context.structured_output_json =
      request.structured_output_json;
  execution.resolved_policy = request.resolved_policy;
  execution.resolved_policy.policy.thinking_enabled =
      naim::controller::InteractionThinkingEnabled(request.desired_state);
  execution.force_stream = request.force_stream;
  execution.structured_output_json = request.structured_output_json;
  return std::optional<RuntimeExecution>(std::move(execution));
}


InteractionRuntimeServer::RuntimeExecution
InteractionRuntimeServer::BuildDirectRuntimeExecution(const HttpRequest& request) const {
  const nlohmann::json state_payload = LoadPlaneStatePayload();
  if (!state_payload.contains("desired_state") ||
      !state_payload.at("desired_state").is_object()) {
    throw std::runtime_error(
        "interaction-runtime plane state payload is missing desired_state");
  }

  auto payload =
      request.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(request.body);
  if (!payload.is_object()) {
    throw std::runtime_error("interaction-runtime request body must be a JSON object");
  }
  naim::controller::RemoveInteractionKvScope(payload);

  RuntimeExecution execution;
  execution.resolution.desired_state =
      naim::DeserializeDesiredStateJson(state_payload.at("desired_state").dump());
  execution.resolution.status_payload = state_payload;
  naim::controller::ProvidedContextPolicy{}.Validate(payload);
  execution.request_context.original_payload = payload;
  execution.request_context.payload = payload;
  execution.request_context.structured_output_json =
      HasStructuredOutputContract(payload);
  execution.resolved_policy =
      naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(
          execution.resolution.desired_state,
          execution.request_context.payload);
  execution.force_stream =
      request.path == "/v1/chat/completions/stream" || payload.value("stream", false);
  execution.structured_output_json =
      execution.request_context.structured_output_json;
  execution.local_raw_execution = true;
  if (!naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(payload))
    execution.skills_resolve_ms = ResolveExplicitSkillsForDirectExecution(
        execution.resolution, &execution.request_context);
  return execution;
}

int InteractionRuntimeServer::ResolveExplicitSkillsForDirectExecution(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  const auto started_at = std::chrono::steady_clock::now();
  if (request_context == nullptr) {
    throw std::invalid_argument("interaction request context is required");
  }
  const bool has_explicit_skills = HasExplicitSkillIds(request_context->payload);
  // The model selects other skills from the plane skill index.
  if (!has_explicit_skills) {
    SetNoResolvedSkills(request_context);
    return 0;
  }
  if (!resolution.desired_state.skills.has_value() ||
      !resolution.desired_state.skills->enabled) {
    throw std::runtime_error("skills are not enabled for this plane");
  }
  const auto target = ResolvePlaneNetworkSkillsTarget(resolution.desired_state);
  if (!target.has_value()) {
    throw std::runtime_error("skills service is not ready for this plane");
  }

  nlohmann::json resolve_payload = nlohmann::json::object();
  resolve_payload["skill_ids"] = request_context->payload.at("skill_ids");
  if (request_context->payload.contains("session_id") &&
      request_context->payload.at("session_id").is_string()) {
    resolve_payload["session_id"] = request_context->payload.at("session_id");
  }

  const HttpResponse response = SendControllerHttpRequest(
      *target,
      "POST",
      "/v1/skills/resolve",
      resolve_payload.dump(),
      JsonHeaders());
  if (response.status_code != 200) {
    throw std::runtime_error(
        "skills service returned status " + std::to_string(response.status_code));
  }
  const nlohmann::json response_payload =
      response.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(response.body);
  const nlohmann::json resolved_skills =
      response_payload.value("skills", nlohmann::json::array());
  if (!resolved_skills.is_array()) {
    throw std::runtime_error("skills service returned malformed resolve payload");
  }

  using naim::controller::PlaneSkillsService;
  nlohmann::json applied_skills = nlohmann::json::array();
  for (const auto& skill : resolved_skills) {
    if (!PlaneSkillsService::IsInjectableSkill(skill)) {
      continue;
    }
    applied_skills.push_back(
        nlohmann::json{{"id", skill.value("id", std::string{})},
                       {"name", skill.value("name", std::string{})},
                       {"source", skill.value("source", std::string{})}});
  }
  if (!applied_skills.empty()) {
    request_context->payload[kSkillsSystemInstructionPayloadKey] =
        PlaneSkillsService::BuildSystemInstruction(resolved_skills);
  }
  request_context->payload[kAppliedSkillsPayloadKey] = applied_skills;
  request_context->payload[kSkillResolutionModePayloadKey] = "explicit";
  if (response_payload.contains("skills_session_id") &&
      !response_payload.at("skills_session_id").is_null()) {
    request_context->payload[kSkillsSessionIdPayloadKey] =
        response_payload.at("skills_session_id");
  } else if (request_context->payload.contains("session_id") &&
             request_context->payload.at("session_id").is_string()) {
    request_context->payload[kSkillsSessionIdPayloadKey] =
        request_context->payload.at("session_id");
  }

  return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - started_at)
                              .count());
}

std::optional<naim::controller::ControllerEndpointTarget>
InteractionRuntimeServer::ResolvePlaneNetworkSkillsTarget(
    const naim::DesiredState& desired_state) const {
  const auto it = std::find_if(
      desired_state.instances.begin(),
      desired_state.instances.end(),
      [](const naim::InstanceSpec& instance) {
        return instance.role == naim::InstanceRole::Skills;
      });
  if (it == desired_state.instances.end() || it->name.empty()) {
    return std::nullopt;
  }

  int port = 18120;
  if (const auto env_it = it->environment.find("NAIM_SKILLS_PORT");
      env_it != it->environment.end()) {
    port = ParsePositiveIntOr(env_it->second, port);
  }
  for (const auto& published : it->published_ports) {
    if (published.container_port > 0) {
      port = published.container_port;
      break;
    }
  }
  naim::controller::ControllerEndpointTarget target;
  target.host = it->name;
  target.port = port;
  target.raw = "http://" + target.host + ":" + std::to_string(target.port);
  target.node_name = it->node_name;
  target.route_mode = "plane-network";
  target.route_via_hostd_proxy = false;
  return target;
}

int InteractionRuntimeServer::ResolvePlaneOwnedBrowsing(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  const auto started_at = std::chrono::steady_clock::now();
  if (request_context == nullptr) {
    throw std::invalid_argument("interaction request context is required");
  }
  if (!resolution.desired_state.browsing.has_value() ||
      !resolution.desired_state.browsing->enabled) {
    ApplyWebGatewayPayload(
        request_context,
        BuildDisabledWebGatewayContext(),
        nlohmann::json::object(),
        "",
        std::nullopt,
        "disabled");
    return 0;
  }
  if (request_context->payload.value("web_lookup_disabled", false)) {
    nlohmann::json disabled = BuildDisabledWebGatewayContext();
    disabled["plane_enabled"] = true;
    disabled["mode_source"] = "request_policy";
    disabled["reason"] = "request_disabled";
    ApplyWebGatewayPayload(
        request_context,
        disabled,
        nlohmann::json::object(),
        "",
        std::nullopt,
        "disabled");
    return 0;
  }

  const auto target = ResolvePlaneNetworkWebGatewayTarget(resolution.desired_state);
  if (!target.has_value()) {
    const nlohmann::json context =
        BuildUnavailableWebGatewayContext("webgateway_target_missing", "");
    ApplyWebGatewayPayload(
        request_context,
        context,
        context.value("response_policy", nlohmann::json::object()),
        "WebGateway could not provide usable evidence for this request. If online verification matters, state that web browsing was unavailable.",
        std::nullopt,
        "unavailable");
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - started_at)
                                .count());
  }

  nlohmann::json resolve_payload = {
      {"plane_name", resolution.desired_state.plane_name},
      {"conversation_slice", ConversationSlice(*request_context)},
      {"latest_user_message", LastUserMessageContent(*request_context)},
      {"web_mode", ReadPersistedBrowsingMode(*request_context)},
      {"web_lookup_required",
       request_context->payload.value("web_lookup_required", false)},
      {"search_query",
       ReadJsonStringOrDefault(request_context->payload, "search_query")},
      {"requested_urls",
       request_context->payload.contains("requested_urls") &&
               request_context->payload.at("requested_urls").is_array()
           ? request_context->payload.at("requested_urls")
           : nlohmann::json::array()},
      {"plane_policy",
       nlohmann::json{
           {"enabled", true},
           {"browser_session_enabled",
            resolution.desired_state.browsing->policy.has_value()
                ? nlohmann::json(
                      resolution.desired_state.browsing->policy->browser_session_enabled)
                : nlohmann::json(false)},
           {"rendered_browser_enabled",
            resolution.desired_state.browsing->policy.has_value()
                ? nlohmann::json(
                      resolution.desired_state.browsing->policy->rendered_browser_enabled)
                : nlohmann::json(true)},
       }},
  };

  try {
    const HttpResponse response = SendControllerHttpRequest(
        *target,
        "POST",
        "/resolve",
        resolve_payload.dump(),
        JsonHeaders());
    if (response.status_code != 200) {
      const nlohmann::json context = BuildUnavailableWebGatewayContext(
          "webgateway_upstream_failed",
          "WebGateway returned status " + std::to_string(response.status_code));
      ApplyWebGatewayPayload(
          request_context,
          context,
          context.value("response_policy", nlohmann::json::object()),
          "WebGateway could not provide usable evidence for this request. If online verification matters, state that web browsing was unavailable.",
          std::nullopt,
          "unavailable");
    } else {
      const nlohmann::json payload =
          response.body.empty() ? nlohmann::json::object()
                                : nlohmann::json::parse(response.body, nullptr, false);
      if (!payload.is_object()) {
        throw std::runtime_error("WebGateway returned malformed resolve payload");
      }
      const nlohmann::json webgateway_context =
          payload.contains("context") && payload.at("context").is_object()
              ? payload.at("context")
              : BuildDisabledWebGatewayContext();
      const nlohmann::json response_policy =
          payload.contains("response_policy") && payload.at("response_policy").is_object()
              ? payload.at("response_policy")
              : webgateway_context.value("response_policy", nlohmann::json::object());
      const auto refusal_it = payload.find("refusal");
      std::optional<std::string> refusal = std::nullopt;
      if (refusal_it != payload.end() && refusal_it->is_string()) {
        refusal = refusal_it->get<std::string>();
      }
      ApplyWebGatewayPayload(
          request_context,
          webgateway_context,
          response_policy,
          ReadJsonStringOrDefault(payload, "model_instruction"),
          refusal,
          ReadJsonStringOrDefault(payload, "decision", "disabled"));
    }
  } catch (const std::exception& error) {
    const nlohmann::json context =
        BuildUnavailableWebGatewayContext("webgateway_unavailable", error.what());
    ApplyWebGatewayPayload(
        request_context,
        context,
        context.value("response_policy", nlohmann::json::object()),
        "WebGateway could not provide usable evidence for this request. If online verification matters, state that web browsing was unavailable.",
        std::nullopt,
        "unavailable");
  }
  return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - started_at)
                              .count());
}

void InteractionRuntimeServer::ReviewPlaneOwnedBrowsingResponse(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::controller::InteractionRequestContext& request_context,
    HttpResponse* response) const {
  if (response == nullptr || response->status_code != 200 || response->body.empty() ||
      !request_context.payload.contains(kWebGatewayReviewPayloadKey) ||
      !request_context.payload.at(kWebGatewayReviewPayloadKey).is_object() ||
      !resolution.desired_state.browsing.has_value() ||
      !resolution.desired_state.browsing->enabled) {
    return;
  }
  nlohmann::json body = nlohmann::json::parse(response->body, nullptr, false);
  if (!body.is_object()) {
    return;
  }
  const auto draft = ExtractAssistantContent(body);
  if (!draft.has_value()) {
    return;
  }

  // A structured response is a machine contract. WebGateway policy and provenance
  // remain available as metadata, but no post-inference component may rewrite the
  // constrained assistant content with prose or another unconstrained response.
  if (request_context.structured_output_json) {
    body[kWebGatewayContextPayloadKey] = request_context.payload.value(
        kWebGatewayContextPayloadKey,
        nlohmann::json::object());
    body[kWebGatewayPolicyPayloadKey] = request_context.payload.value(
        kWebGatewayPolicyPayloadKey,
        nlohmann::json::object());
    body["webgateway"] = body[kWebGatewayContextPayloadKey];
    response->headers["x-naim-webgateway-review-mode"] = "metadata-only";
    response->body = body.dump();
    return;
  }
  const auto target = ResolvePlaneNetworkWebGatewayTarget(resolution.desired_state);
  if (!target.has_value()) {
    *response = BuildJsonResponse(
        503, nlohmann::json{{"error", "webgateway_review_unavailable"},
                            {"message", "WebGateway response review target is unavailable"},
                            {"retryable", true}});
    return;
  }

  nlohmann::json review_payload =
      request_context.payload.at(kWebGatewayReviewPayloadKey);
  review_payload["draft_model_answer"] = *draft;
  try {
    const HttpResponse review_response = SendControllerHttpRequest(
        *target,
        "POST",
        "/review-response",
        review_payload.dump(),
        JsonHeaders());
    const nlohmann::json review =
        nlohmann::json::parse(review_response.body, nullptr, false);
    if (review_response.status_code != 200 || !review.is_object() ||
        !review.contains("approved") || !review.at("approved").is_boolean()) {
      *response = BuildJsonResponse(
          503, nlohmann::json{{"error", "webgateway_review_failed"},
                              {"message", "WebGateway could not validate the model response"},
                              {"retryable", true}});
      return;
    }
    if (review.contains("corrected_answer") && review.at("corrected_answer").is_string()) {
      SetAssistantContent(&body, review.at("corrected_answer").get<std::string>());
    }
    body["_naim_webgateway_review_result"] = review;
  } catch (const std::exception& error) {
    *response = BuildJsonResponse(
        503, nlohmann::json{{"error", "webgateway_review_unavailable"},
                            {"message", error.what()}, {"retryable", true}});
    return;
  }
  body[kWebGatewayContextPayloadKey] =
      request_context.payload.value(kWebGatewayContextPayloadKey, nlohmann::json::object());
  body[kWebGatewayPolicyPayloadKey] =
      request_context.payload.value(kWebGatewayPolicyPayloadKey, nlohmann::json::object());
  body["webgateway"] = body[kWebGatewayContextPayloadKey];
  response->body = body.dump();
}

std::optional<naim::controller::ControllerEndpointTarget>
InteractionRuntimeServer::ResolvePlaneNetworkWebGatewayTarget(
    const naim::DesiredState& desired_state) const {
  if (!config_.webgateway_base_url.empty()) {
    auto target = ParseControllerEndpointTarget(config_.webgateway_base_url);
    target.route_mode = "plane-network";
    target.route_via_hostd_proxy = false;
    return target;
  }
  const auto it = std::find_if(
      desired_state.instances.begin(),
      desired_state.instances.end(),
      [](const naim::InstanceSpec& instance) {
        return instance.role == naim::InstanceRole::Browsing;
      });
  if (it == desired_state.instances.end() || it->name.empty()) {
    return std::nullopt;
  }

  int port = 18130;
  if (const auto env_it = it->environment.find("NAIM_WEBGATEWAY_PORT");
      env_it != it->environment.end()) {
    port = ParsePositiveIntOr(env_it->second, port);
  }
  for (const auto& published : it->published_ports) {
    if (published.container_port > 0) {
      port = published.container_port;
      break;
    }
  }
  naim::controller::ControllerEndpointTarget target;
  target.host = it->name;
  target.port = port;
  target.base_path = "/v1/webgateway";
  target.raw = "http://" + target.host + ":" + std::to_string(target.port) +
               target.base_path;
  target.node_name = it->node_name;
  target.route_mode = "plane-network";
  target.route_via_hostd_proxy = false;
  return target;
}

nlohmann::json InteractionRuntimeServer::LoadPlaneStatePayload() const {
  if (const auto snapshot = LoadPlaneStatePayloadFromSnapshot(); snapshot.is_object()) {
    return snapshot;
  }
  if (config_.controller_url.empty()) {
    throw std::runtime_error("interaction-runtime controller_url is not configured");
  }
  const auto target = ParseControllerEndpointTarget(config_.controller_url);
  const auto response = SendControllerHttpRequest(
      target,
      "GET",
      "/api/v1/planes/" + config_.plane_name);
  if (response.status_code < 200 || response.status_code >= 300) {
    throw std::runtime_error(
        "interaction-runtime failed to load plane state for '" + config_.plane_name +
        "' from controller");
  }
  const auto payload =
      response.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(response.body);
  if (!payload.is_object()) {
    throw std::runtime_error("interaction-runtime plane state response must be a JSON object");
  }
  return payload;
}

nlohmann::json InteractionRuntimeServer::LoadPlaneStatePayloadFromSnapshot() const {
  if (config_.control_root.empty()) {
    return nlohmann::json();
  }
  const std::filesystem::path snapshot_path =
      std::filesystem::path(config_.control_root) / "desired-state.v2.json";
  if (!std::filesystem::exists(snapshot_path)) {
    return nlohmann::json();
  }
  std::ifstream input(snapshot_path);
  if (!input.is_open()) {
    throw std::runtime_error(
        "interaction-runtime failed to open local desired-state snapshot: " +
        snapshot_path.string());
  }
  const std::string state_json{
      std::istreambuf_iterator<char>(input),
      std::istreambuf_iterator<char>()};
  if (state_json.empty()) {
    throw std::runtime_error(
        "interaction-runtime local desired-state snapshot is empty: " +
        snapshot_path.string());
  }
  const auto desired_state = naim::DeserializeDesiredStateJson(state_json);
  return nlohmann::json{
      {"plane_name", desired_state.plane_name},
      {"desired_state", nlohmann::json::parse(state_json)},
      {"ready", true},
      {"interaction_enabled", true},
      {"status", "ok"},
      {"reason", "local_desired_state_snapshot"},
      {"active_model_id",
       desired_state.bootstrap_model.has_value()
           ? nlohmann::json(desired_state.bootstrap_model->model_id)
           : nlohmann::json(nullptr)},
      {"served_model_name",
       desired_state.bootstrap_model.has_value()
           ? nlohmann::json(
                 desired_state.bootstrap_model->served_model_name.value_or(
                     desired_state.bootstrap_model->model_id))
           : nlohmann::json(nullptr)},
  };
}

HttpResponse InteractionRuntimeServer::BuildJsonResponse(
    int status_code,
    const nlohmann::json& payload) const {
  HttpResponse response;
  response.status_code = status_code;
  response.content_type = "application/json";
  response.body = payload.dump();
  return response;
}

naim::controller::ControllerEndpointTarget InteractionRuntimeServer::UpstreamTarget() const {
  return ParseControllerEndpointTarget(config_.upstream_base);
}

std::vector<std::string> InteractionRuntimeServer::SplitPath(const std::string& path) const {
  std::vector<std::string> parts;
  std::size_t start = 0;
  while (start < path.size()) {
    while (start < path.size() && path[start] == '/') {
      ++start;
    }
    if (start >= path.size()) {
      break;
    }
    const std::size_t end = path.find('/', start);
    parts.push_back(path.substr(start, end == std::string::npos ? std::string::npos : end - start));
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return parts;
}

void InteractionRuntimeServer::WriteRuntimeStatus(
    const std::string& phase,
    bool ready) const {
  naim::RuntimeStatus status;
  status.plane_name = config_.plane_name;
  status.control_root = config_.control_root;
  status.controller_url = config_.controller_url;
  status.instance_name = config_.instance_name;
  status.instance_role = config_.instance_role;
  status.node_name = config_.node_name;
  status.runtime_backend = "interaction-runtime";
  status.runtime_phase = phase;
  status.gateway_listen = config_.listen_host + ":" + std::to_string(config_.port);
  status.gateway_health_url =
      "http://127.0.0.1:" + std::to_string(config_.port) + "/health";
  status.upstream_models_url = config_.upstream_base + "/models";
  status.ready = ready;
  status.gateway_ready = ready;
  status.inference_ready = ready;
  status.launch_ready = ready;
  status.active_model_ready = ready;
  naim::SaveRuntimeStatusJson(status, config_.status_path.string());
}

void InteractionRuntimeServer::SetReadyFile(bool ready) const {
  const std::filesystem::path ready_path("/tmp/naim-ready");
  std::error_code error;
  if (ready) {
    std::filesystem::create_directories(ready_path.parent_path(), error);
    std::ofstream ready_file(ready_path.string());
    ready_file << '\n';
  } else {
    std::filesystem::remove(ready_path, error);
  }
}

}  // namespace naim::interaction_runtime
