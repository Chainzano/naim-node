#include "naim/api/interaction/interaction_http_service.h"
#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_kv_scope.h"
#include "naim/control/interaction/interaction_knowledge_context.h"
#include "naim/control/interaction/interaction_public_response.h"
#include "naim/control/interaction/interaction_request_payload_support.h"
#include "naim/control/interaction/provided_context_policy.h"
#include "naim/http/scoped_interaction_client_cancellation.h"

#include <chrono>
#include <utility>
#include <vector>

#include "naim/api/interaction/interaction_http_executor_factory.h"
#include "naim/api/interaction/interaction_stream_http_error_response_builder.h"
#include "naim/control/auth/auth_support_service.h"
#include "naim/control/browsing/interaction_browsing_service.h"
#include "naim/control/interaction/interaction_conversation_service.h"
#include "naim/control/interaction/interaction_request_contract_support.h"
#include "naim/control/interaction/interaction_request_identity_support.h"
#include "naim/control/interaction/interaction_sse_frame_builder.h"
#include "naim/control/knowledge/knowledge_owner_identity.h"
#include "naim/control/knowledge/knowledge_vault_service.h"
#include "naim/control/office/plane_office_call_turn.h"
#include "naim/control/office/plane_office_transport.h"
#include "naim/control/skills/plane_skills_service.h"
#include "naim/control/skills/plane_tools_service.h"
#include "naim/control/skills/skill_authoring_service.h"

namespace naim::controller {

using nlohmann::json;

namespace {

constexpr const char* kKnowledgeSystemInstructionPayloadKey =
    "__naim_knowledge_system_instruction";
constexpr const char* kKnowledgeContextPayloadKey = "__naim_knowledge_context";
constexpr const char* kKnowledgeTelemetryPayloadKey = "__naim_knowledge_telemetry";
constexpr int kInteractionKnowledgeContextTimeoutMs = 1500;

std::string LatestUserQuery(const nlohmann::json& payload) {
  if (!payload.contains("messages") || !payload.at("messages").is_array()) {
    return {};
  }
  for (auto it = payload.at("messages").rbegin(); it != payload.at("messages").rend(); ++it) {
    if (!it->is_object() || it->value("role", std::string{}) != "user") {
      continue;
    }
    if (!it->contains("content")) {
      continue;
    }
    if (it->at("content").is_string()) {
      return it->at("content").get<std::string>();
    }
    return it->at("content").dump();
  }
  return {};
}


std::map<std::string, std::string> BuildCompressionHeaders(
    const naim::controller::InteractionSessionResult& result) {
  return {
      {"x-naim-context-compression-enabled",
       result.context_compression_enabled ? "true" : "false"},
      {"x-naim-context-compression-status", result.context_compression_status},
      {"x-naim-dialog-estimate-before",
       std::to_string(result.dialog_estimate_before)},
      {"x-naim-dialog-estimate-after",
       std::to_string(result.dialog_estimate_after)},
      {"x-naim-context-compression-ratio",
       std::to_string(result.context_compression_ratio)},
  };
}

std::map<std::string, std::string> BuildKnowledgeHeaders(
    const nlohmann::json& payload) {
  const auto telemetry = payload.value(
      kKnowledgeTelemetryPayloadKey, nlohmann::json::object());
  if (!telemetry.is_object()) {
    return {};
  }
  return {
      {"x-naim-knowledge-status", telemetry.value("status", std::string("unknown"))},
      {"x-naim-knowledge-latency-ms", std::to_string(telemetry.value("latency_ms", 0LL))},
      {"x-naim-knowledge-transport", telemetry.value("transport", std::string("unknown"))},
  };
}

}  // namespace

InteractionHttpService::InteractionHttpService(InteractionHttpSupport support)
    : support_(std::move(support)) {}

naim::controller::PlaneInteractionResolution InteractionHttpService::ResolvePlane(
    const std::string& db_path,
    const std::string& plane_name) const {
  return naim::controller::InteractionHttpExecutorFactory(support_)
      .MakePlaneResolver()
      .Resolve(db_path, plane_name);
}

naim::controller::InteractionSessionResult InteractionHttpService::ExecuteSession(
    const naim::controller::PlaneInteractionResolution& plane_resolution,
    const naim::controller::InteractionRequestContext& request_context) const {
  auto resolution = plane_resolution;
  resolution.request_kv_scope = BuildInteractionKvScope(
      resolution.desired_state, request_context.owner_kind, request_context.owner_user_id);
  if (naim::controller::PublicResponseEnabled(resolution) &&
      !naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context.payload)) {
    const auto factory = naim::controller::InteractionHttpExecutorFactory(
        support_, request_context.dispatch_class,
        request_context.dispatch_timeout_ms);
    const auto executor = factory.MakeStreamSegmentExecutor();
    return naim::controller::ExecutePublicResponse(resolution, request_context,
        naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(resolution.desired_state, request_context.payload), executor, {});
  }
  return naim::controller::InteractionHttpExecutorFactory(
             support_, request_context.dispatch_class,
             request_context.dispatch_timeout_ms)
      .MakeSessionExecutor()
      .Execute(resolution, request_context);
}

std::optional<naim::controller::InteractionValidationError>
InteractionHttpService::ResolveRequestSkills(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  return naim::controller::PlaneSkillsService(support_.settings().node_names)
      .ResolveInteractionSkills(resolution, request_context);
}

std::optional<naim::controller::InteractionValidationError>
InteractionHttpService::ResolveRequestBrowsing(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  return naim::controller::InteractionBrowsingService(support_.settings().node_names)
      .ResolveInteractionBrowsing(resolution, request_context);
}

KnowledgeContextRequest BuildKnowledgeContextRequest(const PlaneInteractionResolution& resolution,
                                                     const InteractionRequestContext& context) {
  const auto& state = resolution.desired_state;
  KnowledgeContextRequest result;
  nlohmann::json body = {
      {"plane_id", state.plane_name},
      {"query", LatestUserQuery(context.payload)},
      {"request_id", context.request_id},
      {"token_budget", KnowledgeContextBudget(state)},
      {"include_graph", state.knowledge ? state.knowledge->context_policy.include_graph : false},
      {"max_graph_depth", state.knowledge ? state.knowledge->context_policy.max_graph_depth : 0},
      {"selected_knowledge_ids",
       state.knowledge ? state.knowledge->selected_knowledge_ids : std::vector<std::string>{}},
  };
  result.body = InteractionRequestPayloadSupport{}.ApplyKnowledgeScope(
      context.payload, std::move(body), context.owner_kind,
      KnowledgeOwnerIdentity::OwnerScopeOf(resolution.db_path, state.plane_name,
                                           context.owner_kind, context.owner_user_id));
  // The controller checked the owner: the runtime may show its private data.
  result.protected_scopes = naim::knowledge::RequestProtectedScopes(result.body);
  auto& trace = result.trace;
  trace.request_id = context.request_id;
  trace.trace_id = context.request_id;
  trace.span_id = context.request_id + ":knowledge";
  trace.plane_id = state.plane_name;
  for (const auto& scope : result.body.value("scope_ids", nlohmann::json::array())) {
    if (scope.is_string()) trace.scope_ids.push_back(scope.get<std::string>());
  }
  for (const auto* field : {"scope_id", "owner_scope"}) {
    if (result.body.value(field, nlohmann::json()).is_string()) {
      trace.scope_ids.push_back(result.body.at(field).get<std::string>());
    }
  }
  return result;
}

std::optional<naim::controller::InteractionValidationError>
InteractionHttpService::ResolveRequestKnowledge(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  if (!request_context || !resolution.desired_state.knowledge.has_value() ||
      !resolution.desired_state.knowledge->enabled) {
    return std::nullopt;
  }

  naim::controller::KnowledgeContextRequest context_request;
  try {
    context_request = naim::controller::BuildKnowledgeContextRequest(resolution, *request_context);
  } catch (const std::invalid_argument& error) {
    return naim::controller::InteractionValidationError{"invalid_knowledge_scope", error.what()};
  }
  const auto& body = context_request.body;
  const auto& retrieval_trace = context_request.trace;
  naim::controller::KnowledgeVaultRequest proxy_request;
  proxy_request.method = "POST";
  proxy_request.content_type = "application/json";
  proxy_request.body = body.dump();
  const auto finish_activity = [&](const std::vector<std::string>& block_ids, const std::string& outcome) {
    try {
      naim::controller::KnowledgeVaultRequest included;
      included.method = "POST";
      included.content_type = "application/json";
      included.body = nlohmann::json{{"block_ids", block_ids}, {"outcome", outcome}}.dump();
      (void)naim::controller::KnowledgeVaultService(support_.settings())
          .ProxyRetrievalRequest(resolution.db_path, included, "/v1/retrieval-context-included",
                                 250, retrieval_trace);
    } catch (const std::exception&) {
      // Missing activity must not stop a model request.
    }
  };
  const auto knowledge_started_at = std::chrono::steady_clock::now();
  const auto result =
      naim::controller::KnowledgeVaultService(support_.settings()).ProxyRetrievalRequest(
          resolution.db_path,
          proxy_request,
          "/v1/context",
          kInteractionKnowledgeContextTimeoutMs, retrieval_trace,
          context_request.protected_scopes);
  const HttpResponse response = result.runtime.AsAnswer();
  const auto knowledge_latency_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - knowledge_started_at).count();
  const auto parsed = nlohmann::json::parse(response.body, nullptr, false);
  request_context->payload[kKnowledgeTelemetryPayloadKey] = nlohmann::json{
      {"status", response.status_code >= 200 && response.status_code < 300 ? "ready" : "degraded"},
      {"status_code", response.status_code},
      {"latency_ms", knowledge_latency_ms},
      {"transport", result.transport.empty() ? "controller-route" : result.transport},
  };
  if (response.status_code < 200 || response.status_code >= 300 || parsed.is_discarded()) {
    finish_activity({}, "failed");
    request_context->payload["__naim_knowledge_warning"] = nlohmann::json{
        {"status_code", response.status_code},
        {"message", parsed.is_discarded() ? response.body
                                          : parsed.value("message", std::string("knowledge context unavailable"))},
    };
    return std::nullopt;
  }
  request_context->payload[kKnowledgeContextPayloadKey] = parsed;
  std::vector<std::string> included_block_ids;
  const std::string instruction = naim::controller::BuildKnowledgeInstruction(
      parsed, naim::controller::KnowledgeInstructionBudget(resolution.desired_state), &included_block_ids);
  if (!instruction.empty()) {
    request_context->payload[kKnowledgeSystemInstructionPayloadKey] = instruction;
  }
  finish_activity(included_block_ids, "completed");
  return std::nullopt;
}

std::optional<naim::controller::InteractionValidationError>
InteractionHttpService::ResolveRequestContext(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  if (naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context->payload)) {
    naim::controller::ProvidedContextPolicy{}.Validate(
        request_context->payload);
    // The client gives the whole context. The plane adds only the explicit
    // skill_ids instructions and its plane tools with the skill index.
    const auto skills_started_at = std::chrono::steady_clock::now();
    const auto skills_error = ResolveRequestSkills(resolution, request_context);
    request_context->skills_resolve_ms =
        static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - skills_started_at)
                             .count());
    if (skills_error) return skills_error;
    return ResolveRequestPlaneTools(resolution, request_context);
  }
  if (const auto error = naim::controller::PreparePublicResponse(resolution, request_context)) return error;
  const auto skills_started_at = std::chrono::steady_clock::now();
  const auto skills_error = ResolveRequestSkills(resolution, request_context);
  request_context->skills_resolve_ms =
      static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - skills_started_at)
                           .count());
  if (skills_error) {
    return skills_error;
  }
  if (const auto knowledge_error =
          ResolveRequestKnowledge(resolution, request_context)) {
    return knowledge_error;
  }
  return ResolveRequestPlaneTools(resolution, request_context);
}

naim::controller::PlaneToolsBackends InteractionHttpService::MakePlaneToolsBackends() const {
  auto backends = naim::controller::DefaultPlaneToolsBackends(support_.settings());
  if (skills_factory_requester_) {
    backends.factory = [requester = skills_factory_requester_](
                           const std::string& db_path, const std::string& method,
                           const std::string& path, const json& body) {
      HttpRequest request;
      request.method = method;
      request.path = path;
      request.headers["content-type"] = "application/json";
      if (!body.is_null()) request.body = body.dump();
      try {
        const auto response = requester(db_path, request);
        auto parsed = json::parse(response.body, nullptr, false);
        return naim::controller::PlaneToolsFactoryReply{
            response.status_code, parsed.is_discarded() ? json::object() : std::move(parsed)};
      } catch (const std::exception& error) {
        // A transport fault is an answer of the draft, not a fault of the request.
        return naim::controller::PlaneToolsFactoryReply{502, json{{"message", error.what()}}};
      }
    };
  }
  backends.attach = plane_skill_attacher_;
  return backends;
}

std::optional<naim::controller::InteractionValidationError>
InteractionHttpService::ResolveRequestPlaneTools(
    const naim::controller::PlaneInteractionResolution& resolution,
    naim::controller::InteractionRequestContext* request_context) const {
  std::optional<naim::controller::InteractionValidationError> error;
  // A model member plane runs only the model turn. The skills, their plane
  // bindings, the skill runner and the knowledge scope belong to its parent.
  std::optional<naim::controller::PlaneInteractionResolution> parent_tools;
  if (!resolution.db_path.empty() && !resolution.desired_state.parent_plane.empty()) {
    naim::ControllerStore store(resolution.db_path);
    store.Initialize();
    if (auto parent = store.LoadDesiredState(resolution.desired_state.parent_plane)) {
      parent_tools = resolution;
      parent_tools->desired_state = std::move(*parent);
    }
  }
  request_context->model_plane = resolution.desired_state.plane_name;
  request_context->plane_tools = naim::controller::PlaneTools::Prepare(
      parent_tools ? *parent_tools : resolution, *request_context, MakePlaneToolsBackends(),
      &error);
  if (error) {
    return error;
  }
  // The background skill creation jobs of the owner and the session that
  // finished and that no response reported. The response marks them notified
  // when it carries them (MarkSkillAuthoringNoticesDelivered).
  std::string notice_lines;
  const auto job_conversation = naim::controller::SkillJobConversation(*request_context);
  if (!resolution.db_path.empty() && !job_conversation.empty()) {
    naim::ControllerStore store(resolution.db_path);
    store.Initialize();
    request_context->skill_authoring_notices = naim::controller::LoadSkillAuthoringNotices(
        store, resolution.desired_state.plane_name, request_context->owner_kind,
        request_context->owner_user_id,
        job_conversation,
        &notice_lines);
  }
  std::string instruction =
      request_context->plane_tools ? request_context->plane_tools->SystemInstruction() : "";
  if (!notice_lines.empty()) {
    instruction += (instruction.empty() ? "" : "\n\n") + notice_lines;
  }
  if (!instruction.empty()) {
    request_context->payload[naim::controller::kPlaneToolsSystemInstructionPayloadKey] =
        instruction;
  }
  return std::nullopt;
}

void InteractionHttpService::RunSkillAuthoringJob(
    const std::string& db_path, const naim::SkillAuthoringJobRecord& job,
    const std::shared_ptr<naim::controller::SkillAuthoring>& authoring) const {
  const auto resolution = ResolvePlane(db_path, job.plane_name);
  if (!resolution.CanServe()) {
    throw std::runtime_error("the plane interaction target is not ready");
  }
  RunSkillAuthoringJobOn(resolution, job, authoring);
}

void InteractionHttpService::RunSkillAuthoringJobOn(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::SkillAuthoringJobRecord& job,
    const std::shared_ptr<naim::controller::SkillAuthoring>& authoring) const {
  // Dispatch waits and model reads end when the job stops: cancel, time
  // limit or controller stop.
  const std::function<bool()> stop = [&authoring] { return authoring->Stopped(); };
  const ScopedInteractionClientCancellation stop_check(stop);
  if (authoring->Stopped()) throw std::runtime_error("the skill creation job stopped");
  InteractionRequestContext context;
  context.request_id = "skill-job-" + job.id;
  context.owner_kind = job.owner_kind;
  context.owner_user_id = job.owner_user_id;
  context.persist_conversation = false;
  const json payload{
      {"messages",
       json::array({{{"role", "user"}, {"content", naim::controller::SkillAuthoringJobTask(job)}}})}};
  if (const auto invalid = naim::controller::InteractionRequestValidator{}
                               .ValidateAndNormalizeRequest(resolution, payload, &context)) {
    throw std::runtime_error(invalid->code + ": " + invalid->message);
  }
  std::optional<naim::controller::InteractionValidationError> error;
  context.plane_tools = naim::controller::PlaneTools::Prepare(resolution, context,
                                                               MakePlaneToolsBackends(), &error,
                                                               authoring);
  if (error) throw std::runtime_error(error->code + ": " + error->message);
  if (!context.plane_tools || context.plane_tools->authoring() == nullptr) {
    throw std::runtime_error("authoring_disabled: the plane does not let the model create skills");
  }
  context.payload[naim::controller::kPlaneToolsSystemInstructionPayloadKey] =
      context.plane_tools->SystemInstruction();
  // Each model call waits for dispatch with its own deadline, never past the
  // job time limit.
  const auto job_deadline =
      authoring->deadline.value_or(std::chrono::steady_clock::now() + std::chrono::minutes(10));
  auto execution_resolution = resolution;
  execution_resolution.request_kv_scope = BuildInteractionKvScope(
      resolution.desired_state, context.owner_kind, context.owner_user_id);
  const auto result =
      naim::controller::InteractionHttpExecutorFactory(support_, context.dispatch_timeout_ms,
                                                       job_deadline)
          .MakeSessionExecutor()
          .Execute(execution_resolution, context);
  // A job without an approved draft tells the owner how the model stopped.
  authoring->model_end = json{
      {"text", naim::controller::TruncateUtf8(result.content,
                                              naim::controller::kSkillAuthoringModelTextBytes)},
      {"stopReason", result.stop_reason},
      {"finishReason", result.final_finish_reason},
      {"completionTokens", result.total_completion_tokens}};
}

HttpResponse InteractionHttpService::BuildSessionResponse(
    const naim::controller::PlaneInteractionResolution& resolution,
    const naim::controller::InteractionRequestContext& request_context,
    const naim::controller::InteractionSessionResult& result) const {
  if (naim::controller::PublicResponseEnabled(resolution) &&
      !naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context.payload)) {
    auto headers =
        naim::controller::InteractionRequestContractSupport{}
            .BuildInteractionResponseHeaders(request_context.request_id);
    headers["x-naim-skills-resolve-ms"] =
        std::to_string(request_context.skills_resolve_ms);
    for (const auto &[name, value] :
         BuildKnowledgeHeaders(request_context.payload))
      headers[name] = value;
    auto response = support_.BuildJsonResponse(
        result.completion_status == "failed" ? 502 : 200,
        result.public_response, headers);
    naim::controller::MarkSkillAuthoringNoticesDelivered(resolution.db_path,
                                                        result.skill_authoring);
    return response;
  }
  const naim::controller::InteractionSessionPresenter presenter;
  auto response_spec =
      presenter.BuildResponseSpec(resolution, request_context, result);
  if (naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context.payload))
    response_spec.payload["context_mode"] = "provided_only";
  auto headers =
      naim::controller::InteractionRequestContractSupport{}
          .BuildInteractionResponseHeaders(request_context.request_id);
  for (const auto& [name, value] : BuildCompressionHeaders(result)) {
    headers[name] = value;
  }
  for (const auto& [name, value] : BuildKnowledgeHeaders(request_context.payload)) {
    headers[name] = value;
  }
  headers["x-naim-skills-resolve-ms"] =
      std::to_string(request_context.skills_resolve_ms);
  if (naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context.payload))
    headers["x-naim-context-mode"] = "provided_only";
  auto response = support_.BuildJsonResponse(
      response_spec.status_code,
      response_spec.payload,
      headers);
  if (response_spec.status_code >= 200 && response_spec.status_code < 300)
    naim::controller::MarkSkillAuthoringNoticesDelivered(resolution.db_path,
                                                        result.skill_authoring);
  return response;
}

HttpResponse InteractionHttpService::ProxyJson(
    const naim::controller::PlaneInteractionResolution& resolution,
    const std::string& request_id,
    const std::string& method,
    const std::string& path,
    const std::string& body) const {
  const auto proxy_executor =
      naim::controller::InteractionHttpExecutorFactory(support_)
          .MakeProxyExecutor(
              [&](const naim::controller::PlaneInteractionResolution& candidate,
                  naim::controller::InteractionRequestContext* request_context) {
                return ResolveRequestContext(candidate, request_context);
              });
  const auto result =
      proxy_executor.Execute(resolution, request_id, method, path, body);
  if (result.json_response.has_value()) {
    return support_.BuildJsonResponse(
        result.json_response->status_code,
        result.json_response->payload,
        naim::controller::InteractionRequestContractSupport{}
            .BuildInteractionResponseHeaders(request_id));
  }
  HttpResponse upstream;
  upstream.status_code = result.upstream.status_code;
  upstream.body = result.upstream.body;
  upstream.headers = result.upstream.headers;
  return upstream;
}

void InteractionHttpService::StreamPlaneInteractionSse(
    naim::platform::SocketHandle client_fd,
    const std::string& db_path,
    const HttpRequest& request,
    AuthSupportService& auth_support) const {
  const ScopedInteractionClientCancellation cancellation(client_fd);
  const std::string request_id =
      naim::controller::InteractionRequestIdentitySupport{}.GenerateRequestId();
  const auto executor_factory =
      naim::controller::InteractionHttpExecutorFactory(support_);
  const auto setup_result = executor_factory
      .MakeStreamRequestPreparationService(
          [&](const naim::controller::PlaneInteractionResolution& resolution,
              naim::controller::InteractionRequestContext* request_context) {
            return ResolveRequestContext(resolution, request_context);
          })
      .Prepare(
      db_path, naim::controller::RoutedRequest(request), request_id, auth_support);
  if (setup_result.error_response.has_value()) {
    support_.SendHttpResponse(client_fd, *setup_result.error_response);
    support_.ShutdownAndCloseSocket(client_fd);
    return;
  }
  // A plane-scoped service with an office role waits for the turn of the role
  // before the stream starts, as in a call without a stream.
  const auto& setup = *setup_result.setup;
  std::unique_ptr<naim::controller::PlaneOfficeCallTurn> office_turn;
  try {
    office_turn = naim::controller::PlaneOfficeCallTurn::Take(
        request.headers, setup.request_context.owner_kind, request_id, "interaction",
        std::chrono::milliseconds(setup.request_context.dispatch_timeout_ms), [&] {
          return std::make_unique<naim::controller::PlaneOfficeTransport>(
              db_path, setup.plane_name, support_.settings().node_names);
        });
  } catch (const naim::controller::OfficeTurnError& error) {
    support_.SendHttpResponse(
        client_fd, naim::controller::InteractionStreamHttpErrorResponseBuilder{}.Build(
                       error.status(), request_id, error.code(), error.what(),
                       error.retryable(), setup.plane_name));
    support_.ShutdownAndCloseSocket(client_fd);
    return;
  }

  StreamPreparedInteractionSse(client_fd, db_path, request_id, std::move(*setup_result.setup));
  if (office_turn)
    office_turn->Finish(true, "stream ended");
}

void InteractionHttpService::StreamPreparedInteractionSse(
    naim::platform::SocketHandle client_fd, const std::string& db_path,
    const std::string& request_id, naim::controller::InteractionStreamSetup setup) const {
  const ScopedInteractionClientCancellation cancellation(client_fd);
  const auto executor_factory =
      naim::controller::InteractionHttpExecutorFactory(
          support_, setup.request_context.dispatch_class,
          setup.request_context.dispatch_timeout_ms);
  const std::string plane_name = setup.plane_name;
  PlaneInteractionResolution resolution = std::move(setup.resolution);
  InteractionRequestContext request_context =
      std::move(setup.request_context);
  resolution.request_kv_scope = BuildInteractionKvScope(
      resolution.desired_state, request_context.owner_kind, request_context.owner_user_id);
  ResolvedInteractionPolicy resolved_policy =
      std::move(setup.resolved_policy);

  const std::string stream_session_id =
      request_context.conversation_session_id.empty()
          ? naim::controller::InteractionRequestIdentitySupport{}
                .GenerateSessionId()
          : request_context.conversation_session_id;

  auto stream_headers =
      naim::controller::InteractionRequestContractSupport{}
          .BuildInteractionResponseHeaders(request_id);
  for (const auto& [name, value] : BuildKnowledgeHeaders(request_context.payload)) {
    stream_headers[name] = value;
  }
  stream_headers["x-naim-skills-resolve-ms"] =
      std::to_string(request_context.skills_resolve_ms);
  const bool provided_context =
      naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context.payload);
  bool headers_sent = !provided_context;
  json unconfirmed_error;
  std::vector<std::string> pending_frames;
  const auto send_frame = [&](const std::string &frame) {
    if (!headers_sent) {
      pending_frames.push_back(frame);
      return true;
    }
    return support_.SendAll(client_fd, frame);
  };
  const auto acknowledge_context = [&]() {
    if (headers_sent)
      return true;
    stream_headers["x-naim-context-mode"] = "provided_only";
    if (!support_.SendSseHeaders(client_fd, stream_headers))
      return false;
    headers_sent = true;
    for (const auto &frame : pending_frames)
      if (!support_.SendAll(client_fd, frame))
        return false;
    pending_frames.clear();
    return true;
  };
  if (!provided_context &&
      !support_.SendSseHeaders(client_fd, stream_headers)) {
    support_.ShutdownAndCloseSocket(client_fd);
    return;
  }

  if (naim::controller::PublicResponseEnabled(resolution) &&
      !naim::controller::ProvidedContextPolicy{}.IsProvidedOnly(
          request_context.payload)) {
    const naim::controller::InteractionSseFrameBuilder frames;
    try {
      const auto executor = executor_factory.MakeStreamSegmentExecutor();
      bool notices_sent = false;
      const auto result = naim::controller::ExecutePublicResponse(resolution, request_context, resolved_policy, executor,
          [&](const std::string& name, const json& value) {
            const bool sent = support_.SendAll(client_fd, frames.BuildEventFrame(name, value));
            // A terminal response event carries the skill creation notices.
            if (sent && value.is_object() && value.contains("skill_authoring"))
              notices_sent = true;
            return sent;
          });
      if (notices_sent)
        naim::controller::MarkSkillAuthoringNoticesDelivered(db_path, result.skill_authoring);
      (void)InteractionConversationService().PersistResponse(db_path, resolution, &request_context, result);
      support_.SendAll(client_fd, frames.BuildDoneFrame());
    } catch (const std::exception&) {
      // Delivery failure ends this attempt. Never start a second model request.
    }
    support_.ShutdownAndCloseSocket(client_fd);
    return;
  }

  const naim::controller::InteractionSseFrameBuilder public_frames;
  if (!send_frame(public_frames.BuildEventFrame("progress",
                                                json{{"request_id", request_id},
                                                     {"phase", "context_ready"},
                                                     {"source", "runtime"}}))) {
    support_.ShutdownAndCloseSocket(client_fd);
    return;
  }
  const auto stream_session_executor =
      executor_factory.MakeStreamSessionExecutor();
  const auto stream_segment_executor =
      executor_factory.MakeStreamSegmentExecutor();
  const naim::controller::InteractionSseFrameBuilder sse_frame_builder;
  bool notices_sent = false;
  const auto send_event = MakeDefaultStreamEventSender(
      resolution, [&](const std::string &event, const json &payload) {
        // The terminal events carry the skill creation notices in naim.
        if ((event == "complete" || event == "session_complete") && payload.is_object() &&
            payload.value("naim", json::object()).contains("skill_authoring")) {
          if (!send_frame(sse_frame_builder.BuildEventFrame(event, payload))) return false;
          notices_sent = true;
          return true;
        }
        // The session presenter has already removed unsafe upstream fields.
        // Keep its first failure even when the runtime cannot acknowledge the
        // context mode. An error never supplies that acknowledgement.
        if (provided_context && !headers_sent && event == "error" &&
            unconfirmed_error.is_null() && payload.is_object() &&
            payload.value("error", json{}).is_object())
          unconfirmed_error = payload;
        return send_frame(sse_frame_builder.BuildEventFrame(event, payload));
      });
  const auto result = stream_session_executor.Execute(
      request_id, stream_session_id, plane_name, resolution, request_context,
      resolved_policy,
      [&](const json &payload, int segment_index) {
        return stream_segment_executor.Execute(
            resolution, request_context, resolved_policy, stream_session_id,
            request_id, payload, segment_index,
            [&](const std::string &model, const std::string &delta) {
              return send_event(
                  "delta",
                  json{
                      {"request_id", request_id},
                      {"session_id", stream_session_id},
                      {"segment_index", segment_index},
                      {"continuation_index", segment_index},
                      {"model", model},
                      {"delta", delta},
                  });
            },
            send_event,
            provided_context ? std::function<bool()>(acknowledge_context)
                             : std::function<bool()>{});
      },
      send_event,
      [&]() { return send_frame(sse_frame_builder.BuildDoneFrame()); });
  if (provided_context && !headers_sent) {
    const auto failure = unconfirmed_error.is_object()
        ? std::move(unconfirmed_error)
        : json{{"error", {{"code", "provided_context_unconfirmed"},
                          {"message", "The inference stream did not confirm provided context"},
                          {"retryable", false}}}};
    auto status = failure.at("error").value("http_status", 502);
    // A runtime credential failure cannot request a new Controller login.
    if (status < 400 || status >= 600 || status == 401 || status == 407)
      status = 502;
    support_.SendHttpResponse(
        client_fd,
        support_.BuildJsonResponse(status, failure, {}));
    support_.ShutdownAndCloseSocket(client_fd);
    return;
  }
  (void)InteractionConversationService().PersistResponse(
      db_path, resolution, &request_context, result);
  if (notices_sent)
    naim::controller::MarkSkillAuthoringNoticesDelivered(db_path, result.skill_authoring);

  support_.ShutdownAndCloseSocket(client_fd);
}

}  // namespace naim::controller
