#include "naim/api/interaction/plane_interaction_http_service.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "naim/api/auth/auth_request_credentials.h"
#include "naim/api/http/route_access.h"
#include "naim/api/http/route_actions.h"
#include "naim/api/knowledge/knowledge_vault_http_reply.h"
#include "naim/api/skills/plane_skill_call_http_service.h"
#include "naim/control/interaction/interaction_conversation_service.h"
#include "naim/control/interaction/interaction_dispatch_identity.h"
#include "naim/control/interaction/interaction_kv_scope.h"
#include "naim/control/interaction/interaction_response_features.h"
#include "naim/control/interaction/interaction_service.h"
#include "naim/control/interaction/managed_inference_policy.h"
#include "naim/control/interaction/provided_context_policy.h"
#include "naim/control/knowledge/knowledge_vault_service.h"
#include "naim/control/office/plane_office_call_turn.h"
#include "naim/control/office/plane_office_transport.h"
#include "naim/control/skills/skill_authoring_service.h"
#include "naim/knowledge/client_sync_access_codec.h"
#include "naim/security/crypto_utils.h"
#include "naim/state/desired_state_v2_model_members.h"
#include "naim/state/sqlite_store.h"

using nlohmann::json;

namespace naim::controller {
namespace {

std::string LowercaseCopy(const std::string &value) {
  std::string lowered;
  lowered.reserve(value.size());
  for (unsigned char ch : value) {
    lowered.push_back(static_cast<char>(std::tolower(ch)));
  }
  return lowered;
}

int InteractionErrorStatusCode(const InteractionValidationError &error) {
  if (error.code == "model_mismatch" || error.code == "skills_disabled" ||
      error.code == "skills_not_ready" || error.code == "session_conflict" ||
      error.code == "session_plane_mismatch") {
    return 409;
  }
  if (error.code == "session_not_found") {
    return 404;
  }
  if (error.code == "session_delta_invalid") {
    return 422;
  }
  if (error.code == "session_restore_failed") {
    return 500;
  }
  return 400;
}

}  // namespace

PlaneInteractionHttpService::PlaneInteractionHttpService(
    std::string db_path, AuthSupportService &auth_support,
    InteractionHttpService &interaction_service, const ControlSettings &settings,
    BuildJsonResponseFn build_json_response)
    : db_path_(std::move(db_path)),
      auth_support_(auth_support),
      interaction_service_(interaction_service),
      settings_(settings),
      build_json_response_(std::move(build_json_response)) {}

std::optional<HttpResponse> PlaneInteractionHttpService::TryHandle(
    const RoutedRequest &request) const {
  static const RouteActions<Action> actions{
      {"chat.status", Action::kStatus},
      {"chat.models", Action::kModels},
      {"chat.complete", Action::kComplete},
      {"chat.prepare", Action::kPrepare},
      {"chat.stream", Action::kStream},
      {"chat.sessions.list", Action::kSessions},
      {"chat.sessions.search", Action::kSearchSessions},
      {"chat.sessions.read", Action::kSession},
      {"chat.sessions.delete", Action::kSession},
      {"chat.skills.run", Action::kSkillCall},
      {"chat.skills.context", Action::kSkillCall},
      {"chat.skills.package", Action::kSkillCall},
      {"chat.subjects.resolve", Action::kResolveSubject},
      {"chat.memory.list", Action::kMemory},
      {"chat.memory.write", Action::kMemory},
      {"chat.memory.delete", Action::kMemory},
      {"chat.memory.search", Action::kSearchMemory},
      {"planes.skills.jobs.list", Action::kJobs},
      {"planes.skills.jobs.read", Action::kJobs},
      {"planes.skills.jobs.cancel", Action::kCancelJob},
  };
  const auto *action = actions.FindPath(request);
  if (action == nullptr) {
    return std::nullopt;
  }
  switch (*action) {
    case Action::kStatus:
      return ReadStatus(request);
    case Action::kModels:
      return ListModels(request);
    case Action::kComplete:
      return Complete(request, false);
    case Action::kPrepare:
      return Complete(request, true);
    case Action::kStream:
      // The HTTP server answers POST before the router.
      return build_json_response_(405, json{{"status", "method_not_allowed"}}, {});
    case Action::kSessions:
      return ListSessions(request);
    case Action::kSearchSessions:
      return HandleSession(request, true);
    case Action::kSession:
      return HandleSession(request, false);
    case Action::kSkillCall:
      return HandleSkillCall(request);
    case Action::kResolveSubject:
      return ResolveSubject(request);
    case Action::kMemory:
      return HandleMemory(request, false);
    case Action::kSearchMemory:
      return HandleMemory(request, true);
    case Action::kJobs:
      return HandleJobs(request, false);
    case Action::kCancelJob:
      return HandleJobs(request, true);
  }
  throw std::logic_error("unknown plane interaction action");
}

std::string PlaneInteractionHttpService::SubjectId(const HttpRequest &request) {
  const auto found = request.headers.find("x-naim-subject-id");
  return found == request.headers.end() ? std::string{} : found->second;
}

bool PlaneInteractionHttpService::HasServiceScope(naim::ControllerStore& store,
                     const naim::AuthSessionRecord& session,
                     std::string_view required_scope) {
  if (session.session_kind != "service") return false;
  const auto account = store.LoadServiceAccountById(session.principal_id);
  if (!account.has_value()) return false;
  const auto scopes = json::parse(account->scopes_json, nullptr, false);
  return scopes.is_array() &&
         std::find(scopes.begin(), scopes.end(), json(required_scope)) != scopes.end();
}

HttpResponse PlaneInteractionHttpService::StandaloneError(
    const std::string &request_id, const std::string &plane_name, int status_code,
    const std::string &code, const std::string &message, bool retryable) const {
  return build_json_response_(
      status_code,
      interaction_responder_.BuildStandaloneErrorPayload(request_id, code, message, retryable,
                                                         plane_name),
      request_contract_support_.BuildInteractionResponseHeaders(request_id));
}

HttpResponse PlaneInteractionHttpService::ReadStatus(const RoutedRequest &routed) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto build_standalone_error = [&](int status_code, const std::string &code,
                                          const std::string &message, bool retryable) {
    return StandaloneError(request_id, plane_name, status_code, code, message, retryable);
  };
  if (request.method != "GET") {
    return build_standalone_error(
        405, "method_not_allowed",
        "interaction status endpoint accepts GET only", false);
  }
  try {
    naim::ControllerStore store(db_path_);
    store.Initialize();
    if (!auth_support_.AuthenticatePlaneRequest(
            store, AuthRequestCredentials::From(request), plane_name)
             .has_value()) {
      return build_standalone_error(401, "unauthorized",
                                    RouteAccess::kPlaneCredentialMessage, false);
    }
    PlaneInteractionResolution resolution =
        interaction_service_.ResolvePlane(db_path_, plane_name);
    json payload = resolution.status_payload;
    bool all_managed_ready = ManagedInferencePolicy{}.IsRuntimeReady(resolution);
    if (!resolution.desired_state.model_members_json.empty()) {
      // A multi-model plane is ready when every model is ready.
      json models = json::array({json{
          {"name", naim::kPrimaryPlaneModelName},
          {"plane", plane_name},
          {"served_model_name", payload.value("served_model_name", std::string{})},
          {"ready", payload.value("ready", false)},
          {"managed_inference_ready", all_managed_ready}}});
      for (const auto &entry : json::parse(resolution.desired_state.model_members_json)) {
        const auto member = naim::ModelMemberPlaneName(
            plane_name, entry.at("name").get<std::string>());
        json model{{"name", entry.at("name")}, {"plane", member}};
        try {
          const auto member_resolution =
              interaction_service_.ResolvePlane(db_path_, member);
          const bool member_ready = ManagedInferencePolicy{}.IsRuntimeReady(member_resolution);
          model["served_model_name"] =
              member_resolution.status_payload.value("served_model_name", std::string{});
          model["ready"] = member_resolution.status_payload.value("ready", false);
          model["managed_inference_ready"] = member_ready;
          all_managed_ready = all_managed_ready && member_ready;
          payload["ready"] = payload.value("ready", false) && model["ready"].get<bool>();
        } catch (const std::exception &) {
          model["ready"] = false;
          model["managed_inference_ready"] = false;
          all_managed_ready = false;
          payload["ready"] = false;
        }
        models.push_back(std::move(model));
      }
      payload["models"] = std::move(models);
    }
    payload["managed_inference_ready"] = all_managed_ready;
    payload["request_id"] = request_id;
    payload["naim"] =
        request_contract_support_.BuildInteractionContractMetadata(resolution,
                                                                  request_id);
    return build_json_response_(
        200, payload,
        request_contract_support_.BuildInteractionResponseHeaders(request_id));
  } catch (const ControllerTransportError &error) {
    return build_standalone_error(503, "plane_transport_unavailable",
                                  error.what(), true);
  } catch (const std::exception &error) {
    return build_standalone_error(404, "plane_not_found", error.what(),
                                  false);
  }
}

HttpResponse PlaneInteractionHttpService::ListModels(const RoutedRequest &routed) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto build_standalone_error = [&](int status_code, const std::string &code,
                                          const std::string &message, bool retryable) {
    return StandaloneError(request_id, plane_name, status_code, code, message, retryable);
  };
  if (request.method != "GET") {
    return build_standalone_error(
        405, "method_not_allowed",
        "interaction models endpoint accepts GET only", false);
  }
  try {
    naim::ControllerStore store(db_path_);
    store.Initialize();
    if (!auth_support_.AuthenticatePlaneRequest(
            store, AuthRequestCredentials::From(request), plane_name)
             .has_value()) {
      return build_standalone_error(401, "unauthorized",
                                    RouteAccess::kPlaneCredentialMessage, false);
    }
    const PlaneInteractionResolution resolution =
        interaction_service_.ResolvePlane(db_path_, plane_name);
    auto response = interaction_service_.ProxyJson(resolution, request_id, "GET",
                                                   "/v1/models");
    if (resolution.desired_state.model_members_json.empty() ||
        response.status_code != 200) {
      return response;
    }
    // A multi-model plane lists the models of all its member planes.
    auto models = json::parse(response.body, nullptr, false);
    if (!models.is_object() || !models.contains("data") || !models.at("data").is_array()) {
      return response;
    }
    for (const auto &entry : json::parse(resolution.desired_state.model_members_json)) {
      const auto member_response = interaction_service_.ProxyJson(
          interaction_service_.ResolvePlane(
              db_path_, naim::ModelMemberPlaneName(plane_name,
                                                   entry.at("name").get<std::string>())),
          request_id, "GET", "/v1/models");
      const auto member_models = json::parse(member_response.body, nullptr, false);
      if (member_response.status_code == 200 && member_models.is_object() &&
          member_models.contains("data") && member_models.at("data").is_array()) {
        for (const auto &model : member_models.at("data"))
          models["data"].push_back(model);
      }
    }
    response.body = models.dump();
    return response;
  } catch (const ControllerTransportError &error) {
    return build_standalone_error(503, "plane_transport_unavailable",
                                  error.what(), true);
  } catch (const std::exception &error) {
    return build_standalone_error(404, "plane_not_found", error.what(),
                                  false);
  }
}

HttpResponse PlaneInteractionHttpService::HandleMemory(
    const RoutedRequest &routed, bool searching) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const auto respond = [&](int status, const std::string& code) {
    return build_json_response_(status, json{{"status", code}}, {});
  };
  if (SubjectId(request).empty()) return respond(400, "subject_id_required");
  try {
    const auto resolution = interaction_service_.ResolvePlane(db_path_, plane_name);
    naim::ControllerStore store(db_path_);
    store.Initialize();
    const auto authenticated = auth_support_.AuthenticatePlaneRequest(
        store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) return respond(401, "unauthorized");
    const auto principal = ResolveInteractionSubjectPrincipal(
        store, authenticated, plane_name, SubjectId(request));
    if (!principal.has_value()) return respond(403, "subject_scope_forbidden");
    const bool writing = request.method == "POST" && !searching;
    const bool deleting = request.method == "DELETE";
    const std::string_view required_scope = writing ? "knowledge:write" :
        deleting ? "knowledge:delete" : "knowledge:read";
    if (!HasServiceScope(store, authenticated->second, required_scope)) {
      return respond(403, "knowledge_scope_forbidden");
    }
    if (searching && request.method != "POST") return respond(405, "method_not_allowed");
    if (!searching && request.method != "GET" && !writing && !deleting) {
      return respond(405, "method_not_allowed");
    }
    const json payload = request.body.empty()
        ? json::object() : json::parse(request.body, nullptr, false);
    if (!payload.is_object()) return respond(400, "invalid_body");
    std::string key;
    if (!searching) {
      if (request.method == "GET") {
        const auto it = request.query_params.find("key");
        if (it != request.query_params.end()) key = it->second;
      } else if (payload.contains("key") && payload.at("key").is_string()) {
        key = payload.at("key").get<std::string>();
      }
      if ((key.empty() && request.method != "GET") || key.size() > 128 ||
          std::any_of(key.begin(), key.end(), [](unsigned char ch) {
            return ch < 0x20 || ch == 0x7f;
          })) return respond(400, "invalid_key");
    }
    const std::string id_prefix = "subject-memory-" +
        naim::ComputeSha256Hex(plane_name + ":" + principal->owner_kind).substr(0, 32) + "-";
    const bool listing = !searching && request.method == "GET" && key.empty();
    if (listing) {
      const auto limit_it = request.query_params.find("limit");
      int limit = 50;
      if (limit_it != request.query_params.end()) {
        try {
          std::size_t used = 0;
          limit = std::stoi(limit_it->second, &used);
          if (used != limit_it->second.size()) return respond(400, "invalid_limit");
        }
        catch (const std::exception&) { return respond(400, "invalid_limit"); }
        if (limit < 1 || limit > 100) return respond(400, "invalid_limit");
      }
      const auto cursor_it = request.query_params.find("cursor");
      const std::string cursor = cursor_it == request.query_params.end()
          ? std::string{} : cursor_it->second;
      if (!cursor.empty() &&
          (!cursor.starts_with(id_prefix) || cursor.size() != id_prefix.size() + 64 ||
           !std::all_of(cursor.begin() + id_prefix.size(), cursor.end(),
               [](unsigned char ch) { return std::isxdigit(ch) != 0; }))) {
        return respond(400, "invalid_cursor");
      }
      KnowledgeVaultRequest upstream;
      upstream.service_id = resolution.desired_state.knowledge.has_value()
          ? resolution.desired_state.knowledge->service_id : std::string{};
      upstream.content_type = "application/json";
      upstream.method = "POST";
      upstream.body = json{{"plane_id", plane_name}, {"list_all", true},
                           {"scope_ids", json::array({principal->owner_kind})},
                           {"start_after", "blocks:" + (cursor.empty() ? id_prefix : cursor)},
                           {"limit", limit}}.dump();
      auto response =
          KnowledgeVaultHttpReply::Of(KnowledgeVaultService(settings_).ProxyOwnerRequest(
              db_path_, upstream, "/v1/search", 10000, {principal->owner_kind}));
      if (response.status_code != 200) return response;
      const auto result = json::parse(response.body, nullptr, false);
      if (!result.is_object() || !result.value("results", json::array()).is_array()) {
        return respond(502, "invalid_knowledge_response");
      }
      json entries = json::array();
      for (const auto& item : result.at("results")) {
        if (!item.is_object()) continue;
        const auto id = item.value("block_id", std::string{});
        if (!id.starts_with(id_prefix)) continue;
        if (item.value("mode", std::string{}) == "redacted" ||
            item.value("scope_ids", json::array()) !=
                json::array({principal->owner_kind})) continue;
        entries.push_back(json{{"key", item.value("title", std::string{})},
                               {"version_id", item.value("version_id", std::string{})},
                               {"summary", item.value("summary", std::string{})}});
      }
      const auto raw_cursor = result.value("next_cursor", std::string{});
      const bool complete = result.value("complete", true) ||
          !raw_cursor.starts_with("blocks:" + id_prefix);
      const auto next_cursor = complete ? std::string{} :
          raw_cursor.substr(std::string("blocks:").size());
      return build_json_response_(200,
          json{{"entries", entries}, {"next_cursor", next_cursor},
               {"complete", complete}}, {});
    }
    const std::string block_id = id_prefix + naim::ComputeSha256Hex(key);
    KnowledgeVaultRequest upstream;
    upstream.service_id = resolution.desired_state.knowledge.has_value()
        ? resolution.desired_state.knowledge->service_id : std::string{};
    upstream.content_type = "application/json";
    std::string upstream_path;
    if (searching) {
      if (!payload.contains("query") || !payload.at("query").is_string()) {
        return respond(400, "invalid_query");
      }
      const std::string query = payload.at("query").get<std::string>();
      if (query.empty() || query.size() > 256) return respond(400, "invalid_query");
      upstream.method = "POST";
      upstream_path = "/v1/search";
      upstream.body = json{{"plane_id", plane_name}, {"query", query},
                           {"scope_ids", json::array({principal->owner_kind})},
                           {"limit", 100}}.dump();
    } else if (writing) {
      if (!payload.contains("value") || payload.at("value").dump().size() > 65536) {
        return respond(400, "invalid_value");
      }
      if (payload.contains("source") && !payload.at("source").is_string()) {
        return respond(400, "invalid_source");
      }
      const auto source = payload.value("source", std::string{});
      if (source.size() > 256 || std::any_of(source.begin(), source.end(),
          [](unsigned char ch) { return ch < 0x20 || ch == 0x7f; })) {
        return respond(400, "invalid_source");
      }
      if (payload.contains("confidence") && !payload.at("confidence").is_number()) {
        return respond(400, "invalid_confidence");
      }
      const auto confidence = payload.value("confidence", 1.0);
      if (
          confidence < 0.0 || confidence > 1.0) return respond(400, "invalid_confidence");
      const auto expiry = payload.value("expires_at_epoch_ms", json(0));
      const bool valid_expiry = expiry.is_number_unsigned()
          ? expiry.get<std::uint64_t>() <=
                static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
          : expiry.is_number_integer() && expiry.get<std::int64_t>() >= 0;
      if (!valid_expiry) {
        return respond(400, "invalid_expiry");
      }
      if (payload.contains("expected_version_id") &&
          (!payload.at("expected_version_id").is_string() ||
           payload.at("expected_version_id").get<std::string>().size() > 128)) {
        return respond(400, "invalid_version");
      }
      const auto& value = payload.at("value");
      upstream.method = "POST";
      upstream_path = "/v1/blocks";
      json block = json{{"block_id", block_id}, {"knowledge_id", block_id},
                           {"plane_id", plane_name}, {"type", "subject_memory"},
                           {"title", key},
                           {"body", value.is_string() ? value.get<std::string>() : value.dump()},
                           {"payload", json{{"value", value}, {"source", source},
                                            {"expires_at_epoch_ms", expiry}}},
                           {"confidence", confidence},
                           {"scope_ids", json::array({principal->owner_kind})},
                           {"created_by", authenticated->second.principal_id}};
      if (payload.contains("expected_version_id")) {
        block["expected_version_id"] = payload.at("expected_version_id");
      }
      upstream.body = block.dump();
    } else {
      upstream.method = request.method;
      upstream_path = "/v1/blocks/" + block_id;
      if (deleting) upstream.body = json{{"reason", "subject_memory_deleted"}}.dump();
    }
    auto response = KnowledgeVaultHttpReply::Of(KnowledgeVaultService(settings_).ProxyOwnerRequest(
        db_path_, upstream, upstream_path, 10000, {principal->owner_kind}));
    if (searching && response.status_code == 200) {
      auto result = json::parse(response.body, nullptr, false);
      if (!result.is_object() || !result.contains("results") ||
          !result.at("results").is_array()) {
        return respond(502, "invalid_knowledge_response");
      }
      json matches = json::array();
      for (const auto& item : result.at("results")) {
        if (item.is_object() && item.value("block_id", std::string{}).starts_with(id_prefix) &&
            item.value("mode", std::string{}) != "redacted" &&
            item.value("scope_ids", json::array()) ==
                json::array({principal->owner_kind})) matches.push_back(item);
      }
      return build_json_response_(200, json{{"results", matches}}, {});
    }
    if (!searching && request.method == "GET" && response.status_code == 200) {
      const auto result = json::parse(response.body, nullptr, false);
      if (!result.is_object() || !result.contains("block") ||
          !result.at("block").is_object() ||
          result.value("status", std::string{}) == "deleted" ||
          result.at("block").value("block_id", std::string{}) != block_id ||
          result.at("block").value("owner_plane_id", std::string{}) != plane_name ||
          result.at("block").value("scope_ids", json::array()) !=
              json::array({principal->owner_kind})) {
        return respond(404, "not_found");
      }
      const auto stored_payload = result.at("block").value("payload", json::object());
      if (!stored_payload.is_object() || !stored_payload.contains("value")) {
        return respond(502, "invalid_knowledge_response");
      }
      const auto expiry = stored_payload.value("expires_at_epoch_ms", json(0));
      if (expiry.is_number_integer() && expiry.get<std::int64_t>() > 0 &&
          expiry.get<std::int64_t>() <= static_cast<std::int64_t>(std::time(nullptr)) * 1000) {
        return respond(404, "not_found");
      }
      return build_json_response_(200,
          json{{"key", key}, {"value", stored_payload.at("value")},
               {"source", stored_payload.value("source", std::string{})},
               {"confidence", result.at("block").value("confidence", 1.0)},
               {"expires_at_epoch_ms", expiry},
               {"version_id", result.at("block").value("version_id", std::string{})}}, {});
    }
    if (writing && response.status_code == 201) {
      const auto written = json::parse(response.body, nullptr, false);
      if (!written.is_object() || !written.contains("block") ||
          !written.at("block").is_object()) return respond(502, "invalid_knowledge_response");
      return build_json_response_(201,
          json{{"status", "stored"}, {"key", key},
               {"version_id", written.at("block").value("version_id", std::string{})}}, {});
    }
    if (deleting && response.status_code == 200) {
      return build_json_response_(200, json{{"status", "deleted"}, {"key", key}}, {});
    }
    return response;
  } catch (const std::exception&) {
    return respond(500, "subject_memory_unavailable");
  }
}

HttpResponse PlaneInteractionHttpService::ResolveSubject(const RoutedRequest &routed) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto build_error = [&](int status, const std::string& code,
                               const std::string& message) {
    return build_json_response_(
        status, interaction_responder_.BuildStandaloneErrorPayload(
            request_id, code, message, false, plane_name),
        request_contract_support_.BuildInteractionResponseHeaders(request_id));
  };
  if (request.method != "POST") {
    return build_error(405, "method_not_allowed", "subject binding accepts POST only");
  }
  const auto body = json::parse(request.body, nullptr, false);
  if (!body.is_object() || !body.contains("subject_id") ||
      !body.at("subject_id").is_string()) {
    return build_error(400, "invalid_subject", "subject_id is required");
  }
  try {
    const auto resolution = interaction_service_.ResolvePlane(db_path_, plane_name);
    naim::ControllerStore store(db_path_);
    store.Initialize();
    const auto authenticated = auth_support_.AuthenticatePlaneRequest(
        store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) {
      return build_error(401, "unauthorized", "plane authentication required");
    }
    const auto principal = ResolveInteractionSubjectPrincipal(
        store, authenticated, plane_name, body.at("subject_id").get<std::string>());
    if (!principal.has_value()) {
      return build_error(403, "subject_scope_forbidden",
                         "subject:access scope is required");
    }
    return build_json_response_(
        200, json{{"status", "bound"}, {"subject_handle", principal->owner_kind},
                  {"sync_identity", naim::knowledge::ClientSyncAccessCodec{}.SyncIdentity(
                       {plane_name, principal->owner_kind, {}, false, false, false})},
                  {"plane_name", plane_name}, {"request_id", request_id}},
        request_contract_support_.BuildInteractionResponseHeaders(request_id));
  } catch (const std::exception&) {
    return build_error(500, "subject_bind_unavailable", "subject binding unavailable");
  }
}

// The routes of client program executors: packages and ctx operations of
// device calls, and skill runs without a model turn.
HttpResponse PlaneInteractionHttpService::HandleSkillCall(const RoutedRequest &routed) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const auto respond_error = [&](int status_code, const std::string &code,
                                 const std::string &message) {
    return build_json_response_(status_code, json{{"error", code}, {"message", message}},
                                     {});
  };
  try {
    naim::ControllerStore store(db_path_);
    store.Initialize();
    if (!store.LoadPlane(plane_name).has_value()) {
      return respond_error(404, "plane_not_found", "plane '" + plane_name + "' not found");
    }
    const auto authenticated =
        auth_support_.AuthenticatePlaneRequest(
            store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) {
      return respond_error(401, "unauthorized", RouteAccess::kPlaneCredentialMessage);
    }
    const auto principal = ResolveInteractionRequestPrincipal(
        store, authenticated, plane_name, SubjectId(request));
    if (!principal.has_value()) {
      return respond_error(403, "subject_scope_forbidden",
                           "external subject requires a scoped service account");
    }
    const PlaneSkillCallHttpService skill_calls(
        [this](const std::string &plane, const InteractionRequestContext &context,
               std::optional<InteractionValidationError> *error) {
          return PlaneTools::Prepare(interaction_service_.ResolvePlane(db_path_, plane), context,
                                     interaction_service_.MakePlaneToolsBackends(), error);
        });
    if (auto response = skill_calls.Handle(routed, principal->owner_kind,
                                           principal->owner_user_id)) {
      return *response;
    }
    return respond_error(404, "not_found", "unknown route");
  } catch (const std::exception &error) {
    // The cause goes to the log, not to the caller.
    std::cerr << "[naim-controller] skill call route: " << error.what() << "\n";
    return respond_error(500, "internal_error", "the skill call route failed");
  }
}

// Background skill creation jobs: the owner reads and cancels its jobs; an
// administrator reads and cancels all jobs of the plane. An access key acts only
// for its owner.
HttpResponse PlaneInteractionHttpService::HandleJobs(
    const RoutedRequest &routed, bool cancel) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto respond = [&](int status_code, const json &payload) {
    return build_json_response_(
        status_code, payload,
        request_contract_support_.BuildInteractionResponseHeaders(request_id));
  };
  const auto build_error = [&](int status_code, const std::string &code,
                               const std::string &message) {
    return respond(status_code, interaction_responder_.BuildStandaloneErrorPayload(
                                    request_id, code, message, false, plane_name));
  };
  const auto job_argument = routed.arguments().find("job_id");
  const std::string job_id =
      job_argument != routed.arguments().end() ? job_argument->second : std::string();
  if (request.method != (cancel ? "POST" : "GET")) {
    return build_error(405, "method_not_allowed",
                       cancel ? "job cancel accepts POST only" : "jobs accept GET only");
  }
  try {
    naim::ControllerStore store(db_path_);
    store.Initialize();
    if (!store.LoadPlane(plane_name).has_value()) {
      return build_error(404, "plane_not_found", "plane '" + plane_name + "' not found");
    }
    const auto authenticated =
        auth_support_.AuthenticatePlaneRequest(
            store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) {
      return build_error(401, "unauthorized", RouteAccess::kPlaneCredentialMessage);
    }
    const bool administrator = authenticated->second.session_kind != "service" &&
                               authenticated->second.session_kind != "mcp" &&
                               authenticated->first.role == "admin";
    const auto principal = ResolveInteractionRequestPrincipal(
        store, authenticated, plane_name, SubjectId(request));
    if (!principal.has_value()) {
      return build_error(403, "subject_scope_forbidden",
                         "external subject requires a scoped service account");
    }
    // Anonymous callers share one owner and have no jobs.
    if (!administrator && principal->owner_kind == "anonymous") {
      return build_error(403, "owner_required", "skill creation jobs need an owner");
    }
    const auto owns = [&](const naim::SkillAuthoringJobRecord &job) {
      return job.owner_kind == principal->owner_kind &&
             job.owner_user_id == principal->owner_user_id;
    };
    if (job_id.empty()) {
      int limit = 20;
      if (const auto value = request.query_params.find("limit");
          value != request.query_params.end()) {
        limit = std::atoi(value->second.c_str());
        if (limit < 1 || limit > 100) {
          return build_error(400, "invalid_limit", "limit must be 1 to 100");
        }
      }
      json jobs = json::array();
      for (const auto &job : store.LoadSkillAuthoringJobs(
               plane_name,
               administrator ? std::nullopt : std::optional<std::string>(principal->owner_kind),
               principal->owner_user_id, limit)) {
        jobs.push_back(SkillAuthoringJobJson(job));
      }
      return respond(200, json{{"request_id", request_id}, {"plane", plane_name},
                               {"jobs", std::move(jobs)}});
    }
    const auto job = store.LoadSkillAuthoringJob(job_id);
    if (!job.has_value() || job->plane_name != plane_name ||
        (!administrator && !owns(*job))) {
      return build_error(404, "job_not_found", "skill creation job was not found");
    }
    if (cancel) {
      if (!CancelSkillAuthoringJob(store, job_id)) {
        return build_error(409, "job_finished", "the job has already finished");
      }
    }
    const auto current = store.LoadSkillAuthoringJob(job_id);
    if (!current.has_value()) {
      return build_error(404, "job_not_found", "skill creation job was not found");
    }
    auto payload = SkillAuthoringJobJson(*current);
    payload["request_id"] = request_id;
    return respond(200, payload);
  } catch (const std::exception &error) {
    return build_error(500, "internal_error", error.what());
  }
}

HttpResponse PlaneInteractionHttpService::ListSessions(const RoutedRequest &routed) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto build_standalone_error = [&](int status_code, const std::string &code,
                                          const std::string &message, bool retryable) {
    return StandaloneError(request_id, plane_name, status_code, code, message, retryable);
  };
  if (request.method != "GET") {
    return build_standalone_error(
        405, "method_not_allowed",
        "interaction sessions endpoint accepts GET only", false);
  }
  try {
    const PlaneInteractionResolution resolution =
        interaction_service_.ResolvePlane(db_path_, plane_name);
    naim::ControllerStore store(db_path_);
    store.Initialize();
    const auto authenticated = auth_support_.AuthenticatePlaneRequest(
        store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) {
      return build_standalone_error(401, "unauthorized",
                                    "authenticated user session is required",
                                    false);
    }
    const auto principal = ResolveInteractionRequestPrincipal(
        store, authenticated, plane_name, SubjectId(request));
    if (!principal.has_value() ||
        principal->owner_kind.rfind("service_account:", 0) == 0) {
      return build_standalone_error(403, "conversation_owner_required",
                                    "conversation history requires an individual owner", false);
    }
    const json payload =
        InteractionConversationService().BuildSessionsListPayload(
            db_path_, plane_name, *principal);
    json response = payload;
    response["request_id"] = request_id;
    response["naim"] =
        request_contract_support_.BuildInteractionContractMetadata(resolution,
                                                                  request_id);
    return build_json_response_(
        200, response,
        request_contract_support_.BuildInteractionResponseHeaders(request_id));
  } catch (const ControllerTransportError &error) {
    return build_standalone_error(503, "plane_transport_unavailable",
                                  error.what(), true);
  } catch (const std::exception &error) {
    return build_standalone_error(404, "plane_not_found", error.what(),
                                  false);
  }
}

HttpResponse PlaneInteractionHttpService::HandleSession(
    const RoutedRequest &routed, bool searching) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto build_standalone_error = [&](int status_code, const std::string &code,
                                          const std::string &message, bool retryable) {
    return StandaloneError(request_id, plane_name, status_code, code, message, retryable);
  };
  const std::string session_id = searching ? std::string() : routed.Argument("session_id");
  if (request.method != "GET" && request.method != "DELETE") {
    return build_standalone_error(
        405, "method_not_allowed",
        "interaction session endpoint accepts GET and DELETE only", false);
  }
  try {
    const PlaneInteractionResolution resolution =
        interaction_service_.ResolvePlane(db_path_, plane_name);
    naim::ControllerStore store(db_path_);
    store.Initialize();
    const auto authenticated = auth_support_.AuthenticatePlaneRequest(
        store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) {
      return build_standalone_error(401, "unauthorized",
                                    "authenticated user session is required",
                                    false);
    }
    InteractionConversationService conversation_service;
    const auto principal = ResolveInteractionRequestPrincipal(
        store, authenticated, plane_name, SubjectId(request));
    if (!principal.has_value() ||
        principal->owner_kind.rfind("service_account:", 0) == 0) {
      return build_standalone_error(403, "conversation_owner_required",
                                    "conversation history requires an individual owner", false);
    }
    if (searching) {
      if (request.method != "GET") {
        return build_standalone_error(405, "method_not_allowed",
                                      "conversation search accepts GET only", false);
      }
      const auto query_it = request.query_params.find("q");
      const std::string query = query_it == request.query_params.end()
                                    ? std::string{} : query_it->second;
      if (query.empty() || query.size() > 256) {
        return build_standalone_error(400, "invalid_query",
                                      "search query must contain 1 to 256 characters", false);
      }
      const auto payload = conversation_service.SearchMessagesPayload(
          db_path_, plane_name, *principal, query, 20);
      json response = payload;
      response["request_id"] = request_id;
      return build_json_response_(
          200, response,
          request_contract_support_.BuildInteractionResponseHeaders(request_id));
    }
    if (request.method == "DELETE") {
      if (!conversation_service.DeleteSession(
              db_path_, plane_name, *principal, session_id)) {
        return build_standalone_error(404, "session_not_found",
                                      "conversation session was not found",
                                      false);
      }
      return build_json_response_(
          200,
          json{
              {"request_id", request_id},
              {"plane_name", plane_name},
              {"session_id", session_id},
              {"status", "deleted"},
              {"naim",
               request_contract_support_.BuildInteractionContractMetadata(
                   resolution, request_id)},
          },
          request_contract_support_.BuildInteractionResponseHeaders(
              request_id));
    }
    const auto payload = conversation_service.BuildSessionDetailPayload(
        db_path_, plane_name, *principal, session_id);
    if (!payload.has_value()) {
      return build_standalone_error(404, "session_not_found",
                                    "conversation session was not found",
                                    false);
    }
    json response = *payload;
    response["request_id"] = request_id;
    response["naim"] =
        request_contract_support_.BuildInteractionContractMetadata(
            resolution, request_id, session_id);
    return build_json_response_(
        200, response,
        request_contract_support_.BuildInteractionResponseHeaders(request_id));
  } catch (const ControllerTransportError &error) {
    return build_standalone_error(503, "plane_transport_unavailable",
                                  error.what(), true);
  } catch (const std::exception &error) {
    return build_standalone_error(404, "plane_not_found", error.what(),
                                  false);
  }
}

HttpResponse PlaneInteractionHttpService::Complete(
    const RoutedRequest &routed, bool prepare_only) const {
  const HttpRequest &request = routed.http();
  const std::string &plane_name = routed.Argument("id");
  const std::string request_id = request_identity_support_.GenerateRequestId();
  const auto build_standalone_error = [&](int status_code, const std::string &code,
                                          const std::string &message, bool retryable) {
    return StandaloneError(request_id, plane_name, status_code, code, message, retryable);
  };
  if (request.method != "POST") {
    return build_standalone_error(
        405, "method_not_allowed",
        "interaction chat completions endpoint accepts POST only", false);
  }
  try {
    naim::ControllerStore store(db_path_);
    store.Initialize();
    const auto authenticated =
        auth_support_.AuthenticatePlaneRequest(
            store, AuthRequestCredentials::From(request), plane_name);
    if (!authenticated.has_value()) {
      return build_standalone_error(401, "unauthorized",
                                    RouteAccess::kPlaneCredentialMessage, false);
    }
    PlaneInteractionResolution resolution =
        interaction_service_.ResolvePlane(db_path_, plane_name);
    // A multi-model plane serves the request with the model of the
    // requested profile, or with the model that the request names.
    const auto member_plane = naim::ResolveModelMemberPlane(
        resolution.desired_state, json::parse(request.body, nullptr, false));
    if (!member_plane.empty()) {
      resolution = interaction_service_.ResolvePlane(db_path_, member_plane);
    }
    const auto build_plane_error =
        [&](int status_code, const std::string &code,
            const std::string &message, bool retryable,
            const json &details = json::object()) {
          return build_json_response_(
              status_code,
              interaction_responder_.BuildPlaneErrorPayload(
                  resolution, request_id, code, message, retryable, details),
              request_contract_support_.BuildInteractionResponseHeaders(
                  request_id));
        };
    if (!resolution.status_payload.value("interaction_enabled", false)) {
      return build_plane_error(
          409, "interaction_disabled",
          "interaction is available only for plane_mode=llm", false);
    }
    if (resolution.NoReadyReplicas()) {
      return build_plane_error(503, "no_ready_replicas",
                               "no inference replicas are ready", true);
    }
    if (!resolution.CanServe()) {
      return build_plane_error(409, "plane_not_ready",
                               "plane interaction target is not ready", true);
    }
    const InteractionRequestValidator validator;
    InteractionRequestContext request_context;
    request_context.request_id = request_id;
    if (const auto validation_error = validator.ValidateAndNormalizeRequest(
            resolution, validator.ParsePayload(request.body),
            &request_context)) {
      return build_plane_error(
          validation_error->code == "model_mismatch" ? 409 : 400,
          validation_error->code, validation_error->message,
          validation_error->retryable, validation_error->details);
    }
    if (const auto error = naim::controller::SelectInteractionProfile(
            resolution, request_context.payload))
      return build_plane_error(400, error->code, error->message, false);
    const auto managed_inference = request.headers.find("x-naim-managed-inference");
    if (managed_inference != request.headers.end()) {
      if (managed_inference->second != "required" ||
          !ManagedInferencePolicy{}.IsRuntimeReady(resolution) ||
          !ProvidedContextPolicy{}.IsProvidedOnly(request_context.payload))
        return build_plane_error(409, "managed_inference_configuration_required",
            "Managed inference requires a direct cancellable runtime, protected provided "
            "context, one vLLM or llama.cpp replica and disabled or user-isolated "
            "prefix caching", false);
      request_context.managed_inference = true;
    }
    // Only managed operations allows the plane skills: it checked the
    // binding and the policy of the caller before the request.
    if (request_context.payload.contains("plane_skills")) {
      if (!request_context.managed_inference)
        return build_plane_error(400, "plane_skills_require_managed_inference",
                                 "plane_skills is accepted only in managed inference", false);
      try {
        ProvidedContextPolicy{}.Validate(request_context.payload);
      } catch (const std::invalid_argument &error) {
        return build_plane_error(400, "invalid_context_mode", error.what(), false);
      }
      request_context.managed_plane_skills =
          request_context.payload.at("plane_skills").get<bool>();
      request_context.payload.erase("plane_skills");
    }
    const auto principal = ResolveInteractionRequestPrincipal(
        store, authenticated, plane_name, SubjectId(request));
    if (!principal.has_value()) {
      return build_plane_error(403, "subject_scope_forbidden",
                               "external subject requires a scoped service account", false);
    }
    if (prepare_only) {
      if (!ProvidedContextPolicy{}.IsProvidedOnly(request_context.payload) ||
          request_context.payload.value("stream", false) ||
          request_context.payload.contains("stream_options"))
        return build_plane_error(
            400, "provided_preparation_required",
            "Preparation requires nonstreaming provided context", false);
      resolution.request_kv_scope = BuildInteractionKvScope(
          resolution.desired_state, principal->owner_kind, principal->owner_user_id);
      auto prepared = interaction_service_.ProxyJson(
          resolution, request_id, "POST", "/v1/chat/completions/prepare",
          request_context.payload.dump());
      if (prepared.status_code >= 200 && prepared.status_code < 300) {
        std::size_t acknowledgements = 0;
        for (const auto &[name, value] : prepared.headers)
          if (LowercaseCopy(name) == "x-naim-context-mode") {
            if (value != "provided_only")
              return build_plane_error(
                  502, "provided_context_not_confirmed",
                  "Preparation did not confirm provided context", false);
            ++acknowledgements;
          }
        if (acknowledgements != 1)
          return build_plane_error(
              502, "provided_context_not_confirmed",
              "Preparation did not confirm provided context", false);
      }
      return prepared;
    }
    if (const auto validation_error =
            InteractionConversationService().PrepareRequest(
                db_path_, resolution, *principal, &request_context)) {
      return build_plane_error(
          InteractionErrorStatusCode(*validation_error),
          validation_error->code, validation_error->message,
          validation_error->retryable, validation_error->details);
    }
    if (const auto error =
            ConfigureInteractionDispatch(request.headers, request_context))
      return build_plane_error(400, error->code, error->message, false);
    if (const auto validation_error =
            interaction_service_.ResolveRequestContext(resolution,
                                                       &request_context)) {
      return build_plane_error(
          InteractionErrorStatusCode(*validation_error),
          validation_error->code, validation_error->message,
          validation_error->retryable, validation_error->details);
    }
    // A call of a plane-scoped service, managed or not, takes a turn of its
    // role in the office of the plane: the roles get the model in the order
    // of their priority. A plane without an office has no turn.
    std::unique_ptr<PlaneOfficeCallTurn> office_turn;
    try {
      office_turn = PlaneOfficeCallTurn::Take(
          request.headers, request_context.owner_kind, request_id,
          request_context.managed_inference ? "managed" : "interaction",
          std::chrono::milliseconds(request_context.dispatch_timeout_ms),
          [&] { return std::make_unique<PlaneOfficeTransport>(db_path_, plane_name,
                                                              settings_.node_names); });
    } catch (const OfficeTurnError &error) {
      return build_plane_error(error.status(), error.code(), error.what(),
                               error.retryable());
    }
    try {
      naim::controller::InteractionSessionResult result;
      try {
        result =
            interaction_service_.ExecuteSession(resolution, request_context);
        if (office_turn)
          office_turn->Finish(true, "model call done");
      } catch (const InteractionUpstreamHttpError &error) {
        if (office_turn)
          office_turn->Finish(false, error.code());
        throw;
      } catch (const std::exception &error) {
        if (office_turn)
          office_turn->Finish(false, "model call failed");
        throw std::runtime_error(std::string("execute_session: ") +
                                 error.what());
      }
      if (const auto persist_error = [&]() {
            try {
              return InteractionConversationService().PersistResponse(
                  db_path_, resolution, &request_context, result);
            } catch (const std::exception &error) {
              throw std::runtime_error(std::string("persist_response: ") +
                                       error.what());
            }
          }()) {
        return build_plane_error(InteractionErrorStatusCode(*persist_error),
                                 persist_error->code, persist_error->message,
                                 persist_error->retryable,
                                 persist_error->details);
      }
      try {
        return interaction_service_.BuildSessionResponse(
            resolution, request_context, result);
      } catch (const std::exception &error) {
        throw std::runtime_error(std::string("build_session_response: ") +
                                 error.what());
      }
    } catch (const InteractionUpstreamHttpError &error) {
      return build_plane_error(error.status_code(), error.code(),
                               error.user_message(), error.retryable(),
                               error.details());
    } catch (const std::exception &error) {
      const std::string lowered = LowercaseCopy(error.what());
      const bool timeout_like =
          lowered.find("timed out") != std::string::npos ||
          lowered.find("timeout") != std::string::npos;
      return build_plane_error(timeout_like ? 504 : 502,
                               timeout_like ? "upstream_timeout"
                                            : "upstream_invalid_response",
                               error.what(), true);
    }
  } catch (const ControllerTransportError &error) {
    return build_standalone_error(503, "plane_transport_unavailable",
                                  error.what(), true);
  } catch (const std::exception &error) {
    return build_standalone_error(404, "plane_not_found", error.what(),
                                  false);
  }
}

}  // namespace naim::controller
