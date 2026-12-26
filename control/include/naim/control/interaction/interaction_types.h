#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "naim/control/interaction/interaction_dispatch_queue.h"

#include <nlohmann/json.hpp>

#include "naim/control/interaction/interaction_reasoning_trace.h"
#include "naim/http/controller_endpoint_target.h"
#include "naim/http/interaction_streaming_upstream_connection.h"
#include "naim/http/interaction_upstream_http_error.h"
#include "naim/runtime/runtime_status.h"
#include "naim/state/models.h"
#include "naim/state/sqlite_store.h"

namespace naim::controller {

class PlaneTools;

struct PlaneInteractionResolution {
  std::string db_path;
  naim::DesiredState desired_state;
  std::optional<naim::PlaneRecord> plane_record;
  std::optional<naim::HostObservation> observation;
  std::optional<naim::RuntimeStatus> runtime_status;
  std::optional<ControllerEndpointTarget> target;
  nlohmann::json status_payload;
  // Request state set separately from the public payload.
  std::string request_kv_scope;
  std::string request_kv_proof;

  bool CanServe() const {
    return target.has_value() &&
           status_payload.value("available", status_payload.value("ready", false));
  }

  bool NoReadyReplicas() const {
    return runtime_status && runtime_status->replica_health_managed &&
           status_payload.value("reason", "") == "no_ready_replicas";
  }
};

struct InteractionCompletionPolicy {
  std::string response_mode = "normal";
  int max_tokens = 512;
  std::optional<int> target_completion_tokens;
  std::optional<int> thinking_token_budget;
  int max_continuations = 3;
  int max_total_completion_tokens = 1536;
  int max_elapsed_time_ms = 180000;
  bool thinking_enabled = false;
  std::string semantic_goal;
  std::string completion_marker = "[[TASK_COMPLETE]]";
  bool require_completion_marker = false;
};

struct CompletionMarkerFilterState {
  std::string pending;
  bool marker_seen = false;
};

struct InteractionSseFrame {
  std::string event_name = "message";
  std::string data;
};

struct ResolvedInteractionPolicy {
  InteractionCompletionPolicy policy;
  std::string mode = "default";
  bool repository_analysis = false;
  bool long_form = false;
};

struct InteractionRuntimeExecutionRequest {
  naim::DesiredState desired_state;
  nlohmann::json status_payload = nlohmann::json::object();
  nlohmann::json payload = nlohmann::json::object();
  ResolvedInteractionPolicy resolved_policy;
  bool structured_output_json = false;
  bool force_stream = false;
  std::string request_kv_scope;
};

struct InteractionSegmentSummary {
  int index = 0;
  int continuation_index = 0;
  std::string text;
  std::string finish_reason = "stop";
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int total_tokens = 0;
  int latency_ms = 0;
  int prompt_build_ms = 0;
  int upstream_request_ms = 0;
  int response_parse_ms = 0;
  int stream_read_ms = 0;
  nlohmann::json model_metrics = nullptr;
  int stream_first_delta_ms = 0;
  bool marker_seen = false;
  int dispatch_queue_wait_ms = 0;
  // The reasoning of an auto request passed the standard budget.
  bool reasoning_raised = false;
};

struct StreamedInteractionSegmentResult {
  InteractionSegmentSummary summary;
  std::string model;
  std::string cleaned_text;
  nlohmann::json assistant_message = nlohmann::json::object();
  bool context_compression_enabled = false;
  std::string context_compression_status = "none";
  int dialog_estimate_before = 0;
  int dialog_estimate_after = 0;
  double context_compression_ratio = 1.0;
  nlohmann::json webgateway_summary = nlohmann::json::object();
  nlohmann::json webgateway_policy = nlohmann::json::object();
  // Kept only for a requested trace; assistant_message never carries it.
  InteractionReasoningTrace reasoning;
};

struct InteractionSessionResult {
  nlohmann::json public_response = nlohmann::json::object();
  std::string session_id;
  std::string model;
  std::string content;
  nlohmann::json assistant_message = nlohmann::json::object();
  std::vector<InteractionSegmentSummary> segments;
  int total_prompt_tokens = 0;
  int total_completion_tokens = 0;
  int total_tokens = 0;
  int total_latency_ms = 0;
  int continuation_count = 0;
  std::string completion_status = "in_progress";
  std::string stop_reason;
  std::string final_finish_reason = "stop";
  bool marker_seen = false;
  bool context_compression_enabled = false;
  std::string context_compression_status = "none";
  int dialog_estimate_before = 0;
  int dialog_estimate_after = 0;
  double context_compression_ratio = 1.0;
  nlohmann::json webgateway_summary = nlohmann::json::object();
  nlohmann::json webgateway_policy = nlohmann::json::object();
  nlohmann::json effective_completion_policy = nullptr;
  // Kept only for a requested trace; assistant_message never carries it.
  InteractionReasoningTrace reasoning;
  // Only for an unfinished response (the client must answer tool calls): the
  // hidden rounds of the request and the assistant message of those calls.
  // The client adds them to its history, then its tool results.
  nlohmann::json continuation_messages = nlohmann::json::array();
  // The notices of the background skill creation jobs of the session that
  // finished before this request (naim.skill_authoring).
  nlohmann::json skill_authoring = nlohmann::json::array();
  // The receipts of the program skill runs of the plane rounds, each with its
  // outcome (naim.skill_calls). A managed caller checks them against its pins.
  nlohmann::json skill_calls = nlohmann::json::array();
};

// naim_ctx.executor: the program skill executor of the client. The
// controller sends a program call to the client (naim_skill_exec) only when
// the runtime and the library set match the version and the chain fits.
struct NaimCtxExecutor {
  std::string runtime;
  std::string libs;
  // appcontainer, bubblewrap or seatbelt.
  std::string sandbox;
  std::int64_t max_package_bytes = 0;
};

struct InteractionRequestContext {
  std::string request_id;
  int skills_resolve_ms = 0;
  nlohmann::json original_payload = nlohmann::json::object();
  nlohmann::json payload = nlohmann::json::object();
  nlohmann::json client_messages = nlohmann::json::array();
  nlohmann::json delta_messages = nlohmann::json::array();
  bool structured_output_json = false;
  std::string normalized_model;
  std::optional<std::string> requested_session_id;
  std::string conversation_session_id;
  // conversation_key of a request that keeps no history: the client names
  // its conversation, so that only this conversation gets the notices of
  // its background skill jobs.
  std::string conversation_key;
  std::string owner_kind = "anonymous";
  std::optional<int> owner_user_id;
  std::string auth_session_kind;
  int expected_session_version = 0;
  nlohmann::json session_context_state = nlohmann::json::object();
  bool session_restored_from_archive = false;
  bool persist_conversation = true;
  InteractionRequestClass dispatch_class = InteractionRequestClass::Background;
  int dispatch_timeout_ms = 90000;
  // naim_ctx.capabilities: the context operations that the client does.
  std::vector<std::string> naim_ctx_capabilities;
  // naim_ctx.executor, or empty when the client has no program executor.
  std::optional<NaimCtxExecutor> naim_ctx_executor;
  // The plane tools of this request, or null.
  std::shared_ptr<const PlaneTools> plane_tools;
  // The notices of finished background skill creation jobs of the owner and
  // the session; the request reports them once.
  nlohmann::json skill_authoring_notices = nlohmann::json::array();
  // A managed-inference request (x-naim-managed-inference: required). It gets
  // plane tools only when its caller allowed them (plane_skills: true): the
  // skill index of the plane, skill_read, skill_run and the background skill
  // creation, but no skill creation inside the turn.
  bool managed_inference = false;
  bool managed_plane_skills = false;
  // The plane that runs the model of this request: the member plane for a
  // model of a multi-model plane. Empty: the plane of the plane tools.
  std::string model_plane;
};

inline constexpr const char* kInteractionSessionContextStatePayloadKey =
    "_naim_session_context_state";

struct InteractionValidationError {
  std::string code;
  std::string message;
  bool retryable = false;
  nlohmann::json details = nlohmann::json::object();
};

struct InteractionJsonResponseSpec {
  int status_code = 200;
  nlohmann::json payload = nlohmann::json::object();
};

struct InteractionUpstreamResponse {
  int status_code = 0;
  std::string body;
  std::map<std::string, std::string> headers;
};

struct InteractionProxyResult {
  bool passthrough_upstream = false;
  std::optional<InteractionJsonResponseSpec> json_response;
  InteractionUpstreamResponse upstream;
};

struct InteractionStreamSetup {
  std::string plane_name;
  PlaneInteractionResolution resolution;
  InteractionRequestContext request_context;
  ResolvedInteractionPolicy resolved_policy;
};

struct InteractionStreamResolutionResult {
  std::optional<InteractionJsonResponseSpec> error_response;
  std::optional<InteractionStreamSetup> setup;
};

}  // namespace naim::controller
