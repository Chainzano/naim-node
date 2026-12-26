#include "naim/control/interaction/interaction_service.h"
#include "naim/control/interaction/interaction_kv_scope.h"
#include "naim/control/interaction/interaction_runtime_support_service.h"
#include "naim/control/telemetry/telemetry_live_store.h"
#include "naim/runtime/infer_runtime_config.h"
#include "naim/control/interaction/interaction_model_metrics.h"
#include "naim/control/interaction/provided_context_policy.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <thread>

#include <nlohmann/json-schema.hpp>

#include "naim/control/browsing/plane_browsing_service.h"
#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_model_identity_builder.h"
#include "naim/control/interaction/interaction_reasoning_trace.h"
#include "naim/control/interaction/interaction_replica_group_summary_builder.h"
#include "naim/control/interaction/interaction_request_contract_support.h"
#include "naim/control/interaction/interaction_request_identity_support.h"
#include "naim/control/interaction/interaction_response_features.h"
#include "naim/control/interaction/interaction_runtime_support_service.h"
#include "naim/control/interaction/interaction_runtime_text_support.h"
#include "naim/control/interaction/interaction_text_post_processor.h"
#include "naim/control/interaction/interaction_upstream_event_parser.h"
#include "naim/control/skills/plane_skills_service.h"
#include "naim/control/skills/plane_tools_service.h"
#include "naim/runtime/model_adapter.h"
#include "naim/runtime/runtime_status.h"
#include "naim/state/desired_state_v2_model_members.h"
#include "naim/state/worker_group_topology.h"

namespace naim::controller {

namespace {

bool IsValidToolFunctionName(const std::string& name) {
  return !name.empty() && name.size() <= 64 &&
         std::all_of(
             name.begin(),
             name.end(),
             [](unsigned char character) {
               return std::isalnum(character) != 0 || character == '_' ||
                      character == '-';
             });
}

std::optional<std::string> FindHeaderValue(
    const std::map<std::string, std::string>& headers,
    const std::string& key) {
  const auto it = headers.find(key);
  if (it == headers.end() || it->second.empty()) {
    return std::nullopt;
  }
  return it->second;
}

bool ParseBoolHeader(
    const std::map<std::string, std::string>& headers,
    const std::string& key,
    bool fallback) {
  if (const auto value = FindHeaderValue(headers, key); value.has_value()) {
    return *value == "true" || *value == "1";
  }
  return fallback;
}

std::string StructuredOutputBackend(
    const PlaneInteractionResolution& resolution,
    const InteractionRequestContext& request_context) {
  if (!request_context.structured_output_json) {
    return "none";
  }
  const auto& payload = request_context.original_payload;
  const bool json_schema =
      payload.is_object() && payload.contains("response_format") &&
      payload.at("response_format").is_object() &&
      payload.at("response_format").value("type", std::string{}) == "json_schema";
  if (json_schema && resolution.desired_state.inference.runtime_engine == "vllm") {
    return "vllm_native_json_schema";
  }
  return json_schema ? "openai_json_schema" : "openai_json_object";
}

std::string StructuredOutputSchemaName(const InteractionRequestContext& request_context) {
  const auto& payload = request_context.original_payload;
  if (!payload.is_object() || !payload.contains("response_format") ||
      !payload.at("response_format").is_object()) {
    return {};
  }
  const auto& format = payload.at("response_format");
  if (!format.contains("json_schema") || !format.at("json_schema").is_object()) {
    return {};
  }
  return format.at("json_schema").value("name", std::string{});
}

std::uint64_t LogStructuredOutputFailure(
    const std::string& code,
    const PlaneInteractionResolution& resolution,
    const InteractionRequestContext& request_context,
    const InteractionSessionResult& result,
    const std::string& excerpt) {
  static std::mutex counters_mutex;
  static std::map<std::string, std::uint64_t> counters;
  std::uint64_t failure_count{};
  {
    std::lock_guard lock(counters_mutex);
    failure_count = ++counters[resolution.desired_state.plane_name + ":" + code];
  }
  std::cerr << "structured_output_failure"
            << " code=" << code
            << " plane=" << resolution.desired_state.plane_name
            << " request_id=" << request_context.request_id
            << " session_id=" << result.session_id
            << " backend=" << StructuredOutputBackend(resolution, request_context)
            << " schema=" << StructuredOutputSchemaName(request_context)
            << " completion_status=" << result.completion_status
            << " stop_reason=" << result.stop_reason
            << " plane_failure_count=" << failure_count
            << " content_excerpt=" << nlohmann::json(excerpt).dump() << '\n';
  return failure_count;
}

bool IsLoopbackRuntimeHost(const std::string& host) {
  return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

int ParseIntHeader(
    const std::map<std::string, std::string>& headers,
    const std::string& key,
    int fallback) {
  if (const auto value = FindHeaderValue(headers, key); value.has_value()) {
    try {
      return std::stoi(*value);
    } catch (const std::exception&) {
    }
  }
  return fallback;
}

double ParseDoubleHeader(
    const std::map<std::string, std::string>& headers,
    const std::string& key,
    double fallback) {
  if (const auto value = FindHeaderValue(headers, key); value.has_value()) {
    try {
      return std::stod(*value);
    } catch (const std::exception&) {
    }
  }
  return fallback;
}

bool IntermediateOutputEnabled(
    const PlaneInteractionResolution& resolution) {
  return resolution.desired_state.interaction.has_value() &&
         resolution.desired_state.interaction->intermediate_output_enabled;
}

nlohmann::json BuildTraceStep(
    const std::string& request_id,
    const std::string& session_id,
    const std::string& stage,
    const std::string& status,
    const std::string& summary,
    const nlohmann::json& details,
    const std::chrono::steady_clock::time_point& started_at) {
  auto payload = nlohmann::json{
      {"request_id", request_id},
      {"stage", stage},
      {"status", status},
      {"summary", summary},
      {"elapsed_ms",
       static_cast<int>(
           std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - started_at)
               .count())},
  };
  if (!session_id.empty()) {
    payload["session_id"] = session_id;
  }
  if (!details.is_null()) {
    payload["details"] = details;
  }
  return payload;
}

naim::controller::InteractionSegmentSummary EffectiveSegmentUsage(
    const naim::controller::InteractionSessionResult& result) {
  if (!result.segments.empty()) {
    return result.segments.back();
  }
  naim::controller::InteractionSegmentSummary summary;
  summary.prompt_tokens = result.total_prompt_tokens;
  summary.completion_tokens = result.total_completion_tokens;
  summary.total_tokens = result.total_tokens;
  return summary;
}

std::string NormalizeContinuationText(const std::string& value) {
  std::string normalized;
  normalized.reserve(value.size());
  bool previous_space = false;
  for (unsigned char ch : value) {
    if (std::isspace(ch) != 0) {
      if (!previous_space) {
        normalized.push_back(' ');
      }
      previous_space = true;
      continue;
    }
    normalized.push_back(static_cast<char>(std::tolower(ch)));
    previous_space = false;
  }
  while (!normalized.empty() && normalized.front() == ' ') {
    normalized.erase(normalized.begin());
  }
  while (!normalized.empty() && normalized.back() == ' ') {
    normalized.pop_back();
  }
  return normalized;
}

bool IsDuplicateContinuationSegment(
    const std::vector<naim::controller::InteractionSegmentSummary>& segments,
    const std::string& candidate_text) {
  if (segments.empty()) {
    return false;
  }
  const std::string candidate = NormalizeContinuationText(candidate_text);
  if (candidate.empty()) {
    return false;
  }
  const std::string previous =
      NormalizeContinuationText(segments.back().text);
  return !previous.empty() && previous == candidate;
}
// The tool rounds of a managed turn have no response schema. True when their
// final answer already has the requested format. A schema that the validator
// cannot use gives false: the constrained round is then the safe result.
bool MatchesManagedResponseFormat(
    const nlohmann::json& payload,
    const std::string& text) {
  const nlohmann::json value = nlohmann::json::parse(text, nullptr, false);
  if (!value.is_object()) {
    return false;
  }
  const auto format = payload.find("response_format");
  if (format == payload.end() || !format->is_object() ||
      format->value("type", nlohmann::json{}) != "json_schema") {
    return true;
  }
  try {
    nlohmann::json_schema::json_validator validator;
    validator.set_root_schema(format->at("json_schema").at("schema"));
    validator.validate(value);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}
// The plane tool rounds of one default protocol session.
struct PlaneSession {
  std::optional<PlaneToolsLoop> loop;
  // The running payload: the request messages and the hidden rounds.
  nlohmann::json base_payload;
  // The last model call was a plane round.
  bool after_round = false;
  // The continuation ends with the calls that the client answers.
  bool closed = false;
  // A stream keeps the text that it sent in plane rounds in the answer.
  bool keep_text = false;
  // The size of the answer text at the end of the last plane round. A text
  // continuation repeats only the text after it.
  std::size_t round_text = 0;
  // A managed request: its plane rounds do not use the completion token
  // budget of the answer; each call has its own max_tokens.
  bool managed = false;
  // A background skill creation job: the same, with the job time limit.
  bool background = false;
};

PlaneSession StartPlaneSession(const InteractionRequestContext& context,
                               PlaneToolsProgressFn progress, bool keep_text) {
  PlaneSession plane;
  plane.base_payload = context.payload;
  plane.keep_text = keep_text;
  plane.managed = context.managed_inference;
  plane.background = context.plane_tools && context.plane_tools->background();
  if (context.plane_tools) {
    plane.loop.emplace(context.plane_tools, std::move(progress));
  }
  return plane;
}

// A background skill creation job: each model call can write a whole
// package (skills.programs.model_authoring.max_call_tokens, within the
// segment of a named profile), and the job time limit bounds the job.
void ApplySkillAuthoringJobBudget(const naim::DesiredState& state, const SkillAuthoring& authoring,
                                  InteractionCompletionPolicy* policy) {
  int call_tokens = state.skills ? state.skills->model_authoring_max_call_tokens
                                 : naim::SkillsSettings{}.model_authoring_max_call_tokens;
  if (state.interaction && state.interaction->max_prompt_tokens > 0 &&
      state.interaction->completion_policy) {
    call_tokens = std::min(call_tokens, state.interaction->completion_policy->max_tokens);
  }
  policy->max_tokens = call_tokens;
  policy->max_total_completion_tokens =
      std::max(policy->max_total_completion_tokens, policy->max_tokens);
  if (authoring.deadline) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          *authoring.deadline - std::chrono::steady_clock::now())
                          .count();
    policy->max_elapsed_time_ms = static_cast<int>(std::max<long long>(1000, left));
  }
}

void ReturnToClient(InteractionSessionResult* result, const nlohmann::json& message) {
  result->assistant_message = message;
  result->completion_status = "completed";
  result->stop_reason = "tool_calls";
  result->final_finish_reason = "tool_calls";
}

// Resumes the suspended calls. Returns true when the client must answer
// before the model runs.
bool BeginPlaneSession(PlaneSession* plane, InteractionSessionResult* result) {
  if (!plane->loop) return false;
  const auto client = plane->loop->Begin(&plane->base_payload);
  if (!client) return false;
  ReturnToClient(result, *client);
  result->continuation_messages.push_back(*client);
  plane->closed = true;
  return true;
}

// Plane rounds do not use the text continuation budget.
int PlaneRounds(const PlaneSession& plane) {
  return plane.loop ? plane.loop->rounds() : 0;
}

void ApplyPlaneTools(const PlaneSession& plane, nlohmann::json* payload) {
  if (!plane.loop) return;
  auto tools = payload->value("tools", nlohmann::json::array());
  plane.loop->ApplyTools(&tools);
  if (tools.empty()) {
    payload->erase("tools");
  } else {
    (*payload)["tools"] = std::move(tools);
  }
}

// Keeps the receipt of each program skill run in the tool results of a round.
void AddSkillCalls(const nlohmann::json& results, InteractionSessionResult* result) {
  for (const auto& message : results) {
    if (!message.is_object() || !message.contains("content") ||
        !message.at("content").is_string()) {
      continue;
    }
    const auto content =
        nlohmann::json::parse(message.at("content").get<std::string>(), nullptr, false);
    if (!content.is_object() || !content.contains("receipt") ||
        !content.at("receipt").is_object()) {
      continue;
    }
    auto call = content.at("receipt");
    call["outcome"] = content.contains("error") ? "failed" : "completed";
    if (content.contains("error")) call["error"] = content.at("error");
    result->skill_calls.push_back(std::move(call));
  }
}

// Handles a model message with tool calls. Returns true when the session
// calls the model again with the running payload.
bool RunPlaneRound(PlaneSession* plane, const InteractionCompletionPolicy& policy,
                   InteractionSessionResult* result) {
  if (!plane->loop) return false;
  auto round = plane->loop->Execute(result->assistant_message);
  auto& continuation = result->continuation_messages;
  AddSkillCalls(round.results, result);
  switch (round.step) {
    case PlaneToolsLoop::Step::kNone:
      return false;
    case PlaneToolsLoop::Step::kClient:
      continuation.push_back(round.client_view);
      for (auto& message : round.results) continuation.push_back(std::move(message));
      ReturnToClient(result, round.client_message);
      plane->closed = true;
      return false;
    case PlaneToolsLoop::Step::kLimit:
      result->assistant_message = {{"role", "assistant"}, {"content", result->content}};
      result->completion_status = "incomplete_due_to_limits";
      result->stop_reason = "plane_round_limit";
      result->final_finish_reason = "stop";
      return false;
    case PlaneToolsLoop::Step::kContinue:
      break;
  }
  auto& messages = plane->base_payload["messages"];
  continuation.push_back(round.assistant);
  messages.push_back(round.assistant);
  for (const auto& message : round.results) {
    continuation.push_back(message);
    messages.push_back(message);
  }
  if (!plane->keep_text) result->content.clear();
  plane->round_text = result->content.size();
  plane->after_round = true;
  // The plane calls never reach the client as the answer.
  result->assistant_message = nlohmann::json::object();
  // Token and time budgets are shared with the plane rounds.
  const bool tokens = !plane->managed && !plane->background &&
                      result->total_completion_tokens >= policy.max_total_completion_tokens;
  if (tokens || result->total_latency_ms >= policy.max_elapsed_time_ms) {
    result->assistant_message = {{"role", "assistant"}, {"content", result->content}};
    result->completion_status = "incomplete_due_to_limits";
    result->stop_reason =
        tokens ? "max_total_completion_tokens_reached" : "max_elapsed_time_ms_reached";
    result->final_finish_reason = "length";
    return false;
  }
  return true;
}

// Only an unfinished response (the client must answer tool calls) returns
// the hidden rounds. They end with the assistant message of those calls.
void ClosePlaneSession(const PlaneSession& plane, InteractionSessionResult* result) {
  if (result->final_finish_reason != "tool_calls") {
    result->continuation_messages = nlohmann::json::array();
    // The streamed text of the plane rounds stays in the answer.
    if (plane.keep_text && PlaneRounds(plane) > 0 && result->assistant_message.is_object() &&
        !result->assistant_message.empty() && !result->assistant_message.contains("tool_calls")) {
      result->assistant_message["content"] = result->content;
    }
    return;
  }
  if (result->continuation_messages.empty() || plane.closed) return;
  result->continuation_messages.push_back(result->assistant_message);
}

// The plane fields of naim: the hidden rounds of an unfinished response, the
// notices of finished background skill creation jobs and the receipts of the
// program skill runs.
void AddContinuationMessages(nlohmann::json* naim, const InteractionSessionResult& result) {
  if (!result.continuation_messages.empty()) {
    (*naim)["continuation_messages"] = result.continuation_messages;
  }
  if (!result.skill_authoring.empty()) {
    (*naim)["skill_authoring"] = result.skill_authoring;
  }
  if (!result.skill_calls.empty()) {
    (*naim)["skill_calls"] = result.skill_calls;
  }
}

nlohmann::json ContractMetadata(const PlaneInteractionResolution& resolution,
                                const std::string& request_id,
                                const InteractionSessionResult& session) {
  auto naim = InteractionRequestContractSupport{}.BuildInteractionContractMetadata(
      resolution, request_id, session.session_id,
      static_cast<int>(session.segments.size()), session.continuation_count);
  AddContinuationMessages(&naim, session);
  return naim;
}

naim::RuntimeStatus RuntimeFromDesiredState(
    const naim::DesiredState& desired_state,
    const std::optional<std::string>& infer_instance_name) {
  naim::RuntimeStatus runtime;
  runtime.plane_name = desired_state.plane_name;
  runtime.control_root = desired_state.control_root;
  runtime.primary_infer_node = desired_state.inference.primary_infer_node;
  runtime.runtime_backend = desired_state.inference.runtime_engine;
  if (infer_instance_name) {
    runtime.instance_name = *infer_instance_name;
    runtime.instance_role = "infer";
    runtime.node_name = desired_state.inference.primary_infer_node;
  }
  if (desired_state.bootstrap_model.has_value()) {
    runtime.active_model_id = desired_state.bootstrap_model->model_id;
    runtime.active_served_model_name =
        desired_state.bootstrap_model->served_model_name.value_or(std::string{});
    runtime.cached_local_model_path =
        desired_state.bootstrap_model->local_path.value_or(std::string{});
    runtime.model_path = runtime.cached_local_model_path;
    runtime.active_model_ready = !runtime.active_model_id.empty();
  }
  const int gateway_port = infer_instance_name
      ? naim::InferGatewayPort(desired_state, *infer_instance_name)
      : desired_state.gateway.listen_port;
  runtime.gateway_listen =
      desired_state.gateway.listen_host + ":" +
      std::to_string(gateway_port);
  runtime.gateway_health_url =
      "http://127.0.0.1:" + std::to_string(gateway_port) +
      "/health";
  runtime.upstream_models_url =
      "http://127.0.0.1:" + std::to_string(gateway_port) +
      "/v1/models";
  runtime.inference_health_url = runtime.upstream_models_url;
  runtime.gateway_plan_ready = true;
  return runtime;
}

// A co-located gateway can publish its status directly without hostd.
// Only the operator selects the file. Never use a request or a plane path.
void LoadLocalGatewayStatus(const naim::DesiredState& state,
                            const std::string& instance,
                            std::optional<naim::RuntimeStatus>& status) {
  const char* path = std::getenv("NAIM_CONTROLLER_LOCAL_GATEWAY_STATUS");
  if (!path || *path != '/' || state.inference.runtime_engine != "llama.cpp" ||
      !state.bootstrap_model || state.gateway.listen_host != "127.0.0.1") {
    return;
  }
  const auto gateway = std::find_if(
      state.instances.begin(), state.instances.end(), [&](const auto& spec) {
        return spec.role == naim::InstanceRole::Infer && spec.name == instance &&
               spec.node_name == state.inference.primary_infer_node &&
               spec.plane_name == state.plane_name;
      });
  if (gateway == state.instances.end()) return;
  const auto expected = static_cast<int>(naim::InferReplicaUpstreams(*gateway).size());
  if (expected == 0) return;
  // Leave the normal freshness and replica-count checks in the resolver.
  auto configured = RuntimeFromDesiredState(state, instance);
  std::optional<naim::RuntimeStatus> report;
  try {
    report = naim::LoadRuntimeStatusJson(path);
  } catch (const std::exception&) {
    return;
  }
  if (report && report->plane_name == state.plane_name &&
      report->instance_name == instance && report->instance_role == "infer" &&
      report->node_name == state.inference.primary_infer_node &&
      report->runtime_backend == "llama-gateway" &&
      report->gateway_listen == configured.gateway_listen &&
      report->active_model_id == configured.active_model_id &&
      report->active_served_model_name == configured.active_served_model_name &&
      report->replica_health_managed && report->replica_groups_expected == expected) {
    status = std::move(report);
  }
}

void RefreshReplicaHealth(const TelemetryLiveStore& telemetry,
                          const naim::DesiredState& desired_state,
                          const std::string& infer_instance_name,
                          std::optional<naim::RuntimeStatus>& status) {
  // The configured topology is authoritative even before the first full
  // report from a newly started gateway. Do not infer its health from workers.
  const auto gateway = std::find_if(
      desired_state.instances.begin(), desired_state.instances.end(),
      [&](const naim::InstanceSpec& instance) {
        return instance.name == infer_instance_name &&
               instance.plane_name == desired_state.plane_name &&
               instance.node_name == desired_state.inference.primary_infer_node &&
               instance.role == naim::InstanceRole::Infer;
      });
  if (gateway == desired_state.instances.end()) {
    return;
  }
  const int configured = static_cast<int>(naim::InferReplicaUpstreams(*gateway).size());
  const auto latest = telemetry.LatestReplicaStatus(
      gateway->node_name, desired_state.plane_name, infer_instance_name);
  if (!status) {
    // At startup a frame may arrive before the first host report. Only
    // configured gateways can start this way. Endpoints come from desired state.
    if (configured == 0) {
      return;
    }
    status = RuntimeFromDesiredState(desired_state, infer_instance_name);
    if (!latest.process) {
      // No source has reported this gateway yet. Keep the existing API
      // shape for an unobserved plane and skip synthetic readiness probes.
      return;
    }
  }
  auto& runtime = *status;
  const int expected = configured > 0 ? configured : runtime.replica_groups_expected;
  const bool managed = configured > 0 || runtime.replica_health_managed;
  const bool matching_report = runtime.replica_health_managed &&
                               runtime.replica_groups_expected == expected;
  if (latest.process) {
    const auto& health = *latest.process->replica_health;
    // Compare probe times, not delivery times. A zero timestamp means the
    // gateway cleared its measurement during a restart.
    if (matching_report && health.observed_at_unix_ms > 0 &&
        health.observed_at_unix_ms < runtime.replica_health_unix_ms) {
      return;
    }
    if (!managed || health.expected == expected) {
      ApplyReplicaHealth(runtime, *latest.process);
      return;
    }
  } else if (!managed ||
             (matching_report && runtime.replica_health_unix_ms > 0 &&
              static_cast<std::uint64_t>(runtime.replica_health_unix_ms) >
                  latest.inventory_cutoff_ms)) {
    // A newer inventory measurement is usable until its own deadline.
    return;
  }
  // An expired or inconsistent frame must not revive an older healthy report.
  runtime.replica_health_managed = true;
  runtime.replica_health_unix_ms = 0;
  runtime.replica_groups_expected = expected;
}

}  // namespace

bool IsNaimCtxCapability(std::string_view capability) {
  return capability == "files" || capability == "devices" || capability == "ui";
}

std::optional<std::pair<std::string, std::string>> ParseNaimCtx(
    const nlohmann::json& value, std::vector<std::string>* capabilities,
    std::optional<NaimCtxExecutor>* executor) {
  const auto invalid = std::make_pair(std::string("naim_ctx"),
                                      std::string("naim_ctx must be an object with a capabilities "
                                                  "array and an optional executor"));
  if (!value.is_object()) return invalid;
  for (const auto& [key, item] : value.items()) {
    if (key != "capabilities" && key != "executor") return invalid;
  }
  const auto items = value.value("capabilities", nlohmann::json::array());
  if (!items.is_array()) return invalid;
  capabilities->clear();
  for (const auto& capability : items) {
    if (!capability.is_string() || !IsNaimCtxCapability(capability.get<std::string>()) ||
        std::find(capabilities->begin(), capabilities->end(), capability.get<std::string>()) !=
            capabilities->end()) {
      return std::make_pair(std::string("naim_ctx.capabilities"),
                            std::string("naim_ctx.capabilities items must be unique: files, "
                                        "devices or ui"));
    }
    capabilities->push_back(capability.get<std::string>());
  }
  executor->reset();
  if (!value.contains("executor")) return std::nullopt;
  const auto& shape = value.at("executor");
  // The texts go back to the client in naim_skill_exec: short names only.
  const auto text = [&](const char* key) {
    return shape.contains(key) && shape.at(key).is_string() &&
           !shape.at(key).get_ref<const std::string&>().empty() &&
           shape.at(key).get_ref<const std::string&>().size() <= 64;
  };
  const bool exact = shape.is_object() && shape.size() == 4 && text("runtime") && text("libs") &&
                     text("sandbox") && shape.contains("maxPackageBytes") &&
                     shape.at("maxPackageBytes").is_number_integer();
  const auto sandbox = exact ? shape.at("sandbox").get<std::string>() : std::string{};
  const auto bytes = exact ? shape.at("maxPackageBytes").get<std::int64_t>() : 0;
  if (!exact || (sandbox != "appcontainer" && sandbox != "bubblewrap" && sandbox != "seatbelt") ||
      bytes < kMinExecutorPackageBytes || bytes > kMaxExecutorPackageBytes) {
    return std::make_pair(std::string("naim_ctx.executor"),
                          std::string("naim_ctx.executor must be {runtime, libs, sandbox: "
                                      "appcontainer, bubblewrap or seatbelt, maxPackageBytes: "
                                      "1 MiB to 64 MiB}"));
  }
  *executor = NaimCtxExecutor{shape.at("runtime").get<std::string>(),
                              shape.at("libs").get<std::string>(), sandbox, bytes};
  return std::nullopt;
}

nlohmann::json InteractionRequestValidator::ParsePayload(
    const std::string& body) const {
  return body.empty() ? nlohmann::json::object() : nlohmann::json::parse(body);
}

std::optional<InteractionValidationError>
InteractionRequestValidator::ValidateToolFields(
    const nlohmann::json& payload) const {
  std::set<std::string> tool_names;
  if (payload.contains("tools")) {
    if (!payload.at("tools").is_array()) {
      return InteractionValidationError{
          "malformed_request", "tools must be an array", false,
          nlohmann::json{{"field", "tools"}}};
    }
    for (std::size_t index = 0; index < payload.at("tools").size(); ++index) {
      const auto& tool = payload.at("tools").at(index);
      const std::string field = "tools[" + std::to_string(index) + "]";
      if (!tool.is_object() || tool.value("type", std::string{}) != "function" ||
          !tool.contains("function") || !tool.at("function").is_object()) {
        return InteractionValidationError{
            "malformed_request",
            field + " must define a function tool", false,
            nlohmann::json{{"field", field}}};
      }
      const auto& function = tool.at("function");
      if (!function.contains("name") || !function.at("name").is_string() ||
          !IsValidToolFunctionName(function.at("name").get<std::string>())) {
        return InteractionValidationError{
            "malformed_request",
            field +
                ".function.name must use 1-64 letters, digits, underscores, or hyphens",
            false, nlohmann::json{{"field", field + ".function.name"}}};
      }
      const std::string function_name = function.at("name").get<std::string>();
      if (!tool_names.insert(function_name).second) {
        return InteractionValidationError{
            "malformed_request", field + ".function.name must be unique", false,
            nlohmann::json{{"field", field + ".function.name"}}};
      }
      if (IsReservedPlaneToolName(function_name)) {
        return InteractionValidationError{
            "reserved_plane_tool",
            "The tool name " + function_name + " is owned by the plane", false,
            nlohmann::json{{"field", field + ".function.name"}}};
      }
      if (function.contains("description") &&
          !function.at("description").is_string()) {
        return InteractionValidationError{
            "malformed_request", field + ".function.description must be a string",
            false, nlohmann::json{{"field", field + ".function.description"}}};
      }
      if (function.contains("parameters") &&
          !function.at("parameters").is_object()) {
        return InteractionValidationError{
            "malformed_request", field + ".function.parameters must be an object",
            false, nlohmann::json{{"field", field + ".function.parameters"}}};
      }
    }
  }
  if (!payload.contains("tool_choice")) {
    return std::nullopt;
  }
  const auto& tool_choice = payload.at("tool_choice");
  if (tool_choice.is_string()) {
    const std::string value = tool_choice.get<std::string>();
    if (value == "none" || value == "auto") {
      return std::nullopt;
    }
    if (value == "required" && !tool_names.empty()) {
      return std::nullopt;
    }
  } else if (tool_choice.is_object() &&
             tool_choice.value("type", std::string{}) == "function" &&
             tool_choice.contains("function") &&
             tool_choice.at("function").is_object() &&
             tool_choice.at("function").contains("name") &&
             tool_choice.at("function").at("name").is_string() &&
             IsValidToolFunctionName(
                 tool_choice.at("function").at("name").get<std::string>())) {
    const std::string function_name =
        tool_choice.at("function").at("name").get<std::string>();
    if (tool_names.count(function_name) != 0) {
      return std::nullopt;
    }
    return InteractionValidationError{
        "malformed_request",
        "tool_choice function must name a function from tools", false,
        nlohmann::json{{"field", "tool_choice.function.name"}}};
  }
  return InteractionValidationError{
      "malformed_request",
      "tool_choice must be none, auto, required, or a named function choice",
      false, nlohmann::json{{"field", "tool_choice"}}};
}

std::optional<InteractionValidationError>
InteractionRequestValidator::ValidateToolMessages(
    const nlohmann::json& messages) const {
  for (std::size_t index = 0; index < messages.size(); ++index) {
    const auto& message = messages.at(index);
    if (!message.is_object()) {
      continue;
    }
    const std::string field = "messages[" + std::to_string(index) + "]";
    const std::string role = message.value("role", std::string{});
    if (role == "tool" &&
        (!message.contains("tool_call_id") ||
         !message.at("tool_call_id").is_string() ||
         message.at("tool_call_id").get<std::string>().empty())) {
      return InteractionValidationError{
          "malformed_request", field + ".tool_call_id must be a non-empty string",
          false, nlohmann::json{{"field", field + ".tool_call_id"}}};
    }
    if (!message.contains("tool_calls")) {
      continue;
    }
    if (role != "assistant" || !message.at("tool_calls").is_array()) {
      return InteractionValidationError{
          "malformed_request",
          field + ".tool_calls must be an array on an assistant message", false,
          nlohmann::json{{"field", field + ".tool_calls"}}};
    }
    const auto& tool_calls = message.at("tool_calls");
    for (std::size_t call_index = 0; call_index < tool_calls.size();
         ++call_index) {
      const auto& tool_call = tool_calls.at(call_index);
      const std::string call_field =
          field + ".tool_calls[" + std::to_string(call_index) + "]";
      if (!tool_call.is_object() ||
          !tool_call.contains("id") || !tool_call.at("id").is_string() ||
          tool_call.at("id").get<std::string>().empty() ||
          tool_call.value("type", std::string{}) != "function" ||
          !tool_call.contains("function") ||
          !tool_call.at("function").is_object()) {
        return InteractionValidationError{
            "malformed_request",
            call_field + " must define an identified function call", false,
            nlohmann::json{{"field", call_field}}};
      }
      const auto& function = tool_call.at("function");
      if (!function.contains("name") || !function.at("name").is_string() ||
          !IsValidToolFunctionName(function.at("name").get<std::string>()) ||
          !function.contains("arguments") ||
          !function.at("arguments").is_string()) {
        return InteractionValidationError{
            "malformed_request",
            call_field +
                ".function must contain a name and JSON arguments string",
            false, nlohmann::json{{"field", call_field + ".function"}}};
      }
    }
  }
  return std::nullopt;
}

std::optional<InteractionValidationError>
InteractionRequestValidator::ValidateAndNormalizeRequest(
    const PlaneInteractionResolution& resolution,
    const nlohmann::json& original_payload,
    InteractionRequestContext* context) const {
  const InteractionRequestContractSupport request_contract_support;
  if (context == nullptr) {
    throw std::invalid_argument("interaction request context is required");
  }
  if (!original_payload.is_object()) {
    return InteractionValidationError{
        "malformed_request",
        "interaction request body must be a JSON object",
        false,
        nlohmann::json::object(),
    };
  }

  auto payload = original_payload;
  RemoveInteractionKvScope(payload);
  try {
    ProvidedContextPolicy{}.Validate(payload);
  } catch (const std::invalid_argument &error) {
    return InteractionValidationError{"invalid_context_mode", error.what(),
                                      false, nlohmann::json::object()};
  }
  context->original_payload = payload;
  std::string unsupported_field;
  if (request_contract_support.PayloadContainsUnsupportedInteractionField(
          payload, &unsupported_field)) {
    return InteractionValidationError{
        "unsupported_field",
        "interaction request field '" + unsupported_field +
            "' is not supported by naim-node",
        false,
        nlohmann::json{{"field", unsupported_field}},
    };
  }

  if (payload.contains("response_format")) {
    if (payload.at("response_format").is_object()) {
      const std::string response_format_type =
          payload.at("response_format").value("type", std::string{});
      if (response_format_type == "json_object") {
        context->structured_output_json = true;
      } else if (response_format_type == "json_schema") {
        const auto& response_format = payload.at("response_format");
        if (!response_format.contains("json_schema") ||
            !response_format.at("json_schema").is_object() ||
            !response_format.at("json_schema").contains("schema") ||
            !response_format.at("json_schema").at("schema").is_object()) {
          return InteractionValidationError{
              "malformed_request",
              "response_format.type=json_schema requires json_schema.schema object",
              false,
              nlohmann::json{{"field", "response_format.json_schema.schema"}},
          };
        }
        context->structured_output_json = true;
      } else {
        return InteractionValidationError{
            "unsupported_response_format",
            "only response_format.type=json_object or json_schema is supported",
            false,
            nlohmann::json{{"field", "response_format"},
                           {"supported_types", {"json_object", "json_schema"}},
                           {"received_type", response_format_type}},
        };
      }
    } else {
      return InteractionValidationError{
          "malformed_request",
          "response_format must be an object",
          false,
          nlohmann::json{{"field", "response_format"}},
      };
    }
  }

  if (!payload.contains("messages") || !payload.at("messages").is_array()) {
    return InteractionValidationError{
        "malformed_request",
        "chat completion request is missing messages array",
        false,
        nlohmann::json{{"field", "messages"}},
    };
  }
  if (const auto validation_error = ValidateToolFields(payload)) {
    return validation_error;
  }
  if (const auto validation_error = ValidateToolMessages(payload.at("messages"))) {
    return validation_error;
  }

  try {
    context->requested_session_id =
        request_contract_support.ParsePublicSessionId(payload);
  } catch (const std::exception& error) {
    return InteractionValidationError{
        "malformed_request",
        error.what(),
        false,
        nlohmann::json{{"field", "session_id"}},
    };
  }
  context->client_messages = payload.at("messages");

  const std::string served_model_name =
      request_contract_support.ResolveInteractionServedModelName(resolution);
  const std::string active_model_id =
      request_contract_support.ResolveInteractionActiveModelId(resolution);
  if (payload.contains("model") && !payload.at("model").is_null()) {
    if (!payload.at("model").is_string()) {
      return InteractionValidationError{
          "malformed_request",
          "model must be a string when provided",
          false,
          nlohmann::json{{"field", "model"}},
      };
    }
    const std::string requested_model = payload.at("model").get<std::string>();
    const bool matches_served =
        !served_model_name.empty() && requested_model == served_model_name;
    const bool matches_root =
        !active_model_id.empty() && requested_model == active_model_id;
    const auto& state = resolution.desired_state;
    const bool matches_member =
        !state.parent_plane.empty() &&
        state.plane_name == naim::ModelMemberPlaneName(state.parent_plane, requested_model);
    if (!requested_model.empty() && !matches_served && !matches_root && !matches_member) {
      return InteractionValidationError{
          "model_mismatch",
          "requested model does not match the active model for this plane",
          false,
          nlohmann::json{{"requested_model", requested_model},
                         {"served_model_name", served_model_name},
                         {"active_model_id", active_model_id}},
      };
    }
  }
  if (!served_model_name.empty()) {
    payload["model"] = served_model_name;
    context->normalized_model = served_model_name;
  } else if (!active_model_id.empty()) {
    payload["model"] = active_model_id;
    context->normalized_model = active_model_id;
  }

  // The model selects skills from the plane skill index; a request names
  // skills only in skill_ids.
  if (payload.contains("auto_skills")) {
    return InteractionValidationError{
        "malformed_request",
        "auto_skills was removed: the model selects skills from the plane skill index, "
        "or the request names them in skill_ids",
        false,
        nlohmann::json{{"field", "auto_skills"}},
    };
  }
  if (payload.contains("include_reasoning") &&
      !payload.at("include_reasoning").is_boolean()) {
    return InteractionValidationError{
        "malformed_request",
        "include_reasoning must be a boolean",
        false,
        nlohmann::json{{"field", "include_reasoning"}},
    };
  }
  if (payload.contains("naim_ctx")) {
    if (const auto invalid =
            ParseNaimCtx(payload.at("naim_ctx"), &context->naim_ctx_capabilities,
                         &context->naim_ctx_executor)) {
      return InteractionValidationError{
          "malformed_request",
          invalid->second,
          false,
          nlohmann::json{{"field", invalid->first}},
      };
    }
    payload.erase("naim_ctx");
  }

  // Only the controller sets the skill index.
  payload.erase(kPlaneToolsSystemInstructionPayloadKey);

  context->payload = std::move(payload);
  return std::nullopt;
}

nlohmann::json InteractionSessionPresenter::BuildSessionPayload(
    const InteractionSessionResult& result) const {
  const InteractionSegmentSummary effective_usage = EffectiveSegmentUsage(result);
  nlohmann::json segments = nlohmann::json::array();
  for (const auto& segment : result.segments) {
    segments.push_back(nlohmann::json{
        {"index", segment.index},
        {"continuation_index", segment.continuation_index},
        {"finish_reason", segment.finish_reason},
        {"usage",
         nlohmann::json{
             {"prompt_tokens", segment.prompt_tokens},
             {"completion_tokens", segment.completion_tokens},
             {"total_tokens", segment.total_tokens},
         }},
        {"latency_ms", segment.latency_ms},
        {"timing",
         nlohmann::json{
             {"prompt_build_ms", segment.prompt_build_ms},
             {"upstream_request_ms", segment.upstream_request_ms},
             {"response_parse_ms", segment.response_parse_ms},
             {"stream_read_ms", segment.stream_read_ms},
             {"dispatch_queue_wait_ms", segment.dispatch_queue_wait_ms},
             {"stream_first_delta_ms", segment.stream_first_delta_ms},
         }},
        {"model_metrics", segment.model_metrics},
        {"marker_seen", segment.marker_seen},
        {"reasoning_raised", segment.reasoning_raised},
    });
  }
  int upstream_latency_ms = 0;
  int prompt_build_ms = 0;
  int upstream_request_ms = 0;
  int response_parse_ms = 0;
  int stream_read_ms = 0;
  int dispatch_queue_wait_ms = 0;
  std::vector<nlohmann::json> model_metrics;
  int first_delta_ms = 0;
  bool reasoning_raised = false;
  for (const auto& segment : result.segments) {
    upstream_latency_ms += segment.latency_ms;
    reasoning_raised = reasoning_raised || segment.reasoning_raised;
    prompt_build_ms += segment.prompt_build_ms;
    upstream_request_ms += segment.upstream_request_ms;
    response_parse_ms += segment.response_parse_ms;
    stream_read_ms += segment.stream_read_ms;
    dispatch_queue_wait_ms += segment.dispatch_queue_wait_ms;
    model_metrics.push_back(segment.model_metrics);
    if (first_delta_ms == 0 || (segment.stream_first_delta_ms > 0 &&
                                segment.stream_first_delta_ms < first_delta_ms)) {
      first_delta_ms = segment.stream_first_delta_ms;
    }
  }
  return nlohmann::json{
      {"id", result.session_id},
      {"status", result.completion_status},
      {"stop_reason", result.stop_reason},
      {"effective_completion_policy", result.effective_completion_policy},
      {"segment_count", static_cast<int>(result.segments.size())},
      {"continuation_count", result.continuation_count},
      {"finish_reason", result.final_finish_reason},
      {"reasoning_raised", reasoning_raised},
      {"usage",
       nlohmann::json{
           {"prompt_tokens", effective_usage.prompt_tokens},
           {"completion_tokens", effective_usage.completion_tokens},
           {"total_tokens", effective_usage.total_tokens},
       }},
      {"cumulative_usage",
       nlohmann::json{
           {"prompt_tokens", result.total_prompt_tokens},
           {"completion_tokens", result.total_completion_tokens},
           {"total_tokens", result.total_tokens},
       }},
      {"latency_ms", result.total_latency_ms},
      {"model_metrics", SumInteractionModelMetrics(model_metrics)},
      {"latency_breakdown",
       nlohmann::json{
           {"runtime_routing_ms", 0},
           {"upstream_generation_ms", upstream_latency_ms},
           {"prompt_build_ms", prompt_build_ms},
           {"upstream_request_ms", upstream_request_ms},
           {"response_parse_ms", response_parse_ms},
           {"stream_read_ms", stream_read_ms},
           {"dispatch_queue_wait_ms", dispatch_queue_wait_ms},
           {"stream_first_delta_ms", first_delta_ms},
           {"controller_overhead_ms",
            std::max(0, result.total_latency_ms - upstream_latency_ms)},
           {"total_ms", result.total_latency_ms},
       }},
      {"marker_seen", result.marker_seen},
      {"assistant_message",
       result.assistant_message.is_object() && !result.assistant_message.empty()
           ? result.assistant_message
           : nlohmann::json{{"role", "assistant"},
                            {"content", result.content}}},
      {"segments", std::move(segments)},
  };
}

std::optional<nlohmann::json>
InteractionSessionPresenter::ParseStructuredOutputObject(
    const std::string& text) const {
  nlohmann::json parsed = nlohmann::json::parse(text, nullptr, false);
  if (parsed.is_discarded() || !parsed.is_object()) {
    return std::nullopt;
  }
  return parsed;
}

InteractionJsonResponseSpec InteractionSessionPresenter::BuildResponseSpec(
    const PlaneInteractionResolution& resolution,
    const InteractionRequestContext& request_context,
    const InteractionSessionResult& result) const {
  const InteractionContractResponder responder;
  const InteractionRequestContractSupport request_contract_support;
  const auto applied_skills =
      request_contract_support.RequestAppliedSkills(request_context);
  const auto skill_resolution_mode =
      request_contract_support.RequestSkillResolutionMode(request_context);
  const auto browsing_summary =
      result.webgateway_summary.is_object() && !result.webgateway_summary.empty()
          ? result.webgateway_summary
          : request_contract_support.RequestBrowsingSummary(request_context);
  const auto skills_session_id =
      request_contract_support.RequestSkillsSessionId(request_context);
  nlohmann::json session_payload = BuildSessionPayload(result);
  session_payload["applied_skills"] = applied_skills;
  session_payload["skill_resolution_mode"] = skill_resolution_mode;
  session_payload["webgateway"] = browsing_summary;
  session_payload["skills_session_id"] =
      skills_session_id.has_value()
          ? nlohmann::json(*skills_session_id)
          : nlohmann::json(nullptr);
  if (request_context.structured_output_json) {
    if (result.completion_status != "completed") {
      const auto failure_count = LogStructuredOutputFailure(
          "structured_output_truncated", resolution, request_context, result, {});
      return {
          422,
          responder.BuildPlaneErrorPayload(
              resolution,
              request_context.request_id,
              "structured_output_truncated",
              "structured output session ended before a valid JSON object was completed",
              true,
              nlohmann::json{
                  {"completion_status", result.completion_status},
                  {"stop_reason", result.stop_reason},
                  {"request_id", request_context.request_id},
                  {"session_id", result.session_id},
                  {"structured_output_backend",
                   StructuredOutputBackend(resolution, request_context)},
                  {"schema_name", StructuredOutputSchemaName(request_context)},
                  {"plane_failure_count", failure_count},
                  {"session", session_payload},
              }),
      };
    }
    const auto parsed_json = ParseStructuredOutputObject(result.content);
    if (!parsed_json.has_value()) {
      const auto excerpt = result.content.size() > 512
                               ? result.content.substr(0, 512) + "...[truncated]"
                               : result.content;
      const auto failure_count = LogStructuredOutputFailure(
          "structured_output_malformed", resolution, request_context, result, excerpt);
      return {
          422,
          responder.BuildPlaneErrorPayload(
              resolution,
              request_context.request_id,
              "structured_output_malformed",
              "structured output session did not produce a valid JSON object",
              true,
              nlohmann::json{
                  {"completion_status", result.completion_status},
                  {"stop_reason", result.stop_reason},
                  {"request_id", request_context.request_id},
                  {"session_id", result.session_id},
                  {"structured_output_backend",
                   StructuredOutputBackend(resolution, request_context)},
                  {"schema_name", StructuredOutputSchemaName(request_context)},
                  {"plane_failure_count", failure_count},
                  {"content_excerpt", excerpt},
                  {"session", session_payload},
              }),
      };
    }
    nlohmann::json structured_message{
        {"role", "assistant"},
        {"content", result.content},
    };
    result.reasoning.AttachTo(&structured_message);
    return {
        200,
        nlohmann::json{
            {"id", "chatcmpl-naim-session"},
            {"object", "chat.completion"},
            {"request_id", request_context.request_id},
            {"model", result.model},
            {"choices",
             nlohmann::json::array({nlohmann::json{
                 {"index", 0},
                 {"message", std::move(structured_message)},
                 {"finish_reason", "stop"},
             }})},
            {"usage", session_payload.at("usage")},
            {"session", session_payload},
            {"applied_skills", applied_skills},
            {"skill_resolution_mode", skill_resolution_mode},
            {"webgateway", browsing_summary},
            {"skills_session_id",
             skills_session_id.has_value()
                 ? nlohmann::json(*skills_session_id)
                 : nlohmann::json(nullptr)},
            {"naim",
             [&] {
               auto naim = request_contract_support.BuildInteractionContractMetadata(
                   resolution, request_context.request_id, result.session_id,
                   static_cast<int>(result.segments.size()), result.continuation_count);
               AddContinuationMessages(&naim, result);
               return naim;
             }()},
            {"structured_output",
             nlohmann::json{
                 {"mode", StructuredOutputBackend(resolution, request_context)},
                 {"schema_name", StructuredOutputSchemaName(request_context)},
                 {"valid", true},
                 {"json", *parsed_json},
             }},
        },
    };
  }
  nlohmann::json assistant_message =
      result.assistant_message.is_object() && !result.assistant_message.empty()
          ? result.assistant_message
          : nlohmann::json{{"role", "assistant"}, {"content", result.content}};
  result.reasoning.AttachTo(&assistant_message);
  auto naim = request_contract_support.BuildInteractionContractMetadata(
      resolution,
      request_context.request_id,
      result.session_id,
      static_cast<int>(result.segments.size()),
      result.continuation_count);
  AddContinuationMessages(&naim, result);
  return {
      200,
      nlohmann::json{
          {"id", "chatcmpl-naim-session"},
          {"object", "chat.completion"},
          {"request_id", request_context.request_id},
          {"model", result.model},
          {"choices",
           nlohmann::json::array({nlohmann::json{
               {"index", 0},
               {"message", assistant_message},
               {"finish_reason", result.final_finish_reason},
           }})},
          {"usage", session_payload.at("usage")},
          {"session", session_payload},
          {"applied_skills", applied_skills},
          {"skill_resolution_mode", skill_resolution_mode},
          {"webgateway", browsing_summary},
          {"skills_session_id",
           skills_session_id.has_value()
               ? nlohmann::json(*skills_session_id)
               : nlohmann::json(nullptr)},
          {"naim", std::move(naim)},
      },
  };
}

nlohmann::json InteractionStreamPresenter::BuildSessionStartedEvent(
    const std::string& request_id,
    const std::string& session_id,
    const std::string& plane_name,
    const PlaneInteractionResolution& resolution,
    const InteractionRequestContext& request_context) const {
  const InteractionRequestContractSupport request_contract_support;
  const auto skills_session_id =
      request_contract_support.RequestSkillsSessionId(request_context);
  return nlohmann::json{
      {"request_id", request_id},
      {"session_id", session_id},
      {"plane_name", plane_name},
      {"served_model_name",
       request_contract_support.ResolveInteractionServedModelName(resolution)},
      {"active_model_id",
       request_contract_support.ResolveInteractionActiveModelId(resolution)},
      {"applied_skills",
       request_contract_support.RequestAppliedSkills(request_context)},
      {"skill_resolution_mode",
       request_contract_support.RequestSkillResolutionMode(request_context)},
      {"webgateway",
       request_contract_support.RequestBrowsingSummary(request_context)},
      {"skills_session_id",
       skills_session_id.has_value()
           ? nlohmann::json(*skills_session_id)
           : nlohmann::json(nullptr)},
  };
}

nlohmann::json InteractionStreamPresenter::BuildSegmentStartedEvent(
    const std::string& request_id,
    const std::string& session_id,
    int segment_index) const {
  return nlohmann::json{
      {"request_id", request_id},
      {"session_id", session_id},
      {"segment_index", segment_index},
      {"continuation_index", segment_index},
  };
}

nlohmann::json InteractionStreamPresenter::BuildSegmentCompleteEvent(
    const std::string& request_id,
    const std::string& session_id,
    int segment_index,
    const InteractionSegmentSummary& summary) const {
  return nlohmann::json{
      {"request_id", request_id},
      {"session_id", session_id},
      {"segment_index", segment_index},
      {"continuation_index", segment_index},
      {"finish_reason", summary.finish_reason},
      {"usage",
       nlohmann::json{
           {"prompt_tokens", summary.prompt_tokens},
           {"completion_tokens", summary.completion_tokens},
           {"total_tokens", summary.total_tokens},
       }},
      {"latency_ms", summary.latency_ms},
      {"timing",
       nlohmann::json{
           {"prompt_build_ms", summary.prompt_build_ms},
           {"upstream_request_ms", summary.upstream_request_ms},
           {"response_parse_ms", summary.response_parse_ms},
           {"stream_read_ms", summary.stream_read_ms},
           {"dispatch_queue_wait_ms", summary.dispatch_queue_wait_ms},
           {"stream_first_delta_ms", summary.stream_first_delta_ms},
       }},
      {"model_metrics", summary.model_metrics},
      {"marker_seen", summary.marker_seen},
      {"reasoning_raised", summary.reasoning_raised},
  };
}

nlohmann::json InteractionStreamPresenter::BuildContinuationStartedEvent(
    const std::string& request_id,
    const std::string& session_id,
    int continuation_index,
    const InteractionSegmentSummary& summary) const {
  return nlohmann::json{
      {"request_id", request_id},
      {"session_id", session_id},
      {"continuation_index", continuation_index},
      {"reason",
       summary.finish_reason == "length" ? "segment_hit_token_limit"
                                         : "semantic_completion_not_confirmed"},
  };
}

nlohmann::json InteractionStreamPresenter::BuildSessionFailedEvent(
    const std::string& request_id,
    const std::string& session_id,
    const std::string& code,
    const std::string& message,
    bool retryable,
    const InteractionSessionResult& session,
    const std::optional<nlohmann::json>& session_payload,
    const nlohmann::json& details) const {
  nlohmann::json payload{
      {"request_id", request_id},
      {"session_id", session_id},
      {"status", "failed"},
      {"error",
       nlohmann::json{
           {"code", code},
           {"message", message},
           {"retryable", retryable},
       }},
      {"message", message},
      {"segment_count", static_cast<int>(session.segments.size())},
      {"continuation_count", session.continuation_count},
  };
  if (session_payload.has_value()) {
    payload["session"] = *session_payload;
  }
  if (details.is_object() && !details.empty()) {
    payload["error"]["details"] = details;
  }
  return payload;
}

nlohmann::json InteractionStreamPresenter::BuildErrorEvent(
    const std::string& request_id,
    const std::string& code,
    const std::string& message,
    bool retryable,
    const std::string& plane_name,
    const nlohmann::json& details) const {
  nlohmann::json payload{
      {"request_id", request_id},
      {"error",
       nlohmann::json{
           {"code", code},
           {"message", message},
           {"retryable", retryable},
       }},
      {"message", message},
      {"plane_name", plane_name},
  };
  if (details.is_object() && !details.empty()) {
    payload["error"]["details"] = details;
  }
  return payload;
}

nlohmann::json InteractionStreamPresenter::BuildSessionCompleteEvent(
    const PlaneInteractionResolution& resolution,
    const std::string& request_id,
    const InteractionSessionResult& session,
    const nlohmann::json& session_payload,
    const InteractionRequestContext& request_context) const {
  const InteractionRequestContractSupport request_contract_support;
  const auto skills_session_id =
      request_contract_support.RequestSkillsSessionId(request_context);
  return nlohmann::json{
      {"request_id", request_id},
      {"session", session_payload},
      {"applied_skills",
       request_contract_support.RequestAppliedSkills(request_context)},
      {"skill_resolution_mode",
       request_contract_support.RequestSkillResolutionMode(request_context)},
      {"webgateway",
       request_contract_support.RequestBrowsingSummary(request_context)},
      {"skills_session_id",
       skills_session_id.has_value()
           ? nlohmann::json(*skills_session_id)
           : nlohmann::json(nullptr)},
      {"naim", ContractMetadata(resolution, request_id, session)},
  };
}

nlohmann::json InteractionStreamPresenter::BuildCompleteEvent(
    const PlaneInteractionResolution& resolution,
    const std::string& request_id,
    const InteractionRequestContext& request_context,
    const InteractionSessionResult& session,
    const nlohmann::json& session_payload,
    const std::optional<nlohmann::json>& parsed_structured_output) const {
  const InteractionRequestContractSupport request_contract_support;
  const auto skills_session_id =
      request_contract_support.RequestSkillsSessionId(request_context);
  nlohmann::json message =
      session.assistant_message.is_object() && !session.assistant_message.empty()
          ? session.assistant_message
          : nlohmann::json{{"role", "assistant"}, {"content", session.content}};
  session.reasoning.AttachTo(&message);
  return nlohmann::json{
      {"request_id", request_id},
      {"model", session.model},
      {"finish_reason", session.final_finish_reason},
      {"message", std::move(message)},
      {"latency_ms", session.total_latency_ms},
      {"usage", session_payload.at("usage")},
      {"session", session_payload},
      {"applied_skills",
       request_contract_support.RequestAppliedSkills(request_context)},
      {"skill_resolution_mode",
       request_contract_support.RequestSkillResolutionMode(request_context)},
      {"webgateway",
       request_contract_support.RequestBrowsingSummary(request_context)},
      {"skills_session_id",
       skills_session_id.has_value()
           ? nlohmann::json(*skills_session_id)
           : nlohmann::json(nullptr)},
      {"naim", ContractMetadata(resolution, request_id, session)},
      {"structured_output",
       request_context.structured_output_json
           ? nlohmann::json{
                 {"mode", StructuredOutputBackend(resolution, request_context)},
                 {"schema_name", StructuredOutputSchemaName(request_context)},
                 {"valid", true},
                 {"json", parsed_structured_output.value_or(nlohmann::json::object())},
             }
           : nlohmann::json(nullptr)},
      {"completion_status", session.completion_status},
      {"effective_completion_policy", session.effective_completion_policy},
      {"stop_reason", session.stop_reason},
      {"continuation_count", session.continuation_count},
      {"segment_count", static_cast<int>(session.segments.size())},
  };
}

InteractionSessionExecutor::InteractionSessionExecutor(
    BuildInteractionUpstreamBodyFn build_interaction_upstream_body,
    SendInteractionRequestFn send_interaction_request,
    ExtractInteractionUsageFn extract_interaction_usage,
    ExtractInteractionTextFn extract_interaction_text,
    ExtractInteractionFinishReasonFn extract_interaction_finish_reason,
    RemoveCompletionMarkersFn remove_completion_markers,
    SessionReachedTargetLengthFn session_reached_target_length,
    CanCompleteOnNaturalStopFn can_complete_on_natural_stop,
    BuildContinuationPayloadFn build_continuation_payload)
    : build_interaction_upstream_body_(std::move(build_interaction_upstream_body)),
      send_interaction_request_(std::move(send_interaction_request)),
      extract_interaction_usage_(std::move(extract_interaction_usage)),
      extract_interaction_text_(std::move(extract_interaction_text)),
      extract_interaction_finish_reason_(
          std::move(extract_interaction_finish_reason)),
      remove_completion_markers_(std::move(remove_completion_markers)),
      session_reached_target_length_(std::move(session_reached_target_length)),
      can_complete_on_natural_stop_(std::move(can_complete_on_natural_stop)),
      build_continuation_payload_(std::move(build_continuation_payload)) {}

InteractionSessionResult InteractionSessionExecutor::Execute(
    const PlaneInteractionResolution& resolution,
    const InteractionRequestContext& request_context) const {
  const nlohmann::json& original_payload = request_context.payload;
  const InteractionCompletionPolicySupport completion_policy_support;
  const InteractionRequestIdentitySupport request_identity_support;
  ResolvedInteractionPolicy resolved_policy =
      completion_policy_support.ResolvePolicy(
          resolution.desired_state,
          original_payload);
  if (request_context.plane_tools && request_context.plane_tools->background()) {
    ApplySkillAuthoringJobBudget(resolution.desired_state,
                                 *request_context.plane_tools->authoring(),
                                 &resolved_policy.policy);
  }
  const InteractionCompletionPolicy& policy = resolved_policy.policy;
  const InteractionModelIdentityBuilder model_identity_builder;
  const naim::runtime::ModelIdentity model_identity =
      model_identity_builder.BuildRuntimePreferred(resolution);
  InteractionSessionResult result;
  result.skill_authoring = request_context.skill_authoring_notices;
  result.effective_completion_policy =
      completion_policy_support.DescribePolicy(resolved_policy);
  result.session_id = request_context.conversation_session_id.empty()
                          ? request_identity_support.GenerateSessionId()
                          : request_context.conversation_session_id;
  const auto session_started_at = std::chrono::steady_clock::now();
  const bool reasoning_trace = InteractionReasoningTrace::Requested(
      resolution.desired_state, original_payload);

  PlaneSession plane = StartPlaneSession(request_context, {}, false);
  if (BeginPlaneSession(&plane, &result)) {
    return result;
  }
  nlohmann::json current_payload = plane.base_payload;
  // A managed request with program skills: constrained JSON decoding cannot
  // emit a tool call, so the model calls the skills without the schema. A
  // final answer that does not match the schema gets one constrained round
  // without tools. That round gets the answer as a draft, so it does not
  // reason from the start again.
  bool managed_schema_round = false;
  bool managed_draft = false;
  for (int segment_index = 0;; ++segment_index) {
    if (!managed_schema_round) {
      ApplyPlaneTools(plane, &current_payload);
    }
    const bool tools_offered = current_payload.contains("tools") &&
                               current_payload.at("tools").is_array() &&
                               !current_payload.at("tools").empty();
    const bool managed_tool_round = request_context.managed_inference && tools_offered;
    const auto segment_started_at = std::chrono::steady_clock::now();
    InteractionUpstreamResponse upstream;
    std::string upstream_body;
    int prompt_build_ms = 0;
    int upstream_request_ms = 0;
    constexpr int kMaxAttempts = 3;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
      const auto prompt_build_started_at = std::chrono::steady_clock::now();
      nlohmann::json round_payload = current_payload;
      // vLLM also constrains decoding by response_format.
      if (managed_tool_round) round_payload.erase("response_format");
      // A time-limited managed turn reasons fully in its first round. The
      // rounds after a plane round and a schema round with a draft use the
      // instant budget.
      if (request_context.managed_inference &&
          (managed_draft || PlaneRounds(plane) > 0)) {
        round_payload["reasoning_mode"] = "instant";
      }
      upstream_body = build_interaction_upstream_body_(
          resolution,
          std::move(round_payload),
          false,
          resolved_policy,
          request_context.structured_output_json && !managed_tool_round);
      const auto prompt_build_finished_at = std::chrono::steady_clock::now();
      prompt_build_ms += static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              prompt_build_finished_at - prompt_build_started_at)
              .count());
      const auto upstream_request_started_at = std::chrono::steady_clock::now();
      upstream = send_interaction_request_(
          resolution,
          *resolution.target,
          request_context.request_id,
          upstream_body);
      const auto upstream_request_finished_at = std::chrono::steady_clock::now();
      upstream_request_ms += static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              upstream_request_finished_at - upstream_request_started_at)
              .count());
      if (upstream.status_code == 200 || upstream.status_code < 500 ||
          attempt + 1 == kMaxAttempts) {
        break;
      }
      std::this_thread::sleep_for(
          std::chrono::milliseconds(250 * (attempt + 1)));
    }
    if (upstream.status_code != 200) {
      throw InteractionUpstreamHttpError(upstream.status_code, upstream.body);
    }
    if (ProvidedContextPolicy{}.IsProvidedOnly(original_payload) &&
        FindHeaderValue(upstream.headers, "x-naim-context-mode").value_or("") !=
            "provided_only")
      throw std::runtime_error(
          "The inference boundary did not confirm provided context");
    const auto response_parse_started_at = std::chrono::steady_clock::now();
    const nlohmann::json upstream_payload = upstream.body.empty()
                                                ? nlohmann::json::object()
                                                : nlohmann::json::parse(upstream.body);
    const auto segment_finished_at = std::chrono::steady_clock::now();
    const int response_parse_ms =
        static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                             segment_finished_at - response_parse_started_at)
                             .count());
    const nlohmann::json usage = extract_interaction_usage_(upstream_payload);
    const InteractionUpstreamEventParser upstream_event_parser;
    nlohmann::json assistant_message =
        upstream_event_parser.ExtractAssistantMessage(upstream_payload);
    // The reasoning text never stays in the assistant message.
    const std::string segment_reasoning =
        InteractionReasoningTrace::Take(&assistant_message);
    const bool has_tool_calls =
        upstream_event_parser.HasToolCalls(assistant_message);
    bool marker_seen_in_segment = false;
    const std::string clean_text = request_context.structured_output_json
                                       ? InteractionTextPostProcessor{}
                                             .ExtractMachineContractText(upstream_payload)
                                       : remove_completion_markers_(
                                             naim::runtime::ModelAdapter::SanitizeVisibleText(
                                                 extract_interaction_text_(upstream_payload),
                                                 model_identity),
                                             policy.completion_marker,
                                             &marker_seen_in_segment);
    InteractionSegmentSummary summary;
    summary.index = segment_index;
    summary.continuation_index = segment_index;
    summary.text = clean_text;
    summary.finish_reason = extract_interaction_finish_reason_(upstream_payload);
    summary.prompt_tokens = usage.value("prompt_tokens", 0);
    summary.completion_tokens = usage.value("completion_tokens", 0);
    summary.total_tokens = usage.value("total_tokens", 0);
    summary.latency_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            segment_finished_at - segment_started_at)
            .count());
    summary.prompt_build_ms = prompt_build_ms;
    summary.upstream_request_ms = upstream_request_ms;
    summary.response_parse_ms = response_parse_ms;
    summary.dispatch_queue_wait_ms =
        ParseIntHeader(upstream.headers, "x-naim-dispatch-queue-wait-ms", 0);
    summary.model_metrics = ReadInteractionModelMetrics(upstream_payload);
    summary.marker_seen = marker_seen_in_segment;
    // A schema round replaces its draft and is not a continuation of it, so the
    // same text is a correct answer.
    if (!has_tool_calls && !plane.after_round && !managed_schema_round &&
        IsDuplicateContinuationSegment(result.segments, clean_text)) {
      result.completion_status = "completed";
      result.stop_reason = "duplicate_continuation_segment";
      break;
    }
    result.model = upstream_payload.value("model", result.model);
    result.content += clean_text;
    if (reasoning_trace) {
      result.reasoning.Append(segment_reasoning);
    }
    if (assistant_message.is_object() && !assistant_message.empty()) {
      if (!has_tool_calls) {
        assistant_message["content"] = clean_text;
      }
      result.assistant_message = std::move(assistant_message);
    }
    result.segments.push_back(summary);
    result.total_prompt_tokens += summary.prompt_tokens;
    result.total_completion_tokens += summary.completion_tokens;
    result.total_tokens += summary.total_tokens;
    result.total_latency_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            segment_finished_at - session_started_at)
            .count());
    result.final_finish_reason = summary.finish_reason;
    result.marker_seen = result.marker_seen || marker_seen_in_segment;
    result.context_compression_enabled = ParseBoolHeader(
        upstream.headers, "x-naim-context-compression-enabled", false);
    result.context_compression_status = FindHeaderValue(
                                            upstream.headers,
                                            "x-naim-context-compression-status")
                                            .value_or("none");
    result.dialog_estimate_before = ParseIntHeader(
        upstream.headers, "x-naim-dialog-estimate-before", 0);
    result.dialog_estimate_after = ParseIntHeader(
        upstream.headers, "x-naim-dialog-estimate-after", 0);
    result.context_compression_ratio = ParseDoubleHeader(
        upstream.headers, "x-naim-context-compression-ratio", 1.0);
    if (upstream_payload.contains("webgateway") &&
        upstream_payload.at("webgateway").is_object()) {
      result.webgateway_summary = upstream_payload.at("webgateway");
    } else if (upstream_payload.contains("_naim_webgateway_context") &&
               upstream_payload.at("_naim_webgateway_context").is_object()) {
      result.webgateway_summary = upstream_payload.at("_naim_webgateway_context");
    }
    if (upstream_payload.contains("_naim_webgateway_policy") &&
        upstream_payload.at("_naim_webgateway_policy").is_object()) {
      result.webgateway_policy = upstream_payload.at("_naim_webgateway_policy");
    }

    if (has_tool_calls) {
      if (RunPlaneRound(&plane, policy, &result)) {
        current_payload = plane.base_payload;
        continue;
      }
      if (result.completion_status == "in_progress") {
        result.completion_status = "completed";
        result.stop_reason = "tool_calls";
      }
      break;
    }
    plane.after_round = false;
    if (managed_tool_round && request_context.structured_output_json &&
        !MatchesManagedResponseFormat(original_payload, clean_text)) {
      managed_schema_round = true;
      managed_draft = !clean_text.empty();
      result.content.clear();
      current_payload = plane.base_payload;
      current_payload.erase("tools");
      current_payload.erase("tool_choice");
      current_payload.erase("parallel_tool_calls");
      if (managed_draft) {
        current_payload["messages"].push_back(
            {{"role", "assistant"}, {"content", clean_text}});
        current_payload["messages"].push_back(
            {{"role", "user"},
             {"content",
              "Return your answer as one JSON value that matches the required "
              "response schema. Keep its conclusions and add each missing "
              "field."}});
      }
      continue;
    }

    if (result.marker_seen &&
        session_reached_target_length_(policy, result.total_completion_tokens)) {
      result.completion_status = "completed";
      result.stop_reason = "semantic_completion_marker";
      break;
    }
    if (can_complete_on_natural_stop_(policy, summary)) {
      result.completion_status = "completed";
      result.stop_reason = "natural_stop";
      break;
    }
    if (completion_policy_support.ShouldTreatLengthAsNaturalStop(policy, summary)) {
      result.completion_status = "completed";
      result.stop_reason = "length_but_short_natural_stop";
      break;
    }

    if (result.total_completion_tokens >= policy.max_total_completion_tokens) {
      result.completion_status = "incomplete_due_to_limits";
      result.stop_reason = "max_total_completion_tokens_reached";
      break;
    }
    if (result.total_latency_ms >= policy.max_elapsed_time_ms) {
      result.completion_status = "incomplete_due_to_limits";
      result.stop_reason = "max_elapsed_time_ms_reached";
      break;
    }
    if (segment_index - PlaneRounds(plane) >= policy.max_continuations) {
      result.completion_status = "incomplete_due_to_limits";
      result.stop_reason = "max_continuations_reached";
      break;
    }

    result.continuation_count = segment_index + 1 - PlaneRounds(plane);
    current_payload = build_continuation_payload_(
        plane.base_payload,
        result.content,
        policy,
        summary.finish_reason != "length",
        result.total_completion_tokens);
  }

  if (result.completion_status == "in_progress") {
    result.completion_status = "failed";
    result.stop_reason = "session_state_unresolved";
  }
  ClosePlaneSession(plane, &result);
  return result;
}

InteractionProxyExecutor::InteractionProxyExecutor(
    BuildInteractionUpstreamBodyFn build_interaction_upstream_body,
    SendProxyRequestFn send_proxy_request,
    ResolveRequestSkillsFn resolve_request_skills)
    : build_interaction_upstream_body_(std::move(build_interaction_upstream_body)),
      send_proxy_request_(std::move(send_proxy_request)),
      resolve_request_skills_(std::move(resolve_request_skills)) {}

InteractionProxyResult InteractionProxyExecutor::Execute(
    const PlaneInteractionResolution& resolution,
    const std::string& request_id,
    const std::string& method,
    const std::string& path,
    const std::string& body) const {
  const InteractionContractResponder responder;
  const auto build_plane_error =
      [&](int status_code,
          const std::string& code,
          const std::string& message,
          bool retryable,
          const nlohmann::json& details = nlohmann::json::object()) {
        return InteractionProxyResult{
            false,
            InteractionJsonResponseSpec{
                status_code,
                responder.BuildPlaneErrorPayload(
                    resolution, request_id, code, message, retryable, details),
            },
            InteractionUpstreamResponse{},
        };
      };

  if (!resolution.status_payload.value("interaction_enabled", false)) {
    return build_plane_error(
        409,
        "interaction_disabled",
        "interaction is available only for plane_mode=llm",
        false);
  }
  if (resolution.NoReadyReplicas()) {
    return build_plane_error(503, "no_ready_replicas",
                             "no inference replicas are ready", true);
  }
  if (!resolution.CanServe()) {
    return build_plane_error(
        409,
        "plane_not_ready",
        "plane interaction target is not ready",
        true);
  }

  try {
    std::string upstream_body = body;
    bool structured_output_json = false;
    if (method == "POST") {
      const InteractionRequestValidator validator;
      InteractionRequestContext request_context;
      request_context.request_id = request_id;
      if (const auto validation_error = validator.ValidateAndNormalizeRequest(
              resolution,
              validator.ParsePayload(body),
              &request_context)) {
        return build_plane_error(
            validation_error->code == "model_mismatch" ? 409 : 400,
            validation_error->code,
            validation_error->message,
            validation_error->retryable,
            validation_error->details);
      }
      if (const auto validation_error =
              resolve_request_skills_(resolution, &request_context)) {
        return build_plane_error(
            validation_error->code == "model_mismatch" ||
                    validation_error->code == "skills_disabled" ||
                    validation_error->code == "skills_not_ready"
                ? 409
                : 400,
            validation_error->code,
            validation_error->message,
            validation_error->retryable,
            validation_error->details);
      }
      structured_output_json = request_context.structured_output_json;
      const ResolvedInteractionPolicy resolved_policy =
          InteractionCompletionPolicySupport{}.ResolvePolicy(
              resolution.desired_state,
              request_context.payload);
      upstream_body = build_interaction_upstream_body_(
          resolution,
          request_context.payload,
          false,
          resolved_policy,
          structured_output_json);
    }

    InteractionUpstreamResponse upstream;
    const int kMaxAttempts = path == "/v1/chat/completions/prepare" ? 1 : 3;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
      try {
        upstream = send_proxy_request_(
            resolution, *resolution.target, method, path, upstream_body, request_id);
        if (upstream.status_code < 500 || attempt + 1 == kMaxAttempts) {
          break;
        }
      } catch (const std::exception&) {
        if (attempt + 1 == kMaxAttempts) {
          throw;
        }
      }
      std::this_thread::sleep_for(
          std::chrono::milliseconds(250 * (attempt + 1)));
    }

    if (upstream.status_code >= 400) {
      const InteractionUpstreamHttpError error(
          upstream.status_code, upstream.body);
      return build_plane_error(
          error.status_code(),
          error.code(),
          error.user_message(),
          error.retryable(),
          error.details());
    }

    upstream.headers["x-naim-request-id"] = request_id;
    if (path == "/v1/models" && !upstream.body.empty()) {
      nlohmann::json payload = nlohmann::json::parse(upstream.body);
      payload["request_id"] = request_id;
      payload["naim"] =
          InteractionRequestContractSupport{}.BuildInteractionContractMetadata(
              resolution, request_id);
      return InteractionProxyResult{
          false,
          InteractionJsonResponseSpec{200, std::move(payload)},
          InteractionUpstreamResponse{},
      };
    }

    return InteractionProxyResult{
        true,
        std::nullopt,
        std::move(upstream),
    };
  } catch (const std::exception& error) {
    const InteractionRuntimeTextSupport runtime_text_support;
    const bool timeout_like =
        runtime_text_support.IsTimeoutLikeError(error.what());
    return build_plane_error(
        timeout_like ? 504 : 502,
        timeout_like ? "upstream_timeout" : "upstream_invalid_response",
        error.what(),
        true);
  }
}

InteractionStreamRequestResolver::InteractionStreamRequestResolver(
    ResolvePlaneInteractionFn resolve_plane_interaction,
    ResolveRequestSkillsFn resolve_request_skills)
    : resolve_plane_interaction_(std::move(resolve_plane_interaction)),
      resolve_request_skills_(std::move(resolve_request_skills)) {}

InteractionStreamResolutionResult InteractionStreamRequestResolver::Resolve(
    const std::string& db_path,
    const std::string& plane_name,
    const std::string& request_body,
    const std::string& request_id) const {
  const InteractionContractResponder responder;
  const auto build_standalone_error =
      [&](int status_code,
          const std::string& code,
          const std::string& message,
          bool retryable,
          const std::optional<std::string>& reason = std::nullopt,
          const std::optional<std::string>& served_model_name = std::nullopt,
          const std::optional<std::string>& active_model_id = std::nullopt,
          const nlohmann::json& details = nlohmann::json::object()) {
        return InteractionStreamResolutionResult{
            InteractionJsonResponseSpec{
                status_code,
                responder.BuildStandaloneErrorPayload(
                    request_id,
                    code,
                    message,
                    retryable,
                    plane_name,
                    reason,
                    served_model_name,
                    active_model_id,
                    details),
            },
            std::nullopt,
        };
      };
  PlaneInteractionResolution resolution;
  InteractionRequestContext request_context;
  try {
    const InteractionRequestValidator validator;
    const auto build_plane_error =
        [&](int status_code,
            const std::string& code,
            const std::string& message,
            bool retryable,
            const nlohmann::json& details = nlohmann::json::object()) {
          return InteractionStreamResolutionResult{
              InteractionJsonResponseSpec{
                  status_code,
                  responder.BuildPlaneErrorPayload(
                      resolution, request_id, code, message, retryable, details),
              },
              std::nullopt,
          };
        };
    resolution = resolve_plane_interaction_(db_path, plane_name);
    // A multi-model plane serves the request with the model of the requested
    // profile, or with the model that the request names.
    if (const auto member_plane = naim::ResolveModelMemberPlane(
            resolution.desired_state, nlohmann::json::parse(request_body, nullptr, false));
        !member_plane.empty()) {
      resolution = resolve_plane_interaction_(db_path, member_plane);
    }
    if (!resolution.status_payload.value("interaction_enabled", false)) {
      return build_plane_error(
          409,
          "interaction_disabled",
          "interaction is available only for plane_mode=llm",
          false);
    }
    if (resolution.NoReadyReplicas()) {
      return build_plane_error(503, "no_ready_replicas",
                               "no inference replicas are ready", true);
    }
    if (!resolution.CanServe()) {
      return build_plane_error(
          409,
          "plane_not_ready",
          "plane interaction target is not ready",
          true);
    }
    request_context.request_id = request_id;
    if (const auto validation_error = validator.ValidateAndNormalizeRequest(
            resolution,
            validator.ParsePayload(request_body),
            &request_context)) {
      return build_plane_error(
          validation_error->code == "model_mismatch" ? 409 : 400,
          validation_error->code,
          validation_error->message,
          validation_error->retryable,
          validation_error->details);
    }
    if (const auto error =
            SelectInteractionProfile(resolution, request_context.payload))
      return build_plane_error(400, error->code, error->message, false);
    if (const auto validation_error =
            resolve_request_skills_(resolution, &request_context)) {
      return build_plane_error(
          validation_error->code == "model_mismatch" ||
                  validation_error->code == "skills_disabled" ||
                  validation_error->code == "skills_not_ready"
              ? 409
              : 400,
          validation_error->code,
          validation_error->message,
          validation_error->retryable,
          validation_error->details);
    }
  } catch (const nlohmann::json::exception& error) {
    return build_standalone_error(
        400, "malformed_request", error.what(), false);
  } catch (const ControllerTransportError &error) {
    return build_standalone_error(503, "plane_transport_unavailable",
                                  error.what(), true);
  } catch (const std::exception &error) {
    return build_standalone_error(
        404, "plane_not_found", error.what(), false);
  }

  const auto policy = InteractionCompletionPolicySupport{}.ResolvePolicy(
      resolution.desired_state, request_context.payload);
  return InteractionStreamResolutionResult{
      std::nullopt,
      InteractionStreamSetup{plane_name, std::move(resolution),
                             std::move(request_context), policy},
  };
}

InteractionStreamSessionExecutor::InteractionStreamSessionExecutor(
    SessionReachedTargetLengthFn session_reached_target_length,
    CanCompleteOnNaturalStopFn can_complete_on_natural_stop,
    BuildContinuationPayloadFn build_continuation_payload)
    : session_reached_target_length_(std::move(session_reached_target_length)),
      can_complete_on_natural_stop_(std::move(can_complete_on_natural_stop)),
      build_continuation_payload_(std::move(build_continuation_payload)) {}

InteractionSessionResult InteractionStreamSessionExecutor::Execute(
    const std::string& request_id,
    const std::string& session_id,
    const std::string& plane_name,
    const PlaneInteractionResolution& resolution,
    const InteractionRequestContext& request_context,
    const ResolvedInteractionPolicy& resolved_policy,
    ExecuteStreamedSegmentFn execute_streamed_segment,
    SendEventFn send_event,
    SendDoneFn send_done) const {
  const InteractionCompletionPolicy& policy = resolved_policy.policy;
  const InteractionCompletionPolicySupport completion_policy_support;
  InteractionSessionResult session;
  session.skill_authoring = request_context.skill_authoring_notices;
  session.effective_completion_policy =
      completion_policy_support.DescribePolicy(resolved_policy);
  session.session_id = session_id;
  const auto session_started_at = std::chrono::steady_clock::now();
  const bool trace_enabled = IntermediateOutputEnabled(resolution);
  const InteractionSessionPresenter session_presenter;
  const InteractionStreamPresenter stream_presenter;
  const auto emit_trace = [&](const std::string& stage,
                              const std::string& status,
                              const std::string& summary,
                              const nlohmann::json& details = nlohmann::json::object()) {
    if (!trace_enabled) {
      return;
    }
    send_event(
        "trace_step",
        BuildTraceStep(
            request_id,
            session.session_id,
            stage,
            status,
            summary,
            details,
            session_started_at));
  };

  try {
    if (!send_event(
            "session_started",
            stream_presenter.BuildSessionStartedEvent(
                request_id,
                session.session_id,
                plane_name,
                resolution,
                request_context))) {
      throw std::runtime_error("failed to write session_started");
    }
    emit_trace(
        "session",
        "started",
        "Interaction session started",
        nlohmann::json{{"plane_name", plane_name}});

    PlaneSession plane = StartPlaneSession(
        request_context, [&](const nlohmann::json& event) {
          auto progress = event;
          progress["request_id"] = request_id;
          progress["session_id"] = session.session_id;
          progress["source"] = "runtime";
          if (!send_event("progress", progress)) {
            throw std::runtime_error("failed to write skill progress");
          }
        },
        true);
    const bool client_first = BeginPlaneSession(&plane, &session);
    nlohmann::json current_payload = plane.base_payload;
    for (int segment_index = 0; !client_first; ++segment_index) {
      ApplyPlaneTools(plane, &current_payload);
      if (!send_event(
              "segment_started",
              stream_presenter.BuildSegmentStartedEvent(
                  request_id, session.session_id, segment_index))) {
        throw std::runtime_error("failed to write segment_started");
      }
      emit_trace(
          "segment",
          "started",
          "Response segment started",
          nlohmann::json{{"segment_index", segment_index}});

      const StreamedInteractionSegmentResult segment =
          execute_streamed_segment(current_payload, segment_index);
      if (session.model.empty() && !segment.model.empty()) {
        session.model = segment.model;
      }
      const bool has_tool_calls = InteractionUpstreamEventParser{}.HasToolCalls(
          segment.assistant_message);
      if (!has_tool_calls && !plane.after_round &&
          IsDuplicateContinuationSegment(
              session.segments, segment.summary.text)) {
        session.completion_status = "completed";
        session.stop_reason = "duplicate_continuation_segment";
        break;
      }
      session.content += segment.cleaned_text;
      session.reasoning.Append(segment.reasoning);
      if (segment.assistant_message.is_object() &&
          !segment.assistant_message.empty()) {
        session.assistant_message = segment.assistant_message;
      }
      session.segments.push_back(segment.summary);
      session.total_prompt_tokens += segment.summary.prompt_tokens;
      session.total_completion_tokens += segment.summary.completion_tokens;
      session.total_tokens += segment.summary.total_tokens;
      session.total_latency_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - session_started_at)
              .count());
      session.final_finish_reason = segment.summary.finish_reason;
      session.marker_seen = session.marker_seen || segment.summary.marker_seen;
      session.context_compression_enabled = segment.context_compression_enabled;
      session.context_compression_status = segment.context_compression_status;
      session.dialog_estimate_before = segment.dialog_estimate_before;
      session.dialog_estimate_after = segment.dialog_estimate_after;
      session.context_compression_ratio = segment.context_compression_ratio;

      if (!send_event(
              "segment_complete",
              stream_presenter.BuildSegmentCompleteEvent(
                  request_id, session.session_id, segment_index, segment.summary))) {
        throw std::runtime_error("failed to write segment_complete");
      }
      emit_trace(
          "segment",
          "complete",
          "Response segment completed",
          nlohmann::json{
              {"segment_index", segment_index},
              {"finish_reason", segment.summary.finish_reason},
              {"latency_ms", segment.summary.latency_ms},
              {"total_tokens", segment.summary.total_tokens},
          });

      if (has_tool_calls) {
        if (RunPlaneRound(&plane, policy, &session)) {
          current_payload = plane.base_payload;
          continue;
        }
        if (session.completion_status == "in_progress") {
          session.completion_status = "completed";
          session.stop_reason = "tool_calls";
        }
        break;
      }
      plane.after_round = false;

      if (session.marker_seen &&
          session_reached_target_length_(policy, session.total_completion_tokens)) {
        session.completion_status = "completed";
        session.stop_reason = "semantic_completion_marker";
        break;
      }
      if (can_complete_on_natural_stop_(policy, segment.summary)) {
        session.completion_status = "completed";
        session.stop_reason = "natural_stop";
        break;
      }
      if (completion_policy_support.ShouldTreatLengthAsNaturalStop(
              policy, segment.summary)) {
        session.completion_status = "completed";
        session.stop_reason = "length_but_short_natural_stop";
        break;
      }
      if (session.total_completion_tokens >= policy.max_total_completion_tokens) {
        session.completion_status = "incomplete_due_to_limits";
        session.stop_reason = "max_total_completion_tokens_reached";
        break;
      }
      if (session.total_latency_ms >= policy.max_elapsed_time_ms) {
        session.completion_status = "incomplete_due_to_limits";
        session.stop_reason = "max_elapsed_time_ms_reached";
        break;
      }
      if (segment_index - PlaneRounds(plane) >= policy.max_continuations) {
        session.completion_status = "incomplete_due_to_limits";
        session.stop_reason = "max_continuations_reached";
        break;
      }

      session.continuation_count = segment_index + 1 - PlaneRounds(plane);
      if (!send_event(
              "continuation_started",
              stream_presenter.BuildContinuationStartedEvent(
                  request_id,
                  session.session_id,
                  session.continuation_count,
                  segment.summary))) {
        throw std::runtime_error("failed to write continuation_started");
      }
      emit_trace(
          "continuation",
          "started",
          "Continuation started",
          nlohmann::json{
              {"continuation_index", session.continuation_count},
              {"previous_finish_reason", segment.summary.finish_reason},
          });

      current_payload = build_continuation_payload_(
          plane.base_payload,
          session.content.substr(plane.round_text),
          policy,
          segment.summary.finish_reason != "length",
          session.total_completion_tokens);
    }

    if (session.completion_status == "in_progress") {
      session.completion_status = "failed";
      session.stop_reason = "session_state_unresolved";
    }
    ClosePlaneSession(plane, &session);
    emit_trace(
        "session",
        session.completion_status == "completed" ? "complete" : "incomplete",
        "Interaction session reached terminal state",
        nlohmann::json{
            {"completion_status", session.completion_status},
            {"stop_reason", session.stop_reason},
            {"latency_ms", session.total_latency_ms},
        });

    nlohmann::json session_payload = session_presenter.BuildSessionPayload(session);
    const InteractionRequestContractSupport request_contract_support;
    const auto skills_session_id =
        request_contract_support.RequestSkillsSessionId(request_context);
    session_payload["applied_skills"] =
        request_contract_support.RequestAppliedSkills(request_context);
    session_payload["skill_resolution_mode"] =
        request_contract_support.RequestSkillResolutionMode(request_context);
    session_payload["webgateway"] =
        request_contract_support.RequestBrowsingSummary(request_context);
    session_payload["skills_session_id"] =
        skills_session_id.has_value()
            ? nlohmann::json(*skills_session_id)
            : nlohmann::json(nullptr);
    std::optional<nlohmann::json> parsed_structured_output = std::nullopt;
    if (request_context.structured_output_json) {
      if (session.completion_status != "completed") {
        LogStructuredOutputFailure(
            "structured_output_truncated", resolution, request_context, session, {});
        send_event(
            "session_failed",
            stream_presenter.BuildSessionFailedEvent(
                request_id,
                session.session_id,
                "structured_output_truncated",
                "structured output session ended before a valid JSON object was completed",
                true,
                session,
                std::optional<nlohmann::json>(session_payload)));
        send_event(
            "error",
            stream_presenter.BuildErrorEvent(
                request_id,
                "structured_output_truncated",
                "structured output session ended before a valid JSON object was completed",
                true,
                plane_name));
        send_done();
        return session;
      }
      parsed_structured_output =
          session_presenter.ParseStructuredOutputObject(session.content);
      if (!parsed_structured_output.has_value()) {
        const auto excerpt = session.content.size() > 512
                                 ? session.content.substr(0, 512) + "...[truncated]"
                                 : session.content;
        LogStructuredOutputFailure(
            "structured_output_malformed", resolution, request_context, session, excerpt);
        send_event(
            "session_failed",
            stream_presenter.BuildSessionFailedEvent(
                request_id,
                session.session_id,
                "structured_output_malformed",
                "structured output session did not produce a valid JSON object",
                true,
                session,
                std::optional<nlohmann::json>(session_payload)));
        send_event(
            "error",
            stream_presenter.BuildErrorEvent(
                request_id,
                "structured_output_malformed",
                "structured output session did not produce a valid JSON object",
                true,
                plane_name));
        send_done();
        return session;
      }
    }

    send_event(
        "session_complete",
        stream_presenter.BuildSessionCompleteEvent(
            resolution, request_id, session, session_payload, request_context));
    send_event(
        "complete",
        stream_presenter.BuildCompleteEvent(
            resolution,
            request_id,
            request_context,
            session,
            session_payload,
            parsed_structured_output));
    send_done();
    return session;
  } catch (const InteractionUpstreamHttpError& error) {
    send_event(
        "session_failed",
        stream_presenter.BuildSessionFailedEvent(
            request_id,
            session.session_id,
            error.code(),
            error.user_message(),
            error.retryable(),
            session,
            std::nullopt,
            error.details()));
    auto failure = stream_presenter.BuildErrorEvent(
        request_id, error.code(), error.user_message(), error.retryable(),
        plane_name, error.details());
    failure["error"]["http_status"] = error.status_code();
    send_event("error", failure);
    send_done();
    return session;
  } catch (const std::exception& error) {
    const InteractionRuntimeTextSupport runtime_text_support;
    const bool timeout_like =
        runtime_text_support.IsTimeoutLikeError(error.what());
    send_event(
        "session_failed",
        stream_presenter.BuildSessionFailedEvent(
            request_id,
            session.session_id,
            timeout_like ? "upstream_timeout" : "stream_session_failed",
            error.what(),
            true,
            session));
    send_event(
        "error",
        stream_presenter.BuildErrorEvent(
            request_id,
            timeout_like ? "upstream_timeout" : "stream_session_failed",
            error.what(),
            true,
            plane_name));
    send_done();
    return session;
  }
}

InteractionStreamSegmentExecutor::InteractionStreamSegmentExecutor(
    BuildInteractionUpstreamBodyFn build_interaction_upstream_body,
    OpenStreamingRequestFn open_streaming_request,
    SendFallbackRequestFn send_fallback_request,
    SanitizeInteractionTextFn sanitize_interaction_text,
    ExtractInteractionUsageFn extract_interaction_usage,
    ExtractInteractionTextFn extract_interaction_text,
    ExtractInteractionFinishReasonFn extract_interaction_finish_reason)
    : build_interaction_upstream_body_(
          std::move(build_interaction_upstream_body)),
      open_streaming_request_(std::move(open_streaming_request)),
      send_fallback_request_(std::move(send_fallback_request)),
      sanitize_interaction_text_(std::move(sanitize_interaction_text)),
      extract_interaction_usage_(std::move(extract_interaction_usage)),
      extract_interaction_text_(std::move(extract_interaction_text)),
      extract_interaction_finish_reason_(
          std::move(extract_interaction_finish_reason)) {}

StreamedInteractionSegmentResult InteractionStreamSegmentExecutor::Execute(
    const PlaneInteractionResolution &resolution,
    const InteractionRequestContext &request_context,
    const ResolvedInteractionPolicy &resolved_policy,
    const std::string &session_id, const std::string &request_id,
    const nlohmann::json &payload, int segment_index, SendDeltaFn send_delta,
    SendEventFn send_event, std::function<bool()> context_acknowledged) const {
  if (payload.value("reasoning_mode", nlohmann::json{}) != "auto")
    return ExecuteAttempt(resolution, request_context, resolved_policy,
                          session_id, request_id, payload, segment_index,
                          send_delta, send_event, context_acknowledged, 0);
  // The modes differ only in the reasoning budget: the prompt and the
  // reasoning effort are the same. Thus auto runs one request with the high
  // budget and reports the raise when the reasoning passes the standard
  // budget. An earlier design stopped at the standard budget and ran the
  // whole request again with high; that lost the reasoning of the first
  // attempt (about 17 s of decode on gpu01, 2026-11-30).
  auto mode_payload = payload;
  mode_payload["reasoning_mode"] = "high";
  const auto &interaction = resolution.desired_state.interaction;
  const int raise_after = interaction && interaction->reasoning
                              ? std::max(1, interaction->reasoning->standard)
                              : 0;
  return ExecuteAttempt(resolution, request_context, resolved_policy,
                        session_id, request_id, mode_payload, segment_index,
                        send_delta, send_event, context_acknowledged,
                        raise_after);
}

StreamedInteractionSegmentResult
InteractionStreamSegmentExecutor::ExecuteAttempt(
    const PlaneInteractionResolution &resolution,
    const InteractionRequestContext &request_context,
    const ResolvedInteractionPolicy &resolved_policy,
    const std::string &session_id, const std::string &request_id,
    const nlohmann::json &payload, int segment_index, SendDeltaFn send_delta,
    SendEventFn send_event, std::function<bool()> context_acknowledged,
    int raise_after_reasoning_deltas) const {
  const InteractionCompletionPolicy& policy = resolved_policy.policy;
  const InteractionModelIdentityBuilder model_identity_builder;
  const InteractionTextPostProcessor text_post_processor;
  const naim::runtime::ModelIdentity model_identity =
      model_identity_builder.BuildRuntimePreferred(resolution);
  const InteractionRuntimeTextSupport runtime_text_support;
  const InteractionUpstreamEventParser upstream_event_parser;
  StreamedInteractionSegmentResult result;
  result.summary.index = segment_index;
  result.summary.continuation_index = segment_index;
  const auto segment_started_at = std::chrono::steady_clock::now();
  std::chrono::steady_clock::duration response_parse_time{};
  std::chrono::steady_clock::duration stream_read_time{};
  nlohmann::json observed_model_metrics;
  const auto parse_response = [&](const std::string &data) {
    const auto started_at = std::chrono::steady_clock::now();
    nlohmann::json parsed;
    try {
      parsed = nlohmann::json::parse(data);
    } catch (...) {
      response_parse_time += std::chrono::steady_clock::now() - started_at;
      throw;
    }
    response_parse_time += std::chrono::steady_clock::now() - started_at;
    MergeInteractionModelMetrics(observed_model_metrics,
                                 ReadInteractionModelMetrics(parsed));
    return parsed;
  };
  const auto record_response_metrics = [&] {
    result.summary.response_parse_ms =
        static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                             response_parse_time)
                             .count());
    result.summary.stream_read_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(stream_read_time)
            .count());
    result.summary.model_metrics = observed_model_metrics;
  };

  const bool trace_enabled = IntermediateOutputEnabled(resolution);
  const bool reasoning_trace = InteractionReasoningTrace::Requested(
      resolution.desired_state, request_context.payload);
  const auto emit_trace = [&](const std::string& stage,
                              const std::string& status,
                              const std::string& summary,
                              const nlohmann::json& details = nlohmann::json::object()) {
    if (!trace_enabled) {
      return;
    }
    send_event(
        "trace_step",
        BuildTraceStep(
            request_id,
            session_id,
            stage,
            status,
            summary,
            details,
            segment_started_at));
  };
  const auto mark_first_delta = [&]() {
    if (result.summary.stream_first_delta_ms == 0) {
      result.summary.stream_first_delta_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - segment_started_at)
              .count());
    }
  };

  const auto flush_fallback_response =
      [&](const nlohmann::json& fallback_payload,
          bool assign_only = false) -> std::optional<StreamedInteractionSegmentResult> {
        bool marker_seen_in_fallback = false;
        result.assistant_message =
            upstream_event_parser.ExtractAssistantMessage(fallback_payload);
        // The fallback response replaces partial stream reasoning.
        result.reasoning = InteractionReasoningTrace{};
        const std::string fallback_reasoning =
            InteractionReasoningTrace::Take(&result.assistant_message);
        if (reasoning_trace) {
          result.reasoning.Append(fallback_reasoning);
        }
        const bool has_tool_calls =
            upstream_event_parser.HasToolCalls(result.assistant_message);
        const std::string fallback_text = request_context.structured_output_json
                                              ? text_post_processor.ExtractMachineContractText(
                                                    fallback_payload)
                                              : text_post_processor.RemoveCompletionMarkers(
                                                    naim::runtime::ModelAdapter::SanitizeVisibleText(
                                                        extract_interaction_text_(fallback_payload),
                                                        model_identity),
                                                    policy.completion_marker,
                                                    &marker_seen_in_fallback);
        if (!fallback_text.empty()) {
          if (!assign_only) {
            if (!send_delta(
                    fallback_payload.value("model", std::string{}),
                    fallback_text)) {
              throw std::runtime_error(
                  "failed to write downstream fallback delta");
            }
          }
          result.cleaned_text = fallback_text;
        }
        if (result.assistant_message.is_object() &&
            !result.assistant_message.empty() && !has_tool_calls) {
          result.assistant_message["content"] = result.cleaned_text;
        }
        const nlohmann::json usage =
            extract_interaction_usage_(fallback_payload);
        const auto segment_finished_at = std::chrono::steady_clock::now();
        result.summary.text = result.cleaned_text;
        result.summary.finish_reason =
            extract_interaction_finish_reason_(fallback_payload);
        result.summary.prompt_tokens = usage.value("prompt_tokens", 0);
        result.summary.completion_tokens = usage.value("completion_tokens", 0);
        result.summary.total_tokens = usage.value("total_tokens", 0);
        result.summary.latency_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                segment_finished_at - segment_started_at)
                .count());
        record_response_metrics();
        result.summary.marker_seen = marker_seen_in_fallback;
        if (result.model.empty()) {
          result.model = fallback_payload.value("model", std::string{});
        }
        return result;
      };

  const auto run_non_stream_fallback =
      [&](bool assign_only =
              false) -> std::optional<StreamedInteractionSegmentResult> {
    if (ProvidedContextPolicy{}.IsProvidedOnly(payload))
      return std::nullopt;
    // A public stream is one attempt. A retry could duplicate a delivered draft or tool call.
    if (resolution.desired_state.interaction &&
        resolution.desired_state.interaction->response_protocol == "public-v1")
      return std::nullopt;

    emit_trace(
        "upstream",
        "fallback",
        "Sending non-stream interaction request",
        nlohmann::json{{"segment_index", segment_index}});
    const auto prompt_build_started_at = std::chrono::steady_clock::now();
    const std::string fallback_body = build_interaction_upstream_body_(
        resolution,
        payload,
        false,
        resolved_policy,
        request_context.structured_output_json);
    const auto prompt_build_finished_at = std::chrono::steady_clock::now();
    result.summary.prompt_build_ms += static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            prompt_build_finished_at - prompt_build_started_at)
            .count());
    const auto upstream_request_started_at = std::chrono::steady_clock::now();
    const InteractionUpstreamResponse fallback = send_fallback_request_(
        resolution,
        *resolution.target,
        request_id,
        fallback_body);
    const auto upstream_request_finished_at = std::chrono::steady_clock::now();
    result.summary.upstream_request_ms += static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            upstream_request_finished_at - upstream_request_started_at)
            .count());
    if (fallback.status_code != 200 || fallback.body.empty()) {
      emit_trace(
          "upstream",
          "failed",
          "Non-stream interaction request did not return a usable response",
          nlohmann::json{
              {"segment_index", segment_index},
              {"status_code", fallback.status_code},
          });
      return std::nullopt;
    }
    auto fallback_result =
        flush_fallback_response(parse_response(fallback.body), assign_only);
    if (!fallback_result.has_value()) {
      return std::nullopt;
    }
    fallback_result->summary.dispatch_queue_wait_ms =
        ParseIntHeader(fallback.headers, "x-naim-dispatch-queue-wait-ms", 0);
    fallback_result->context_compression_enabled = ParseBoolHeader(
        fallback.headers, "x-naim-context-compression-enabled", false);
    fallback_result->context_compression_status = FindHeaderValue(
                                                      fallback.headers,
                                                      "x-naim-context-compression-status")
                                                      .value_or("none");
    fallback_result->dialog_estimate_before = ParseIntHeader(
        fallback.headers, "x-naim-dialog-estimate-before", 0);
    fallback_result->dialog_estimate_after = ParseIntHeader(
        fallback.headers, "x-naim-dialog-estimate-after", 0);
    fallback_result->context_compression_ratio = ParseDoubleHeader(
        fallback.headers, "x-naim-context-compression-ratio", 1.0);
    emit_trace(
        "upstream",
        "complete",
        "Non-stream interaction response received",
        nlohmann::json{
            {"segment_index", segment_index},
            {"status_code", fallback.status_code},
            {"latency_ms", fallback_result->summary.latency_ms},
        });
    return fallback_result;
  };

  try {
    if (!send_event("progress",
                    nlohmann::json{{"request_id", request_id},
                                   {"source", "runtime"},
                                   {"phase", "model"},
                                   {"segment_index", segment_index}}))
      throw std::runtime_error("public progress delivery failed");
    emit_trace(
        "upstream",
        "started",
        "Opening streaming interaction request",
        nlohmann::json{{"segment_index", segment_index}});
    const auto prompt_build_started_at = std::chrono::steady_clock::now();
    const std::string upstream_body = build_interaction_upstream_body_(
        resolution,
        payload,
        true,
        resolved_policy,
        request_context.structured_output_json);
    const auto prompt_build_finished_at = std::chrono::steady_clock::now();
    result.summary.prompt_build_ms += static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            prompt_build_finished_at - prompt_build_started_at)
            .count());
    const auto upstream_request_started_at = std::chrono::steady_clock::now();
    InteractionStreamingUpstreamConnection stream = open_streaming_request_(
        resolution, *resolution.target, request_id, upstream_body);
    result.summary.dispatch_queue_wait_ms =
        ParseIntHeader(stream.headers, "x-naim-dispatch-queue-wait-ms", 0);
    if (ProvidedContextPolicy{}.IsProvidedOnly(payload)) {
      try {
        if (FindHeaderValue(stream.headers, "x-naim-context-mode")
                .value_or("") != "provided_only")
          throw std::runtime_error(
              "The inference stream did not confirm provided context");
        if (context_acknowledged && !context_acknowledged())
          throw std::runtime_error("The provided-context client disconnected");
      } catch (...) {
        if (stream.close)
          stream.close();
        throw;
      }
    }
    const auto upstream_request_finished_at = std::chrono::steady_clock::now();
    result.summary.upstream_request_ms += static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            upstream_request_finished_at - upstream_request_started_at)
            .count());
    result.context_compression_enabled = ParseBoolHeader(
        stream.headers, "x-naim-context-compression-enabled", false);
    result.context_compression_status = FindHeaderValue(
                                            stream.headers,
                                            "x-naim-context-compression-status")
                                            .value_or("none");
    result.dialog_estimate_before = ParseIntHeader(
        stream.headers, "x-naim-dialog-estimate-before", 0);
    result.dialog_estimate_after = ParseIntHeader(
        stream.headers, "x-naim-dialog-estimate-after", 0);
    result.context_compression_ratio = ParseDoubleHeader(
        stream.headers, "x-naim-context-compression-ratio", 1.0);
    emit_trace(
        "upstream",
        "stream_open",
        "Streaming interaction connection opened",
        nlohmann::json{
            {"segment_index", segment_index},
            {"context_compression", result.context_compression_status},
        });
    const auto close_stream = [&]() {
      if (stream.close) {
        stream.close();
        stream.close = nullptr;
      }
    };

    try {
      CompletionMarkerFilterState filter_state;
      nlohmann::json complete_payload = nlohmann::json::object();
      nlohmann::json accumulated_tool_calls = nlohmann::json::array();
      // public-v1 reads the tool deltas itself and never sends them.
      const bool hide_plane_tool_deltas =
          request_context.plane_tools != nullptr &&
          !(resolution.desired_state.interaction &&
            resolution.desired_state.interaction->response_protocol == "public-v1");
      PlaneToolDeltaFilter plane_tool_delta_filter;
      bool saw_complete = false;
      bool upstream_stream_finished = false;
      std::string openai_stream_raw_text;
      std::string openai_stream_emitted_text;
      std::size_t reasoning_streamed_bytes = 0;
      int reasoning_deltas = 0;
      std::string transport_buffer = std::move(stream.initial_body);
      std::string sse_buffer;
      if (!stream.chunked_transfer) {
        sse_buffer = std::move(transport_buffer);
      }

      const auto emit_openai_stream_progress =
          [&](const std::string& model_name, bool final_flush) {
            std::string visible_text = openai_stream_raw_text;
            if (!request_context.structured_output_json) {
              bool marker_seen = false;
              visible_text = text_post_processor.RemoveCompletionMarkers(
                  visible_text,
                  policy.completion_marker,
                  &marker_seen);
              filter_state.marker_seen = filter_state.marker_seen || marker_seen;
              visible_text = sanitize_interaction_text_(std::move(visible_text));
              visible_text = naim::runtime::ModelAdapter::SanitizeVisibleText(
                  std::move(visible_text), model_identity);
            }
            if (visible_text.empty()) {
              return;
            }
            if (visible_text.size() < openai_stream_emitted_text.size() ||
                visible_text.compare(
                    0,
                    openai_stream_emitted_text.size(),
                    openai_stream_emitted_text) != 0) {
              if (!final_flush || !openai_stream_emitted_text.empty()) {
                return;
              }
            }
            const std::string delta =
                visible_text.substr(openai_stream_emitted_text.size());
            if (delta.empty()) {
              return;
            }
            openai_stream_emitted_text = visible_text;
            result.cleaned_text += delta;
            mark_first_delta();
            if (!send_delta(model_name, delta)) {
              throw std::runtime_error("failed to write downstream delta");
            }
          };

      const auto handle_frame = [&](const InteractionSseFrame& frame) {
        if (frame.data == "[DONE]") {
          emit_openai_stream_progress(result.model, true);
          if (!saw_complete) {
            complete_payload = nlohmann::json{
                {"model", result.model},
                {"finish_reason",
                 accumulated_tool_calls.empty() ? "stop" : "tool_calls"},
                {"usage",
                 nlohmann::json{
                     {"prompt_tokens", 0},
                     {"completion_tokens", 0},
                     {"total_tokens", 0},
                 }},
            };
            saw_complete = true;
          }
          return false;
        }
        if (frame.event_name == "message") {
          if (frame.data.empty()) {
            return true;
          }
          const nlohmann::json chunk_payload = parse_response(frame.data);
          if (result.model.empty()) {
            result.model = chunk_payload.value("model", std::string{});
          }
          if (chunk_payload.contains("choices") &&
              chunk_payload.at("choices").is_array() &&
              !chunk_payload.at("choices").empty()) {
            const nlohmann::json& choice = chunk_payload.at("choices").at(0);
            std::string delta_text;
            if (choice.contains("delta") && choice.at("delta").is_object()) {
              const nlohmann::json& delta = choice.at("delta");
              if (reasoning_trace) {
                const std::string reasoning_text =
                    InteractionReasoningTrace::Text(delta);
                result.reasoning.Append(reasoning_text);
                // The client shows the reasoning while it runs, in the
                // same bound as the terminal trace.
                if (!reasoning_text.empty() &&
                    reasoning_streamed_bytes < InteractionReasoningTrace::kMaxBytes) {
                  reasoning_streamed_bytes += reasoning_text.size();
                  if (!send_event("reasoning",
                                  nlohmann::json{
                                      {"request_id", request_id},
                                      {"session_id", session_id},
                                      {"segment_index", segment_index},
                                      {"delta", reasoning_text}}))
                    throw std::runtime_error(
                        "failed to write downstream reasoning delta");
                }
              }
              // The engine streams one reasoning delta for each token.
              if (raise_after_reasoning_deltas > 0 &&
                  !result.summary.reasoning_raised &&
                  !InteractionReasoningTrace::Text(delta).empty() &&
                  ++reasoning_deltas >= raise_after_reasoning_deltas) {
                result.summary.reasoning_raised = true;
                if (!send_event("progress",
                                nlohmann::json{{"request_id", request_id},
                                               {"source", "runtime"},
                                               {"phase", "model"},
                                               {"segment_index", segment_index},
                                               {"reasoning_mode", "high"},
                                               {"reasoning_raised", true}}))
                  throw std::runtime_error("public progress delivery failed");
              }
              if (delta.contains("content")) {
                const nlohmann::json& content = delta.at("content");
                if (content.is_string()) {
                  delta_text = content.get<std::string>();
                } else if (content.is_array()) {
                  for (const auto& part : content) {
                    if (part.is_object() && part.contains("text") &&
                        part.at("text").is_string()) {
                      delta_text += part.at("text").get<std::string>();
                    }
                  }
                }
              }
              if (delta.contains("tool_calls") &&
                  delta.at("tool_calls").is_array()) {
                upstream_event_parser.MergeToolCallDeltas(
                    &accumulated_tool_calls, delta.at("tool_calls"));
                mark_first_delta();
                // The client never sees the calls of plane tools.
                const auto visible_tool_calls =
                    hide_plane_tool_deltas
                        ? plane_tool_delta_filter.Filter(delta.at("tool_calls"))
                        : delta.at("tool_calls");
                if (!visible_tool_calls.empty() &&
                    !send_event(
                        "delta",
                        nlohmann::json{
                            {"request_id", request_id},
                            {"session_id", session_id},
                            {"segment_index", segment_index},
                            {"continuation_index", segment_index},
                            {"model", chunk_payload.value("model", std::string{})},
                            {"delta", ""},
                            {"tool_calls", visible_tool_calls},
                        })) {
                  throw std::runtime_error(
                      "failed to write downstream tool-call delta");
                }
              }
            }
            openai_stream_raw_text += delta_text;
            emit_openai_stream_progress(
                chunk_payload.value("model", std::string{}), false);
            if (choice.contains("finish_reason") &&
                !choice.at("finish_reason").is_null()) {
              emit_openai_stream_progress(
                  chunk_payload.value("model", std::string{}), true);
              complete_payload = nlohmann::json{
                  {"model", chunk_payload.value("model", std::string{})},
                  {"finish_reason",
                   choice.value("finish_reason", std::string{"stop"})},
                  {"usage", extract_interaction_usage_(chunk_payload)},
              };
              saw_complete = true;
            }
          }
          if (chunk_payload.contains("usage") &&
              chunk_payload.at("usage").is_object()) {
            complete_payload["usage"] =
                extract_interaction_usage_(chunk_payload);
          }
          return true;
        }
        if (frame.event_name == "delta") {
          if (frame.data.empty()) {
            return true;
          }
          const nlohmann::json delta_payload = parse_response(frame.data);
          const std::string filtered = request_context.structured_output_json
                                           ? delta_payload.value("delta", std::string{})
                                           : text_post_processor.ConsumeCompletionMarkerFilteredChunk(
                                                 filter_state,
                                                 delta_payload.value("delta", std::string{}),
                                                 policy.completion_marker,
                                                 false);
          if (!filtered.empty()) {
            result.cleaned_text += filtered;
            mark_first_delta();
            if (!send_delta(
                    delta_payload.value("model", std::string{}), filtered)) {
              throw std::runtime_error("failed to write downstream delta");
            }
          }
          return true;
        }
        if (frame.event_name == "complete") {
          complete_payload = parse_response(frame.data);
          saw_complete = true;
          return true;
        }
        if (frame.event_name == "trace_step") {
          if (frame.data.empty() || !trace_enabled) {
            return true;
          }
          nlohmann::json upstream_trace = parse_response(frame.data);
          if (!upstream_trace.is_object()) {
            return true;
          }
          upstream_trace["request_id"] = request_id;
          upstream_trace["session_id"] = session_id;
          upstream_trace["segment_index"] = segment_index;
          send_event("trace_step", upstream_trace);
          return true;
        }
        if (frame.event_name == "error") {
          const nlohmann::json error_payload = parse_response(frame.data);
          throw std::runtime_error(error_payload.value(
              "message", std::string{"upstream stream error"}));
        }
        return true;
      };

      const auto drain_frames = [&](bool final_chunk) {
        if (stream.chunked_transfer && !upstream_stream_finished) {
          upstream_event_parser.DecodeAvailableChunkedHttpBody(
              transport_buffer, &sse_buffer, &upstream_stream_finished);
        }
        if (final_chunk && !sse_buffer.empty()) {
          sse_buffer.append("\n\n");
        }
        InteractionSseFrame frame;
        while (upstream_event_parser.TryConsumeSseFrame(sse_buffer, &frame)) {
          if (!handle_frame(frame)) {
            return false;
          }
        }
        return true;
      };

      while (drain_frames(false)) {
        if (stream.chunked_transfer && upstream_stream_finished) {
          drain_frames(true);
          break;
        }
        const auto read_started_at = std::chrono::steady_clock::now();
        const std::string chunk =
            stream.read_next_chunk ? stream.read_next_chunk() : std::string{};
        stream_read_time += std::chrono::steady_clock::now() - read_started_at;
        if (chunk.empty()) {
          drain_frames(true);
          break;
        }
        if (stream.chunked_transfer) {
          transport_buffer += chunk;
        } else {
          sse_buffer += chunk;
        }
      }

      const std::string final_filtered = request_context.structured_output_json
                                             ? std::string{}
                                             : text_post_processor.ConsumeCompletionMarkerFilteredChunk(
                                                   filter_state,
                                                   std::string{},
                                                   policy.completion_marker,
                                                   true);
      if (!final_filtered.empty()) {
        result.cleaned_text += final_filtered;
        mark_first_delta();
        if (!send_delta(std::string{}, final_filtered)) {
          throw std::runtime_error("failed to flush downstream delta");
        }
      }

      if (!saw_complete) {
        if (!resolution.target->route_via_hostd_proxy &&
            runtime_text_support.IsBlank(result.cleaned_text)) {
          if (const auto fallback = run_non_stream_fallback();
              fallback.has_value()) {
            close_stream();
            return *fallback;
          }
        }
        if (!saw_complete && !runtime_text_support.IsBlank(result.cleaned_text)) {
          complete_payload = nlohmann::json{
              {"model", result.model},
              {"finish_reason", "length"},
              {"usage",
               nlohmann::json{
                   {"prompt_tokens", 0},
                   {"completion_tokens", 0},
                   {"total_tokens", 0},
               }},
          };
          saw_complete = true;
        }
        if (!saw_complete) {
          throw std::runtime_error(
              "upstream interaction stream ended without completion event");
        }
      }

      if (hide_plane_tool_deltas) {
        // Calls that the filter still held at the end of the stream.
        if (const auto held = plane_tool_delta_filter.Flush(); !held.empty() &&
            !send_event("delta", nlohmann::json{{"request_id", request_id},
                                                {"session_id", session_id},
                                                {"segment_index", segment_index},
                                                {"continuation_index", segment_index},
                                                {"model", result.model},
                                                {"delta", ""},
                                                {"tool_calls", held}})) {
          throw std::runtime_error("failed to write downstream tool-call delta");
        }
      }
      const auto segment_finished_at = std::chrono::steady_clock::now();
      const nlohmann::json usage =
          complete_payload.value("usage", nlohmann::json::object());
      result.summary.text = result.cleaned_text;
      result.summary.finish_reason =
          complete_payload.value("finish_reason", std::string{"stop"});
      result.summary.prompt_tokens = usage.value("prompt_tokens", 0);
      result.summary.completion_tokens = usage.value("completion_tokens", 0);
      result.summary.total_tokens = usage.value("total_tokens", 0);
      result.summary.latency_ms = complete_payload.value(
          "latency_ms",
          static_cast<int>(
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  segment_finished_at - segment_started_at)
                  .count()));
      record_response_metrics();
      result.summary.marker_seen = filter_state.marker_seen;
      if (!accumulated_tool_calls.empty()) {
        result.assistant_message = nlohmann::json{
            {"role", "assistant"},
            {"content",
             result.cleaned_text.empty() ? nlohmann::json(nullptr)
                                         : nlohmann::json(result.cleaned_text)},
            {"tool_calls", accumulated_tool_calls},
        };
      } else if (!result.cleaned_text.empty()) {
        result.assistant_message = nlohmann::json{
            {"role", "assistant"},
            {"content", result.cleaned_text},
        };
      }
      if (result.model.empty()) {
        result.model = complete_payload.value("model", std::string{});
      }
      emit_trace(
          "upstream",
          "complete",
          "Streaming interaction response completed",
          nlohmann::json{
              {"segment_index", segment_index},
              {"finish_reason", result.summary.finish_reason},
              {"latency_ms", result.summary.latency_ms},
          });
      close_stream();
      return result;
    } catch (...) {
      close_stream();
      throw;
    }
  } catch (...) {
    if (!resolution.target->route_via_hostd_proxy &&
        runtime_text_support.IsBlank(result.cleaned_text)) {
      try {
        if (const auto fallback = run_non_stream_fallback();
            fallback.has_value()) {
          return *fallback;
        }
      } catch (...) {
      }
    }
    throw;
  }
}

InteractionPlaneResolver::InteractionPlaneResolver(
    const ControllerNodeNames& nodes,
    const DirectRuntimeRoutes& direct_runtime,
    FindInferInstanceNameFn find_infer_instance_name,
    ParseInstanceRuntimeStatusesFn parse_instance_runtime_statuses,
    ObservationMatchesPlaneFn observation_matches_plane,
    BuildPlaneScopedRuntimeStatusFn build_plane_scoped_runtime_status,
    ParseInteractionTargetFn parse_interaction_target,
    ResolvePlaneLocalInteractionTargetFn resolve_plane_local_interaction_target,
    CountReadyWorkerMembersFn count_ready_worker_members,
    ProbeControllerTargetOkFn probe_controller_target_ok,
    DescribeUnsupportedControllerLocalRuntimeFn
        describe_unsupported_controller_local_runtime,
    const TelemetryLiveStore* telemetry)
    : nodes_(nodes),
      direct_runtime_(direct_runtime),
      find_infer_instance_name_(std::move(find_infer_instance_name)),
      parse_instance_runtime_statuses_(std::move(parse_instance_runtime_statuses)),
      observation_matches_plane_(std::move(observation_matches_plane)),
      build_plane_scoped_runtime_status_(std::move(build_plane_scoped_runtime_status)),
      parse_interaction_target_(std::move(parse_interaction_target)),
      resolve_plane_local_interaction_target_(
          std::move(resolve_plane_local_interaction_target)),
      count_ready_worker_members_(std::move(count_ready_worker_members)),
      probe_controller_target_ok_(std::move(probe_controller_target_ok)),
      describe_unsupported_controller_local_runtime_(
          std::move(describe_unsupported_controller_local_runtime)),
      telemetry_(telemetry) {}

naim::HostObservation InteractionPlaneResolver::ObservationWithPlaneInstances(
    naim::ControllerStore& store,
    const naim::DesiredState& desired_state,
    const naim::HostObservation& primary_observation) const {
  // Each hostd reports only the instances of its own node. A plane with workers
  // on several nodes needs all of them for the replica group summary.
  std::map<std::string, std::set<std::string>> other_node_instances;
  for (const auto& instance : desired_state.instances) {
    if (instance.plane_name == desired_state.plane_name && !instance.node_name.empty() &&
        instance.node_name != primary_observation.node_name) {
      other_node_instances[instance.node_name].insert(instance.name);
    }
  }
  if (other_node_instances.empty()) {
    return primary_observation;
  }
  auto statuses = parse_instance_runtime_statuses_(primary_observation);
  std::set<std::string> known;
  for (const auto& status : statuses) {
    known.insert(status.instance_name);
  }
  for (const auto& [node_name, instance_names] : other_node_instances) {
    const auto observation = store.LoadHostObservation(node_name);
    if (!observation.has_value()) {
      continue;
    }
    for (auto& status : parse_instance_runtime_statuses_(*observation)) {
      if (instance_names.count(status.instance_name) > 0 &&
          known.insert(status.instance_name).second) {
        statuses.push_back(std::move(status));
      }
    }
  }
  naim::HostObservation merged = primary_observation;
  merged.instance_runtime_json = naim::SerializeRuntimeStatusListJson(statuses);
  return merged;
}

PlaneInteractionResolution InteractionPlaneResolver::Resolve(
    const std::string& db_path,
    const std::string& plane_name) const {
  naim::ControllerStore store(db_path);
  store.Initialize();

  const auto desired_state = store.LoadDesiredState(plane_name);
  if (!desired_state.has_value()) {
    throw std::runtime_error("plane '" + plane_name + "' not found");
  }
  PlaneInteractionResolution resolution;
  resolution.db_path = db_path;
  resolution.desired_state = *desired_state;
  resolution.plane_record = store.LoadPlane(plane_name);
  const std::string primary_node = desired_state->inference.primary_infer_node;
  const auto plane_local_interaction_target =
      resolve_plane_local_interaction_target_(*desired_state);
  bool observation_matches_plane = false;
  const auto infer_instance_name_opt = find_infer_instance_name_(*desired_state);
  if (!primary_node.empty()) {
    resolution.observation = store.LoadHostObservation(primary_node);
    bool infer_runtime_present = false;
    if (resolution.observation.has_value() && infer_instance_name_opt.has_value()) {
      const auto instance_statuses =
          parse_instance_runtime_statuses_(*resolution.observation);
      infer_runtime_present = std::any_of(
          instance_statuses.begin(),
          instance_statuses.end(),
          [&](const naim::RuntimeProcessStatus& status) {
            return status.instance_name == *infer_instance_name_opt;
          });
    }
    if (resolution.observation.has_value()) {
      try {
        observation_matches_plane =
            observation_matches_plane_(*resolution.observation, plane_name) ||
            infer_runtime_present;
      } catch (const std::exception&) {
        observation_matches_plane = infer_runtime_present;
      }
    }
    if (observation_matches_plane) {
      resolution.runtime_status = build_plane_scoped_runtime_status_(
          *desired_state,
          ObservationWithPlaneInstances(store, *desired_state, *resolution.observation));
    }
    if (!resolution.runtime_status.has_value() && observation_matches_plane &&
        !resolution.observation->runtime_status_json.empty()) {
      const auto observed_runtime = naim::DeserializeRuntimeStatusJson(
          resolution.observation->runtime_status_json);
      if (observed_runtime.plane_name == plane_name &&
          (!infer_instance_name_opt.has_value() ||
           observed_runtime.instance_name == *infer_instance_name_opt)) {
        resolution.runtime_status = observed_runtime;
      }
    }
    if (!resolution.observation && infer_instance_name_opt && nodes_.Contains(primary_node)) {
      LoadLocalGatewayStatus(*desired_state, *infer_instance_name_opt, resolution.runtime_status);
    }
    if (telemetry_ && infer_instance_name_opt) {
      RefreshReplicaHealth(*telemetry_, *desired_state, *infer_instance_name_opt,
                           resolution.runtime_status);
    }
    if (resolution.runtime_status.has_value() &&
        !plane_local_interaction_target.has_value()) {
      resolution.target = parse_interaction_target_(
          resolution.runtime_status->gateway_listen,
          desired_state->gateway.listen_port);
    }
  }

  if (plane_local_interaction_target.has_value()) {
    resolution.target = plane_local_interaction_target;
  }

  const bool llm_plane = desired_state->plane_mode == naim::PlaneMode::Llm;
  const bool running_plane =
      resolution.plane_record.has_value() && resolution.plane_record->state == "running";
  const PlaneSkillsService skills_service(nodes_);
  const bool skills_enabled = skills_service.IsEnabled(*desired_state);
  const auto skills_target = skills_service.ResolveTarget(*desired_state);
  // Do not probe the skills runtime while resolving the interaction target.
  // Request-time skill resolution performs the runtime health check only when
  // auto skills or explicit skill ids are actually requested.
  const bool skills_ready =
      skills_enabled && running_plane && skills_target.has_value();
  const auto skills_instance = std::find_if(
      desired_state->instances.begin(),
      desired_state->instances.end(),
      [](const naim::InstanceSpec& instance) {
        return instance.role == naim::InstanceRole::Skills;
      });
  const PlaneBrowsingService browsing_service(nodes_);
  const bool browsing_enabled = browsing_service.IsEnabled(*desired_state);
  const auto browsing_target = browsing_service.ResolveTarget(*desired_state);
  const bool browsing_ready =
      browsing_enabled && running_plane && browsing_target.has_value();
  const auto browsing_instance = std::find_if(
      desired_state->instances.begin(),
      desired_state->instances.end(),
      [](const naim::InstanceSpec& instance) {
        return instance.role == naim::InstanceRole::Browsing;
      });
  const bool data_parallel =
      naim::DataParallelEnabled(desired_state->inference);
  const bool hybrid_data_parallel =
      data_parallel &&
      desired_state->inference.data_parallel_lb_mode == naim::kDataParallelLbModeHybrid;
  int expected_worker_members =
      std::max(0, desired_state->worker_group.expected_workers);
  int ready_worker_members = count_ready_worker_members_(store, *desired_state);
  const bool managed = resolution.runtime_status &&
                       resolution.runtime_status->replica_health_managed;
  int expected_replica_groups =
      resolution.runtime_status.has_value() && resolution.runtime_status->replica_groups_expected > 0
          ? resolution.runtime_status->replica_groups_expected
          : naim::ExpectedReplicaGroupCount(
                desired_state->inference,
                desired_state->worker_group);
  if (!managed && ready_worker_members == 0 && resolution.runtime_status.has_value() &&
      resolution.runtime_status->inference_ready) {
    ready_worker_members = expected_worker_members;
  }
  if (!managed && hybrid_data_parallel) {
    const InteractionReplicaGroupSummaryBuilder replica_group_summary_builder;
    expected_replica_groups =
        resolution.runtime_status.has_value() && resolution.runtime_status->api_endpoints_expected > 0
            ? resolution.runtime_status->api_endpoints_expected
            : replica_group_summary_builder.CountExpectedHybridApiEndpoints(*desired_state);
  }
  int ready_replica_groups =
      resolution.runtime_status.has_value() ? resolution.runtime_status->replica_groups_ready : 0;
  const bool need_fallback_replica_counts =
      !resolution.runtime_status.has_value() ||
      (expected_replica_groups > 0 && ready_replica_groups == 0);
  if (!managed && need_fallback_replica_counts) {
    if (hybrid_data_parallel) {
      ready_replica_groups = std::min(expected_replica_groups, ready_worker_members);
    } else if (data_parallel) {
      ready_replica_groups =
          expected_worker_members > 0 ? ready_worker_members / expected_worker_members : 0;
      ready_replica_groups = std::min(expected_replica_groups, ready_replica_groups);
    } else if (expected_worker_members <= 0 ||
               ready_worker_members >= expected_worker_members) {
      ready_replica_groups = expected_replica_groups > 0 ? 1 : 0;
    }
  }
  // Use the same current topology for all three counters. The cached runtime
  // can still contain a startup failure after its replicas have become ready.
  int degraded_replica_groups = managed
      ? resolution.runtime_status->replica_groups_degraded
      : std::max(0, expected_replica_groups - ready_replica_groups);
  if (!managed && hybrid_data_parallel && resolution.runtime_status.has_value()) {
    if (resolution.runtime_status->api_endpoints_expected > 0) {
      expected_worker_members = resolution.runtime_status->api_endpoints_expected;
    }
    ready_worker_members =
        std::max(ready_worker_members, resolution.runtime_status->api_endpoints_ready);
  }

  if (!resolution.target.has_value()) {
    resolution.target = parse_interaction_target_(
        desired_state->gateway.listen_host + ":" +
            std::to_string(desired_state->gateway.listen_port),
        desired_state->gateway.listen_port);
  }
  if (resolution.target.has_value()) {
    const std::string route_node =
        resolution.runtime_status.has_value() &&
                !resolution.runtime_status->node_name.empty()
            ? resolution.runtime_status->node_name
            : primary_node;
    resolution.target->node_name = route_node;
    resolution.target->direct_proxy_token =
        store.LoadOrCreatePlaneRuntimeToken(plane_name);
    if (!nodes_.Contains(route_node) &&
        IsLoopbackRuntimeHost(resolution.target->host)) {
      const auto direct_runtime_host = direct_runtime_.HostOf(route_node);
      if (direct_runtime_host.has_value()) {
        resolution.target->host = *direct_runtime_host;
        resolution.target->raw =
            "http://" + *direct_runtime_host + ":" +
            std::to_string(resolution.target->port);
        resolution.target->route_via_hostd_proxy = false;
        resolution.target->route_mode = "trusted-direct-runtime";
      } else {
        resolution.target->route_via_hostd_proxy = true;
        resolution.target->route_mode = "hostd-runtime-proxy";
      }
    }
  }

  if (!resolution.runtime_status.has_value() && resolution.target.has_value()) {
    auto runtime = RuntimeFromDesiredState(*desired_state, infer_instance_name_opt);
    runtime.gateway_ready = probe_controller_target_ok_(resolution.target, "/health");
    runtime.inference_ready =
        probe_controller_target_ok_(resolution.target, "/v1/models");
    if (hybrid_data_parallel) {
      const InteractionReplicaGroupSummaryBuilder replica_group_summary_builder;
      const int expected_api_endpoints =
          replica_group_summary_builder.CountExpectedHybridApiEndpoints(*desired_state);
      runtime.api_endpoints_expected = expected_api_endpoints;
      runtime.api_endpoints_ready =
          runtime.inference_ready ? expected_api_endpoints : 0;
      runtime.replica_groups_expected = expected_api_endpoints;
      runtime.replica_groups_ready =
          runtime.inference_ready ? expected_api_endpoints : 0;
      runtime.replica_groups_degraded =
          std::max(0, expected_api_endpoints - runtime.replica_groups_ready);
    }
    resolution.runtime_status = std::move(runtime);
  }

  if (managed) {
    auto& runtime = *resolution.runtime_status;
    expected_replica_groups = std::max(0, runtime.replica_groups_expected);
    // Allow time for host telemetry delivery. The gateway applies its own
    // shorter probe deadline before each request.
    constexpr auto max_age = std::chrono::seconds(30);
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch());
    const auto observed = std::chrono::milliseconds(runtime.replica_health_unix_ms);
    if (observed <= now - max_age || observed > now + std::chrono::seconds(1) ||
        ready_replica_groups < 0 || ready_replica_groups > expected_replica_groups ||
        degraded_replica_groups < 0 ||
        degraded_replica_groups > expected_replica_groups - ready_replica_groups) {
      ready_replica_groups = runtime.replica_groups_ready = 0;
      degraded_replica_groups = runtime.replica_groups_degraded = 0;
    }
    runtime.replica_groups_expected = runtime.api_endpoints_expected = expected_replica_groups;
    runtime.api_endpoints_ready = ready_replica_groups;
    runtime.inference_ready = runtime.inference_ready && ready_replica_groups > 0 &&
                              runtime.runtime_phase == "running";
    runtime.launch_ready = runtime.launch_ready && runtime.active_model_ready &&
                           runtime.gateway_ready && runtime.inference_ready &&
                           ready_replica_groups == expected_replica_groups;
    runtime.ready = runtime.launch_ready;
  } else if (resolution.runtime_status.has_value()) {
    if (ready_worker_members == 0 && resolution.runtime_status->inference_ready) {
      ready_worker_members = std::max(expected_worker_members, 1);
    }
    // Fallback probes run after the first topology count. A single-worker
    // vLLM endpoint that answered both probes establishes its one replica.
    // Distributed and multi-replica topologies still need host observations.
    if (!observation_matches_plane && !data_parallel &&
        desired_state->inference.runtime_engine == "vllm" &&
        expected_worker_members == 1 && expected_replica_groups == 1 &&
        resolution.runtime_status->gateway_ready &&
        resolution.runtime_status->inference_ready) {
      ready_replica_groups = 1;
      degraded_replica_groups = 0;
    }
    if (hybrid_data_parallel) {
      if (resolution.runtime_status->api_endpoints_expected > 0) {
        expected_worker_members = resolution.runtime_status->api_endpoints_expected;
        expected_replica_groups = resolution.runtime_status->api_endpoints_expected;
      } else {
        const InteractionReplicaGroupSummaryBuilder replica_group_summary_builder;
        expected_worker_members =
            replica_group_summary_builder.CountExpectedHybridApiEndpoints(*desired_state);
        expected_replica_groups = expected_worker_members;
      }
      if (resolution.runtime_status->api_endpoints_ready > 0) {
        ready_worker_members =
            std::max(ready_worker_members, resolution.runtime_status->api_endpoints_ready);
        ready_replica_groups =
            std::max(ready_replica_groups, resolution.runtime_status->api_endpoints_ready);
      } else if (resolution.runtime_status->inference_ready) {
        ready_worker_members = std::max(ready_worker_members, expected_worker_members);
        ready_replica_groups = std::max(ready_replica_groups, expected_replica_groups);
      }
      degraded_replica_groups =
          std::max(0, expected_replica_groups - ready_replica_groups);
      resolution.runtime_status->api_endpoints_expected = expected_replica_groups;
      resolution.runtime_status->api_endpoints_ready = ready_replica_groups;
    }
    resolution.runtime_status->registry_entries =
        std::max(resolution.runtime_status->registry_entries, ready_worker_members);
    resolution.runtime_status->data_parallel_mode = desired_state->inference.data_parallel_mode;
    resolution.runtime_status->data_parallel_lb_mode =
        desired_state->inference.data_parallel_lb_mode;
    resolution.runtime_status->replica_groups_expected = expected_replica_groups;
    resolution.runtime_status->replica_groups_ready = ready_replica_groups;
    resolution.runtime_status->replica_groups_degraded = degraded_replica_groups;
    const bool replica_topology_ready =
        expected_replica_groups == 0 ||
        ready_replica_groups >= expected_replica_groups;
    resolution.runtime_status->launch_ready =
        resolution.runtime_status->active_model_ready &&
        resolution.runtime_status->inference_ready &&
        resolution.runtime_status->gateway_ready &&
        replica_topology_ready;
    resolution.runtime_status->ready = resolution.runtime_status->launch_ready;
  }
  const bool observation_ready =
      observation_matches_plane ||
      (resolution.runtime_status.has_value() &&
       (resolution.runtime_status->gateway_ready ||
        resolution.runtime_status->inference_ready));
  const bool worker_group_degraded =
      expected_worker_members > 0 && ready_worker_members > 0 &&
      ready_worker_members < expected_worker_members;
  const bool replica_group_degraded =
      expected_replica_groups > 0 && ready_replica_groups < expected_replica_groups;
  const auto local_runtime_blocker =
      describe_unsupported_controller_local_runtime_(*desired_state, primary_node);
  const bool runtime_ready =
      resolution.runtime_status.has_value() &&
      resolution.runtime_status->active_model_ready &&
      resolution.runtime_status->inference_ready &&
      resolution.runtime_status->gateway_ready &&
      resolution.runtime_status->launch_ready;
  std::string replica_reason;
  if ((managed || data_parallel) && expected_replica_groups > 0 &&
      ready_replica_groups == 0) {
    replica_reason = "no_ready_replicas";
  } else if (replica_group_degraded) {
    if (managed || (data_parallel && ready_worker_members > 0)) {
      replica_reason = "replica_group_partial";
    } else {
      replica_reason = data_parallel ? "replica_group_missing" : "worker_group_partial";
    }
  }
  std::string reason = "ready";
  if (!llm_plane) {
    reason = "plane_mode_compute";
  } else if (!running_plane) {
    reason = "plane_not_running";
  } else if (local_runtime_blocker.has_value()) {
    reason = "unsupported_local_runtime";
  } else if (!observation_ready) {
    reason = "no_observation";
  } else if (resolution.observation.has_value() &&
             resolution.observation->status == naim::HostObservationStatus::Failed) {
    reason = "runtime_start_failed";
  } else if (!resolution.runtime_status.has_value()) {
    reason = "runtime_status_missing";
  } else if (resolution.runtime_status->status_reason == "turboquant_unsupported") {
    reason = "turboquant_unsupported";
  } else if (resolution.runtime_status->status_reason == "gpu-memory-insufficient") {
    // The GPU memory check of the infer runtime stopped the start.
    reason = "gpu_memory_insufficient";
  } else if (!resolution.runtime_status->active_model_ready) {
    reason = "active_model_missing";
  } else if (!replica_reason.empty()) {
    reason = replica_reason;
  } else if (!resolution.runtime_status->gateway_ready) {
    reason = "gateway_not_ready";
  } else if (!resolution.runtime_status->inference_ready) {
    reason = "inference_not_ready";
  } else if (!resolution.target.has_value()) {
    reason = "gateway_target_missing";
  }

  nlohmann::json degraded_reasons = nlohmann::json::array();
  if (!replica_reason.empty()) {
    degraded_reasons.push_back(replica_reason);
  }

  const bool ready = llm_plane && running_plane && observation_ready &&
                     runtime_ready && resolution.target.has_value() &&
                     (!managed || reason == "ready");
  const bool partial = managed && reason == "replica_group_partial" &&
                       resolution.runtime_status->gateway_ready &&
                       resolution.runtime_status->inference_ready &&
                       resolution.target.has_value();
  resolution.status_payload = nlohmann::json{
      {"plane_name", plane_name},
      {"plane_mode", naim::ToString(desired_state->plane_mode)},
      {"interaction_enabled", llm_plane},
      {"skills_enabled", skills_enabled},
      {"skills_ready", skills_ready},
      {"skills_container_name",
       skills_instance != desired_state->instances.end()
           ? nlohmann::json(skills_instance->name)
           : nlohmann::json(nullptr)},
      {"webgateway_enabled", browsing_enabled},
      {"webgateway_ready", browsing_ready},
      {"webgateway_container_name",
       browsing_instance != desired_state->instances.end()
           ? nlohmann::json(browsing_instance->name)
           : nlohmann::json(nullptr)},
      {"browser_session_enabled",
       desired_state->browsing.has_value() && desired_state->browsing->policy.has_value()
           ? nlohmann::json(desired_state->browsing->policy->browser_session_enabled)
           : nlohmann::json(false)},
      {"rendered_browser_enabled",
       desired_state->browsing.has_value() && desired_state->browsing->policy.has_value()
           ? nlohmann::json(desired_state->browsing->policy->rendered_browser_enabled)
           : nlohmann::json(true)},
      {"login_enabled",
       desired_state->browsing.has_value() && desired_state->browsing->policy.has_value()
           ? nlohmann::json(desired_state->browsing->policy->login_enabled)
           : nlohmann::json(false)},
      {"ready", ready},
      {"reason", reason},
      {"plane_state",
       resolution.plane_record.has_value()
           ? nlohmann::json(resolution.plane_record->state)
           : nlohmann::json(nullptr)},
      {"primary_infer_node",
       primary_node.empty() ? nlohmann::json(nullptr) : nlohmann::json(primary_node)},
      {"worker_group_id",
       desired_state->worker_group.group_id.empty()
           ? nlohmann::json(nullptr)
           : nlohmann::json(desired_state->worker_group.group_id)},
      {"data_parallel_mode", desired_state->inference.data_parallel_mode},
      {"data_parallel_lb_mode", desired_state->inference.data_parallel_lb_mode},
      {"worker_group_expected", expected_worker_members},
      {"worker_group_ready", ready_worker_members},
      {"user_kv_isolation", resolution.runtime_status.has_value() &&
                                resolution.runtime_status->user_kv_isolation},
      {"replica_groups_expected", expected_replica_groups},
      {"replica_groups_ready", ready_replica_groups},
      {"replica_groups_degraded", degraded_replica_groups},
      {"degraded", worker_group_degraded || replica_group_degraded},
      {"degraded_reasons", degraded_reasons},
      {"active_model_id",
       resolution.runtime_status.has_value() &&
               !resolution.runtime_status->active_model_id.empty()
           ? nlohmann::json(resolution.runtime_status->active_model_id)
           : nlohmann::json(nullptr)},
      {"served_model_name",
       resolution.runtime_status.has_value() &&
               !resolution.runtime_status->active_served_model_name.empty()
           ? nlohmann::json(resolution.runtime_status->active_served_model_name)
           : nlohmann::json(nullptr)},
      {"kv_cache_bytes",
       resolution.runtime_status.has_value() &&
               resolution.runtime_status->kv_cache_bytes.has_value()
           ? nlohmann::json(*resolution.runtime_status->kv_cache_bytes)
           : nlohmann::json(nullptr)},
      {"turboquant_enabled",
       resolution.runtime_status.has_value()
           ? nlohmann::json(resolution.runtime_status->turboquant_enabled)
           : nlohmann::json(false)},
      {"active_cache_type_k",
       resolution.runtime_status.has_value() &&
               !resolution.runtime_status->active_cache_type_k.empty()
           ? nlohmann::json(resolution.runtime_status->active_cache_type_k)
           : nlohmann::json(nullptr)},
      {"active_cache_type_v",
       resolution.runtime_status.has_value() &&
               !resolution.runtime_status->active_cache_type_v.empty()
           ? nlohmann::json(resolution.runtime_status->active_cache_type_v)
           : nlohmann::json(nullptr)},
      {"supported_context_modes", nlohmann::json::array({"provided_only"})},
      {"default_response_language",
       resolution.desired_state.interaction.has_value()
           ? nlohmann::json(
                 resolution.desired_state.interaction->default_response_language)
           : nlohmann::json(nullptr)},
      {"supported_response_languages",
       resolution.desired_state.interaction.has_value()
           ? nlohmann::json(
                 resolution.desired_state.interaction->supported_response_languages)
           : nlohmann::json(nlohmann::json::array())},
      {"follow_user_language",
       resolution.desired_state.interaction.has_value()
           ? nlohmann::json(
                 resolution.desired_state.interaction->follow_user_language)
           : nlohmann::json(true)},
      {"analysis_system_prompt_configured",
       resolution.desired_state.interaction.has_value() &&
               resolution.desired_state.interaction->analysis_system_prompt.has_value() &&
               !resolution.desired_state.interaction->analysis_system_prompt->empty()
           ? nlohmann::json(true)
           : nlohmann::json(false)},
      {"completion_policy",
       resolution.desired_state.interaction.has_value() &&
               resolution.desired_state.interaction->completion_policy.has_value()
           ? nlohmann::json{
                 {"response_mode",
                  resolution.desired_state.interaction->completion_policy
                      ->response_mode},
                 {"max_tokens",
                  resolution.desired_state.interaction->completion_policy
                      ->max_tokens},
                 {"target_completion_tokens",
                  resolution.desired_state.interaction->completion_policy
                          ->target_completion_tokens.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->completion_policy
                                            ->target_completion_tokens)
                      : nlohmann::json(nullptr)},
                 {"max_continuations",
                  resolution.desired_state.interaction->completion_policy
                      ->max_continuations},
                 {"max_total_completion_tokens",
                  resolution.desired_state.interaction->completion_policy
                      ->max_total_completion_tokens},
                 {"max_elapsed_time_ms",
                  resolution.desired_state.interaction->completion_policy
                      ->max_elapsed_time_ms},
                 {"semantic_goal",
                  resolution.desired_state.interaction->completion_policy
                              ->semantic_goal.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->completion_policy
                                            ->semantic_goal)
                      : nlohmann::json(nullptr)},
             }
           : nlohmann::json(nullptr)},
      {"long_completion_policy",
       resolution.desired_state.interaction.has_value() &&
               resolution.desired_state.interaction->long_completion_policy.has_value()
           ? nlohmann::json{
                 {"response_mode",
                  resolution.desired_state.interaction->long_completion_policy
                      ->response_mode},
                 {"max_tokens",
                  resolution.desired_state.interaction->long_completion_policy
                      ->max_tokens},
                 {"target_completion_tokens",
                  resolution.desired_state.interaction->long_completion_policy
                          ->target_completion_tokens.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->long_completion_policy
                                            ->target_completion_tokens)
                      : nlohmann::json(nullptr)},
                 {"max_continuations",
                  resolution.desired_state.interaction->long_completion_policy
                      ->max_continuations},
                 {"max_total_completion_tokens",
                  resolution.desired_state.interaction->long_completion_policy
                      ->max_total_completion_tokens},
                 {"max_elapsed_time_ms",
                  resolution.desired_state.interaction->long_completion_policy
                      ->max_elapsed_time_ms},
                 {"semantic_goal",
                  resolution.desired_state.interaction->long_completion_policy
                              ->semantic_goal.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->long_completion_policy
                                            ->semantic_goal)
                      : nlohmann::json(nullptr)},
             }
           : nlohmann::json(nullptr)},
      {"analysis_completion_policy",
       resolution.desired_state.interaction.has_value() &&
               resolution.desired_state.interaction->analysis_completion_policy
                   .has_value()
           ? nlohmann::json{
                 {"response_mode",
                  resolution.desired_state.interaction->analysis_completion_policy
                      ->response_mode},
                 {"max_tokens",
                  resolution.desired_state.interaction->analysis_completion_policy
                      ->max_tokens},
                 {"target_completion_tokens",
                  resolution.desired_state.interaction->analysis_completion_policy
                          ->target_completion_tokens.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->analysis_completion_policy
                                            ->target_completion_tokens)
                      : nlohmann::json(nullptr)},
                 {"max_continuations",
                  resolution.desired_state.interaction->analysis_completion_policy
                      ->max_continuations},
                 {"max_total_completion_tokens",
                  resolution.desired_state.interaction->analysis_completion_policy
                      ->max_total_completion_tokens},
                 {"max_elapsed_time_ms",
                  resolution.desired_state.interaction->analysis_completion_policy
                      ->max_elapsed_time_ms},
                 {"semantic_goal",
                  resolution.desired_state.interaction->analysis_completion_policy
                              ->semantic_goal.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->analysis_completion_policy
                                            ->semantic_goal)
                      : nlohmann::json(nullptr)},
             }
           : nlohmann::json(nullptr)},
      {"analysis_long_completion_policy",
       resolution.desired_state.interaction.has_value() &&
               resolution.desired_state.interaction->analysis_long_completion_policy
                   .has_value()
           ? nlohmann::json{
                 {"response_mode",
                  resolution.desired_state.interaction
                      ->analysis_long_completion_policy->response_mode},
                 {"max_tokens",
                  resolution.desired_state.interaction
                      ->analysis_long_completion_policy->max_tokens},
                 {"target_completion_tokens",
                  resolution.desired_state.interaction
                              ->analysis_long_completion_policy
                              ->target_completion_tokens.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->analysis_long_completion_policy
                                            ->target_completion_tokens)
                      : nlohmann::json(nullptr)},
                 {"max_continuations",
                  resolution.desired_state.interaction
                      ->analysis_long_completion_policy->max_continuations},
                 {"max_total_completion_tokens",
                  resolution.desired_state.interaction
                      ->analysis_long_completion_policy
                      ->max_total_completion_tokens},
                 {"max_elapsed_time_ms",
                  resolution.desired_state.interaction
                      ->analysis_long_completion_policy->max_elapsed_time_ms},
                 {"semantic_goal",
                  resolution.desired_state.interaction
                              ->analysis_long_completion_policy
                              ->semantic_goal.has_value()
                      ? nlohmann::json(*resolution.desired_state.interaction
                                            ->analysis_long_completion_policy
                                            ->semantic_goal)
                      : nlohmann::json(nullptr)},
             }
           : nlohmann::json(nullptr)},
      {"gateway_listen",
       resolution.runtime_status.has_value() &&
               !resolution.runtime_status->gateway_listen.empty()
           ? nlohmann::json(resolution.runtime_status->gateway_listen)
           : nlohmann::json(nullptr)},
      {"gateway_target",
       resolution.target.has_value()
           ? nlohmann::json(
                 resolution.target->host + ":" +
                 std::to_string(resolution.target->port))
           : nlohmann::json(nullptr)},
      {"transport",
       resolution.target.has_value()
           ? nlohmann::json{
                 {"protocol_id", "NAIM-RUNTIME-HTTP"},
                 {"mode", resolution.target->route_mode.empty()
                              ? "direct-runtime"
                              : resolution.target->route_mode},
                 {"supports_sse", true},
                 {"supports_rpc", false},
                 {"supports_keep_alive", !resolution.target->route_via_hostd_proxy},
                 {"supports_direct_routing", !resolution.target->route_via_hostd_proxy},
                 {"supports_hostd_proxy", resolution.target->route_via_hostd_proxy},
                 {"degraded", false},
                 {"target", resolution.target->raw},
                 {"node_name", resolution.target->node_name.empty()
                                   ? nlohmann::json(nullptr)
                                   : nlohmann::json(resolution.target->node_name)},
             }
           : nlohmann::json{
                 {"protocol_id", "NAIM-RUNTIME-HTTP"},
                 {"mode", "not_selected"},
                 {"supports_sse", true},
                 {"supports_rpc", false},
                 {"supports_keep_alive", true},
                 {"supports_direct_routing", false},
                 {"supports_hostd_proxy", false},
                 {"degraded", false},
             }},
      {"runtime_status",
       resolution.runtime_status.has_value()
           ? nlohmann::json::parse(
                 naim::SerializeRuntimeStatusJson(*resolution.runtime_status))
           : nlohmann::json(nullptr)},
      {"failure_detail",
       reason == "unsupported_local_runtime"
           ? nlohmann::json(*local_runtime_blocker)
           : ((reason == "turboquant_unsupported" || reason == "gpu_memory_insufficient") &&
                      resolution.runtime_status.has_value() &&
                      !resolution.runtime_status->failure_detail.empty()
                  ? nlohmann::json(resolution.runtime_status->failure_detail)
                  : (reason == "runtime_start_failed" && resolution.observation.has_value() &&
                             !resolution.observation->status_message.empty()
                         ? nlohmann::json(resolution.observation->status_message)
                         : nlohmann::json(nullptr)))},
  };
  if (managed) {
    resolution.status_payload["available"] = ready || partial;
  }
  return resolution;
}

}  // namespace naim::controller
