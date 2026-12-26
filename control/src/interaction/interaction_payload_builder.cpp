#include "naim/control/interaction/interaction_payload_builder.h"
#include "naim/control/interaction/interaction_kv_scope.h"
#include "naim/control/interaction/provided_context_policy.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "naim/control/browsing/interaction_browsing_service.h"
#include "naim/control/infra/controller_composition_support.h"
#include "naim/control/infra/controller_language_support.h"
#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_model_identity_builder.h"
#include "naim/control/interaction/interaction_reasoning_trace.h"
#include "naim/control/interaction/interaction_response_features.h"
#include "naim/control/interaction/interaction_utf8_payload_sanitizer.h"
#include "naim/control/skills/plane_skills_service.h"
#include "naim/control/skills/plane_tools_service.h"
#include "naim/runtime/model_adapter.h"

namespace naim::controller {

namespace {

constexpr const char* kKnowledgeSystemInstructionPayloadKey =
    "__naim_knowledge_system_instruction";
constexpr const char* kKnowledgeContextPayloadKey = "__naim_knowledge_context";
constexpr const char* kKnowledgeWarningPayloadKey = "__naim_knowledge_warning";

// One leading system message: the instruction parts of the plane, then the
// system messages of the client.
void MergeSystemInstruction(nlohmann::json* payload,
                            const std::vector<std::string>& system_instruction_parts) {
  nlohmann::json merged_messages = nlohmann::json::array();
  std::string combined_system_instruction;
  for (const auto &part : system_instruction_parts) {
    if (part.empty()) {
      continue;
    }
    if (!combined_system_instruction.empty()) {
      combined_system_instruction += "\n\n";
    }
    combined_system_instruction += part;
  }

  for (const auto &message : payload->at("messages")) {
    if (!message.is_object() ||
        message.value("role", std::string{}) != "system") {
      continue;
    }
    std::string system_content;
    if (message.contains("content")) {
      if (message.at("content").is_string()) {
        system_content = message.at("content").get<std::string>();
      } else {
        system_content = message.at("content").dump();
      }
    }
    if (system_content.empty()) {
      continue;
    }
    if (!combined_system_instruction.empty()) {
      combined_system_instruction += "\n\n";
    }
    combined_system_instruction += system_content;
  }

  if (!combined_system_instruction.empty()) {
    merged_messages.push_back(nlohmann::json{
        {"role", "system"}, {"content", combined_system_instruction}});
  }
  for (const auto &message : payload->at("messages")) {
    if (message.is_object() &&
        message.value("role", std::string{}) == "system") {
      continue;
    }
    merged_messages.push_back(message);
  }
  (*payload)["messages"] = merged_messages;
}

}  // namespace

std::string BuildInteractionUpstreamBodyPayload(
    const PlaneInteractionResolution& resolution,
    nlohmann::json payload,
    bool force_stream,
    const ResolvedInteractionPolicy& resolved_policy,
    bool structured_output_json) {
  ApplyInteractionKvScope(payload, resolution.desired_state, resolution.request_kv_scope,
                          resolution.request_kv_proof);
  const auto& policy = resolved_policy.policy;
  const bool thinking_enabled =
      InteractionThinkingEnabled(resolution.desired_state);
  const bool provided_only = ProvidedContextPolicy{}.IsProvidedOnly(payload);
  if (provided_only) {
    ProvidedContextPolicy{}.ValidateControllerPayload(payload);
    // The client gives the whole context. The plane adds only the explicit
    // skill_ids instructions and the program skill index of its plane tools.
    // They come in one system message before the messages of the client,
    // which stay unchanged and in their order.
    std::string plane_text;
    for (const auto* key : {PlaneSkillsService::kSystemInstructionPayloadKey,
                            kPlaneToolsSystemInstructionPayloadKey}) {
      if (payload.contains(key) && payload.at(key).is_string() &&
          !payload.at(key).get_ref<const std::string&>().empty()) {
        plane_text += (plane_text.empty() ? "" : "\n\n") + payload.at(key).get<std::string>();
      }
    }
    if (!plane_text.empty() && payload.contains("messages") && payload.at("messages").is_array()) {
      auto& messages = payload["messages"];
      messages.insert(messages.begin(),
                      nlohmann::json{{"role", "system"}, {"content", plane_text}});
    }
    payload.erase(PlaneSkillsService::kSkillResolutionModePayloadKey);
  }
  if (!provided_only) {
    if (!payload.contains("messages") || !payload.at("messages").is_array()) {
      payload["messages"] = nlohmann::json::array();
    }
    const auto preferred_language =
        ControllerLanguageSupport::ResolveInteractionPreferredLanguage(
            resolution.desired_state, payload);
    const InteractionCompletionPolicySupport completion_policy_support;

    std::vector<std::string> system_instruction_parts;
    if (resolution.desired_state.interaction.has_value() &&
        resolution.desired_state.interaction->system_prompt.has_value() &&
        !resolution.desired_state.interaction->system_prompt->empty()) {
      system_instruction_parts.push_back(
          *resolution.desired_state.interaction->system_prompt);
    }
    if (payload.contains(PlaneSkillsService::kSystemInstructionPayloadKey) &&
        payload.at(PlaneSkillsService::kSystemInstructionPayloadKey)
            .is_string()) {
      const std::string skills_instruction =
          payload.at(PlaneSkillsService::kSystemInstructionPayloadKey)
              .get<std::string>();
      if (!skills_instruction.empty()) {
        system_instruction_parts.push_back(skills_instruction);
      }
    }
    if (payload.contains(kPlaneToolsSystemInstructionPayloadKey) &&
        payload.at(kPlaneToolsSystemInstructionPayloadKey).is_string()) {
      const std::string plane_tools_instruction =
          payload.at(kPlaneToolsSystemInstructionPayloadKey).get<std::string>();
      if (!plane_tools_instruction.empty()) {
        system_instruction_parts.push_back(plane_tools_instruction);
      }
    }
    if (payload.contains(
            InteractionBrowsingService::kSystemInstructionPayloadKey) &&
        payload.at(InteractionBrowsingService::kSystemInstructionPayloadKey)
            .is_string()) {
      const std::string browsing_instruction =
          payload.at(InteractionBrowsingService::kSystemInstructionPayloadKey)
              .get<std::string>();
      if (!browsing_instruction.empty()) {
        system_instruction_parts.push_back(browsing_instruction);
      }
    }
    if (payload.contains(kKnowledgeSystemInstructionPayloadKey) &&
        payload.at(kKnowledgeSystemInstructionPayloadKey).is_string()) {
      const std::string knowledge_instruction =
          payload.at(kKnowledgeSystemInstructionPayloadKey).get<std::string>();
      if (!knowledge_instruction.empty()) {
        system_instruction_parts.push_back(knowledge_instruction);
      }
    }
    if (resolved_policy.repository_analysis &&
        resolution.desired_state.interaction.has_value() &&
        resolution.desired_state.interaction->analysis_system_prompt
            .has_value() &&
        !resolution.desired_state.interaction->analysis_system_prompt
             ->empty()) {
      system_instruction_parts.push_back(
          *resolution.desired_state.interaction->analysis_system_prompt);
    }
    system_instruction_parts.push_back(
        ControllerLanguageSupport::BuildLanguageContext(
            resolution.desired_state, preferred_language));
    if (policy.require_completion_marker) {
      system_instruction_parts.push_back(
          completion_policy_support.BuildSemanticCompletionInstruction(policy));
    }
    if (structured_output_json) {
      system_instruction_parts.push_back(
          "Structured output requirement: return one valid JSON object only. "
          "Do not wrap it in markdown fences. "
          "Do not add commentary before or after the JSON object.");
    }

    MergeSystemInstruction(&payload, system_instruction_parts);

    if (preferred_language.has_value()) {
      payload["preferred_language"] = *preferred_language;
    }
  }
  payload.erase("context_mode");
  payload.erase("store");
  payload.erase("web_lookup_disabled");
  payload.erase("max_completion_tokens");
  payload.erase("target_completion_tokens");
  payload.erase("max_continuations");
  payload.erase("max_total_completion_tokens");
  payload.erase("max_elapsed_time_ms");
  payload.erase("semantic_goal");
  // Keep the validated OpenAI-compatible JSON mode in the upstream request. The
  // inference engine can then constrain decoding to valid JSON; controller-side
  // validation below remains the final contract boundary.
  payload.erase("session_id");
  payload.erase("application_result_schema");
  payload.erase("interaction_profile");
  payload.erase("interaction_profile_revision");
  const auto reasoning_mode =
      payload.value("reasoning_mode", std::string("standard"));
  // The stream executor resolves auto to standard or high. Any other
  // path runs auto with the standard budget.
  if (reasoning_mode != "instant" && reasoning_mode != "standard" &&
      reasoning_mode != "high" && reasoning_mode != "auto")
    throw std::invalid_argument(
        "reasoning_mode must be instant, standard, high or auto");
  payload.erase("reasoning_mode");
  payload.erase("__naim_max_prompt_tokens");
  if (resolution.desired_state.interaction &&
      resolution.desired_state.interaction->max_prompt_tokens > 0)
    payload["__naim_max_prompt_tokens"] =
        resolution.desired_state.interaction->max_prompt_tokens;
  // A stream carries the reasoning deltas unchanged. Infer removes the
  // reasoning text of a non-stream response unless this flag is set.
  const bool keep_reasoning =
      !force_stream &&
      InteractionReasoningTrace::Requested(resolution.desired_state, payload);
  payload.erase("include_reasoning");
  payload.erase(InteractionReasoningTrace::kUpstreamPayloadKey);
  if (keep_reasoning)
    payload[InteractionReasoningTrace::kUpstreamPayloadKey] = true;
  payload.erase("skill_ids");
  payload.erase("knowledge_scope_id");
  payload.erase("__naim_policy_user_message");
  payload.erase(PlaneSkillsService::kSystemInstructionPayloadKey);
  payload.erase(kPlaneToolsSystemInstructionPayloadKey);
  payload.erase(PlaneSkillsService::kAppliedSkillsPayloadKey);
  payload.erase(PlaneSkillsService::kSkillsSessionIdPayloadKey);
  payload.erase(InteractionBrowsingService::kSystemInstructionPayloadKey);
  payload.erase(InteractionBrowsingService::kSummaryPayloadKey);
  payload.erase(InteractionBrowsingService::kWebGatewayContextPayloadKey);
  payload.erase(InteractionBrowsingService::kWebGatewayPolicyPayloadKey);
  payload.erase(InteractionBrowsingService::kWebGatewayReviewPayloadKey);
  payload.erase(kKnowledgeSystemInstructionPayloadKey);
  payload.erase(kKnowledgeContextPayloadKey);
  payload.erase(kKnowledgeWarningPayloadKey);
  // vLLM 0.11+ exposes its native constrained-decoding contract through
  // structured_outputs. Keep the OpenAI-compatible response_format as the
  // public contract, and mirror its validated schema into the engine-native
  // field so intermediate gateways cannot silently downgrade enforcement to
  // prompt-only JSON generation.
  if (structured_output_json &&
      resolution.desired_state.inference.runtime_engine == "vllm" &&
      payload.contains("response_format") && payload.at("response_format").is_object() &&
      payload.at("response_format").value("type", std::string{}) == "json_schema" &&
      payload.at("response_format").contains("json_schema") &&
      payload.at("response_format").at("json_schema").is_object() &&
      payload.at("response_format").at("json_schema").contains("schema") &&
      payload.at("response_format").at("json_schema").at("schema").is_object()) {
    payload["structured_outputs"] = {
        {"json", payload.at("response_format").at("json_schema").at("schema")}};
  }
  const InteractionModelIdentityBuilder model_identity_builder;
  naim::runtime::ModelAdapter::AdaptInteractionPayload(
      &payload,
      model_identity_builder.BuildStatusPreferred(resolution),
      naim::runtime::ModelAdapterPolicy{
          thinking_enabled,
          resolution.desired_state.inference.reasoning_parser == "inkling"});
  // The request mode selects the plane reasoning budget. The mode high has
  // no plane limit, but it keeps room for the answer: without it a long
  // reasoning can use all max_tokens and give no answer. vLLM bounds
  // reasoning only where the model reasons: a plane with a
  // reasoning parser and thinking on, or Inkling 2, which reasons also at
  // reasoning_effort none. A Qwen 3 recovery budget of the policy has
  // priority. llama-server takes the budget as thinking_budget_tokens.
  const auto &parser = resolution.desired_state.inference.reasoning_parser;
  const auto &engine = resolution.desired_state.inference.runtime_engine;
  std::optional<int> plane_budget;
  if (resolution.desired_state.interaction &&
      resolution.desired_state.interaction->reasoning) {
    const auto &budgets = *resolution.desired_state.interaction->reasoning;
    if (reasoning_mode == "instant")
      plane_budget = budgets.instant;
    else if (reasoning_mode != "high")
      plane_budget = budgets.standard;
    else if (const int room = policy.max_tokens -
                              std::max(256, policy.max_tokens / 4);
             room > budgets.standard)
      plane_budget = room;
  }
  const bool reasons =
      parser == "inkling" || (thinking_enabled && !parser.empty());
  if (engine == "vllm" && reasons) {
    if (thinking_enabled && parser == "qwen3" &&
        policy.thinking_token_budget.has_value())
      payload["thinking_token_budget"] = *policy.thinking_token_budget;
    else if (plane_budget)
      payload["thinking_token_budget"] = *plane_budget;
  } else if (engine == "llama.cpp" && plane_budget) {
    payload["thinking_budget_tokens"] = *plane_budget;
  }
  payload["stream"] = force_stream;
  if (force_stream &&
      resolution.desired_state.inference.runtime_engine == "vllm") {
    if (!payload.contains("stream_options") ||
        !payload.at("stream_options").is_object()) {
      payload["stream_options"] = nlohmann::json::object();
    }
    payload["stream_options"]["include_usage"] = true;
  }
  payload["max_tokens"] = policy.max_tokens;
  if (!payload.contains("temperature")) {
    payload["temperature"] =
        resolution.desired_state.interaction.has_value() &&
                resolution.desired_state.interaction->default_temperature.has_value()
            ? *resolution.desired_state.interaction->default_temperature
            : 0.2;
  }
  if (!payload.contains("top_p")) {
    payload["top_p"] =
        resolution.desired_state.interaction.has_value() &&
                resolution.desired_state.interaction->default_top_p.has_value()
            ? *resolution.desired_state.interaction->default_top_p
            : 0.8;
  }
  payload["response_mode"] = policy.response_mode;
  return provided_only
             ? payload.dump()
             : InteractionUtf8PayloadSanitizer{}.SanitizeJson(payload).dump();
}

}  // namespace naim::controller
