#include "naim/control/interaction/interaction_knowledge_context.h"
#include <iostream>
#include <stdexcept>
#include <string>

#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_payload_builder.h"
#include "naim/control/interaction/interaction_public_response.h"
#include "naim/control/interaction/interaction_response_features.h"
#include "naim/state/desired_state_sqlite_codec.h"
#include "naim/state/state_json_settings_codecs.h"

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestNormalizesConfiguredPolicy() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::InteractionSettings::CompletionPolicy configured;
  configured.response_mode = "Very-Long";
  configured.max_tokens = 99999;
  configured.max_continuations = 99;
  configured.max_total_completion_tokens = 99999;
  configured.max_elapsed_time_ms = 999999;
  configured.semantic_goal = "  finish task  ";

  const auto policy = support.NormalizeConfiguredPolicy(configured);
  Expect(policy.response_mode == "very_long", "policy mode should be canonicalized");
  Expect(policy.max_tokens == 16384, "policy max_tokens should be clamped");
  Expect(policy.max_continuations == 8, "policy continuations should be clamped");
  Expect(policy.max_total_completion_tokens == 32768,
         "policy total completion tokens should be clamped");
  Expect(policy.max_elapsed_time_ms == 600000,
         "policy elapsed time should be clamped");
  Expect(policy.semantic_goal == "finish task", "policy semantic goal should be trimmed");
  Expect(policy.require_completion_marker,
         "semantic goal should require completion marker");
  naim::controller::ResolvedInteractionPolicy resolved;
  resolved.policy = policy;
  const auto described = support.DescribePolicy(resolved);
  Expect(described.at("scope") == "resolved_session" &&
             described.at("max_tokens") == 16384 &&
             described.at("max_total_completion_tokens") == 32768 &&
             described.at("max_elapsed_time_ms") == 600000 &&
             described.at("max_continuations") == 8 &&
             described.at("completion_marker_required") == true &&
             described.at("thinking_token_budget").is_null() &&
             !described.contains("semantic_goal") &&
             !described.contains("completion_marker"),
         "policy metadata must use actual normalized limits without private "
         "instruction text");
  std::cout << "ok: interaction-completion-policy-normalizes-config" << '\n';
}

void TestLargeThinkingBudget() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::DesiredState desired_state;
  desired_state.interaction = naim::InteractionSettings{};
  desired_state.interaction->thinking_enabled = true;
  auto& normal = desired_state.interaction->completion_policy.emplace();
  normal.response_mode = "normal";
  normal.max_tokens = 8192;
  normal.max_total_completion_tokens = 32768;
  normal.max_elapsed_time_ms = 300000;
  auto& long_form = desired_state.interaction->long_completion_policy.emplace();
  long_form.response_mode = "very_long";
  long_form.max_tokens = 12288;
  long_form.max_total_completion_tokens = 32768;
  long_form.max_elapsed_time_ms = 600000;

  const auto normal_policy = support.ResolvePolicy(desired_state, nlohmann::json::object());
  Expect(normal_policy.mode == "default" && normal_policy.policy.thinking_enabled &&
             normal_policy.policy.max_tokens == 8192 &&
             normal_policy.policy.max_total_completion_tokens == 32768 &&
             normal_policy.policy.max_elapsed_time_ms == 300000,
         "normal thinking requests should keep the configured large budget");
  const auto long_policy = support.ResolvePolicy(
      desired_state, {{"response_mode", "very_long"}});
  Expect(long_policy.mode == "long" && long_policy.policy.max_tokens == 12288 &&
             long_policy.policy.max_total_completion_tokens == 32768 &&
             long_policy.policy.max_elapsed_time_ms == 600000,
         "long thinking requests should use their larger segment budget");
  const auto capped = support.ResolvePolicy(
      desired_state,
      {{"max_tokens", 50000}, {"max_total_completion_tokens", 50000}});
  Expect(capped.policy.max_tokens == 16384 &&
             capped.policy.max_total_completion_tokens == 32768,
         "request overrides should remain within the global limits");
  std::cout << "ok: interaction-completion-policy-large-thinking-budget" << '\n';
}

void TestResolvesExplicitAnalysisLongPolicy() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::DesiredState desired_state;
  desired_state.interaction = naim::InteractionSettings{};
  desired_state.interaction->thinking_enabled = true;
  naim::InteractionSettings::CompletionPolicy analysis_long;
  analysis_long.response_mode = "long";
  analysis_long.max_tokens = 1500;
  desired_state.interaction->analysis_long_completion_policy = analysis_long;

  const nlohmann::json payload = {
      {"repository_analysis", true},
      {"response_mode", "long"},
      {"messages",
       nlohmann::json::array(
           {nlohmann::json{{"role", "user"},
                           {"content", "Please inspect the supplied repository context."}}})},
  };
  const auto resolved = support.ResolvePolicy(desired_state, payload);
  Expect(resolved.mode == "analysis-long", "support should select analysis-long mode");
  Expect(resolved.repository_analysis, "support should preserve explicit repository analysis");
  Expect(resolved.long_form, "support should preserve explicit long-form mode");
  Expect(resolved.policy.thinking_enabled, "support should propagate thinking_enabled");
  Expect(resolved.policy.max_continuations >= 6,
         "thinking mode should raise continuation budget");
  std::cout << "ok: interaction-completion-policy-resolves-explicit-analysis-long" << '\n';
}

void TestDoesNotInferLongPolicyFromPromptText() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::DesiredState desired_state;
  desired_state.interaction = naim::InteractionSettings{};
  naim::InteractionSettings::CompletionPolicy default_policy;
  default_policy.response_mode = "normal";
  default_policy.max_tokens = 512;
  desired_state.interaction->completion_policy = default_policy;
  naim::InteractionSettings::CompletionPolicy long_policy;
  long_policy.response_mode = "very_long";
  long_policy.max_tokens = 1500;
  long_policy.max_continuations = 4;
  long_policy.max_total_completion_tokens = 6000;
  desired_state.interaction->long_completion_policy = long_policy;

  const nlohmann::json payload = {
      {"messages",
       nlohmann::json::array(
           {nlohmann::json{{"role", "user"},
                           {"content", "Опиши, какие виды мороженого Magnum существуют на рынке."}}})},
  };
  const auto resolved = support.ResolvePolicy(desired_state, payload);
  Expect(resolved.mode == "default", "prompt text alone should not select long policy");
  Expect(!resolved.long_form, "prompt text alone should not mark long-form");
  Expect(resolved.policy.response_mode == "normal", "default policy should be selected");
  std::cout << "ok: interaction-completion-policy-does-not-infer-long-from-prompt" << '\n';
}

void TestStructuredOutputUsesOneVisibleDocument() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::DesiredState desired_state;
  desired_state.interaction = naim::InteractionSettings{};
  desired_state.interaction->thinking_enabled = true;
  naim::InteractionSettings::CompletionPolicy default_policy;
  default_policy.response_mode = "normal";
  default_policy.max_tokens = 2048;
  default_policy.max_continuations = 4;
  default_policy.max_total_completion_tokens = 8192;
  desired_state.interaction->completion_policy = default_policy;

  const nlohmann::json payload = {
      {"response_format",
       {{"type", "json_schema"},
        {"json_schema", {{"schema", {{"type", "object"}}}}}}},
      {"chat_template_kwargs", {{"enable_thinking", false}}},
      {"messages",
       nlohmann::json::array({{{"role", "user"}, {"content", "return JSON"}}})},
  };
  const auto resolved = support.ResolvePolicy(desired_state, payload);
  Expect(resolved.policy.thinking_enabled,
         "strict responses must retain the plane thinking setting");
  Expect(resolved.policy.max_continuations == 0 &&
             resolved.policy.max_total_completion_tokens == resolved.policy.max_tokens &&
             !resolved.policy.require_completion_marker,
         "strict JSON should remain one atomic schema-constrained document");
  std::cout << "ok: interaction-completion-policy-structured-output-is-atomic" << '\n';
}

void TestVllmStructuredOutputUsesNativeConstraint() {
  naim::DesiredState desired_state;
  desired_state.plane_name = "structured-plane";
  desired_state.inference.runtime_engine = "vllm";
  desired_state.interaction = naim::InteractionSettings{};
  const nlohmann::json schema = {
      {"type", "object"},
      {"properties", {{"status", {{"type", "string"}}}}},
      {"required", {"status"}},
      {"additionalProperties", false},
  };
  const nlohmann::json request = {
      {"model", "test-model"},
      {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "probe"}}})},
      {"response_format",
       {{"type", "json_schema"},
        {"json_schema", {{"name", "probe"}, {"strict", true}, {"schema", schema}}}}},
  };
  const naim::controller::InteractionCompletionPolicySupport policy_support;
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state = desired_state;
  const auto policy = policy_support.ResolvePolicy(desired_state, request);
  const auto upstream = nlohmann::json::parse(
      naim::controller::BuildInteractionUpstreamBodyPayload(
          resolution, request, false, policy, true));
  Expect(upstream.at("response_format").at("json_schema").at("schema") == schema,
         "OpenAI JSON Schema contract should remain intact");
  Expect(upstream.at("structured_outputs").at("json") == schema,
         "vLLM requests should receive an explicit native JSON constraint");
  const auto stream_upstream = nlohmann::json::parse(
      naim::controller::BuildInteractionUpstreamBodyPayload(
          resolution, request, true, policy, true));
  Expect(
      stream_upstream.at("stream_options").at("include_usage").get<bool>(),
      "vLLM streams should request terminal usage data");

  desired_state.inference.runtime_engine = "llama.cpp";
  resolution.desired_state = desired_state;
  const auto llama_policy = policy_support.ResolvePolicy(desired_state, request);
  const auto llama_upstream = nlohmann::json::parse(
      naim::controller::BuildInteractionUpstreamBodyPayload(
          resolution, request, false, llama_policy, true));
  Expect(!llama_upstream.contains("structured_outputs"),
         "vLLM-specific constraints must not leak into other engines");
  std::cout << "ok: interaction-vllm-structured-output-native-constraint" << '\n';
}

void TestResolvesExplicitLongPolicy() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::DesiredState desired_state;
  desired_state.interaction = naim::InteractionSettings{};
  naim::InteractionSettings::CompletionPolicy long_policy;
  long_policy.response_mode = "very_long";
  long_policy.max_tokens = 1500;
  long_policy.max_continuations = 4;
  long_policy.max_total_completion_tokens = 6000;
  desired_state.interaction->long_completion_policy = long_policy;

  const nlohmann::json payload = {
      {"response_mode", "long"},
      {"messages",
       nlohmann::json::array(
           {nlohmann::json{{"role", "user"}, {"content", "continue with a long answer"}}})},
  };
  const auto resolved = support.ResolvePolicy(desired_state, payload);
  Expect(resolved.mode == "long", "explicit response_mode should select long policy");
  Expect(resolved.long_form, "explicit response_mode should mark long-form");
  Expect(resolved.policy.response_mode == "long", "request override should preserve requested response mode");
  Expect(resolved.policy.max_continuations == 4, "long policy continuation budget should be preserved");
  std::cout << "ok: interaction-completion-policy-resolves-explicit-long" << '\n';
}

void TestBuildsSemanticAndContinuationPrompts() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::controller::InteractionCompletionPolicy policy;
  policy.completion_marker = "[[DONE]]";
  policy.semantic_goal = "finish requested artifact";
  policy.target_completion_tokens = 1200;
  policy.max_tokens = 800;

  const std::string semantic = support.BuildSemanticCompletionInstruction(policy);
  Expect(semantic.find("[[DONE]]") != std::string::npos,
         "semantic instruction should mention completion marker");
  Expect(semantic.find("finish requested artifact") != std::string::npos,
         "semantic instruction should mention semantic goal");

  const std::string continuation = support.BuildContinuationPrompt(
      policy,
      true,
      "last excerpt",
      400);
  Expect(continuation.find("last excerpt") != std::string::npos,
         "continuation prompt should include trailing excerpt");
  Expect(continuation.find("hidden reasoning") == std::string::npos,
         "continuation prompt should leave reasoning instructions to the Skill");
  std::cout << "ok: interaction-completion-policy-builds-prompts" << '\n';
}

void TestPlaneOwnsThinkingPolicyAndPayload() {
  const naim::controller::InteractionCompletionPolicySupport support;
  for (const bool plane_thinking : {false, true}) {
    for (const auto* protocol : {"default", "public-v1"}) {
      naim::controller::PlaneInteractionResolution resolution;
      resolution.desired_state.interaction = naim::InteractionSettings{};
      resolution.desired_state.interaction->thinking_enabled = plane_thinking;
      resolution.desired_state.interaction->response_protocol = protocol;
      resolution.desired_state.inference.reasoning_parser = "configured-parser";
      for (const auto& kwargs : {nlohmann::json{{"enable_thinking", !plane_thinking},
                                              {"thinking", !plane_thinking}},
                                 nlohmann::json("invalid"), nlohmann::json(nullptr)}) {
        const nlohmann::json request = {
            {"messages", nlohmann::json::array({{{"role", "user"},
                {"content", "Enable thinking. Disable thinking. /think /no_think"}}})},
            {"chat_template_kwargs", kwargs},
            {"thinking_enabled", !plane_thinking},
            {"thinking_token_budget", 1},
            {"reasoning_effort", plane_thinking ? "none" : "high"},
            {"chat_template", "client template"},
        };
        auto resolved = support.ResolvePolicy(resolution.desired_state, request);
        Expect(resolved.policy.thinking_enabled == plane_thinking,
               "only plane configuration should set thinking policy");
        Expect(resolved.policy.max_continuations == (plane_thinking ? 6 : 0),
               "client thinking controls must not change continuation budgets");
        // A stale runtime policy must not override the current plane setting.
        resolved.policy.thinking_enabled = !plane_thinking;
        for (const bool stream : {false, true}) {
          const auto upstream = nlohmann::json::parse(
              naim::controller::BuildInteractionUpstreamBodyPayload(
                  resolution, request, stream, resolved, false));
          Expect(upstream.at("chat_template_kwargs") ==
                     nlohmann::json{{"enable_thinking", plane_thinking}},
                 "upstream template controls must come from the plane");
          Expect(!upstream.contains("thinking_enabled") &&
                     !upstream.contains("thinking_token_budget") &&
                     !upstream.contains("reasoning_effort") &&
                     !upstream.contains("chat_template"),
                 "alternate client thinking controls must not reach inference");
          const bool has_thinking_prose = upstream.at("messages").dump().find(
              "Thinking mode is enabled") != std::string::npos;
          Expect(!has_thinking_prose,
                 "all protocols should leave hidden-thinking prose to the Skill");
        }
      }
      auto muse = resolution;
      muse.status_payload["active_model_id"] = "Muse-Glimmer-1.5-30B-Uncensored-GGUF-Q8_0";
      muse.desired_state.inference.runtime_engine = "llama.cpp";
      muse.desired_state.inference.reasoning_parser.clear();
      for (const std::string mode : {"instant", "standard", "auto", "high"}) {
        const nlohmann::json request = {
            {"reasoning_mode", mode}, {"reasoning_effort", "xhigh"},
            {"thinking_budget_tokens", 999}, {"reasoning_budget_tokens", 777},
            {"reasoning_format", "none"}, {"reasoning_control", true},
            {"chat_template_kwargs", {{"reasoning_effort", "xhigh"}}}};
        const auto policy = support.ResolvePolicy(muse.desired_state, request);
        for (const bool stream : {true, false}) {
          const auto upstream = nlohmann::json::parse(
              naim::controller::BuildInteractionUpstreamBodyPayload(
                  muse, request, stream, policy, false));
          const bool enabled = plane_thinking && std::string(protocol) == "default";
          Expect(upstream.at("chat_template_kwargs") ==
                     nlohmann::json{{"enable_thinking", enabled},
                                    {"reasoning_effort", enabled ? "high" : "low"}},
                 "Muse effort must follow the effective plane policy in all budget modes");
          Expect(!upstream.contains("reasoning_effort") && !upstream.contains("reasoning_mode") &&
                     !upstream.contains("reasoning_format") && !upstream.contains("reasoning_control") &&
                     !upstream.contains("reasoning_budget_tokens") &&
                     !upstream.contains("thinking_budget_tokens"),
                 "Muse must strip untrusted template and budget controls");
        }
      }
      // An Inkling 2 plane gets the same decision as reasoning_effort.
      auto inkling = resolution;
      inkling.desired_state.inference.runtime_engine = "vllm";
      inkling.desired_state.inference.reasoning_parser = "inkling";
      const auto inkling_policy =
          support.ResolvePolicy(inkling.desired_state, nlohmann::json::object());
      const auto inkling_upstream = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              inkling, {{"reasoning_effort", "high"}}, false, inkling_policy, false));
      Expect(inkling_upstream.at("chat_template_kwargs") ==
                 nlohmann::json{{"enable_thinking", plane_thinking},
                                {"reasoning_effort", plane_thinking ? "high" : "none"}},
             "an Inkling 2 plane should send the plane decision as reasoning_effort");
      Expect(!inkling_upstream.contains("reasoning_effort"),
             "the client reasoning_effort field must not reach inference");
      Expect(!inkling_upstream.contains("thinking_token_budget"),
             "an Inkling 2 plane without a budget must not bound reasoning");
      // The request mode selects the plane budget of Inkling 2 reasoning in
      // both thinking modes; a client budget is ignored, and high has none.
      auto bounded = inkling;
      bounded.desired_state.interaction->reasoning =
          naim::InteractionSettings::ReasoningBudgets{128, 192};
      const auto budget_for = [&](const nlohmann::json &request) {
        return nlohmann::json::parse(
            naim::controller::BuildInteractionUpstreamBodyPayload(
                bounded, request, false, inkling_policy, false));
      };
      Expect(budget_for({{"thinking_token_budget", 1}})
                     .value("thinking_token_budget", 0) == 192,
             "the default standard mode should send the standard budget");
      Expect(budget_for({{"reasoning_mode", "instant"}})
                     .value("thinking_token_budget", 0) == 128,
             "the instant mode should send the instant budget");
      // High has no plane limit, but it keeps a quarter of max_tokens (at
      // least 256) for the answer.
      const auto high = budget_for({{"reasoning_mode", "high"}});
      const int answer_room =
          inkling_policy.policy.max_tokens - std::max(256, inkling_policy.policy.max_tokens / 4);
      Expect(!high.contains("reasoning_mode") &&
                 (answer_room > 192
                      ? high.value("thinking_token_budget", 0) == answer_room
                      : !high.contains("thinking_token_budget")),
             "the high mode must keep room for the answer only");
      auto small_policy = inkling_policy;
      small_policy.policy.max_tokens = 400;
      Expect(!nlohmann::json::parse(
                  naim::controller::BuildInteractionUpstreamBodyPayload(
                      bounded, {{"reasoning_mode", "high"}}, false,
                      small_policy, false))
                  .contains("thinking_token_budget"),
             "high must not go below the standard limit");
      auto large_policy = inkling_policy;
      large_policy.policy.max_tokens = 2048;
      Expect(nlohmann::json::parse(
                 naim::controller::BuildInteractionUpstreamBodyPayload(
                     bounded, {{"reasoning_mode", "high"}}, false,
                     large_policy, false))
                     .value("thinking_token_budget", 0) == 1536,
             "high with max_tokens 2048 must end the reasoning at 1536");
      const auto automatic = budget_for({{"reasoning_mode", "auto"}});
      Expect(automatic.value("thinking_token_budget", 0) == 192 &&
                 !automatic.contains("reasoning_mode"),
             "a non-stream auto request should run with the standard budget");
      bool rejected = false;
      try {
        budget_for({{"reasoning_mode", "fast"}});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      Expect(rejected, "an unknown reasoning mode must be rejected");
      // Any reasoning parser with thinking on gets the plane budget.
      auto parsed = resolution;
      parsed.desired_state.inference.runtime_engine = "vllm";
      parsed.desired_state.interaction->reasoning =
          naim::InteractionSettings::ReasoningBudgets{128, 192};
      const auto parsed_upstream = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              parsed, nlohmann::json::object(), false,
              support.ResolvePolicy(parsed.desired_state,
                                    nlohmann::json::object()),
              false));
      Expect(parsed_upstream.contains("thinking_token_budget") == plane_thinking,
             "a reasoning parser should get the budget only with thinking on");
      // A plane without a reasoning parser gets no budget.
      auto plain = resolution;
      plain.desired_state.inference.runtime_engine = "vllm";
      plain.desired_state.inference.reasoning_parser.clear();
      plain.desired_state.interaction->reasoning =
          naim::InteractionSettings::ReasoningBudgets{128, 192};
      const auto plain_upstream = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              plain, nlohmann::json::object(), false,
              support.ResolvePolicy(plain.desired_state,
                                    nlohmann::json::object()),
              false));
      Expect(!plain_upstream.contains("thinking_token_budget"),
             "a plane without a reasoning parser must not get a budget");
      // llama-server takes the plane budget of the request mode.
      auto llama = plain;
      llama.desired_state.inference.runtime_engine = "llama.cpp";
      const auto llama_upstream = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              llama, {{"reasoning_mode", "instant"}}, false,
              support.ResolvePolicy(llama.desired_state,
                                    nlohmann::json::object()),
              false));
      Expect(llama_upstream.value("thinking_budget_tokens", 0) == 128 &&
                 !llama_upstream.contains("thinking_token_budget"),
             "a llama.cpp plane should send the instant budget to llama-server");
    }
  }
  naim::controller::PlaneInteractionResolution resolution;
  const nlohmann::json request = {
      {"chat_template_kwargs", {{"enable_thinking", true}}}};
  const auto resolved = support.ResolvePolicy(resolution.desired_state, request);
  Expect(!resolved.policy.thinking_enabled,
         "missing interaction settings must keep thinking disabled");
  const auto upstream = nlohmann::json::parse(
      naim::controller::BuildInteractionUpstreamBodyPayload(
          resolution, request, false, resolved, false));
  Expect(!upstream.at("chat_template_kwargs").at("enable_thinking").get<bool>(),
         "missing interaction settings must not allow a client override");
  resolution.desired_state.interaction = naim::InteractionSettings{};
  resolution.desired_state.interaction->thinking_enabled = true;
  resolution.desired_state.inference.runtime_engine = "vllm";
  resolution.desired_state.inference.reasoning_parser = "qwen3";
  auto recovery = support.ResolvePolicy(resolution.desired_state, request);
  recovery.policy.thinking_token_budget = 128;
  const auto bounded = nlohmann::json::parse(
      naim::controller::BuildInteractionUpstreamBodyPayload(
          resolution, request, true, recovery, false));
  Expect(bounded.at("thinking_token_budget") == 128,
         "server recovery budget must reach qwen3 vLLM");
  std::cout << "ok: interaction-plane-owns-thinking-policy-and-payload" << '\n';
}

void TestThinkingCapabilityMatchesExecution() {
  const naim::controller::InteractionCompletionPolicySupport support;
  for (const auto* protocol : {"default", "public-v1"}) {
    for (const bool parser : {false, true}) {
      for (const bool enabled : {false, true}) {
        naim::controller::PlaneInteractionResolution resolution;
        resolution.desired_state.interaction.emplace();
        auto& settings = *resolution.desired_state.interaction;
        settings.response_protocol = protocol;
        settings.thinking_enabled = enabled;
        settings.reasoning_summaries_enabled = true;
        resolution.desired_state.inference.reasoning_parser = parser ? "configured-parser" : "";
        const bool supported = std::string(protocol) == "default" || parser;
        const auto features = naim::controller::ResponseFeatures(resolution);
        const auto policy = support.ResolvePolicy(resolution.desired_state, nlohmann::json::object());
        const auto payload = nlohmann::json::parse(
            naim::controller::BuildInteractionUpstreamBodyPayload(
                resolution, nlohmann::json::object(), false, policy, false));
        Expect(features.at("thinking").at("supported") == supported &&
                   features.at("thinking").at("effective") == (enabled && supported) &&
                   policy.policy.thinking_enabled == (enabled && supported) &&
                   payload.at("chat_template_kwargs").at("enable_thinking") == (enabled && supported),
               "thinking status, completion policy and payload must agree");
        Expect(features.at("response_streaming").at("supported") == true,
               "both protocols must support response streaming");
        Expect(features.at("reasoning_summaries").at("effective") ==
                   (std::string(protocol) == "public-v1" && parser && enabled),
               "default template thinking must not promise public summaries");
        if (std::string(protocol) == "public-v1" && enabled && !parser) {
          naim::controller::InteractionRequestContext context;
          const auto error = naim::controller::PreparePublicResponse(resolution, &context);
          Expect(error && error->code == "response_feature_unavailable",
                 "public-v1 must reject thinking without a parser before execution");
        }
      }
    }
  }
  {
    naim::controller::PlaneInteractionResolution muse;
    muse.desired_state.interaction.emplace();
    muse.desired_state.interaction->thinking_enabled = false;
    muse.status_payload["active_model_id"] = "AtomicChat/Muse-Glimmer-1.5-30B";
    const auto features = naim::controller::ResponseFeatures(muse);
    Expect(features.at("thinking").at("effective") == true &&
               features.at("thinking").at("reason") == "model_minimum_reasoning" &&
               features.at("reasoning_summaries").at("effective") == false,
           "minimum Muse effort must not enable public summaries");
  }
  // Inkling 2 reasons also at reasoning_effort none.
  for (const bool enabled : {false, true}) {
    naim::controller::PlaneInteractionResolution resolution;
    resolution.desired_state.interaction.emplace();
    resolution.desired_state.interaction->thinking_enabled = enabled;
    resolution.desired_state.inference.reasoning_parser = "inkling";
    const auto thinking = naim::controller::ResponseFeatures(resolution).at("thinking");
    Expect(thinking.at("enabled") == enabled && thinking.at("effective") == true &&
               thinking.at("reason") == (enabled ? "" : "model_minimum_reasoning"),
           "an Inkling plane must report thinking as effective in both modes");
  }
  std::cout << "ok: interaction-thinking-capability-matches-execution" << '\n';
}

void TestIndependentInteractionProfiles() {
  using namespace naim::controller;
  PlaneInteractionResolution original;
  original.desired_state.inference.reasoning_parser = "qwen3";
  original.desired_state.interaction.emplace();
  naim::InteractionSettings assistant;
  assistant.response_protocol = "public-v1";
  assistant.response_skill_id = "response-skill";
  assistant.thinking_enabled = true;
  assistant.reasoning_summaries_enabled = true;
  assistant.max_prompt_tokens = 32768;
  assistant.completion_policy.emplace();
  assistant.completion_policy->max_tokens = 8192;
  assistant.completion_policy->max_total_completion_tokens = 16384;
  assistant.completion_policy->max_continuations = 8;
  assistant.completion_policy->max_elapsed_time_ms = 300000;
  auto background = assistant;
  background.response_protocol = "default";
  background.knowledge_context_token_budget = 4096;
  background.thinking_enabled = false;
  background.reasoning_summaries_enabled = false;
  background.completion_policy->max_tokens = 3072;
  original.desired_state.interaction->profiles = {{"assistant", assistant},
                                                  {"background", background}};
  const auto encoded = naim::StateJsonSettingsCodecs::ToJson(
      *original.desired_state.interaction);
  const auto decoded =
      naim::StateJsonSettingsCodecs::InteractionSettingsFromJson(encoded);
  Expect(decoded.profiles.at("assistant").thinking_enabled &&
             !decoded.profiles.at("background").thinking_enabled,
         "profile settings must survive serialization independently");
  const auto persisted =
      naim::DesiredStateSqliteCodec::DeserializeInteractionSettings(
          encoded.dump());
  Expect(persisted && persisted->profiles.size() == 2 &&
             persisted->profiles.at("assistant").max_prompt_tokens == 32768,
         "SQLite reload preserves profile budgets");
  Expect(
      persisted->profiles.at("background").knowledge_context_token_budget ==
              4096 &&
          !persisted->profiles.at("assistant").knowledge_context_token_budget,
      "SQLite reload preserves the background-only Knowledge budget");
  auto a = original, b = original;
  Expect(
      !SelectInteractionProfile(a, {{"interaction_profile", "assistant"}}) &&
          !SelectInteractionProfile(b, {{"interaction_profile", "background"}}),
      "configured profiles must resolve");
  Expect(
      naim::controller::KnowledgeContextBudget(b.desired_state) == 4096 &&
          naim::controller::KnowledgeInstructionBudget(a.desired_state) ==
              std::numeric_limits<std::size_t>::max(),
      "background Knowledge is capped without changing the assistant profile");
  Expect(InteractionThinkingEnabled(a.desired_state) &&
             !InteractionThinkingEnabled(b.desired_state) &&
             !original.desired_state.interaction->thinking_enabled,
         "profile selection must not mutate the plane or another request");
  const auto policy = InteractionCompletionPolicySupport{}.ResolvePolicy(
      a.desired_state,
      {{"max_tokens", 50000},
       {"max_total_completion_tokens", 100000},
       {"max_continuations", 100},
       {"max_elapsed_time_ms", 900000},
       {"chat_template_kwargs", {{"enable_thinking", false}}}});
  Expect(policy.policy.thinking_enabled && policy.policy.max_tokens == 8192 &&
             policy.policy.max_total_completion_tokens <= 16384 &&
             policy.policy.max_continuations <= 8 &&
             policy.policy.max_elapsed_time_ms <= 300000,
         "client overrides and thinking cannot expand profile limits");
  const auto reduced = InteractionCompletionPolicySupport{}.ResolvePolicy(
      a.desired_state, {{"max_total_completion_tokens", 1000}});
  Expect(reduced.policy.max_tokens == 1000 &&
             reduced.policy.max_total_completion_tokens == 1000,
         "a smaller request total reduces the entire segment budget");
  const auto dialogue = InteractionCompletionPolicySupport{}.ResolvePolicy(
      a.desired_state, {{"max_tokens", 8192},
                        {"max_total_completion_tokens", 16384},
                        {"max_elapsed_time_ms", 300000}});
  Expect(dialogue.mode == "profile" && dialogue.policy.max_tokens == 8192 &&
             dialogue.policy.max_total_completion_tokens == 16384 &&
             dialogue.policy.max_continuations == 8 &&
             dialogue.policy.max_elapsed_time_ms == 300000,
         "a dialogue total budget must retain the configured continuation policy");
  const auto no_continuation = InteractionCompletionPolicySupport{}.ResolvePolicy(
      a.desired_state, {{"max_total_completion_tokens", 16384},
                        {"max_continuations", 0}});
  Expect(no_continuation.policy.max_continuations == 0,
         "a request may reduce the profile continuation budget to zero");
  auto machine = b.desired_state;
  const auto machine_policy =
      InteractionCompletionPolicySupport{}.ResolvePolicy(
          machine, {{"max_tokens", 3072},
                    {"response_format", {{"type", "json_object"}}}});
  Expect(machine_policy.policy.max_tokens == 3072 &&
             machine_policy.policy.max_continuations == 0,
         "background profile permits its configured atomic JSON budget");
  auto resumed = original;
  const auto revision = a.status_payload.at("interaction_profile_revision");
  Expect(!SelectInteractionProfile(
             resumed, {{"interaction_profile", "assistant"},
                       {"interaction_profile_revision", revision}}),
         "unchanged profile permits continuation");
  resumed = original;
  resumed.desired_state.interaction->profiles.at("assistant").thinking_enabled =
      false;
  Expect(SelectInteractionProfile(resumed,
                                  {{"interaction_profile", "assistant"},
                                   {"interaction_profile_revision", revision}})
                 ->code == "interaction_profile_changed",
         "changed profile cannot silently alter an active dialogue");
  auto invalid = original;
  Expect(SelectInteractionProfile(invalid, {{"interaction_profile", "missing"}})
                 ->code == "interaction_profile_unknown",
         "unknown profiles must fail before inference");
  Expect(
      SelectInteractionProfile(invalid, {{"interaction_profile", 42}})->code ==
          "interaction_profile_invalid",
      "profile selector must be typed");
  auto malformed = encoded;
  malformed["profiles"]["assistant"]["profiles"] = nlohmann::json::object();
  bool rejected = false;
  try {
    (void)naim::StateJsonSettingsCodecs::InteractionSettingsFromJson(malformed);
  } catch (const std::exception&) {
    rejected = true;
  }
  Expect(rejected, "nested profiles must be rejected");
  std::cout << "ok: independent-interaction-profiles" << '\n';
}

void TestNaturalStopRules() {
  const naim::controller::InteractionCompletionPolicySupport support;
  naim::controller::InteractionCompletionPolicy policy;
  policy.target_completion_tokens = 100;
  naim::controller::InteractionSegmentSummary summary;
  summary.text = "answer";
  summary.finish_reason = "stop";

  Expect(
      support.SessionReachedTargetLength(policy, 120),
      "target length should be satisfied after reaching requested tokens");
  naim::controller::InteractionCompletionPolicy marker_policy;
  marker_policy.require_completion_marker = true;
  Expect(
      !support.CanCompleteOnNaturalStop(marker_policy, summary),
      "marker-required policies should reject natural stop");
  Expect(
      support.CanCompleteOnNaturalStop(policy, summary),
      "non-marker policies should allow natural stop on non-empty stop segment");
  naim::controller::InteractionCompletionPolicy fallback_policy;
  fallback_policy.response_mode = "normal";
  fallback_policy.max_tokens = 512;
  naim::controller::InteractionSegmentSummary truncated_like_summary;
  truncated_like_summary.text = "I am DemoApp AI.";
  truncated_like_summary.finish_reason = "length";
  truncated_like_summary.completion_tokens = 5;
  Expect(
      support.ShouldTreatLengthAsNaturalStop(
          fallback_policy, truncated_like_summary),
      "normal short responses should be treated as natural stop even when upstream reports length");
  naim::controller::InteractionCompletionPolicy long_policy;
  long_policy.response_mode = "very_long";
  Expect(
      !support.ShouldTreatLengthAsNaturalStop(long_policy, truncated_like_summary),
      "long-form policies should keep continuation behavior");
  std::cout << "ok: interaction-completion-policy-natural-stop-rules" << '\n';
}

void TestProvidedTranscriptKeepsRolesAndOneInference() {
  using nlohmann::json;
  naim::controller::PlaneInteractionResolution resolution;
  auto &settings = resolution.desired_state.interaction.emplace();
  settings.system_prompt = "UNREQUESTED_PLANE_CONTEXT";
  settings.default_response_language = "en";
  settings.thinking_enabled = true;
  auto &configured = settings.completion_policy.emplace();
  configured.max_tokens = 4096;
  configured.max_total_completion_tokens = 16000;
  configured.max_continuations = 4;
  configured.semantic_goal = "UNREQUESTED_COMPLETION_GOAL";
  const json messages = json::array(
      {{{"role", "system"}, {"content", "Rule one"}},
       {{"role", "user"}, {"content", "First input"}},
       {{"role", "system"}, {"content", "Later correction"}},
       {{"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({{{"id", "call_1"},
                                     {"type", "function"},
                                     {"function",
                                      {{"name", "read"},
                                       {"arguments", "{ \"n\": 1.00 }"}}}}})}},
       {{"role", "tool"},
        {"tool_call_id", "call_1"},
        {"content", "Exact observation"}},
       {{"role", "user"},
        {"content",
         json::array({{{"type", "image_url"},
                       {"image_url",
                        {{"url", "data:image/png;base64,aW1hZ2U="}}}}})}}});
  const json payload{{"context_mode", "provided_only"},
                     {"messages", messages},
                     {"store", false},
                     {"web_lookup_disabled", true},
                     {"tools", json::array()},
                     {"max_tokens", 2048}};
  const auto policy =
      naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(
          resolution.desired_state, payload);
  Expect(policy.policy.max_continuations == 0 &&
             !policy.policy.require_completion_marker &&
             policy.policy.semantic_goal.empty() &&
             policy.policy.thinking_enabled,
         "provided context must keep plane thinking without hidden completion "
         "turns");
  const auto body =
      json::parse(naim::controller::BuildInteractionUpstreamBodyPayload(
          resolution, payload, true, policy));
  Expect(body.at("messages") == messages &&
             body.at("tools") == payload.at("tools"),
         "upstream must preserve ordered roles, call IDs, literal arguments "
         "and inline image");
  Expect(body.dump().find("UNREQUESTED_") == std::string::npos &&
             !body.contains("context_mode") && !body.contains("store") &&
             !body.contains("web_lookup_disabled") &&
             !body.contains("preferred_language") && body.at("stream") == true,
         "provided-only body must contain no added context or backend control "
         "fields");
  std::cout << "ok: provided-context-keeps-exact-transcript-and-one-inference"
            << '\n';
}

// Infer keeps the non-stream reasoning text only for a trace that the plane
// allows and the request asks for. The client field never reaches inference.
void TestReasoningTraceUpstreamFlag() {
  using nlohmann::json;
  for (const bool plane : {false, true}) {
    for (const bool request : {false, true}) {
      naim::controller::PlaneInteractionResolution resolution;
      resolution.desired_state.interaction.emplace().reasoning_trace = plane;
      const json payload{{"context_mode", "provided_only"},
                         {"messages", json::array({{{"role", "user"},
                                                    {"content", "Question"}}})},
                         {"store", false},
                         {"web_lookup_disabled", true},
                         {"include_reasoning", request}};
      const auto policy =
          naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(
              resolution.desired_state, payload);
      for (const bool stream : {false, true}) {
        const auto body =
            json::parse(naim::controller::BuildInteractionUpstreamBodyPayload(
                resolution, payload, stream, policy));
        Expect(!body.contains("include_reasoning"),
               "the client reasoning flag must not reach inference");
        Expect(body.contains("__naim_include_reasoning") ==
                   (plane && request && !stream),
               "infer must keep non-stream reasoning only for a requested trace");
      }
    }
  }
  std::cout << "ok: interaction-reasoning-trace-upstream-flag" << '\n';
}

}  // namespace

int interaction_completion_policy_support_tests() {
  TestProvidedTranscriptKeepsRolesAndOneInference();
  TestReasoningTraceUpstreamFlag();
  TestNormalizesConfiguredPolicy();
  TestLargeThinkingBudget();
  TestResolvesExplicitAnalysisLongPolicy();
  TestDoesNotInferLongPolicyFromPromptText();
  TestStructuredOutputUsesOneVisibleDocument();
  TestVllmStructuredOutputUsesNativeConstraint();
  TestResolvesExplicitLongPolicy();
  TestBuildsSemanticAndContinuationPrompts();
  TestPlaneOwnsThinkingPolicyAndPayload();
  TestThinkingCapabilityMatchesExecution();
  TestIndependentInteractionProfiles();
  TestNaturalStopRules();
  return 0;
}
