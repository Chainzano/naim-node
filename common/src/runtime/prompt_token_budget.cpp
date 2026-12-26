#include "naim/runtime/prompt_token_budget.h"

#include <stdexcept>
#include <nlohmann/json.hpp>

#include "naim/runtime/prompt_token_budget_error.h"

namespace naim::runtime {

PromptTokenBudget::PromptTokenBudget(const PromptTokenizer& tokenizer) : tokenizer_(tokenizer) {}

nlohmann::json PromptTokenBudget::Prepare(nlohmann::json payload,
                                          std::int64_t model_context) const {
  const auto limit = payload.value("__naim_max_prompt_tokens", std::int64_t{0});
  if (limit <= 0) {
    payload.erase("__naim_max_prompt_tokens");
    return payload;
  }
  const auto measurement = Inspect(payload, model_context);
  if (!measurement.at("admitted").get<bool>())
    throw PromptTokenBudgetError(400, {{"code", "context_length_exceeded"},
                                       {"retryable", false},
                                       {"details", measurement.at("details")}});
  payload.erase("__naim_max_prompt_tokens");
  return payload;
}

PromptTokenMeasurement PromptTokenBudget::Measure(
    const nlohmann::json& input, std::int64_t model_context,
    std::atomic<bool>* render_first) const {
  using nlohmann::json;
  std::int64_t count = -1;
  try {
    // Only a worker bound to one local engine may retain this capability.
    // Always render and tokenize new content and check the current context.
    const bool known = render_first && render_first->load(std::memory_order_relaxed);
    json result;
    if (!known) result = tokenizer_.Tokenize(input);
    bool learned = false;
    if (result.is_object() && result.value("count", json{}).is_number_integer()) {
      count = result.at("count").get<std::int64_t>();
      if (result.value("max_model_len", json{}).is_number_integer())
        model_context = result.at("max_model_len").get<std::int64_t>();
    } else if (known || (result.is_object() && result.contains("tokens") &&
                         result.at("tokens").is_array())) {
      learned = !known && !result.contains("count") && result.at("tokens").empty();
      const auto rendered = tokenizer_.ApplyTemplate(input);
      const auto& prompt = rendered.at("prompt").get_ref<const std::string&>();
      if (prompt.empty()) throw std::runtime_error("empty rendered prompt");
      result = tokenizer_.Tokenize(
          {{"content", prompt}, {"add_special", true}, {"parse_special", true}});
      const auto& tokens = result.at("tokens");
      if (!tokens.is_array() || tokens.empty())
        throw std::runtime_error("rendered prompt has no tokens");
      for (const auto& token : tokens)
        if (!token.is_number_integer()) throw std::runtime_error("invalid token ID");
      count = static_cast<std::int64_t>(tokens.size());
    }
    if (model_context <= 0) {
      const auto props = tokenizer_.Properties();
      model_context = props.at("default_generation_settings").at("n_ctx").get<std::int64_t>();
    }
    if (count < 0 || model_context <= 0)
      throw std::runtime_error("invalid prompt budget measurement");
    if (render_first && learned)
      render_first->store(true, std::memory_order_relaxed);
  } catch (const std::exception&) {
    throw PromptTokenBudgetError(503, {{"code", "token_count_unavailable"}, {"retryable", true}});
  }
  return {count, model_context};
}

nlohmann::json PromptTokenBudget::Inspect(const nlohmann::json& payload,
                                          std::int64_t model_context) const {
  using nlohmann::json;
  const auto limit = payload.value("__naim_max_prompt_tokens", std::int64_t{0});
  json input;
  std::int64_t output;
  try {
    input = {{"messages", payload.at("messages")}, {"add_generation_prompt", true}};
    for (const auto* field : {"model", "tools", "tool_choice", "chat_template_kwargs",
                              "chat_template", "reasoning_effort", "add_generation_prompt",
                              "continue_final_message", "add_special_tokens"})
      if (payload.contains(field)) input[field] = payload.at(field);
    output = payload.value("max_tokens", std::int64_t{512});
    if (output <= 0)
      throw std::runtime_error("invalid output token reservation");
  } catch (const std::exception&) {
    throw PromptTokenBudgetError(503, {{"code", "token_count_unavailable"}, {"retryable", true}});
  }
  const auto [count, model_context_limit] = Measure(input, model_context);
  const bool context_fits = output < model_context_limit &&
                            model_context_limit - output > 256 &&
                            count <= model_context_limit - output - 256;
  return {{"schema", "naim.prompt-budget.v1"},
          {"admitted", (limit <= 0 || count <= limit) && context_fits},
          {"generation_calls", 0},
          {"details",
           {{"prompt_tokens", count},
            {"max_prompt_tokens", limit > 0 ? limit : model_context_limit},
            {"max_model_len", model_context_limit},
            {"max_tokens", output},
            {"safety_tokens", 256}}}};
}

}  // namespace naim::runtime
