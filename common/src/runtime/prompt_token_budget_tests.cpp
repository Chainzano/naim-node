#include "naim/runtime/prompt_token_budget.h"
#include "naim/runtime/prompt_token_budget_error.h"

#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>

using nlohmann::json;
namespace {
void Check(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
class Tokenizer final : public naim::runtime::PromptTokenizer {
public:
  mutable std::vector<json> requests;
  mutable std::vector<json> template_requests;
  mutable int property_requests = 0;
  bool legacy = false;
  json rendered_tokens = {{"tokens", json::array({1, 23, 45})}};
  json result = {{"count", 100}, {"max_model_len", 4096}};
  json Tokenize(const json &input) const override {
    requests.push_back(input);
    if (legacy)
      return input.contains("content") ? rendered_tokens
                                       : json{{"tokens", json::array()}};
    return result;
  }
  json ApplyTemplate(const json &input) const override {
    template_requests.push_back(input);
    if (!legacy)
      throw std::runtime_error("No template fallback expected");
    return {{"prompt", "<chat>Точный текст\r\n</chat>"}};
  }
  json Properties() const override {
    ++property_requests;
    if (!legacy)
      throw std::runtime_error("No property fallback expected");
    return {{"default_generation_settings", {{"n_ctx", 3072}}}};
  }
};
json Payload() {
  return {
      {"model", "pinned-model"},
      {"messages",
       json::array(
           {{{"role", "user"},
             {"content",
              json::array({{{"type", "text"}, {"text", "Точный текст\r\n"}},
                           {{"type", "image_url"},
                            {"image_url",
                             {{"url", "data:image/png;base64,AA=="}}}}})}}})},
      {"tools", json::array({{{"type", "function"},
                              {"function", {{"name", "read_source"}}}}})},
      {"tool_choice", "auto"},
      {"chat_template_kwargs", {{"enable_thinking", true}}},
      {"max_tokens", 512},
      {"__naim_max_prompt_tokens", 3000}};
}
} // namespace
int prompt_token_budget_tests() {
  Tokenizer tokenizer;
  const naim::runtime::PromptTokenBudget budget(tokenizer);
  const auto payload = Payload();
  const auto measurement = budget.Inspect(payload);
  Check(measurement.at("admitted") == true &&
            measurement.at("generation_calls") == 0 &&
            measurement.at("details").at("prompt_tokens") == 100,
        "Inspection did not report exact tokenizer admission");
  Check(tokenizer.requests.size() == 1 &&
            tokenizer.requests[0].at("messages") == payload.at("messages") &&
            tokenizer.requests[0].at("tools") == payload.at("tools") &&
            tokenizer.requests[0].at("chat_template_kwargs") ==
                payload.at("chat_template_kwargs") &&
            tokenizer.requests[0].at("add_generation_prompt") == true &&
            !tokenizer.requests[0].contains("__naim_max_prompt_tokens"),
        "Inspection omitted actual media/tools/template or leaked internal "
        "budget fields");
  Check(payload == Payload(), "Inspection changed its caller payload");
  tokenizer.result["count"] = 3001;
  Check(budget.Inspect(payload).at("admitted") == false,
        "Configured prompt policy was ignored");
  tokenizer.result["count"] = 200;
  tokenizer.result["max_model_len"] = 768;
  Check(budget.Inspect(payload).at("admitted") == false,
        "Output and safety reservation were omitted");
  tokenizer.result["count"] = 3328;
  tokenizer.result["max_model_len"] = 4096;
  auto model_only = payload;
  model_only.erase("__naim_max_prompt_tokens");
  Check(budget.Inspect(model_only).at("admitted") == true,
        "A request without a separate prompt cap lost its model-window check");
  tokenizer.result["count"] = 3329;
  Check(budget.Inspect(model_only).at("admitted") == false,
        "The exact final model-window boundary was not enforced");
  bool unavailable = false;
  tokenizer.result = {{"count", "guessed"}};
  try {
    (void)budget.Inspect(payload);
  } catch (const naim::runtime::PromptTokenBudgetError &error) {
    unavailable =
        error.status_code == 503 &&
        error.payload.at("error").at("code") == "token_count_unavailable";
  }
  Check(unavailable, "A missing tokenizer became an estimated token budget");
  auto disabled = payload;
  disabled["__naim_max_prompt_tokens"] = 0;
  tokenizer.requests.clear();
  const auto prepared = budget.Prepare(disabled);
  Check(!prepared.contains("__naim_max_prompt_tokens") &&
            tokenizer.requests.empty(),
        "Disabled legacy preparation leaked an internal field or called the "
        "tokenizer");
  Tokenizer legacy;
  legacy.legacy = true;
  const naim::runtime::PromptTokenBudget legacy_budget(legacy);
  const json chat_input{{"messages", payload.at("messages")},
                        {"tools", payload.at("tools")},
                        {"add_generation_prompt", false}};
  std::atomic<bool> render_first{false};
  const auto counted = legacy_budget.Measure(chat_input, 0, &render_first);
  Check(counted.count == 3 && counted.model_context == 3072 &&
            legacy.requests.size() == 2 &&
            legacy.requests.front() == chat_input &&
            legacy.template_requests == std::vector<json>{chat_input} &&
            legacy.requests.back() ==
                json{{"content", "<chat>Точный текст\r\n</chat>"},
                     {"add_special", true}, {"parse_special", true}} &&
            legacy.property_requests == 1,
        "Worker measurement changed the legacy rendered prompt or guessed its context");

  Check(render_first.load(), "A successful empty probe should select rendered input");
  auto different = chat_input;
  different["messages"][0]["content"] = "Updated message";
  legacy.rendered_tokens = {{"tokens", json::array({8, 9})}};
  const auto next = legacy_budget.Measure(different, 0, &render_first);
  Check(next.count == 2 && legacy.requests.size() == 3 &&
            legacy.template_requests.back() == different && legacy.property_requests == 2,
        "Reuse the capability only, never a count, context or prompt");
  Tokenizer worker_reply;
  worker_reply.result = {{"count", counted.count},
                         {"max_model_len", counted.model_context}};
  const auto compact = naim::runtime::PromptTokenBudget(worker_reply).Inspect(payload);
  Check(compact.at("details").at("prompt_tokens") == counted.count &&
            compact.at("details").at("max_model_len") == counted.model_context &&
            worker_reply.requests.size() == 1 &&
            worker_reply.template_requests.empty() && worker_reply.property_requests == 0,
        "A worker measurement did not finish in one upstream request");
  legacy.rendered_tokens = {{"tokens", json::array({1, "invalid"})}};
  unavailable = false;
  try {
    (void)legacy_budget.Measure(chat_input, 0, &render_first);
  } catch (const naim::runtime::PromptTokenBudgetError &error) {
    unavailable = error.status_code == 503 &&
                  error.payload.at("error").at("code") == "token_count_unavailable";
  }
  Check(unavailable, "A malformed legacy result supplied a token count");
  std::cout << "Prompt budget inspection passed; no model generation\n";
  return 0;
}
