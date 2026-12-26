#pragma once

#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace naim::runtime {

struct ModelIdentity {
  std::string model_id;
  std::string served_model_name;
  std::string cached_local_model_path;
  std::string cached_runtime_model_path;
  std::string runtime_profile;
  std::vector<std::string> llama_args;
};

enum class ModelFamily {
  Generic,
  QwenLegacyChat,
  Gemma4,
  MuseGlimmer,
};

struct ModelAdapterPolicy {
  bool thinking_enabled = false;
  // The model template reads reasoning_effort (Inkling 2) as its thinking
  // switch. Other templates can reject this variable.
  bool reasoning_effort_control = false;
};

class ModelAdapter final {
 public:
  static ModelIdentity IdentityFromActiveModelJson(const nlohmann::json& value);
  static ModelFamily DetectFamily(const ModelIdentity& identity);

  static void AdaptInteractionPayload(
      nlohmann::json* payload,
      const ModelIdentity& identity,
      const ModelAdapterPolicy& policy);
  static void AdaptLaunchArgs(
      std::vector<std::string>* args,
      const ModelIdentity& identity);
  // Adds the llama-server speculative decoding arguments of
  // runtime.speculative_config after the renderer resolves the replica method.
  static void AppendSpeculativeLaunchArgs(
      std::vector<std::string>* args,
      const nlohmann::json& speculative_config);
  static std::string BuildLegacyChatPrompt(
      const nlohmann::json& payload,
      const ModelIdentity& identity);
  static std::string SanitizeVisibleText(
      std::string text,
      const ModelIdentity& identity);
  // Removes the model reasoning text. With keep_reasoning, the text stays as
  // choices[].message.reasoning_content for the interaction layer.
  static void SanitizeChatCompletionPayload(
      nlohmann::json* payload,
      const ModelIdentity& identity,
      bool keep_reasoning = false);
};

std::string ToString(ModelFamily family);

}  // namespace naim::runtime
