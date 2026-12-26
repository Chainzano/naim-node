#include "naim/state/plane_runtime_token.h"

#include <openssl/crypto.h>

#include "naim/security/crypto_utils.h"

namespace naim {

namespace {

std::string TokenEnvironmentName(InstanceRole role) {
  return std::string(role == InstanceRole::SkillRunner ? kSkillRunnerTokenEnvironment
                                                       : kPlaneRuntimeTokenEnvironment);
}

}  // namespace

bool UsesPlaneRuntimeToken(InstanceRole role) {
  return role == InstanceRole::Skills || role == InstanceRole::SkillRunner ||
         role == InstanceRole::Interaction || role == InstanceRole::Office;
}

std::optional<std::string> FindPlaneRuntimeToken(const DesiredState& state) {
  for (const auto& instance : state.instances) {
    if (!UsesPlaneRuntimeToken(instance.role)) {
      continue;
    }
    const auto token = instance.environment.find(TokenEnvironmentName(instance.role));
    if (token != instance.environment.end() && !token->second.empty()) {
      return token->second;
    }
  }
  return std::nullopt;
}

bool SetPlaneRuntimeToken(DesiredState* state, const std::string& token) {
  if (state == nullptr || token.empty()) {
    return false;
  }
  bool updated = false;
  for (auto& instance : state->instances) {
    if (instance.role == InstanceRole::Infer && state->protected_plane &&
        state->inference.runtime_engine == "llama.cpp" && state->inference.enable_prefix_caching) {
      instance.environment["NAIM_INFER_KV_KEY"] = ComputeHmacSha256Hex(token, "naim-infer-kv-v1");
      updated = true;
    }
    if (!UsesPlaneRuntimeToken(instance.role)) {
      continue;
    }
    instance.environment[TokenEnvironmentName(instance.role)] = token;
    updated = true;
  }
  return updated;
}

void RemovePlaneRuntimeToken(DesiredState* state) {
  if (state == nullptr) {
    return;
  }
  for (auto& instance : state->instances) {
    instance.environment.erase("NAIM_INFER_KV_KEY");
    instance.environment.erase(std::string(kPlaneRuntimeTokenEnvironment));
    instance.environment.erase(std::string(kSkillRunnerTokenEnvironment));
  }
  for (auto& link : state->plane_links) {
    link.key.clear();
  }
}

std::string PlaneLinkKey(const std::string& plane_runtime_token) {
  return ComputeHmacSha256Hex(plane_runtime_token, "naim-plane-link-v1");
}

bool PlaneRuntimeTokenMatches(std::string_view presented, std::string_view expected) {
  return !expected.empty() && presented.size() == expected.size() &&
         CRYPTO_memcmp(presented.data(), expected.data(), expected.size()) == 0;
}

}  // namespace naim
