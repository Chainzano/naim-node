#include "naim/control/interaction/interaction_kv_scope.h"

#include <algorithm>
#include <stdexcept>

#include "naim/security/crypto_utils.h"

namespace naim::controller {
namespace {

bool ScopeEnabled(const DesiredState& state) {
  return state.protected_plane && state.inference.runtime_engine == "llama.cpp" &&
         state.inference.enable_prefix_caching && !state.plane_name.empty();
}

}  // namespace

bool IsInteractionKvScope(std::string_view value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](char ch) {
           return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
         });
}

std::string BuildInteractionKvScope(const DesiredState& state,
                                    std::string_view owner_kind,
                                    std::optional<int> owner_user_id) {
  if (!ScopeEnabled(state)) return {};
  constexpr std::string_view external_prefix = "external_subject:";
  const auto separator = owner_kind.rfind(':');
  const bool scoped_service = owner_kind.starts_with(external_prefix) &&
                              separator > external_prefix.size() &&
                              separator != std::string_view::npos &&
                              separator + 1 < owner_kind.size();
  constexpr std::string_view connection_prefix = "secured_connection:";
  const bool secured_connection = owner_kind.starts_with(connection_prefix) &&
                                  owner_kind.size() > connection_prefix.size();
  const bool known_user = owner_kind == "user" && owner_user_id && *owner_user_id > 0;
  if (!known_user && !scoped_service && !secured_connection) return {};

  // Rotating the process-local secret invalidates old caches after a restart.
  static const std::string key = RandomTokenBase64(32);
  if (key.empty()) throw std::runtime_error("Cannot initialize the interaction KV scope key");
  const auto identity = nlohmann::json::array(
      {"naim.interaction.kv-scope.v1", state.plane_name, std::string(owner_kind),
       owner_user_id ? nlohmann::json(*owner_user_id) : nlohmann::json(nullptr)});
  return ComputeHmacSha256Hex(key, identity.dump());
}

std::string SignInteractionKvScope(const DesiredState& state,
                                   const std::string& runtime_token,
                                   const std::string& scope) {
  if (!ScopeEnabled(state) || runtime_token.empty() || !IsInteractionKvScope(scope)) return {};
  return ComputeHmacSha256Hex(ComputeHmacSha256Hex(runtime_token, "naim-infer-kv-v1"), scope);
}

void RemoveInteractionKvScope(nlohmann::json& payload) {
  if (!payload.is_object()) return;
  payload.erase(kInteractionKvScopePayloadKey);
  payload.erase(kInteractionKvProofPayloadKey);
}

void ApplyInteractionKvScope(nlohmann::json& payload, const DesiredState& state,
                             const std::string& trusted_scope,
                             const std::string& trusted_proof) {
  RemoveInteractionKvScope(payload);
  if (payload.is_object() && ScopeEnabled(state) && IsInteractionKvScope(trusted_scope) &&
      IsInteractionKvScope(trusted_proof)) {
    payload[kInteractionKvScopePayloadKey] = trusted_scope;
    payload[kInteractionKvProofPayloadKey] = trusted_proof;
  }
}

}  // namespace naim::controller
