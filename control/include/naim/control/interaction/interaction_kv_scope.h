#pragma once

#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "naim/state/models.h"

namespace naim::controller {

inline constexpr char kInteractionKvScopePayloadKey[] = "__naim_kv_scope";
inline constexpr char kInteractionKvProofPayloadKey[] = "__naim_kv_proof";

bool IsInteractionKvScope(std::string_view value);
std::string BuildInteractionKvScope(const DesiredState& state,
                                    std::string_view owner_kind,
                                    std::optional<int> owner_user_id);
std::string SignInteractionKvScope(const DesiredState& state,
                                   const std::string& runtime_token,
                                   const std::string& scope);
void RemoveInteractionKvScope(nlohmann::json& payload);
void ApplyInteractionKvScope(nlohmann::json& payload, const DesiredState& state,
                             const std::string& trusted_scope,
                             const std::string& trusted_proof);

}  // namespace naim::controller
