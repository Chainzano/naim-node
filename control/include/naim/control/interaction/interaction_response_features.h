#pragma once

#include "naim/control/interaction/interaction_types.h"
#include "naim/control/interaction/interaction_model_identity_builder.h"
#include "naim/security/crypto_utils.h"
#include "naim/state/state_json_settings_codecs.h"

namespace naim::controller {
inline std::optional<InteractionValidationError> SelectInteractionProfile(
    PlaneInteractionResolution& resolution, const nlohmann::json& payload) {
  if (!payload.contains("interaction_profile")) return std::nullopt;
  const auto& name = payload.at("interaction_profile");
  if (!name.is_string() || !resolution.desired_state.interaction)
    return InteractionValidationError{
        "interaction_profile_invalid",
        "Select a configured interaction profile"};
  const auto& profiles = resolution.desired_state.interaction->profiles;
  const auto found = profiles.find(name.get<std::string>());
  if (found == profiles.end())
    return InteractionValidationError{"interaction_profile_unknown",
                                      "Interaction profile is not configured"};
  const auto revision =
      ComputeSha256Hex(StateJsonSettingsCodecs::ToJson(found->second).dump());
  if (payload.contains("interaction_profile_revision") &&
      payload.at("interaction_profile_revision") != revision)
    return InteractionValidationError{
        "interaction_profile_changed",
        "Response settings changed; start a new request"};
  auto selected = found->second;
  resolution.desired_state.interaction = std::move(selected);
  resolution.status_payload["interaction_profile"] = name;
  resolution.status_payload["interaction_profile_revision"] = revision;
  return std::nullopt;
}

// Default planes support the template thinking switch. Public-v1 also needs
// a parser for the structured private channel. Template support does not
// promise public reasoning summaries or prove model behavior.
inline bool InteractionThinkingSupported(const DesiredState &state) {
  return !state.interaction || state.interaction->response_protocol == "default" ||
         !state.inference.reasoning_parser.empty();
}

inline bool InteractionThinkingEnabled(const DesiredState &state) {
  return state.interaction && state.interaction->thinking_enabled &&
         InteractionThinkingSupported(state);
}

// The resolution is captured once for a request, including all tool rounds.
inline nlohmann::json ResponseFeatures(const PlaneInteractionResolution &r) {
  const auto settings =
      r.desired_state.interaction.value_or(InteractionSettings{});
  const bool public_protocol = settings.response_protocol == "public-v1";
  const bool thinking_supported =
      InteractionThinkingSupported(r.desired_state);
  auto feature = [](bool enabled, bool supported, const std::string &reason) {
    return nlohmann::json{{"enabled", enabled},
                          {"supported", supported},
                          {"effective", enabled && supported},
                          {"reason", !supported ? reason
                                     : !enabled ? "disabled_by_plane"
                                                : ""}};
  };
  auto thinking = feature(settings.thinking_enabled, thinking_supported,
                          "reasoning_parser_required");
  // Inkling and Muse still reason at the lowest template effort. This does
  // not grant permission to return reasoning text or summaries.
  if (!settings.thinking_enabled &&
      (r.desired_state.inference.reasoning_parser == "inkling" ||
       runtime::ModelAdapter::DetectFamily(
           InteractionModelIdentityBuilder{}.BuildStatusPreferred(r)) ==
           runtime::ModelFamily::MuseGlimmer)) {
    thinking["effective"] = true;
    thinking["reason"] = "model_minimum_reasoning";
  }
  return {{"response_streaming",
           feature(settings.response_streaming_enabled, true, "")},
          {"action_explanations",
           feature(settings.action_explanations_enabled, public_protocol,
                   "public_protocol_required")},
          {"thinking", std::move(thinking)},
          {"reasoning_summaries",
           feature(settings.reasoning_summaries_enabled,
                   public_protocol && thinking_supported &&
                       settings.thinking_enabled,
                   !public_protocol      ? "public_protocol_required"
                   : !thinking_supported ? "reasoning_parser_required"
                                         : "thinking_required")}};
}
} // namespace naim::controller
