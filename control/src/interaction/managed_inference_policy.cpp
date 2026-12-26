#include "naim/control/interaction/managed_inference_policy.h"

namespace naim::controller {

bool ManagedInferencePolicy::IsRuntimeReady(
    const PlaneInteractionResolution &resolution) const {
  const auto &inference = resolution.desired_state.inference;
  // An older runtime or a shared cache cannot admit managed requests.
  const bool isolated_cache = !inference.enable_prefix_caching ||
      (inference.runtime_engine == "llama.cpp" &&
       resolution.status_payload.value("user_kv_isolation", false));
  const bool isolated_engine =
      inference.runtime_engine == "vllm" || inference.runtime_engine == "llama.cpp";
  return resolution.status_payload.value("ready", false) &&
         resolution.desired_state.protected_plane && isolated_engine &&
         isolated_cache && inference.max_num_seqs >= 1 &&
         resolution.status_payload.value("replica_groups_expected", 0) == 1 &&
         resolution.target.has_value() &&
         !resolution.target->route_via_hostd_proxy;
}

} // namespace naim::controller
