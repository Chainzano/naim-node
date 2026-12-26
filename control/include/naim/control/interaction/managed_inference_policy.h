#pragma once

#include "naim/control/interaction/interaction_types.h"

namespace naim::controller {

// Managed inference sends protected context to the model. The plane must be
// ready and protected, run one replica with either no cache or verified
// per-user KV isolation, and be reached
// directly, so that a closed caller connection stops the request.
class ManagedInferencePolicy final {
public:
  bool IsRuntimeReady(const PlaneInteractionResolution &resolution) const;
};

} // namespace naim::controller
