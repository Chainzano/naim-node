#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "naim/runtime/infer/runtime/infer_runtime_types.h"

namespace naim::infer::replica_support {

inline constexpr auto kReplicaHealthMaxAge = std::chrono::seconds(5);

// A snapshot contains only fresh probe results from the running gateway.
struct ReplicaHealthSnapshot {
  std::vector<std::string> ready_upstreams;
  int observed_replicas = 0;
  std::int64_t observed_at_unix_ms = 0;
  std::unordered_map<std::string, std::vector<std::string>> gpu_devices{};
};

// Each connected set of replicas that shares a physical device counts as
// one group. Missing device information uses one conservative group.
std::size_t CountReplicaGpuGroups(const ReplicaHealthSnapshot& health,
                                 const std::vector<std::string>& candidates);

struct ReplicaTopology {
  std::string data_parallel_mode = "off";
  std::string data_parallel_lb_mode = "external";
  int workers_per_replica = 0;
  int data_parallel_size = 0;
  int data_parallel_size_local_max = 0;
  int replica_groups_expected = 0;
  int replica_groups_observed = 0;
  int replica_groups_ready = 0;
  int replica_groups_degraded = 0;
  int api_endpoints_expected = 0;
  int api_endpoints_ready = 0;
  int ready_worker_members = 0;
  std::vector<std::string> degraded_reasons;
  std::vector<std::string> ready_replica_base_urls;
};

// A llama.cpp replica (no replica upstreams) is one replica group and one API
// endpoint: its own llama-server. Its readiness is local_inference_ready.
ReplicaTopology InspectReplicaTopology(
    const RuntimeConfig& config,
    bool local_inference_ready = false,
    const ReplicaHealthSnapshot& health = {});

// These functions let inferctl status and doctor read the running gateway's
// last snapshot without probing replicas or starting a monitor.
ReplicaHealthSnapshot LoadReplicaHealthSnapshot(const RuntimeConfig& config);
void SaveReplicaHealthSnapshot(const RuntimeConfig& config,
                               const ReplicaHealthSnapshot& health);

}  // namespace naim::infer::replica_support
