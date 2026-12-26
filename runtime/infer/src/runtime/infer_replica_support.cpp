#include "naim/runtime/infer/runtime/infer_replica_support.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "naim/runtime/infer/runtime/infer_control_support.h"

namespace naim::infer::replica_support {

namespace {

using control_support::LoadActiveModel;
using control_support::LoadWorkerGroupStatus;
using nlohmann::json;
namespace fs = std::filesystem;

fs::path ReplicaHealthPath(const RuntimeConfig& config) {
  return control_support::BuildControlPaths(config).runtime_status_path.parent_path() /
         "replica-health.json";
}

struct ReplicaAccumulator {
  int replica_index = 0;
  int expected_size = 0;
  int observed_members = 0;
  int ready_members = 0;
  bool leader_ready = false;
  bool model_match = true;
  std::string leader_base_url;
};

std::string ConfiguredReplicaKey(
    const json& member,
    int workers_per_replica,
    int fallback_position,
    bool hybrid_mode) {
  if (hybrid_mode) {
    const int start_rank = member.value(
        "data_parallel_start_rank",
        member.value(
            "data_parallel_rank",
            member.value("replica_index", fallback_position / std::max(1, workers_per_replica))));
    const std::string node_name = member.value("node_name", std::string{});
    if (!node_name.empty()) {
      return "hybrid-node-" + node_name + "-start-" + std::to_string(std::max(0, start_rank));
    }
    return "hybrid-start-" + std::to_string(std::max(0, start_rank));
  }
  const std::string configured = member.value("replica_group_id", std::string{});
  if (!configured.empty()) {
    return configured;
  }
  const int replica_index = member.value(
      "data_parallel_rank",
      member.value("replica_index", fallback_position / std::max(1, workers_per_replica)));
  return "replica-" + std::to_string(std::max(0, replica_index));
}

std::string ObservedReplicaKey(const json& member, int workers_per_replica, bool hybrid_mode) {
  return ConfiguredReplicaKey(
      member,
      workers_per_replica,
      member.value("rank", 0),
      hybrid_mode);
}

void AddUniqueReason(std::vector<std::string>* reasons, const std::string& reason) {
  if (reasons == nullptr || reason.empty()) {
    return;
  }
  if (std::find(reasons->begin(), reasons->end(), reason) == reasons->end()) {
    reasons->push_back(reason);
  }
}

}  // namespace

std::size_t CountReplicaGpuGroups(const ReplicaHealthSnapshot& health,
                                 const std::vector<std::string>& candidates) {
  if (candidates.size() < 2) return 1;
  std::vector<std::size_t> roots(candidates.size());
  std::iota(roots.begin(), roots.end(), 0);
  const auto find_root = [&](std::size_t index) {
    while (index != roots[index]) {
      roots[index] = roots[roots[index]];
      index = roots[index];
    }
    return index;
  };
  std::unordered_map<std::string, std::size_t> first_device_use;
  std::size_t groups = candidates.size();
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const auto entry = health.gpu_devices.find(candidates[index]);
    if (entry == health.gpu_devices.end() || entry->second.empty()) return 1;
    for (const auto& device : entry->second) {
      const auto [first, inserted] = first_device_use.try_emplace(device, index);
      if (inserted) continue;
      const auto current_root = find_root(index);
      const auto earlier_root = find_root(first->second);
      if (current_root != earlier_root) {
        roots[current_root] = earlier_root;
        --groups;
      }
    }
  }
  return groups;
}

ReplicaHealthSnapshot LoadReplicaHealthSnapshot(const RuntimeConfig& config) {
  if (config.replica_upstreams.empty()) {
    return {};
  }
  std::ifstream input(ReplicaHealthPath(config));
  if (!input) {
    return {};
  }
  const auto saved = json::parse(input, nullptr, false);
  if (!saved.is_object()) {
    return {};
  }
  try {
    if (saved.at("configured_upstreams").get<std::vector<std::string>>() !=
        config.replica_upstreams) {
      return {};
    }
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto observed_at = saved.at("observed_at_unix_ms").get<std::int64_t>();
    const auto max_age =
        std::chrono::duration_cast<std::chrono::milliseconds>(kReplicaHealthMaxAge).count();
    if (observed_at <= 0 || observed_at > now || now - observed_at >= max_age) {
      return {};
    }
    const auto observed = saved.at("observed_replicas").get<int>();
    auto ready = saved.at("ready_upstreams").get<std::vector<std::string>>();
    if (observed <= 0 || static_cast<std::size_t>(observed) > config.replica_upstreams.size() ||
        ready.size() > static_cast<std::size_t>(observed)) {
      return {};
    }
    std::set<std::string> configured(config.replica_upstreams.begin(), config.replica_upstreams.end());
    for (const auto& upstream : ready) {
      if (configured.erase(upstream) == 0) {
        return {};
      }
    }
    return {std::move(ready), observed, observed_at};
  } catch (const json::exception&) {
    return {};
  }
}

void SaveReplicaHealthSnapshot(const RuntimeConfig& config,
                               const ReplicaHealthSnapshot& health) {
  if (config.replica_upstreams.empty()) {
    return;
  }
  const auto path = ReplicaHealthPath(config);
  fs::create_directories(path.parent_path());
  const auto temporary_path =
      path.string() + ".tmp-" + std::to_string(std::random_device{}());
  const json snapshot{{"configured_upstreams", config.replica_upstreams},
                      {"ready_upstreams", health.ready_upstreams},
                      {"observed_replicas", health.observed_replicas},
                      {"observed_at_unix_ms", health.observed_at_unix_ms}};
  std::ofstream output(temporary_path, std::ios::binary | std::ios::trunc);
  output << snapshot.dump() << '\n';
  output.close();
  std::error_code error;
  if (output) {
    fs::rename(temporary_path, path, error);
    if (!error) {
      return;
    }
  }
  fs::remove(temporary_path, error);
  throw std::runtime_error("failed to write replica health snapshot: " + path.string());
}

ReplicaTopology InspectReplicaTopology(
    const RuntimeConfig& config,
    bool local_inference_ready,
    const ReplicaHealthSnapshot& health) {
  ReplicaTopology topology;
  topology.data_parallel_mode = config.data_parallel_mode.empty() ? "off" : config.data_parallel_mode;
  topology.data_parallel_lb_mode =
      config.data_parallel_lb_mode.empty() ? "external" : config.data_parallel_lb_mode;
  topology.workers_per_replica =
      std::max(1, config.worker_group.value("expected_workers", 0));

  if (!config.replica_upstreams.empty()) {
    topology.replica_groups_expected = static_cast<int>(config.replica_upstreams.size());
    topology.replica_groups_observed =
        std::clamp(health.observed_replicas, 0, topology.replica_groups_expected);
    std::set<std::string> ready(health.ready_upstreams.begin(), health.ready_upstreams.end());
    for (const auto& upstream : config.replica_upstreams) {
      if (topology.ready_replica_base_urls.size() ==
          static_cast<std::size_t>(topology.replica_groups_observed)) {
        break;
      }
      if (ready.erase(upstream) > 0) {
        topology.ready_replica_base_urls.push_back(upstream);
      }
    }
    topology.replica_groups_ready = static_cast<int>(topology.ready_replica_base_urls.size());
    topology.replica_groups_degraded =
        topology.replica_groups_observed - topology.replica_groups_ready;
    topology.api_endpoints_expected = topology.replica_groups_expected;
    topology.api_endpoints_ready = topology.replica_groups_ready;
    topology.data_parallel_size = topology.replica_groups_expected;
    topology.data_parallel_size_local_max = 1;
    if (topology.replica_groups_observed == 0) {
      topology.degraded_reasons.push_back("replica_health_unobserved");
    } else if (topology.replica_groups_ready == 0) {
      topology.degraded_reasons.push_back("no_ready_replicas");
    } else if (topology.replica_groups_ready < topology.replica_groups_expected) {
      topology.degraded_reasons.push_back("replica_group_partial");
    }
    return topology;
  }

  if (config.runtime_engine == "llama.cpp") {
    // The workers of a llama.cpp replica do not write worker-group status.
    // The llama-server of this infer instance is the replica.
    const int ready = local_inference_ready ? 1 : 0;
    topology.replica_groups_expected = 1;
    topology.replica_groups_ready = ready;
    topology.replica_groups_degraded = 1 - ready;
    topology.api_endpoints_expected = 1;
    topology.api_endpoints_ready = ready;
    if (!local_inference_ready) {
      AddUniqueReason(&topology.degraded_reasons, "no_ready_replicas");
    }
    return topology;
  }

  const bool hybrid_mode = false;
  const json configured_members = config.worker_group.value("members", json::array());
  const json observed_worker_group = LoadWorkerGroupStatus(config);
  const json active_model = LoadActiveModel(config);
  const std::string active_model_id = active_model.value("model_id", std::string{});

  std::map<std::string, ReplicaAccumulator> expected_groups;
  int configured_position = 0;
  std::set<std::string> configured_api_endpoint_keys;
  for (const auto& member : configured_members) {
    if (!member.is_object() || !member.value("enabled", true)) {
      continue;
    }
    const std::string key =
        ConfiguredReplicaKey(
            member, topology.workers_per_replica, configured_position++, hybrid_mode);
    auto& group = expected_groups[key];
    group.replica_index = hybrid_mode
                              ? member.value(
                                    "data_parallel_start_rank",
                                    member.value(
                                        "data_parallel_rank",
                                        member.value("replica_index", group.replica_index)))
                              : member.value(
                                    "data_parallel_rank",
                                    member.value("replica_index", group.replica_index));
    group.expected_size = std::max(
        group.expected_size,
        hybrid_mode ? 1
                    : member.value("replica_size", topology.workers_per_replica));
    topology.data_parallel_size = std::max(
        topology.data_parallel_size,
        member.value("data_parallel_size", group.replica_index + 1));
    topology.data_parallel_size_local_max = std::max(
        topology.data_parallel_size_local_max,
        member.value("data_parallel_size_local", 1));
    const bool api_endpoint =
        member.value("replica_leader", member.value("leader", false));
    if (api_endpoint) {
      configured_api_endpoint_keys.insert(key);
    }
  }

  std::map<std::string, ReplicaAccumulator> observed_groups;
  for (const auto& member : observed_worker_group.value("members", json::array())) {
    if (!member.is_object()) {
      continue;
    }
    const std::string key =
        ObservedReplicaKey(member, topology.workers_per_replica, hybrid_mode);
    auto& group = observed_groups[key];
    group.replica_index = hybrid_mode
                              ? member.value(
                                    "data_parallel_start_rank",
                                    member.value(
                                        "data_parallel_rank",
                                        member.value("replica_index", group.replica_index)))
                              : member.value(
                                    "data_parallel_rank",
                                    member.value("replica_index", group.replica_index));
    group.expected_size = std::max(
        group.expected_size,
        hybrid_mode ? 1
                    : member.value("replica_size", topology.workers_per_replica));
    topology.data_parallel_size = std::max(
        topology.data_parallel_size,
        member.value("data_parallel_size", group.replica_index + 1));
    topology.data_parallel_size_local_max = std::max(
        topology.data_parallel_size_local_max,
        member.value("data_parallel_size_local", 1));
    ++group.observed_members;

    const bool ready = member.value("ready", false);
    if (ready) {
      ++group.ready_members;
      ++topology.ready_worker_members;
    }

    if (!active_model_id.empty()) {
      const std::string member_model_id = member.value("active_model_id", std::string{});
      if (!member_model_id.empty() && member_model_id != active_model_id) {
        group.model_match = false;
      }
    }

    const bool api_endpoint =
        member.value("replica_leader", member.value("leader", false));
    if (api_endpoint) {
      group.leader_ready = ready;
      if (ready) {
        ++topology.api_endpoints_ready;
        group.leader_base_url = member.value("base_url", std::string{});
      }
    }
  }

  if (expected_groups.empty()) {
    expected_groups = observed_groups;
  }

  topology.replica_groups_expected = static_cast<int>(expected_groups.size());
  topology.api_endpoints_expected = static_cast<int>(configured_api_endpoint_keys.size());
  if (topology.data_parallel_size <= 0) {
    topology.data_parallel_size = topology.replica_groups_expected;
  }
  if (topology.data_parallel_size_local_max <= 0) {
    topology.data_parallel_size_local_max = topology.data_parallel_size > 0 ? 1 : 0;
  }
  std::vector<std::pair<std::string, ReplicaAccumulator>> ordered_groups(
      expected_groups.begin(),
      expected_groups.end());
  std::sort(
      ordered_groups.begin(),
      ordered_groups.end(),
      [](const auto& lhs, const auto& rhs) {
        if (lhs.second.replica_index != rhs.second.replica_index) {
          return lhs.second.replica_index < rhs.second.replica_index;
        }
        return lhs.first < rhs.first;
      });

  for (const auto& [key, expected_group] : ordered_groups) {
    const auto observed_it = observed_groups.find(key);
    if (observed_it == observed_groups.end()) {
      ++topology.replica_groups_degraded;
      AddUniqueReason(&topology.degraded_reasons, "replica_group_missing");
      continue;
    }

    const ReplicaAccumulator& observed = observed_it->second;
    const int expected_size = std::max(1, expected_group.expected_size);
    const bool replica_ready = observed.leader_ready &&
                               !observed.leader_base_url.empty() &&
                               observed.model_match &&
                               observed.ready_members >= expected_size;
    if (replica_ready) {
      ++topology.replica_groups_ready;
      topology.ready_replica_base_urls.push_back(observed.leader_base_url);
      continue;
    }

    ++topology.replica_groups_degraded;
    AddUniqueReason(
        &topology.degraded_reasons,
        observed.observed_members > 0 ? "replica_group_partial" : "replica_group_missing");
  }

  if (topology.replica_groups_expected > 0 && topology.replica_groups_ready == 0) {
    AddUniqueReason(&topology.degraded_reasons, "no_ready_replicas");
  }

  return topology;
}

}  // namespace naim::infer::replica_support
