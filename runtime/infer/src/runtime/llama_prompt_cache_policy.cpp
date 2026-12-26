#include "naim/runtime/infer/runtime/llama_prompt_cache_policy.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <string_view>
#include <tuple>

#include "naim/runtime/infer/runtime/replica_affinity_router.h"

#include "naim/security/crypto_utils.h"
#include "naim/state/plane_runtime_token.h"

namespace naim::infer {

UserKvSlots::UserKvSlots(int count, std::string key)
    : slots_(std::max(1, count)), key_(std::move(key)) {}

UserKvSlots::Lease::~Lease() {
  {
    std::lock_guard lock(pool_.mutex_);
    auto& slot = pool_.slots_[index_];
    if (complete_) {
      slot.scope = std::move(scope_);
      slot.prompt_tokens = prompt_tokens_;
    } else {
      slot.scope.clear();
      slot.prefixes.clear();
      slot.prompt_tokens = 0;
    }
    slot.used = ++pool_.clock_;
    slot.busy = false;
  }
  pool_.available_.notify_one();
}

std::string UserKvSlots::VerifiedScope(const nlohmann::ordered_json& payload) const {
  if (!payload.is_object() || key_.size() != 64) return {};
  const auto id = payload.find("__naim_kv_scope");
  const auto proof = payload.find("__naim_kv_proof");
  if (id == payload.end() || !id->is_string() || proof == payload.end() ||
      !proof->is_string() ||
      (payload.contains("cache_prompt") && payload.at("cache_prompt") != true)) {
    return {};
  }
  const auto& value = id->get_ref<const std::string&>();
  const auto& signature = proof->get_ref<const std::string&>();
  if (value.size() != 64 || signature.size() != 64 ||
      value.find_first_not_of("0123456789abcdef") != std::string::npos ||
      !naim::PlaneRuntimeTokenMatches(signature, naim::ComputeHmacSha256Hex(key_, value))) {
    return {};
  }
  return value;
}

std::size_t UserKvSlots::MatchedPrefix(
    const Slot& slot, const std::string& scope,
    const std::vector<std::uint64_t>& prefixes) {
  if (scope.empty() || slot.scope != scope) return 0;
  std::size_t matched = 0;
  for (const auto& point : slot.prefixes) {
    if (point.index >= prefixes.size() || prefixes[point.index] != point.hash ||
        (slot.busy && point.index >= slot.busy_prefix_limit)) {
      break;
    }
    matched = point.index + 1;
  }
  return matched;
}

std::optional<nlohmann::json> UserKvSlots::Query(const nlohmann::ordered_json& query) {
  const auto scope = VerifiedScope(query);
  if (scope.empty()) return std::nullopt;
  const auto checkpoints = query.find("prefixes");
  if (checkpoints == query.end() || !checkpoints->is_array() ||
      checkpoints->size() > 1024) {
    return std::nullopt;
  }
  std::vector<std::uint64_t> prefixes;
  prefixes.reserve(checkpoints->size());
  for (const auto& checkpoint : *checkpoints) {
    if (!checkpoint.is_number_unsigned()) return std::nullopt;
    prefixes.push_back(checkpoint.get<std::uint64_t>());
  }
  const std::lock_guard lock(mutex_);
  int free_slots = 0;
  std::size_t warm = 0;
  std::size_t busy_warm = 0;
  std::int64_t measured = 0;
  for (const auto& slot : slots_) {
    const auto matched = slot.prompt_tokens > 0 ? MatchedPrefix(slot, scope, prefixes) : 0;
    if (slot.busy) {
      busy_warm = std::max(busy_warm, matched);
      continue;
    }
    ++free_slots;
    if (matched > warm) {
      warm = matched;
      measured = slot.prompt_tokens;
    }
  }
  return nlohmann::json{{"free_slots", free_slots},
                        {"warm_prefix_count", warm},
                        {"busy_prefix_count", busy_warm},
                        {"previous_prompt_tokens", measured}};
}

std::unique_ptr<UserKvSlots::Lease> UserKvSlots::Acquire(
    nlohmann::ordered_json& payload, const std::function<bool()>& canceled) {
  std::string scope = VerifiedScope(payload);
  // Hints only. The signed scope and llama-server token comparison
  // remain mandatory. Never store prompt text in the slot selector.
  std::vector<std::uint64_t> prefixes;
  std::vector<PrefixCheckpoint> checkpoints;
  if (!scope.empty() && payload.contains("messages")) {
    const auto points = ReplicaAffinityRouter{}.PrefixPointsFromJson(payload);
    prefixes.reserve(points.size());
    for (const auto& point : points) prefixes.push_back(point.hash);
    constexpr std::size_t max_points = 1024;
    constexpr std::size_t dense_points = max_points / 2;
    checkpoints.reserve(std::min(prefixes.size(), max_points));
    const auto dense = prefixes.size() <= max_points ? prefixes.size() : dense_points;
    for (std::size_t i = 0; i < dense; ++i) {
      checkpoints.push_back({i, prefixes[i]});
    }
    // Keep dense early points and sample the rest at evenly spaced positions.
    // The last sample is always the last prefix, including a partial interval.
    const auto remaining = prefixes.size() - dense;
    constexpr auto tail_budget = max_points - dense_points;
    const auto stride = remaining / tail_budget + (remaining % tail_budget != 0);
    for (std::size_t i = dense; i < prefixes.size();) {
      i += std::min(stride, prefixes.size() - i);
      checkpoints.push_back({i - 1, prefixes[i - 1]});
    }
  }
  payload.erase("__naim_kv_scope");
  payload.erase("__naim_kv_proof");
  payload["n_cache_reuse"] = 0;
  std::unique_lock lock(mutex_);
  const auto free_slot = [&] {
    return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return !s.busy; });
  };
  if (canceled) {
    // Socket shutdown cannot signal this condition variable.
    while (!canceled() && !free_slot()) {
      available_.wait_for(lock, std::chrono::milliseconds(25));
    }
    if (canceled()) {
      if (free_slot()) available_.notify_one();
      return nullptr;
    }
  } else {
    available_.wait(lock, free_slot);
  }
  // Only free, completed slots can guarantee a second copy. Recompute
  // duplicate counts before eviction so a surviving copy keeps its real age.
  const auto completed_prefix = [](const Slot& slot) {
    const auto& last = slot.prefixes.back();
    return std::tuple{std::string_view(slot.scope), last.index, last.hash};
  };
  std::map<std::tuple<std::string_view, std::size_t, std::uint64_t>, std::size_t>
      copies;
  for (const auto& slot : slots_) {
    if (!slot.busy && !slot.scope.empty() && !slot.prefixes.empty())
      ++copies[completed_prefix(slot)];
  }

  // Bound second chances so a large scan can keep its own working set.
  // Busy slots already have a lease. Only rank completed unique entries.
  std::vector<std::uint64_t> reused_at;
  for (const auto& s : slots_) {
    if (!s.busy && s.reused && !s.scope.empty() && !s.prefixes.empty() &&
        clock_ - s.used < 2 * slots_.size() && copies.at(completed_prefix(s)) == 1) {
      reused_at.push_back(s.used);
    }
  }
  const auto budget = std::max<std::size_t>(1, slots_.size() / 3);
  std::uint64_t cutoff = 0;
  if (reused_at.size() > budget) {
    auto first = reused_at.end() - budget;
    std::nth_element(reused_at.begin(), first, reused_at.end());
    cutoff = *first;
  }

  // Continue the closest warm prefix and break ties by recency. A cold
  // request uses an empty slot, an older duplicate or the least recent slot.
  const auto rank = [&](const Slot& s) {
    const bool warm = !scope.empty() && s.scope == scope;
    const auto matched = MatchedPrefix(s, scope, prefixes);
    const bool hit = warm && (prefixes.empty() || matched > 0);
    const bool duplicate = !hit && !s.busy && !s.scope.empty() &&
                           !s.prefixes.empty() &&
                           copies.at(completed_prefix(s)) > 1;
    // Give a recently reused conversation a second chance during a scan.
    // Expire the hint after two pool turnovers. Never reserve a slot or
    // delay an incoming request when all free slots have been reused.
    const bool recent = !hit && !duplicate && !s.scope.empty() && s.reused &&
                        s.used >= cutoff && clock_ - s.used < 2 * slots_.size();
    return std::tuple{s.busy, !hit, !s.scope.empty(), !duplicate, recent,
                      prefixes.size() - matched, hit ? clock_ - s.used : s.used};
  };
  auto slot = std::min_element(slots_.begin(), slots_.end(),
      [&](const Slot& a, const Slot& b) { return rank(a) < rank(b); });
  const auto index = static_cast<std::size_t>(slot - slots_.begin());
  payload["id_slot"] = index;
  payload["cache_prompt"] = !scope.empty() && slot->scope == scope;
  const auto matched = MatchedPrefix(*slot, scope, prefixes);
  slot->reused = matched > prefixes.size() / 2;
  slot->busy_prefix_limit = matched;
  auto lease = std::unique_ptr<Lease>(new Lease(*this, index, std::move(scope)));
  if (matched == 0) slot->scope.clear();
  slot->prefixes = std::move(checkpoints);
  slot->busy = true;
  return lease;
}

std::vector<std::string> LlamaPromptCachePolicy::LaunchArgs(
    const RuntimeConfig& config) const {
  if (config.protected_plane && config.enable_prefix_caching) {
    // No host cache, cross-slot donor or shifted KV in an isolated runtime.
    // Keep a checkpoint after a stable user context even when the next
    // user message is closer than the server default of 8192 tokens.
    return {"--no-cache-prompt", "--cache-ram", "0", "--no-cache-idle-slots",
            "--no-kv-unified", "--cache-reuse", "0", "--checkpoint-min-step", "16"};
  }
  if (config.enable_prefix_caching) {
    // Keep an exact token prefix. Never shift a matching fragment across
    // different context. A single slot has no idle peer to spill to RAM.
    std::vector<std::string> args{"--cache-prompt", "--cache-reuse", "0"};
    if (config.max_num_seqs <= 1) args.emplace_back("--no-cache-idle-slots");
    return args;
  }
  // --cache-ram 0 also stops the save of idle slots to host memory.
  return {"--no-cache-prompt", "--cache-ram", "0"};
}

void LlamaPromptCachePolicy::ApplyToRequest(
    const RuntimeConfig& config, nlohmann::ordered_json* payload) const {
  if (config.runtime_engine == "llama.cpp" && !config.enable_prefix_caching) {
    (*payload)["cache_prompt"] = false;
  }
}

}  // namespace naim::infer
