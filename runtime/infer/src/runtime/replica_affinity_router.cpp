#include "naim/runtime/infer/runtime/replica_affinity_router.h"

#include <algorithm>
#include <functional>
#include <limits>

#include <nlohmann/json.hpp>

namespace naim::infer {

bool PrefillAdmission::Interactive(const nlohmann::ordered_json& body, std::size_t bytes) {
  if (!body.is_object() || bytes > 4096 || !body.contains("messages") ||
      !body.at("messages").is_array() || body.at("messages").empty()) return false;
  const auto limit = body.find("max_tokens");
  return limit != body.end() && limit->is_number_integer() && *limit > 0 && *limit <= 512;
}

void PrefillAdmission::Observe(std::size_t bytes, double prefill_ms) {
  if (bytes < 4096 || !(prefill_ms > 0 && prefill_ms < 600000)) return;
  const std::lock_guard lock(mutex_);
  const auto sample = prefill_ms / static_cast<double>(bytes);
  ms_per_byte_ = ms_per_byte_ > 0 ? 0.8 * ms_per_byte_ + 0.2 * sample : sample;
}

PrefillAdmission::Millis PrefillAdmission::PacingLocked(std::size_t bytes) const {
  if (!bytes || !ms_per_byte_) return wave_;
  // Reserve a small part of a measured cold prefill for new interactive arrivals.
  const double predicted = ms_per_byte_ * static_cast<double>(bytes);
  return std::min(wave_, Millis(static_cast<long long>(std::clamp(predicted * 0.12, 25., 500.))));
}

PrefillAdmission::Millis PrefillAdmission::Pacing(std::size_t bytes) const {
  const std::lock_guard lock(mutex_);
  return PacingLocked(bytes);
}

std::size_t PrefillAdmission::DispatchLimit(int capacity, int free_slots) {
  if (capacity < 3 || free_slots < 2 || free_slots > capacity) return 0;
  return static_cast<std::size_t>(free_slots - 1);
}

PrefillAdmission::Permit::Permit(PrefillAdmission& queue, bool decision,
                                 std::size_t devices, std::size_t cold_bytes,
                                 std::size_t dispatch_limit)
    : queue_(queue), short_(decision) {
  std::unique_lock lock(queue_.mutex_);
  if (short_) {
    ++queue_.decisions_;
    queue_.last_decision_ = Clock::now();
    return;
  }
  const auto now = Clock::now();
  const auto deadline = now + queue_.limit_;
  const auto ticket = queue_.next_ticket_++;
  queue_.waiting_.push_back(ticket);
  const auto lanes = std::max<std::size_t>(1, devices);
  // A large first batch cannot be interrupted after submission. Only after
  // observing mixed bursts, allow staggered short arrivals to join the wave.
  const bool mixed = lanes == 1 && cold_bytes > 4096 && !queue_.regular_ &&
                     !queue_.decisions_ && queue_.waiting_.size() == 1 &&
                     queue_.last_burst_ != Clock::time_point{} &&
                     queue_.last_decision_ != Clock::time_point{} &&
                     now - queue_.last_burst_ < std::chrono::seconds(30) &&
                     now - queue_.last_decision_ < std::chrono::seconds(30);
  if (queue_.regular_ || queue_.waiting_.size() > 1) queue_.last_burst_ = now;
  const auto collect_until = mixed
      ? std::min(deadline, now + std::min(Millis(64), queue_.PacingLocked(cold_bytes)))
      : now;
  // Let a short call reach the idle worker before a new cold burst.
  // Protect active decisions, then let the worker pack the waiting prompts.
  const auto lead = std::clamp(queue_.PacingLocked(cold_bytes) / 20, Millis(6), Millis(16));
  const auto handoff = std::min(deadline, now + lead);
  while (Clock::now() < deadline) {
    if (queue_.decisions_ || queue_.waiting_.front() != ticket) {
      queue_.changed_.wait_until(lock, deadline);
    } else if (lanes == 1 && queue_.regular_ < dispatch_limit &&
               Clock::now() - now < Millis(100)) {
      if (queue_.regular_ || Clock::now() >= handoff) break;
      queue_.changed_.wait_until(lock, handoff);
    } else if (Clock::now() < collect_until && queue_.last_decision_ <= now) {
      queue_.changed_.wait_until(lock, collect_until);
    } else if (queue_.regular_ >= lanes && Clock::now() < queue_.wave_end_) {
      queue_.changed_.wait_until(lock, std::min(queue_.wave_end_, deadline));
    } else {
      break;
    }
  }
  std::erase(queue_.waiting_, ticket);
  // Start one collection window per burst. Do not serialize a bulk workload.
  if (queue_.regular_++ == 0 && !mixed && queue_.last_decision_ != Clock::time_point{} &&
      now >= queue_.last_decision_ && now - queue_.last_decision_ < std::chrono::minutes(5)) {
    queue_.wave_end_ = now + queue_.PacingLocked(cold_bytes);
  }
  queue_.changed_.notify_all();
}

PrefillAdmission::Permit::~Permit() {
  {
    const std::lock_guard lock(queue_.mutex_);
    if (short_) {
      if (--queue_.decisions_ != 0) return;
      queue_.last_decision_ = Clock::now();
      queue_.wave_end_ = {};
    } else {
      --queue_.regular_;
    }
  }
  queue_.changed_.notify_all();
}

ReplicaAffinityRouter::ReplicaAffinityRouter(std::size_t capacity)
    : capacity_(std::max<std::size_t>(capacity, 1)) {}

namespace {

// Bytes of serialized request text per prompt token before a measurement
// (Qwen chat requests on gpu01 were 3.5).
constexpr double kDefaultBytesPerToken = 3.5;
// Weight of a new sample in the exponential means.
constexpr double kSampleWeight = 0.3;

double Mean(double current, double sample) {
  return current <= 0 ? sample : current + kSampleWeight * (sample - current);
}

}  // namespace

std::vector<ReplicaAffinityRouter::PrefixPoint>
ReplicaAffinityRouter::PrefixPoints(const std::string& body) const {
  return PrefixPointsFromJson(nlohmann::ordered_json::parse(body, nullptr, false));
}

std::vector<ReplicaAffinityRouter::PrefixPoint>
ReplicaAffinityRouter::PrefixPointsFromJson(const nlohmann::ordered_json& request) const {
  if (!request.is_object() || !request.contains("messages") ||
      !request.at("messages").is_array()) {
    return {};
  }
  // The chat template puts the tools before the messages.
  const std::hash<std::string> hash;
  // These are routing hints only. The server verifies the token prefix.
  // Preserve schema order and distinguish templates that render different tokens.
  std::uint64_t chain = 0;
  for (const auto* key : {"__naim_kv_scope", "model", "chat_template", "chat_template_kwargs",
                          "tools", "tool_choice", "add_generation_prompt", "continue_final_message"}) {
    if (request.contains(key)) {
      chain = hash(std::to_string(chain) + key + request.at(key).dump());
    }
  }
  std::size_t bytes = request.contains("tools") ? request.at("tools").dump().size() : 0;
  std::vector<PrefixPoint> points;
  points.reserve(request.at("messages").size());
  for (const auto& message : request.at("messages")) {
    const auto text = message.dump();
    // Long system messages often end with changing session data. Keep
    // intermediate points without retaining prompt text or hashing it twice.
    constexpr std::size_t block = 4096;
    std::size_t offset = 0;
    while (text.size() - offset > block) {
      chain = hash(std::to_string(chain) + text.substr(offset, block));
      offset += block;
      points.push_back(PrefixPoint{chain, bytes + offset});
    }
    chain = hash(std::to_string(chain) + text.substr(offset));
    bytes += text.size();
    points.push_back(PrefixPoint{chain, bytes});
  }
  return points;
}

std::vector<std::uint64_t> ReplicaAffinityRouter::PrefixHashes(
    const std::string& body) const {
  std::vector<std::uint64_t> hashes;
  for (const auto& point : PrefixPoints(body)) {
    hashes.push_back(point.hash);
  }
  return hashes;
}

std::optional<ReplicaAffinityRouter::PromptTiming>
ReplicaAffinityRouter::ParseTimings(const std::string& json) {
  const auto timings = nlohmann::json::parse(json, nullptr, false);
  if (!timings.is_object()) {
    return std::nullopt;
  }
  const auto number = [&](const char* key) -> std::optional<double> {
    const auto found = timings.find(key);
    if (found == timings.end() || !found->is_number()) {
      return std::nullopt;
    }
    return found->get<double>();
  };
  const auto prompt_n = number("prompt_n");
  const auto prompt_ms = number("prompt_ms");
  if (!prompt_n || !prompt_ms || *prompt_n < 0 || *prompt_ms < 0) {
    return std::nullopt;
  }
  PromptTiming timing;
  timing.prompt_tokens = static_cast<std::int64_t>(*prompt_n);
  timing.prompt_ms = *prompt_ms;
  timing.cached_tokens =
      static_cast<std::int64_t>(std::max(0.0, number("cache_n").value_or(0)));
  timing.predicted_tokens = static_cast<std::int64_t>(
      std::clamp(number("predicted_n").value_or(0), 0.0, 2147483647.0));
  timing.predicted_ms = std::max(0.0, number("predicted_ms").value_or(0));
  return timing;
}

void ReplicaAffinityRouter::Observe(const std::string& upstream,
                                    std::size_t request_bytes,
                                    const PromptTiming& timing) {
  const std::lock_guard lock(mutex_);
  auto& speed = speeds_[upstream];
  speed.request_ms = Mean(speed.request_ms, timing.prompt_ms + timing.predicted_ms);
  const auto tokens = timing.prompt_tokens + timing.cached_tokens;
  if (tokens > 0 && request_bytes > 0) {
    bytes_per_token_ =
        Mean(bytes_per_token_, static_cast<double>(request_bytes) /
                                   static_cast<double>(tokens));
  }
  if (timing.prompt_tokens >= kMinSpeedSampleTokens && timing.prompt_ms > 0) {
    speed.tokens_per_ms =
        Mean(speed.tokens_per_ms,
             static_cast<double>(timing.prompt_tokens) / timing.prompt_ms);
  }
}

std::string ReplicaAffinityRouter::LowestCost(
    const std::vector<std::string>& routable,
    const std::vector<PrefixPoint>& points, std::size_t total_bytes,
    int parallel_slots, const KvFeedback* kv, bool shared_device) const {
  const bool use_feedback = kv != nullptr && !kv->empty();
  for (const auto& upstream : routable) {
    const auto found = speeds_.find(upstream);
    if (!use_feedback && (found == speeds_.end() || found->second.tokens_per_ms <= 0)) {
      return {};
    }
  }
  // The recorded prefix of each replica: the longest prefix that it
  // received last.
  std::unordered_map<std::string, std::size_t> cached;
  for (auto point = points.rbegin(); point != points.rend(); ++point) {
    const auto owner = owners_.find(point->hash);
    if (owner != owners_.end()) {
      cached.try_emplace(owner->second.upstream, point->bytes);
    }
  }
  const double bytes_per_token =
      bytes_per_token_ > 0 ? bytes_per_token_ : kDefaultBytesPerToken;
  // Same-device workers compete for the same bandwidth. One recent slow
  // batch must not divert the entire next burst to its sibling.
  double pooled_rate = 0;
  if (use_feedback && shared_device) {
    for (const auto& upstream : routable) {
      const auto speed = speeds_.find(upstream);
      if (speed != speeds_.end()) pooled_rate = std::max(pooled_rate, speed->second.tokens_per_ms);
    }
  }
  std::string best;
  double best_cost = std::numeric_limits<double>::max();
  for (const auto& upstream : routable) {
    const auto sample = speeds_.find(upstream);
    const auto speed = sample == speeds_.end() ? Speed{} : sample->second;
    const auto prefix = cached.find(upstream);
    const auto recent_hint = prefix == cached.end() ? 0 : prefix->second;
    const auto open = open_.find(upstream);
    const int active = open == open_.end() ? 0 : open->second;
    const auto estimate = [&](std::size_t known, double tokens_per_ms) {
      return (total_bytes - std::min(known, total_bytes)) /
                 bytes_per_token / tokens_per_ms;
    };
    double cost = 0;
    if (use_feedback) {
      // Only a current worker snapshot can confirm that a slot is usable.
      // An unavailable snapshot is a cold estimate, not a warm lease.
      const auto observed = kv->find(upstream);
      const auto slot = observed == kv->end() ? SlotFeedback{} : observed->second;
      const double measured = shared_device ? pooled_rate : speed.tokens_per_ms;
      const double rate = measured > 0 ? measured : 1.0;
      const auto service_ms = speed.request_ms > 0 ? speed.request_ms : 500.0;
      const auto wait_ms = service_ms *
          (1 + std::max(0, active - parallel_slots)) / std::max(1, parallel_slots);
      const bool spare = active < parallel_slots &&
                         (observed == kv->end() || slot.free_slots > 0);
      const auto cold_or_idle =
          estimate(slot.warm_bytes, rate) + (spare ? 0.0 : wait_ms);
      // A busy match is only a forecast. The selected engine still owns
      // the lease and can choose another slot when this request reaches it.
      const auto busy_match = estimate(slot.busy_warm_bytes, rate) + wait_ms;
      cost = !spare && slot.busy_warm_bytes > 0 ? std::min(cold_or_idle, busy_match) : cold_or_idle;
      // The health snapshot can predate an in-flight dispatch. Estimate work
      // already ahead of a cold request, even with an idle sequence slot.
      if (shared_device && slot.warm_bytes == 0 && slot.busy_warm_bytes == 0) {
        cost += active * estimate(0, rate) / std::max(1, parallel_slots);
      }
      cost += active;
    } else {
      const bool spare = active < parallel_slots && recent_hint >= 4096 &&
                         recent_hint > total_bytes / 2;
      const double queue_ms = spare ? 0.0 : active * speed.request_ms;
      cost = estimate(recent_hint, speed.tokens_per_ms) + queue_ms;
    }
    if (cost < best_cost) {
      best = upstream;
      best_cost = cost;
    }
  }
  return best;
}

std::string ReplicaAffinityRouter::Acquire(
    const std::vector<std::string>& routable, const std::string& body,
    int parallel_slots, std::optional<std::uint64_t>* active_prompt) {
  return AcquirePrepared(routable, PrefixPoints(body), parallel_slots, active_prompt);
}

bool ReplicaAffinityRouter::LargePrefill(const std::vector<PrefixPoint>& points,
                                         const KvFeedback* kv) {
  // A scheduling estimate only. A matching prefix includes the owner scope.
  // Leave one checkpoint block for an ordinary continuation.
  constexpr std::size_t block = 4096;
  if (points.empty() || points.back().bytes <= block) return false;
  if (kv != nullptr && !kv->empty()) {
    return std::none_of(kv->begin(), kv->end(), [&](const auto& entry) {
      return entry.second.free_slots > 0 &&
             entry.second.warm_bytes >= points.back().bytes - block;
    });
  }
  const std::lock_guard lock(mutex_);
  for (auto it = points.rbegin(); it != points.rend(); ++it) {
    if (points.back().bytes - it->bytes > block) break;
    if (owners_.contains(it->hash)) return false;
  }
  return true;
}

std::string ReplicaAffinityRouter::AcquirePrepared(
    const std::vector<std::string>& routable, const std::vector<PrefixPoint>& points,
    int parallel_slots, std::optional<std::uint64_t>* active_prompt,
    const KvFeedback* kv, bool shared_device) {
  if (active_prompt) active_prompt->reset();
  if (routable.empty()) return {};
  std::vector<std::uint64_t> hashes;
  hashes.reserve(points.size());
  for (const auto& point : points) {
    hashes.push_back(point.hash);
  }
  const std::lock_guard lock(mutex_);
  const auto open = [this](const std::string& upstream) {
    const auto found = open_.find(upstream);
    return found == open_.end() ? 0 : found->second;
  };
  // The routable replica with the fewest open requests, in turn on a tie.
  std::string least;
  int least_open = std::numeric_limits<int>::max();
  const std::uint64_t start = turn_++;
  for (std::size_t index = 0; index < routable.size(); ++index) {
    const auto& upstream = routable[(start + index) % routable.size()];
    if (open(upstream) < least_open) {
      least = upstream;
      least_open = open(upstream);
    }
  }
  std::string chosen = points.empty()
                           ? std::string{}
                           : LowestCost(routable, points, points.back().bytes, parallel_slots, kv, shared_device);
  for (auto hash = hashes.rbegin(); chosen.empty() && hash != hashes.rend();
       ++hash) {
    const auto owner = owners_.find(*hash);
    if (owner == owners_.end() ||
        std::find(routable.begin(), routable.end(), owner->second.upstream) ==
            routable.end()) {
      continue;
    }
    if (open(owner->second.upstream) < kBusyRequests ||
        open(owner->second.upstream) <= least_open) {
      chosen = owner->second.upstream;
    }
    break;
  }
  if (chosen.empty()) chosen = least;
  // Only an identical request still in flight can occupy the matching
  // slot. Unrelated activity must not displace a warm replay.
  if (active_prompt && parallel_slots > 1 && !hashes.empty()) {
    const auto key = hashes.back();
    const auto [begin, end] = active_prompts_.equal_range(key);
    if ((kv == nullptr || kv->empty()) && open(chosen) > least_open &&
        std::any_of(begin, end, [&](const auto& item) { return item.second == chosen; })) {
      chosen = least;
    }
    active_prompts_.emplace(key, chosen);
    *active_prompt = key;
  }
  ++open_[chosen];
  Remember(hashes, chosen);
  return chosen;
}

void ReplicaAffinityRouter::Release(const std::string& upstream,
                                    std::optional<std::uint64_t> active_prompt) {
  const std::lock_guard lock(mutex_);
  if (active_prompt) {
    const auto [begin, end] = active_prompts_.equal_range(*active_prompt);
    const auto completed =
        std::find_if(begin, end, [&](const auto& item) { return item.second == upstream; });
    if (completed != end) active_prompts_.erase(completed);
  }
  const auto found = open_.find(upstream);
  if (found != open_.end() && --found->second <= 0) {
    open_.erase(found);
  }
}

void ReplicaAffinityRouter::Remember(const std::vector<std::uint64_t>& hashes,
                                     const std::string& upstream) {
  for (const auto hash : hashes) {
    const std::uint64_t stamp = ++stamp_;
    owners_[hash] = Owner{upstream, stamp};
    order_.emplace_back(hash, stamp);
  }
  // The oldest records go first. A record that a later request renewed
  // keeps its newer entry.
  while (owners_.size() > capacity_ && !order_.empty()) {
    const auto [hash, stamp] = order_.front();
    order_.pop_front();
    const auto owner = owners_.find(hash);
    if (owner != owners_.end() && owner->second.stamp == stamp) {
      owners_.erase(owner);
    }
  }
  // Renewed records leave old entries in the order. Rebuild it when they
  // are most of it.
  if (order_.size() > 4 * capacity_) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> live;
    live.reserve(owners_.size());
    for (const auto& [hash, owner] : owners_) {
      live.emplace_back(hash, owner.stamp);
    }
    std::sort(live.begin(), live.end(), [](const auto& left, const auto& right) {
      return left.second < right.second;
    });
    order_.assign(live.begin(), live.end());
  }
}

}  // namespace naim::infer
