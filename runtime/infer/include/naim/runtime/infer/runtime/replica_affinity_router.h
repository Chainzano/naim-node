#pragma once

#include <nlohmann/json_fwd.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace naim::infer {

// Limit the initial wave of long prefills. A short request may
// arrive just after the first clients, before the next GPU batch starts.
class PrefillAdmission final {
 public:
  using Millis = std::chrono::milliseconds;
  explicit PrefillAdmission(Millis wave = Millis(500), Millis limit = Millis(3500))
      : wave_(wave), limit_(limit) {}

  class Permit final {
   public:
    Permit(PrefillAdmission& queue, bool decision, std::size_t devices,
           std::size_t cold_bytes = 0, std::size_t dispatch_limit = 0);
    ~Permit();
    Permit(const Permit&) = delete;
    Permit& operator=(const Permit&) = delete;

   private:
    PrefillAdmission& queue_;
    bool short_;
  };

  // A probe is advisory. Keep a slot for a new interactive request.
  static std::size_t DispatchLimit(int capacity, int free_slots);
  static bool Interactive(const nlohmann::ordered_json& body, std::size_t bytes);
  void Observe(std::size_t bytes, double prefill_ms);
  Millis Pacing(std::size_t cold_bytes) const;

 private:
  Millis PacingLocked(std::size_t cold_bytes) const;
  double ms_per_byte_ = 0;
  std::size_t next_ticket_ = 0;
  std::deque<std::size_t> waiting_;
  using Clock = std::chrono::steady_clock;
  const Millis wave_;
  const Millis limit_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  Clock::time_point wave_end_{};
  Clock::time_point last_burst_{};
  std::size_t decisions_ = 0;
  std::size_t regular_ = 0;
  Clock::time_point last_decision_{};
};

// The gateway infer of llama.cpp replicas sends a chat request to the
// replica that already has the longest prefix of its prompt. llama-server
// reuses the longest common prefix of a slot or of its prompt cache, but only
// on its own replica: a conversation that changes replica prefills its whole
// prompt again.
//
// The router keeps a bounded record: the hash of each message prefix of a
// routed request and the replica that received it.
//
// When each routable replica has a measured prompt speed (Observe), the
// request goes to the replica with the lowest estimated time: the prompt
// tokens that are not in the recorded prefix of that replica, divided by its
// prompt speed, plus an estimate of the queue wait. A long matching prefix
// can use a spare parallel slot without waiting for a full response. On gpu01
// on 2026-12-14 a new 47,611-token conversation went in turn to the Vulkan
// replica (778 tokens/s, 61 s of prefill) when the CUDA replica (1,932
// tokens/s) was free.
//
// Without these measurements a request with a known prefix goes to that
// replica, unless the replica has kBusyRequests open requests and another
// replica has fewer. A request with no known prefix goes to the replica with
// the fewest open requests (in turn on a tie).
class ReplicaAffinityRouter final {
 public:
  static constexpr int kBusyRequests = 4;
  // A smaller prompt gives no useful speed sample.
  static constexpr std::int64_t kMinSpeedSampleTokens = 256;

  // The timings of one llama-server chat response.
  struct PromptTiming {
    std::int64_t prompt_tokens = 0;
    std::int64_t cached_tokens = 0;
    double prompt_ms = 0;
    double predicted_ms = 0;
    std::int64_t predicted_tokens = 0;
  };

  explicit ReplicaAffinityRouter(std::size_t capacity = 16384);

  // Hash of a message prefix and the request bytes through that message.
  struct PrefixPoint {
    std::uint64_t hash = 0;
    std::size_t bytes = 0;
  };
  std::vector<PrefixPoint> PrefixPoints(const std::string& body) const;
  struct SlotFeedback {
    int free_slots = 0;
    std::size_t warm_bytes = 0;
    std::size_t busy_warm_bytes = 0;
    std::int64_t previous_prompt_tokens = 0;
  };
  using KvFeedback = std::unordered_map<std::string, SlotFeedback>;
  std::vector<PrefixPoint> PrefixPointsFromJson(const nlohmann::ordered_json& request) const;
  bool LargePrefill(const std::vector<PrefixPoint>& points,
                    const KvFeedback* kv = nullptr);
  std::string AcquirePrepared(const std::vector<std::string>& routable,
                              const std::vector<PrefixPoint>& points,
                              int parallel_slots,
                              std::optional<std::uint64_t>* active_prompt,
                              const KvFeedback* kv = nullptr,
                              bool shared_device = false);

  // Chooses one of the routable base URLs (not empty) for the request body
  // and counts it as open until Release.
  std::string Acquire(const std::vector<std::string>& routable,
                      const std::string& body, int parallel_slots = 1,
                      std::optional<std::uint64_t>* active_prompt = nullptr);
  // Return the same active prompt on every exit, including proxy failure.
  void Release(const std::string& upstream,
               std::optional<std::uint64_t> active_prompt = std::nullopt);
  // Records the timings of a request of request_bytes that upstream answered.
  void Observe(const std::string& upstream, std::size_t request_bytes,
               const PromptTiming& timing);
  // The timings of a llama-server response, or none when it has no complete
  // timings object.
  static std::optional<PromptTiming> ParseTimings(const std::string& json);

  // Prefix hashes at message ends and within long messages. Empty for
  // a body that is not a chat request.
  std::vector<std::uint64_t> PrefixHashes(const std::string& body) const;

 private:
  struct Owner {
    std::string upstream;
    std::uint64_t stamp = 0;
  };
  // Exponential means of the measured replica times.
  struct Speed {
    double tokens_per_ms = 0;
    double request_ms = 0;
  };

  std::string LowestCost(const std::vector<std::string>& routable,
                         const std::vector<PrefixPoint>& points,
                         std::size_t total_bytes, int parallel_slots,
                         const KvFeedback* kv, bool shared_device) const;

  void Remember(const std::vector<std::uint64_t>& hashes,
                const std::string& upstream);

  std::mutex mutex_;
  std::size_t capacity_;
  std::unordered_map<std::uint64_t, Owner> owners_;
  std::deque<std::pair<std::uint64_t, std::uint64_t>> order_;
  std::unordered_map<std::string, int> open_;
  std::unordered_multimap<std::uint64_t, std::string> active_prompts_;
  std::unordered_map<std::string, Speed> speeds_;
  double bytes_per_token_ = 0;
  std::uint64_t stamp_ = 0;
  std::uint64_t turn_ = 0;
};

}  // namespace naim::infer
