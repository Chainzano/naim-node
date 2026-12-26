#include "naim/runtime/infer/runtime/replica_affinity_router.h"

#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string Chat(const std::vector<std::string>& texts) {
  nlohmann::json messages = nlohmann::json::array();
  messages.push_back({{"role", "system"}, {"content", "shared rules"}});
  for (const auto& text : texts) {
    messages.push_back({{"role", "user"}, {"content", text}});
  }
  return nlohmann::json{{"messages", messages},
                        {"tools", nlohmann::json::array()},
                        {"max_tokens", 100}}
      .dump();
}

void PrefillPriority() {
  using namespace std::chrono_literals;
  using Admission = naim::infer::PrefillAdmission;
  using Permit = Admission::Permit;
  auto request = nlohmann::ordered_json::parse(Chat({"choose"}));
  const auto interactive = [&] { return Admission::Interactive(request, request.dump().size()); };
  Expect(interactive(), "small bounded chat");
  request.erase("max_tokens");
  Expect(!interactive(), "unbounded output has no priority");
  request["response_format"] = {{"type", "json_schema"}};
  request["max_tokens"] = 512;
  Expect(interactive(), "small structured call");
  request["max_tokens"] = 513;
  Expect(!interactive(), "large output");
  request["max_tokens"] = 200;
  request["tools"] = nlohmann::json::array({"tool"});
  Expect(interactive(), "a small tool request can use interactive admission");
  request.erase("tools");
  request["messages"][0]["content"] = std::string(4096, 'z');
  Expect(!interactive(), "large input");
  Expect(!Admission::Interactive(nlohmann::ordered_json(), 1), "invalid input");

  naim::infer::ReplicaAffinityRouter router;
  auto body = nlohmann::json::parse(Chat({std::string(12000, 'a')}));
  body["__naim_kv_scope"] = "alpha";
  auto points = router.PrefixPoints(body.dump());
  Expect(router.LargePrefill(points), "first large input");
  router.Release(router.AcquirePrepared({"a"}, points, 4, nullptr));
  body["messages"].push_back({{"role", "user"}, {"content", "continue"}});
  Expect(!router.LargePrefill(router.PrefixPoints(body.dump())), "warm follow-up");
  body["__naim_kv_scope"] = "beta";
  Expect(router.LargePrefill(router.PrefixPoints(body.dump())), "separate owner");

  Admission measured;
  measured.Observe(10000, 1000);
  Expect(measured.Pacing(10000) == 120ms, "measured cold prefill");
  Expect(measured.Pacing(100000) == 500ms, "bounded collection window");
  Admission queue(500ms, 1500ms);
  std::future<void> ordinary;
  {
    Permit decision(queue, true, 2);
    ordinary = std::async(std::launch::async, [&] { Permit turn(queue, false, 2); });
    Expect(ordinary.wait_for(25ms) == std::future_status::timeout, "hold prefill");
    Permit second(queue, true, 2);
  }
  Expect(ordinary.wait_for(1s) == std::future_status::ready, "last release wakes queue");
  ordinary.get();

  // The first large prompt starts immediately. The next one must let
  // a decision that arrives during the first wave pass.
  {
    Permit first(queue, false, 1);
    std::promise<void> entered;
    auto next = std::async(std::launch::async, [&] {
      entered.set_value();
      Permit second(queue, false, 1);
    });
    entered.get_future().wait();
    Expect(next.wait_for(25ms) == std::future_status::timeout, "pace second prefill");
    {
      Permit priority(queue, true, 2);
      Expect(next.wait_for(25ms) == std::future_status::timeout, "protect decision");
    }
    Expect(next.wait_for(350ms) == std::future_status::ready, "end wave on release");
    next.get();
  }

  // The preceding mixed burst enables one bounded window for a staggered arrival.
  {
    auto first = std::async(std::launch::async, [&] { Permit turn(queue, false, 1, 12000); });
    Expect(first.wait_for(10ms) == std::future_status::timeout, "collect staggered requests");
    {
      Permit priority(queue, true, 1);
      Expect(first.wait_for(75ms) == std::future_status::timeout, "honor late short work");
    }
    Expect(first.wait_for(500ms) == std::future_status::ready, "release after last decision");
    first.get();
  }

  Expect(Admission::DispatchLimit(18, 2) == 1, "partial occupancy");
  Expect(Admission::DispatchLimit(18, 18) == 17, "leave interactive headroom");
  Expect(Admission::DispatchLimit(18, 1) == 0 && Admission::DispatchLimit(2, 2) == 0 &&
         Admission::DispatchLimit(18, 19) == 0, "missing or saturated worker");
  {
    Admission ready(500ms, 800ms);
    std::future<void> next;
    {
      Permit short_call(ready, true, 1);
      next = std::async(std::launch::async, [&] {
        Permit bulk(ready, false, 1, 12000, Admission::DispatchLimit(8, 7));
      });
      Expect(next.wait_for(70ms) == std::future_status::timeout, "protect short decode");
    }
    Expect(next.wait_for(350ms) == std::future_status::ready, "dispatch after short decode");
    next.get();
  }
  for (const auto devices : {1U, 2U}) {
    Admission ready(500ms, 800ms);
    { Permit short_call(ready, true, 1); }
    Permit first(ready, false, devices, 12000, 7);
    Permit second(ready, false, devices, 12000, 7);
    auto next = std::async(std::launch::async, [&] {
      Permit bulk(ready, false, devices, 12000, 7);
    });
    const auto status = next.wait_for(200ms);
    Expect(status == (devices == 1 ? std::future_status::ready : std::future_status::timeout),
           "handoff only with one GPU group");
    next.get();
  }

  Admission bounded(500ms, 60ms);
  Permit decision(bounded, true, 2);
  auto forced = std::async(std::launch::async, [&] { Permit turn(bounded, false, 2); });
  Expect(forced.wait_for(1s) == std::future_status::ready, "long request cannot starve");
  forced.get();
}

void ConversationStaysOnItsReplica() {
  naim::infer::ReplicaAffinityRouter router;
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  const auto first = router.Acquire(replicas, Chat({"one"}));
  router.Release(first);
  for (int turn = 0; turn < 6; ++turn) {
    const auto next =
        router.Acquire(replicas, Chat({"one", "answer", std::to_string(turn)}));
    router.Release(next);
    Expect(next == first, "the next turn must use the replica of its prefix");
  }
  std::cout << "ok: replica-affinity-conversation\n";
}

void SharedSystemPrefixSurvivesSuffixChanges() {
  naim::infer::ReplicaAffinityRouter router;
  const std::string prefix(9000, 's');
  const auto first = router.PrefixHashes(Chat({prefix + "one"}));
  const auto second = router.PrefixHashes(Chat({prefix + "two"}));
  Expect(first.size() == 4 && second.size() == 4 && first[2] == second[2] &&
             first.back() != second.back(), "keep the stable prefix only");
  auto changed = nlohmann::ordered_json::parse(Chat({prefix + "one"}));
  changed["chat_template_kwargs"] = {{"mode", "other"}};
  Expect(router.PrefixHashes(changed.dump()).front() != first.front(),
         "different template settings do not share routing hints");
  for (const auto* field : {"tool_choice", "add_generation_prompt", "continue_final_message"}) {
    auto options = nlohmann::ordered_json::parse(Chat({prefix + "one"}));
    options[field] = std::string(field) == "tool_choice" ? nlohmann::json("none")
                                                        : nlohmann::json(true);
    Expect(router.PrefixHashes(options.dump()).back() != first.back(),
           "render options separate duplicate prompt keys");
  }
  const auto home = router.Acquire({"b"}, Chat({prefix + "one"}));
  router.Release(home);
  Expect(router.Acquire({"a", "b"}, Chat({prefix + "two"})) == "b",
         "use the replica with the long common prefix");
}

void NewRequestsGoToTheFreeReplica() {
  naim::infer::ReplicaAffinityRouter router;
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  const auto busy = router.Acquire(replicas, "{}");
  const auto other = router.Acquire(replicas, "{}");
  Expect(busy != other, "a new request must go to the replica with no open request");
  router.Release(busy);
  router.Release(other);
  std::cout << "ok: replica-affinity-least-open\n";
}

void BusyReplicaGivesWayAndGoneReplicaIsSkipped() {
  naim::infer::ReplicaAffinityRouter router;
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  const auto home = router.Acquire(replicas, Chat({"long"}));
  for (int i = 1; i < naim::infer::ReplicaAffinityRouter::kBusyRequests; ++i) {
    Expect(router.Acquire(replicas, Chat({"long", std::to_string(i)})) == home,
           "the replica of the prefix takes requests until it is busy");
  }
  Expect(router.Acquire(replicas, Chat({"long", "more"})) != home,
         "a busy replica gives a request to a free replica");
  const std::vector<std::string> only_other{
      home == replicas[0] ? replicas[1] : replicas[0]};
  Expect(router.Acquire(only_other, Chat({"long", "x"})) == only_other[0],
         "a replica that is not routable is not chosen");
  Expect(router.PrefixHashes("not json").empty(),
         "a body that is not a chat request has no prefix");
  std::cout << "ok: replica-affinity-busy-and-gone\n";
}

void RecordStaysBounded() {
  naim::infer::ReplicaAffinityRouter router(8);
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  for (int i = 0; i < 200; ++i) {
    router.Release(router.Acquire(replicas, Chat({std::to_string(i)})));
  }
  const auto home = router.Acquire(replicas, Chat({"199"}));
  router.Release(home);
  Expect(router.Acquire(replicas, Chat({"199", "next"})) == home,
         "recent records stay after old records go");
  std::cout << "ok: replica-affinity-bounded\n";
}

// gpu01, 2026-12-14: replica a (CUDA) 1,932 and replica b (Vulkan) 778
// prompt tokens per second, 3.5 request bytes per token.
void Measure(naim::infer::ReplicaAffinityRouter& router) {
  naim::infer::ReplicaAffinityRouter::PromptTiming fast;
  fast.prompt_tokens = 22282;
  fast.prompt_ms = 11532;
  fast.predicted_ms = 3000;
  router.Observe("http://a:1", 77987, fast);
  naim::infer::ReplicaAffinityRouter::PromptTiming slow;
  slow.prompt_tokens = 47611;
  slow.prompt_ms = 61175;
  slow.predicted_ms = 3000;
  router.Observe("http://b:2", 166638, slow);
}

void ColdConversationGoesToTheFastFreeReplica() {
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  const std::string text(47000 * 3, 'w');
  for (int start = 0; start < 2; ++start) {
    naim::infer::ReplicaAffinityRouter router;
    Measure(router);
    // Without cost the replicas are taken in turn; with cost both turns
    // give the fast replica.
    if (start == 1) {
      router.Release(router.Acquire({replicas[1]}, "{}"));
    }
    const auto chosen = router.Acquire(replicas, Chat({text}));
    Expect(chosen == replicas[0],
           "a new 47k-token conversation must go to the fast free replica");
    router.Release(chosen);
  }
  std::cout << "ok: replica-cost-cold\n";
}

void WarmPrefixStaysOnTheSlowReplica() {
  naim::infer::ReplicaAffinityRouter router;
  Measure(router);
  const std::string text(47000 * 3, 'w');
  const auto home = router.Acquire({"http://b:2"}, Chat({text}));
  router.Release(home);
  const auto next = router.Acquire({"http://a:1", "http://b:2"},
                                   Chat({text, "short answer", "next"}));
  router.Release(next);
  Expect(next == "http://b:2",
         "a turn with a long cached prefix must stay on its replica");
  std::cout << "ok: replica-cost-warm\n";
}

void WarmContinuationUsesSpareSlot() {
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  for (int slots : {1, 2}) {
    naim::infer::ReplicaAffinityRouter router;
    Measure(router);
    const std::string prefix(24000, 't');
    router.Release(router.Acquire({replicas[1]}, Chat({prefix})));
    router.Acquire({replicas[1]}, Chat({"independent"}));
    const auto next = router.Acquire(replicas, Chat({prefix, "receipt"}), slots);
    Expect(next == replicas[slots == 2 ? 1 : 0],
           "spare capacity can preserve a warm prefix without delaying a full replica");
  }
}

void ParallelCopiesShareCapacity() {
  const std::vector<std::string> replicas{"http://a:1", "http://b:2"};
  for (const bool measured : {false, true}) {
    naim::infer::ReplicaAffinityRouter router;
    if (measured) Measure(router);
    const auto body = Chat({std::string(24000, 't')});
    std::vector<std::string> leases;
    std::vector<std::optional<std::uint64_t>> keys(12);
    int balance = 0;
    for (int i = 0; i < 12; ++i) {
      leases.push_back(router.Acquire(replicas, body, 8, &keys[i]));
      balance += leases.back() == replicas.front() ? 1 : -1;
      Expect(balance >= -1 && balance <= 1, "distribute a burst of prompt copies");
    }
    for (std::size_t i = 0; i < leases.size(); ++i) router.Release(leases[i], keys[i]);
    const auto home = leases.back();
    std::optional<std::uint64_t> unrelated;
    router.Acquire({home}, Chat({"other work"}), 8, &unrelated);
    std::optional<std::uint64_t> replay;
    Expect(router.Acquire(replicas, body, 8, &replay) == home,
           "an unrelated request does not evict a warm replay");
    router.Release(home, replay);
    router.Release(home, unrelated);
    Expect(router.Acquire({replicas.back()}, body, 8) == replicas.back(),
           "only route copies to healthy replicas");
  }
}

void BusyFastReplicaGivesWay() {
  naim::infer::ReplicaAffinityRouter router;
  Measure(router);
  for (int i = 0; i < 6; ++i) {
    router.Acquire({"http://a:1"}, Chat({"other " + std::to_string(i)}));
  }
  const auto chosen =
      router.Acquire({"http://a:1", "http://b:2"}, Chat({"small question"}));
  Expect(chosen == "http://b:2",
         "a small request must not wait behind six requests");
  std::cout << "ok: replica-cost-queue\n";
}

void TimingsAreRead() {
  const auto timing = naim::infer::ReplicaAffinityRouter::ParseTimings(
      R"({"cache_n":21,"prompt_n":4,"prompt_ms":60.9,"predicted_ms":31.9})");
  Expect(timing && timing->prompt_tokens == 4 && timing->cached_tokens == 21 &&
             timing->prompt_ms > 60 && timing->predicted_ms > 31,
         "llama-server timings must be read");
  Expect(!naim::infer::ReplicaAffinityRouter::ParseTimings(R"({"prompt_n":4})"),
         "timings without prompt_ms must be refused");
  std::cout << "ok: replica-cost-timings\n";
}

void SharedWorkersBalanceColdBursts() {
  using Router = naim::infer::ReplicaAffinityRouter;
  Router router;
  Measure(router);
  const std::vector<std::string> workers{"http://a:1", "http://b:2"};
  Router::KvFeedback slots{{workers[0], {9, 0, 0, 0}}, {workers[1], {9, 0, 0, 0}}};
  int on_first = 0;
  for (int i = 0; i < 12; ++i) {
    const auto points = router.PrefixPoints(Chat({std::string(12000, char('a' + i))}));
    on_first += router.AcquirePrepared(workers, points, 9, nullptr, &slots, true) == workers[0];
  }
  Expect(on_first == 6, "a shared GPU must not route a cold burst to one worker");
  const auto points = router.PrefixPoints(Chat({std::string(12000, 't')}));
  slots.at(workers[1]).warm_bytes = points.back().bytes;
  Expect(router.AcquirePrepared(workers, points, 9, nullptr, &slots, true) == workers[1],
         "prefer an idle same-owner match even on a previously slow worker");
}

void PrefillUsesWorkerSlotState() {
  using Router = naim::infer::ReplicaAffinityRouter;
  Router router;
  const std::vector<std::string> replicas{"a", "b"};
  const auto points = router.PrefixPoints(Chat({std::string(12000, 't')}));
  const auto bytes = points.back().bytes;
  router.Release(router.AcquirePrepared({"a"}, points, 4, nullptr));

  // A stale routing hint cannot stand in for an evicted worker checkpoint.
  Router::KvFeedback slots{{"a", {0, 0, 0, 0}}, {"b", {4, 0, 0, 0}}};
  Expect(router.LargePrefill(points, &slots), "an evicted prefix needs prefill");
  Expect(router.AcquirePrepared(replicas, points, 4, nullptr, &slots) == "b",
         "use the free replica after the checkpoint was evicted");
  router.Release("b");

  slots["a"] = {1, bytes, 0, 3000};
  Expect(!router.LargePrefill(points, &slots), "a free matching slot saves prefill");
  Expect(router.AcquirePrepared(replicas, points, 4, nullptr, &slots) == "a",
         "an idle warm slot wins even when the last route was cold");
  router.Release("a");

  slots["a"] = {0, 0, bytes, 0};
  Expect(router.LargePrefill(points, &slots), "a busy match does not bypass admission");
  Expect(router.AcquirePrepared(replicas, points, 4, nullptr, &slots) == "a",
         "wait for a busy match when cold prefill is slower");
  router.Release("a");

  Expect(router.AcquirePrepared({"b"}, points, 4, nullptr, &slots) == "b",
         "a snapshot cannot route work to an unhealthy replica");
  router.Release("b");
}

}  // namespace

int replica_affinity_router_tests() {
  PrefillPriority();
  ConversationStaysOnItsReplica();
  SharedSystemPrefixSurvivesSuffixChanges();
  NewRequestsGoToTheFreeReplica();
  BusyReplicaGivesWayAndGoneReplicaIsSkipped();
  RecordStaysBounded();
  ColdConversationGoesToTheFastFreeReplica();
  WarmPrefixStaysOnTheSlowReplica();
  WarmContinuationUsesSpareSlot();
  ParallelCopiesShareCapacity();
  BusyFastReplicaGivesWay();
  TimingsAreRead();
  PrefillUsesWorkerSlotState();
  SharedWorkersBalanceColdBursts();
  return 0;
}
