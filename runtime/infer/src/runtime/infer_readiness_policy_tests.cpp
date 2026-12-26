#include "naim/runtime/infer/runtime/infer_readiness_policy.h"
#include "naim/runtime/infer/runtime/infer_replica_support.h"
#include "naim/runtime/infer/runtime/llama_prompt_cache_policy.h"
#include "naim/runtime/infer/runtime/replica_affinity_router.h"
#include "naim/runtime/infer/runtime/vllm_launch_argument_builder.h"

#include "naim/security/crypto_utils.h"
#include "naim/state/plane_runtime_token.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void LlamaReplicaDoesNotRequireReplicaTopology() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";

  for (const auto* backend : {"llama-server", "llama-rpc-head"}) {
    Expect(!naim::infer::RuntimeStatusRequiresReplicaTopologyReady(config, backend),
           "a llama.cpp replica should not gate its own status on replica topology");
  }
  std::cout << "ok: infer-readiness-llama-replica\n";
}

void LlamaGatewayRequiresReplicaTopology() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.replica_upstreams.push_back("http://infer-a:18087");

  Expect(naim::infer::RuntimeStatusRequiresReplicaTopologyReady(
             config, "llama-gateway"),
         "the llama.cpp gateway should gate status on replica topology");
  std::cout << "ok: infer-readiness-llama-gateway\n";
}

void LlamaReplicaTopologyFollowsLocalInference() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.control_root = "/nonexistent/naim-control";
  config.worker_group = {
      {"expected_workers", 1},
      {"members", nlohmann::json::array({{{"name", "worker-plane-b"}, {"enabled", true}}})},
  };

  const auto ready = naim::infer::replica_support::InspectReplicaTopology(config, true);
  Expect(ready.replica_groups_expected == 1 && ready.replica_groups_ready == 1 &&
             ready.replica_groups_degraded == 0,
         "a ready llama.cpp replica must report one ready replica group");
  Expect(ready.api_endpoints_expected == 1 && ready.api_endpoints_ready == 1,
         "a ready llama.cpp replica must report its llama-server as one ready endpoint");
  Expect(ready.degraded_reasons.empty(), "a ready llama.cpp replica must have no degraded reason");

  const auto starting = naim::infer::replica_support::InspectReplicaTopology(config, false);
  Expect(starting.replica_groups_ready == 0 && starting.replica_groups_degraded == 1 &&
             starting.api_endpoints_expected == 1 && starting.api_endpoints_ready == 0,
         "a llama.cpp replica without inference must report one degraded replica group");
  Expect(starting.degraded_reasons == std::vector<std::string>{"no_ready_replicas"},
         "a llama.cpp replica without inference must give the no_ready_replicas reason");
  std::cout << "ok: infer-topology-llama-replica\n";
}

void LlamaGatewayTopologyUsesObservedHealth() {
  using naim::infer::replica_support::InspectReplicaTopology;
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.replica_upstreams = {"http://infer-a:18285", "http://infer-b:18286"};

  const auto unknown = InspectReplicaTopology(config, true);
  Expect(unknown.replica_groups_expected == 2 && unknown.replica_groups_observed == 0 &&
             unknown.replica_groups_ready == 0 && unknown.replica_groups_degraded == 0,
         "configured but unobserved replicas are not ready or degraded");
  Expect(unknown.degraded_reasons == std::vector<std::string>{"replica_health_unobserved"},
         "gateway reports unknown before its first probe");

  const auto first_probe = InspectReplicaTopology(config, true, {{config.replica_upstreams[1]}, 1, 1});
  Expect(first_probe.replica_groups_ready == 1 && first_probe.replica_groups_degraded == 0,
         "an unobserved endpoint must not count as unhealthy");

  const auto none = InspectReplicaTopology(config, false, {{}, 2, 1});
  Expect(none.replica_groups_ready == 0 && none.replica_groups_degraded == 2 &&
             none.api_endpoints_expected == 2 && none.api_endpoints_ready == 0,
         "both observed unavailable replicas must count as degraded");
  Expect(none.degraded_reasons == std::vector<std::string>{"no_ready_replicas"},
         "zero ready replicas have a distinct status reason");

  const auto partial = InspectReplicaTopology(config, true, {{config.replica_upstreams[1]}, 2, 1});
  Expect(partial.replica_groups_ready == 1 && partial.replica_groups_degraded == 1 &&
             partial.api_endpoints_ready == 1 &&
             partial.ready_replica_base_urls == std::vector<std::string>{config.replica_upstreams[1]},
         "only the observed healthy endpoint is ready");

  const auto full = InspectReplicaTopology(config, true, {config.replica_upstreams, 2, 1});
  Expect(full.replica_groups_ready == 2 && full.replica_groups_degraded == 0 &&
             full.api_endpoints_ready == 2 && full.degraded_reasons.empty(),
         "both healthy endpoints restore full readiness");
  std::cout << "ok: infer-topology-llama-gateway-observed-health\n";
}

void PhysicalGpuGroupsMergeSharedDevices() {
  using naim::infer::replica_support::CountReplicaGpuGroups;
  naim::infer::replica_support::ReplicaHealthSnapshot health;
  health.gpu_devices = {{"a", {"gpu0"}}, {"b", {"gpu1", "gpu2"}},
                        {"c", {"gpu0", "gpu1"}}, {"d", {"gpu3"}}};

  Expect(CountReplicaGpuGroups(health, {"a", "b", "d"}) == 3,
         "disjoint devices form independent groups");
  Expect(CountReplicaGpuGroups(health, {"a", "b", "c", "d"}) == 2,
         "an overlapping replica joins the groups that use both of its devices");
  Expect(CountReplicaGpuGroups(health, {"d", "b", "a", "c"}) == 2,
         "device grouping is independent of route order");
  Expect(CountReplicaGpuGroups(health, {"a", "c"}) == 1,
         "replicas on the same physical GPU share one group");
  Expect(CountReplicaGpuGroups(health, {"a", "d", "unknown"}) == 1,
         "an unknown device can overlap all ready groups");
  Expect(CountReplicaGpuGroups(health, {}) == 1,
         "no candidates use the conservative default");
}

void LlamaGatewayLoadsOnlyFreshMatchingHealth() {
  namespace fs = std::filesystem;
  using naim::infer::replica_support::LoadReplicaHealthSnapshot;
  using naim::infer::replica_support::SaveReplicaHealthSnapshot;
  const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto path = fs::temp_directory_path() / ("naim-replica-health-" + std::to_string(suffix));
  Expect(fs::create_directory(path), "cannot make the replica health fixture directory");
  naim::infer::RuntimeConfig config;
  config.control_root = path.string();
  config.replica_upstreams = {"http://infer-a:18285", "http://infer-b:18286"};
  const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  Expect(LoadReplicaHealthSnapshot(config).observed_replicas == 0,
         "a missing snapshot leaves the gateway health unobserved");
  SaveReplicaHealthSnapshot(config, {{config.replica_upstreams[1]}, 2, now});
  const auto fresh = LoadReplicaHealthSnapshot(config);
  Expect(fresh.observed_replicas == 2 &&
             fresh.ready_upstreams == std::vector<std::string>{config.replica_upstreams[1]},
         "the saved health snapshot must preserve the identity of the ready replica");
  auto different = config;
  different.replica_upstreams[0] = "http://infer-c:18287";
  Expect(LoadReplicaHealthSnapshot(different).observed_replicas == 0,
         "a changed replica configuration must not inherit stale health");
  SaveReplicaHealthSnapshot(config, {{"http://infer-c:18287"}, 2, now});
  Expect(LoadReplicaHealthSnapshot(config).observed_replicas == 0,
         "a snapshot with an unconfigured endpoint must be rejected");
  SaveReplicaHealthSnapshot(config, {config.replica_upstreams, 2, now - 10000});
  Expect(LoadReplicaHealthSnapshot(config).observed_replicas == 0,
         "an expired snapshot must not report ready replicas");
  fs::remove(path / "replica-health.json");
  fs::remove(path);
}

void LocalRuntimeRequiresReplicaTopologyByDefault() {
  naim::infer::RuntimeConfig config;

  Expect(
      naim::infer::RuntimeStatusRequiresReplicaTopologyReady(config, "llama"),
      "non-leaf runtime should preserve topology readiness gating");
  std::cout << "ok: infer-readiness-default\n";
}

void VllmMpRuntimeDoesNotRequireNaimReplicaTopology() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "vllm";
  config.distributed_backend = "mp";

  Expect(
      !naim::infer::RuntimeStatusRequiresReplicaTopologyReady(config, "vllm"),
      "vLLM mp runtime should use gateway health rather than NAIM worker "
      "topology");
  std::cout << "ok: infer-readiness-vllm-mp\n";
}

void VllmLaunchArgumentsAreUnique() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "vllm";
  config.distributed_backend = "mp";
  config.language_model_only = true;
  config.enable_auto_tool_choice = true;
  config.enable_expert_parallel = true;
  config.tool_call_parser = "qwen3_xml";
  config.max_num_batched_tokens = 4096;
  config.speculative_config = {
      {"method", "mtp"},
      {"num_speculative_tokens", 1},
  };
  config.compilation_config = {
      {"mode", 0},
      {"cudagraph_mode", "FULL_DECODE_ONLY"},
  };
  const auto args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      config, "/models/qwen", std::optional<std::string>("qwen"), false, false);
  Expect(std::count(args.begin(), args.end(), "--enable-prefix-caching") == 1,
         "vLLM prefix caching must be enabled by default");
  Expect(std::find(args.begin(), args.end(), "--no-enable-prefix-caching") ==
             args.end(),
         "vLLM enabled prefix caching must not also be disabled");
  Expect(std::count(args.begin(), args.end(), "--language-model-only") == 1,
         "vLLM launch arguments should contain language-model-only once");
  Expect(std::count(args.begin(), args.end(), "--enable-expert-parallel") == 1,
         "vLLM launch arguments should contain expert parallel once");
  Expect(std::count(args.begin(), args.end(), "--tool-call-parser") == 1,
         "vLLM launch arguments should contain tool-call-parser once");
  Expect(std::count(args.begin(), args.end(), "--speculative-config") == 1,
         "vLLM launch arguments should contain speculative-config once");
  Expect(std::count(args.begin(), args.end(), "--compilation-config") == 1,
         "vLLM launch arguments should contain compilation-config once");
  const auto batched_tokens =
      std::find(args.begin(), args.end(), "--max-num-batched-tokens");
  Expect(batched_tokens != args.end() &&
             std::next(batched_tokens) != args.end() &&
             *std::next(batched_tokens) == "4096",
         "vLLM launch arguments should preserve max-num-batched-tokens");
  const auto speculative =
      std::find(args.begin(), args.end(), "--speculative-config");
  Expect(speculative != args.end() && std::next(speculative) != args.end() &&
             nlohmann::json::parse(*std::next(speculative)) ==
                 config.speculative_config,
         "vLLM speculative config should preserve its JSON contract");
  const auto compilation =
      std::find(args.begin(), args.end(), "--compilation-config");
  Expect(compilation != args.end() && std::next(compilation) != args.end() &&
             nlohmann::json::parse(*std::next(compilation)) ==
                 config.compilation_config,
         "vLLM compilation config should preserve its JSON contract");
  Expect(std::find(args.begin(), args.end(), "--tokenizer-mode") == args.end(),
         "vLLM tokenizer mode must be omitted when it is auto");
  config.tokenizer_mode = "inkling";
  const auto inkling_args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      config, "/models/inkling", std::optional<std::string>("inkling"), false, false);
  const auto tokenizer_mode =
      std::find(inkling_args.begin(), inkling_args.end(), "--tokenizer-mode");
  Expect(tokenizer_mode != inkling_args.end() &&
             std::next(tokenizer_mode) != inkling_args.end() &&
             *std::next(tokenizer_mode) == "inkling",
         "vLLM launch arguments should preserve the tokenizer mode");
  Expect(std::find(inkling_args.begin(), inkling_args.end(),
                  "--reasoning-config") == inkling_args.end(),
         "vLLM reasoning config must be omitted without an end text");
  auto ended = config;
  ended.reasoning_parser = "inkling";
  ended.reasoning_end_text = "I must answer now.";
  const auto ended_args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      ended, "/models/inkling", std::optional<std::string>("inkling"), false,
      false);
  const auto reasoning =
      std::find(ended_args.begin(), ended_args.end(), "--reasoning-config");
  Expect(reasoning != ended_args.end() &&
             std::next(reasoning) != ended_args.end() &&
             nlohmann::json::parse(*std::next(reasoning)) ==
                 nlohmann::json{{"reasoning_end_str",
                                 "\n\nI must answer now.\n<|end_message|>"}},
         "vLLM reasoning config should end with the Inkling end marker");
  ended.reasoning_parser = "deepseek_r1";
  const auto think_args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      ended, "/models/other", std::optional<std::string>("other"), false,
      false);
  const auto think = std::find(think_args.begin(), think_args.end(),
                               "--reasoning-config");
  Expect(think != think_args.end() && std::next(think) != think_args.end() &&
             nlohmann::json::parse(*std::next(think)) ==
                 nlohmann::json{{"reasoning_end_str",
                                 "\n\nI must answer now.\n</think>"}},
         "vLLM reasoning config should end with the think end marker");
  ended.reasoning_parser.clear();
  const auto plain_args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      ended, "/models/other", std::optional<std::string>("other"), false,
      false);
  Expect(std::find(plain_args.begin(), plain_args.end(),
                  "--reasoning-config") == plain_args.end(),
         "vLLM without a reasoning parser has no reasoning end to close");
  std::cout << "ok: infer-vllm-launch-arguments-unique\n";
}

void VllmPrefixCachingCanBeDisabled() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "vllm";
  config.distributed_backend = "mp";
  config.enable_prefix_caching = false;
  const auto args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      config, "/models/qwen", std::optional<std::string>("qwen"), false, false);
  Expect(std::find(args.begin(), args.end(), "--enable-prefix-caching") ==
             args.end(),
         "vLLM prefix caching flag must be omitted when disabled");
  // vLLM enables the cache by default; only the explicit flag disables it.
  Expect(std::count(args.begin(), args.end(), "--no-enable-prefix-caching") ==
             1,
         "vLLM prefix caching must be disabled explicitly");
  Expect(std::find(args.begin(), args.end(), "--prefix-match-unit") ==
             args.end(),
         "vLLM prefix match unit must be omitted by default");
  config.enable_prefix_caching = true;
  config.prefix_match_unit = 16;
  const auto tuned_args = naim::infer::VllmLaunchArgumentBuilder{}.Build(
      config, "/models/qwen", std::optional<std::string>("qwen"), false, false);
  const auto unit =
      std::find(tuned_args.begin(), tuned_args.end(), "--prefix-match-unit");
  Expect(unit != tuned_args.end() && std::next(unit) != tuned_args.end() &&
             *std::next(unit) == "16",
         "vLLM prefix match unit must reach the launch command");
  config.enable_prefix_caching = false;
  bool rejected_without_cache = false;
  try {
    static_cast<void>(naim::infer::VllmLaunchArgumentBuilder{}.Build(
        config, "/models/qwen", std::optional<std::string>("qwen"), false,
        false));
  } catch (const std::invalid_argument &) {
    rejected_without_cache = true;
  }
  Expect(rejected_without_cache,
         "vLLM prefix match unit must require prefix caching");
  std::cout << "ok: infer-vllm-prefix-caching-disabled\n";
}

void UserKvSlotFeedback() {
  const std::string key(64, '1');
  naim::infer::UserKvSlots pool(1, key);
  const auto request = [&](char who) {
    const std::string scope(64, who);
    return nlohmann::ordered_json{
        {"__naim_kv_scope", scope},
        {"__naim_kv_proof", naim::ComputeHmacSha256Hex(key, scope)},
        {"messages", nlohmann::ordered_json::array(
            {{{"role", "user"}, {"content", "verified private request"}}})}};
  };
  const auto probe = [&](const nlohmann::ordered_json& chat) {
    return nlohmann::ordered_json{
        {"__naim_kv_scope", chat.at("__naim_kv_scope")},
        {"__naim_kv_proof", chat.at("__naim_kv_proof")},
        {"prefixes", naim::infer::ReplicaAffinityRouter{}.PrefixHashes(chat.dump())}};
  };
  auto alpha = request('a');
  auto beta = request('b');
  const auto alpha_probe = probe(alpha);
  auto beta_probe = probe(beta);
  Expect(pool.Query(alpha_probe)->at("warm_prefix_count") == 0,
         "an unused slot has no confirmed prefix");
  pool.Acquire(alpha)->Commit(20);
  auto warm = pool.Query(alpha_probe);
  Expect(warm && warm->at("free_slots") == 1 && warm->at("warm_prefix_count") == 1 &&
             warm->at("previous_prompt_tokens") == 20,
         "the completed engine response confirms an owner slot");
  Expect(pool.Query(beta_probe)->at("warm_prefix_count") == 0,
         "another verified owner cannot see the warm slot");
  beta_probe["prefixes"] = alpha_probe.at("prefixes");
  Expect(pool.Query(beta_probe)->at("warm_prefix_count") == 0,
         "another owner cannot see a cached prefix by guessing its hash");
  auto false_proof = alpha_probe;
  false_proof["__naim_kv_proof"] = beta_probe.at("__naim_kv_proof");
  Expect(!pool.Query(false_proof), "reject an invalid owner proof");
  auto next = request('a');
  {
    auto cancelled = pool.Acquire(next);
    auto busy = pool.Query(alpha_probe);
    Expect(busy && busy->at("free_slots") == 0 && busy->at("warm_prefix_count") == 0 &&
               busy->at("busy_prefix_count") == 1,
           "an active slot is a possible future match only");
  }
  Expect(pool.Query(alpha_probe)->at("warm_prefix_count") == 0,
         "a failed response invalidates the slot checkpoint");
  alpha = request('a');
  pool.Acquire(alpha)->Commit(20);
  pool.Acquire(beta)->Commit(20);
  Expect(pool.Query(alpha_probe)->at("warm_prefix_count") == 0,
         "an evicted slot cannot be selected by a stale owner hint");
}

void UserKvIsolation() {
  naim::DesiredState state;
  state.protected_plane = true;
  state.inference.runtime_engine = "llama.cpp";
  state.inference.enable_prefix_caching = true;
  auto& infer = state.instances.emplace_back();
  infer.role = naim::InstanceRole::Infer;
  Expect(naim::SetPlaneRuntimeToken(&state, "fixture"), "install Infer KV key");
  const auto key = infer.environment.at("NAIM_INFER_KV_KEY");
  Expect(key == naim::ComputeHmacSha256Hex("fixture", "naim-infer-kv-v1") &&
             !infer.environment.contains("NAIM_PLANE_RUNTIME_TOKEN"),
         "Infer receives only a derived key");
  naim::RemovePlaneRuntimeToken(&state);
  Expect(!infer.environment.contains("NAIM_INFER_KV_KEY"), "strip key from state");

  naim::infer::UserKvSlots pool(2, key);
  auto acquire = [&](char who, bool expected, int slot, bool verified = true,
                     std::string topic = {}) {
    const std::string scope(64, who);
    nlohmann::ordered_json payload{
        {"id_slot", 99}, {"cache_prompt", true}, {"n_cache_reuse", 32},
        {"__naim_kv_scope", scope},
        {"__naim_kv_proof", verified ? naim::ComputeHmacSha256Hex(key, scope) : "invalid"}};
    if (!topic.empty()) {
      payload["messages"] = nlohmann::ordered_json::array(
          {{{"role", "system"}, {"content", "common"}},
           {{"role", "user"}, {"content", topic}}});
    }
    auto lease = pool.Acquire(payload);
    Expect(payload.at("cache_prompt") == expected && payload.at("id_slot") == slot &&
               payload.at("n_cache_reuse") == 0 && !payload.contains("__naim_kv_scope") &&
               !payload.contains("__naim_kv_proof"),
           "scope validation, slot assignment and private field removal");
    return lease;
  };
  {
    auto first = acquire('a', false, 0);
    auto second = acquire('b', false, 1);
    first->Commit();
    second->Commit();
  }
  acquire('a', true, 0)->Commit();
  acquire('b', true, 1)->Commit();
  acquire('a', true, 0);  // Cancelled stream, no commit.
  acquire('a', false, 0)->Commit();
  acquire('c', false, 1)->Commit();
  acquire('c', false, 0, false)->Commit();
  nlohmann::ordered_json anonymous = {{"cache_prompt", true}};
  pool.Acquire(anonymous)->Commit();
  Expect(anonymous.at("cache_prompt") == false, "anonymous requests cannot reuse KV");
  {
    auto first = acquire('a', false, 0, true, "one");
    auto second = acquire('a', false, 1, true, "two");
    first->Commit();
    second->Commit();
  }
  acquire('a', true, 0, true, "three")->Commit();  // Equal prefixes, most recent.
  acquire('a', true, 1, true, "two")->Commit();    // Older, longer match.
  acquire('a', true, 1, true, "two")->Commit();    // Do not rotate on a hit.
  acquire('b', false, 0, true, "two")->Commit();   // Different owner, cold.
  acquire('a', true, 1, true, "two")->Commit();
  const std::string owner(64, 'a');
  nlohmann::ordered_json background{
      {"__naim_kv_scope", owner},
      {"__naim_kv_proof", naim::ComputeHmacSha256Hex(key, owner)},
      {"messages", nlohmann::ordered_json::array(
                       {{{"role", "system"}, {"content", "different"}}})}};
  pool.Acquire(background)->Commit();
  Expect(background.at("id_slot") == 0 && !background.at("cache_prompt").get<bool>(),
         "a disjoint request uses the oldest slot without cross-user reuse");
  acquire('a', true, 1, true, "two")->Commit();
  {
    naim::infer::UserKvSlots replicas(3, key);
    auto request = [&](char who, const char* text) {
      const std::string scope(64, who);
      return nlohmann::ordered_json{
          {"__naim_kv_scope", scope},
          {"__naim_kv_proof", naim::ComputeHmacSha256Hex(key, scope)},
          {"messages", nlohmann::ordered_json::array(
                           {{{"role", "system"}, {"content", text}}})}};
    };
    auto original = request('a', "conversation");
    replicas.Acquire(original)->Commit();
    auto one = request('b', "concurrent");
    auto two = one;
    {
      auto first = replicas.Acquire(one);
      auto second = replicas.Acquire(two);
      first->Commit();
      second->Commit();
    }
    auto incoming = request('c', "concurrent");
    replicas.Acquire(incoming)->Commit();
    Expect(incoming.at("id_slot") == two.at("id_slot") &&
               !incoming.at("cache_prompt").get<bool>(),
           "evict the older duplicate without reusing another principal's KV");
    auto again = request('a', "conversation");
    replicas.Acquire(again)->Commit();
    Expect(again.at("id_slot") == original.at("id_slot") &&
               again.at("cache_prompt").get<bool>(),
           "a concurrent scan preserves the distinct older conversation");
  }
  naim::infer::RuntimeConfig config;
  config.protected_plane = true;
  config.enable_prefix_caching = true;
  const auto args = naim::infer::LlamaPromptCachePolicy{}.LaunchArgs(config);
  const auto step = std::find(args.begin(), args.end(), "--checkpoint-min-step");
  Expect(step != args.end() && step + 1 != args.end() && *(step + 1) == "16",
         "support intermediate user context checkpoints");
  for (const auto* flag : {"--no-kv-unified", "--no-cache-prompt", "--no-cache-idle-slots"}) {
    Expect(std::find(args.begin(), args.end(), flag) != args.end(), "no shared KV");
  }
}

void UserKvDuplicatePressure() {
  const auto key = naim::ComputeHmacSha256Hex("fixture", "naim-infer-kv-v1");
  const auto request = [&](char who, const char* text) {
    const std::string scope(64, who);
    return nlohmann::ordered_json{
        {"__naim_kv_scope", scope},
        {"__naim_kv_proof", naim::ComputeHmacSha256Hex(key, scope)},
        {"messages", nlohmann::ordered_json::array(
                         {{{"role", "system"}, {"content", text}}})}};
  };
  {
    naim::infer::UserKvSlots pool(3, key);
    auto first = request('a', "conversation");
    pool.Acquire(first)->Commit();
    auto again = request('a', "conversation");
    pool.Acquire(again)->Commit();
    for (int i = 0; i < 7; ++i) {
      auto scan = request('b', std::to_string(i).c_str());
      pool.Acquire(scan)->Commit();
      Expect(scan.at("cache_prompt") == false || scan.at("id_slot") != first.at("id_slot"),
             "a different principal cannot inherit a protected conversation");
      Expect((scan.at("id_slot") == first.at("id_slot")) == (i == 6),
             "a reused slot survives a short scan and then expires");
    }
  }
  {
    naim::infer::UserKvSlots pool(6, key);
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 2; ++j) {
        auto old = request('a', std::to_string(i).c_str());
        pool.Acquire(old)->Commit();
      }
    }
    std::vector<std::size_t> assigned;
    for (int i = 0; i < 4; ++i) {
      auto next = request('b', std::to_string(i).c_str());
      pool.Acquire(next)->Commit();
      assigned.push_back(next.at("id_slot").get<std::size_t>());
      Expect(next.at("cache_prompt") == false,
             "another owner cannot reuse a displaced slot");
    }
    for (int i = 0; i < 4; ++i) {
      auto repeat = request('b', std::to_string(i).c_str());
      pool.Acquire(repeat)->Commit();
      Expect(repeat.at("id_slot") == assigned[i] && repeat.at("cache_prompt") == true,
             "second chances leave space for the next burst");
    }
  }
  const auto fill = [&](naim::infer::UserKvSlots& pool, int count) {
    std::vector<std::unique_ptr<naim::infer::UserKvSlots::Lease>> leases;
    auto first = request('b', "concurrent copies");
    for (int i = 0; i < count; ++i) {
      auto duplicate = request('b', "concurrent copies");
      leases.push_back(pool.Acquire(duplicate));
      if (i == 0) first = std::move(duplicate);
    }
    // Complete from oldest lease to newest, with one distinct age per slot.
    for (auto& lease : leases) {
      lease->Commit();
      lease.reset();
    }
    return first.at("id_slot").get<std::size_t>();
  };

  for (const int slots : {8, 12}) {
    naim::infer::UserKvSlots pool(slots, key);
    auto distinct = request('a', "keep this older prompt");
    pool.Acquire(distinct)->Commit();
    auto other = request('b', "same owner, different prompt");
    pool.Acquire(other)->Commit();
    const auto oldest_copy = fill(pool, slots - 2);

    auto incoming = request('c', "concurrent copies");
    pool.Acquire(incoming)->Commit();
    Expect(incoming.at("id_slot") == oldest_copy &&
               incoming.at("cache_prompt") == false,
           "pressure evicts the oldest duplicate within its scope");
    auto distinct_again = request('a', "keep this older prompt");
    pool.Acquire(distinct_again)->Commit();
    auto other_again = request('b', "same owner, different prompt");
    pool.Acquire(other_again)->Commit();
    Expect(distinct_again.at("id_slot") == distinct.at("id_slot") &&
               distinct_again.at("cache_prompt") == true &&
               other_again.at("id_slot") == other.at("id_slot") &&
               other_again.at("cache_prompt") == true,
           "unrelated and same-owner distinct prefixes survive duplicate pressure");
  }

  naim::infer::UserKvSlots pool(3, key);
  auto oldest = request('a', "oldest distinct prompt");
  pool.Acquire(oldest)->Commit();
  const auto older_copy = fill(pool, 2);
  auto continuation = request('b', "concurrent copies");
  continuation["messages"].push_back({{"role", "user"}, {"content", "new turn"}});
  pool.Acquire(continuation)->Commit();
  Expect(continuation.at("id_slot") != older_copy &&
             continuation.at("cache_prompt") == true,
         "the newest equal hit is selected for continuation");
  auto incoming = request('c', "needs a slot");
  pool.Acquire(incoming)->Commit();
  Expect(incoming.at("id_slot") == oldest.at("id_slot") &&
             incoming.at("cache_prompt") == false,
         "a surviving copy no longer has an artificially old age");
}

void UserKvLongPrefixRouting() {
  const auto key = naim::ComputeHmacSha256Hex("fixture", "naim-infer-kv-v1");
  const std::string scope(64, 'a');
  const auto proof = naim::ComputeHmacSha256Hex(key, scope);
  naim::infer::UserKvSlots pool(2, key);
  auto history = nlohmann::ordered_json::array();
  for (std::size_t i = 0; i < 1100; ++i) {
    history.push_back({{"role", i % 2 == 0 ? "user" : "assistant"},
                       {"content", "Earlier message " + std::to_string(i)}});
  }
  const auto request = [&](const char* topic, std::size_t turns) {
    auto messages = history;
    messages.push_back({{"role", "user"}, {"content", topic}});
    for (std::size_t i = 0; i < turns; ++i) {
      messages.push_back({{"role", "assistant"},
                          {"content", "Continuation " + std::to_string(i)}});
    }
    return nlohmann::ordered_json{
        {"messages", std::move(messages)},
        {"__naim_kv_scope", scope},
        {"__naim_kv_proof", proof},
    };
  };
  auto older = request("first topic", 12);
  auto newer = request("second topic", 15);
  auto first = pool.Acquire(older);
  auto second = pool.Acquire(newer);
  Expect(older.at("id_slot") == 0 && newer.at("id_slot") == 1,
         "two concurrent conversations use separate slots");
  first->Commit();
  first.reset();
  second->Commit();
  second.reset();

  auto continuing = request("first topic", 8);
  auto continuation = pool.Acquire(continuing);
  Expect(continuing.at("cache_prompt") == true && continuing.at("id_slot") == 0,
         "a shared prefix beyond 1024 points beats a newer unrelated slot");
  continuation->Commit();
  continuation.reset();

  auto extending = request("second topic", 16);
  auto extension = pool.Acquire(extending);
  Expect(extending.at("cache_prompt") == true && extending.at("id_slot") == 1,
         "a long prefix still matches after appending a turn");
  extension->Commit();
}

void LlamaPromptCacheFollowsPrefixCaching() {
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  nlohmann::ordered_json payload = {{"cache_prompt", true}};
  config.max_num_seqs = 1;
  const std::vector<std::string> single{
      "--cache-prompt", "--cache-reuse", "0", "--no-cache-idle-slots"};
  Expect(naim::infer::LlamaPromptCachePolicy{}.LaunchArgs(config) == single,
         "keep the exact prefix in the single slot");
  config.max_num_seqs = 2;
  const std::vector<std::string> multi{"--cache-prompt", "--cache-reuse", "0"};
  Expect(naim::infer::LlamaPromptCachePolicy{}.LaunchArgs(config) == multi,
         "keep server idle-slot management with parallel sequences");
  payload["cache_prompt"] = false;
  naim::infer::LlamaPromptCachePolicy{}.ApplyToRequest(config, &payload);
  Expect(payload.at("cache_prompt") == false, "respect per-request cache opt-out");
  payload["cache_prompt"] = true;
  naim::infer::LlamaPromptCachePolicy{}.ApplyToRequest(config, &payload);
  Expect(payload.at("cache_prompt") == true,
         "a plane with prefix caching keeps the cache choice of the request");

  config.enable_prefix_caching = false;
  const std::vector<std::string> expected = {"--no-cache-prompt", "--cache-ram", "0"};
  Expect(naim::infer::LlamaPromptCachePolicy{}.LaunchArgs(config) == expected,
         "llama-server must start without the prompt and host memory cache");
  naim::infer::LlamaPromptCachePolicy{}.ApplyToRequest(config, &payload);
  Expect(payload.at("cache_prompt") == false,
         "a request must not turn the prompt cache on again");

  config.runtime_engine = "vllm";
  nlohmann::ordered_json vllm_payload = nlohmann::ordered_json::object();
  naim::infer::LlamaPromptCachePolicy{}.ApplyToRequest(config, &vllm_payload);
  Expect(!vllm_payload.contains("cache_prompt"),
         "vLLM requests get no llama.cpp field");
  std::cout << "ok: infer-llama-prompt-cache-isolation\n";
}

void VllmTurboQuantModeFollowsKvCacheDtype() {
  Expect(naim::infer::IsVllmTurboQuantKvCacheDtype("turboquant_k8v4"),
         "vLLM TurboQuant K8V4 should enable the TurboQuant runtime path");
  Expect(!naim::infer::IsVllmTurboQuantKvCacheDtype("fp8"),
         "ordinary FP8 KV cache should disable the TurboQuant runtime path");
  Expect(!naim::infer::IsVllmTurboQuantKvCacheDtype("auto"),
         "automatic KV cache selection should disable the TurboQuant runtime "
         "path");
  std::cout << "ok: infer-vllm-turboquant-runtime-mode\n";
}

void VllmRuntimeHookPathIsAlwaysPrepended() {
  Expect(naim::infer::BuildVllmRuntimePythonPath("/runtime/hooks", "") ==
             "/runtime/hooks",
         "vLLM hook path should work without an existing Python path");
  Expect(naim::infer::BuildVllmRuntimePythonPath("/runtime/hooks",
                                                 "/operator/extensions") ==
             "/runtime/hooks:/operator/extensions",
         "vLLM hook path should preserve operator Python extensions");
  bool rejected_empty_hook_path = false;
  try {
    static_cast<void>(
        naim::infer::BuildVllmRuntimePythonPath("", "/operator/extensions"));
  } catch (const std::invalid_argument &) {
    rejected_empty_hook_path = true;
  }
  Expect(rejected_empty_hook_path, "vLLM hook path should not be empty");
  std::cout << "ok: infer-vllm-runtime-hook-path\n";
}

void VllmFlashInferWorkspaceUsesPersistentModelCache() {
  naim::infer::RuntimeConfig config;
  config.model_cache_dir = "/naim/shared/models/cache";
  Expect(naim::infer::ResolveVllmFlashInferWorkspaceBase(config) ==
             "/naim/shared/models/cache/flashinfer-workspace",
         "FlashInfer workspace should use the persistent model cache");

  config.model_cache_dir.clear();
  config.models_root = "/operator/models";
  Expect(naim::infer::ResolveVllmFlashInferWorkspaceBase(config) ==
             "/operator/models/cache/flashinfer-workspace",
         "FlashInfer workspace should follow the configured models root");
  std::cout << "ok: infer-vllm-flashinfer-workspace\n";
}

} // namespace

void UpstreamHealthWatchStopsAfterFailuresInARow() {
  naim::infer::UpstreamHealthWatch watch(3);
  Expect(!watch.Observe(false) && !watch.Observe(false),
         "two failures must not stop the runtime");
  Expect(!watch.Observe(true) && watch.failures() == 0,
         "a healthy check must reset the failures");
  Expect(!watch.Observe(false) && !watch.Observe(false) && watch.Observe(false),
         "three failures in a row must stop the runtime");
}

int infer_readiness_policy_tests() {
  LlamaReplicaDoesNotRequireReplicaTopology();
  LlamaGatewayRequiresReplicaTopology();
  LlamaReplicaTopologyFollowsLocalInference();
  LlamaGatewayTopologyUsesObservedHealth();
  LlamaGatewayLoadsOnlyFreshMatchingHealth();
  PhysicalGpuGroupsMergeSharedDevices();
  LocalRuntimeRequiresReplicaTopologyByDefault();
  VllmMpRuntimeDoesNotRequireNaimReplicaTopology();
  VllmLaunchArgumentsAreUnique();
  VllmPrefixCachingCanBeDisabled();
  UserKvIsolation();
  UserKvSlotFeedback();
  UserKvDuplicatePressure();
  UserKvLongPrefixRouting();
  LlamaPromptCacheFollowsPrefixCaching();
  VllmTurboQuantModeFollowsKvCacheDtype();
  VllmRuntimeHookPathIsAlwaysPrepended();
  VllmFlashInferWorkspaceUsesPersistentModelCache();
  UpstreamHealthWatchStopsAfterFailuresInARow();
  return 0;
}
