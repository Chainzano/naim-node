#include "naim/runtime/draft_policy.h"
#include "naim/runtime/model_runtime_paths.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "naim/planning/compose_renderer.h"
#include "naim/planning/planner.h"
#include "naim/planning/scheduling_policy.h"
#include "naim/planning/execution_plan.h"
#include "naim/runtime/infer_runtime_config.h"
#include "naim/state/state_json.h"
#include "naim/state/state_json_runtime_codecs.h"
#include "naim/state/state_json_settings_codecs.h"
#include "naim/state/sqlite_store.h"
#include "naim/state/desired_state_v2_projector.h"
#include "naim/state/desired_state_v2_renderer.h"
#include "naim/state/desired_state_v2_validator.h"
#include "naim/state/plane_runtime_token.h"
#include "naim/state/worker_group_topology.h"

namespace {

using nlohmann::json;

naim::DesiredState RenderValid(const json& value, const std::string& name) {
  try {
    naim::DesiredStateV2Validator::ValidateOrThrow(value);
    auto state = naim::DesiredStateV2Renderer::Render(value);
    if (state.plane_name.empty()) {
      throw std::runtime_error("renderer returned empty plane_name");
    }
    return state;
  } catch (const std::exception& ex) {
    throw std::runtime_error("expected valid scenario '" + name + "': " + ex.what());
  }
}

void ExpectInvalid(const json& value, const std::string& name) {
  try {
    naim::DesiredStateV2Validator::ValidateOrThrow(value);
  } catch (const std::exception&) {
    std::cout << "ok-invalid: " << name << '\n';
    return;
  }
  throw std::runtime_error("expected invalid scenario '" + name + "' to fail validation");
}

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

const naim::InstanceSpec& FindInstance(
    const naim::DesiredState& state,
    const std::string& name) {
  for (const auto& instance : state.instances) {
    if (instance.name == name) {
      return instance;
    }
  }
  throw std::runtime_error("instance not found: " + name);
}

naim::InstanceSpec& FindMutableInstance(
    naim::DesiredState* state,
    const std::string& name) {
  if (state == nullptr) {
    throw std::runtime_error("state is null");
  }
  for (auto& instance : state->instances) {
    if (instance.name == name) {
      return instance;
    }
  }
  throw std::runtime_error("instance not found: " + name);
}

const naim::DiskSpec& FindDisk(
    const naim::DesiredState& state,
    const std::string& name) {
  for (const auto& disk : state.disks) {
    if (disk.name == name) {
      return disk;
    }
  }
  throw std::runtime_error("disk not found: " + name);
}

const naim::DiskSpec& FindDiskOnNode(
    const naim::DesiredState& state,
    const std::string& name,
    const std::string& node_name) {
  for (const auto& disk : state.disks) {
    if (disk.name == name && disk.node_name == node_name) {
      return disk;
    }
  }
  throw std::runtime_error("disk not found: " + name + " on " + node_name);
}

}  // namespace

int desired_state_v2_validator_tests() {
  for (const auto& invalid_name : {"../escape", "plane/name", "Plane", "plane_name",
                                   "plane:other", "-plane"}) {
    ExpectInvalid(
        json{{"version", 2},
             {"plane_name", invalid_name},
             {"plane_mode", "compute"},
             {"runtime", {{"engine", "custom"}, {"workers", 1}}}},
        "unsafe-plane-name");
  }
  RenderValid(
      json{{"version", 2},
           {"plane_name", "safe-plane-1"},
           {"plane_mode", "compute"},
           {"runtime", {{"engine", "custom"}, {"workers", 1}}}},
      "safe-plane-name");
  {
    json district{{"version", 2},
                  {"plane_name", "district-plane"},
                  {"plane_mode", "compute"},
                  {"district", "Research & Ops"},
                  {"runtime", {{"engine", "custom"}, {"workers", 1}}}};
    const auto state = RenderValid(district, "district");
    Expect(state.district == "Research & Ops", "the district was not rendered");
    Expect(naim::DesiredStateV2Projector::Project(state)["district"] == "Research & Ops",
           "the district was not projected");
    Expect(naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(state)).district ==
               "Research & Ops",
           "the district was lost in the state JSON");
    Expect(!naim::DesiredStateV2Projector::Project(
                RenderValid(json{{"version", 2},
                                 {"plane_name", "no-district"},
                                 {"plane_mode", "compute"},
                                 {"runtime", {{"engine", "custom"}, {"workers", 1}}}},
                            "no-district"))
                .contains("district"),
           "a plane without a district got a district");
    for (const auto& bad : {json(""), json(" Ops"), json("Ops "), json("a\tb"),
                            json(std::string(65, 'x')), json(5), json(nullptr)}) {
      auto invalid = district;
      invalid["district"] = bad;
      ExpectInvalid(invalid, "bad-district");
    }
  }
  {
    json state{{"version", 2}, {"plane_name", "hook-check"}, {"plane_mode", "compute"},
               {"runtime", {{"engine", "custom"}, {"workers", 1}}}};
    state["hooks"]["post_deploy_script"] = "bundle://deploy/post.sh";
    RenderValid(state, "plane-bundle-hook");
    for (const auto* path : {"/tmp/post.sh", "../post.sh", "bundle://../post.sh"}) {
      state["hooks"]["post_deploy_script"] = path;
      ExpectInvalid(state, "non-plane-hook");
    }
  }
  json llama_state{{"version", 2},
           {"plane_name", "llama-plane"},
           {"plane_mode", "llm"},
           {"model",
            {{"source", {{"type", "local"}, {"path", "/models/qwen"}}},
             {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
             {"served_model_name", "qwen"}}},
           {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
           {"infer", {{"replicas", 1}}},
           {"app", {{"enabled", false}}}};
  RenderValid(llama_state, "llama-backend-empty");
  for (const auto* legacy_backend : {"llama_rpc", "local"}) {
    auto legacy = llama_state;
    legacy["runtime"]["distributed_backend"] = legacy_backend;
    const auto state = RenderValid(legacy, "llama-legacy-backend");
    Expect(state.inference.distributed_backend.empty(),
           "a legacy llama.cpp backend value should have no effect");
    Expect(!naim::DesiredStateV2Projector::Project(state)["runtime"].contains(
               "distributed_backend"),
           "a legacy llama.cpp backend value should not be projected");
  }
  {
    auto unknown_backend = llama_state;
    unknown_backend["runtime"]["distributed_backend"] = "ray";
    ExpectInvalid(unknown_backend, "llama-ray-backend");
  }
  {
    auto scoped = RenderValid(llama_state, "user-kv-plan");
    scoped.protected_plane = true;
    scoped.inference.enable_prefix_caching = true;
    Expect(naim::SetPlaneRuntimeToken(&scoped, "fixture-token"), "prepare scoped assignment");
    const auto rendered = json::parse(naim::RenderInferRuntimeConfigJson(scoped));
    Expect(rendered.at("plane").at("protected") == true, "render protected runtime");
    bool checked = false;
    for (const auto& plan : naim::BuildNodeComposePlans(scoped, {})) {
      for (const auto& service : plan.services) {
        const auto& env = service.environment;
        if (service.inference_component == naim::InferenceComponent::Model) {
          Expect(env.at("NAIM_INFER_KV_KEY").size() == 64 &&
                     !env.contains("NAIM_PLANE_RUNTIME_TOKEN"),
                 "only the derived verification key reaches the model proxy");
          checked = true;
        } else {
          Expect(!env.contains("NAIM_INFER_KV_KEY"), "no key on unrelated services");
        }
      }
    }
    Expect(checked, "missing Infer service");
  }
  {
    const json mtp{{"method", "mtp"}, {"num_speculative_tokens", 2}};
    auto llama_mtp = llama_state;
    llama_mtp["runtime"]["speculative_config"] = mtp;
    const auto state = RenderValid(llama_mtp, "llama-mtp");
    Expect(naim::DesiredStateV2Projector::Project(state)["runtime"]["speculative_config"] == mtp,
           "llama.cpp MTP config was not projected");
    llama_mtp["runtime"]["speculative_config"]["method"] = "eagle";
    ExpectInvalid(llama_mtp, "llama-non-mtp-speculative");
    for (const json& tokens : {json(true), json(1.5)}) {
      llama_mtp["runtime"]["speculative_config"] = mtp;
      llama_mtp["runtime"]["speculative_config"]["num_speculative_tokens"] = tokens;
      ExpectInvalid(llama_mtp, "speculative-tokens-" + tokens.dump());
    }
  }
  {
    auto llama_dflash = llama_state;
    const json dflash_config{{"method", "dflash2"},
                            {"num_speculative_tokens", 7},
                            {"draft_file", "DBlaze-Qwen4.BF16.gguf"}};
    llama_dflash["runtime"]["speculative_config"] = dflash_config;
    const auto state = RenderValid(llama_dflash, "llama-dflash2");
    Expect(naim::DesiredStateV2Projector::Project(state)["runtime"]["speculative_config"] ==
               dflash_config,
           "llama.cpp DFlash2 config was not projected");
    for (const json& tokens : {json(0), json(8), json(true), json(1.5)}) {
      auto invalid = llama_dflash;
      invalid["runtime"]["speculative_config"]["num_speculative_tokens"] = tokens;
      ExpectInvalid(invalid, "llama-dflash2-tokens-" + tokens.dump());
    }
    for (const auto* file : {"/naim/shared/drafts/model.gguf", "../model.gguf",
                             "nested/model.gguf", "nested\\model.gguf", ".model.gguf",
                             "model.GGUF", "my model.gguf", "model.gguf\n"}) {
      auto invalid = llama_dflash;
      invalid["runtime"]["speculative_config"]["draft_file"] = file;
      ExpectInvalid(invalid, "llama-dflash2-invalid-draft-file");
    }
    auto missing_file = llama_dflash;
    missing_file["runtime"]["speculative_config"].erase("draft_file");
    ExpectInvalid(missing_file, "llama-dflash2-no-draft-file");

    auto llama_auto = llama_dflash;
    llama_auto["runtime"]["workers"] = 2;
    llama_auto["infer"]["replicas"] = 2;
    auto& auto_config = llama_auto["runtime"]["speculative_config"];
    auto_config["method"] = "auto";
    auto_config["replica_profiles"] = json::array({"gb10", "generic"});
    const auto rendered = RenderValid(llama_auto, "llama-auto-draft");
    std::vector<std::string> methods;
    for (const auto& instance : rendered.instances) {
      if (instance.role != naim::InstanceRole::Infer) continue;
      const auto local = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(rendered, instance.name));
      const auto& spec = local.at("inference").at("speculative_config");
      methods.push_back(spec.at("method").get<std::string>());
      if (methods.back() == "mtp") Expect(spec.at("num_speculative_tokens") == 2, "MTP depth");
      if (methods.back() == "dflash2") Expect(spec == dflash_config, "DFlash2 settings");
    }
    Expect(methods == std::vector<std::string>({"auto", "dflash2", "mtp"}), "draft roles");
    auto config = auto_config;
    const std::vector<std::string> urls{"a", "b"};
    auto route = [&](const std::string& body) {
      return naim::runtime::DraftCandidates(config, urls, urls, body).at(0);
    };
    Expect(route(R"({"prompt":"Python function"})") == "a", "GB10 code");
    Expect(route(R"({"prompt":"JSON","max_tokens":192})") == "b", "short JSON");
    Expect(route(R"({"prompt":"JSON","max_completion_tokens":193})") == "a", "long JSON");
    Expect(route(R"({"prompt":"hello"})") == "b", "unknown task");
    config["replica_profiles"] = json::array({"strix_halo", "strix_halo"});
    Expect(route(R"({"prompt":"Python function"})") == "b", "Halo code");
    Expect(route(R"({"metadata":{"naim_task":"prose"}})") == "a", "Halo prose");
    Expect(route(R"({"response_format":{"type":"json_schema"}})") == "a", "Halo JSON");
    config["replica_profiles"] = json::array({"generic", "rtx_pro_6000"});
    Expect(route(R"({"messages":[{"role":"user","content":"C++"}]})") == "b", "RTX code");
    Expect(route("invalid") == "a", "bad payload");
    Expect(naim::runtime::DraftCandidates(config, urls, {}, "{}").empty(), "unhealthy pool");
    for (const auto& profiles : {json::array({"gb10"}), json::array({"gb10", "generic", "generic"}),
                                 json::array({"gpu", "generic"}), json::array({"generic", "generic"}),
                                 json::array({true, "gb10"}), json("gb10")}) {
      auto invalid = llama_auto;
      invalid["runtime"]["speculative_config"]["replica_profiles"] = profiles;
      ExpectInvalid(invalid, "llama-auto-invalid-replica-profiles-" + profiles.dump());
    }
    auto muse = llama_auto;
    auto& muse_config = muse["runtime"]["speculative_config"];
    muse_config["draft_family"] = "muse-glimmer";
    muse_config["num_speculative_tokens"] = 15;
    const auto muse_plane = RenderValid(muse, "muse-auto");
    methods.clear();
    for (const auto& instance : muse_plane.instances) {
      if (instance.role != naim::InstanceRole::Infer) continue;
      const auto local = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(muse_plane, instance.name));
      const auto& spec = local.at("inference").at("speculative_config");
      methods.push_back(spec.value("method", "plain"));
      if (!spec.empty()) {
        Expect(spec.at("draft_family") == "muse-glimmer", "Muse family");
        Expect(spec.at("num_speculative_tokens") == 15, "Muse depth");
      }
    }
    Expect(methods == std::vector<std::string>({"auto", "dflash2", "plain"}), "Muse roles");
    config = muse_config;
    Expect(route(R"({"prompt":"hello","max_tokens":32})") == "a", "Muse short reply");
    Expect(naim::runtime::DraftCandidates(config, urls, {"b"}, "{}") ==
               std::vector<std::string>{"b"}, "Muse plain fallback");
    muse_config["num_speculative_tokens"] = 16;
    ExpectInvalid(muse, "muse-block-limit");
    muse_config["num_speculative_tokens"] = 2;
    muse_config["draft_family"] = "unknown";
    ExpectInvalid(muse, "unknown-draft-family");
    muse_config["draft_family"] = "muse-glimmer";
    muse_config["method"] = "mtp";
    muse_config.erase("replica_profiles");
    muse_config.erase("draft_file");
    ExpectInvalid(muse, "muse-no-mtp");

    auto missing_profiles = llama_auto;
    missing_profiles["runtime"]["speculative_config"].erase("replica_profiles");
    ExpectInvalid(missing_profiles, "llama-auto-no-replica-profiles");
    auto single_replica = llama_auto;
    single_replica["infer"]["replicas"] = 1;
    ExpectInvalid(single_replica, "llama-auto-one-replica");
    auto custom_upstreams = llama_auto;
    custom_upstreams["infer"]["env"]["NAIM_REPLICA_UPSTREAMS"] = "http://127.0.0.1:8080";
    ExpectInvalid(custom_upstreams, "llama-auto-custom-upstreams");
  }
  {
    // The names go to Docker, so they have only letters, digits and hyphens.
    auto many = llama_state;
    many["runtime"]["workers"] = 60;
    many["infer"]["replicas"] = 60;
    std::set<std::string> names;
    for (const auto& instance : RenderValid(many, "sixty-replicas").instances) {
      Expect(instance.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") ==
                 std::string::npos,
             "not a valid instance name: " + json(instance.name).dump(
                 -1, ' ', true, json::error_handler_t::replace));
      Expect(names.insert(instance.name).second, "two instances have the name " + instance.name);
    }
    for (const auto* role : {"worker", "infer"}) {
      for (const auto* suffix : {"-a", "-z", "-aa", "-az", "-ba", "-bh"}) {
        Expect(names.contains(std::string(role) + "-llama-plane" + suffix),
               std::string("no ") + role + " with the suffix " + suffix);
      }
    }
  }
  {
    // Two tensor-parallel workers on two GPUs of the execution node.
    json gpus{{"version", 2},
              {"plane_name", "gpu-devices"},
              {"plane_mode", "llm"},
              {"placement", {{"execution_node", "buildhost"}}},
              {"model",
               {{"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                {"served_model_name", "qwen"}}},
              {"runtime",
               {{"engine", "vllm"}, {"workers", 2}, {"tensor_parallel_size", 2},
                {"distributed_backend", "mp"}}},
              {"worker", {{"gpu_devices", {"2", "3"}}}},
              {"app", {{"enabled", false}}}};
    const auto state = RenderValid(gpus, "worker-gpu-devices");
    std::vector<std::string> devices;
    for (const auto& instance : state.instances) {
      if (instance.role == naim::InstanceRole::Worker) {
        Expect(instance.node_name == "buildhost", "a worker left the execution node");
        devices.push_back(instance.gpu_device.value_or(""));
      }
    }
    Expect(devices == std::vector<std::string>{"2", "3"},
           "workers did not get their GPUs from worker.gpu_devices");
    Expect(naim::DesiredStateV2Projector::Project(state)["worker"]["gpu_devices"] ==
               json::array({"2", "3"}),
           "worker.gpu_devices was not projected");
    auto short_list = gpus;
    short_list["worker"]["gpu_devices"] = json::array({"2"});
    ExpectInvalid(short_list, "worker-gpu-devices-count");
    auto vllm_two_nodes = gpus;
    vllm_two_nodes["placement"]["worker_nodes"] = json::array({"buildhost", "hpc2"});
    ExpectInvalid(vllm_two_nodes, "vllm-workers-on-two-nodes");
    auto vllm_one_node = gpus;
    vllm_one_node["placement"]["worker_nodes"] = json::array({"buildhost", "buildhost"});
    RenderValid(vllm_one_node, "vllm-workers-on-the-infer-node");
    auto empty_item = gpus;
    empty_item["worker"]["gpu_devices"] = json::array({"2", ""});
    ExpectInvalid(empty_item, "worker-gpu-devices-empty");
    auto with_single = gpus;
    with_single["worker"]["gpu_device"] = "2";
    ExpectInvalid(with_single, "worker-gpu-devices-with-gpu-device");
  }
  {
    const json dispatch{{"mode", "interactive_priority"}, {"active_generations", 4}};
    auto dispatched = llama_state;
    dispatched["runtime"]["max_num_seqs"] = 4;
    dispatched["interaction"]["dispatch"] = dispatch;
    const auto state = RenderValid(dispatched, "interaction-dispatch");
    Expect(state.interaction.has_value() && state.interaction->dispatch.has_value() &&
               state.interaction->dispatch->active_generations == 4 &&
               state.interaction->dispatch->mode == "interactive_priority",
           "interaction.dispatch was not rendered");
    Expect(naim::DesiredStateV2Projector::Project(state)["interaction"]["dispatch"] == dispatch,
           "interaction.dispatch was not projected");
    auto default_generations = dispatched;
    default_generations["interaction"]["dispatch"].erase("active_generations");
    Expect(RenderValid(default_generations, "dispatch-default-generations")
                   .interaction->dispatch->active_generations == 1,
           "interaction.dispatch without active_generations must use 1");
    auto invalid = dispatched;
    invalid["interaction"]["dispatch"]["active_generations"] = 5;
    ExpectInvalid(invalid, "dispatch-more-than-model-slots");
    invalid = dispatched;
    invalid["interaction"]["dispatch"]["active_generations"] = 0;
    ExpectInvalid(invalid, "dispatch-zero-generations");
    invalid = dispatched;
    invalid["interaction"]["dispatch"]["mode"] = "guess";
    ExpectInvalid(invalid, "dispatch-unknown-mode");
    invalid = dispatched;
    invalid["interaction"]["dispatch"]["extra"] = true;
    ExpectInvalid(invalid, "dispatch-unknown-field");
    invalid = dispatched;
    invalid["interaction"]["profiles"] = {{"assistant", {{"dispatch", dispatch}}}};
    ExpectInvalid(invalid, "dispatch-in-profile");
  }
  {
    const json office{
        {"enabled", true},
        {"orchestrator", {{"prompt", "Speak for the house."}}},
        {"limits", {{"max_agents", 6}, {"max_active_workers", 4}}},
        {"tools",
         {{"device_action", {{"effect", "external"}, {"description", "Switch a device."}}},
          {"file_delete",
           {{"effect", "dangerous"}, {"description", "Delete a file."}, {"risk", "normal"}}},
          {"web_search", {{"effect", "read"}}}}},
        {"policies",
         {{"external",
           {{"allow", json::array({{{"tool", "device_action"},
                                    {"arguments", {{"device", {"kitchen_light"}}}}}})}}},
          {"dangerous",
           {{"allow", json::array({{{"tool", "file_delete"},
                                    {"arguments", {{"path", {"/tmp/cache"}}}}}})}}}}},
        {"roles", json::array({{{"name", "operator"},
                                {"prompt", "You run device actions."},
                                {"tools", {"device_action"}},
                                {"priority", 0},
                                {"agents", 1}}})},
        {"rooms", json::array({{{"name", "Hands"}, {"tools", {"device_action"}}}})},
        {"agents", json::array({{{"text", "Mia: cheerful, short sentences, likes cats."}},
                                {{"role", "operator"}, {"text", "Strict: lists and checks."}}})}};
    auto with_office = llama_state;
    with_office["office"] = office;
    const auto state = RenderValid(with_office, "office");
    const auto found = std::find_if(state.instances.begin(), state.instances.end(),
                                    [](const naim::InstanceSpec& instance) {
                                      return instance.role == naim::InstanceRole::Office;
                                    });
    Expect(found != state.instances.end() && found->name == "office-llama-plane" &&
               found->command == "/runtime/bin/naim-officed" &&
               found->image == "naim/skills-runtime:dev" &&
               found->depends_on == std::vector<std::string>{"interaction-llama-plane"} &&
               found->environment.at("NAIM_OFFICE_MODULES") == "infer,interaction" &&
               found->published_ports.size() == 1 &&
               found->published_ports.front().container_port == 18160,
           "the office instance was not rendered");
    const auto config = json::parse(found->environment.at("NAIM_OFFICE_CONFIG_JSON"));
    Expect(!config.contains("enabled") && config.at("roles") == office.at("roles") &&
               config.at("policies") == office.at("policies"),
           "the office service did not get the office settings");
    Expect(std::any_of(state.disks.begin(), state.disks.end(),
                       [](const naim::DiskSpec& disk) {
                         return disk.kind == naim::DiskKind::OfficePrivate &&
                                disk.owner_name == "office-llama-plane";
                       }),
           "the office private disk was not rendered");
    Expect(naim::UsesPlaneRuntimeToken(naim::InstanceRole::Office),
           "the office must get the plane runtime token");
    Expect(naim::DesiredStateV2Projector::Project(state)["office"] == office,
           "the office section was not projected");
    const auto round_trip =
        naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(state));
    Expect(json::parse(round_trip.office_json) == office &&
               std::any_of(round_trip.instances.begin(), round_trip.instances.end(),
                           [](const naim::InstanceSpec& instance) {
                             return instance.role == naim::InstanceRole::Office;
                           }),
           "the office did not survive the state JSON round trip");
    const auto plans = naim::BuildNodeComposePlans(state, {});
    Expect(std::any_of(plans.front().services.begin(), plans.front().services.end(),
                       [](const auto& service) { return service.name == "office-llama-plane"; }),
           "the office service was not planned");

    auto disabled = with_office;
    disabled["office"]["enabled"] = false;
    const auto disabled_state = RenderValid(disabled, "office-disabled");
    Expect(std::none_of(disabled_state.instances.begin(), disabled_state.instances.end(),
                        [](const naim::InstanceSpec& instance) {
                          return instance.role == naim::InstanceRole::Office;
                        }) &&
               naim::DesiredStateV2Projector::Project(disabled_state)["office"]["enabled"] ==
                   false,
           "a disabled office must keep its settings and have no service");

    const auto expect_invalid_office = [&](const char* name, auto change) {
      auto invalid = with_office;
      change(invalid["office"]);
      ExpectInvalid(invalid, name);
    };
    expect_invalid_office("office-unknown-field", [](json& o) { o["extra"] = 1; });
    expect_invalid_office("office-limit-range", [](json& o) { o["limits"]["max_agents"] = 0; });
    expect_invalid_office("office-goal-age-negative",
                          [](json& o) { o["limits"]["goal_max_age_seconds"] = -1; });
    expect_invalid_office("office-workers-over-agents",
                          [](json& o) { o["limits"]["max_active_workers"] = 7; });
    expect_invalid_office("office-unknown-limit", [](json& o) { o["limits"]["speed"] = 1; });
    expect_invalid_office("office-unknown-effect",
                          [](json& o) { o["tools"]["web_search"]["effect"] = "maybe"; });
    expect_invalid_office("office-role-unknown-tool",
                          [](json& o) { o["roles"][0]["tools"] = {"missing_tool"}; });
    expect_invalid_office("office-role-name", [](json& o) { o["roles"][0]["name"] = "Bad Name"; });
    expect_invalid_office("office-role-priority-range",
                          [](json& o) { o["roles"][0]["priority"] = 101; });
    expect_invalid_office("office-role-priority-negative",
                          [](json& o) { o["roles"][0]["priority"] = -1; });
    expect_invalid_office("office-role-priority-text",
                          [](json& o) { o["roles"][0]["priority"] = "1"; });
    expect_invalid_office("office-role-agents-zero",
                          [](json& o) { o["roles"][0]["agents"] = 0; });
    expect_invalid_office("office-role-agents-text",
                          [](json& o) { o["roles"][0]["agents"] = "2"; });
    expect_invalid_office("office-role-agents-over-max-agents", [](json& o) {
      o["limits"]["max_agents"] = 2;
      o["limits"]["max_active_workers"] = 2;
      o["roles"][0]["agents"] = 3;
    });
    expect_invalid_office("office-room-unknown-tool",
                          [](json& o) { o["rooms"][0]["tools"] = {"nothing"}; });
    expect_invalid_office("office-policy-not-external", [](json& o) {
      o["policies"]["external"]["allow"][0]["tool"] = "web_search";
    });
    expect_invalid_office("office-policy-arguments", [](json& o) {
      o["policies"]["external"]["allow"][0]["arguments"]["device"] = json::array();
    });
    expect_invalid_office("office-tool-risk",
                          [](json& o) { o["tools"]["file_delete"]["risk"] = "low"; });
    expect_invalid_office("office-dangerous-policy-not-dangerous", [](json& o) {
      o["policies"]["dangerous"]["allow"][0]["tool"] = "device_action";
    });
    expect_invalid_office("office-dangerous-policy-arguments", [](json& o) {
      o["policies"]["dangerous"]["allow"][0]["arguments"]["path"] = json::array({1});
    });
    expect_invalid_office("office-unknown-policy",
                          [](json& o) { o["policies"]["internal"] = json::object(); });
    expect_invalid_office("office-agent-empty-text",
                          [](json& o) { o["agents"][0]["text"] = ""; });
    expect_invalid_office("office-agent-long-text",
                          [](json& o) { o["agents"][0]["text"] = std::string(2001, 'a'); });
    expect_invalid_office("office-agent-unknown-field",
                          [](json& o) { o["agents"][0]["look"] = "red"; });
    expect_invalid_office("office-agent-role-without-agents",
                          [](json& o) { o["roles"][0].erase("agents"); });
    expect_invalid_office("office-agent-unknown-role",
                          [](json& o) { o["agents"][1]["role"] = "nobody"; });
    expect_invalid_office("office-agent-role-over-agents", [](json& o) {
      o["agents"].push_back({{"role", "operator"}, {"text", "Second operator."}});
    });
    expect_invalid_office("office-agents-over-max-agents", [](json& o) {
      o["limits"]["max_agents"] = 2;
      o["limits"]["max_active_workers"] = 2;
      o["agents"].push_back({{"text", "Third agent."}});
    });
    expect_invalid_office("office-role-universal-reserved",
                          [](json& o) { o["roles"][0]["name"] = "universal"; });
    expect_invalid_office("office-agents-not-array",
                          [](json& o) { o["agents"] = "ten agents"; });
    // The office reflection: its settings and the reserved names.
    auto reflection = with_office;
    reflection["office"]["reflection"] = {
        {"enabled", true}, {"knowledge_interval_seconds", 0}, {"skills_interval_seconds", 3600}};
    RenderValid(reflection, "office-reflection");
    expect_invalid_office("office-reflection-unknown-field",
                          [](json& o) { o["reflection"]["speed"] = 1; });
    expect_invalid_office("office-reflection-enabled-text",
                          [](json& o) { o["reflection"]["enabled"] = "yes"; });
    expect_invalid_office("office-reflection-interval-short",
                          [](json& o) { o["reflection"]["skills_interval_seconds"] = 60; });
    expect_invalid_office("office-reflection-interval-long", [](json& o) {
      o["reflection"]["knowledge_interval_seconds"] = 2592001;
    });
    expect_invalid_office("office-reflection-tool-prefix", [](json& o) {
      o["tools"]["naim_knowledge_scan"] = {{"effect", "read"}, {"description", "x"}};
    });
    expect_invalid_office("office-reflection-role-reserved",
                          [](json& o) { o["roles"][0]["name"] = "knowledge-curator"; });
    auto compute = with_office;
    compute["plane_mode"] = "compute";
    compute.erase("model");
    ExpectInvalid(compute, "office-on-compute-plane");
  }
  {
    auto vulkan = llama_state;
    vulkan["runtime"]["gpu_backend"] = "vulkan";
    const auto state = RenderValid(vulkan, "local-vulkan-backend");
    Expect(state.inference.gpu_backend == "vulkan",
           "Vulkan backend was not rendered");
    Expect(json::parse(naim::RenderInferRuntimeConfigJson(
               state))["inference"]["gpu_backend"] == "vulkan",
           "Vulkan backend was lost in the inference runtime config");
    auto assigned = state;
    for (auto& instance : assigned.instances) {
      if (instance.role == naim::InstanceRole::Worker ||
          instance.role == naim::InstanceRole::Infer)
        instance.gpu_device = "/dev/dri/renderD130";
    }
    for (const auto& plan : naim::BuildNodeComposePlans(assigned, {})) {
      for (const auto&service : plan.services) {
        if (service.gpu_device !=
            std::optional<std::string>("/dev/dri/renderD130"))
          continue;
        Expect(service.gpu_backend == "vulkan" && !service.use_nvidia_runtime &&
                   !service.environment.contains("NVIDIA_VISIBLE_DEVICES") &&
                   !service.environment.contains("VK_DRIVER_FILES"),
               "Vulkan DRM assignment enabled the NVIDIA runtime");
      }
    }
    for (auto&instance : assigned.instances) {
      if (instance.role == naim::InstanceRole::Worker ||
          instance.role == naim::InstanceRole::Infer)
        instance.gpu_device = "0";
    }
    bool checked_nvidia = false;
    for (const auto&plan : naim::BuildNodeComposePlans(assigned, {})) {
      for (const auto&service : plan.services) {
        if (service.gpu_device != std::optional<std::string>("0"))
          continue;
        Expect(service.use_nvidia_runtime &&
                   service.environment.at("VK_DRIVER_FILES") ==
                       "/runtime/vulkan/nvidia-headless-icd.json" &&
                   service.environment.at("NVIDIA_DRIVER_CAPABILITIES") ==
                       "compute,utility,graphics",
               "Vulkan NVIDIA assignment lost its headless driver settings");
        checked_nvidia = true;
      }
    }
    Expect(checked_nvidia, "No NVIDIA Vulkan service was checked");
    Expect(naim::DesiredStateV2Projector::Project(
               state)["runtime"]["gpu_backend"] == "vulkan",
           "Vulkan backend was not projected");
    const auto restored = naim::DeserializeDesiredStateJson(
        naim::SerializeDesiredStateJson(state));
    Expect(restored.inference.gpu_backend == "vulkan",
           "Vulkan backend was lost in stored state");
    vulkan["runtime"]["gpu_backend"] = "unknown";
    ExpectInvalid(vulkan, "unsupported-gpu-backend");
    vulkan["runtime"]["gpu_backend"] = "vulkan";
    vulkan["features"]["turboquant"]["enabled"] = true;
    ExpectInvalid(vulkan, "vulkan-turboquant-unavailable");
    vulkan.erase("features");
    vulkan["runtime"]["engine"] = "vllm";
    ExpectInvalid(vulkan, "vulkan-vllm-backend");
  }
  llama_state["infer"]["replicas"] = 2;
  ExpectInvalid(llama_state, "llama-workers-not-divisible-by-replicas");
    {
      const json topology_state{
          {"version", 2},
          {"plane_name", "v2-repository-round-trip"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/a1"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/a1"}}},
               {"served_model_name", "a1"},
           }},
          {"runtime",
           {{"engine", "vllm"},
            {"distributed_backend", "mp"},
            {"workers", 2},
            {"tensor_parallel_size", 2}}},
          {"placement", {{"execution_node", "buildhost"}}},
          {"worker", {{"gpu_devices", json::array({"2", "3"})}}},
          {"app", {{"enabled", true}, {"image", "example/app:dev"},
                   {"memory_limit_mb", 65536}, {"memory_swap_limit_mb", 69632}}},
      };
      auto state = RenderValid(topology_state, "v2-repository-round-trip");
      const auto db_path =
          std::filesystem::temp_directory_path() /
          ("naim-v2-repository-round-trip-" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
           ".sqlite");
      {
        naim::ControllerStore store(db_path.string());
        store.Initialize();
        store.ReplaceDesiredState(state, 1);
        const auto loaded = store.LoadDesiredState("v2-repository-round-trip");
        Expect(loaded.has_value(), "v2 repository round-trip: state should load");
        const auto projected = json::parse(naim::SerializeDesiredStateV2Json(*loaded));
        naim::DesiredStateV2Validator::ValidateOrThrow(projected);
        Expect(projected.at("placement").at("execution_node") == "buildhost" &&
                   !projected.at("placement").contains("worker_nodes"),
               "v2 repository round-trip: the execution node should survive");
        Expect(projected.at("worker").at("gpu_devices") == json::array({"2", "3"}),
               "v2 repository round-trip: workers on one node should keep their GPUs");
        Expect(projected.at("app").at("memory_limit_mb") == 65536 &&
                   projected.at("app").at("memory_swap_limit_mb") == 69632,
               "v2 repository round-trip: app memory limits should survive SQLite storage");
      }
      std::filesystem::remove(db_path);
      std::cout << "ok: v2-repository-round-trip" << '\n';
    }

    {
      const json knowledge_enabled{
          {"version", 2},
          {"plane_name", "knowledge-enabled"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-knowledge"},
           }},
          {"knowledge",
           {
               {"enabled", true},
               {"service_id", "kv_default"},
               {"selection_mode", "latest"},
               {"selected_knowledge_ids", json::array({"knowledge.alpha"})},
               {"context_policy",
                {{"include_graph", true}, {"max_graph_depth", 1}, {"token_budget", 12000}}},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(knowledge_enabled, "knowledge-enabled");
      Expect(state.knowledge.has_value(), "knowledge-enabled: knowledge missing");
      Expect(
          state.knowledge->selected_knowledge_ids == std::vector<std::string>{"knowledge.alpha"},
          "knowledge-enabled: selected ids mismatch");
      std::cout << "ok: knowledge-enabled" << '\n';
    }

    {
      const json secured_connection_enabled{
          {"version", 2},
          {"plane_name", "secured-connection-enabled"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-secured"},
           }},
          {"features",
           {{"secured_connection",
             {{"enabled", true}, {"user_ids", json::array({"scu-alpha"})}}}}},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(secured_connection_enabled, "secured-connection-enabled");
      Expect(state.protected_plane, "secured-connection-enabled: should imply protected plane");
      Expect(
          state.secured_connection.has_value() &&
              state.secured_connection->user_ids == std::vector<std::string>{"scu-alpha"},
          "secured-connection-enabled: user ids mismatch");
      std::cout << "ok: secured-connection-enabled" << '\n';
    }

    {
      json invalid_secured_connection{
          {"version", 2},
          {"plane_name", "secured-connection-empty"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-secured"},
           }},
          {"features",
           {{"secured_connection", {{"enabled", true}, {"user_ids", json::array()}}}}},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      ExpectInvalid(invalid_secured_connection, "secured-connection-empty");
      invalid_secured_connection["features"]["secured_connection"]["user_ids"] =
          json::array({"scu-alpha", "scu-alpha"});
      ExpectInvalid(invalid_secured_connection, "secured-connection-duplicate-user");
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "knowledge-compute"},
              {"plane_mode", "compute"},
              {"knowledge", {{"enabled", true}, {"selected_knowledge_ids", json::array()}}},
              {"runtime", {{"engine", "custom"}, {"workers", 1}}},
              {"app", {{"enabled", false}}},
          },
          "knowledge-compute");
    }

    {
      const json turboquant_defaults{
          {"version", 2},
          {"plane_name", "turboquant-defaults"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-turboquant"},
           }},
          {"features", {{"turboquant", {{"enabled", true}}}}},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(turboquant_defaults, "turboquant-defaults");
      Expect(state.turboquant.has_value(), "turboquant-defaults: turboquant missing");
      Expect(state.turboquant->enabled, "turboquant-defaults: turboquant should be enabled");
      Expect(
          state.turboquant->cache_type_k == std::optional<std::string>("turbo4"),
          "turboquant-defaults: cache_type_k should default to turbo4");
      Expect(
          state.turboquant->cache_type_v == std::optional<std::string>("turbo4"),
          "turboquant-defaults: cache_type_v should default to turbo4");
      Expect(FindInstance(state, "infer-turboquant-defaults")
                     .environment.at("NAIM_LLAMA_RUNTIME_FLAVOR") == "turboquant",
             "turboquant-defaults: infer should use turboquant runtime flavor");
      Expect(FindInstance(state, "worker-turboquant-defaults")
                     .environment.at("NAIM_LLAMA_RUNTIME_FLAVOR") == "turboquant",
             "turboquant-defaults: worker should use turboquant runtime flavor");
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, "infer-turboquant-defaults"));
      Expect(runtime_config.at("inference").at("runtime_flavor").get<std::string>() ==
                 "turboquant",
             "turboquant-defaults: infer runtime config should use turboquant flavor");
      std::cout << "ok: turboquant-defaults" << '\n';
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "turboquant-invalid-enum"},
              {"plane_mode", "llm"},
              {"model",
               {
                   {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                   {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                   {"served_model_name", "qwen-invalid"},
               }},
              {"features",
               {{"turboquant",
                 {{"enabled", true}, {"cache_type_k", "broken3"}, {"cache_type_v", "f16"}}}}},
              {"runtime",
               {{"engine", "llama.cpp"},
                {"workers", 1}}},
              {"infer", {{"replicas", 1}}},
              {"app", {{"enabled", false}}},
          },
          "turboquant-invalid-enum");
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "turboquant-compute"},
              {"plane_mode", "compute"},
              {"features", {{"turboquant", {{"enabled", true}}}}},
              {"runtime", {{"engine", "custom"}, {"workers", 1}}},
              {"app", {{"enabled", false}}},
          },
          "turboquant-compute");
    }

    {
      const json vllm_turboquant{
          {"version", 2},
          {"plane_name", "vllm-turboquant"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "huggingface"}, {"ref", "Qwen/Qwen3.6-35B-A3B"}}},
               {"served_model_name", "qwen-vllm"},
           }},
          {"features", {{"turboquant", {{"enabled", true}}}}},
          {"runtime",
           {{"engine", "vllm"},
            {"distributed_backend", "mp"},
            {"workers", 2},
            {"tensor_parallel_size", 2},
            {"enable_expert_parallel", true},
            {"moe_backend", "triton"},
            {"attention_backend", "auto"},
            {"gdn_prefill_backend", "triton"},
            {"flashinfer_sampler", "disabled"},
            {"flashinfer_autotune", false},
            {"quantization", "fp8"},
            {"quantization_config", "/naim/shared/control/vllm/fp8-config.json"},
            {"calculate_kv_scales", true},
            {"enable_prefix_caching", false},
            {"speculative_config", {{"method", "mtp"}, {"num_speculative_tokens", 1}}},
            {"compilation_config", {{"mode", 0}, {"cudagraph_mode", "FULL_DECODE_ONLY"}}},
            {"tokenizer_mode", "inkling"},
            {"reasoning_parser", "qwen3"},
            {"tool_call_parser", "qwen3_coder"},
            {"enable_auto_tool_choice", true},
            {"language_model_only", true},
            {"vllm_fp8_scale_artifact", "/naim/shared/control/vllm/fp8-scales"},
            {"vllm_fp8_scale_policy", "required"},
            {"vllm_tuned_config_folder", "/naim/shared/control/vllm-tuned-configs"},
            {"max_model_len", 8192},
            {"max_num_batched_tokens", 4096},
            {"kv_cache_memory_bytes", 6442450944LL}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(vllm_turboquant, "vllm-turboquant");
      Expect(state.inference.runtime_engine == "vllm",
             "vllm-turboquant: runtime engine should be vllm");
      Expect(state.inference.distributed_backend == "mp",
             "vllm-turboquant: distributed backend should be mp");
      Expect(state.inference.enable_expert_parallel,
             "vllm-turboquant: renderer should keep expert parallel");
      Expect(state.inference.kv_cache_dtype == "turboquant_k8v4",
             "vllm-turboquant: TurboQuant should select vLLM TurboQuant KV cache");
      Expect(!state.inference.calculate_kv_scales,
             "vllm-turboquant: TurboQuant should disable FP8 KV scale calculation");
      Expect(!state.inference.enable_prefix_caching,
             "vllm-turboquant: renderer should preserve disabled prefix caching");
      Expect(state.inference.tokenizer_mode == "inkling",
             "vllm-turboquant: renderer should keep the tokenizer mode");
      for (const json& value : {json(""), json("Inkling"), json("a b"), json(true)}) {
        auto invalid_tokenizer_mode = vllm_turboquant;
        invalid_tokenizer_mode["runtime"]["tokenizer_mode"] = value;
        ExpectInvalid(invalid_tokenizer_mode, "vllm-tokenizer-mode-invalid");
      }
      auto invalid_expert_parallel = vllm_turboquant;
      invalid_expert_parallel["runtime"]["enable_expert_parallel"] = "true";
      ExpectInvalid(invalid_expert_parallel, "vllm-expert-parallel-string");
      auto invalid_compilation = vllm_turboquant;
      invalid_compilation["runtime"]["compilation_config"] = "mode=0";
      ExpectInvalid(invalid_compilation, "vllm-compilation-config-string");
      invalid_compilation = vllm_turboquant;
      invalid_compilation["runtime"]["enforce_eager"] = true;
      ExpectInvalid(invalid_compilation, "vllm-compilation-config-with-eager");
      Expect(state.inference.max_num_batched_tokens == 4096,
             "vllm-turboquant: renderer should preserve batched token limit");
      Expect(state.inference.vllm_fp8_scale_artifact.empty(),
             "vllm-turboquant: TurboQuant should clear FP8 scale artifact");
      Expect(state.inference.vllm_fp8_scale_policy == "disabled",
             "vllm-turboquant: TurboQuant should disable FP8 scale policy");
      Expect(FindInstance(state, "infer-vllm-turboquant").image == "naim/vllm-runtime:dev",
             "vllm-turboquant: infer should use vllm runtime image");
      Expect(FindInstance(state, "infer-vllm-turboquant")
                     .environment.at("NAIM_INFER_RUNTIME_BACKEND") == "vllm",
             "vllm-turboquant: infer should use vllm backend");
      Expect(FindInstance(state, "infer-vllm-turboquant")
                     .environment.at("NAIM_LLAMA_RUNTIME_FLAVOR") == "default",
             "vllm-turboquant: infer should not use llama.cpp turboquant flavor");
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, "infer-vllm-turboquant"));
      Expect(runtime_config.at("inference").at("runtime_engine").get<std::string>() == "vllm",
             "vllm-turboquant: runtime config should keep engine");
      Expect(runtime_config.at("inference").at("enable_expert_parallel").get<bool>(),
             "vllm-turboquant: runtime config should keep expert parallel");
      Expect(runtime_config.at("inference").at("runtime_flavor").get<std::string>() == "default",
             "vllm-turboquant: runtime config should keep default llama flavor");
      Expect(runtime_config.at("inference").at("kv_cache_dtype").get<std::string>() ==
                 "turboquant_k8v4",
             "vllm-turboquant: runtime config should keep vLLM TurboQuant KV cache dtype");
      Expect(runtime_config.at("inference").at("kv_cache_memory_bytes").get<long long>() ==
                 6442450944LL,
             "vllm-turboquant: runtime config should keep explicit KV cache memory cap");
      Expect(runtime_config.at("inference").at("max_num_batched_tokens").get<int>() == 4096,
             "vllm-turboquant: runtime config should keep batched token limit");
      Expect(runtime_config.at("inference").at("quantization").get<std::string>() == "fp8",
             "vllm-turboquant: runtime config should keep fp8 weight quantization");
      Expect(runtime_config.at("inference").at("quantization_config").get<std::string>() ==
                 "/naim/shared/control/vllm/fp8-config.json",
             "vllm-turboquant: runtime config should keep quantization config");
      Expect(runtime_config.at("inference").at("speculative_config") ==
                 json{{"method", "mtp"}, {"num_speculative_tokens", 1}},
             "vllm-turboquant: runtime config should keep speculative decoding config");
      Expect(runtime_config.at("inference").at("compilation_config") ==
                 json{{"mode", 0}, {"cudagraph_mode", "FULL_DECODE_ONLY"}},
             "vllm-turboquant: runtime config should keep compilation config");
      Expect(naim::DesiredStateV2Projector::Project(state)
                     .at("runtime").at("compilation_config") ==
                 json{{"mode", 0}, {"cudagraph_mode", "FULL_DECODE_ONLY"}},
             "vllm-turboquant: projection should keep compilation config");
      Expect(!runtime_config.at("inference").at("calculate_kv_scales").get<bool>(),
             "vllm-turboquant: runtime config should disable calculate_kv_scales");
      Expect(!runtime_config.at("inference").at("enable_prefix_caching").get<bool>(),
             "vllm-turboquant: runtime config should disable prefix caching");
      Expect(runtime_config.at("inference").at("tokenizer_mode").get<std::string>() == "inkling",
             "vllm-turboquant: runtime config should keep the tokenizer mode");
      Expect(naim::DesiredStateV2Projector::Project(state)
                     .at("runtime").at("tokenizer_mode") == "inkling",
             "vllm-turboquant: projection should keep the tokenizer mode");
      Expect(runtime_config.at("inference").at("reasoning_parser").get<std::string>() == "qwen3",
             "vllm-turboquant: runtime config should keep reasoning parser");
      Expect(runtime_config.at("inference").at("tool_call_parser").get<std::string>() == "qwen3_coder",
             "vllm-turboquant: runtime config should keep tool call parser");
      Expect(runtime_config.at("inference").at("enable_auto_tool_choice").get<bool>(),
             "vllm-turboquant: runtime config should keep auto tool choice");
      Expect(runtime_config.at("inference").at("language_model_only").get<bool>(),
             "vllm-turboquant: runtime config should keep language-model-only");
      Expect(runtime_config.at("inference").at("vllm_fp8_scale_artifact").get<std::string>().empty(),
             "vllm-turboquant: runtime config should clear FP8 scale artifact path");
      Expect(runtime_config.at("inference").at("vllm_fp8_scale_policy").get<std::string>() ==
                 "disabled",
             "vllm-turboquant: runtime config should disable FP8 scale policy");
      Expect(runtime_config.at("inference").at("vllm_tuned_config_folder").get<std::string>() ==
                 "/naim/shared/control/vllm-tuned-configs",
             "vllm-turboquant: runtime config should keep tuned config folder");
      Expect(runtime_config.at("inference").at("moe_backend").get<std::string>() == "triton",
             "vllm-turboquant: runtime config should keep MoE backend");
      Expect(runtime_config.at("inference").at("attention_backend").get<std::string>() ==
                 "auto",
             "vllm-turboquant: runtime config should keep auto attention backend");
      Expect(runtime_config.at("inference").at("gdn_prefill_backend").get<std::string>() ==
                 "triton",
             "vllm-turboquant: runtime config should keep GDN prefill backend");
      Expect(runtime_config.at("inference").at("flashinfer_sampler").get<std::string>() ==
                 "disabled",
             "vllm-turboquant: runtime config should keep FlashInfer sampler mode");
      Expect(!runtime_config.at("inference").at("flashinfer_autotune").get<bool>(),
             "vllm-turboquant: runtime config should keep FlashInfer autotune mode");
      std::cout << "ok: vllm-turboquant" << '\n';
    }

    {
      const json vllm_turboquant_explicit{
          {"version", 2},
          {"plane_name", "vllm-turboquant-explicit"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "huggingface"}, {"ref", "Qwen/Qwen3.6-35B-A3B"}}},
               {"served_model_name", "qwen-vllm"},
           }},
          {"features", {{"turboquant", {{"enabled", true}}}}},
          {"runtime",
           {{"engine", "vllm"},
            {"distributed_backend", "mp"},
            {"workers", 1},
            {"kv_cache_dtype", "turboquant_4bit_nc"},
            {"max_model_len", 8192}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(vllm_turboquant_explicit, "vllm-turboquant-explicit");
      Expect(state.inference.kv_cache_dtype == "turboquant_4bit_nc",
             "vllm-turboquant-explicit: explicit vLLM TurboQuant preset should be kept");
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, "infer-vllm-turboquant-explicit"));
      Expect(runtime_config.at("inference").at("kv_cache_dtype").get<std::string>() ==
                 "turboquant_4bit_nc",
             "vllm-turboquant-explicit: runtime config should keep explicit preset");
      std::cout << "ok: vllm-turboquant-explicit" << '\n';
    }

    {
      json prefix_match{
          {"version", 2},
          {"plane_name", "vllm-prefix-match"},
          {"plane_mode", "llm"},
          {"model",
           {{"source", {{"type", "local"}, {"path", "/models/qwen"}}},
            {"materialization",
             {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
            {"served_model_name", "qwen-vllm"}}},
          {"runtime",
           {{"engine", "vllm"},
            {"distributed_backend", "mp"},
            {"workers", 1},
            {"enable_prefix_caching", true},
            {"prefix_match_unit", 16}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(prefix_match, "vllm-prefix-match");
      Expect(state.inference.prefix_match_unit == 16,
             "vllm-prefix-match: renderer should preserve the match unit");
      const auto runtime_config =
          json::parse(naim::RenderInferRuntimeConfigJsonForInstance(
              state, "infer-vllm-prefix-match"));
      Expect(
          runtime_config.at("inference").at("prefix_match_unit").get<int>() ==
              16,
          "vllm-prefix-match: runtime config should preserve the match unit");
      prefix_match["runtime"]["enable_prefix_caching"] = false;
      ExpectInvalid(prefix_match, "vllm-prefix-match-disabled-cache");
      prefix_match["runtime"]["enable_prefix_caching"] = true;
      prefix_match["runtime"]["prefix_match_unit"] = -1;
      ExpectInvalid(prefix_match, "vllm-prefix-match-negative");
      prefix_match["runtime"]["prefix_match_unit"] = "16";
      ExpectInvalid(prefix_match, "vllm-prefix-match-string");
      prefix_match["runtime"]["prefix_match_unit"] = 16;
      prefix_match["runtime"]["engine"] = "llama.cpp";
      prefix_match["runtime"]["distributed_backend"] = "llama_rpc";
      ExpectInvalid(prefix_match, "vllm-prefix-match-other-engine");
      std::cout << "ok: vllm-prefix-match" << '\n';

      // llama.cpp: a plane without the prompt cache (managed inference).
      json llama_isolated = prefix_match;
      llama_isolated["plane_name"] = "llama-prompt-cache-off";
      llama_isolated["runtime"].erase("prefix_match_unit");
      llama_isolated["runtime"].erase("distributed_backend");
      llama_isolated["runtime"]["enable_prefix_caching"] = false;
      llama_isolated["infer"] = {{"replicas", 1}};
      const auto llama_state = RenderValid(llama_isolated, "llama-prompt-cache-off");
      Expect(!llama_state.inference.enable_prefix_caching,
             "llama-prompt-cache-off: renderer should keep the disabled cache");
      const auto llama_runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(
              llama_state, "infer-llama-prompt-cache-off"));
      Expect(!llama_runtime_config.at("inference").at("enable_prefix_caching").get<bool>(),
             "llama-prompt-cache-off: runtime config should disable the cache");
      std::cout << "ok: llama-prompt-cache-off" << '\n';
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "vllm-turboquant-invalid-kv"},
              {"plane_mode", "llm"},
              {"model",
               {
                   {"source", {{"type", "huggingface"}, {"ref", "Qwen/Qwen3.6-35B-A3B"}}},
                   {"served_model_name", "qwen-vllm"},
               }},
              {"features", {{"turboquant", {{"enabled", true}}}}},
              {"runtime",
               {{"engine", "vllm"},
                {"distributed_backend", "mp"},
                {"workers", 1},
                {"kv_cache_dtype", "turboquant_broken"},
                {"max_model_len", 8192}}},
              {"app", {{"enabled", false}}},
          },
          "vllm-turboquant-invalid-kv");
    }

    {
      const json vllm_auto_quantization{
          {"version", 2},
          {"plane_name", "vllm-auto-quantization"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "huggingface"}, {"ref", "Qwen/Qwen3.6-35B-A3B"}}},
               {"served_model_name", "qwen-vllm-auto"},
           }},
          {"runtime",
           {{"engine", "vllm"},
            {"distributed_backend", "mp"},
            {"workers", 1},
            {"quantization", "auto"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(vllm_auto_quantization, "vllm-auto-quantization");
      Expect(state.inference.quantization.empty(),
             "vllm-auto-quantization: auto should normalize to empty runtime quantization");
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, "infer-vllm-auto-quantization"));
      Expect(runtime_config.at("inference").at("quantization").get<std::string>().empty(),
             "vllm-auto-quantization: runtime config should not preserve auto as vLLM arg");
      std::cout << "ok: vllm-auto-quantization" << '\n';
    }

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-vllm-quantization"},
            {"plane_mode", "llm"},
            {"model",
             {{"source", {{"type", "huggingface"}, {"ref", "Qwen/Qwen3.6-35B-A3B"}}},
              {"served_model_name", "qwen-vllm-bad-quant"}}},
            {"runtime",
             {{"engine", "vllm"},
              {"distributed_backend", "mp"},
              {"workers", 1},
              {"quantization", "awq"}}},
            {"app", {{"enabled", false}}},
        },
        "bad-vllm-quantization");

    {
      const json context_compression_defaults{
          {"version", 2},
          {"plane_name", "context-compression-defaults"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-context-compression"},
           }},
          {"features", {{"context_compression", {{"enabled", true}}}}},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(
          context_compression_defaults,
          "context-compression-defaults");
      Expect(
          state.context_compression.has_value(),
          "context-compression-defaults: context_compression missing");
      Expect(
          state.context_compression->enabled,
          "context-compression-defaults: feature should be enabled");
      Expect(
          state.context_compression->mode == "auto",
          "context-compression-defaults: mode should default to auto");
      Expect(
          state.context_compression->target == "dialog_and_knowledge",
          "context-compression-defaults: target should default to dialog_and_knowledge");
      Expect(
          state.context_compression->memory_priority == "balanced",
          "context-compression-defaults: memory_priority should default to balanced");
      std::cout << "ok: context-compression-defaults" << '\n';
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "context-compression-invalid-mode"},
              {"plane_mode", "llm"},
              {"model",
               {
                   {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                   {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                   {"served_model_name", "qwen-invalid-mode"},
               }},
              {"features",
               {{"context_compression",
                 {{"enabled", true},
                  {"mode", "manual"},
                  {"target", "dialog_and_knowledge"},
                  {"memory_priority", "balanced"}}}}},
              {"runtime",
               {{"engine", "llama.cpp"},
                {"workers", 1}}},
              {"infer", {{"replicas", 1}}},
              {"app", {{"enabled", false}}},
          },
          "context-compression-invalid-mode");
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "context-compression-compute"},
              {"plane_mode", "compute"},
              {"features", {{"context_compression", {{"enabled", true}}}}},
              {"runtime", {{"engine", "custom"}, {"workers", 1}}},
              {"app", {{"enabled", false}}},
          },
          "context-compression-compute");
    }

    {
      const json state_file_v2{
          {"version", 2},
          {"plane_name", "thinking-flag"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-thinking"},
           }},
          {"interaction",
           {
               {"thinking_enabled", true},
               {"intermediate_output_enabled", true},
               {"default_response_language", "es"},
               {"follow_user_language", true},
               {"supported_response_languages", json::array({"es", "en"})},
               {"completion_policy",
                {
                    {"response_mode", "normal"},
                    {"max_tokens", 2048},
                    {"max_continuations", 0},
                    {"max_total_completion_tokens", 2048},
                    {"max_elapsed_time_ms", 90000},
                }},
               {"long_completion_policy",
                {
                    {"response_mode", "very_long"},
                    {"max_tokens", 2048},
                    {"max_continuations", 6},
                    {"max_total_completion_tokens", 12288},
                    {"max_elapsed_time_ms", 180000},
                    {"semantic_goal",
                     "complete the requested artifact fully before emitting [[TASK_COMPLETE]]"},
                }},
           }},
          {"runtime",
           {
               {"engine", "llama.cpp"},
               {"workers", 1},
           }},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      auto public_state = state_file_v2;
      public_state["interaction"]["response_protocol"] = "public-v1";
      public_state["interaction"]["response_skill_id"] = "response-skill";
      public_state["interaction"]["thinking_enabled"] = false;
      public_state["interaction"]["response_streaming_enabled"] = false;
      public_state["interaction"]["action_explanations_enabled"] = true;
      public_state["interaction"]["reasoning_summaries_enabled"] = false;
      ExpectInvalid(public_state, "public-response-missing-skills");
      public_state["skills"] = {{"enabled", true}, {"factory_skill_ids", {"response-skill"}}};
      const auto rendered = RenderValid(public_state, "public-response-attached-skill");
      Expect(rendered.interaction->response_protocol == "public-v1" &&
                 rendered.interaction->response_skill_id == "response-skill",
             "public response configuration must survive rendering");
      auto public_projected = naim::DesiredStateV2Projector::Project(rendered);
      Expect(!rendered.interaction->response_streaming_enabled &&
                 rendered.interaction->action_explanations_enabled &&
                 !rendered.interaction->reasoning_summaries_enabled,
             "response functions must survive rendering independently");
      auto profiled = public_state;
      auto profile = public_state.at("interaction");
      profile["max_prompt_tokens"] = 32768;
      profile["completion_policy"] = {{"max_tokens", 8192},
                                      {"max_total_completion_tokens", 16384},
                                      {"max_continuations", 8},
                                      {"max_elapsed_time_ms", 300000}};
      profiled["interaction"]["profiles"] = {{"assistant", profile}};
      const auto profiled_rendered =
          RenderValid(profiled, "named-response-profile");
      Expect(naim::DesiredStateV2Projector::Project(profiled_rendered)
                     .at("interaction")
                     .at("profiles")
                     .at("assistant")
                     .at("max_prompt_tokens") == 32768,
             "profile limits survive desired-state rendering and projection");
      profiled["interaction"]["profiles"]["assistant"]["completion_policy"]
              ["max_tokens"] = -1;
      ExpectInvalid(profiled, "invalid-profile-budget");
      auto invalid_functions = public_state;
      invalid_functions["interaction"]["reasoning_summaries_enabled"] = true;
      ExpectInvalid(invalid_functions, "summary-without-thinking");
      invalid_functions["interaction"]["thinking_enabled"] = true;
      ExpectInvalid(invalid_functions, "thinking-without-parser");
      invalid_functions = public_state;
      invalid_functions["interaction"]["response_streaming_enabled"] = "false";
      ExpectInvalid(invalid_functions, "response-function-type");
      Expect(!public_projected.at("interaction").at("response_streaming_enabled").get<bool>() &&
                 public_projected.at("interaction").at("action_explanations_enabled").get<bool>(),
             "response functions must survive v2 projection");
      Expect(public_projected.at("interaction").at("response_protocol") == "public-v1",
             "public response configuration must survive projection");
      public_state["interaction"]["response_skill_id"] = "detached";
      ExpectInvalid(public_state, "public-response-detached-skill");
      public_state["interaction"]["response_protocol"] = "unknown";
      ExpectInvalid(public_state, "public-response-unknown-protocol");
      const auto temp_path =
          std::filesystem::temp_directory_path() /
          ("naim-state-v2-thinking-flag-" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
      {
        std::ofstream output(temp_path);
        output << state_file_v2.dump(2) << '\n';
      }
      const auto loaded = naim::LoadDesiredStateJson(temp_path.string());
      std::filesystem::remove(temp_path);
      Expect(loaded.has_value(), "state-file-v2-thinking: state should load");
      Expect(loaded->interaction.has_value(), "state-file-v2-thinking: interaction missing");
      Expect(loaded->interaction->thinking_enabled,
             "state-file-v2-thinking: thinking_enabled should survive apply-state-file path");
      Expect(loaded->interaction->intermediate_output_enabled,
             "state-file-v2-thinking: intermediate_output_enabled should survive apply-state-file path");
      Expect(loaded->interaction->completion_policy.has_value(),
             "state-file-v2-thinking: completion_policy should survive v2 render");
      Expect(loaded->interaction->completion_policy->max_tokens == 2048,
             "state-file-v2-thinking: completion_policy max_tokens should survive v2 render");
      Expect(loaded->interaction->long_completion_policy.has_value(),
             "state-file-v2-thinking: long_completion_policy should survive v2 render");
      Expect(loaded->interaction->long_completion_policy->max_total_completion_tokens == 12288,
             "state-file-v2-thinking: long_completion_policy budget should survive v2 render");
      const auto projected = json::parse(naim::SerializeDesiredStateV2Json(*loaded));
      Expect(projected.at("interaction").at("completion_policy").at("max_tokens").get<int>() ==
                 2048,
             "state-file-v2-thinking: completion_policy should survive v2 projection");
      Expect(projected.at("interaction")
                 .at("long_completion_policy")
                 .at("max_total_completion_tokens")
                 .get<int>() == 12288,
             "state-file-v2-thinking: long_completion_policy should survive v2 projection");
      Expect(projected.at("interaction")
                 .at("intermediate_output_enabled")
                 .get<bool>(),
             "state-file-v2-thinking: intermediate_output_enabled should survive v2 projection");
      std::cout << "ok: state-file-v2-thinking" << '\n';
    }

    {
      const json legacy_state_file{
          {"plane_name", "legacy-state-file"},
          {"plane_mode", "llm"},
      };
      const auto temp_path =
          std::filesystem::temp_directory_path() /
          ("naim-state-legacy-" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
      {
        std::ofstream output(temp_path);
        output << legacy_state_file.dump(2) << '\n';
      }
      bool rejected = false;
      try {
        static_cast<void>(naim::LoadDesiredStateJson(temp_path.string()));
      } catch (const std::exception& ex) {
        rejected =
            std::string_view(ex.what()).find("version=2") != std::string_view::npos;
      }
      std::filesystem::remove(temp_path);
      Expect(rejected,
             "state-file-v2-only: legacy desired state should be rejected");
      std::cout << "ok-invalid: state-file-v2-only" << '\n';
    }

    {
      const json llm_backend_only{
          {"version", 2},
          {"plane_name", "maglev-backend"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-maglev"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"network",
           {{"gateway_port", 18184}, {"inference_port", 18194}, {"server_name", "maglev"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llm_backend_only, "llm-backend-only");
      Expect(state.bootstrap_model.has_value(), "llm-backend-only: bootstrap_model missing");
      Expect(state.bootstrap_model->local_path == std::optional<std::string>("/models/qwen"),
             "llm-backend-only: local path not rendered");
      Expect(state.worker_group.expected_workers == 1,
             "llm-backend-only: expected_workers should be 1");
      Expect(state.instances.size() == 4,
             "llm-backend-only: expected aggregator + leaf infer + worker + interaction, got " +
                 std::to_string(state.instances.size()));
      const auto interaction = std::find_if(
          state.instances.begin(),
          state.instances.end(),
          [](const naim::InstanceSpec& instance) {
            return instance.role == naim::InstanceRole::Interaction;
          });
      Expect(interaction != state.instances.end(),
             "llm-backend-only: interaction instance missing");
      Expect(!interaction->published_ports.empty() &&
                 interaction->published_ports.front().host_ip == "0.0.0.0" &&
                 interaction->published_ports.front().container_port == 18110,
             "llm-backend-only: interaction should publish a node-reachable guarded port");
      Expect(interaction->environment.count("NAIM_PLANE_RUNTIME_TOKEN") == 0,
             "llm-backend-only: declarative state must not contain a runtime secret");
      std::cout << "ok: llm-backend-only" << '\n';
    }

    {
      const json llama_ctx_runtime{
          {"version", 2},
          {"plane_name", "llama-ctx-runtime"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-ctx"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"},
            {"workers", 1},
            {"max_model_len", 4096},
            {"llama_ctx_size", 4096}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llama_ctx_runtime, "llama-ctx-runtime");
      Expect(state.inference.max_model_len == 4096,
             "llama-ctx-runtime: max_model_len should render");
      Expect(state.inference.llama_ctx_size == 4096,
             "llama-ctx-runtime: llama_ctx_size should render");
      const auto runtime_json =
          nlohmann::json::parse(naim::RenderInferRuntimeConfigJson(state));
      Expect(runtime_json.at("inference").at("max_model_len").get<int>() == 4096,
             "llama-ctx-runtime: runtime max_model_len mismatch");
      Expect(runtime_json.at("inference").at("llama_ctx_size").get<int>() == 4096,
             "llama-ctx-runtime: runtime llama_ctx_size mismatch");
      std::cout << "ok: llama-ctx-runtime" << '\n';
    }

    {
      const json llm_with_factory_skills{
          {"version", 2},
          {"plane_name", "llm-with-factory-skills"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-skills"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"skills",
           {
               {"enabled", true},
               {"factory_skill_ids", json::array({"skill-alpha", "skill-beta"})},
           }},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llm_with_factory_skills, "llm-with-factory-skills");
      Expect(state.skills.has_value(), "llm-with-factory-skills: skills should render");
      Expect(
          state.skills->factory_skill_ids ==
              std::vector<std::string>({"skill-alpha", "skill-beta"}),
          "llm-with-factory-skills: factory_skill_ids should render");
      std::cout << "ok: llm-with-factory-skills" << '\n';
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "duplicate-factory-skills"},
              {"plane_mode", "llm"},
              {"model",
               {
                   {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                   {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                   {"served_model_name", "qwen-dup"},
               }},
              {"runtime",
               {{"engine", "llama.cpp"},
                {"workers", 1}}},
              {"infer", {{"replicas", 1}}},
              {"skills",
               {
                   {"enabled", true},
                   {"factory_skill_ids", json::array({"skill-alpha", "skill-alpha"})},
               }},
              {"app", {{"enabled", false}}},
          },
          "duplicate-factory-skill-ids");
    }

    {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "factory-skills-without-enable"},
              {"plane_mode", "llm"},
              {"model",
               {
                   {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                   {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                   {"served_model_name", "qwen-disabled"},
               }},
              {"runtime",
               {{"engine", "llama.cpp"},
                {"workers", 1}}},
              {"infer", {{"replicas", 1}}},
              {"skills",
               {
                   {"enabled", false},
                   {"factory_skill_ids", json::array({"skill-alpha"})},
               }},
              {"app", {{"enabled", false}}},
          },
          "factory-skill-ids-require-enabled-skills");
    }

    {
      const json split_topology{
          {"version", 2},
          {"plane_name", "split-backend"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source",
                {{"type", "url"},
                 {"urls",
                  json::array(
                      {"https://example.invalid/model.part1",
                       "https://example.invalid/model.part2"})}}},
               {"materialization", {{"mode", "download"}}},
               {"served_model_name", "split-backend"},
               {"target_filename", "model.gguf"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 2}}},
          {"placement",
           {{"execution_node", "infer-hostd"},
            {"worker_nodes", json::array({"worker-hostd-a", "worker-hostd-b"})}}},
          {"infer", {{"replicas", 2}}},
          {"worker", {{"gpu_device", "0"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(split_topology, "split-topology-with-url-parts");
      Expect(state.nodes.size() == 3, "split-topology: expected 3 nodes");
      Expect(state.bootstrap_model.has_value(), "split-topology: bootstrap_model missing");
      Expect(state.bootstrap_model->source_urls.size() == 2,
             "split-topology: source_urls should contain 2 items");
      Expect(state.bootstrap_model->target_filename == std::optional<std::string>("model.gguf"),
             "split-topology: target_filename mismatch");
      Expect(state.instances.size() == 6,
             "split-topology: expected aggregator + 2 leaf infers + 2 workers + interaction");
      Expect(FindInstance(state, "infer-split-backend").node_name == "infer-hostd",
             "split-topology: infer node mismatch");
      Expect(FindInstance(state, "infer-split-backend-a").node_name == "worker-hostd-a",
             "split-topology: leaf a infer node mismatch");
      Expect(FindInstance(state, "infer-split-backend-b").node_name == "worker-hostd-b",
             "split-topology: leaf b infer node mismatch");
      Expect(FindInstance(state, "worker-split-backend-a").node_name == "worker-hostd-a",
             "split-topology: worker 0 node mismatch");
      Expect(FindInstance(state, "worker-split-backend-b").node_name == "worker-hostd-b",
             "split-topology: worker 1 node mismatch");
      Expect(FindInstance(state, "worker-split-backend-a").gpu_device ==
                 std::optional<std::string>("0"),
             "split-topology: worker 0 gpu mismatch");
      Expect(state.disks.front().node_name == "infer-hostd",
             "split-topology: shared disk should follow infer node");
      Expect(FindDiskOnNode(state, "plane-split-backend-shared", "worker-hostd-a").kind ==
                 naim::DiskKind::PlaneShared,
             "split-topology: shared disk should be available on worker-hostd-a");
      Expect(FindDiskOnNode(state, "plane-split-backend-shared", "worker-hostd-b").kind ==
                 naim::DiskKind::PlaneShared,
             "split-topology: shared disk should be available on worker-hostd-b");
      const auto persisted_v2 = naim::DeserializeDesiredStateJson(
          naim::SerializeDesiredStateV2Json(state));
      Expect(persisted_v2.plane_name == state.plane_name,
             "split-topology: v2 persistence should preserve plane_name");
      Expect(persisted_v2.nodes.size() == state.nodes.size(),
             "split-topology: v2 persistence should preserve the worker nodes");
      Expect(persisted_v2.instances.size() == state.instances.size(),
             "split-topology: v2 persistence should preserve instances");
      Expect(persisted_v2.placement_target == std::optional<std::string>("node:infer-hostd"),
             "split-topology: v2 persistence should keep the execution node");
      std::cout << "ok: split-topology-with-url-parts" << '\n';
    }

    {
      // One plane on a CUDA node and a Vulkan node: each node runs the images
      // and the device settings of its own GPU backend.
      json mixed{
          {"version", 2},
          {"plane_name", "mixed-backend"},
          {"plane_mode", "llm"},
          {"model",
           {{"source", {{"type", "local"}, {"path", "/models/qwen"}}},
            {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
            {"served_model_name", "qwen"}}},
          {"runtime",
           {{"engine", "llama.cpp"},
            {"workers", 2},
            {"gpu_backend", "cuda"},
            {"gpu_backend_by_node", {{"strix-hostd", "vulkan"}}}}},
          {"placement",
           {{"execution_node", "cuda-hostd"},
            {"worker_nodes", json::array({"cuda-hostd", "strix-hostd"})}}},
          {"infer",
           {{"replicas", 2},
            {"image", "naim/infer-runtime:r1"},
            {"backend_images", {{"vulkan", "naim/infer-runtime:r1-vulkan"}}}}},
          {"worker",
           {{"gpu_devices", json::array({"0", "/dev/dri/renderD128"})},
            {"image", "naim/worker-runtime:r1"},
            {"backend_images", {{"vulkan", "naim/worker-runtime:r1-vulkan"}}}}},
          {"app", {{"enabled", false}}},
      };
      {
        // The voice module image is built for the plane backend: it stays on
        // the CUDA node, also when the Vulkan node comes first by name.
        json voice = mixed;
        voice["plane_name"] = "mixed-backend-voice";
        voice["runtime"]["gpu_backend_by_node"] = {{"alpha-strix", "vulkan"}};
        voice["placement"] = {{"execution_node", "zeta-cuda"},
                              {"worker_nodes", json::array({"zeta-cuda", "alpha-strix"})}};
        voice["features"] = {
            {"voice_listener",
             {{"enabled", true},
              {"model",
               {{"name", "whisper"},
                {"source", {{"type", "library"}, {"path", "/models/whisper/ggml-base.bin"}}},
                {"mount_path", "/models/whisper/ggml-base.bin"},
                {"env", "WHISPER_MODEL_PATH"},
                {"required", true}}}}}};
        voice["resources"] = {{"voice_module", {{"gpu_enabled", true}, {"gpu_fraction", 0.2}}}};
        const auto voice_state = RenderValid(voice, "mixed-backend-voice");
        const auto module = FindInstance(voice_state, "voice-module-mixed-backend-voice");
        Expect(module.node_name == "zeta-cuda" &&
                   module.gpu_device == std::optional<std::string>("0"),
               "mixed-backend: the voice module went to a node of another backend");
      }
      {
        // The model file is on the CUDA node. The Vulkan node runs the copy that
        // hostd puts into its plane-shared disk, at the same container path.
        json copied = mixed;
        copied["plane_name"] = "mixed-backend-copy";
        copied["model"]["materialization"]["local_path"] = "/models/qwen/model.gguf";
        copied["model"]["materialization"]["source_node_name"] = "cuda-hostd";
        const auto copied_state = RenderValid(copied, "mixed-backend-copy");
        const auto shared = std::find_if(
            copied_state.disks.begin(), copied_state.disks.end(), [](const naim::DiskSpec& disk) {
              return disk.kind == naim::DiskKind::PlaneShared && disk.node_name == "strix-hostd";
            });
        Expect(shared != copied_state.disks.end(), "mixed-backend: no shared disk on strix-hostd");
        std::map<std::string, std::string> model_sources;
        for (const auto& plan : naim::BuildNodeComposePlans(copied_state, {})) {
          for (const auto& service : plan.services) {
            for (const auto& volume : service.volumes) {
              if (volume.target == "/models/qwen/model.gguf") model_sources[service.name] = volume.source;
            }
          }
        }
        const auto copy_path =
            (std::filesystem::path(shared->host_path) / "models/gguf/model.gguf").string();
        Expect(model_sources["worker-mixed-backend-copy-a"] == "/models/qwen/model.gguf" &&
                   model_sources["infer-mixed-backend-copy-a"] == "/models/qwen/model.gguf" &&
                   model_sources["worker-mixed-backend-copy-b"] == copy_path &&
                   model_sources["infer-mixed-backend-copy-b"] == copy_path,
               "mixed-backend: the second node does not mount its model copy");
      }
      const auto state = RenderValid(mixed, "mixed-backend");
      const auto cuda_infer = FindInstance(state, "infer-mixed-backend-a");
      const auto strix_infer = FindInstance(state, "infer-mixed-backend-b");
      Expect(FindInstance(state, "infer-mixed-backend").image == "naim/infer-runtime:r1" &&
                 cuda_infer.node_name == "cuda-hostd" &&
                 cuda_infer.image == "naim/infer-runtime:r1" &&
                 strix_infer.node_name == "strix-hostd" &&
                 strix_infer.image == "naim/infer-runtime:r1-vulkan",
             "mixed-backend: infer images do not follow the node backend");
      Expect(FindInstance(state, "worker-mixed-backend-a").image == "naim/worker-runtime:r1" &&
                 FindInstance(state, "worker-mixed-backend-b").image ==
                     "naim/worker-runtime:r1-vulkan",
             "mixed-backend: worker images do not follow the node backend");
      Expect(json::parse(naim::RenderInferRuntimeConfigJsonForInstance(
                 state, strix_infer.name))["inference"]["gpu_backend"] == "vulkan" &&
                 json::parse(naim::RenderInferRuntimeConfigJsonForInstance(
                     state, cuda_infer.name))["inference"]["gpu_backend"] == "cuda",
             "mixed-backend: infer runtime config does not follow the node backend");
      bool checked_strix = false;
      bool checked_cuda = false;
      for (const auto& plan : naim::BuildNodeComposePlans(state, {})) {
        for (const auto& service : plan.services) {
          if (service.name != "worker-mixed-backend-a" &&
              service.name != "worker-mixed-backend-b")
            continue;
          if (plan.node_name == "strix-hostd") {
            Expect(service.gpu_backend == "vulkan" && !service.use_nvidia_runtime &&
                       service.environment.at("NAIM_GPU_BACKEND") == "vulkan",
                   "mixed-backend: the Vulkan node got CUDA device settings");
            checked_strix = true;
          } else {
            Expect(service.gpu_backend == "cuda" && service.use_nvidia_runtime,
                   "mixed-backend: the CUDA node lost the NVIDIA runtime");
            checked_cuda = true;
          }
        }
      }
      Expect(checked_strix && checked_cuda, "mixed-backend: workers were not planned");
      // Each side of the plane link runs the infer image of its own node.
      for (const auto& [node, image] :
           {std::pair<std::string, std::string>{"cuda-hostd", "naim/infer-runtime:r1"},
            std::pair<std::string, std::string>{"strix-hostd",
                                                "naim/infer-runtime:r1-vulkan"}}) {
        auto slice = naim::SliceDesiredStateForNode(state, node);
        Expect(slice.plane_links.size() == 1, "mixed-backend: " + node + " has no plane link");
        slice.plane_links.front().key = "link-key";
        const auto plan = naim::FindNodeComposePlan(slice, node, {});
        const auto link_service = std::find_if(
            plan->services.begin(), plan->services.end(), [](const naim::ComposeService& service) {
              return service.inference_component == naim::InferenceComponent::Link;
            });
        Expect(link_service != plan->services.end() && link_service->image == image,
               "mixed-backend: the plane link on " + node + " has the image of another node");
      }
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected["runtime"]["gpu_backend_by_node"]["strix-hostd"] == "vulkan" &&
                 projected["infer"]["image"] == "naim/infer-runtime:r1" &&
                 projected["infer"]["backend_images"]["vulkan"] ==
                     "naim/infer-runtime:r1-vulkan" &&
                 projected["worker"]["image"] == "naim/worker-runtime:r1" &&
                 projected["worker"]["backend_images"]["vulkan"] ==
                     "naim/worker-runtime:r1-vulkan",
             "mixed-backend: projection lost the node backends or images");
      const auto restored = naim::DeserializeDesiredStateJson(
          naim::SerializeDesiredStateJson(state));
      Expect(restored.inference.gpu_backend_by_node == state.inference.gpu_backend_by_node &&
                 restored.inference.infer_backend_images ==
                     state.inference.infer_backend_images &&
                 restored.inference.worker_backend_images ==
                     state.inference.worker_backend_images,
             "mixed-backend: stored state lost the node backends or images");

      auto missing_image = mixed;
      missing_image["worker"].erase("backend_images");
      ExpectInvalid(missing_image, "mixed-backend-missing-worker-image");
      auto bad_backend = mixed;
      bad_backend["runtime"]["gpu_backend_by_node"]["strix-hostd"] = "metal";
      ExpectInvalid(bad_backend, "mixed-backend-unknown-backend");
      auto vllm = mixed;
      vllm["runtime"]["engine"] = "vllm";
      vllm["infer"].erase("replicas");
      ExpectInvalid(vllm, "mixed-backend-vllm");
      auto turboquant = mixed;
      turboquant["features"]["turboquant"]["enabled"] = true;
      ExpectInvalid(turboquant, "mixed-backend-vulkan-turboquant");
      auto unknown_node = mixed;
      unknown_node["runtime"]["gpu_backend_by_node"] = {{"strix-hots", "vulkan"}};
      ExpectInvalid(unknown_node, "mixed-backend-unknown-node");
      auto images_not_object = mixed;
      images_not_object["infer"]["backend_images"] = "naim/infer-runtime:r1-vulkan";
      ExpectInvalid(images_not_object, "mixed-backend-images-not-object");
      auto images_bad_key = mixed;
      images_bad_key["worker"]["backend_images"]["metal"] = "naim/worker-runtime:r1-metal";
      ExpectInvalid(images_bad_key, "mixed-backend-images-bad-key");
      std::cout << "ok: mixed-backend" << '\n';
    }

    {
      json llama_backend{
          {"version", 2},
          {"plane_name", "llama-backend"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen"},
           }},
          {"runtime",
           {
               {"engine", "llama.cpp"},
               {"workers", 2},
           }},
          {"infer", {{"replicas", 2}}},
          {"placement",
           {{"execution_node", "local-hostd"},
            {"worker_nodes", json::array({"local-hostd", "remote-hostd"})}}},
          {"worker", {{"gpu_device", "0"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llama_backend, "llama-backend");
      Expect(state.inference.distributed_backend.empty() &&
                 state.worker_group.distributed_backend.empty(),
             "llama-backend: the legacy llama_rpc value should have no effect");
      Expect(state.worker_group.members.size() == 2,
             "llama-backend: expected two worker group members");
      const auto& worker_a = FindInstance(state, "worker-llama-backend-a");
      const auto& worker_b = FindInstance(state, "worker-llama-backend-b");
      Expect(worker_a.environment.at("NAIM_WORKER_BOOT_MODE") == "llama-idle",
             "llama-backend: worker boot mode mismatch");
      Expect(worker_a.environment.count("NAIM_WORKER_RPC_PORT") == 0,
             "llama-backend: worker should not get an rpc port");
      Expect(worker_a.environment.at("NAIM_LLAMA_RUNTIME_FLAVOR") == "default",
             "llama-backend: worker runtime flavor mismatch");
      Expect(worker_a.environment.at("NAIM_INFER_INSTANCE_NAME") == "infer-llama-backend-a" &&
                 worker_b.environment.at("NAIM_INFER_INSTANCE_NAME") == "infer-llama-backend-b",
             "llama-backend: each worker should target its own replica infer");
      Expect(FindInstance(state, "infer-llama-backend")
                     .environment.at("NAIM_INSTANCE_SUBROLE") == "aggregator",
             "llama-backend: primary infer should be the gateway");
      Expect(FindInstance(state, "infer-llama-backend-a")
                     .environment.at("NAIM_INFER_RUNTIME_BACKEND") == "llama-server",
             "llama-backend: replica infer backend mismatch");
      Expect(FindInstance(state, "infer-llama-backend-a").node_name == "local-hostd" &&
                 FindInstance(state, "infer-llama-backend-b").node_name == "remote-hostd",
             "llama-backend: each replica infer should run on the node of its workers");
      Expect(
          FindInstance(state, "infer-llama-backend")
                  .environment.at("NAIM_INFER_RUNTIME_CONFIG") ==
              "/naim/shared/control/llama-backend/infer/infer-llama-backend/infer-runtime.json",
          "llama-backend: infer runtime config path mismatch");
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, "infer-llama-backend-a"));
      Expect(!runtime_config.at("worker_group").at("members").at(0).contains("rpc_port"),
             "llama-backend: infer runtime config should not carry worker rpc ports");
      std::cout << "ok: llama-backend" << '\n';

      // The gateway calls the replica on remote-hostd by its name through a
      // plane link: link-out on local-hostd, link-in on remote-hostd.
      Expect(FindInstance(state, "infer-llama-backend")
                     .environment.at("NAIM_REPLICA_UPSTREAMS")
                     .find("http://infer-llama-backend-b:") != std::string::npos,
             "plane-link: the gateway calls the remote replica by its name");
      auto gateway_slice = naim::SliceDesiredStateForNode(state, "local-hostd");
      auto replica_slice = naim::SliceDesiredStateForNode(state, "remote-hostd");
      Expect(gateway_slice.plane_links.size() == 1 && replica_slice.plane_links.size() == 1,
             "plane-link: each node gets the link of the remote replica");
      const auto& link = replica_slice.plane_links.front();
      Expect(link.name == "infer-llama-backend-b" && link.from_node == "local-hostd" &&
                 link.to_node == "remote-hostd" && link.port > 0 &&
                 link.key.empty() && link.to_address.empty(),
             "plane-link: link fields");
      // The controller sets the key and the link address in host assignments.
      for (auto* slice : {&gateway_slice, &replica_slice}) {
        slice->plane_links.front().key = "link-key";
        slice->plane_links.front().to_address = "10.102.0.9";
      }
      const auto replica_assignment =
          naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(replica_slice));
      Expect(replica_assignment.plane_links.size() == 1 &&
                 replica_assignment.plane_links.front().key == "link-key" &&
                 naim::SliceDesiredStateForNode(replica_assignment, "remote-hostd")
                         .plane_links.front()
                         .to_address == "10.102.0.9",
             "plane-link: a node slice keeps its link");
      const auto port = std::to_string(link.port);
      const auto in_plan = naim::FindNodeComposePlan(replica_assignment, "remote-hostd", {});
      const auto in_service = std::find_if(
          in_plan->services.begin(), in_plan->services.end(),
          [](const auto& service) { return service.name == "link-infer-llama-backend-b"; });
      Expect(in_service != in_plan->services.end() &&
                 in_service->inference_component == naim::InferenceComponent::Link &&
                 in_service->published_ports.size() == 1 &&
                 in_service->published_ports.front().host_ip == "10.102.0.9" &&
                 in_service->environment.at("NAIM_PLANE_LINK_KEY") == "link-key" &&
                 in_service->command == "/runtime/bin/naim-plane-link in --listen-port " + port +
                                            " --target infer-llama-backend-b:" + port,
             "plane-link: link-in service");
      const auto in_yaml = naim::RenderComposeYaml(*in_plan);
      Expect(in_yaml.find("\"10.102.0.9:" + port + ":" + port + "\"") != std::string::npos,
             "plane-link: link-in publishes the replica port on the link address");
      const auto out_plan = naim::FindNodeComposePlan(gateway_slice, "local-hostd", {});
      const auto out_service = std::find_if(
          out_plan->services.begin(), out_plan->services.end(),
          [](const auto& service) { return service.name == "infer-llama-backend-b"; });
      Expect(out_service != out_plan->services.end() &&
                 out_service->inference_component == naim::InferenceComponent::Link &&
                 out_service->published_ports.empty() && out_service->volumes.empty() &&
                 out_service->command == "/runtime/bin/naim-plane-link out --listen-port " +
                                             port + " --target 10.102.0.9:" + port,
             "plane-link: link-out service has the name of the replica");
      naim::RenderComposeYaml(*out_plan);
      auto reported = replica_assignment;
      naim::RemovePlaneRuntimeToken(&reported);
      Expect(reported.plane_links.front().key.empty() &&
                 naim::SerializeDesiredStateJson(reported).find("link-key") == std::string::npos,
             "plane-link: a reported state has no link key");
      // A stop or a delete sends the node slice without instances and without
      // the link key: the node plans must have no link services.
      for (const auto& [node, slice] :
           {std::pair{"local-hostd", naim::SliceDesiredStateForNode(state, "local-hostd")},
            std::pair{"remote-hostd", naim::SliceDesiredStateForNode(state, "remote-hostd")}}) {
        auto stopped = slice;
        stopped.instances.clear();
        Expect(!stopped.plane_links.empty() && stopped.plane_links.front().key.empty(),
               "plane-link: a stopped slice keeps its link without the key");
        const auto stopped_plan = naim::FindNodeComposePlan(stopped, node, {});
        Expect(!stopped_plan.has_value() ||
                   std::none_of(stopped_plan->services.begin(), stopped_plan->services.end(),
                                [](const auto& service) {
                                  return service.inference_component ==
                                         naim::InferenceComponent::Link;
                                }),
               std::string("plane-link: no link services without instances on ") + node);
      }
      std::cout << "ok: plane-link" << '\n';

      auto split_replica = llama_backend;
      split_replica["infer"]["replicas"] = 1;
      ExpectInvalid(split_replica, "llama-replica-workers-on-two-nodes");
    }

    {
      const json inferred_head_placement{
          {"version", 2},
          {"plane_name", "llama-replica-default-head"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-rpc-default-head"},
           }},
          {"runtime",
           {
               {"engine", "llama.cpp"},
               {"workers", 1},
           }},
          {"placement",
           {{"execution_node", "local-head"},
            {"worker_nodes", json::array({"remote-worker-a"})}}},
          {"infer", {{"replicas", 1}}},
          {"worker", {{"gpu_device", "0"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(inferred_head_placement, "llama-replica-default-head");
      Expect(state.inference.primary_infer_node == "local-head",
             "llama-replica-default-head: primary infer node should be the execution node");
      Expect(FindInstance(state, "infer-llama-replica-default-head").node_name == "local-head",
             "llama-replica-default-head: infer instance should land on the execution node");
      std::cout << "ok: llama-replica-default-head" << '\n';
    }

    {
      const json infer_port_overrides{
          {"version", 2},
          {"plane_name", "llama-replica-ports"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-rpc-ports"},
           }},
          {"runtime",
           {
               {"engine", "llama.cpp"},
               {"workers", 1},
           }},
          {"infer",
           {{"replicas", 1},
            {"env",
             {
                 {"NAIM_INFERENCE_PORT", "19180"},
                 {"NAIM_GATEWAY_PORT", "19181"},
                 {"NAIM_LLAMA_PORT", "19182"},
             }}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(infer_port_overrides, "llama-replica-infer-ports");
      const auto infer_name = FindInstance(state, "infer-llama-replica-ports").name;
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, infer_name));
      Expect(runtime_config.at("inference").at("api_port").get<int>() == 19180,
             "llama-replica-infer-ports: api_port override mismatch");
      Expect(runtime_config.at("inference").at("llama_port").get<int>() == 19182,
             "llama-replica-infer-ports: llama_port override mismatch");
      Expect(runtime_config.at("gateway").at("listen_port").get<int>() == 19181,
             "llama-replica-infer-ports: gateway port override mismatch");
      std::cout << "ok: llama-replica-infer-ports" << '\n';
    }

    {
      const json llama_rpc_replica_upstreams{
          {"version", 2},
          {"plane_name", "llama-replica-upstreams"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-rpc-upstreams"},
           }},
          {"runtime",
           {
               {"engine", "llama.cpp"},
               {"workers", 1},
           }},
          {"infer",
           {{"replicas", 1},
            {"env",
             {
                 {"NAIM_REPLICA_UPSTREAMS",
                  "http://127.0.0.1:19190,http://127.0.0.1:19191"},
             }}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llama_rpc_replica_upstreams, "llama-replica-replica-upstreams");
      const auto infer_name = FindInstance(state, "infer-llama-replica-upstreams").name;
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, infer_name));
      const auto upstreams = runtime_config.at("replica_upstreams");
      Expect(upstreams.is_array() && upstreams.size() == 2,
             "llama-replica-replica-upstreams: expected 2 upstreams");
      Expect(upstreams.at(0).get<std::string>() == "http://127.0.0.1:19190",
             "llama-replica-replica-upstreams: first upstream mismatch");
      Expect(upstreams.at(1).get<std::string>() == "http://127.0.0.1:19191",
             "llama-replica-replica-upstreams: second upstream mismatch");
      std::cout << "ok: llama-replica-replica-upstreams" << '\n';
    }

    {
      const json llama_rpc_replicas{
          {"version", 2},
          {"plane_name", "llama-three-replicas"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-rpc-replicas"},
           }},
          {"runtime",
           {
               {"engine", "llama.cpp"},
               {"workers", 3},
           }},
          {"placement", {{"execution_node", "local-hostd"}}},
          {"infer", {{"replicas", 3}}},
          {"worker", {{"gpu_devices", json::array({"0", "1", "2"})}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llama_rpc_replicas, "llama-three-replicas");
      Expect(FindInstance(state, "infer-llama-three-replicas").environment.count("NAIM_REPLICA_UPSTREAMS") == 1,
             "llama-three-replicas: aggregator should have NAIM_REPLICA_UPSTREAMS");
      Expect(FindInstance(state, "infer-llama-three-replicas-a").environment.at("NAIM_GATEWAY_PORT") == "81",
             "llama-three-replicas: first leaf gateway port mismatch");
      Expect(FindInstance(state, "worker-llama-three-replicas-a").environment.at("NAIM_INFER_INSTANCE_NAME") ==
                 "infer-llama-three-replicas-a",
             "llama-three-replicas: worker a infer binding mismatch");
      Expect(FindInstance(state, "worker-llama-three-replicas-c").environment.at("NAIM_INFER_INSTANCE_NAME") ==
                 "infer-llama-three-replicas-c",
             "llama-three-replicas: worker c infer binding mismatch");
      const auto runtime_config = json::parse(
          naim::RenderInferRuntimeConfigJsonForInstance(state, "infer-llama-three-replicas"));
      Expect(runtime_config.at("replica_upstreams").is_array() &&
                 runtime_config.at("replica_upstreams").size() == 3,
             "llama-three-replicas: aggregator runtime config should expose 3 replica upstreams");
      Expect(
          runtime_config.at("replica_upstreams").at(0).get<std::string>() ==
              "http://infer-llama-three-replicas-a:81",
          "llama-three-replicas: replica a upstream mismatch");
      Expect(
          runtime_config.at("replica_upstreams").at(1).get<std::string>() ==
              "http://infer-llama-three-replicas-b:82",
          "llama-three-replicas: replica b upstream mismatch");
      Expect(
          runtime_config.at("replica_upstreams").at(2).get<std::string>() ==
              "http://infer-llama-three-replicas-c:83",
          "llama-three-replicas: replica c upstream mismatch");
      const auto host_plans =
          naim::BuildNodeExecutionPlans(std::nullopt, state, "/tmp/naim-artifacts");
      Expect(host_plans.size() == 1,
             "llama-three-replicas: expected a single host plan for single-node topology");
      std::vector<std::string> write_runtime_details;
      for (const auto& operation : host_plans.front().operations) {
        if (operation.kind == naim::HostOperationKind::WriteInferRuntimeConfig) {
          write_runtime_details.push_back(operation.details);
        }
      }
      Expect(write_runtime_details.size() == 4,
             "llama-three-replicas: expected aggregator plus 3 leaf infer runtime writes");
      Expect(
          std::find(
              write_runtime_details.begin(),
              write_runtime_details.end(),
              "infer-llama-three-replicas") != write_runtime_details.end(),
          "llama-three-replicas: missing aggregator infer runtime write");
      Expect(
          std::find(
              write_runtime_details.begin(),
              write_runtime_details.end(),
              "infer-llama-three-replicas-a") != write_runtime_details.end(),
          "llama-three-replicas: missing replica a infer runtime write");
      Expect(
          std::find(
              write_runtime_details.begin(),
              write_runtime_details.end(),
              "infer-llama-three-replicas-b") != write_runtime_details.end(),
          "llama-three-replicas: missing replica b infer runtime write");
      Expect(
          std::find(
              write_runtime_details.begin(),
              write_runtime_details.end(),
              "infer-llama-three-replicas-c") != write_runtime_details.end(),
          "llama-three-replicas: missing replica c infer runtime write");
      auto current_state = state;
      for (auto& instance : current_state.instances) {
        if (instance.name == "infer-llama-three-replicas-b") {
          instance.image = "naim/infer-runtime:previous";
        }
      }
      const auto refresh_plans =
          naim::BuildNodeExecutionPlans(current_state, state, "/tmp/naim-artifacts");
      Expect(refresh_plans.size() == 1,
             "llama-three-replicas: expected host plan when infer service image changes");
      std::vector<std::string> refresh_runtime_details;
      bool saw_compose_up = false;
      for (const auto& operation : refresh_plans.front().operations) {
        if (operation.kind == naim::HostOperationKind::WriteInferRuntimeConfig) {
          refresh_runtime_details.push_back(operation.details);
        }
        if (operation.kind == naim::HostOperationKind::ComposeUp) {
          saw_compose_up = true;
        }
      }
      Expect(saw_compose_up,
             "llama-three-replicas: expected compose up when infer service image changes");
      Expect(refresh_runtime_details.size() == 4,
             "llama-three-replicas: compose refresh should rewrite aggregator plus 3 leaf infer runtimes");
      Expect(
          std::find(
              refresh_runtime_details.begin(),
              refresh_runtime_details.end(),
              "infer-llama-three-replicas") != refresh_runtime_details.end(),
          "llama-three-replicas: compose refresh missing aggregator infer runtime write");
      Expect(
          std::find(
              refresh_runtime_details.begin(),
              refresh_runtime_details.end(),
              "infer-llama-three-replicas-a") != refresh_runtime_details.end(),
          "llama-three-replicas: compose refresh missing replica a infer runtime write");
      Expect(
          std::find(
              refresh_runtime_details.begin(),
              refresh_runtime_details.end(),
              "infer-llama-three-replicas-b") != refresh_runtime_details.end(),
          "llama-three-replicas: compose refresh missing replica b infer runtime write");
      Expect(
          std::find(
              refresh_runtime_details.begin(),
              refresh_runtime_details.end(),
              "infer-llama-three-replicas-c") != refresh_runtime_details.end(),
          "llama-three-replicas: compose refresh missing replica c infer runtime write");
      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      Expect(compose_plans.size() == 1,
             "llama-three-replicas: expected a single compose plan for single-node topology");
      std::set<int> seen_infer_gateway_ports;
      bool saw_aggregator = false;
      bool saw_leaf_a = false;
      bool saw_leaf_b = false;
      bool saw_leaf_c = false;
      for (const auto& service : compose_plans.front().services) {
        if (service.name.rfind("infer-llama-three-replicas", 0) == 0) {
          std::set<int> host_ports;
          for (const auto& port : service.published_ports) {
            host_ports.insert(port.host_port);
          }
          if (service.name == "infer-llama-three-replicas") {
            saw_aggregator = true;
            Expect(host_ports.count(80) == 1 && host_ports.count(8000) == 1,
                   "llama-three-replicas: aggregator should publish default gateway/api ports");
          } else if (service.name == "infer-llama-three-replicas-a") {
            saw_leaf_a = true;
            Expect(host_ports.count(81) == 1 && host_ports.count(8001) == 1,
                   "llama-three-replicas: leaf a ports mismatch");
            seen_infer_gateway_ports.insert(81);
          } else if (service.name == "infer-llama-three-replicas-b") {
            saw_leaf_b = true;
            Expect(host_ports.count(82) == 1 && host_ports.count(8002) == 1,
                   "llama-three-replicas: leaf b ports mismatch");
            seen_infer_gateway_ports.insert(82);
          } else if (service.name == "infer-llama-three-replicas-c") {
            saw_leaf_c = true;
            Expect(host_ports.count(83) == 1 && host_ports.count(8003) == 1,
                   "llama-three-replicas: leaf c ports mismatch");
            seen_infer_gateway_ports.insert(83);
          }
        }
        if (service.name.rfind("worker-llama-three-replicas-", 0) == 0) {
          Expect(service.published_ports.empty(),
                 "llama-three-replicas: workers should publish no ports");
        }
      }
      Expect(saw_aggregator && saw_leaf_a && saw_leaf_b && saw_leaf_c,
             "llama-three-replicas: expected compose services for aggregator and all leaf replicas");
      Expect(seen_infer_gateway_ports.size() == 3,
             "llama-three-replicas: leaf gateway ports should be unique");
      for (const auto& service : compose_plans.front().services) {
        if (service.name == "infer-llama-three-replicas") {
          Expect(service.gpu_devices.empty() && !service.gpu_device.has_value(),
                 "llama-three-replicas: the gateway infer should get no GPU");
        } else if (service.name == "infer-llama-three-replicas-b") {
          Expect(service.gpu_device.value_or("") == "1",
                 "llama-three-replicas: replica b infer should get the GPU of worker b");
        }
      }
      std::cout << "ok: llama-three-replicas" << '\n';
    }

    {
      const json gpu_worker{
          {"version", 2},
          {"plane_name", "gpu-job"},
          {"plane_mode", "compute"},
          {"runtime", {{"engine", "custom"}, {"workers", 2}}},
          {"worker",
           {
               {"image", "nvidia/cuda:12.9.1-runtime-ubuntu24.04"},
               {"start", {{"type", "command"}, {"command", "bash /app/run.sh"}}},
           }},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(gpu_worker, "gpu-worker");
      Expect(!state.bootstrap_model.has_value(), "gpu-worker: model should be absent");
      Expect(state.instances.size() == 2, "gpu-worker: expected 2 worker instances only");
      Expect(state.worker_group.expected_workers == 2,
             "gpu-worker: expected_workers should match runtime.workers");
      const auto persisted_v2 = naim::DeserializeDesiredStateJson(
          naim::SerializeDesiredStateV2Json(state));
      Expect(persisted_v2.plane_name == state.plane_name,
             "gpu-worker: v2 persistence should preserve plane_name");
      Expect(!persisted_v2.nodes.empty(),
             "gpu-worker: v2 persistence should preserve nodes");
      Expect(persisted_v2.instances.size() == state.instances.size(),
             "gpu-worker: v2 persistence should preserve instances");
      std::cout << "ok: gpu-worker" << '\n';
    }

    {
      const json llm_with_app{
          {"version", 2},
          {"plane_name", "llm-app"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source",
                {{"type", "local"},
                 {"path", "/models/qwen/Qwen3.5-9B-Q4_K_M.gguf"},
                 {"ref", "Qwen/Qwen3.5-9B"}}},
               {"materialization",
                {{"mode", "reference"},
                 {"local_path", "/models/qwen/Qwen3.5-9B-Q4_K_M.gguf"}}},
               {"served_model_name", "qwen-app"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"network",
           {{"gateway_port", 18084}, {"inference_port", 18094}, {"server_name", "llm-app"}}},
          {"app",
           {
               {"enabled", true},
               {"image", "example/app:dev"},
               {"memory_limit_mb", 65536},
               {"memory_swap_limit_mb", 69632},
               {"start", {{"type", "script"}, {"script_ref", "bundle://deploy/run.sh"}}},
           }},
      };
      const auto state = RenderValid(llm_with_app, "llm-with-app");
      Expect(state.instances.size() == 5,
             "llm-with-app: expected app + aggregator + leaf infer + worker + interaction");
      Expect(FindInstance(state, "app-llm-app").image == "example/app:dev",
             "llm-with-app: app image mismatch");
      Expect(FindInstance(state, "app-llm-app").memory_limit_mb == 65536 &&
                 FindInstance(state, "app-llm-app").memory_swap_limit_mb == 69632,
             "llm-with-app: memory limits must render");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("app").at("memory_limit_mb") == 65536 &&
                 projected.at("app").at("memory_swap_limit_mb") == 69632,
             "llm-with-app: memory limits must project");
      const auto persisted = naim::DeserializeDesiredStateJson(
          naim::SerializeDesiredStateJson(state));
      Expect(FindInstance(persisted, "app-llm-app").memory_limit_mb == 65536 &&
                 FindInstance(persisted, "app-llm-app").memory_swap_limit_mb == 69632,
             "llm-with-app: memory limits must survive JSON persistence");
      auto invalid = llm_with_app;
      invalid["app"]["memory_swap_limit_mb"] = 65535;
      ExpectInvalid(invalid, "llm-with-app-swap-below-ram");
      std::cout << "ok: llm-with-app" << '\n';
    }

    {
      const json llm_without_infer_storage{
          {"version", 2},
          {"plane_name", "llm-no-infer-private"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-no-private"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llm_without_infer_storage, "llm-no-infer-private");
      Expect(
          std::none_of(
              state.disks.begin(),
              state.disks.end(),
              [](const naim::DiskSpec& disk) { return disk.kind == naim::DiskKind::InferPrivate; }),
          "llm-no-infer-private: infer private disk should be absent by default");
      const auto worker_disk_it = std::find_if(
          state.disks.begin(),
          state.disks.end(),
          [](const naim::DiskSpec& disk) { return disk.kind == naim::DiskKind::WorkerPrivate; });
      Expect(worker_disk_it != state.disks.end(),
             "llm-no-infer-private: worker private disk should still exist");
      Expect(worker_disk_it->size_gb == 2,
             "llm-no-infer-private: worker private disk default size should be 2 GB");

      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      const auto infer_it = std::find_if(
          state.instances.begin(),
          state.instances.end(),
          [](const naim::InstanceSpec& instance) { return instance.role == naim::InstanceRole::Infer; });
      Expect(infer_it != state.instances.end(),
             "llm-no-infer-private: infer instance should exist");
      const auto service_it = std::find_if(
          compose_plans.front().services.begin(),
          compose_plans.front().services.end(),
          [&](const naim::ComposeService& service) { return service.name == infer_it->name; });
      Expect(service_it != compose_plans.front().services.end(),
             "llm-no-infer-private: infer service missing from compose plan");
      const auto private_volume = std::find_if(
          service_it->volumes.begin(), service_it->volumes.end(),
          [](const naim::ComposeVolume& volume) {
            return volume.target == "/naim/private";
          });
      Expect(private_volume != service_it->volumes.end() &&
                 private_volume->source == naim::ModelRuntimePaths{}.DataRoot(
                     state.plane_name, infer_it->name) &&
                 !private_volume->read_only &&
                 std::count_if(service_it->volumes.begin(), service_it->volumes.end(),
                     [](const naim::ComposeVolume& volume) {
                       return volume.target == "/naim/private";
                     }) == 1,
          "llm-no-infer-private: model cache must use only its isolated instance directory");
      std::cout << "ok: llm-no-infer-private" << '\n';
    }

    {
      const json llm_with_skills{
          {"version", 2},
          {"plane_name", "llm-with-skills"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-skills"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"skills",
           {
               {"enabled", true},
               {"image", "example/skills:dev"},
               {"env", {{"NAIM_CUSTOM_SKILLS_FLAG", "enabled"}}},
               {"storage", {{"size_gb", 9}, {"mount_path", "/srv/skills"}}},
               {"publish",
                json::array(
                    {{{"host_ip", "127.0.0.1"}, {"host_port", 19120}, {"container_port", 18120}}})},
           }},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llm_with_skills, "llm-with-skills");
      Expect(state.skills.has_value() && state.skills->enabled,
             "llm-with-skills: state.skills.enabled should be true");
      Expect(state.instances.size() == 5,
             "llm-with-skills: expected aggregator + leaf infer + worker + skills + interaction");
      const auto skills = FindInstance(state, "skills-llm-with-skills");
      Expect(skills.role == naim::InstanceRole::Skills,
             "llm-with-skills: skills instance role mismatch");
      Expect(skills.image == "example/skills:dev",
             "llm-with-skills: custom skills image mismatch");
      Expect(skills.environment.count("NAIM_CUSTOM_SKILLS_FLAG") == 1 &&
                 skills.environment.at("NAIM_CUSTOM_SKILLS_FLAG") == "enabled",
             "llm-with-skills: custom skills env mismatch");
      Expect(!skills.published_ports.empty() &&
                 skills.published_ports.front().host_port == 19120 &&
                 skills.published_ports.front().container_port == 18120,
             "llm-with-skills: published port mismatch");
      const auto skills_disk = FindDisk(state, "skills-llm-with-skills-private");
      Expect(skills_disk.kind == naim::DiskKind::SkillsPrivate,
             "llm-with-skills: skills disk kind mismatch");
      Expect(skills_disk.container_path == "/srv/skills",
             "llm-with-skills: skills disk mount path mismatch");
      Expect(skills_disk.size_gb == 9,
             "llm-with-skills: skills disk size mismatch");

      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      Expect(compose_plans.size() == 1,
             "llm-with-skills: expected a single compose plan for single-node topology");
      const auto service_it = std::find_if(
          compose_plans.front().services.begin(),
          compose_plans.front().services.end(),
          [](const naim::ComposeService& service) {
            return service.name == "skills-llm-with-skills";
          });
      Expect(service_it != compose_plans.front().services.end(),
             "llm-with-skills: skills service missing from compose plan");
      Expect(service_it->healthcheck == "CMD-SHELL test -f /tmp/naim-ready",
             "llm-with-skills: compose healthcheck should use readiness file");
      Expect(
          std::any_of(
              service_it->volumes.begin(),
              service_it->volumes.end(),
              [](const naim::ComposeVolume& volume) { return volume.target == "/naim/shared"; }),
          "llm-with-skills: skills service should mount shared disk by default");
      std::cout << "ok: llm-with-skills" << '\n';
    }

    {
      json with_programs{
          {"version", 2},
          {"plane_name", "programs"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-programs"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"skills", {{"enabled", true}, {"programs", {{"enabled", true}}}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(with_programs, "skills-programs");
      Expect(state.skills.has_value() && state.skills->programs_enabled,
             "skills-programs: programs should be enabled");
      const auto& runner = FindInstance(state, "skill-runner-programs");
      const auto& skills = FindInstance(state, "skills-programs");
      Expect(runner.role == naim::InstanceRole::SkillRunner &&
                 runner.node_name == skills.node_name,
             "skills-programs: the runner must run next to the skills service");
      Expect(runner.image == "naim/skill-runner:dev" &&
                 runner.command ==
                     "python3 -m naim_skill_runner serve --host 0.0.0.0 --port 18140" &&
                 runner.memory_limit_mb == 2048,
             "skills-programs: runner image, command or memory limit mismatch");
      Expect(runner.environment.at("NAIM_SKILL_RUNNER_REQUIRE_CGROUP") == "1" &&
                 runner.environment.at("NAIM_SKILL_RUNNER_JOBS") == "2" &&
                 runner.environment.count("NAIM_SKILL_RUNNER_TOKEN") == 0,
             "skills-programs: runner environment mismatch");
      Expect(runner.labels.at("naim.role") == "skill-runner" &&
                 runner.labels.at("naim.plane") == "programs",
             "skills-programs: runner labels mismatch");
      Expect(runner.published_ports.size() == 1 &&
                 runner.published_ports.front().host_ip == "127.0.0.1" &&
                 runner.published_ports.front().host_port >= 23000 &&
                 runner.published_ports.front().host_port < 24000 &&
                 runner.published_ports.front().container_port == 18140,
             "skills-programs: runner port mismatch");
      Expect(runner.private_disk_name.empty() && runner.shared_disk_name.empty(),
             "skills-programs: the runner must have no disks");
      Expect(naim::StateJsonRuntimeCodecs::ParseInstanceRole("skill-runner") ==
                     naim::InstanceRole::SkillRunner &&
                 naim::ToString(naim::InstanceRole::SkillRunner) == "skill-runner",
             "skills-programs: role codec mismatch");
      const auto restored = naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(state));
      Expect(restored.skills->programs_enabled &&
                 FindInstance(restored, "skill-runner-programs").role ==
                     naim::InstanceRole::SkillRunner,
             "skills-programs: state JSON must keep the runner");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("skills").at("programs") == json({{"enabled", true}}),
             "skills-programs: projector must keep skills.programs");

      const auto plans = naim::BuildNodeComposePlans(state, {});
      const auto service = std::find_if(
          plans.front().services.begin(), plans.front().services.end(),
          [](const naim::ComposeService& item) { return item.name == "skill-runner-programs"; });
      Expect(service != plans.front().services.end(),
             "skills-programs: runner service missing from compose plan");
      Expect(service->program_sandbox && service->user == "18170:18170" &&
                 service->read_only_root &&
                 service->tmpfs == std::vector<std::string>{"/tmp:rw,nosuid,nodev"} &&
                 service->cap_drop == std::vector<std::string>{"ALL"} &&
                 service->extra_hosts.empty() && service->volumes.empty() &&
                 service->healthcheck == "CMD-SHELL test -f /tmp/naim-ready",
             "skills-programs: runner hardening mismatch");
      Expect(service->security_opts ==
                 std::vector<std::string>{
                     "no-new-privileges:true",
                     "seccomp=/etc/naim/security/naim-skill-runner.seccomp.json",
                     "apparmor=naim-skill-runner", "systempaths=unconfined"},
             "skills-programs: runner security options mismatch");
      const auto yaml = naim::RenderComposeYaml(plans.front());
      for (const auto* line :
           {"    user: \"18170:18170\"\n", "    read_only: true\n",
            "    tmpfs:\n      - \"/tmp:rw,nosuid,nodev\"\n", "    cap_drop:\n      - ALL\n",
            "      - apparmor=naim-skill-runner\n", "      - systempaths=unconfined\n",
            "    mem_limit: 2048m\n"}) {
        Expect(yaml.find(line) != std::string::npos,
               std::string("skills-programs: compose YAML misses ") + line);
      }
      const auto skills_service = std::find_if(
          plans.front().services.begin(), plans.front().services.end(),
          [](const naim::ComposeService& item) { return item.name == "skills-programs"; });
      Expect(!skills_service->program_sandbox && !skills_service->read_only_root &&
                 std::find(skills_service->security_opts.begin(),
                           skills_service->security_opts.end(),
                           "apparmor=naim-container-runtime") !=
                     skills_service->security_opts.end(),
             "skills-programs: other services keep their profile");

      for (const std::string option :
           {"seccomp=unconfined", "apparmor=unconfined", "systempaths=unconfined"}) {
        auto plan = plans.front();
        for (auto& item : plan.services) {
          if (item.name == "skills-programs") item.security_opts.push_back(option);
        }
        bool refused = false;
        try {
          naim::RenderComposeYaml(plan);
        } catch (const std::invalid_argument&) {
          refused = true;
        }
        Expect(refused, "skills-programs: a normal service cannot use " + option);
      }
      auto unconfined_runner = plans.front();
      for (auto& item : unconfined_runner.services) {
        if (item.program_sandbox) item.security_opts.push_back("seccomp=unconfined");
      }
      bool refused = false;
      try {
        naim::RenderComposeYaml(unconfined_runner);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      Expect(refused, "skills-programs: the runner cannot turn its seccomp profile off");

      auto disabled = with_programs;
      disabled["skills"]["programs"]["enabled"] = false;
      const auto without_runner = RenderValid(disabled, "skills-programs-disabled");
      Expect(std::none_of(without_runner.instances.begin(), without_runner.instances.end(),
                          [](const naim::InstanceSpec& instance) {
                            return instance.role == naim::InstanceRole::SkillRunner;
                          }),
             "skills-programs: no runner without programs");
      auto no_skills = with_programs;
      no_skills["skills"]["enabled"] = false;
      ExpectInvalid(no_skills, "skills-programs-without-skills");
      auto invalid = with_programs;
      invalid["skills"]["programs"] = true;
      ExpectInvalid(invalid, "skills-programs-not-object");
      invalid["skills"]["programs"] = {{"enabled", "yes"}};
      ExpectInvalid(invalid, "skills-programs-enabled-not-bool");
      invalid["skills"]["programs"] = {{"enabled", true}, {"jobs", 4}};
      ExpectInvalid(invalid, "skills-programs-unknown-field");

      // Model authoring: on with read and device by default.
      Expect(state.skills->model_authoring_enabled &&
                 state.skills->model_authoring_allowed_effects ==
                     std::vector<std::string>{"device", "read"},
             "skills-programs: model authoring is on with read and device by default");
      Expect(!projected.at("skills").at("programs").contains("model_authoring"),
             "skills-programs: the projector omits the default model authoring");
      auto authoring = with_programs;
      authoring["skills"]["programs"]["model_authoring"] = {
          {"enabled", false}, {"allowed_effects", {"write", "read"}}};
      const auto authoring_state = RenderValid(authoring, "skills-programs-authoring");
      Expect(!authoring_state.skills->model_authoring_enabled &&
                 authoring_state.skills->model_authoring_allowed_effects ==
                     std::vector<std::string>{"read", "write"},
             "skills-programs: the renderer reads model_authoring");
      const auto authoring_restored =
          naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(authoring_state));
      Expect(!authoring_restored.skills->model_authoring_enabled &&
                 authoring_restored.skills->model_authoring_allowed_effects ==
                     std::vector<std::string>{"read", "write"},
             "skills-programs: state JSON keeps model_authoring");
      Expect(naim::DesiredStateV2Projector::Project(authoring_state)
                     .at("skills")
                     .at("programs")
                     .at("model_authoring") ==
                 json({{"enabled", false}, {"allowed_effects", {"read", "write"}}}),
             "skills-programs: the projector keeps a changed model_authoring");
      auto call_tokens = with_programs;
      call_tokens["skills"]["programs"]["model_authoring"] = {{"max_call_tokens", 12000}};
      const auto call_tokens_state = RenderValid(call_tokens, "skills-programs-call-tokens");
      Expect(call_tokens_state.skills->model_authoring_max_call_tokens == 12000 &&
                 naim::DeserializeDesiredStateJson(
                     naim::SerializeDesiredStateJson(call_tokens_state))
                         .skills->model_authoring_max_call_tokens == 12000 &&
                 naim::DesiredStateV2Projector::Project(call_tokens_state)
                         .at("skills").at("programs").at("model_authoring")
                         .at("max_call_tokens") == 12000,
             "skills-programs: max_call_tokens is kept");
      Expect(state.skills->model_authoring_max_call_tokens == 8192,
             "skills-programs: a job call has 8192 tokens by default");
      auto bad_tokens = with_programs;
      bad_tokens["skills"]["programs"]["model_authoring"] = {{"max_call_tokens", 512}};
      ExpectInvalid(bad_tokens, "skills-programs-call-tokens-too-small");
      // skills.programs.runner_image: the runner image of the release. The
      // default image is not written back.
      Expect(!naim::DesiredStateV2Projector::Project(state)
                      .at("skills")
                      .at("programs")
                      .contains("runner_image"),
             "skills-programs: the projector does not write the default runner image");
      const std::string release_runner = "registry.example/naim/skill-runner:abc123";
      auto runner_image = with_programs;
      runner_image["skills"]["programs"]["runner_image"] = release_runner;
      const auto runner_image_state = RenderValid(runner_image, "skills-programs-runner-image");
      Expect(FindInstance(runner_image_state, "skill-runner-programs").image == release_runner &&
                 runner_image_state.skills->program_runner_image == release_runner,
             "skills-programs: the runner uses skills.programs.runner_image");
      const auto runner_image_restored =
          naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(runner_image_state));
      Expect(runner_image_restored.skills->program_runner_image == release_runner &&
                 FindInstance(runner_image_restored, "skill-runner-programs").image ==
                     release_runner &&
                 naim::DesiredStateV2Projector::Project(runner_image_state)
                         .at("skills").at("programs").at("runner_image") == release_runner,
             "skills-programs: state JSON and projector keep runner_image");
      auto idle_runner_image = runner_image;
      idle_runner_image["skills"]["programs"]["enabled"] = false;
      const auto idle_runner_state = RenderValid(idle_runner_image, "skills-programs-idle-image");
      Expect(std::none_of(idle_runner_state.instances.begin(), idle_runner_state.instances.end(),
                          [](const naim::InstanceSpec& instance) {
                            return instance.role == naim::InstanceRole::SkillRunner;
                          }) &&
                 naim::DesiredStateV2Projector::Project(idle_runner_state)
                         .at("skills").at("programs") ==
                     json({{"enabled", false}, {"runner_image", release_runner}}),
             "skills-programs: a runner_image without programs is kept and starts no runner");
      auto empty_runner_image = with_programs;
      empty_runner_image["skills"]["programs"]["runner_image"] = "";
      ExpectInvalid(empty_runner_image, "skills-programs-empty-runner-image");
      auto number_runner_image = with_programs;
      number_runner_image["skills"]["programs"]["runner_image"] = 7;
      ExpectInvalid(number_runner_image, "skills-programs-number-runner-image");
      // Plane services of service.get: kept by the renderer, the state JSON
      // and the projector; names unique, plain http URLs without a query.
      auto services = with_programs;
      services["skills"]["programs"]["services"] = json::array(
          {{{"name", "sampleapp"}, {"url", "http://10.101.21.252:18170/base"}}});
      const auto services_state = RenderValid(services, "skills-programs-services");
      Expect(services_state.skills->program_services.size() == 1 &&
                 services_state.skills->program_services.at(0).name == "sampleapp" &&
                 services_state.skills->program_services.at(0).url ==
                     "http://10.101.21.252:18170/base",
             "skills-programs: the renderer reads the plane services");
      Expect(naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(services_state))
                         .skills->program_services.size() == 1 &&
                 naim::DesiredStateV2Projector::Project(services_state)
                         .at("skills")
                         .at("programs")
                         .at("services") == services["skills"]["programs"]["services"],
             "skills-programs: state JSON and the projector keep the plane services");
      for (const auto& bad :
           {json::array({{{"name", "SampleApp"}, {"url", "http://h:1"}}}),
            json::array({{{"name", "a"}, {"url", "https://h:1"}}}),
            json::array({{{"name", "a"}, {"url", "http://h:1/?x=1"}}}),
            json::array({{{"name", "a"}, {"url", "http://h:1"}}, {{"name", "a"}, {"url", "http://h:2"}}}),
            json::array({{{"name", "a"}, {"url", "http://h:1"}, {"token", "x"}}}),
            json("sampleapp")}) {
        auto invalid_services = with_programs;
        invalid_services["skills"]["programs"]["services"] = bad;
        ExpectInvalid(invalid_services, "skills-programs-invalid-services");
      }
      // Program skills off keep a changed model authoring.
      auto authoring_off = with_programs;
      authoring_off["skills"]["programs"] = {{"enabled", false},
                                             {"model_authoring", {{"enabled", false}}}};
      const auto off_state = RenderValid(authoring_off, "skills-programs-off-authoring");
      Expect(!off_state.skills->programs_enabled && !off_state.skills->model_authoring_enabled &&
                 naim::DesiredStateV2Projector::Project(off_state).at("skills").at("programs") ==
                     json({{"enabled", false},
                           {"model_authoring",
                            {{"enabled", false}, {"allowed_effects", {"device", "read"}}}}}) &&
                 !naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(off_state))
                      .skills->model_authoring_enabled,
             "skills-programs: a changed model authoring stays while programs are off");
      for (const auto& bad : {json(true), json{{"enabled", "no"}},
                              json{{"allowed_effects", {"disk"}}},
                              json{{"allowed_effects", {"read", "read"}}},
                              json{{"allowed_effects", "read"}}, json{{"limit", 5}}}) {
        auto rejected = with_programs;
        rejected["skills"]["programs"]["model_authoring"] = bad;
        ExpectInvalid(rejected, "skills-programs-authoring-invalid");
      }
      std::cout << "ok: skills-programs" << '\n';
    }

    {
      const json llm_with_browsing{
          {"version", 2},
          {"plane_name", "llm-with-browsing"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization",
                {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-browsing"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"},
            {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"browsing",
           {
               {"enabled", true},
               {"image", "example/webgateway:dev"},
               {"env", {{"NAIM_WEBGATEWAY_DEBUG", "1"}}},
               {"policy",
                {{"browser_session_enabled", true},
                 {"rendered_browser_enabled", false},
                 {"login_enabled", false},
                 {"allowed_domains",
                  json::array({"example.com", "openai.com"})},
                 {"blocked_domains", json::array({"localhost", "internal"})},
                 {"max_search_results", 5},
                 {"max_fetch_bytes", 16384},
                 {"max_browser_sessions", 12},
                 {"browser_session_idle_timeout_seconds", 600}}},
               {"publish", json::array({{{"host_ip", "127.0.0.1"},
                                         {"host_port", 19130},
                                         {"container_port", 18130}}})},
               {"storage", {{"size_gb", 7}, {"mount_path", "/srv/browsing"}}},
           }},
          {"placement", {{"execution_node", "infer-hostd"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(llm_with_browsing, "llm-with-browsing");
      Expect(state.browsing.has_value() && state.browsing->enabled,
             "llm-with-browsing: state.browsing.enabled should be true");
      Expect(state.instances.size() == 5,
             "llm-with-browsing: expected aggregator + leaf infer + worker + browsing + interaction");
      const auto browsing = FindInstance(state, "webgateway-llm-with-browsing");
      Expect(browsing.role == naim::InstanceRole::Browsing,
             "llm-with-browsing: browsing instance role mismatch");
      Expect(browsing.image == "example/webgateway:dev",
             "llm-with-browsing: custom browsing image mismatch");
      Expect(browsing.environment.count("NAIM_WEBGATEWAY_DEBUG") == 1 &&
                 browsing.environment.at("NAIM_WEBGATEWAY_DEBUG") == "1",
             "llm-with-browsing: custom browsing env mismatch");
      Expect(browsing.environment.count("NAIM_WEBGATEWAY_POLICY_JSON") == 1,
             "llm-with-browsing: browsing policy env should be rendered");
      const auto rendered_policy = nlohmann::json::parse(
          browsing.environment.at("NAIM_WEBGATEWAY_POLICY_JSON"));
      Expect(rendered_policy.at("max_browser_sessions").get<int>() == 12,
             "llm-with-browsing: session limit should be rendered");
      Expect(rendered_policy.at("browser_session_idle_timeout_seconds")
                     .get<int>() == 600,
             "llm-with-browsing: session timeout should be rendered");
      Expect(!browsing.published_ports.empty() &&
                 browsing.published_ports.front().host_port == 19130 &&
                 browsing.published_ports.front().container_port == 18130,
             "llm-with-browsing: published port mismatch");
      const auto browsing_disk = FindDisk(state, "webgateway-llm-with-browsing-private");
      Expect(browsing_disk.kind == naim::DiskKind::BrowsingPrivate,
             "llm-with-browsing: browsing disk kind mismatch");
      Expect(browsing_disk.container_path == "/srv/browsing",
             "llm-with-browsing: browsing disk mount path mismatch");
      Expect(browsing_disk.size_gb == 7,
             "llm-with-browsing: browsing disk size mismatch");

      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      Expect(compose_plans.size() == 1,
             "llm-with-browsing: infer and browsing should share the execution node plan");
      const auto browse_plan_it = std::find_if(
          compose_plans.begin(),
          compose_plans.end(),
          [](const naim::NodeComposePlan& plan) { return plan.node_name == "infer-hostd"; });
      Expect(browse_plan_it != compose_plans.end(),
             "llm-with-browsing: browsing node compose plan missing");
      const auto service_it = std::find_if(
          browse_plan_it->services.begin(),
          browse_plan_it->services.end(),
          [](const naim::ComposeService& service) {
            return service.name == "webgateway-llm-with-browsing";
          });
      Expect(service_it != browse_plan_it->services.end(),
             "llm-with-browsing: browsing service missing from compose plan");
      Expect(service_it->healthcheck == "CMD-SHELL test -f /tmp/naim-ready",
             "llm-with-browsing: compose healthcheck should use readiness file");
      Expect(
          std::find(
              service_it->security_opts.begin(),
              service_it->security_opts.end(),
              "no-new-privileges:true") != service_it->security_opts.end(),
          "llm-with-browsing: compose service should enable no-new-privileges");
      Expect(
          std::find(
              service_it->security_opts.begin(),
              service_it->security_opts.end(),
              "apparmor=naim-container-runtime") != service_it->security_opts.end(),
          "llm-with-browsing: compose service should use the constrained NAIM runtime profile");
      Expect(
          std::find(
              service_it->security_opts.begin(),
              service_it->security_opts.end(),
              "seccomp=unconfined") == service_it->security_opts.end(),
          "llm-with-browsing: compose service must keep the default seccomp profile");
      Expect(
          !service_it->privileged,
          "llm-with-browsing: webgateway must not run as a privileged container");
      Expect(
          std::any_of(
              service_it->volumes.begin(),
              service_it->volumes.end(),
              [](const naim::ComposeVolume& volume) { return volume.target == "/naim/shared"; }),
          "llm-with-browsing: browsing service should mount shared disk by default");
      Expect(std::none_of(browse_plan_it->services.begin(), browse_plan_it->services.end(),
                          [](const naim::ComposeService& service) {
                            return service.name.starts_with("outbound-broker");
                          }) &&
                 !state.browsing->outbound_broker.enabled &&
                 !naim::StateJsonSettingsCodecs::ToJson(*state.browsing).contains("outbound_broker"),
             "llm-with-browsing: the outbound broker must stay off by default");
      std::cout << "ok: llm-with-browsing" << '\n';
    }

    {
      json with_broker{
          {"version", 2},
          {"plane_name", "egress"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-egress"},
           }},
          {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"webgateway", {{"enabled", true}, {"outbound_broker", {{"enabled", true}}}}},
          {"placement", {{"execution_node", "infer-hostd"}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(with_broker, "outbound-broker");
      Expect(state.browsing->outbound_broker.enabled &&
                 state.browsing->outbound_broker.image == "naim/outbound-broker:dev",
             "outbound-broker: settings mismatch");
      const auto plans = naim::BuildNodeComposePlans(state, {});
      const auto broker = std::find_if(
          plans.front().services.begin(), plans.front().services.end(),
          [](const naim::ComposeService& item) { return item.name == "outbound-broker-egress"; });
      Expect(broker != plans.front().services.end(),
             "outbound-broker: service missing from compose plan");
      Expect(broker->image == "naim/outbound-broker:dev" &&
                 broker->command ==
                     "--listen 0.0.0.0 --port 18160 --issuers /naim/egress/issuers/issuers.json"
                     " --state-root /naim/egress/state" &&
                 broker->memory_limit_mb == 1024,
             "outbound-broker: image, command or memory limit mismatch");
      Expect(broker->network_aliases == std::vector<std::string>{"outbound-broker"} &&
                 broker->published_ports.empty() && broker->extra_hosts.empty() &&
                 broker->environment.empty(),
             "outbound-broker: the broker needs only its alias, no ports and no controller host");
      Expect(broker->user == "18160:18160" && broker->read_only_root &&
                 broker->tmpfs == std::vector<std::string>{"/tmp:rw,nosuid,nodev"} &&
                 broker->cap_drop == std::vector<std::string>{"ALL"} &&
                 broker->security_opts ==
                     std::vector<std::string>{"no-new-privileges:true",
                                              "apparmor=naim-container-runtime"} &&
                 !broker->privileged && !broker->program_sandbox,
             "outbound-broker: hardening mismatch");
      Expect(broker->volumes.size() == 2 &&
                 broker->volumes[0].source == "/var/lib/naim/egress/issuers/egress" &&
                 broker->volumes[0].target == "/naim/egress/issuers" &&
                 broker->volumes[0].read_only &&
                 broker->volumes[1].source == "/var/lib/naim/egress/state/egress" &&
                 broker->volumes[1].target == "/naim/egress/state" &&
                 !broker->volumes[1].read_only,
             "outbound-broker: the broker mounts only its issuers (read-only) and its state");
      Expect(broker->healthcheck.find("http://127.0.0.1:18160/health") != std::string::npos,
             "outbound-broker: healthcheck mismatch");
      const auto yaml = naim::RenderComposeYaml(plans.front());
      const auto block = yaml.find("  outbound-broker-egress:\n");
      Expect(block != std::string::npos &&
                 yaml.find("          - outbound-broker\n", block) != std::string::npos &&
                 yaml.find("    read_only: true\n", block) != std::string::npos,
             "outbound-broker: compose YAML must give the plane mesh alias");

      const auto restored = naim::DeserializeDesiredStateJson(naim::SerializeDesiredStateJson(state));
      Expect(restored.browsing.has_value() && restored.browsing->outbound_broker.enabled,
             "outbound-broker: state JSON must keep the broker");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("webgateway").at("outbound_broker") == json({{"enabled", true}}),
             "outbound-broker: projector must keep webgateway.outbound_broker");

      with_broker["webgateway"]["outbound_broker"] = {{"enabled", true},
                                                      {"image", "example/broker:test"}};
      const auto custom = RenderValid(with_broker, "outbound-broker-image");
      const auto custom_plans = naim::BuildNodeComposePlans(custom, {});
      Expect(std::any_of(custom_plans.front().services.begin(),
                         custom_plans.front().services.end(),
                         [](const naim::ComposeService& item) {
                           return item.image == "example/broker:test";
                         }) &&
                 naim::DesiredStateV2Projector::Project(custom)
                         .at("webgateway")
                         .at("outbound_broker")
                         .at("image") == "example/broker:test",
             "outbound-broker: custom image mismatch");

      for (const auto& [name, broker_json] :
           std::vector<std::pair<std::string, json>>{
               {"outbound-broker-not-object", json(true)},
               {"outbound-broker-enabled-string", json({{"enabled", "yes"}})},
               {"outbound-broker-empty-image", json({{"enabled", true}, {"image", ""}})},
               {"outbound-broker-port", json({{"enabled", true}, {"port", 18161}})},
           }) {
        auto invalid = with_broker;
        invalid["webgateway"]["outbound_broker"] = broker_json;
        ExpectInvalid(invalid, name);
      }
      std::cout << "ok: outbound-broker" << '\n';
    }

    {
      const json llm_with_webgateway_public_publish{
          {"version", 2},
          {"plane_name", "webgateway-public-publish"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-webgateway-public"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"webgateway",
           {
               {"enabled", true},
               {"publish",
                json::array(
                    {{{"host_ip", "0.0.0.0"}, {"host_port", 19130}, {"container_port", 18130}}})},
           }},
          {"placement", {{"execution_node", "infer-hostd"}}},
          {"app", {{"enabled", false}}},
      };
      ExpectInvalid(
          llm_with_webgateway_public_publish,
          "webgateway-public-publish");
    }

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "missing-model"},
            {"plane_mode", "llm"},
            {"runtime",
             {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
        },
        "llm-without-model");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "missing-replicas"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen"},
             }},
            {"runtime",
             {{"engine", "llama.cpp"}, {"workers", 1}}},
        },
        "llm-without-infer-replicas");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-worker-nodes"},
            {"plane_mode", "compute"},
            {"placement",
             {{"execution_node", "worker-hostd-a"},
              {"worker_nodes", json::array({"worker-hostd-a"})}}},
            {"runtime", {{"engine", "custom"}, {"workers", 2}}},
        },
        "worker-nodes-size-mismatch");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-llama-dp"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-bad"},
             }},
            {"runtime",
             {
                 {"engine", "llama.cpp"},
                 {"workers", 2},
                 {"data_parallel_mode", "auto_replicas"},
             }},
        },
        "llama-replica-with-data-parallel-mode");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "compute-with-browsing"},
            {"plane_mode", "compute"},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"browsing", {{"enabled", true}}},
            {"app", {{"enabled", false}}},
        },
        "compute-plane-with-browsing");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "browsing-dup-domain"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-browsing-dup-domain"},
             }},
            {"runtime",
             {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
            {"browsing",
             {{"enabled", true},
              {"policy", {{"allowed_domains", json::array({"example.com", "example.com"})}}}}},
            {"app", {{"enabled", false}}},
        },
        "browsing-duplicate-allowed-domain");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "browsing-bad-search-limit"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-browsing-bad-search-limit"},
             }},
            {"runtime",
             {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
            {"browsing",
             {{"enabled", true}, {"policy", {{"max_search_results", 0}}}}},
            {"app", {{"enabled", false}}},
        },
        "browsing-invalid-max-search-results");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "browsing-worker-node"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-browsing-worker-node"},
             }},
            {"runtime",
             {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
            {"placement", {{"execution_node", "worker-hostd"}}},
            {"browsing", {{"enabled", true}, {"node", "worker-hostd"}}},
            {"app", {{"enabled", false}}},
        },
        "browsing-node-is-removed");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-llama-three-replicas"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-bad-replicas"},
             }},
            {"runtime",
             {
                 {"engine", "llama.cpp"},
                 {"workers", 3},
             }},
            {"infer", {{"replicas", 2}}},
        },
        "llama-three-replicas-require-divisible-workers");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-app"},
            {"plane_mode", "compute"},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"app", {{"enabled", true}, {"image", "example/app:dev"}, {"start", {{"type", "script"}}}}},
        },
        "app-script-without-script-ref");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "compute-with-skills"},
            {"plane_mode", "compute"},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"skills", {{"enabled", true}}},
        },
        "skills-require-llm-plane-mode");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-dp"},
            {"plane_mode", "compute"},
            {"runtime",
             {{"engine", "custom"},
              {"workers", 1},
              {"data_parallel_mode", "auto_replicas"},
              {"data_parallel_lb_mode", "hybrid"}}},
        },
        "data-parallel-mode-removed");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-exclusive-fraction"},
            {"plane_mode", "llm"},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen"},
             }},
            {"runtime",
             {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
            {"resources",
             {{"worker",
               {{"share_mode", "exclusive"}, {"gpu_fraction", 0.5}, {"memory_cap_mb", 24576}}}}},
        },
        "exclusive-share-mode-requires-full-gpu");

    {
      const json placement_execution_node{
          {"version", 2},
          {"plane_name", "placement-execution-node"},
          {"plane_mode", "llm"},
          {"placement", {{"execution_node", "remote-worker-a"}}},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-placement"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 2}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", false}}},
      };
      const auto state = RenderValid(placement_execution_node, "placement-execution-node");
      Expect(state.placement_target == std::optional<std::string>("node:remote-worker-a"),
             "placement-execution-node: placement_target should render from placement.execution_node");
      Expect(!state.nodes.empty() && state.nodes.front().name == "remote-worker-a",
             "placement-execution-node: renderer should synthesize node inventory");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.contains("placement") && projected.at("placement").is_object(),
             "placement-execution-node: projector should emit placement block");
      Expect(projected.at("placement").at("execution_node").get<std::string>() == "remote-worker-a",
             "placement-execution-node: projector execution_node mismatch");
      Expect(!projected.at("placement").contains("worker_nodes"),
             "placement-execution-node: workers on the execution node need no worker_nodes");
      const auto persisted = naim::DeserializeDesiredStateJson(
          naim::SerializeDesiredStateJson(state));
      Expect(
          persisted.placement_target == std::optional<std::string>("node:remote-worker-a"),
          "placement-execution-node: placement_target should survive desired-state persistence");
      const auto persisted_v2 = naim::DeserializeDesiredStateJson(
          naim::SerializeDesiredStateV2Json(state));
      Expect(persisted_v2.plane_name == state.plane_name,
             "placement-execution-node: v2 persistence should preserve plane_name");
      Expect(!persisted_v2.nodes.empty(),
             "placement-execution-node: v2 persistence should preserve nodes");
      std::cout << "ok: placement-execution-node" << '\n';
    }

    {
      const json service_nodes{
          {"version", 2},
          {"plane_name", "service-nodes"},
          {"plane_mode", "llm"},
          {"placement",
           {{"execution_node", "gpu-node"},
            {"services", {{"app", "storage-node"}}}}},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-services"},
           }},
          {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", true}, {"image", "example/app:dev"}}},
          {"skills", {{"enabled", true}}},
      };
      const auto state = RenderValid(service_nodes, "service-nodes");
      const auto node_of = [&](naim::InstanceRole role) {
        for (const auto& instance : state.instances) {
          if (instance.role == role) {
            return instance.node_name;
          }
        }
        throw std::runtime_error("service-nodes: missing role " + naim::ToString(role));
      };
      Expect(state.nodes.size() == 2, "service-nodes: expected gpu-node and storage-node");
      Expect(node_of(naim::InstanceRole::App) == "storage-node",
             "service-nodes: app must run on placement.services.app");
      Expect(node_of(naim::InstanceRole::Skills) == "storage-node",
             "service-nodes: skills must follow the app");
      Expect(node_of(naim::InstanceRole::Interaction) == "gpu-node",
             "service-nodes: interaction must run on the infer node");
      Expect(node_of(naim::InstanceRole::Infer) == "gpu-node",
             "service-nodes: infer must stay on the execution node");
      Expect(node_of(naim::InstanceRole::Worker) == "gpu-node",
             "service-nodes: the worker must stay on the execution node");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("placement") == service_nodes.at("placement"),
             "service-nodes: projector must keep placement.services");
      const auto rendered_again = RenderValid(projected, "service-nodes-projected");
      Expect(rendered_again.nodes.size() == state.nodes.size(),
             "service-nodes: projected state must render the same nodes");
      std::cout << "ok: service-nodes" << '\n';
    }

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "unknown-service-node"},
            {"plane_mode", "compute"},
            {"placement",
             {{"execution_node", "worker-a"}, {"services", {{"infer", "worker-b"}}}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
        },
        "service-nodes-unknown-service");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "app-node-and-app-host"},
            {"plane_mode", "compute"},
            {"placement",
             {{"execution_node", "worker-a"},
              {"services", {{"app", "worker-b"}}},
              {"app_host", {{"address", "10.0.0.5"}, {"ssh_key_path", "/keys/app"}}}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
        },
        "service-nodes-app-with-app-host");

    for (const char* service : {"interaction", "webgateway"}) {
      ExpectInvalid(
          json{
              {"version", 2},
              {"plane_name", "service-off-infer-node"},
              {"plane_mode", "compute"},
              {"placement",
               {{"execution_node", "worker-a"}, {"services", {{service, "worker-b"}}}}},
              {"runtime", {{"engine", "custom"}, {"workers", 1}}},
          },
          std::string("service-nodes-") + service + "-on-infer-node");
    }

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "maglev-off-infer-node"},
            {"plane_mode", "llm"},
            {"placement",
             {{"execution_node", "gpu-node"}, {"services", {{"app", "storage-node"}}}}},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-maglev"},
             }},
            {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
            {"features", {{"maglev_service", {{"enabled", true}}}}},
        },
        "service-nodes-maglev-needs-model-url");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "removed-primary-node"},
            {"plane_mode", "compute"},
            {"placement", {{"primary_node", "remote-worker-a"}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
        },
        "placement-primary-node-is-removed");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "removed-topology"},
            {"plane_mode", "compute"},
            {"topology", {{"nodes", json::array({{{"name", "worker-node-a"}}})}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
        },
        "topology-is-removed");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "removed-app-volumes"},
            {"plane_mode", "compute"},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"app",
             {{"enabled", true},
              {"image", "example/app:dev"},
              {"volumes", json::array({{{"size_gb", 1}, {"mount_path", "/naim/private"}}})}}},
        },
        "app-volumes-are-removed");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-worker-node-name"},
            {"plane_mode", "compute"},
            {"placement",
             {{"execution_node", "worker-a"}, {"worker_nodes", json::array({""})}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
        },
        "worker-nodes-empty-name");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "removed-infer-node"},
            {"plane_mode", "llm"},
            {"placement", {{"execution_node", "worker-a"}}},
            {"model",
             {
                 {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
                 {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
                 {"served_model_name", "qwen-legacy-infer"},
             }},
            {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}, {"node", "other-node"}}},
        },
        "infer-node-is-removed");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "removed-worker-assignments"},
            {"plane_mode", "compute"},
            {"placement", {{"execution_node", "worker-a"}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"worker", {{"assignments", json::array({{{"node", "worker-a"}, {"gpu_device", "0"}}})}}},
        },
        "worker-assignments-are-removed");

    {
      const json placement_app_host{
          {"version", 2},
          {"plane_name", "placement-app-host"},
          {"plane_mode", "llm"},
          {"placement",
           {{"execution_node", "worker-a"},
            {"app_host", {{"address", "10.0.0.15"}, {"ssh_key_path", "/tmp/id_ed25519"}}}}},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-placement-app-host"},
           }},
          {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", true}, {"image", "example/app:dev"}}},
          {"skills", {{"enabled", true}, {"image", "example/skills:dev"}}},
      };
      const auto state = RenderValid(placement_app_host, "placement-app-host");
      Expect(state.app_host.has_value(), "placement-app-host: app_host should render");
      Expect(state.app_host->address == "10.0.0.15",
             "placement-app-host: app_host address mismatch");
      const auto app_it = std::find_if(
          state.instances.begin(),
          state.instances.end(),
          [](const naim::InstanceSpec& instance) {
            return instance.role == naim::InstanceRole::App;
          });
      Expect(app_it != state.instances.end(),
             "placement-app-host: app instance should render");
      Expect(app_it->environment.at("NAIM_EXTERNAL_APP_HOST_ADDRESS") == "10.0.0.15",
             "placement-app-host: app should include external host address");
      Expect(app_it->labels.at("naim.deployment.target") == "external-app-host",
             "placement-app-host: app should mark external deployment target");
      const auto skills_it = std::find_if(
          state.instances.begin(),
          state.instances.end(),
          [](const naim::InstanceSpec& instance) {
            return instance.role == naim::InstanceRole::Skills;
          });
      Expect(skills_it != state.instances.end(),
             "placement-app-host: skills instance should render");
      Expect(skills_it->environment.at("NAIM_EXTERNAL_APP_HOST_BINDING") == "skills-follow-app",
             "placement-app-host: skills should follow app host binding");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("placement").at("app_host").at("ssh_key_path").get<std::string>() ==
                 "/tmp/id_ed25519",
             "placement-app-host: projector should preserve ssh_key_path");
      std::cout << "ok: placement-app-host" << '\n';
    }

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-app-host-auth"},
            {"plane_mode", "compute"},
            {"placement",
             {{"execution_node", "worker-a"},
              {"app_host",
               {{"address", "10.0.0.15"},
                {"ssh_key_path", "/tmp/id_ed25519"},
                {"username", "root"},
                {"password", "secret"}}}}},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"app", {{"enabled", true}, {"image", "example/app:dev"}}},
        },
        "placement-app-host-rejects-mixed-auth");

    {
      const json multi_app_plane{
          {"version", 2},
          {"plane_name", "multi-app-plane"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-multi-app"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"apps",
           json::array(
               {{{"name", "chat"},
                 {"primary", true},
                 {"enabled", true},
                 {"image", "example/app:dev"}},
                {{"name", "market-ingest"},
                 {"enabled", true},
                 {"image", "example/app:dev"},
                 {"start", {{"type", "script"}, {"script_ref", "node market-collector.js"}}}}})},
      };
      const auto state = RenderValid(multi_app_plane, "multi-app-plane");
      const auto primary = FindInstance(state, "app-multi-app-plane");
      const auto collector = FindInstance(state, "app-multi-app-plane-market-ingest");
      Expect(primary.role == naim::InstanceRole::App,
             "multi-app-plane: primary app role mismatch");
      Expect(primary.environment.at("NAIM_APP_PRIMARY") == "true",
             "multi-app-plane: primary app should be flagged");
      Expect(collector.environment.at("NAIM_APP_NAME") == "market-ingest",
             "multi-app-plane: collector app env mismatch");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.contains("apps"), "multi-app-plane: projector should emit apps");
      Expect(projected.at("apps").size() == 2,
             "multi-app-plane: projector should emit two apps");
      std::cout << "ok: multi-app-plane" << '\n';
    }

    {
      const json maglev_service_plane{
          {"version", 2},
          {"plane_name", "maglev-service"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-maglev"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"features", {{"maglev_service", {{"enabled", true}, {"ttl_seconds", 90}}}}},
      };
      const auto state = RenderValid(maglev_service_plane, "maglev-service");
      const auto helper = FindInstance(state, "app-maglev-service-maglev-service");
      Expect(helper.role == naim::InstanceRole::App,
             "maglev-service: discovery helper should render as app");
      Expect(helper.environment.at("NAIM_APP_NAME") == "maglev-service",
             "maglev-service: app name env mismatch");
      Expect(helper.environment.at("NAIM_APP_PRIMARY") == "false",
             "maglev-service: discovery helper must not become primary app");
      Expect(helper.environment.at("MAGLEV_SERVICE_MODE") == "discovery-helper",
             "maglev-service: mode env mismatch");
      Expect(helper.environment.at("MAGLEV_SERVICE_MODEL_BASE_URL") ==
                 "http://infer-maglev-service:8000/v1",
             "maglev-service: raw model endpoint env mismatch");
      Expect(helper.environment.at("MAGLEV_SERVICE_DISCOVERY_TTL_SECONDS") == "90",
             "maglev-service: ttl env mismatch");
      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      Expect(!compose_plans.empty(),
             "maglev-service: compose plan should be rendered");
      const auto service_it = std::find_if(
          compose_plans.front().services.begin(),
          compose_plans.front().services.end(),
          [](const naim::ComposeService& candidate) {
            return candidate.name == "app-maglev-service-maglev-service";
          });
      Expect(service_it != compose_plans.front().services.end(),
             "maglev-service: compose service should be rendered");
      Expect(std::find(service_it->network_aliases.begin(),
                       service_it->network_aliases.end(),
                       "app-maglev-service") != service_it->network_aliases.end(),
             "maglev-service: compose service must expose stable app-maglev-service alias");
      std::cout << "ok: maglev-service-discovery-helper-app" << '\n';
    }

    {
      const json app_model_plane{
          {"version", 2},
          {"plane_name", "app-model-plane"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-app-model"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"apps",
           json::array(
               {{{"name", "chat"},
                 {"primary", true},
                 {"enabled", true},
                 {"image", "example/app:dev"}},
                {{"name", "voice-asr"},
                 {"enabled", true},
                 {"image", "example/voice-asr:dev"},
                 {"models",
                  json::array(
                      {{{"name", "whisper"},
                        {"source",
                         {{"type", "library"},
                          {"path", "/models/whisper/ggml-base.bin"}}},
                        {"mount_path", "/models/whisper/ggml-base.bin"},
                        {"env", "WHISPER_MODEL_PATH"},
                        {"required", true}}})}}})},
      };
      auto invalid = app_model_plane;
      invalid["apps"][0]["env"]["BAD NAME"] = "value";
      ExpectInvalid(invalid, "app-env-name");
      invalid = app_model_plane;
      invalid["apps"][0]["publish"] = json::array({{{"host_ip", "not-an-address"}}});
      ExpectInvalid(invalid, "app-publish-address");
      invalid = app_model_plane;
      invalid["apps"][1]["models"][0]["mount_path"] = "/models/bad\tname";
      ExpectInvalid(invalid, "app-mount-path");
      const auto state = RenderValid(app_model_plane, "app-model-plane");
      const auto voice = FindInstance(state, "app-app-model-plane-voice-asr");
      Expect(voice.app_model_mounts.size() == 1,
             "app-model-plane: voice app should have one model mount");
      Expect(voice.environment.at("WHISPER_MODEL_PATH") == "/models/whisper/ggml-base.bin",
             "app-model-plane: model env should point to container mount path");
      Expect(voice.app_model_mounts.front().source_path ==
                 "/models/whisper/ggml-base.bin",
             "app-model-plane: source path should be retained");
      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      const auto& service = *std::find_if(
          compose_plans.front().services.begin(),
          compose_plans.front().services.end(),
          [](const naim::ComposeService& candidate) {
            return candidate.name == "app-app-model-plane-voice-asr";
          });
      const auto mount_it = std::find_if(
          service.volumes.begin(),
          service.volumes.end(),
          [](const naim::ComposeVolume& volume) {
            return volume.target == "/models/whisper/ggml-base.bin";
          });
      Expect(mount_it != service.volumes.end(),
             "app-model-plane: compose should include model mount");
      Expect(mount_it->read_only, "app-model-plane: model mount should be read-only");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("apps").at(1).contains("models"),
             "app-model-plane: projector should preserve app models");
      Expect(!projected.at("apps").at(1).value("env", json::object()).contains("WHISPER_MODEL_PATH"),
             "app-model-plane: projector should not duplicate generated model env");
      std::cout << "ok: app-model-plane" << '\n';
    }

    {
      const json voice_listener_plane{
          {"version", 2},
          {"plane_name", "voice-listener-plane"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-voice-listener"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"infer", {{"replicas", 1}}},
          {"app",
           {{"enabled", true},
            {"image", "example/app:dev"},
            {"env", {{"APP_MODE", "voice-test"}}}}},
          {"features",
           {{"voice_listener",
             {{"enabled", true},
              {"wake_phrase", "Hey Naim"},
              {"language", "auto"},
              {"model",
               {{"name", "whisper"},
                {"source",
                 {{"type", "library"},
                  {"path", "/models/whisper/ggml-base.bin"},
                  {"node", "store01"},
                  {"paths", json::array({"/models/whisper/ggml-base.bin"})}}},
                {"mount_path", "/models/whisper/ggml-base.bin"},
                {"env", "WHISPER_MODEL_PATH"},
                {"required", true}}}}}}}
      };
      const auto state = RenderValid(voice_listener_plane, "voice-listener-plane");
      for (const json& start : {json{{"type", "script"}}, json{{"type", "command"}}, json("x")}) {
        auto invalid = voice_listener_plane;
        invalid["features"]["voice_listener"]["start"] = start;
        ExpectInvalid(invalid, "voice-listener-start-" + start.dump());
      }
      const auto voice = FindInstance(state, "voice-module-voice-listener-plane");
      Expect(voice.role == naim::InstanceRole::VoiceModule,
             "voice-listener-plane: voice module role mismatch");
      Expect(voice.shared_disk_name == state.plane_shared_disk_name,
             "voice-listener-plane: voice module should mount plane shared disk");
      Expect(voice.environment.at("NAIM_VOICE_LISTENER_WAKE_PHRASE") == "Hey Naim",
             "voice-listener-plane: wake phrase env mismatch");
      Expect(voice.environment.at("NAIM_VOICE_MODULE_RUNTIME_STATUS_PATH") ==
                 "/naim/private/voice-module-runtime-status.json",
             "voice-listener-plane: voice module runtime status path mismatch");
      Expect(voice.app_model_mounts.size() == 1,
             "voice-listener-plane: voice module should mount whisper model");
      const auto app = FindInstance(state, "app-voice-listener-plane");
      Expect(app.environment.at("NAIM_VOICE_LISTENER_BASE") ==
                 "http://voice-module-voice-listener-plane:18140/v1",
             "voice-listener-plane: primary app should receive voice feature base");
      Expect(app.environment.at("APP_MODE") == "voice-test",
             "voice-listener-plane: primary app should preserve explicit app env");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("features").at("voice_listener").at("wake_phrase") == "Hey Naim",
             "voice-listener-plane: projector should preserve wake phrase");
      std::cout << "ok: voice-listener-plane" << '\n';
    }

    {
      const json gpu_voice_listener_plane{
          {"version", 2},
          {"plane_name", "gpu-voice-listener-plane"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-gpu-voice-listener"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 2}}},
          {"placement", {{"execution_node", "local-hostd"}}},
          {"infer", {{"replicas", 1}}},
          {"worker", {{"gpu_devices", json::array({"0", "1"})}}},
          {"app", {{"enabled", true}, {"image", "example/app:dev"}}},
          {"features",
           {{"voice_listener",
             {{"enabled", true},
              {"wake_phrase", "Hey Naim"},
              {"model",
               {{"name", "whisper"},
                {"source",
                 {{"type", "library"},
                  {"path", "/models/whisper/ggml-base.bin"}}},
                {"mount_path", "/models/whisper/ggml-base.bin"},
                {"env", "WHISPER_MODEL_PATH"},
                {"required", true}}}}}}},
          {"resources",
           {{"worker",
             {{"share_mode", "shared"}, {"gpu_fraction", 0.7}, {"memory_cap_mb", 16384}}},
            {"voice_module",
             {{"gpu_enabled", true},
              {"share_mode", "shared"},
              {"gpu_fraction", 0.2},
              {"memory_cap_mb", 4096}}}}},
      };
      const auto state = RenderValid(gpu_voice_listener_plane, "gpu-voice-listener-plane");
      const auto voice = FindInstance(state, "voice-module-gpu-voice-listener-plane");
      Expect(voice.node_name == "local-hostd",
             "gpu-voice-listener-plane: voice module should colocate with a GPU worker");
      Expect(voice.gpu_device == std::optional<std::string>("0"),
             "gpu-voice-listener-plane: voice module should choose a worker GPU deterministically");
      Expect(voice.share_mode == naim::GpuShareMode::Shared,
             "gpu-voice-listener-plane: voice module should use shared GPU mode");
      Expect(voice.gpu_fraction == 0.2,
             "gpu-voice-listener-plane: voice module gpu_fraction mismatch");
      Expect(voice.memory_cap_mb == std::optional<int>(4096),
             "gpu-voice-listener-plane: voice module memory cap mismatch");
      const auto compose_plans = naim::BuildNodeComposePlans(state, {});
      const auto& service = *std::find_if(
          compose_plans.front().services.begin(),
          compose_plans.front().services.end(),
          [](const naim::ComposeService& candidate) {
            return candidate.name == "voice-module-gpu-voice-listener-plane";
          });
      Expect(service.use_nvidia_runtime,
             "gpu-voice-listener-plane: compose should enable nvidia runtime for voice");
      Expect(service.gpu_device == std::optional<std::string>("0"),
             "gpu-voice-listener-plane: compose voice gpu_device mismatch");
      Expect(service.environment.at("NVIDIA_VISIBLE_DEVICES") == "0",
             "gpu-voice-listener-plane: compose should expose selected voice GPU");
      Expect(std::find(service.security_opts.begin(),
                       service.security_opts.end(),
                       "apparmor=naim-gpu-runtime") != service.security_opts.end(),
             "gpu-voice-listener-plane: GPU services should use the constrained CUDA profile");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      Expect(projected.at("resources").at("voice_module").at("gpu_enabled") == true,
             "gpu-voice-listener-plane: projector should preserve voice GPU enablement");
      Expect(projected.at("resources").at("voice_module").at("gpu_fraction") == 0.2,
             "gpu-voice-listener-plane: projector should preserve voice GPU fraction");
      std::cout << "ok: gpu-voice-listener-plane" << '\n';
    }

    {
      const json voice_maker_plane{
          {"version", 2},
          {"plane_name", "voice-maker-plane"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-voice-maker"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 1}}},
          {"placement", {{"execution_node", "local-hostd"}}},
          {"worker", {{"gpu_device", "0"}}},
          {"infer", {{"replicas", 1}}},
          {"app", {{"enabled", true}, {"image", "example/app:dev"}}},
          {"features",
           {{"voice_maker",
             {{"enabled", true},
              {"language", "ru"},
              {"model",
               {{"name", "qwen3-tts"},
                {"source",
                 {{"type", "library"},
                  {"path", "/models/tts/qwen3-tts"},
                  {"node", "store01"},
                  {"paths", json::array({"/models/tts/qwen3-tts"})}}},
                {"mount_path", "/models/qwen3-tts"},
                {"env", "QWEN3_TTS_MODEL_PATH"},
                {"required", true}}}}}}},
          {"resources",
           {{"voice_maker",
             {{"gpu_enabled", true},
              {"share_mode", "shared"},
              {"gpu_fraction", 0.25},
              {"memory_cap_mb", 4096}}}}},
      };
      const auto state = RenderValid(voice_maker_plane, "voice-maker-plane");
      for (const json& start : {json{{"type", "script"}}, json{{"type", "command"}}, json("x")}) {
        auto invalid = voice_maker_plane;
        invalid["features"]["voice_maker"]["start"] = start;
        ExpectInvalid(invalid, "voice-maker-start-" + start.dump());
      }
      const auto voice = FindInstance(state, "voice-maker-voice-maker-plane");
      Expect(voice.role == naim::InstanceRole::VoiceMaker,
             "voice-maker-plane: voice maker role mismatch");
      Expect(voice.node_name == "local-hostd",
             "voice-maker-plane: voice maker should colocate with a GPU worker");
      Expect(voice.gpu_device == std::optional<std::string>("0"),
             "voice-maker-plane: voice maker gpu device mismatch");
      Expect(voice.environment.at("NAIM_VOICE_MAKER_PORT") == "18150",
             "voice-maker-plane: voice maker port env mismatch");
      Expect(voice.environment.at("NAIM_VOICE_MAKER_PREWARM") == "1",
             "voice-maker-plane: voice maker prewarm env mismatch");
      Expect(voice.environment.at("NAIM_VOICE_MAKER_ENGINE") == "qwen3-tts-vllm-omni",
             "voice-maker-plane: Qwen3-TTS is the default engine");
      Expect(voice.environment.at("QWEN3_TTS_MODEL_PATH") == "/models/qwen3-tts",
             "voice-maker-plane: Qwen3-TTS model env mismatch");
      Expect(voice.environment.at("NAIM_VOICE_MAKER_LANGUAGE") == "ru" &&
                 voice.environment.at("NAIM_VOICE_MAKER_OUTPUT_FORMAT") == "pcm_s16le",
             "voice-maker-plane: language and output format env mismatch");
      Expect(std::none_of(voice.environment.begin(), voice.environment.end(),
                          [](const auto& item) { return item.first.starts_with("OMNIVOICE_"); }),
             "voice-maker-plane: removed OmniVoice settings must not be rendered");
      Expect(voice.app_model_mounts.size() == 1,
             "voice-maker-plane: voice maker should mount the Qwen3-TTS model");
      const auto app = FindInstance(state, "app-voice-maker-plane");
      Expect(app.environment.at("NAIM_VOICE_MAKER_BASE") ==
                 "http://voice-maker-voice-maker-plane:18150/v1",
             "voice-maker-plane: primary app should receive voice maker base");
      const auto projected = naim::DesiredStateV2Projector::Project(state);
      const auto& projected_voice = projected.at("features").at("voice_maker");
      const auto projected_env = projected_voice.value("env", json::object());
      bool projected_removed_setting = false;
      for (const auto& item : projected_env.items()) {
        projected_removed_setting |= item.key().starts_with("OMNIVOICE_");
      }
      Expect(!projected_voice.contains("instruct") &&
                 !projected_env.contains("NAIM_VOICE_MAKER_OUTPUT_FORMAT") &&
                 !projected_removed_setting,
             "voice-maker-plane: projector should not keep rendered or removed settings");
      auto omnivoice_plane = voice_maker_plane;
      omnivoice_plane["features"]["voice_maker"]["engine"] = "omnivoice";
      bool omnivoice_rejected = false;
      try {
        naim::DesiredStateV2Validator::ValidateOrThrow(omnivoice_plane);
      } catch (const std::exception&) {
        omnivoice_rejected = true;
      }
      Expect(omnivoice_rejected, "voice-maker-plane: the OmniVoice engine is no longer accepted");
      Expect(projected.at("resources").at("voice_maker").at("gpu_enabled") == true,
             "voice-maker-plane: projector should preserve voice maker GPU enablement");

      auto qwen_voice_maker_plane = voice_maker_plane;
      auto& qwen_feature =
          qwen_voice_maker_plane["features"]["voice_maker"];
      qwen_feature["engine"] = "qwen3-tts-vllm-omni";
      qwen_feature["model"]["name"] = "qwen3-tts";
      qwen_feature["model"]["source"]["path"] = "/models/tts/qwen3-tts";
      qwen_feature["model"]["mount_path"] = "/models/qwen3-tts";
      qwen_feature["model"]["env"] = "QWEN3_TTS_MODEL_PATH";
      qwen_feature["codec_chunk_frames"] = 8;
      qwen_feature["initial_codec_chunk_frames"] = 1;
      qwen_feature["codec_chunk_ramp"] = json::array({1, 2, 4, 8});
      qwen_feature["codec_left_context_frames"] = 72;
      qwen_feature["active_stream_window"] = 1;
      qwen_feature["max_num_seqs"] = 2;
      qwen_feature["prewarm_profile"] = "representative";
      qwen_feature["stage_kv_cache_memory_mb"] = {{"0", 2560}};
      const auto qwen_state =
          RenderValid(qwen_voice_maker_plane, "qwen-voice-maker-plane");
      const auto qwen_voice =
          FindInstance(qwen_state, "voice-maker-voice-maker-plane");
      Expect(qwen_voice.environment.at("QWEN3_TTS_TOTAL_GPU_MEMORY_UTILIZATION") ==
                 "0.250000",
             "qwen-voice-maker-plane: total GPU budget env mismatch");
      Expect(qwen_voice.environment.at("VLLM_USE_FLASHINFER_SAMPLER") == "0",
             "qwen-voice-maker-plane: incompatible FlashInfer sampler should be disabled");
      Expect(qwen_voice.environment.at("QWEN3_TTS_CODEC_CHUNK_FRAMES") == "8",
             "qwen-voice-maker-plane: codec chunk env mismatch");
      Expect(qwen_voice.environment.at("QWEN3_TTS_CODEC_CHUNK_RAMP") ==
                 "[1,2,4,8]",
             "qwen-voice-maker-plane: codec chunk ramp env mismatch");
      Expect(qwen_voice.environment.at("QWEN3_TTS_ACTIVE_STREAM_WINDOW") == "1",
             "qwen-voice-maker-plane: stream window env mismatch");
      Expect(qwen_voice.environment.at("QWEN3_TTS_MAX_NUM_SEQS") == "2",
             "qwen-voice-maker-plane: sequence limit env mismatch");
      Expect(qwen_voice.environment.at("QWEN3_TTS_STAGE_KV_CACHE_MEMORY_MB") ==
                 "{\"0\":2560}",
             "qwen-voice-maker-plane: stage KV cache env mismatch");
      Expect(qwen_voice.environment.at("NAIM_VOICE_MAKER_PREWARM_PROFILE") ==
                 "representative",
             "qwen-voice-maker-plane: prewarm profile env mismatch");
      std::cout << "ok: voice-maker-plane" << '\n';
    }

    {
      const json vllm_voice_single_gpu_plane{
          {"version", 2},
          {"plane_name", "vllm-voice-single-gpu"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "huggingface"}, {"ref", "Qwen/Qwen3.6-35B-A3B"}}},
               {"served_model_name", "qwen-vllm-voice"},
           }},
          {"runtime",
           {{"engine", "vllm"},
            {"distributed_backend", "mp"},
            {"workers", 2},
            {"tensor_parallel_size", 2},
            {"gpu_memory_utilization", 0.88}}},
          {"placement", {{"execution_node", "gpu01-bcc9"}}},
          {"worker", {{"gpu_device", "0"}}},
          {"features",
           {{"voice_listener",
             {{"enabled", true},
              {"wake_phrase", "Hey Maglev"},
              {"model",
               {{"name", "whisper"},
                {"source", {{"type", "library"}, {"path", "/models/whisper/ggml-base.bin"}}},
                {"mount_path", "/models/whisper/ggml-base.bin"},
                {"env", "WHISPER_MODEL_PATH"},
                {"required", true}}}}},
            {"voice_maker",
             {{"enabled", true},
              {"model",
               {{"name", "qwen3-tts"},
                {"source", {{"type", "library"}, {"path", "/models/tts/qwen3-tts"}}},
                {"mount_path", "/models/qwen3-tts"},
                {"env", "QWEN3_TTS_MODEL_PATH"},
                {"required", true}}}}}}},
          {"resources",
           {{"worker",
             {{"share_mode", "shared"}, {"gpu_fraction", 0.35}, {"memory_cap_mb", 49152}}},
            {"voice_module",
             {{"gpu_enabled", true},
              {"share_mode", "shared"},
              {"gpu_fraction", 0.1},
              {"memory_cap_mb", 8192}}},
            {"voice_maker",
             {{"gpu_enabled", true},
              {"share_mode", "shared"},
              {"gpu_fraction", 0.15},
              {"memory_cap_mb", 12288}}}}},
      };
      const auto state = RenderValid(vllm_voice_single_gpu_plane, "vllm-voice-single-gpu");
      Expect(state.inference.tensor_parallel_size == 1,
             "vllm-voice-single-gpu: tensor parallel size should be capped to the unique GPU count");
      Expect(std::abs(state.inference.gpu_memory_utilization - 0.7) < 1e-9,
             "vllm-voice-single-gpu: vLLM GPU utilization should reserve room for voice workloads");
      const auto first_worker = FindInstance(state, "worker-vllm-voice-single-gpu-a");
      const auto second_worker = FindInstance(state, "worker-vllm-voice-single-gpu-b");
      Expect(first_worker.share_mode == naim::GpuShareMode::Shared &&
                 second_worker.share_mode == naim::GpuShareMode::Shared,
             "vllm-voice-single-gpu: workers should soft-share with voice workloads");
      Expect(first_worker.gpu_fraction + second_worker.gpu_fraction + 0.25 <= 1.0 + 1e-9,
             "vllm-voice-single-gpu: worker fractions should fit after voice reservations");
      Expect(first_worker.labels.at("naim.resource.role") == "gpu-slot",
             "vllm-voice-single-gpu: vLLM worker should be marked as a GPU slot");
      // The controller adds the observed GPU inventory of the execution node.
      auto scheduled_state = state;
      scheduled_state.nodes.front().gpu_memory_mb = {{"0", 124546}};
      const auto scheduling_report = naim::EvaluateSchedulingPolicy(scheduled_state);
      Expect(scheduling_report.errors.empty(),
             "vllm-voice-single-gpu: normalized GPU sharing should satisfy scheduling policy");
      std::cout << "ok: vllm-voice-single-gpu" << '\n';
    }

    {
      const json multi_gpu_voice_plane{
          {"version", 2},
          {"plane_name", "multi-gpu-voice-spread"},
          {"plane_mode", "llm"},
          {"model",
           {
               {"source", {{"type", "local"}, {"path", "/models/qwen"}}},
               {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
               {"served_model_name", "qwen-multi-gpu-voice"},
           }},
          {"runtime",
           {{"engine", "llama.cpp"}, {"workers", 2}}},
          {"infer", {{"replicas", 1}}},
          {"placement", {{"execution_node", "buildhost"}}},
          {"worker", {{"gpu_devices", json::array({"0", "1"})}}},
          {"features",
           {{"voice_listener",
             {{"enabled", true},
              {"wake_phrase", "Hey Maglev"},
              {"model",
               {{"name", "whisper"},
                {"source", {{"type", "library"}, {"path", "/models/whisper/ggml-base.bin"}}},
                {"mount_path", "/models/whisper/ggml-base.bin"},
                {"env", "WHISPER_MODEL_PATH"},
                {"required", true}}}}},
            {"voice_maker",
             {{"enabled", true},
              {"model",
               {{"name", "qwen3-tts"},
                {"source", {{"type", "library"}, {"path", "/models/tts/qwen3-tts"}}},
                {"mount_path", "/models/qwen3-tts"},
                {"env", "QWEN3_TTS_MODEL_PATH"},
                {"required", true}}}}}}},
          {"resources",
           {{"worker",
             {{"share_mode", "shared"}, {"gpu_fraction", 0.8}, {"memory_cap_mb", 16384}}},
            {"voice_module",
             {{"gpu_enabled", true},
              {"share_mode", "shared"},
              {"gpu_fraction", 0.2},
              {"memory_cap_mb", 4096}}},
            {"voice_maker",
             {{"gpu_enabled", true},
              {"share_mode", "shared"},
              {"gpu_fraction", 0.25},
              {"memory_cap_mb", 4096}}}}},
      };
      const auto state = RenderValid(multi_gpu_voice_plane, "multi-gpu-voice-spread");
      const auto voice_listener = FindInstance(state, "voice-module-multi-gpu-voice-spread");
      const auto voice_maker = FindInstance(state, "voice-maker-multi-gpu-voice-spread");
      Expect(voice_listener.gpu_device.has_value() && voice_maker.gpu_device.has_value(),
             "multi-gpu-voice-spread: voice workloads should have GPU devices");
      Expect(*voice_listener.gpu_device != *voice_maker.gpu_device,
             "multi-gpu-voice-spread: voice workloads should spread to the least-loaded GPU");
      auto scheduled_state = state;
      scheduled_state.nodes.front().gpu_memory_mb = {{"0", 24576}, {"1", 24576}};
      const auto scheduling_report = naim::EvaluateSchedulingPolicy(scheduled_state);
      Expect(scheduling_report.errors.empty(),
             "multi-gpu-voice-spread: distributed voice sharing should satisfy scheduling policy");
      std::cout << "ok: multi-gpu-voice-spread" << '\n';
    }

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-voice-gpu-fraction"},
            {"plane_mode", "llm"},
            {"model",
             {{"source", {{"type", "local"}, {"path", "/models/qwen"}}},
              {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
              {"served_model_name", "qwen"}}},
            {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"infer", {{"replicas", 1}}},
            {"resources",
             {{"voice_module", {{"gpu_enabled", true}, {"share_mode", "exclusive"}, {"gpu_fraction", 0.25}}}}},
        },
        "bad-voice-gpu-fraction");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-voice-listener"},
            {"plane_mode", "llm"},
            {"model",
             {{"source", {{"type", "local"}, {"path", "/models/qwen"}}},
              {"materialization", {{"mode", "reference"}, {"local_path", "/models/qwen"}}},
              {"served_model_name", "qwen"}}},
            {"runtime", {{"engine", "llama.cpp"}, {"workers", 1}}},
            {"features", {{"voice_listener", {{"enabled", true}, {"wake_phrase", ""}}}}},
        },
        "bad-voice-listener");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "duplicate-app-names"},
            {"plane_mode", "compute"},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"apps",
             json::array(
                 {{{"name", "collector"}, {"enabled", true}, {"image", "example/app:dev"}},
                  {{"name", "collector"}, {"enabled", true}, {"image", "example/app:dev"}}})},
        },
        "duplicate-app-names");

    ExpectInvalid(
        json{
            {"version", 2},
            {"plane_name", "bad-app-model-source"},
            {"plane_mode", "compute"},
            {"runtime", {{"engine", "custom"}, {"workers", 1}}},
            {"app",
             {{"enabled", true},
              {"image", "example/app:dev"},
              {"models",
               json::array(
                   {{{"name", "whisper"},
                     {"source", {{"type", "url"}, {"path", "/models/ggml-base.bin"}}},
                     {"mount_path", "/models/whisper/ggml-base.bin"}}})}}},
        },
        "bad-app-model-source");

    return 0;

}
