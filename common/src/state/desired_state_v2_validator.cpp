#include "naim/state/desired_state_v2_validator.h"

#include "naim/runtime/draft_policy.h"
#include "naim/state/desired_state_v2_model_members.h"
#include "naim/state/plane_field_checks.h"
#include "naim/state/plane_service_name.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace naim {

namespace {

void ValidateEnvironmentNames(const nlohmann::json& service_json) {
  if (service_json.contains("env") && service_json.at("env").is_object()) {
    for (const auto& entry : service_json.at("env").items()) {
      if (!IsValidEnvName(entry.key()))
        throw std::runtime_error("desired-state v2 has an invalid environment variable name");
    }
  }
}

bool FieldEnabledByDefault(const nlohmann::json& service_json, bool default_value) {
  return service_json.value("enabled", default_value);
}

constexpr std::string_view kTurboQuantDefaultCacheTypeK = "turbo4";
constexpr std::string_view kTurboQuantDefaultCacheTypeV = "turbo4";
constexpr std::string_view kVllmTurboQuantDefaultKvCacheDtype = "turboquant_k8v4";

bool IsSupportedTurboQuantCacheType(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "f16",
      "turbo3",
      "turbo4",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsSupportedRuntimeEngine(const std::string& value) {
  return value == "llama.cpp" || value == "vllm";
}

bool IsSupportedDistributedBackend(
    const std::string& engine,
    const std::string& distributed_backend) {
  if (engine == "llama.cpp") {
    // llama.cpp planes are replicas: each replica runs llama-server on the GPUs
    // of its workers. Desired states stored before 2026-12-05 can still carry
    // the old values llama_rpc or local; they have no effect.
    return distributed_backend.empty() || distributed_backend == "llama_rpc" ||
           distributed_backend == "local";
  }
  if (engine == "vllm") {
    return distributed_backend == "mp" || distributed_backend == "ray" ||
           distributed_backend == "local";
  }
  return false;
}

bool IsSupportedVllmKvCacheDtype(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "auto",
      "fp8",
      "fp8_e4m3",
      "fp8_e5m2",
      "turboquant_3bit_nc",
      "turboquant_4bit_nc",
      "turboquant_k3v4_nc",
      "turboquant_k8v4",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsVllmTurboQuantKvCacheDtype(const std::string& value) {
  return value == "turboquant_3bit_nc" || value == "turboquant_4bit_nc" ||
         value == "turboquant_k3v4_nc" || value == "turboquant_k8v4";
}

bool IsSupportedVllmQuantization(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "",
      "auto",
      "fp8",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsSupportedVllmFp8ScalePolicy(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "disabled",
      "prefer",
      "required",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsSupportedVllmMoeBackend(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "auto",
      "aiter",
      "cutlass",
      "deep_gemm",
      "deep_gemm_mega_moe",
      "emulation",
      "flashinfer_b12x",
      "flashinfer_cutedsl",
      "triton",
      "triton_unfused",
      "flashinfer_cutlass",
      "flashinfer_trtllm",
      "flashinfer_all2allv",
      "deepep_high_throughput",
      "deepep_low_latency",
      "pplx",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsSupportedVllmGdnPrefillBackend(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "auto",
      "flashinfer",
      "triton",
      "cutedsl",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsSupportedVllmFlashinferSampler(const std::string& value) {
  static const std::set<std::string> kSupportedTypes = {
      "auto",
      "enabled",
      "disabled",
  };
  return kSupportedTypes.find(value) != kSupportedTypes.end();
}

bool IsAbsolutePath(const std::string& value) {
  return !value.empty() && value.front() == '/';
}

void ValidateGpuResourceBlock(
    const nlohmann::json& resources,
    const std::string& field_name,
    bool allow_enabled_flags) {
  if (!resources.is_object()) {
    throw std::runtime_error("desired-state v2 " + field_name + " must be an object");
  }
  if (allow_enabled_flags) {
    if (resources.contains("enabled") && !resources.at("enabled").is_boolean()) {
      throw std::runtime_error("desired-state v2 " + field_name + ".enabled must be a boolean");
    }
    if (resources.contains("gpu_enabled") && !resources.at("gpu_enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 " + field_name + ".gpu_enabled must be a boolean");
    }
  }
  if (resources.contains("share_mode")) {
    if (!resources.at("share_mode").is_string()) {
      throw std::runtime_error("desired-state v2 " + field_name + ".share_mode must be a string");
    }
    const std::string share_mode = resources.at("share_mode").get<std::string>();
    if (share_mode != "exclusive" && share_mode != "shared" && share_mode != "best-effort") {
      throw std::runtime_error(
          "desired-state v2 " + field_name +
          ".share_mode must be exclusive, shared, or best-effort");
    }
  }
  if (resources.contains("gpu_fraction")) {
    if (!resources.at("gpu_fraction").is_number()) {
      throw std::runtime_error(
          "desired-state v2 " + field_name + ".gpu_fraction must be a number");
    }
    const double gpu_fraction = resources.at("gpu_fraction").get<double>();
    if (gpu_fraction <= 0.0 || gpu_fraction > 1.0) {
      throw std::runtime_error(
          "desired-state v2 " + field_name + ".gpu_fraction must be in (0, 1]");
    }
  }
  const std::string share_mode = resources.value("share_mode", std::string{});
  if (share_mode == "exclusive" && resources.contains("gpu_fraction")) {
    const double gpu_fraction = resources.at("gpu_fraction").get<double>();
    if (std::abs(gpu_fraction - 1.0) > 1e-9) {
      throw std::runtime_error(
          "desired-state v2 " + field_name +
          ".gpu_fraction must be 1.0 when share_mode=exclusive");
    }
  }
  if (resources.contains("memory_cap_mb") &&
      (!resources.at("memory_cap_mb").is_number_integer() ||
       resources.at("memory_cap_mb").get<int>() <= 0)) {
    throw std::runtime_error(
        "desired-state v2 " + field_name + ".memory_cap_mb must be a positive integer");
  }
  if (resources.contains("priority") &&
      (!resources.at("priority").is_number_integer() || resources.at("priority").get<int>() < 0)) {
    throw std::runtime_error(
        "desired-state v2 " + field_name + ".priority must be a non-negative integer");
  }
  if (resources.contains("preemptible") && !resources.at("preemptible").is_boolean()) {
    throw std::runtime_error(
        "desired-state v2 " + field_name + ".preemptible must be a boolean");
  }
}

void ValidateVoiceListenerModel(const nlohmann::json& model) {
  if (!model.is_object()) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model must be an object");
  }
  if (!model.contains("source") || !model.at("source").is_object()) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.source must be an object");
  }
  const auto& source = model.at("source");
  if (source.value("type", std::string{}) != "library") {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.source.type must be library");
  }
  if (!IsAbsolutePath(source.value("path", std::string{}))) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.source.path must be an absolute path");
  }
  if (source.contains("paths")) {
    if (!source.at("paths").is_array()) {
      throw std::runtime_error("desired-state v2 features.voice_listener.model.source.paths must be an array");
    }
    for (const auto& path : source.at("paths")) {
      if (!path.is_string() || !IsAbsolutePath(path.get<std::string>())) {
        throw std::runtime_error("desired-state v2 features.voice_listener.model.source.paths items must be absolute paths");
      }
    }
  }
  if (source.contains("node") && !source.at("node").is_string()) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.source.node must be a string");
  }
  if (!IsAbsolutePath(model.value("mount_path", std::string{})) ||
      HasPlaneControl(model.at("mount_path").get<std::string>())) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.mount_path must be an absolute path");
  }
  if (model.contains("env") && !model.at("env").is_string()) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.env must be a string");
  }
  const std::string env_name = model.value("env", std::string("WHISPER_MODEL_PATH"));
  if (!env_name.empty() && !IsValidEnvName(env_name)) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.env must be a valid environment variable name");
  }
  if (model.contains("required") && !model.at("required").is_boolean()) {
    throw std::runtime_error("desired-state v2 features.voice_listener.model.required must be a boolean");
  }
}

void ValidateVoiceMakerModel(const nlohmann::json& model) {
  if (!model.is_object()) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model must be an object");
  }
  if (!model.contains("source") || !model.at("source").is_object()) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.source must be an object");
  }
  const auto& source = model.at("source");
  if (source.value("type", std::string{}) != "library") {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.source.type must be library");
  }
  if (!IsAbsolutePath(source.value("path", std::string{}))) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.source.path must be an absolute path");
  }
  if (source.contains("paths")) {
    if (!source.at("paths").is_array()) {
      throw std::runtime_error("desired-state v2 features.voice_maker.model.source.paths must be an array");
    }
    for (const auto& path : source.at("paths")) {
      if (!path.is_string() || !IsAbsolutePath(path.get<std::string>())) {
        throw std::runtime_error("desired-state v2 features.voice_maker.model.source.paths items must be absolute paths");
      }
    }
  }
  if (source.contains("node") && !source.at("node").is_string()) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.source.node must be a string");
  }
  if (!IsAbsolutePath(model.value("mount_path", std::string{})) ||
      HasPlaneControl(model.at("mount_path").get<std::string>())) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.mount_path must be an absolute path");
  }
  if (model.contains("env") && !model.at("env").is_string()) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.env must be a string");
  }
  const std::string env_name = model.value("env", std::string("QWEN3_TTS_MODEL_PATH"));
  if (!env_name.empty() && !IsValidEnvName(env_name)) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.env must be a valid environment variable name");
  }
  if (model.contains("required") && !model.at("required").is_boolean()) {
    throw std::runtime_error("desired-state v2 features.voice_maker.model.required must be a boolean");
  }
}

}  // namespace

void DesiredStateV2Validator::ValidateOrThrow(const nlohmann::json& value) {
  DesiredStateV2Validator(value).Validate();
}

void DesiredStateV2Validator::RequirePlaneMode(const nlohmann::json& value) {
  if (value.value("plane_mode", std::string("llm")).empty()) {
    throw std::runtime_error("desired-state v2 plane_mode must be 'llm' or 'compute'");
  }
}

DesiredStateV2Validator::DesiredStateV2Validator(const nlohmann::json& value) : value_(value) {}

void DesiredStateV2Validator::Validate() {
  ValidateTopLevel();
  ValidateModel();
  ValidateFeatures();
  ValidateRuntime();
  ValidateRemovedPlacementFields();
  ValidatePlacement();
  ValidateInfer();
  ValidateWorker();
  ValidateVoiceModuleResources();
  ValidateApp();
  ValidateSkills();
  ValidateInteraction();
  ValidateOffice();
  ValidateBrowsing();
  ValidateHooks();
  ValidateModelMembers();
  ValidateDistrict();
}

// `district` names the campus district of the plane: 1 to 64 bytes of text
// without control characters and without spaces at the ends.
void DesiredStateV2Validator::ValidateDistrict() const {
  if (!value_.contains("district")) {
    return;
  }
  const auto& district = value_.at("district");
  const std::string text = district.is_string() ? district.get<std::string>() : std::string{};
  const bool control = std::any_of(text.begin(), text.end(), [](char ch) {
    const auto byte = static_cast<unsigned char>(ch);
    return byte < 0x20 || byte == 0x7f;
  });
  if (!district.is_string() || text.empty() || text.size() > 64 || control ||
      text.front() == ' ' || text.back() == ' ') {
    throw std::runtime_error(
        "desired-state v2 district must be text of 1 to 64 bytes without control characters "
        "and without spaces at the ends");
  }
}

void DesiredStateV2Validator::ValidateModelMembers() const {
  const auto plane_name = value_.at("plane_name").get<std::string>();
  if (value_.contains("parent_plane")) {
    const auto& parent = value_.at("parent_plane");
    if (!parent.is_string() || parent.get<std::string>().empty() ||
        plane_name.rfind(parent.get<std::string>() + kModelMemberPlaneSeparator, 0) != 0) {
      throw std::runtime_error(
          "desired-state v2 parent_plane must name the plane that this member plane belongs to");
    }
    if (value_.contains("models")) {
      throw std::runtime_error("desired-state v2 member plane cannot list models");
    }
  }
  std::set<std::string> names{kPrimaryPlaneModelName};
  if (value_.contains("models")) {
    const auto& models = value_.at("models");
    if (!models.is_array() || models.empty() || models.size() > 8) {
      throw std::runtime_error("desired-state v2 models must be an array of one to eight entries");
    }
    if (value_.value("plane_mode", std::string("llm")) != "llm") {
      throw std::runtime_error("desired-state v2 models requires plane_mode=llm");
    }
    static const std::regex kModelName(R"(^[a-z0-9][a-z0-9-]{0,23}$)");
    static const std::set<std::string> kEntryFields{
        "name", "model", "runtime", "infer", "worker", "resources", "placement", "network"};
    for (const auto& entry : models) {
      if (!entry.is_object()) {
        throw std::runtime_error("desired-state v2 models entries must be objects");
      }
      for (const auto& [key, _] : entry.items()) {
        if (!kEntryFields.contains(key)) {
          throw std::runtime_error("desired-state v2 models entry has unsupported field '" + key +
                                   "'");
        }
      }
      const auto name = entry.value("name", std::string{});
      if (!std::regex_match(name, kModelName) || !names.insert(name).second) {
        throw std::runtime_error(
            "desired-state v2 models entry name must be unique, not 'primary', and match "
            "[a-z0-9][a-z0-9-]{0,23}");
      }
      if (ModelMemberPlaneName(plane_name, name).size() > 63) {
        throw std::runtime_error("desired-state v2 member plane name '" +
                                 ModelMemberPlaneName(plane_name, name) +
                                 "' is longer than 63 characters");
      }
      if (!entry.contains("model") || !entry.at("model").is_object()) {
        throw std::runtime_error("desired-state v2 models entry '" + name +
                                 "' requires a model object");
      }
      if (entry.contains("resources") &&
          (!entry.at("resources").is_object() || entry.at("resources").size() != 1 ||
           !entry.at("resources").contains("worker"))) {
        throw std::runtime_error("desired-state v2 models entry '" + name +
                                 "' resources may contain only worker");
      }
    }
    for (const auto& member : DeriveModelMemberDesiredStatesV2(value_)) {
      try {
        ValidateOrThrow(member);
      } catch (const std::exception& error) {
        throw std::runtime_error("desired-state v2 models entry '" +
                                 member.at("plane_name").get<std::string>() +
                                 "': " + error.what());
      }
    }
  }
  if (value_.contains("interaction") && value_.at("interaction").contains("profiles")) {
    for (const auto& [profile_name, profile] : value_.at("interaction").at("profiles").items()) {
      if (profile.is_object() && profile.contains("model") && profile.at("model").is_string() &&
          !names.contains(profile.at("model").get<std::string>()) &&
          !value_.contains("parent_plane")) {
        throw std::runtime_error("desired-state v2 interaction profile '" + profile_name +
                                 "' references unknown model '" +
                                 profile.at("model").get<std::string>() + "'");
      }
    }
  }
  if (value_.contains("interaction") && value_.at("interaction").is_object() &&
      value_.at("interaction").contains("model")) {
    throw std::runtime_error(
        "desired-state v2 interaction.model is allowed only in interaction profiles");
  }
}

void DesiredStateV2Validator::ValidateTopLevel() const {
  if (!value_.is_object()) {
    throw std::runtime_error("desired-state v2 must be a JSON object");
  }
  if (value_.value("version", 0) != 2) {
    throw std::runtime_error("desired-state v2 requires version=2");
  }
  const auto plane_name = value_.value("plane_name", std::string{});
  static const std::regex kPlaneNamePattern(R"(^[a-z0-9][a-z0-9-]{0,62}$)");
  if (!std::regex_match(plane_name, kPlaneNamePattern)) {
    throw std::runtime_error(
        "desired-state v2 plane_name must match [a-z0-9][a-z0-9-]{0,62}");
  }
  if (!value_.contains("runtime") || !value_.at("runtime").is_object()) {
    throw std::runtime_error("desired-state v2 requires runtime object");
  }
}

void DesiredStateV2Validator::ValidateModel() const {
  const std::string plane_mode = value_.value("plane_mode", std::string("llm"));
  if (!value_.contains("model")) {
    if (plane_mode == "llm") {
      throw std::runtime_error("desired-state v2 requires model for plane_mode=llm");
    }
    return;
  }
  if (!value_.at("model").is_object()) {
    throw std::runtime_error("desired-state v2 model must be an object");
  }

  const auto& model = value_.at("model");
  if (!model.contains("source") || !model.at("source").is_object()) {
    throw std::runtime_error("desired-state v2 model requires source object");
  }
  const auto& source = model.at("source");
  const std::string source_type = source.value("type", "");
  if (source_type.empty()) {
    throw std::runtime_error("desired-state v2 model.source requires type");
  }
  if ((source_type == "catalog" || source_type == "huggingface" ||
       source_type == "library") &&
      source.value("ref", std::string{}).empty()) {
    throw std::runtime_error(
        "desired-state v2 model.source.ref is required for catalog/huggingface/library models");
  }
  if (source_type == "url" && source.value("url", std::string{}).empty()) {
    if (!source.contains("urls") || !source.at("urls").is_array() || source.at("urls").empty()) {
      throw std::runtime_error(
          "desired-state v2 url model requires source.url or non-empty source.urls");
    }
  }
  if (source_type == "local" && source.value("path", std::string{}).empty() &&
      source.value("ref", std::string{}).empty()) {
    throw std::runtime_error(
        "desired-state v2 local model requires source.path or source.ref");
  }
  if (plane_mode == "llm" && model.value("served_model_name", std::string{}).empty()) {
    throw std::runtime_error("desired-state v2 LLM model requires served_model_name");
  }
  if (model.contains("materialization") && model.at("materialization").is_object()) {
    const auto& materialization = model.at("materialization");
    const std::string mode = materialization.value("mode", std::string{});
    if (materialization.value("mode", std::string{}) == "reference" &&
        materialization.value("local_path", std::string{}).empty() &&
        source.value("path", std::string{}).empty()) {
      throw std::runtime_error(
          "desired-state v2 reference materialization requires local_path or source.path");
    }
    if (mode == "prepare_on_worker") {
      if (source_type != "library" && source_type != "local") {
        throw std::runtime_error(
            "desired-state v2 prepare_on_worker requires library or local model source");
      }
      if (materialization.value("source_node_name", std::string{}).empty()) {
        throw std::runtime_error(
            "desired-state v2 prepare_on_worker requires materialization.source_node_name");
      }
      if (!materialization.contains("source_paths") ||
          !materialization.at("source_paths").is_array() ||
          materialization.at("source_paths").empty()) {
        throw std::runtime_error(
            "desired-state v2 prepare_on_worker requires non-empty materialization.source_paths");
      }
    }
    if (materialization.contains("writeback") &&
        !materialization.at("writeback").is_object()) {
      throw std::runtime_error(
          "desired-state v2 model.materialization.writeback must be an object");
    }
  }
}

void DesiredStateV2Validator::ValidateFeatures() const {
  if (value_.contains("knowledge")) {
    if (!value_.at("knowledge").is_object()) {
      throw std::runtime_error("desired-state v2 knowledge must be an object");
    }
    const auto& knowledge = value_.at("knowledge");
    if (knowledge.contains("enabled") && !knowledge.at("enabled").is_boolean()) {
      throw std::runtime_error("desired-state v2 knowledge.enabled must be a boolean");
    }
    if (knowledge.contains("service_id") && !knowledge.at("service_id").is_string()) {
      throw std::runtime_error("desired-state v2 knowledge.service_id must be a string");
    }
    if (knowledge.contains("selection_mode") &&
        !knowledge.at("selection_mode").is_string()) {
      throw std::runtime_error("desired-state v2 knowledge.selection_mode must be a string");
    }
    if (knowledge.value("selection_mode", std::string("latest")) != "latest") {
      throw std::runtime_error("desired-state v2 knowledge.selection_mode supports latest only");
    }
    if (knowledge.contains("selected_knowledge_ids") &&
        !knowledge.at("selected_knowledge_ids").is_array()) {
      throw std::runtime_error(
          "desired-state v2 knowledge.selected_knowledge_ids must be an array");
    }
    if (knowledge.contains("selected_knowledge_ids")) {
      for (const auto& item : knowledge.at("selected_knowledge_ids")) {
        if (!item.is_string()) {
          throw std::runtime_error(
              "desired-state v2 knowledge.selected_knowledge_ids entries must be strings");
        }
      }
    }
    if (knowledge.contains("context_policy") &&
        !knowledge.at("context_policy").is_object()) {
      throw std::runtime_error("desired-state v2 knowledge.context_policy must be an object");
    }
    if (knowledge.contains("context_policy")) {
      const auto& policy = knowledge.at("context_policy");
      if (policy.contains("include_graph") && !policy.at("include_graph").is_boolean()) {
        throw std::runtime_error(
            "desired-state v2 knowledge.context_policy.include_graph must be a boolean");
      }
      if (policy.contains("max_graph_depth") &&
          (!policy.at("max_graph_depth").is_number_integer() ||
           policy.at("max_graph_depth").get<int>() < 0 ||
           policy.at("max_graph_depth").get<int>() > 2)) {
        throw std::runtime_error(
            "desired-state v2 knowledge.context_policy.max_graph_depth must be 0..2");
      }
      if (policy.contains("token_budget") &&
          (!policy.at("token_budget").is_number_integer() ||
           policy.at("token_budget").get<int>() <= 0)) {
        throw std::runtime_error(
            "desired-state v2 knowledge.context_policy.token_budget must be positive");
      }
    }
    if (knowledge.value("enabled", false) &&
        value_.value("plane_mode", std::string("llm")) != "llm") {
      throw std::runtime_error("desired-state v2 knowledge requires plane_mode=llm");
    }
  }
  if (!value_.contains("features")) {
    return;
  }
  RequireObject("features");
  const auto& features = value_.at("features");
  const std::string plane_mode = value_.value("plane_mode", std::string("llm"));
  if (features.contains("maglev_service")) {
    if (!features.at("maglev_service").is_object()) {
      throw std::runtime_error("desired-state v2 features.maglev_service must be an object");
    }
    const auto& maglev_service = features.at("maglev_service");
    if (maglev_service.contains("enabled") && !maglev_service.at("enabled").is_boolean()) {
      throw std::runtime_error("desired-state v2 features.maglev_service.enabled must be a boolean");
    }
    if (maglev_service.contains("image") && !maglev_service.at("image").is_string()) {
      throw std::runtime_error("desired-state v2 features.maglev_service.image must be a string");
    }
    if (maglev_service.contains("command") && !maglev_service.at("command").is_string()) {
      throw std::runtime_error("desired-state v2 features.maglev_service.command must be a string");
    }
    if (maglev_service.contains("model_base_url") &&
        !maglev_service.at("model_base_url").is_string()) {
      throw std::runtime_error("desired-state v2 features.maglev_service.model_base_url must be a string");
    }
    if (maglev_service.contains("ttl_seconds") &&
        (!maglev_service.at("ttl_seconds").is_number_integer() ||
         maglev_service.at("ttl_seconds").get<int>() <= 0)) {
      throw std::runtime_error("desired-state v2 features.maglev_service.ttl_seconds must be a positive integer");
    }
    if (maglev_service.value("enabled", false) && plane_mode != "llm") {
      throw std::runtime_error("desired-state v2 features.maglev_service requires plane_mode=llm");
    }
  }
  if (features.contains("voice_listener")) {
    if (!features.at("voice_listener").is_object()) {
      throw std::runtime_error("desired-state v2 features.voice_listener must be an object");
    }
    const auto& voice_listener = features.at("voice_listener");
    if (voice_listener.contains("enabled") && !voice_listener.at("enabled").is_boolean()) {
      throw std::runtime_error("desired-state v2 features.voice_listener.enabled must be a boolean");
    }
    ValidateStartBlock(voice_listener, "features.voice_listener");
    const bool enabled = voice_listener.value("enabled", false);
    if (voice_listener.contains("wake_phrase") && !voice_listener.at("wake_phrase").is_string()) {
      throw std::runtime_error("desired-state v2 features.voice_listener.wake_phrase must be a string");
    }
    if (voice_listener.contains("language") && !voice_listener.at("language").is_string()) {
      throw std::runtime_error("desired-state v2 features.voice_listener.language must be a string");
    }
    if (voice_listener.contains("image") && !voice_listener.at("image").is_string()) {
      throw std::runtime_error("desired-state v2 features.voice_listener.image must be a string");
    }
    if (enabled) {
      if (plane_mode != "llm") {
        throw std::runtime_error("desired-state v2 features.voice_listener requires plane_mode=llm");
      }
      if (voice_listener.value("wake_phrase", std::string("Hey Naim")).empty()) {
        throw std::runtime_error("desired-state v2 features.voice_listener.wake_phrase must be non-empty");
      }
      if (!voice_listener.contains("model")) {
        throw std::runtime_error("desired-state v2 features.voice_listener requires model when enabled");
      }
      ValidateVoiceListenerModel(voice_listener.at("model"));
    } else if (voice_listener.contains("model")) {
      ValidateVoiceListenerModel(voice_listener.at("model"));
    }
  }
  if (features.contains("turboquant")) {
    if (!features.at("turboquant").is_object()) {
      throw std::runtime_error("desired-state v2 features.turboquant must be an object");
    }
    const auto& turboquant = features.at("turboquant");
    const bool enabled = turboquant.value("enabled", false);
    if (turboquant.contains("cache_type_k") && !turboquant.at("cache_type_k").is_string() &&
        !turboquant.at("cache_type_k").is_null()) {
      throw std::runtime_error(
          "desired-state v2 features.turboquant.cache_type_k must be a string");
    }
    if (turboquant.contains("cache_type_v") && !turboquant.at("cache_type_v").is_string() &&
        !turboquant.at("cache_type_v").is_null()) {
      throw std::runtime_error(
          "desired-state v2 features.turboquant.cache_type_v must be a string");
    }
    if (enabled) {
      const auto& runtime = value_.at("runtime");
      bool any_vulkan = runtime.value("gpu_backend", std::string("cuda")) == "vulkan";
      if (runtime.contains("gpu_backend_by_node") &&
          runtime.at("gpu_backend_by_node").is_object()) {
        for (const auto& backend : runtime.at("gpu_backend_by_node")) {
          any_vulkan = any_vulkan || (backend.is_string() && backend == "vulkan");
        }
      }
      if (any_vulkan) {
        throw std::runtime_error(
            "Vulkan inference images require the default llama.cpp runtime "
            "flavor");
      }
      const std::string engine = runtime.value("engine", std::string{});
      if (plane_mode != "llm" || (engine != "llama.cpp" && engine != "vllm")) {
        throw std::runtime_error(
            "desired-state v2 features.turboquant requires plane_mode=llm with "
            "runtime.engine=llama.cpp or runtime.engine=vllm");
      }
      const std::string cache_type_k = turboquant.value(
          "cache_type_k",
          std::string(kTurboQuantDefaultCacheTypeK));
      const std::string cache_type_v = turboquant.value(
          "cache_type_v",
          std::string(kTurboQuantDefaultCacheTypeV));
      if (!IsSupportedTurboQuantCacheType(cache_type_k)) {
        throw std::runtime_error(
            "desired-state v2 features.turboquant.cache_type_k has unsupported value");
      }
      if (!IsSupportedTurboQuantCacheType(cache_type_v)) {
        throw std::runtime_error(
            "desired-state v2 features.turboquant.cache_type_v has unsupported value");
      }
    }
  }
  if (features.contains("context_compression")) {
    if (!features.at("context_compression").is_object()) {
      throw std::runtime_error(
          "desired-state v2 features.context_compression must be an object");
    }
    const auto& context_compression = features.at("context_compression");
    const bool enabled = context_compression.value("enabled", false);
    if (context_compression.contains("mode") &&
        !context_compression.at("mode").is_string() &&
        !context_compression.at("mode").is_null()) {
      throw std::runtime_error(
          "desired-state v2 features.context_compression.mode must be a string");
    }
    if (context_compression.contains("target") &&
        !context_compression.at("target").is_string() &&
        !context_compression.at("target").is_null()) {
      throw std::runtime_error(
          "desired-state v2 features.context_compression.target must be a string");
    }
    if (context_compression.contains("memory_priority") &&
        !context_compression.at("memory_priority").is_string() &&
        !context_compression.at("memory_priority").is_null()) {
      throw std::runtime_error(
          "desired-state v2 features.context_compression.memory_priority must be a string");
    }
    if (enabled && plane_mode != "llm") {
      throw std::runtime_error(
          "desired-state v2 features.context_compression requires plane_mode=llm");
    }
    const std::string mode =
        context_compression.value("mode", std::string("auto"));
    const std::string target =
        context_compression.value("target", std::string("dialog_and_knowledge"));
    const std::string memory_priority =
        context_compression.value("memory_priority", std::string("balanced"));
    if (mode != "auto") {
      throw std::runtime_error(
          "desired-state v2 features.context_compression.mode supports auto only");
    }
    if (target != "dialog_and_knowledge") {
      throw std::runtime_error(
          "desired-state v2 features.context_compression.target supports dialog_and_knowledge only");
    }
    if (memory_priority != "balanced") {
      throw std::runtime_error(
          "desired-state v2 features.context_compression.memory_priority supports balanced only");
    }
  }
  if (features.contains("tool_disclosure")) {
    const auto& value = features.at("tool_disclosure");
    if (!value.is_object() ||
        (value.contains("enabled") && !value.at("enabled").is_boolean()) ||
        (value.contains("minimum_schema_bytes") && !value.at("minimum_schema_bytes").is_number_integer())) {
      throw std::runtime_error("desired-state v2 features.tool_disclosure has invalid fields");
    }
    const int minimum = value.value("minimum_schema_bytes", 12288);
    if (minimum < 1024 || minimum > 1048576) {
      throw std::runtime_error("desired-state v2 features.tool_disclosure.minimum_schema_bytes is out of range");
    }
    if (value.value("enabled", false) && plane_mode != "llm") {
      throw std::runtime_error("desired-state v2 features.tool_disclosure requires plane_mode=llm");
    }
  }
  if (features.contains("secured_connection")) {
    if (!features.at("secured_connection").is_object()) {
      throw std::runtime_error(
          "desired-state v2 features.secured_connection must be an object");
    }
    const auto& secured_connection = features.at("secured_connection");
    if (secured_connection.contains("enabled") &&
        !secured_connection.at("enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 features.secured_connection.enabled must be a boolean");
    }
    if (secured_connection.contains("user_ids") &&
        !secured_connection.at("user_ids").is_array()) {
      throw std::runtime_error(
          "desired-state v2 features.secured_connection.user_ids must be an array");
    }
    std::set<std::string> user_ids;
    if (secured_connection.contains("user_ids")) {
      for (const auto& item : secured_connection.at("user_ids")) {
        if (!item.is_string() || item.get<std::string>().empty()) {
          throw std::runtime_error(
              "desired-state v2 features.secured_connection.user_ids entries must be non-empty strings");
        }
        if (!user_ids.insert(item.get<std::string>()).second) {
          throw std::runtime_error(
              "desired-state v2 features.secured_connection.user_ids entries must be unique");
        }
      }
    }
    if (secured_connection.value("enabled", false) && user_ids.empty()) {
      throw std::runtime_error(
          "desired-state v2 features.secured_connection requires at least one user_id when enabled");
    }
  }
  if (features.contains("voice_maker")) {
    if (!features.at("voice_maker").is_object()) {
      throw std::runtime_error("desired-state v2 features.voice_maker must be an object");
    }
    const auto& voice_maker = features.at("voice_maker");
    if (voice_maker.contains("enabled") && !voice_maker.at("enabled").is_boolean()) {
      throw std::runtime_error("desired-state v2 features.voice_maker.enabled must be a boolean");
    }
    if (voice_maker.contains("prewarm") && !voice_maker.at("prewarm").is_boolean()) {
      throw std::runtime_error("desired-state v2 features.voice_maker.prewarm must be a boolean");
    }
    if (voice_maker.contains("prewarm_profile")) {
      if (!voice_maker.at("prewarm_profile").is_string()) {
        throw std::runtime_error(
            "desired-state v2 features.voice_maker.prewarm_profile must be a string");
      }
      const auto profile = voice_maker.at("prewarm_profile").get<std::string>();
      if (profile != "short" && profile != "representative") {
        throw std::runtime_error(
            "desired-state v2 features.voice_maker.prewarm_profile must be short or representative");
      }
    }
    ValidateStartBlock(voice_maker, "features.voice_maker");
    const bool enabled = voice_maker.value("enabled", false);
    if (voice_maker.contains("engine")) {
      if (!voice_maker.at("engine").is_string()) {
        throw std::runtime_error("desired-state v2 features.voice_maker.engine must be a string");
      }
      const auto engine = voice_maker.at("engine").get<std::string>();
      if (engine != "qwen3-tts-vllm-omni") {
        throw std::runtime_error(
            "desired-state v2 features.voice_maker.engine must be qwen3-tts-vllm-omni");
      }
    }
    if (voice_maker.contains("language") && !voice_maker.at("language").is_string()) {
      throw std::runtime_error("desired-state v2 features.voice_maker.language must be a string");
    }
    if (voice_maker.contains("voice_profile") &&
        (!voice_maker.at("voice_profile").is_string() ||
         voice_maker.at("voice_profile").get<std::string>().empty())) {
      throw std::runtime_error(
          "desired-state v2 features.voice_maker.voice_profile must be a non-empty string");
    }
    if (voice_maker.contains("supported_languages")) {
      if (!voice_maker.at("supported_languages").is_array() ||
          voice_maker.at("supported_languages").empty()) {
        throw std::runtime_error(
            "desired-state v2 features.voice_maker.supported_languages must be a non-empty array");
      }
      for (const auto& language : voice_maker.at("supported_languages")) {
        if (!language.is_string() || language.get<std::string>().empty()) {
          throw std::runtime_error(
              "desired-state v2 features.voice_maker.supported_languages items must be non-empty strings");
        }
      }
    }
    const auto require_positive_voice_integer = [&](const char* field, int maximum) {
      if (!voice_maker.contains(field)) {
        return;
      }
      if (!voice_maker.at(field).is_number_integer()) {
        throw std::runtime_error(
            std::string("desired-state v2 features.voice_maker.") + field +
            " must be an integer");
      }
      const auto value = voice_maker.at(field).get<int>();
      if (value < 1 || value > maximum) {
        throw std::runtime_error(
            std::string("desired-state v2 features.voice_maker.") + field +
            " is outside the supported range");
      }
    };
    require_positive_voice_integer("codec_chunk_frames", 100);
    require_positive_voice_integer("initial_codec_chunk_frames", 100);
    require_positive_voice_integer("codec_left_context_frames", 4096);
    require_positive_voice_integer("active_stream_window", 16);
    require_positive_voice_integer("max_num_seqs", 128);
    if (voice_maker.contains("codec_chunk_ramp")) {
      if (!voice_maker.at("codec_chunk_ramp").is_array() ||
          voice_maker.at("codec_chunk_ramp").empty()) {
        throw std::runtime_error(
            "desired-state v2 features.voice_maker.codec_chunk_ramp must be a non-empty array");
      }
      const auto steady_frames =
          voice_maker.value("codec_chunk_frames", 8);
      for (const auto& frames : voice_maker.at("codec_chunk_ramp")) {
        if (!frames.is_number_integer() || frames.get<int>() < 1 ||
            frames.get<int>() > steady_frames) {
          throw std::runtime_error(
              "desired-state v2 features.voice_maker.codec_chunk_ramp values must be positive and not exceed codec_chunk_frames");
        }
      }
    }
    if (voice_maker.contains("stage_kv_cache_memory_mb")) {
      const auto& limits = voice_maker.at("stage_kv_cache_memory_mb");
      if (!limits.is_object()) {
        throw std::runtime_error(
            "desired-state v2 features.voice_maker.stage_kv_cache_memory_mb must be an object");
      }
      for (const auto& [stage_id, value] : limits.items()) {
        const auto digit = [](unsigned char ch) { return std::isdigit(ch) != 0; };
        if (stage_id.empty() || !std::all_of(stage_id.begin(), stage_id.end(), digit) ||
            !value.is_number_integer() || value.get<int>() < 256 ||
            value.get<int>() > 65536) {
          throw std::runtime_error(
              "desired-state v2 features.voice_maker.stage_kv_cache_memory_mb requires numeric stage keys and values from 256 to 65536 MiB");
        }
      }
    }
    if (voice_maker.contains("codec_chunk_frames") &&
        voice_maker.contains("initial_codec_chunk_frames") &&
        voice_maker.at("initial_codec_chunk_frames").get<int>() >
            voice_maker.at("codec_chunk_frames").get<int>()) {
      throw std::runtime_error(
          "desired-state v2 features.voice_maker.initial_codec_chunk_frames "
          "must not exceed codec_chunk_frames");
    }
    if (voice_maker.contains("format") && !voice_maker.at("format").is_string()) {
      throw std::runtime_error("desired-state v2 features.voice_maker.format must be a string");
    }
    if (voice_maker.contains("image") && !voice_maker.at("image").is_string()) {
      throw std::runtime_error("desired-state v2 features.voice_maker.image must be a string");
    }
    if (enabled) {
      if (plane_mode != "llm") {
        throw std::runtime_error("desired-state v2 features.voice_maker requires plane_mode=llm");
      }
      if (!voice_maker.contains("model")) {
        throw std::runtime_error("desired-state v2 features.voice_maker requires model when enabled");
      }
      ValidateVoiceMakerModel(voice_maker.at("model"));
    } else if (voice_maker.contains("model")) {
      ValidateVoiceMakerModel(voice_maker.at("model"));
    }
  }
}

void DesiredStateV2Validator::ValidateRuntime() const {
  const auto& runtime = value_.at("runtime");
  const std::string plane_mode = value_.value("plane_mode", std::string("llm"));
  if (runtime.value("engine", std::string{}).empty()) {
    throw std::runtime_error("desired-state v2 runtime requires engine");
  }
  if (!runtime.contains("workers") || !runtime.at("workers").is_number_integer() ||
      runtime.at("workers").get<int>() <= 0) {
    throw std::runtime_error("desired-state v2 runtime.workers must be a positive integer");
  }
  const std::string engine = runtime.value("engine", std::string{});
  const std::string gpu_backend =
      runtime.value("gpu_backend", std::string("cuda"));
  if (gpu_backend != "cpu" && gpu_backend != "cuda" && gpu_backend != "rocm" &&
      gpu_backend != "vulkan")
    throw std::runtime_error(
        "runtime.gpu_backend must be cpu, cuda, rocm or vulkan");
  if (gpu_backend == "vulkan" && engine != "llama.cpp")
    throw std::runtime_error(
        "Vulkan inference requires the llama.cpp GGUF runtime");
  const auto is_backend = [](const std::string& backend) {
    return backend == "cpu" || backend == "cuda" || backend == "rocm" || backend == "vulkan";
  };
  for (const char* section : {"infer", "worker"}) {
    if (!value_.contains(section) || !value_.at(section).is_object() ||
        !value_.at(section).contains("backend_images"))
      continue;
    const auto& images = value_.at(section).at("backend_images");
    const std::string field = std::string(section) + ".backend_images";
    if (!images.is_object())
      throw std::runtime_error(field + " must be an object");
    for (const auto& [backend, image] : images.items()) {
      if (!is_backend(backend))
        throw std::runtime_error(field + " keys must be cpu, cuda, rocm or vulkan");
      if (!image.is_string() || image.get<std::string>().empty())
        throw std::runtime_error(field + "." + backend + " must be a non-empty string");
    }
  }
  if (runtime.contains("gpu_backend_by_node")) {
    const auto& by_node = runtime.at("gpu_backend_by_node");
    if (!by_node.is_object())
      throw std::runtime_error("runtime.gpu_backend_by_node must be an object");
    // With explicit placement, each listed node must be a plane node, so a
    // misspelled name does not leave its node on the plane backend.
    std::set<std::string> placed_nodes;
    if (value_.contains("placement") && value_.at("placement").is_object()) {
      const auto& placement = value_.at("placement");
      if (placement.contains("execution_node") && placement.at("execution_node").is_string())
        placed_nodes.insert(placement.at("execution_node").get<std::string>());
      if (placement.contains("worker_nodes") && placement.at("worker_nodes").is_array())
        for (const auto& node : placement.at("worker_nodes"))
          if (node.is_string())
            placed_nodes.insert(node.get<std::string>());
    }
    for (const auto& [node_name, backend_json] : by_node.items()) {
      const std::string field = "runtime.gpu_backend_by_node." + node_name;
      if (!placed_nodes.empty() && placed_nodes.count(node_name) == 0)
        throw std::runtime_error(
            field + ": the node is not placement.execution_node or in placement.worker_nodes");
      if (!backend_json.is_string())
        throw std::runtime_error(field + " must be a string");
      const std::string backend = backend_json.get<std::string>();
      if (!is_backend(backend))
        throw std::runtime_error(field + " must be cpu, cuda, rocm or vulkan");
      if (backend == "vulkan" && engine != "llama.cpp")
        throw std::runtime_error(
            "Vulkan inference requires the llama.cpp GGUF runtime");
      if (backend == gpu_backend)
        continue;
      if (engine != "llama.cpp")
        throw std::runtime_error(
            field + ": only llama.cpp replicas can run another GPU backend than "
                    "runtime.gpu_backend");
      // Each backend has its own artifact set, so a node of another backend
      // needs the infer and worker images of that backend.
      for (const char* section : {"infer", "worker"}) {
        const auto images = value_.contains(section) && value_.at(section).is_object()
                                ? value_.at(section).value("backend_images",
                                                           nlohmann::json::object())
                                : nlohmann::json::object();
        if (!images.contains(backend))
          throw std::runtime_error(
              field + " requires " + section + ".backend_images." + backend);
      }
    }
  }
  const std::string data_parallel_mode = runtime.value("data_parallel_mode", std::string("off"));
  const std::string distributed_backend =
      runtime.value("distributed_backend", engine == "llama.cpp" ? std::string{}
                                                                  : std::string("mp"));
  if (plane_mode == "llm" && !IsSupportedRuntimeEngine(engine)) {
    throw std::runtime_error(
        "desired-state v2 runtime.engine must be llama.cpp or vllm");
  }
  if (plane_mode == "llm" && !IsSupportedDistributedBackend(engine, distributed_backend)) {
    throw std::runtime_error(
        "desired-state v2 runtime.distributed_backend is not supported for runtime.engine");
  }
  if (data_parallel_mode != "off") {
    throw std::runtime_error(
        "desired-state v2 no longer supports data_parallel_mode; use infer.replicas with "
        "llama.cpp or vllm tensor/pipeline parallelism");
  }
  if (runtime.contains("data_parallel_lb_mode")) {
    throw std::runtime_error(
        "desired-state v2 no longer supports data_parallel_lb_mode; use infer.replicas with "
        "llama.cpp");
  }
  if (engine == "llama.cpp" && runtime.at("workers").get<int>() <= 0) {
    throw std::runtime_error(
        "desired-state v2 llama.cpp runtime requires at least one worker");
  }
  if (runtime.contains("tensor_parallel_size") &&
      (!runtime.at("tensor_parallel_size").is_number_integer() ||
       runtime.at("tensor_parallel_size").get<int>() <= 0)) {
    throw std::runtime_error(
        "desired-state v2 runtime.tensor_parallel_size must be a positive integer");
  }
  if (runtime.contains("pipeline_parallel_size") &&
      (!runtime.at("pipeline_parallel_size").is_number_integer() ||
       runtime.at("pipeline_parallel_size").get<int>() <= 0)) {
    throw std::runtime_error(
        "desired-state v2 runtime.pipeline_parallel_size must be a positive integer");
  }
  if (runtime.contains("max_num_batched_tokens")) {
    if (!runtime.at("max_num_batched_tokens").is_number_integer() ||
        runtime.at("max_num_batched_tokens").get<int>() <= 0) {
      throw std::runtime_error(
          "desired-state v2 runtime.max_num_batched_tokens must be a positive integer");
    }
    if (engine != "vllm") {
      throw std::runtime_error(
          "desired-state v2 runtime.max_num_batched_tokens is supported only for vLLM");
    }
  }
  if (runtime.contains("gpu_memory_utilization")) {
    if (!runtime.at("gpu_memory_utilization").is_number()) {
      throw std::runtime_error(
          "desired-state v2 runtime.gpu_memory_utilization must be a number");
    }
    const double utilization = runtime.at("gpu_memory_utilization").get<double>();
    if (utilization <= 0.0 || utilization > 1.0) {
      throw std::runtime_error(
          "desired-state v2 runtime.gpu_memory_utilization must be in (0, 1]");
    }
  }
  if (runtime.contains("kv_cache_memory_bytes")) {
    if (!runtime.at("kv_cache_memory_bytes").is_number_integer()) {
      throw std::runtime_error(
          "desired-state v2 runtime.kv_cache_memory_bytes must be an integer");
    }
    if (runtime.at("kv_cache_memory_bytes").get<long long>() < 0) {
      throw std::runtime_error(
          "desired-state v2 runtime.kv_cache_memory_bytes must be non-negative");
    }
  }
  if (runtime.contains("enable_expert_parallel")) {
    if (!runtime.at("enable_expert_parallel").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_expert_parallel must be a boolean");
    }
    if (engine != "vllm") {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_expert_parallel is supported only for vLLM");
    }
  }
  if (runtime.contains("dtype") && !runtime.at("dtype").is_string()) {
    throw std::runtime_error("desired-state v2 runtime.dtype must be a string");
  }
  if (runtime.contains("tokenizer_mode")) {
    static const std::regex kTokenizerModePattern(R"(^[a-z][a-z0-9_]{0,31}$)");
    if (!runtime.at("tokenizer_mode").is_string() ||
        !std::regex_match(runtime.at("tokenizer_mode").get<std::string>(),
                          kTokenizerModePattern)) {
      throw std::runtime_error(
          "desired-state v2 runtime.tokenizer_mode must be a vLLM tokenizer mode name");
    }
    if (engine != "vllm" &&
        runtime.at("tokenizer_mode").get<std::string>() != "auto") {
      throw std::runtime_error(
          "desired-state v2 runtime.tokenizer_mode is supported only for vLLM");
    }
  }
  if (runtime.contains("quantization") &&
      !runtime.at("quantization").is_string() &&
      !runtime.at("quantization").is_null()) {
    throw std::runtime_error("desired-state v2 runtime.quantization must be a string");
  }
  if (runtime.contains("quantization") && runtime.at("quantization").is_string()) {
    const std::string quantization = runtime.at("quantization").get<std::string>();
    if (engine == "vllm") {
      if (!IsSupportedVllmQuantization(quantization)) {
        throw std::runtime_error(
            "desired-state v2 runtime.quantization for vLLM must be auto or fp8");
      }
    } else if (!quantization.empty() && quantization != "auto") {
      throw std::runtime_error(
          "desired-state v2 runtime.quantization is currently supported only for vLLM");
    }
  }
  if (runtime.contains("quantization_config")) {
    if (!runtime.at("quantization_config").is_string() &&
        !runtime.at("quantization_config").is_null()) {
      throw std::runtime_error(
          "desired-state v2 runtime.quantization_config must be a string");
    }
    if (engine != "vllm" &&
        runtime.at("quantization_config").is_string() &&
        !runtime.at("quantization_config").get<std::string>().empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.quantization_config is currently supported only for vLLM");
    }
  }
  if (runtime.contains("kv_cache_dtype")) {
    if (!runtime.at("kv_cache_dtype").is_string()) {
      throw std::runtime_error("desired-state v2 runtime.kv_cache_dtype must be a string");
    }
    if (!IsSupportedVllmKvCacheDtype(runtime.at("kv_cache_dtype").get<std::string>())) {
      throw std::runtime_error(
          "desired-state v2 runtime.kv_cache_dtype must be auto, fp8, fp8_e4m3, fp8_e5m2, "
          "turboquant_3bit_nc, turboquant_4bit_nc, turboquant_k3v4_nc, or turboquant_k8v4");
    }
  }
  if (runtime.contains("calculate_kv_scales")) {
    if (!runtime.at("calculate_kv_scales").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 runtime.calculate_kv_scales must be a boolean");
    }
    if (engine != "vllm" && runtime.at("calculate_kv_scales").get<bool>()) {
      throw std::runtime_error(
          "desired-state v2 runtime.calculate_kv_scales is currently supported only for vLLM");
    }
  }
  if (runtime.contains("enable_prefix_caching")) {
    if (!runtime.at("enable_prefix_caching").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_prefix_caching must be a boolean");
    }
    if (engine != "vllm" && engine != "llama.cpp") {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_prefix_caching is supported only for vLLM and llama.cpp");
    }
  }
  if (runtime.contains("prefix_match_unit")) {
    const auto& unit = runtime.at("prefix_match_unit");
    if (!unit.is_number_integer() || unit.get<long long>() < 0 ||
        unit.get<long long>() > 65536) {
      throw std::runtime_error("desired-state v2 runtime.prefix_match_unit "
                               "must be an integer in [0, 65536]");
    }
    if (engine != "vllm") {
      throw std::runtime_error("desired-state v2 runtime.prefix_match_unit is "
                               "supported only for vLLM");
    }
    if (unit.get<long long>() > 0 &&
        !runtime.value("enable_prefix_caching", true)) {
      throw std::runtime_error(
          "desired-state v2 runtime.prefix_match_unit requires prefix caching");
    }
  }
  if (runtime.contains("reasoning_end_text")) {
    const auto& text = runtime.at("reasoning_end_text");
    const auto valid_text = [](const std::string& value) {
      if (value.empty() || value.size() > 160 ||
          value.find("<") != std::string::npos)
        return false;
      for (const unsigned char letter : value)
        if (letter < 0x20 || letter == 0x7f) return false;
      return true;
    };
    if (!text.is_string() || !valid_text(text.get<std::string>())) {
      throw std::runtime_error(
          "desired-state v2 runtime.reasoning_end_text must be one line of "
          "1 to 160 bytes without markup");
    }
  }
  if (runtime.contains("speculative_config")) {
    const auto& speculative = runtime.at("speculative_config");
    if (!speculative.is_object()) {
      throw std::runtime_error(
          "desired-state v2 runtime.speculative_config must be an object");
    }
    const bool llama_server = engine == "llama.cpp";
    if (engine != "vllm" && !llama_server && !speculative.empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.speculative_config is supported only for vLLM and "
          "llama.cpp");
    }
    if (llama_server && !speculative.empty()) {
      naim::runtime::ValidateDraftConfig(speculative);
    } else if (!speculative.empty()) {
      const auto method = speculative.value("method", std::string{});
      const auto token_count = speculative.value("num_speculative_tokens", nlohmann::json(0));
      if (method.empty() || !token_count.is_number_integer() || token_count.get<int>() < 1) {
        throw std::runtime_error(
            "desired-state v2 runtime.speculative_config requires method and positive num_speculative_tokens");
      }
    }
  }
  if (runtime.contains("compilation_config")) {
    const auto& compilation = runtime.at("compilation_config");
    if (!compilation.is_object()) {
      throw std::runtime_error(
          "desired-state v2 runtime.compilation_config must be an object");
    }
    if (engine != "vllm" && !compilation.empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.compilation_config is supported only for vLLM");
    }
    if (!compilation.empty() && runtime.value("enforce_eager", false)) {
      throw std::runtime_error(
          "desired-state v2 runtime.compilation_config cannot be combined with enforce_eager");
    }
  }
  for (const auto* field : {"reasoning_parser", "tool_call_parser"}) {
    if (runtime.contains(field)) {
      if (!runtime.at(field).is_string() && !runtime.at(field).is_null()) {
        throw std::runtime_error(
            std::string("desired-state v2 runtime.") + field + " must be a string");
      }
      if (engine != "vllm" && runtime.at(field).is_string() &&
          !runtime.at(field).get<std::string>().empty()) {
        throw std::runtime_error(
            std::string("desired-state v2 runtime.") + field + " is currently supported only for vLLM");
      }
    }
  }
  for (const auto* field : {"enable_auto_tool_choice", "language_model_only"}) {
    if (runtime.contains(field)) {
      if (!runtime.at(field).is_boolean()) {
        throw std::runtime_error(
            std::string("desired-state v2 runtime.") + field + " must be a boolean");
      }
      if (engine != "vllm" && runtime.at(field).get<bool>()) {
        throw std::runtime_error(
            std::string("desired-state v2 runtime.") + field + " is currently supported only for vLLM");
      }
    }
  }
  if (runtime.contains("vllm_fp8_scale_artifact")) {
    if (!runtime.at("vllm_fp8_scale_artifact").is_string() &&
        !runtime.at("vllm_fp8_scale_artifact").is_null()) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_fp8_scale_artifact must be a string");
    }
    if (engine != "vllm" &&
        runtime.at("vllm_fp8_scale_artifact").is_string() &&
        !runtime.at("vllm_fp8_scale_artifact").get<std::string>().empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_fp8_scale_artifact is supported only for vLLM");
    }
  }
  if (runtime.contains("vllm_fp8_scale_policy")) {
    if (!runtime.at("vllm_fp8_scale_policy").is_string()) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_fp8_scale_policy must be a string");
    }
    const std::string policy = runtime.at("vllm_fp8_scale_policy").get<std::string>();
    if (!IsSupportedVllmFp8ScalePolicy(policy)) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_fp8_scale_policy must be disabled, prefer, or required");
    }
    if (engine != "vllm" && policy != "disabled") {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_fp8_scale_policy is supported only for vLLM");
    }
    const bool has_artifact =
        runtime.contains("vllm_fp8_scale_artifact") &&
        runtime.at("vllm_fp8_scale_artifact").is_string() &&
        !runtime.at("vllm_fp8_scale_artifact").get<std::string>().empty();
    const bool explicit_turboquant_kv =
        runtime.contains("kv_cache_dtype") &&
        runtime.at("kv_cache_dtype").is_string() &&
        IsVllmTurboQuantKvCacheDtype(runtime.at("kv_cache_dtype").get<std::string>());
    const bool implicit_vllm_turboquant_kv =
        engine == "vllm" &&
        value_.contains("features") &&
        value_.at("features").is_object() &&
        value_.at("features").contains("turboquant") &&
        value_.at("features").at("turboquant").is_object() &&
        value_.at("features").at("turboquant").value("enabled", false) &&
        (!runtime.contains("kv_cache_dtype") ||
         runtime.at("kv_cache_dtype").get<std::string>() == "auto" ||
         runtime.at("kv_cache_dtype").get<std::string>() ==
             std::string(kVllmTurboQuantDefaultKvCacheDtype));
    if (policy == "required" && !has_artifact &&
        !explicit_turboquant_kv && !implicit_vllm_turboquant_kv) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_fp8_scale_policy=required needs vllm_fp8_scale_artifact");
    }
  }
  if (runtime.contains("vllm_tuned_config_folder")) {
    if (!runtime.at("vllm_tuned_config_folder").is_string() &&
        !runtime.at("vllm_tuned_config_folder").is_null()) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_tuned_config_folder must be a string");
    }
    if (engine != "vllm" &&
        runtime.at("vllm_tuned_config_folder").is_string() &&
        !runtime.at("vllm_tuned_config_folder").get<std::string>().empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.vllm_tuned_config_folder is currently supported only for vLLM");
    }
  }
  if (runtime.contains("moe_backend")) {
    if (!runtime.at("moe_backend").is_string()) {
      throw std::runtime_error("desired-state v2 runtime.moe_backend must be a string");
    }
    if (!IsSupportedVllmMoeBackend(runtime.at("moe_backend").get<std::string>())) {
      throw std::runtime_error(
          "desired-state v2 runtime.moe_backend must be a supported vLLM MoE backend");
    }
  }
  if (runtime.contains("attention_backend")) {
    if (!runtime.at("attention_backend").is_string()) {
      throw std::runtime_error("desired-state v2 runtime.attention_backend must be a string");
    }
    const bool runtime_turboquant_enabled =
        value_.contains("features") &&
        value_.at("features").is_object() &&
        value_.at("features").contains("turboquant") &&
        value_.at("features").at("turboquant").is_object() &&
        value_.at("features").at("turboquant").value("enabled", false);
    const bool turboquant_vllm_kv =
        engine == "vllm" &&
        ((runtime.contains("kv_cache_dtype") &&
          runtime.at("kv_cache_dtype").is_string() &&
          IsVllmTurboQuantKvCacheDtype(runtime.at("kv_cache_dtype").get<std::string>())) ||
         (runtime_turboquant_enabled &&
          (!runtime.contains("kv_cache_dtype") ||
           !runtime.at("kv_cache_dtype").is_string() ||
           runtime.at("kv_cache_dtype").get<std::string>() == "auto")));
    if (turboquant_vllm_kv &&
        runtime.at("attention_backend").get<std::string>() == "TRITON_ATTN") {
      throw std::runtime_error(
          "desired-state v2 runtime.attention_backend=TRITON_ATTN is not compatible with vLLM TurboQuant KV cache; use auto");
    }
  }
  if (runtime.contains("gdn_prefill_backend")) {
    if (!runtime.at("gdn_prefill_backend").is_string()) {
      throw std::runtime_error("desired-state v2 runtime.gdn_prefill_backend must be a string");
    }
    if (!IsSupportedVllmGdnPrefillBackend(
            runtime.at("gdn_prefill_backend").get<std::string>())) {
      throw std::runtime_error(
          "desired-state v2 runtime.gdn_prefill_backend must be auto, flashinfer, triton, or cutedsl");
    }
  }
  if (runtime.contains("flashinfer_sampler")) {
    if (!runtime.at("flashinfer_sampler").is_string()) {
      throw std::runtime_error("desired-state v2 runtime.flashinfer_sampler must be a string");
    }
    if (!IsSupportedVllmFlashinferSampler(
            runtime.at("flashinfer_sampler").get<std::string>())) {
      throw std::runtime_error(
          "desired-state v2 runtime.flashinfer_sampler must be auto, enabled, or disabled");
    }
  }
  if (runtime.contains("flashinfer_autotune") &&
      !runtime.at("flashinfer_autotune").is_boolean()) {
    throw std::runtime_error("desired-state v2 runtime.flashinfer_autotune must be a boolean");
  }
  if (runtime.contains("trust_remote_code") && !runtime.at("trust_remote_code").is_boolean()) {
    throw std::runtime_error("desired-state v2 runtime.trust_remote_code must be a boolean");
  }
  if (runtime.contains("reasoning_parser")) {
    if (!runtime.at("reasoning_parser").is_string() &&
        !runtime.at("reasoning_parser").is_null()) {
      throw std::runtime_error("desired-state v2 runtime.reasoning_parser must be a string");
    }
    if (engine != "vllm" &&
        runtime.at("reasoning_parser").is_string() &&
        !runtime.at("reasoning_parser").get<std::string>().empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.reasoning_parser is currently supported only for vLLM");
    }
  }
  if (runtime.contains("tool_call_parser")) {
    if (!runtime.at("tool_call_parser").is_string() &&
        !runtime.at("tool_call_parser").is_null()) {
      throw std::runtime_error("desired-state v2 runtime.tool_call_parser must be a string");
    }
    if (engine != "vllm" &&
        runtime.at("tool_call_parser").is_string() &&
        !runtime.at("tool_call_parser").get<std::string>().empty()) {
      throw std::runtime_error(
          "desired-state v2 runtime.tool_call_parser is currently supported only for vLLM");
    }
  }
  if (runtime.contains("enable_auto_tool_choice")) {
    if (!runtime.at("enable_auto_tool_choice").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_auto_tool_choice must be a boolean");
    }
    if (engine != "vllm" && runtime.at("enable_auto_tool_choice").get<bool>()) {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_auto_tool_choice is currently supported only for vLLM");
    }
    const bool has_tool_parser =
        runtime.contains("tool_call_parser") &&
        runtime.at("tool_call_parser").is_string() &&
        !runtime.at("tool_call_parser").get<std::string>().empty();
    if (runtime.at("enable_auto_tool_choice").get<bool>() && !has_tool_parser) {
      throw std::runtime_error(
          "desired-state v2 runtime.enable_auto_tool_choice requires runtime.tool_call_parser");
    }
  }
  if (runtime.contains("language_model_only")) {
    if (!runtime.at("language_model_only").is_boolean()) {
      throw std::runtime_error("desired-state v2 runtime.language_model_only must be a boolean");
    }
    if (engine != "vllm" && runtime.at("language_model_only").get<bool>()) {
      throw std::runtime_error(
          "desired-state v2 runtime.language_model_only is currently supported only for vLLM");
    }
  }
}

// The fields of the removed topology placement. A plane that still has one of
// them gets a clear error instead of a silent move to the execution node.
void DesiredStateV2Validator::ValidateRemovedPlacementFields() const {
  const auto reject = [](const std::string& field) {
    throw std::runtime_error(
        "desired-state v2 " + field +
        " is removed: use placement.execution_node, placement.services, "
        "placement.worker_nodes, worker.gpu_devices and storage");
  };
  if (value_.contains("topology")) {
    reject("topology");
  }
  if (value_.contains("placement") && value_.at("placement").is_object() &&
      value_.at("placement").contains("primary_node")) {
    reject("placement.primary_node");
  }
  const auto check_service = [&](const std::string& name, const nlohmann::json& service) {
    if (!service.is_object()) {
      return;
    }
    if (service.contains("node")) {
      reject(name + ".node");
    }
    if (service.contains("volumes")) {
      reject(name + ".volumes");
    }
  };
  for (const char* name : {"infer", "worker", "app", "skills", "webgateway", "browsing"}) {
    if (value_.contains(name)) {
      check_service(name, value_.at(name));
    }
  }
  if (value_.contains("apps") && value_.at("apps").is_array()) {
    for (const auto& app : value_.at("apps")) {
      check_service("apps[]", app);
    }
  }
  if (value_.contains("worker") && value_.at("worker").is_object() &&
      value_.at("worker").contains("assignments")) {
    reject("worker.assignments");
  }
}

// One node for each worker, in the order of the workers. The other services
// run on placement.execution_node.
void DesiredStateV2Validator::ValidateWorkerNodes(const nlohmann::json& worker_nodes) const {
  if (!worker_nodes.is_array()) {
    throw std::runtime_error("desired-state v2 placement.worker_nodes must be an array");
  }
  const int expected_workers = value_.at("runtime").at("workers").get<int>();
  if (static_cast<int>(worker_nodes.size()) != expected_workers) {
    throw std::runtime_error(
        "desired-state v2 placement.worker_nodes size must match runtime.workers");
  }
  for (const auto& node : worker_nodes) {
    if (!node.is_string() || node.get_ref<const std::string&>().empty()) {
      throw std::runtime_error(
          "desired-state v2 placement.worker_nodes items must be non-empty strings");
    }
  }
  // vLLM runs one engine on the GPUs of the infer node, so a vLLM worker on
  // another node would get no work. Several servers need llama.cpp replicas.
  const auto& runtime = value_.at("runtime");
  const auto& placement = value_.at("placement");
  if (runtime.value("engine", std::string{}) == "vllm" && !worker_nodes.empty()) {
    const auto infer_node = placement.contains("execution_node")
                                ? placement.at("execution_node")
                                : worker_nodes.front();
    for (std::size_t index = 0; index < worker_nodes.size(); ++index) {
      if (worker_nodes.at(index) != infer_node) {
        throw std::runtime_error(
            "desired-state v2 vLLM workers must be on the infer node: placement.worker_nodes[" +
            std::to_string(index) + "] is " + worker_nodes.at(index).get<std::string>() +
            "; use llama.cpp replicas for several servers");
      }
    }
  }
}

// placement.services puts a plane service on its own node. The other
// services run on placement.execution_node.
void DesiredStateV2Validator::ValidateServiceNodes(const nlohmann::json& placement) const {
  const auto& services = placement.at("services");
  if (!services.is_object()) {
    throw std::runtime_error("desired-state v2 placement.services must be an object");
  }
  static const std::set<std::string> kServices = {"app", "skills", "office"};
  for (const auto& [service, node] : services.items()) {
    if (service == "interaction" || service == "webgateway") {
      // These services call the gateway infer and each other by their
      // container names, which work only on one host.
      throw std::runtime_error(
          "desired-state v2 placement.services." + service +
          " is not supported: this service runs on the infer node (placement.execution_node)");
    }
    if (!kServices.contains(service)) {
      throw std::runtime_error(
          "desired-state v2 placement.services." + service +
          " is not supported: use app, skills or office");
    }
    if (!node.is_string() || node.get_ref<const std::string&>().empty()) {
      throw std::runtime_error(
          "desired-state v2 placement.services." + service + " must be a non-empty string");
    }
  }
  if (services.contains("app") && placement.contains("app_host")) {
    throw std::runtime_error(
        "desired-state v2 placement.services.app and placement.app_host cannot be used together");
  }
  // Maglev Service calls the model by the container name of the gateway infer.
  // On another node, it needs features.maglev_service.model_base_url.
  const auto& maglev = value_.contains("features") && value_.at("features").is_object() &&
                               value_.at("features").contains("maglev_service") &&
                               value_.at("features").at("maglev_service").is_object()
                           ? value_.at("features").at("maglev_service")
                           : nlohmann::json::object();
  if (services.contains("app") && services.at("app") != placement.at("execution_node") &&
      maglev.value("enabled", false) &&
      maglev.value("model_base_url", std::string{}).empty()) {
    throw std::runtime_error(
        "desired-state v2 placement.services.app is not the infer node: Maglev Service then "
        "needs features.maglev_service.model_base_url");
  }
}

void DesiredStateV2Validator::ValidatePlacement() const {
  if (!value_.contains("placement")) {
    return;
  }
  RequireObject("placement");
  const auto& placement = value_.at("placement");
  if (!placement.contains("execution_node") || !placement.at("execution_node").is_string() ||
      placement.at("execution_node").get_ref<const std::string&>().empty()) {
    throw std::runtime_error(
        "desired-state v2 placement.execution_node must be a non-empty string");
  }
  if (placement.contains("worker_nodes")) {
    ValidateWorkerNodes(placement.at("worker_nodes"));
  }
  if (placement.contains("services")) {
    ValidateServiceNodes(placement);
  }
  if (!placement.contains("app_host")) {
    return;
  }
  if (!placement.at("app_host").is_object()) {
    throw std::runtime_error("desired-state v2 placement.app_host must be an object");
  }
  const auto& app_host = placement.at("app_host");
  if (app_host.value("address", std::string{}).empty()) {
    throw std::runtime_error(
        "desired-state v2 placement.app_host.address must be a non-empty string");
  }
  const bool has_ssh_key =
      app_host.contains("ssh_key_path") &&
      app_host.at("ssh_key_path").is_string() &&
      !app_host.at("ssh_key_path").get<std::string>().empty();
  const bool has_username =
      app_host.contains("username") &&
      app_host.at("username").is_string() &&
      !app_host.at("username").get<std::string>().empty();
  const bool has_password =
      app_host.contains("password") &&
      app_host.at("password").is_string() &&
      !app_host.at("password").get<std::string>().empty();
  const bool uses_password_auth = has_username || has_password;
  if (!has_ssh_key && !uses_password_auth) {
    throw std::runtime_error(
        "desired-state v2 placement.app_host requires ssh_key_path or username/password");
  }
  if (has_ssh_key && (has_username || has_password)) {
    throw std::runtime_error(
        "desired-state v2 placement.app_host cannot mix ssh_key_path with username/password");
  }
  if (uses_password_auth && !(has_username && has_password)) {
    throw std::runtime_error(
        "desired-state v2 placement.app_host username/password must be provided together");
  }
}

void DesiredStateV2Validator::ValidateInfer() const {
  const std::string plane_mode = value_.value("plane_mode", std::string("llm"));
  const auto& runtime = value_.at("runtime");
  const std::string engine = runtime.value("engine", std::string{});
  if (plane_mode == "llm" && engine == "llama.cpp") {
    if (!value_.contains("infer") || !value_.at("infer").is_object()) {
      throw std::runtime_error(
          "desired-state v2 llm planes require infer object with replicas");
    }
    if (!value_.at("infer").contains("replicas")) {
      throw std::runtime_error(
          "desired-state v2 llm planes require infer.replicas for llama replica-parallel layout");
    }
  }
  const bool auto_draft =
      engine == "llama.cpp" && runtime.contains("speculative_config") &&
      runtime.at("speculative_config").value("method", std::string{}) == "auto";
  if (!value_.contains("infer")) {
    if (auto_draft) {
      throw std::runtime_error("desired-state v2 llama.cpp auto drafting requires infer");
    }
    return;
  }
  RequireObject("infer");
  const auto& infer = value_.at("infer");
  if (auto_draft && !infer.contains("replicas")) {
    throw std::runtime_error("desired-state v2 llama.cpp auto drafting requires infer.replicas");
  }
  if (infer.contains("replicas")) {
    if (!infer.at("replicas").is_number_integer() || infer.at("replicas").get<int>() <= 0) {
      throw std::runtime_error("desired-state v2 infer.replicas must be a positive integer");
    }
    const int workers = runtime.at("workers").get<int>();
    const int replicas = infer.at("replicas").get<int>();
    if (engine != "llama.cpp") {
      throw std::runtime_error("desired-state v2 infer.replicas requires llama.cpp");
    }
    if (auto_draft) {
      const auto& profiles = runtime.at("speculative_config").at("replica_profiles");
      if (replicas < 2 || profiles.size() != static_cast<std::size_t>(replicas)) {
        throw std::runtime_error(
            "desired-state v2 llama.cpp auto drafting requires at least two infer.replicas "
            "and one replica_profiles entry for each replica");
      }
      if (infer.contains("env") && infer.at("env").contains("NAIM_REPLICA_UPSTREAMS")) {
        throw std::runtime_error(
            "desired-state v2 llama.cpp auto drafting does not accept "
            "infer.env.NAIM_REPLICA_UPSTREAMS");
      }
    }
    if (workers % replicas != 0) {
      throw std::runtime_error(
          "desired-state v2 infer.replicas requires runtime.workers to be divisible by replicas");
    }
    ValidateReplicaWorkerNodes(workers / replicas);
  }
  ValidateStartBlock(infer, "infer");
}

// A llama.cpp replica runs one llama-server on the GPUs of its workers, so all
// workers of one replica must be on one node.
void DesiredStateV2Validator::ValidateReplicaWorkerNodes(int workers_per_replica) const {
  if (workers_per_replica <= 1 || !value_.contains("placement") ||
      !value_.at("placement").is_object() ||
      !value_.at("placement").contains("worker_nodes")) {
    return;
  }
  const auto& worker_nodes = value_.at("placement").at("worker_nodes");
  for (std::size_t index = 0; index < worker_nodes.size(); ++index) {
    const std::size_t leader = index - index % static_cast<std::size_t>(workers_per_replica);
    if (worker_nodes.at(index) != worker_nodes.at(leader)) {
      throw std::runtime_error(
          "desired-state v2 llama.cpp replica workers must be on one node: "
          "placement.worker_nodes[" + std::to_string(index) + "] differs from its replica");
    }
  }
}

void DesiredStateV2Validator::ValidateWorker() const {
  if (!value_.contains("worker")) {
    ValidateWorkerResources();
    return;
  }
  RequireObject("worker");
  const auto& worker = value_.at("worker");
  if (worker.contains("gpu_device") && !worker.at("gpu_device").is_string()) {
    throw std::runtime_error("desired-state v2 worker.gpu_device must be a string");
  }
  if (worker.contains("gpu_devices")) {
    ValidateWorkerGpuDevices(worker);
  }
  ValidateStartBlock(value_.at("worker"), "worker");
  ValidateWorkerResources();
}

// One GPU for each worker, in the order of the workers, on the node of that
// worker.
void DesiredStateV2Validator::ValidateWorkerGpuDevices(const nlohmann::json& worker) const {
  if (worker.contains("gpu_device")) {
    throw std::runtime_error(
        "desired-state v2 worker.gpu_devices cannot be used with worker.gpu_device");
  }
  const auto& devices = worker.at("gpu_devices");
  if (!devices.is_array()) {
    throw std::runtime_error("desired-state v2 worker.gpu_devices must be an array");
  }
  const int expected_workers = value_.at("runtime").at("workers").get<int>();
  if (static_cast<int>(devices.size()) != expected_workers) {
    throw std::runtime_error(
        "desired-state v2 worker.gpu_devices size must match runtime.workers");
  }
  for (const auto& device : devices) {
    if (!device.is_string() || device.get_ref<const std::string&>().empty()) {
      throw std::runtime_error(
          "desired-state v2 worker.gpu_devices items must be non-empty strings");
    }
  }
}

void DesiredStateV2Validator::ValidateWorkerResources() const {
  if (!value_.contains("resources")) {
    return;
  }
  if (!value_.at("resources").is_object()) {
    throw std::runtime_error("desired-state v2 resources must be an object");
  }
  const auto& resources = value_.at("resources");
  if (!resources.contains("worker")) {
    return;
  }
  ValidateGpuResourceBlock(resources.at("worker"), "resources.worker", false);
}

void DesiredStateV2Validator::ValidateVoiceModuleResources() const {
  if (!value_.contains("resources")) {
    return;
  }
  if (!value_.at("resources").is_object()) {
    throw std::runtime_error("desired-state v2 resources must be an object");
  }
  const auto& resources = value_.at("resources");
  if (resources.contains("voice_module")) {
    ValidateGpuResourceBlock(resources.at("voice_module"), "resources.voice_module", true);
  }
  if (resources.contains("voice_listener")) {
    ValidateGpuResourceBlock(resources.at("voice_listener"), "resources.voice_listener", true);
  }
  if (resources.contains("voice_maker")) {
    ValidateGpuResourceBlock(resources.at("voice_maker"), "resources.voice_maker", true);
  }
}

void DesiredStateV2Validator::ValidateApp() const {
  const bool has_legacy_app = value_.contains("app");
  const bool has_apps = value_.contains("apps");
  if (has_legacy_app && has_apps) {
    throw std::runtime_error("desired-state v2 cannot mix app and apps");
  }
  if (!has_legacy_app && !has_apps) {
    return;
  }

  if (has_legacy_app) {
    RequireObject("app");
    ValidateSingleAppSpec(value_.at("app"), "app", false);
    return;
  }

  if (!value_.at("apps").is_array() || value_.at("apps").empty()) {
    throw std::runtime_error("desired-state v2 apps must be a non-empty array");
  }
  int primary_count = 0;
  std::set<std::string> names;
  for (const auto& app : value_.at("apps")) {
    if (!app.is_object()) {
      throw std::runtime_error("desired-state v2 apps entries must be objects");
    }
    ValidateSingleAppSpec(app, "apps[]", true);
    if (app.value("primary", false)) {
      ++primary_count;
    }
    const auto name = app.value("name", std::string{});
    if (!name.empty() && !names.insert(name).second) {
      throw std::runtime_error("desired-state v2 apps names must be unique");
    }
  }
  if (primary_count > 1) {
    throw std::runtime_error("desired-state v2 apps supports at most one primary app");
  }
}

void DesiredStateV2Validator::ValidateSingleAppSpec(
    const nlohmann::json& app,
    const char* field_name,
    bool require_name) const {
  if (!FieldEnabledByDefault(app, true)) {
    return;
  }
  if (require_name) {
    const auto name = app.value("name", std::string{});
    if (name.empty()) {
      throw std::runtime_error(std::string("desired-state v2 ") + field_name + " requires name");
    }
  }
  if (app.value("image", std::string{}).empty()) {
    throw std::runtime_error(std::string("desired-state v2 enabled ") + field_name + " requires image");
  }
  ValidateStartBlock(app, "app");
  for (const char* key : {"memory_limit_mb", "memory_swap_limit_mb"}) {
    if (app.contains(key) &&
        (!app.at(key).is_number_integer() || app.at(key).get<int>() <= 0)) {
      throw std::runtime_error(std::string("desired-state v2 ") + field_name + "." + key +
                               " must be a positive integer");
    }
  }
  if (app.contains("memory_swap_limit_mb") && !app.contains("memory_limit_mb")) {
    throw std::runtime_error(std::string("desired-state v2 ") + field_name +
                             ".memory_swap_limit_mb requires memory_limit_mb");
  }
  if (app.contains("memory_swap_limit_mb") && app.at("memory_swap_limit_mb").get<int>() <
                                                   app.at("memory_limit_mb").get<int>()) {
    throw std::runtime_error(std::string("desired-state v2 ") + field_name +
                             ".memory_swap_limit_mb must be at least memory_limit_mb");
  }
  if (app.contains("models")) {
    if (!app.at("models").is_array()) {
      throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models must be an array");
    }
    std::set<std::string> seen_names;
    std::set<std::string> seen_mount_paths;
    for (const auto& model : app.at("models")) {
      if (!model.is_object()) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models items must be objects");
      }
      const std::string name = model.value("name", std::string{});
      if (name.empty()) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[] requires name");
      }
      if (!seen_names.insert(name).second) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[] names must be unique");
      }
      if (!model.contains("source") || !model.at("source").is_object()) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].source must be an object");
      }
      const auto& source = model.at("source");
      const std::string source_type = source.value("type", std::string{});
      if (source_type != "library") {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].source.type must be library");
      }
      const std::string source_path = source.value("path", std::string{});
      if (!IsAbsolutePath(source_path)) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].source.path must be an absolute path");
      }
      if (source.contains("paths")) {
        if (!source.at("paths").is_array()) {
          throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].source.paths must be an array");
        }
        for (const auto& path : source.at("paths")) {
          if (!path.is_string() || !IsAbsolutePath(path.get<std::string>())) {
            throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].source.paths items must be absolute paths");
          }
        }
      }
      if (source.contains("node") && !source.at("node").is_string()) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].source.node must be a string");
      }
      const std::string mount_path = model.value("mount_path", std::string{});
      if (!IsAbsolutePath(mount_path) || HasPlaneControl(mount_path)) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].mount_path must be an absolute path");
      }
      if (!seen_mount_paths.insert(mount_path).second) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].mount_path values must be unique");
      }
      if (model.contains("env") && !model.at("env").is_string()) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].env must be a string");
      }
      const std::string env_name = model.value("env", std::string{});
      if (!env_name.empty() && !IsValidEnvName(env_name)) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].env must be a valid environment variable name");
      }
      if (model.contains("required") && !model.at("required").is_boolean()) {
        throw std::runtime_error(std::string("desired-state v2 ") + field_name + ".models[].required must be a boolean");
      }
    }
  }
}

void DesiredStateV2Validator::ValidateOffice() const {
  if (!value_.contains("office")) return;
  RequireObject("office");
  const auto& office = value_.at("office");
  const auto fail = [](const std::string& message) {
    throw std::runtime_error("desired-state v2 office: " + message);
  };
  const auto require_keys = [&](const nlohmann::json& object, const std::set<std::string>& keys,
                                const std::string& where) {
    if (!object.is_object()) fail(where + " must be an object");
    for (const auto& item : object.items()) {
      if (!keys.contains(item.key())) fail(where + " has unsupported field '" + item.key() + "'");
    }
  };
  const auto text_field = [&](const nlohmann::json& object, const char* key, std::size_t max_size,
                              const std::string& where) {
    if (object.contains(key) &&
        (!object.at(key).is_string() || object.at(key).get<std::string>().size() > max_size))
      fail(where + "." + key + " must be a string of at most " + std::to_string(max_size) +
           " characters");
  };
  static const std::regex kName(R"(^[a-z0-9][a-z0-9_-]{0,47}$)");
  static const std::regex kRoomName(R"(^[A-Za-z0-9][A-Za-z0-9 _-]{0,31}$)");
  static const std::set<std::string> kEffects{"read", "internal", "knowledge_write", "external",
                                              "dangerous"};
  require_keys(office,
               {"enabled", "image", "orchestrator", "limits", "policies", "roles", "rooms", "tools",
                "agents", "reflection"},
               "office");
  if (office.contains("enabled") && !office.at("enabled").is_boolean())
    fail("enabled must be a boolean");
  if (office.value("enabled", false) && value_.value("plane_mode", std::string("llm")) != "llm")
    fail("an office needs plane_mode=llm");
  if (office.contains("image") &&
      (!office.at("image").is_string() || office.at("image").get<std::string>().empty()))
    fail("image must be a non-empty string");
  if (office.contains("orchestrator")) {
    require_keys(office.at("orchestrator"), {"prompt"}, "orchestrator");
    text_field(office.at("orchestrator"), "prompt", 8000, "orchestrator");
  }

  if (office.contains("limits")) {
    static const std::map<std::string, std::pair<int, int>> kLimits{
        {"max_agents", {1, 32}},           {"max_active_workers", {1, 16}},
        {"goal_token_budget", {1000, 10000000}}, {"lease_seconds", {30, 3600}},
        {"max_turns", {1, 64}},            {"max_messages_per_task", {1, 500}},
        {"loop_message_limit", {2, 100}},  {"max_tasks_per_goal", {1, 32}},
        {"max_rounds", {1, 8}},            {"max_output_tokens", {64, 32768}},
        {"goal_max_age_seconds", {0, 2592000}},
        {"approval_ttl_seconds", {0, 2592000}},
        {"question_ttl_seconds", {0, 2592000}},
    };
    const auto& limits = office.at("limits");
    if (!limits.is_object()) fail("limits must be an object");
    for (const auto& item : limits.items()) {
      const auto range = kLimits.find(item.key());
      if (range == kLimits.end()) fail("limits has unsupported field '" + item.key() + "'");
      if (!item.value().is_number_integer() || item.value() < range->second.first ||
          item.value() > range->second.second)
        fail("limits." + item.key() + " must be an integer from " +
             std::to_string(range->second.first) + " to " + std::to_string(range->second.second));
    }
    if (limits.value("max_active_workers", 4) > limits.value("max_agents", 8))
      fail("limits.max_active_workers must not exceed limits.max_agents");
  }

  std::map<std::string, std::string> tool_effects;
  if (office.contains("tools")) {
    const auto& tools = office.at("tools");
    if (!tools.is_object() || tools.size() > 64) fail("tools must be an object of at most 64 tools");
    for (const auto& item : tools.items()) {
      const auto where = "tools." + item.key();
      if (!std::regex_match(item.key(), kName)) fail(where + " has an invalid name");
      // The built-in reflection tools of the office (OfficeReflectionCatalog).
      if (item.key().starts_with("naim_")) fail(where + " uses the reserved prefix naim_");
      require_keys(item.value(), {"effect", "description", "parameters", "risk"}, where);
      const auto effect = item.value().value("effect", std::string());
      if (!kEffects.contains(effect))
        fail(where + ".effect must be read, internal, knowledge_write, external or dangerous");
      // The operator signs the approvals of a normal tool as a group.
      if (item.value().contains("risk") && item.value().at("risk") != "high" &&
          item.value().at("risk") != "normal")
        fail(where + ".risk must be high or normal");
      text_field(item.value(), "description", 1000, where);
      if (item.value().contains("parameters") && !item.value().at("parameters").is_object())
        fail(where + ".parameters must be an object");
      tool_effects[item.key()] = effect;
    }
  }
  const auto require_tools = [&](const nlohmann::json& object, const std::string& where) {
    if (!object.contains("tools")) return;
    const auto& tools = object.at("tools");
    if (!tools.is_array()) fail(where + ".tools must be an array");
    for (const auto& tool : tools) {
      if (!tool.is_string() || !tool_effects.contains(tool.get<std::string>()))
        fail(where + ".tools must name tools of office.tools");
    }
  };

  // The fixed agents of each role with `agents`.
  std::map<std::string, int> role_agents;
  int fixed_agents = 0;
  const int max_agents =
      office.value("limits", nlohmann::json::object()).value("max_agents", 8);
  if (office.contains("roles")) {
    const auto& roles = office.at("roles");
    if (!roles.is_array() || roles.size() > 16) fail("roles must be an array of at most 16 roles");
    std::set<std::string> names;
    for (const auto& role : roles) {
      require_keys(role, {"name", "prompt", "tools", "priority", "agents"}, "roles entry");
      const auto name = role.value("name", std::string());
      if (!std::regex_match(name, kName) || !names.insert(name).second)
        fail("roles entry needs a unique name that matches [a-z0-9][a-z0-9_-]{0,47}");
      // The role of the universal agents while they are free.
      if (name == "universal") fail("roles entry name universal is reserved");
      // The built-in reflection roles of the office (OfficeReflectionCatalog).
      if (name == "knowledge-curator" || name == "skill-auditor")
        fail("roles entry name " + name + " is reserved for the office reflection");
      // 0 is the most important role; its ready tasks go first.
      if (role.contains("priority") &&
          (!role.at("priority").is_number_integer() || role.at("priority").get<int>() < 0 ||
           role.at("priority").get<int>() > 100))
        fail("roles." + name + ".priority must be an integer from 0 to 100");
      // A fixed number of agents of the role. Without it, the office starts
      // agents of the role when tasks wait.
      if (role.contains("agents")) {
        if (!role.at("agents").is_number_integer() || role.at("agents") < 1 ||
            role.at("agents") > 16)
          fail("roles." + name + ".agents must be an integer from 1 to 16");
        fixed_agents += role.at("agents").get<int>();
        role_agents[name] = role.at("agents").get<int>();
      }
      if (!role.contains("prompt") || !role.at("prompt").is_string() ||
          role.at("prompt").get<std::string>().empty())
        fail("roles." + name + ".prompt must be a non-empty string");
      text_field(role, "prompt", 8000, "roles." + name);
      require_tools(role, "roles." + name);
    }
    if (fixed_agents > max_agents)
      fail("the agents of the roles must not exceed limits.max_agents");
  }

  // Free text of the operator about each agent. The office model interprets
  // it into the agent profile. An entry without a role is a universal agent.
  if (office.contains("agents")) {
    const auto& agents = office.at("agents");
    if (!agents.is_array() || agents.size() > 16)
      fail("agents must be an array of at most 16 entries");
    std::map<std::string, int> entries_of_role;
    int universal = 0;
    for (const auto& agent : agents) {
      require_keys(agent, {"text", "role"}, "agents entry");
      if (!agent.contains("text") || !agent.at("text").is_string() ||
          agent.at("text").get<std::string>().empty())
        fail("agents entry needs a non-empty text");
      text_field(agent, "text", 2000, "agents entry");
      if (!agent.contains("role")) {
        ++universal;
        continue;
      }
      const auto role = agent.at("role").is_string() ? agent.at("role").get<std::string>() : "";
      const auto fixed = role_agents.find(role);
      if (fixed == role_agents.end())
        fail("agents entry role must name a roles entry with agents");
      if (++entries_of_role[role] > fixed->second)
        fail("agents entries of role " + role + " must not exceed roles." + role + ".agents");
    }
    if (universal + fixed_agents > max_agents)
      fail("the universal agents and the agents of the roles must not exceed limits.max_agents");
  }

  if (office.contains("rooms")) {
    const auto& rooms = office.at("rooms");
    if (!rooms.is_array() || rooms.size() > 16) fail("rooms must be an array of at most 16 rooms");
    std::set<std::string> names;
    for (const auto& room : rooms) {
      require_keys(room, {"name", "tools"}, "rooms entry");
      const auto name = room.value("name", std::string());
      if (!std::regex_match(name, kRoomName) || !names.insert(name).second)
        fail("rooms entry needs a unique name of letters, digits, spaces, '_' or '-'");
      require_tools(room, "rooms." + name);
    }
  }

  // The regular reflection goals of the office. An interval of 0 turns the
  // part off; a shorter interval than 10 minutes uses the model too often.
  if (office.contains("reflection")) {
    constexpr long long kMinIntervalSeconds = 10LL * 60;           // 10 minutes
    constexpr long long kMaxIntervalSeconds = 30LL * 24 * 60 * 60;  // 30 days
    const auto& reflection = office.at("reflection");
    require_keys(reflection, {"enabled", "knowledge_interval_seconds", "skills_interval_seconds"},
                 "reflection");
    if (reflection.contains("enabled") && !reflection.at("enabled").is_boolean())
      fail("reflection.enabled must be a boolean");
    for (const char* key : {"knowledge_interval_seconds", "skills_interval_seconds"}) {
      if (!reflection.contains(key)) continue;
      const auto& interval = reflection.at(key);
      if (!interval.is_number_integer() ||
          (interval.get<long long>() != 0 &&
           (interval.get<long long>() < kMinIntervalSeconds ||
            interval.get<long long>() > kMaxIntervalSeconds)))
        fail(std::string("reflection.") + key + " must be 0 or an integer of seconds from " +
             std::to_string(kMinIntervalSeconds) + " to " + std::to_string(kMaxIntervalSeconds));
    }
  }

  if (office.contains("policies")) {
    require_keys(office.at("policies"), {"external", "dangerous"}, "policies");
    // external.allow permits external actions; dangerous.allow signs the
    // dangerous actions that the orchestrator gives to the user.
    for (const std::string kind : {"external", "dangerous"}) {
      if (!office.at("policies").contains(kind)) continue;
      const auto& policy = office.at("policies").at(kind);
      const auto where = "policies." + kind + ".allow";
      require_keys(policy, {"allow"}, "policies." + kind);
      const auto allow = policy.value("allow", nlohmann::json::array());
      if (!allow.is_array() || allow.size() > 64)
        fail(where + " must be an array of at most 64 rules");
      for (const auto& rule : allow) {
        require_keys(rule, {"tool", "arguments"}, where + " entry");
        const auto tool = rule.value("tool", std::string());
        const auto effect = tool_effects.find(tool);
        if (effect == tool_effects.end() || effect->second != kind)
          fail(where + " entry must name a tool with effect " + kind);
        if (!rule.contains("arguments")) continue;
        const auto& arguments = rule.at("arguments");
        if (!arguments.is_object()) fail(where + " arguments must be an object");
        for (const auto& argument : arguments.items()) {
          if (!argument.value().is_array() || argument.value().empty())
            fail(where + " arguments must map names to non-empty string arrays");
          for (const auto& allowed : argument.value()) {
            if (!allowed.is_string())
              fail(where + " arguments must map names to non-empty string arrays");
          }
        }
      }
    }
  }
}

void DesiredStateV2Validator::ValidateInteraction() const {
  if (!value_.contains("interaction")) return;
  RequireObject("interaction");
  const auto& interaction = value_.at("interaction");
  ValidateEnvironmentNames(interaction);
  if (interaction.contains("knowledge_context_token_budget")) {
    const auto &budget = interaction.at("knowledge_context_token_budget");
    if (!budget.is_number_integer() || budget < 256 || budget > 1048576)
      throw std::runtime_error(
          "invalid interaction.knowledge_context_token_budget");
  }
  // Below 64 tokens Inkling 2 Mini did not close its reasoning on GPU01.
  if (interaction.contains("reasoning")) {
    const auto &reasoning = interaction.at("reasoning");
    const auto valid = [&](const char *name) {
      if (!reasoning.contains(name)) return false;
      const auto &budget = reasoning.at(name);
      return budget.is_number_integer() && budget >= 64 && budget <= 65536;
    };
    if (!reasoning.is_object() || reasoning.size() != 2 ||
        !valid("instant_budget") || !valid("standard_budget") ||
        reasoning.at("instant_budget") > reasoning.at("standard_budget"))
      throw std::runtime_error(
          "interaction.reasoning needs instant_budget and standard_budget "
          "from 64 to 65536, and instant_budget not above standard_budget");
  }
  if (interaction.contains("dispatch")) {
    const auto& dispatch = interaction.at("dispatch");
    const auto mode = dispatch.is_object() ? dispatch.value("mode", nlohmann::json{})
                                           : nlohmann::json{};
    const auto generations = dispatch.is_object()
                                 ? dispatch.value("active_generations", nlohmann::json(1))
                                 : nlohmann::json{};
    bool unknown_field = false;
    if (dispatch.is_object()) {
      for (const auto& item : dispatch.items()) {
        unknown_field = unknown_field ||
                        (item.key() != "mode" && item.key() != "active_generations");
      }
    }
    if (!dispatch.is_object() || unknown_field ||
        (mode != "off" && mode != "fifo" && mode != "interactive_priority") ||
        !generations.is_number_integer() || generations.get<int>() < 1 ||
        generations.get<int>() > 64)
      throw std::runtime_error(
          "interaction.dispatch needs mode off, fifo or interactive_priority and "
          "active_generations from 1 to 64");
    // More active generations than model slots only move the wait into the
    // model server, where the controller cannot give priority.
    const auto runtime = value_.value("runtime", nlohmann::json::object());
    const int slots = runtime.value("max_num_seqs", 0) *
                      std::max(1, value_.value("infer", nlohmann::json::object())
                                      .value("replicas", 1));
    if (slots > 0 && generations.get<int>() > slots)
      throw std::runtime_error(
          "interaction.dispatch.active_generations must not exceed the model slots "
          "of the plane (runtime.max_num_seqs times infer.replicas)");
  }
  if (interaction.contains("profiles")) {
    const auto& profiles = interaction.at("profiles");
    if (!profiles.is_object() || profiles.size() > 8)
      throw std::runtime_error(
          "interaction.profiles must contain at most eight profiles");
    for (const auto& [name, profile] : profiles.items()) {
      if (name.empty() || name.size() > 48 ||
          name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") !=
              std::string::npos ||
          !profile.is_object() || profile.contains("profiles") ||
          profile.contains("dispatch") ||
          !profile.contains("completion_policy") ||
          !profile.at("completion_policy").is_object() ||
          !profile.contains("max_prompt_tokens") ||
          !profile.at("max_prompt_tokens").is_number_integer() ||
          profile.at("max_prompt_tokens").get<int>() < 256 ||
          profile.at("max_prompt_tokens").get<int>() > 1048576)
        throw std::runtime_error(
            "interaction profile requires valid name, prompt and completion "
            "limits");
      const auto& policy = profile.at("completion_policy");
      const auto tokens = policy.value("max_tokens", 0);
      const auto total = policy.value("max_total_completion_tokens", 0);
      const auto rounds = policy.value("max_continuations", -1);
      const auto elapsed = policy.value("max_elapsed_time_ms", 0);
      if (tokens < 1 || tokens > 1048576 || total < tokens || total > 1048576 ||
          rounds < 0 || rounds > 32 || elapsed < 1 || elapsed > 3600000)
        throw std::runtime_error(
            "invalid interaction profile completion limits");
      auto document = value_;
      document["interaction"] = profile;
      DesiredStateV2Validator(document).ValidateInteraction();
    }
  }
  const auto protocol = interaction.value("response_protocol", std::string("default"));
  if (protocol != "default" && protocol != "public-v1")
    throw std::runtime_error("interaction.response_protocol must be default or public-v1");
  for (const auto* field : {"response_streaming_enabled", "action_explanations_enabled",
                            "thinking_enabled", "reasoning_summaries_enabled",
                            "reasoning_trace"}) {
    if (interaction.contains(field) && !interaction.at(field).is_boolean())
      throw std::runtime_error(std::string("interaction.") + field + " must be boolean");
  }
  if ((interaction.value("action_explanations_enabled", false) ||
       interaction.value("reasoning_summaries_enabled", false)) && protocol != "public-v1")
    throw std::runtime_error("public explanation functions require public-v1");
  if (interaction.value("reasoning_summaries_enabled", false) &&
      !interaction.value("thinking_enabled", false))
    throw std::runtime_error("reasoning summaries require thinking_enabled");
  if (protocol == "public-v1" && interaction.value("thinking_enabled", false) &&
      value_.value("runtime", nlohmann::json::object()).value("reasoning_parser", std::string{}).empty())
    throw std::runtime_error("public-v1 thinking requires runtime.reasoning_parser");
  if (protocol == "default") return;
  const auto id = interaction.value("response_skill_id", std::string{});
  const auto skills = value_.value("skills", nlohmann::json::object());
  const auto ids = skills.value("factory_skill_ids", nlohmann::json::array());
  if (id.empty() || !skills.value("enabled", false) ||
      std::find(ids.begin(), ids.end(), id) == ids.end())
    throw std::runtime_error("public-v1 requires an enabled Skills service and an attached response Skill");
}

void DesiredStateV2Validator::ValidateSkills() const {
  if (!value_.contains("skills")) {
    return;
  }
  RequireObject("skills");
  const std::string plane_mode = value_.value("plane_mode", std::string("llm"));
  if (plane_mode != "llm") {
    throw std::runtime_error("desired-state v2 skills are supported only for plane_mode=llm");
  }
  const auto& skills = value_.at("skills");
  const bool skills_enabled = FieldEnabledByDefault(skills, false);
  if (!skills_enabled && skills.contains("factory_skill_ids")) {
    throw std::runtime_error(
        "desired-state v2 skills.factory_skill_ids require skills.enabled=true");
  }
  if (skills.contains("programs")) {
    const auto& programs = skills.at("programs");
    const auto invalid_programs = [] {
      throw std::runtime_error(
          "desired-state v2 skills.programs must be an object {\"enabled\": bool, "
          "\"runner_image\": non-empty string, "
          "\"model_authoring\": {\"enabled\": bool, \"allowed_effects\": [...], "
          "\"max_call_tokens\": 1024..16384}, "
          "\"services\": [{\"name\": string, \"url\": string}]}");
    };
    if (!programs.is_object()) invalid_programs();
    for (const auto& [key, item] : programs.items()) {
      if (key == "enabled") {
        if (!item.is_boolean()) invalid_programs();
      } else if (key == "runner_image") {
        if (!item.is_string() || item.get<std::string>().empty()) invalid_programs();
      } else if (key == "model_authoring") {
        if (!item.is_object()) invalid_programs();
        for (const auto& [field, field_value] : item.items()) {
          if (field == "enabled") {
            if (!field_value.is_boolean()) invalid_programs();
          } else if (field == "allowed_effects") {
            if (!field_value.is_array()) invalid_programs();
            std::set<std::string> effects;
            for (const auto& effect : field_value) {
              if (!effect.is_string() ||
                  (effect != "read" && effect != "write" && effect != "network" &&
                   effect != "device") ||
                  !effects.insert(effect.get<std::string>()).second) {
                throw std::runtime_error(
                    "desired-state v2 skills.programs.model_authoring.allowed_effects items "
                    "must be unique values of read, write, network and device");
              }
            }
          } else if (field == "max_call_tokens") {
            if (!field_value.is_number_integer() || field_value.get<long long>() < 1024 ||
                field_value.get<long long>() > 16384) {
              invalid_programs();
            }
          } else {
            invalid_programs();
          }
        }
      } else if (key == "services") {
        // At most 8 services with unique names; plain HTTP endpoints of the
        // operator network (the controller transport has no TLS client).
        if (!item.is_array() || item.size() > 8) invalid_programs();
        std::set<std::string> names;
        for (const auto& service : item) {
          if (!service.is_object() || service.size() != 2 ||
              !service.value("name", nlohmann::json()).is_string() ||
              !service.value("url", nlohmann::json()).is_string()) {
            invalid_programs();
          }
          const auto name = service.at("name").get<std::string>();
          const auto url = service.at("url").get<std::string>();
          if (!PlaneServiceName::IsValid(name) || !names.insert(name).second) {
            throw std::runtime_error(
                "desired-state v2 skills.programs.services names must be unique and use "
                "a-z, 0-9 and '-' (at most 63 characters)");
          }
          if (!url.starts_with("http://") || url.size() > 512 ||
              url.find_first_of(" \t\r\n?#") != std::string::npos) {
            throw std::runtime_error(
                "desired-state v2 skills.programs.services url must be an http:// URL "
                "without a query (at most 512 characters)");
          }
        }
      } else {
        invalid_programs();
      }
    }
    if (programs.value("enabled", false) && !skills_enabled) {
      throw std::runtime_error(
          "desired-state v2 skills.programs.enabled requires skills.enabled=true");
    }
  }
  if (!skills_enabled) {
    return;
  }
  if (skills.contains("factory_skill_ids")) {
    if (!skills.at("factory_skill_ids").is_array()) {
      throw std::runtime_error("desired-state v2 skills.factory_skill_ids must be an array");
    }
    std::set<std::string> seen_skill_ids;
    for (const auto& item : skills.at("factory_skill_ids")) {
      if (!item.is_string() || item.get<std::string>().empty()) {
        throw std::runtime_error(
            "desired-state v2 skills.factory_skill_ids items must be non-empty strings");
      }
      if (!seen_skill_ids.insert(item.get<std::string>()).second) {
        throw std::runtime_error(
            "desired-state v2 skills.factory_skill_ids items must be unique");
      }
    }
  }
  ValidateStartBlock(skills, "skills");
}

void DesiredStateV2Validator::ValidateBrowsing() const {
  const auto* browsing =
      value_.contains("webgateway") && value_.at("webgateway").is_object()
          ? &value_.at("webgateway")
          : (value_.contains("browsing") && value_.at("browsing").is_object()
                 ? &value_.at("browsing")
                 : nullptr);
  if (browsing == nullptr) {
    return;
  }
  const std::string plane_mode = value_.value("plane_mode", std::string("llm"));
  if (plane_mode != "llm") {
    throw std::runtime_error("desired-state v2 webgateway is supported only for plane_mode=llm");
  }
  const bool browsing_enabled = FieldEnabledByDefault(*browsing, false);
  if (!browsing_enabled) {
    return;
  }
  if (browsing->contains("outbound_broker")) {
    const auto& broker = browsing->at("outbound_broker");
    if (!broker.is_object()) {
      throw std::runtime_error("desired-state v2 webgateway.outbound_broker must be an object");
    }
    for (const auto& [name, field] : broker.items()) {
      if (name == "enabled") {
        if (!field.is_boolean()) {
          throw std::runtime_error(
              "desired-state v2 webgateway.outbound_broker.enabled must be a boolean");
        }
      } else if (name == "image") {
        if (!field.is_string() || field.get<std::string>().empty()) {
          throw std::runtime_error(
              "desired-state v2 webgateway.outbound_broker.image must be a non-empty string");
        }
      } else {
        throw std::runtime_error(
            "desired-state v2 webgateway.outbound_broker." + name + " is not supported");
      }
    }
  }
  if (browsing->contains("publish")) {
    if (!browsing->at("publish").is_array()) {
      throw std::runtime_error("desired-state v2 webgateway.publish must be an array");
    }
    for (const auto& entry : browsing->at("publish")) {
      if (!entry.is_object()) {
        throw std::runtime_error("desired-state v2 webgateway.publish entries must be objects");
      }
      if (entry.contains("host_ip")) {
        if (!entry.at("host_ip").is_string()) {
          throw std::runtime_error(
              "desired-state v2 webgateway.publish.host_ip must be a string");
        }
        const std::string host_ip = entry.at("host_ip").get<std::string>();
        if (!host_ip.empty() && host_ip != "127.0.0.1" && host_ip != "::1") {
          throw std::runtime_error(
              "desired-state v2 webgateway.publish.host_ip must stay on loopback");
        }
      }
    }
  }
  if (browsing->contains("policy")) {
    if (!browsing->at("policy").is_object()) {
      throw std::runtime_error("desired-state v2 webgateway.policy must be an object");
    }
    const auto& policy = browsing->at("policy");
    if (policy.contains("cef_enabled") &&
        !policy.at("cef_enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.cef_enabled must be a boolean");
    }
    if (policy.contains("browser_session_enabled") &&
        !policy.at("browser_session_enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.browser_session_enabled must be a boolean");
    }
    if (policy.contains("rendered_browser_enabled") &&
        !policy.at("rendered_browser_enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.rendered_browser_enabled must be a boolean");
    }
    if (policy.contains("login_enabled") &&
        !policy.at("login_enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.login_enabled must be a boolean");
    }
    if (policy.contains("response_review_enabled") &&
        !policy.at("response_review_enabled").is_boolean()) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.response_review_enabled must be a boolean");
    }
    if (policy.contains("policy_version") &&
        !policy.at("policy_version").is_string()) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.policy_version must be a string");
    }
    const auto validate_domain_list = [&](const char* field_name) {
      if (!policy.contains(field_name)) {
        return;
      }
      if (!policy.at(field_name).is_array()) {
        throw std::runtime_error(
            std::string("desired-state v2 webgateway.policy.") + field_name + " must be an array");
      }
      std::set<std::string> seen_domains;
      for (const auto& item : policy.at(field_name)) {
        if (!item.is_string() || item.get<std::string>().empty()) {
          throw std::runtime_error(
              std::string("desired-state v2 webgateway.policy.") + field_name +
              " items must be non-empty strings");
        }
        if (!seen_domains.insert(item.get<std::string>()).second) {
          throw std::runtime_error(
              std::string("desired-state v2 webgateway.policy.") + field_name +
              " items must be unique");
        }
      }
    };
    validate_domain_list("allowed_domains");
    validate_domain_list("blocked_domains");
    validate_domain_list("blocked_targets");
    if (policy.contains("max_search_results") &&
        (!policy.at("max_search_results").is_number_integer() ||
         policy.at("max_search_results").get<int>() <= 0)) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.max_search_results must be a positive integer");
    }
    if (policy.contains("max_fetch_bytes") &&
        (!policy.at("max_fetch_bytes").is_number_integer() ||
         policy.at("max_fetch_bytes").get<int>() <= 0)) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.max_fetch_bytes must be a positive integer");
    }
    if (policy.contains("max_browser_sessions") &&
        (!policy.at("max_browser_sessions").is_number_integer() ||
         policy.at("max_browser_sessions").get<int>() < 1 ||
         policy.at("max_browser_sessions").get<int>() > 256)) {
      throw std::runtime_error(
          "desired-state v2 webgateway.policy.max_browser_sessions must be in "
          "the range [1, 256]");
    }
    if (policy.contains("browser_session_idle_timeout_seconds") &&
        (!policy.at("browser_session_idle_timeout_seconds")
              .is_number_integer() ||
         policy.at("browser_session_idle_timeout_seconds").get<int>() < 30 ||
         policy.at("browser_session_idle_timeout_seconds").get<int>() >
             86400)) {
      throw std::runtime_error("desired-state v2 "
                               "webgateway.policy.browser_session_idle_timeout_"
                               "seconds must be in the range [30, 86400]");
    }
  }
  ValidateStartBlock(*browsing, "webgateway");
}

void DesiredStateV2Validator::ValidateHooks() const {
  if (!value_.contains("hooks")) {
    return;
  }
  RequireObject("hooks");
  const auto& hooks = value_.at("hooks");
  if (!hooks.contains("post_deploy_script") || hooks.at("post_deploy_script").is_null()) return;
  if (!hooks.at("post_deploy_script").is_string())
    throw std::runtime_error("post_deploy_script must be a string");
  auto path = hooks.at("post_deploy_script").get<std::string>();
  constexpr std::string_view prefix = "bundle://";
  if (path.starts_with(prefix)) path.erase(0, prefix.size());
  if (!IsRelativePlanePath(path)) {
    throw std::runtime_error("post_deploy_script must be a relative path in the plane bundle");
  }
}

void DesiredStateV2Validator::RequireObject(const char* field_name) const {
  if (!value_.at(field_name).is_object()) {
    throw std::runtime_error(std::string("desired-state v2 ") + field_name + " must be an object");
  }
}

void DesiredStateV2Validator::ValidateStartBlock(
    const nlohmann::json& service_json,
    const char* service_name) const {
  ValidateEnvironmentNames(service_json);
  if (service_json.contains("publish") && service_json.at("publish").is_array()) {
    for (const auto& port : service_json.at("publish")) {
      if (port.is_object() && port.contains("host_ip") &&
          (!port.at("host_ip").is_string() ||
           !IsPublishAddress(port.at("host_ip").get<std::string>())))
        throw std::runtime_error("desired-state v2 publish.host_ip must be an IP address");
    }
  }
  if (!service_json.contains("start")) {
    return;
  }
  if (!service_json.at("start").is_object()) {
    throw std::runtime_error(
        std::string("desired-state v2 ") + service_name + ".start must be an object");
  }
  const auto& start = service_json.at("start");
  const std::string start_type = start.value("type", "");
  if (start_type == "script" && start.value("script_ref", std::string{}).empty()) {
    throw std::runtime_error(
        std::string("desired-state v2 ") + service_name + ".start.script_ref is required");
  }
  if (start_type == "command" && start.value("command", std::string{}).empty()) {
    throw std::runtime_error(
        std::string("desired-state v2 ") + service_name + ".start.command is required");
  }
}

}  // namespace naim
