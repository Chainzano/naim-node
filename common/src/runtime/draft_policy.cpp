#include "naim/runtime/draft_policy.h"

#include <algorithm>
#include <climits>
#include <regex>
#include <stdexcept>

namespace naim::runtime {
namespace {
using json = nlohmann::json;

int Rank(const json& profile) {
  if (profile == "rtx_pro_6000") return 3;
  if (profile == "gb10") return 2;
  if (profile == "strix_halo") return 1;
  if (profile == "generic") return 0;
  throw std::runtime_error("Unknown draft replica profile");
}

// Place the sidecar on the faster devices. Keep one fallback replica.
std::vector<bool> DraftSlots(const json& profiles) {
  std::vector<bool> slots(profiles.size());
  auto remaining = profiles.size() / 2;
  for (int rank = 3; rank > 0 && remaining; --rank) {
    for (std::size_t i = 0; i < slots.size() && remaining; ++i) {
      if (Rank(profiles[i]) == rank) {
        slots[i] = true;
        --remaining;
      }
    }
  }
  return slots;
}

std::string Task(const std::string& body) {
  const auto request = json::parse(body, nullptr, false);
  if (!request.is_object()) return {};
  // Short replies have little decode time to amortize a sidecar. Keep the
  // established MTP path for bounded replies, including structured extraction.
  for (const auto* key : {"max_completion_tokens", "max_tokens", "n_predict"}) {
    const auto limit = request.find(key);
    if (limit != request.end() && limit->is_number_integer() && *limit > 0 && *limit <= 192) {
      return {};
    }
  }
  const auto metadata = request.find("metadata");
  if (metadata != request.end() && metadata->is_object()) {
    const auto hint = metadata->find("naim_task");
    if (hint != metadata->end() && hint->is_string()) return hint->get<std::string>();
  }
  const auto format = request.find("response_format");
  if (format != request.end() && format->is_object() && format->contains("type") &&
      (format->at("type") == "json_object" || format->at("type") == "json_schema")) {
    return "json";
  }
  const json* prompt = request.contains("prompt") ? &request.at("prompt") : nullptr;
  if (request.contains("messages") && request.at("messages").is_array()) {
    for (const auto& msg : request.at("messages")) {
      if (msg.is_object() && msg.contains("role") && msg.at("role") == "user" &&
          msg.contains("content"))
        prompt = &msg.at("content");
    }
  }
  if (prompt && prompt->is_string()) {
    const auto& text = prompt->get_ref<const std::string&>();
    for (const auto* mark : {"```", "Python", "python", "C++", "Rust", "JavaScript", "SQL"}) {
      if (text.find(mark) != std::string::npos) return "code";
    }
    if (text.find("JSON") != std::string::npos || text.find("json") != std::string::npos) {
      return "json";
    }
  }
  return {};
}
}  // namespace

void ValidateDraftConfig(const json& config) {
  const auto method = config.value("method", json());
  const auto count = config.value("num_speculative_tokens", json());
  if (!count.is_number_integer() || count < 1 || count > INT_MAX) {
    throw std::runtime_error("Expected positive num_speculative_tokens");
  }
  const auto family = config.value("draft_family", json("qwen4"));
  if (family != "qwen4" && family != "muse-glimmer") {
    throw std::runtime_error("Expected draft_family qwen4 or muse-glimmer");
  }
  if (method == "mtp") {
    if (family == "muse-glimmer") throw std::runtime_error("Muse has no MTP draft");
    return;
  }
  if (method != "auto" && method != "dflash2") {
    throw std::runtime_error("Expected llama.cpp method mtp, dflash2 or auto");
  }
  const auto file = config.value("draft_file", json());
  static const std::regex leaf(R"([A-Za-z0-9_-][A-Za-z0-9_.-]*\.gguf)");
  const int maximum = family == "muse-glimmer" ? 15 : 7;
  if (count > maximum || !file.is_string() || file.get_ref<const std::string&>().size() > 255 ||
      !std::regex_match(file.get_ref<const std::string&>(), leaf)) {
    throw std::runtime_error("Expected DFlash2 draft_file and 1 to " +
                             std::to_string(maximum) + " draft tokens");
  }
  if (method == "auto") {
    const auto profiles = config.value("replica_profiles", json());
    if (!profiles.is_array() || profiles.size() < 2) {
      throw std::runtime_error("Auto drafting requires two or more replica_profiles");
    }
    int best = 0;
    for (const auto& profile : profiles) best = std::max(best, Rank(profile));
    if (!best) throw std::runtime_error("Auto drafting requires a known GPU");
  }
}

json ReplicaDraftConfig(const json& config, std::size_t index) {
  ValidateDraftConfig(config);
  if (!DraftSlots(config.at("replica_profiles")).at(index)) {
    if (config.value("draft_family", "") == "muse-glimmer") return json::object();
    return {{"method", "mtp"}, {"num_speculative_tokens", 2}};
  }
  auto local = config;
  local.erase("replica_profiles");
  local["method"] = "dflash2";
  return local;
}

std::vector<std::string> DraftCandidates(const json& config,
                                         const std::vector<std::string>& upstreams,
                                         const std::vector<std::string>& ready,
                                         const std::string& body) {
  const auto& profiles = config.at("replica_profiles");
  const auto slots = DraftSlots(profiles);
  // Muse benefits from DFlash2 even for short tool calls. Keep the plain
  // replica available when the draft is missing or its server is unhealthy.
  const bool muse = config.value("draft_family", "") == "muse-glimmer";
  const auto task = muse ? std::string{} : Task(body);
  std::vector<std::string> preferred;
  for (std::size_t i = 0; i < upstreams.size(); ++i) {
    if (!slots.at(i) || std::find(ready.begin(), ready.end(), upstreams[i]) == ready.end())
      continue;
    const bool halo = profiles.at(i) == "strix_halo";
    if (muse || task == "json" || (task == "code" && !halo) || (task == "prose" && halo)) {
      preferred.push_back(upstreams[i]);
    }
  }
  if (!preferred.empty()) return preferred;
  for (std::size_t i = 0; i < upstreams.size(); ++i) {
    if (!slots.at(i) && std::find(ready.begin(), ready.end(), upstreams[i]) != ready.end()) {
      preferred.push_back(upstreams[i]);
    }
  }
  return preferred.empty() ? ready : preferred;
}

}  // namespace naim::runtime
