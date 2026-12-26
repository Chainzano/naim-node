#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace naim::runtime {

void ValidateDraftConfig(const nlohmann::json& config);
nlohmann::json ReplicaDraftConfig(const nlohmann::json& config, std::size_t index);
std::vector<std::string> DraftCandidates(const nlohmann::json& config,
                                         const std::vector<std::string>& upstreams,
                                         const std::vector<std::string>& ready,
                                         const std::string& body);

}  // namespace naim::runtime
