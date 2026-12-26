#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <sstream>

#include "naim/runtime/office/office_controller_model.h"
#include "naim/runtime/office/office_controller_reflection_tools.h"
#include "naim/runtime/office/office_server.h"

namespace {

std::string GetEnvOr(const char* name, const char* fallback) {
  const char* value = std::getenv(name);
  return value != nullptr && *value != '\0' ? std::string(value) : std::string(fallback);
}

std::vector<std::string> SplitList(const std::string& text) {
  std::vector<std::string> items;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      items.push_back(item);
    }
  }
  return items;
}

int RunOffice() {
  naim::office::OfficeRuntimeConfig config;
  config.plane_name = GetEnvOr("NAIM_PLANE_NAME", "unknown");
  config.instance_name = GetEnvOr("NAIM_INSTANCE_NAME", "office-unknown");
  config.node_name = GetEnvOr("NAIM_NODE_NAME", "unknown");
  config.control_root = GetEnvOr("NAIM_CONTROL_ROOT", "");
  config.controller_url = GetEnvOr("NAIM_CONTROLLER_URL", "http://controller.internal:18080");
  config.plane_runtime_token = GetEnvOr("NAIM_PLANE_RUNTIME_TOKEN", "");
  config.db_path = GetEnvOr("NAIM_OFFICE_DB_PATH", "/naim/private/office.sqlite");
  config.status_path =
      GetEnvOr("NAIM_OFFICE_RUNTIME_STATUS_PATH", "/naim/private/office-runtime-status.json");
  config.listen_host = GetEnvOr("NAIM_OFFICE_LISTEN_HOST", config.listen_host.c_str());
  config.port = std::stoi(GetEnvOr("NAIM_OFFICE_PORT", "18160"));
  const auto office = nlohmann::json::parse(GetEnvOr("NAIM_OFFICE_CONFIG_JSON", "{}"));
  config.office = naim::office::OfficeConfig::FromJson(
      office, SplitList(GetEnvOr("NAIM_OFFICE_MODULES", "infer")));

  std::cout << "[naim-office] booting plane=" << config.plane_name
            << " instance=" << config.instance_name << " port=" << config.port
            << " workers=" << config.office.limits.max_active_workers << "\n";
  std::cout.flush();

  naim::office::OfficeControllerModel::Settings model_settings{
      config.controller_url, config.plane_name, config.instance_name, config.node_name,
      config.plane_runtime_token};
  // A model call must end before the task lease expires. Otherwise the lease
  // returns the task to the board while the agent still works on it.
  model_settings.timeout_ms = std::clamp(config.office.limits.lease_seconds * 1000 - 10000,
                                         20000, model_settings.timeout_ms);
  auto reflection_tools =
      std::make_unique<naim::office::OfficeControllerReflectionTools>(model_settings);
  auto model = std::make_unique<naim::office::OfficeControllerModel>(std::move(model_settings));
  // The server lives until std::_Exit: a detached worker can still use it.
  auto* server = new naim::office::OfficeServer(std::move(config), std::move(model),
                                                std::move(reflection_tools));
  return server->Run();
}

}  // namespace

int main() {
  int code = 1;
  try {
    code = RunOffice();
  } catch (const std::exception& error) {
    std::cerr << "naim-officed: " << error.what() << "\n";
  }
  std::cout.flush();
  std::cerr.flush();
  // A worker can still wait for a long model call. Its lease returns the
  // task after the restart, so the process ends without waiting for it.
  std::_Exit(code);
}
