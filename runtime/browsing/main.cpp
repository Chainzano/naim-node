#include "naim/runtime/browsing/browsing_server.h"
#include "naim/runtime/browsing/cef_browser_backend.h"
#include "naim/runtime/browsing/cef_support.h"
#include <chrono>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

std::string GetEnvOr(const char* name, const char* fallback) {
  const char* value = std::getenv(name);
  return value != nullptr && *value != '\0' ? std::string(value) : std::string(fallback);
}

std::string GetEnvAnyOr(
    std::initializer_list<const char*> names,
    const char* fallback) {
  for (const char* name : names) {
    const char* value = std::getenv(name);
    if (value != nullptr && *value != '\0') {
      return std::string(value);
    }
  }
  return std::string(fallback);
}

std::filesystem::path DefaultCefCacheRoot(const std::filesystem::path& state_root) {
  if (state_root.has_parent_path()) {
    return state_root.parent_path() / "cef-cache";
  }
  return state_root / "cef-cache";
}

int GetEnvIntAnyOr(std::initializer_list<const char*> names, int fallback) {
  for (const char* name : names) {
    const char* value = std::getenv(name);
    if (value != nullptr && *value != '\0') {
      return std::stoi(value);
    }
  }
  return fallback;
}

std::size_t GetEnvSizeAnyOr(
    std::initializer_list<const char*> names,
    std::size_t fallback,
    std::size_t minimum,
    std::size_t maximum) {
  for (const char* name : names) {
    const char* value = std::getenv(name);
    if (value != nullptr && *value != '\0') {
      return std::clamp<std::size_t>(std::stoull(value), minimum, maximum);
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const int cef_subprocess_code = naim::browsing::MaybeRunCefSubprocess(argc, argv);
    if (cef_subprocess_code >= 0) {
      return cef_subprocess_code;
    }

    naim::browsing::BrowsingRuntimeConfig config;
    config.listen_host = GetEnvOr("NAIM_WEBGATEWAY_LISTEN_HOST", "0.0.0.0");
    config.plane_name = GetEnvOr("NAIM_PLANE_NAME", "unknown");
    config.instance_name = GetEnvOr("NAIM_INSTANCE_NAME", "webgateway-unknown");
    config.instance_role = GetEnvOr("NAIM_INSTANCE_ROLE", "webgateway");
    config.node_name = GetEnvOr("NAIM_NODE_NAME", "unknown");
    config.control_root = GetEnvOr("NAIM_CONTROL_ROOT", "");
    config.controller_url = GetEnvOr("NAIM_CONTROLLER_URL", "http://controller.internal:18080");
    config.egress_url = GetEnvOr("NAIM_EGRESS_URL", "http://outbound-broker:18160");
    config.status_path = GetEnvAnyOr(
        {"NAIM_WEBGATEWAY_RUNTIME_STATUS_PATH", "NAIM_BROWSING_RUNTIME_STATUS_PATH"},
        "/naim/private/webgateway-runtime-status.json");
    config.state_root = GetEnvAnyOr(
        {"NAIM_WEBGATEWAY_STATE_ROOT", "NAIM_BROWSING_STATE_ROOT"},
        "/naim/private/sessions");
    config.audit_log_max_bytes = GetEnvSizeAnyOr(
        {"NAIM_WEBGATEWAY_AUDIT_LOG_MAX_BYTES", "NAIM_BROWSING_AUDIT_LOG_MAX_BYTES"},
        config.audit_log_max_bytes,
        1024U * 1024U,
        1024ULL * 1024ULL * 1024ULL);
    config.audit_log_archive_count = GetEnvSizeAnyOr(
        {"NAIM_WEBGATEWAY_AUDIT_LOG_ARCHIVE_COUNT",
         "NAIM_BROWSING_AUDIT_LOG_ARCHIVE_COUNT"},
        config.audit_log_archive_count,
        1,
        64);
    config.audit_log_compression_level = std::clamp(
        GetEnvIntAnyOr(
            {"NAIM_WEBGATEWAY_AUDIT_LOG_COMPRESSION_LEVEL",
             "NAIM_BROWSING_AUDIT_LOG_COMPRESSION_LEVEL"},
            config.audit_log_compression_level),
        1,
        19);
    const auto cef_cache_root = GetEnvAnyOr(
        {"NAIM_WEBGATEWAY_CEF_CACHE_ROOT", "NAIM_BROWSING_CEF_CACHE_ROOT"},
        DefaultCefCacheRoot(config.state_root).string().c_str());
    config.port =
        GetEnvIntAnyOr({"NAIM_WEBGATEWAY_PORT", "NAIM_BROWSING_PORT"}, 18130);
    config.policy = naim::browsing::BrowsingServer::ParsePolicyJson(
        GetEnvAnyOr({"NAIM_WEBGATEWAY_POLICY_JSON", "NAIM_BROWSING_POLICY_JSON"}, "{}"));

    std::cout << "[naim-webgateway] booting plane=" << config.plane_name
              << " instance=" << config.instance_name << "\n";
    std::cout << "[naim-webgateway] state_root=" << config.state_root.string() << "\n";
    std::cout << "[naim-webgateway] cef_cache_root=" << cef_cache_root << "\n";
    std::cout << "[naim-webgateway] status_path=" << config.status_path.string() << "\n";
    std::cout << "[naim-webgateway] port=" << config.port << "\n";
    std::cout << "[naim-webgateway] cef_build=" << naim::browsing::CefBuildSummary() << "\n";
    std::cout.flush();

    const bool cef_smoke_test = argc == 2 && std::string(argv[1]) == "--cef-smoke-test";
    if (naim::browsing::CefBuildEnabled() && cef_smoke_test) {
      naim::browsing::InitializeCefOrThrow(
          argc,
          argv,
          cef_cache_root,
          naim::browsing::CurrentExecutablePath());
    }

    if (cef_smoke_test) {
      bool rendered = false;
      {
        naim::browsing::CefBrowserBackend browser(config.state_root);
        std::string error;
        rendered = browser.VerifyJavascript(&error);
        std::cout << "cef_javascript_rendered=" << (rendered ? "true" : "false")
                  << "\n";
        if (!rendered)
          std::cerr << "CEF smoke test failed: " << error << "\n";
      }
      if (naim::browsing::CefRuntimeEnabled())
        naim::browsing::ShutdownCef();
      return rendered ? 0 : 1;
    }

    naim::browsing::BrowsingServer server(std::move(config));
    const int exit_code = server.Run();
    if (naim::browsing::CefRuntimeEnabled()) {
      naim::browsing::ShutdownCef();
    }
    return exit_code;
  } catch (const std::exception& error) {
    std::cerr << "naim-webgatewayd: " << error.what() << "\n";
    if (naim::browsing::CefBuildEnabled() && naim::browsing::CefRuntimeEnabled()) {
      naim::browsing::ShutdownCef();
    }
    return 1;
  }
}
