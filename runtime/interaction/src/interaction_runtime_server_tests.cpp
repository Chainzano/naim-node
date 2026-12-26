#include "naim/api/interaction/interaction_http_service.h"
#include "default_settings.h"
#include "naim/control/interaction/provided_context_policy.h"
#include <array>
#include <chrono>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "naim/control/interaction/interaction_types.h"
#include "naim/core/platform_compat.h"
#include "naim/http/controller_http_transport.h"
#include "naim/http/scoped_interaction_client_cancellation.h"

#define private public
#include "naim/runtime/interaction/interaction_runtime_server.h"
#undef private

#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_kv_scope.h"
#include "naim/control/interaction/interaction_payload_builder.h"
#include "naim/control/interaction/interaction_runtime_request_codec.h"
#include "naim/control/interaction/interaction_service.h"
#include "naim/control/skills/plane_skills_service.h"
#include "naim/control/skills/plane_tools_service.h"
#include "naim/runtime/interaction/tool_disclosure_service.h"
#include "naim/security/crypto_utils.h"
#include "naim/state/state_json.h"

using naim::FindHttpHeaderValue;
using naim::HttpRequest;
using naim::HttpResponse;
using naim::OpenInteractionStreamRequest;
using naim::ParseControllerEndpointTarget;
using naim::ScopedInteractionClientCancellation;
using naim::controller::InteractionHttpService;
using naim::controller::InteractionHttpSupport;

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

class TempDir final {
 public:
  TempDir() {
    path_ = std::filesystem::temp_directory_path() /
            ("naim-interaction-runtime-tests-" + std::to_string(getpid()) + "-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path_);
  }

  ~TempDir() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  const std::filesystem::path& path() const {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

class SsePathCaptureServer final {
 public:
  SsePathCaptureServer() {
    naim::platform::EnsureSocketsInitialized();
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (!naim::platform::IsSocketValid(listen_fd_)) {
      throw std::runtime_error("failed to create SSE capture server socket");
    }

    int yes = 1;
#if defined(_WIN32)
    setsockopt(
        listen_fd_,
        SOL_SOCKET,
        SO_REUSEADDR,
        reinterpret_cast<const char*>(&yes),
        sizeof(yes));
#else
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to bind SSE capture server: " + error);
    }
    if (listen(listen_fd_, 1) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to listen SSE capture server: " + error);
    }

    sockaddr_in bound_addr{};
    socklen_t bound_size = sizeof(bound_addr);
    if (getsockname(
            listen_fd_,
            reinterpret_cast<sockaddr*>(&bound_addr),
            &bound_size) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to inspect SSE capture server: " + error);
    }
    port_ = ntohs(bound_addr.sin_port);
    thread_ = std::thread([this]() { Serve(); });
  }

  ~SsePathCaptureServer() {
    stop_requested_.store(true);
    if (port_ > 0) {
      const auto wake_fd = socket(AF_INET, SOCK_STREAM, 0);
      if (naim::platform::IsSocketValid(wake_fd)) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port_));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        (void)connect(wake_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        naim::platform::CloseSocket(wake_fd);
      }
    }
    if (naim::platform::IsSocketValid(listen_fd_)) {
      naim::platform::CloseSocket(listen_fd_);
    }
    Wait();
  }

  int port() const { return port_; }
  void Wait() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }
  std::string request_line() const { return request_line_; }
  std::string request_body() const { return request_body_; }

private:
  void Serve() {
    sockaddr_in client_addr{};
    socklen_t client_size = sizeof(client_addr);
    const auto client_fd =
        accept(listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_size);
    if (!naim::platform::IsSocketValid(client_fd)) {
      return;
    }
    if (stop_requested_.load()) {
      naim::platform::CloseSocket(client_fd);
      return;
    }

    char buffer[4096];
    std::string request;
    std::size_t expected = 0;
    for (;;) {
      const auto count = recv(client_fd, buffer, sizeof(buffer), 0);
      if (count <= 0)
        break;
      request.append(buffer, static_cast<std::size_t>(count));
      const auto end = request.find("\r\n\r\n");
      if (end != std::string::npos && expected == 0) {
        const auto length =
            FindHttpHeaderValue(request.substr(0, end), "content-length");
        expected = end + 4 + (length ? std::stoull(*length) : 0);
      }
      if (expected && request.size() >= expected)
        break;
    }
    const auto end = request.find("\r\n\r\n");
    if (end != std::string::npos)
      request_body_ = request.substr(end + 4);
    const std::size_t line_end = request.find("\r\n");
    request_line_ = request.substr(0, line_end == std::string::npos ? request.size() : line_end);

    const std::string body =
        "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\n"
        "data: [DONE]\n\n";
    std::ostringstream response;
    response << "HTTP/1.1 200 OK\r\n";
    response << "Content-Type: text/event-stream\r\n";
    response << "Content-Length: " << body.size() << "\r\n";
    response << "Connection: close\r\n\r\n";
    response << body;
    const std::string serialized = response.str();
    const char* data = serialized.c_str();
    std::size_t remaining = serialized.size();
    while (remaining > 0) {
      const auto written = send(client_fd, data, remaining, 0);
      if (written <= 0) {
        break;
      }
      data += written;
      remaining -= static_cast<std::size_t>(written);
    }
    naim::platform::CloseSocket(client_fd);
  }

  naim::platform::SocketHandle listen_fd_ = naim::platform::kInvalidSocket;
  int port_ = 0;
  std::atomic<bool> stop_requested_{false};
  std::thread thread_;
  std::string request_line_, request_body_;
};

class ProvidedPayloadCaptureServer final {
 public:
  explicit ProvidedPayloadCaptureServer(int mode = 0)
      : mode_(mode), json_reply_(mode <= 0) {
    naim::platform::EnsureSocketsInitialized();
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (!naim::platform::IsSocketValid(listen_fd_)) {
      throw std::runtime_error("failed to create SSE capture server socket");
    }

    int yes = 1;
#if defined(_WIN32)
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
        0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to bind SSE capture server: " + error);
    }
    if (listen(listen_fd_, 1) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to listen SSE capture server: " + error);
    }

    sockaddr_in bound_addr{};
    socklen_t bound_size = sizeof(bound_addr);
    if (getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound_addr),
                    &bound_size) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to inspect SSE capture server: " +
                               error);
    }
    port_ = ntohs(bound_addr.sin_port);
    thread_ = std::thread([this]() { Serve(); });
  }

  ~ProvidedPayloadCaptureServer() {
    stop_requested_.store(true);
    if (port_ > 0) {
      const auto wake_fd = socket(AF_INET, SOCK_STREAM, 0);
      if (naim::platform::IsSocketValid(wake_fd)) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port_));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        (void)connect(wake_fd, reinterpret_cast<sockaddr*>(&addr),
                      sizeof(addr));
        naim::platform::CloseSocket(wake_fd);
      }
    }
    if (naim::platform::IsSocketValid(listen_fd_)) {
      naim::platform::CloseSocket(listen_fd_);
    }
    Wait();
  }

  int port() const { return port_; }
  bool request_received() const { return request_received_.load(); }
  int chat_requests() const { return chat_requests_.load(); }
  int tokenizer_requests() const { return tokenizer_requests_.load(); }
  bool connection_pending() const {
    naim::platform::PollFd pending{};
    pending.fd = listen_fd_;
    pending.events = POLLIN;
    return connection_received_.load() ||
           naim::platform::Poll(&pending, 1, 0) > 0;
  }
  void Wait() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }
  std::string request_line() const { return request_line_; }
  std::string request_body() const { return request_body_; }
  bool client_disconnected() const { return client_disconnected_.load(); }

 private:
  void Serve() {
    // A fixture failure must not hide the execution error in an unbounded
    // accept.
    naim::platform::PollFd listener{};
    listener.fd = listen_fd_;
    listener.events = POLLIN;
    if (naim::platform::Poll(&listener, 1, 3000) <= 0) return;
    sockaddr_in client_addr{};
    socklen_t client_size = sizeof(client_addr);
    const auto client_fd = accept(
        listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_size);
    if (!naim::platform::IsSocketValid(client_fd)) {
      return;
    }
    connection_received_.store(true);
    if (stop_requested_.load()) {
      naim::platform::CloseSocket(client_fd);
      return;
    }

    char buffer[4096];
    const auto read_count = recv(client_fd, buffer, sizeof(buffer), 0);
    std::string request =
        read_count > 0
            ? std::string(buffer, static_cast<std::size_t>(read_count))
            : "";
    const std::size_t line_end = request.find("\r\n");
    request_line_ = request.substr(
        0, line_end == std::string::npos ? request.size() : line_end);

    const auto headers_end = request.find("\r\n\r\n");
    const auto length_at = request.find("Content-Length:");
    if (headers_end != std::string::npos && length_at != std::string::npos) {
      const auto length = std::stoul(request.substr(length_at + 15));
      if (length > 512 * 1024)
        throw std::runtime_error("test request exceeds capture limit");
      while (request.size() < headers_end + 4 + length) {
        const auto count = recv(client_fd, buffer, sizeof(buffer), 0);
        if (count <= 0) break;
        request.append(buffer, static_cast<std::size_t>(count));
      }
      request_body_ = request.substr(headers_end + 4, length);
    }
    request_received_.store(true);
    if (request_line_.starts_with("POST /v1/chat/completions "))
      ++chat_requests_;
    if (request_line_.starts_with("POST /tokenize "))
      ++tokenizer_requests_;
    if (mode_ == -3 && request_line_.starts_with("POST /tokenize ")) {
      const std::string body = R"({"count":42,"max_model_len":8192})";
      const std::string reply = "HTTP/1.1 200 OK\r\nContent-Type: "
                                "application/json\r\nContent-Length: " +
                                std::to_string(body.size()) +
                                "\r\nConnection: close\r\n\r\n" + body;
      (void)send(client_fd, reply.data(), reply.size(), 0);
      naim::platform::CloseSocket(client_fd);
      Serve();
      return;
    }
    if (mode_ >= 14) {
      std::string headers;
      if (mode_ == 15)
        headers = "HTTP/1.1 200 OK\r\nContent-Type: "
                  "text/event-stream\r\nx-naim-context-mode: "
                  "provided_only\r\nConnection: close\r\n\r\n";
      else if (mode_ == 16)
        headers =
            "HTTP/1.1 100 Continue\r\nx-naim-context-mode: "
            "provided_only\r\n\r\n";
      if (!headers.empty())
        (void)send(client_fd, headers.data(), headers.size(), 0);
      naim::platform::PollFd waiting{};
      waiting.fd = client_fd;
      waiting.events = POLLIN;
      if (naim::platform::Poll(&waiting, 1, 2500) > 0)
        client_disconnected_.store(recv(client_fd, buffer, sizeof(buffer), 0) ==
                                   0);
      naim::platform::CloseSocket(client_fd);
      return;
    }
    if (mode_ == 3 || mode_ == 4) {
      if (mode_ == 4) {
        const std::string headers =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: "
            "close\r\n\r\n";
        (void)send(client_fd, headers.data(), headers.size(), 0);
      }
      naim::platform::PollFd poll_fd{};
      poll_fd.fd = client_fd;
      poll_fd.events = POLLIN;
      if (naim::platform::Poll(&poll_fd, 1, 2500) > 0)
        client_disconnected_.store(recv(client_fd, buffer, sizeof(buffer), 0) ==
                                   0);
      naim::platform::CloseSocket(client_fd);
      return;
    }
    const std::string body =
        mode_ < 0 && mode_ != -3
            ? nlohmann::json{{"count", mode_ == -1 ? 42 : 2000000},
                             {"max_model_len", 1048576}}
                  .dump()
        : json_reply_
            ? R"({"choices":[{"message":{"role":"assistant","content":"{\"answer\":\"public result\"}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}})"
            : "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\n"
              "data: [DONE]\n\n";
    const std::string controller_body =
        "data: {\"choices\":[{\"delta\":{\"content\":\"" +
        std::string(mode_ == 5 || mode_ == 10
                        ? "{\\\"answer\\\":\\\"public result\\\"}"
                        : "LEAK_PRIVATE_DRAFT") +
        "\"}}]}\n\ndata: [DONE]\n\n";
    const auto &reply_body = mode_ >= 5 ? controller_body : body;
    std::ostringstream response;
    if (mode_ == 9 || mode_ == 10)
      response << "HTTP/1.1 100 Continue\r\nx-naim-context-mode: "
                  "provided_only\r\n\r\n";
    response << "HTTP/1.1 200 OK\r\n";
    response << (json_reply_ ? "Content-Type: application/json\r\n"
                             : "Content-Type: text/event-stream\r\n");
    if (mode_ == 2)
      response << "Transfer-Encoding: chunked\r\n";
    else
      response << "Content-Length: " << reply_body.size() << "\r\n";
    if (mode_ == 5 || mode_ == 8 || mode_ == 10 || mode_ == 12)
      response << "x-naim-context-mode: provided_only\r\n";
    if (mode_ == 7 || mode_ == 8) response << "X-Naim-Context-Mode: wrong\r\n";
    if (mode_ == 11) response << "x-naim-context-mode: provided_only_extra\r\n";
    if (mode_ == 12) response << "X-Naim-Context-Mode: provided_only\r\n";
    response << "Connection: close\r\n\r\n";
    if (mode_ == 2) {
      for (std::size_t offset = 0; offset < body.size(); offset += 5) {
        const auto bytes = std::min<std::size_t>(5, body.size() - offset);
        response << std::hex << bytes << "\r\n"
                 << body.substr(offset, bytes) << "\r\n";
      }
      response << "0\r\n\r\n";
    } else
      response << reply_body;
    const std::string serialized = response.str();
    const char* data = serialized.c_str();
    std::size_t remaining = serialized.size();
    while (remaining > 0) {
      const auto written = send(client_fd, data, remaining, 0);
      if (written <= 0) {
        break;
      }
      data += written;
      remaining -= static_cast<std::size_t>(written);
    }
    if (mode_ >= 6 && mode_ != 10) {
      naim::platform::PollFd poll_fd{};
      poll_fd.fd = client_fd;
      poll_fd.events = POLLIN;
      if (naim::platform::Poll(&poll_fd, 1, 2500) > 0)
        client_disconnected_.store(recv(client_fd, buffer, sizeof(buffer), 0) ==
                                   0);
    }
    naim::platform::CloseSocket(client_fd);
  }

  naim::platform::SocketHandle listen_fd_ = naim::platform::kInvalidSocket;
  int port_ = 0;
  std::atomic<bool> stop_requested_{false};
  int mode_ = 0;
  std::atomic<bool> request_received_{false};
  std::atomic<bool> connection_received_{false};
  std::atomic<int> chat_requests_{0};
  std::atomic<int> tokenizer_requests_{0};
  bool json_reply_ = true;
  std::string request_body_;
  std::atomic<bool> client_disconnected_{false};
  std::thread thread_;
  std::string request_line_;
};

class SkillsRuntimeMockServer final {
 public:
  SkillsRuntimeMockServer() {
    naim::platform::EnsureSocketsInitialized();
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (!naim::platform::IsSocketValid(listen_fd_)) {
      throw std::runtime_error("failed to create skills mock server socket");
    }

    int yes = 1;
#if defined(_WIN32)
    setsockopt(
        listen_fd_,
        SOL_SOCKET,
        SO_REUSEADDR,
        reinterpret_cast<const char*>(&yes),
        sizeof(yes));
#else
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to bind skills mock server: " + error);
    }
    if (listen(listen_fd_, 2) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to listen skills mock server: " + error);
    }
    sockaddr_in bound_addr{};
    socklen_t bound_size = sizeof(bound_addr);
    if (getsockname(
            listen_fd_,
            reinterpret_cast<sockaddr*>(&bound_addr),
            &bound_size) != 0) {
      const auto error = naim::platform::LastSocketErrorMessage();
      naim::platform::CloseSocket(listen_fd_);
      throw std::runtime_error("failed to inspect skills mock server: " + error);
    }
    port_ = ntohs(bound_addr.sin_port);
    thread_ = std::thread([this]() { Serve(); });
  }

  ~SkillsRuntimeMockServer() {
    stop_requested_.store(true);
    Wake();
    if (naim::platform::IsSocketValid(listen_fd_)) {
      naim::platform::CloseSocket(listen_fd_);
    }
    Wait();
  }

  int port() const { return port_; }

  void Wait() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }

 private:
  void Wake() {
    if (port_ <= 0) {
      return;
    }
    const auto wake_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (!naim::platform::IsSocketValid(wake_fd)) {
      return;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    (void)connect(wake_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    naim::platform::CloseSocket(wake_fd);
  }

  void SendJson(naim::platform::SocketHandle client_fd, const nlohmann::json& payload) {
    const std::string body = payload.dump();
    std::ostringstream response;
    response << "HTTP/1.1 200 OK\r\n";
    response << "Content-Type: application/json\r\n";
    response << "Content-Length: " << body.size() << "\r\n";
    response << "Connection: close\r\n\r\n";
    response << body;
    const std::string serialized = response.str();
    const char* data = serialized.c_str();
    std::size_t remaining = serialized.size();
    while (remaining > 0) {
      const auto written = send(client_fd, data, remaining, 0);
      if (written <= 0) {
        break;
      }
      data += written;
      remaining -= static_cast<std::size_t>(written);
    }
  }

  void HandleOne() {
    sockaddr_in client_addr{};
    socklen_t client_size = sizeof(client_addr);
    const auto client_fd =
        accept(listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_size);
    if (!naim::platform::IsSocketValid(client_fd)) {
      return;
    }
    if (stop_requested_.load()) {
      naim::platform::CloseSocket(client_fd);
      return;
    }

    char buffer[4096];
    const auto read_count = recv(client_fd, buffer, sizeof(buffer), 0);
    const std::string request =
        read_count > 0 ? std::string(buffer, static_cast<std::size_t>(read_count)) : "";
    if (request.rfind("GET /v1/skills ", 0) == 0) {
      ++catalog_requests_;
      SendJson(
          client_fd,
          nlohmann::json{
              {"skills",
               nlohmann::json::array(
                   {nlohmann::json{
                       {"id", "reminder-complex-action"},
                       {"name", "Reminder ComplexAction"},
                       {"kind", "instructions"},
                       {"version", 1},
                       {"usage",
                        "Use for reminders and delayed scheduled actions.\n\n"
                        "Convert reminder requests into ComplexAction plans."},
                       {"enabled", true},
                       {"internal", false},
                   }})}});
    } else if (request.rfind("POST /v1/skills/resolve ", 0) == 0) {
      ++resolve_requests_;
      SendJson(
          client_fd,
          nlohmann::json{
              {"skills",
               nlohmann::json::array(
                   {nlohmann::json{
                       {"id", "reminder-complex-action"},
                       {"name", "Reminder ComplexAction"},
                       {"kind", "instructions"},
                       {"version", 1},
                       {"usage",
                        "Use for reminders and delayed scheduled actions.\n\n"
                        "Convert reminder requests into ComplexAction plans."},
                       {"source", "contextual"},
                   }})},
              {"skills_session_id", nullptr}});
    } else {
      SendJson(client_fd, nlohmann::json{{"skills", nlohmann::json::array()}});
    }
    naim::platform::CloseSocket(client_fd);
  }

  void Serve() {
    while (!stop_requested_.load() && resolve_requests_.load() == 0) {
      HandleOne();
    }
  }

  naim::platform::SocketHandle listen_fd_ = naim::platform::kInvalidSocket;
  int port_ = 0;
  std::atomic<bool> stop_requested_{false};
  std::atomic<int> catalog_requests_{0};
  std::atomic<int> resolve_requests_{0};
  std::thread thread_;
};

naim::DesiredState BuildDesiredState() {
  naim::DesiredState state;
  state.plane_name = "test-plane";
  state.control_root = "/naim/shared/control/test-plane";
  state.plane_mode = naim::PlaneMode::Llm;
  state.interaction = naim::InteractionSettings{};
  state.interaction->system_prompt = "You are a test assistant.";
  state.skills = naim::SkillsSettings{};
  state.skills->enabled = true;
  naim::BrowsingSettings browsing;
  browsing.enabled = true;
  naim::BrowsingPolicySettings browsing_policy;
  browsing_policy.browser_session_enabled = true;
  browsing_policy.rendered_browser_enabled = true;
  browsing.policy = browsing_policy;
  state.browsing = browsing;

  naim::InstanceSpec skills;
  skills.name = "skills-test-plane";
  skills.role = naim::InstanceRole::Skills;
  skills.plane_name = state.plane_name;
  skills.node_name = "buildhost";
  skills.environment["NAIM_SKILLS_PORT"] = "18120";
  skills.published_ports.push_back(naim::PublishedPort{"127.0.0.1", 26182, 18120});
  state.instances.push_back(skills);

  naim::InstanceSpec webgateway;
  webgateway.name = "webgateway-test-plane";
  webgateway.role = naim::InstanceRole::Browsing;
  webgateway.plane_name = state.plane_name;
  webgateway.node_name = "buildhost";
  webgateway.environment["NAIM_WEBGATEWAY_PORT"] = "18130";
  webgateway.published_ports.push_back(naim::PublishedPort{"127.0.0.1", 26183, 18130});
  state.instances.push_back(webgateway);
  return state;
}

void WriteSnapshot(const std::filesystem::path& root, const naim::DesiredState& state) {
  std::filesystem::create_directories(root);
  std::ofstream output(root / "desired-state.v2.json", std::ios::binary | std::ios::trunc);
  output << naim::SerializeDesiredStateJson(state);
}

naim::interaction_runtime::InteractionRuntimeServer BuildServer(
    const std::filesystem::path& control_root) {
  naim::interaction_runtime::InteractionRuntimeConfig config;
  config.plane_name = "test-plane";
  config.control_root = control_root.string();
  config.controller_url = "http://controller.internal:18080";
  config.upstream_base = "http://infer-test-plane:18084/v1";
  return naim::interaction_runtime::InteractionRuntimeServer(std::move(config));
}

HttpRequest RawChatRequest(const std::string& body) {
  HttpRequest request;
  request.method = "POST";
  request.path = "/v1/chat/completions";
  request.body = body;
  return request;
}

void TestRawRequestUsesLocalSnapshot() {
  TempDir temp;
  WriteSnapshot(temp.path(), BuildDesiredState());
  auto server = BuildServer(temp.path());
  const HttpRequest request = RawChatRequest(
      R"({"messages":[{"role":"user","content":"Answer OK"}]})");

  Expect(!server.ShouldProxyRawRequestThroughController(request),
         "raw request with local snapshot should not proxy through controller");
  const auto execution = server.BuildDirectRuntimeExecution(request);
  Expect(execution.local_raw_execution, "direct execution should mark local raw path");
  Expect(execution.skills_resolve_ms == 0,
         "a request without skill_ids should not resolve skills");
  Expect(
      execution.request_context.payload.value(
          "_naim_skill_resolution_mode", std::string{}) == "none",
      "a request without skill_ids should be marked as no resolved skills");
}

void TestRuntimePreservesPlaneThinking() {
  for (const bool thinking_enabled : {false, true}) {
    TempDir temp;
    auto state = BuildDesiredState();
    state.interaction = naim::InteractionSettings{};
    state.interaction->thinking_enabled = thinking_enabled;
    state.interaction->response_protocol = "public-v1";
    state.interaction->response_skill_id = "test-public-response";
    state.skills->factory_skill_ids = {"test-public-response"};
    state.inference.reasoning_parser = "configured-parser";
    WriteSnapshot(temp.path(), state);
    auto server = BuildServer(temp.path());
    const nlohmann::json payload = {
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Hello"}}})},
        {"chat_template_kwargs", {{"enable_thinking", !thinking_enabled}}},
    };
    naim::controller::InteractionRuntimeExecutionRequest wrapped;
    wrapped.desired_state = state;
    wrapped.payload = payload;
    wrapped.resolved_policy.policy.thinking_enabled = !thinking_enabled;
    for (const auto& body : {payload.dump(),
             naim::controller::InteractionRuntimeRequestCodec{}.Serialize(wrapped)}) {
      const auto execution = server.BuildRuntimeExecution(RawChatRequest(body));
      Expect(execution.resolved_policy.policy.thinking_enabled == thinking_enabled,
             "direct and wrapped runtime policies must use the plane thinking setting");
      const auto upstream = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              execution.resolution, execution.request_context.payload,
              execution.force_stream, execution.resolved_policy,
              execution.structured_output_json));
      Expect(upstream.at("chat_template_kwargs") ==
                 nlohmann::json{{"enable_thinking", thinking_enabled}},
             "runtime must not restore client thinking controls");
    }
  }
}

nlohmann::json ProvidedPayload() {
  return {{"context_mode", "provided_only"},
          {"store", false},
          {"web_lookup_disabled", true},
          {"response_format", {{"type", "json_object"}}},
          {"messages",
           nlohmann::json::array(
               {{{"role", "system"},
                 {"content", "Use only supplied public evidence."}},
                {{"role", "user"}, {"content", "synthetic public seed"}}})}};
}
void TestProvidedOnlyFinalInferencePayloadAndGenerationPolicy() {
  const std::string secret = "SYNTHETIC_PRIVATE_CONTEXT_DO_NOT_RELEASE";
  for (const auto &protocol : {"default", "public-v1"}) {
    for (const bool wrapped : {false, true}) {
      for (const bool named_profile : {false, true}) {
        TempDir temp;
        auto state = BuildDesiredState();
        state.interaction->response_protocol = protocol;
        state.interaction->response_skill_id = secret;
        state.interaction->system_prompt = secret;
        state.interaction->analysis_system_prompt = secret;
        state.interaction->default_response_language = secret;
        state.interaction->max_prompt_tokens =
            0; // No tokenizer request in this socket fixture.
        const auto managed_profile = *state.interaction;
        state.interaction->profiles.emplace("managed", managed_profile);
        state.interaction->profiles["managed"].system_prompt =
            secret + "_profile";
        state.interaction->profiles["managed"].max_prompt_tokens = 4096;
        state.interaction->profiles["managed"].completion_policy =
            naim::InteractionSettings::CompletionPolicy{};
        state.skills->factory_skill_ids = {secret};
        WriteSnapshot(temp.path(), state);
        ProvidedPayloadCaptureServer capture(named_profile ? -3 : 0);
        naim::interaction_runtime::InteractionRuntimeConfig config;
        config.plane_name = "test-plane";
        config.control_root = temp.path().string();
        config.upstream_base =
            "http://127.0.0.1:" + std::to_string(capture.port()) + "/v1";
        naim::interaction_runtime::InteractionRuntimeServer runtime(config);
        auto original = ProvidedPayload();
        if (named_profile)
          original["interaction_profile"] = "managed";
        auto body = original.dump();
        if (wrapped) {
          naim::controller::InteractionRuntimeExecutionRequest request;
          request.desired_state = state;
          request.payload = original;
          // Private state in the controller/runtime envelope must not become
          // provided messages. The payload itself remains closed.
          request.status_payload = {{"synthetic_private_knowledge", secret}};
          request.structured_output_json = true;
          request.resolved_policy =
              naim::controller::InteractionCompletionPolicySupport{}
                  .ResolvePolicy(state, original);
          body = naim::controller::InteractionRuntimeRequestCodec{}.Serialize(
              request);
        }
        const auto response = runtime.ExecuteNonStream(RawChatRequest(body));
        capture.Wait();
        Expect(response.status_code == 200 &&
                   response.headers.at("x-naim-context-mode") ==
                       "provided_only",
               "provided context must be confirmed at the final runtime "
               "transport");
        const auto actual = nlohmann::json::parse(capture.request_body());
        Expect(actual.at("messages") == original.at("messages") &&
                   actual.dump().find(secret) == std::string::npos,
               "final inference request leaked profile, KV, skills or "
               "saved-session data");
        Expect(capture.request_line() == "POST /v1/chat/completions HTTP/1.1",
               "provided context used a different inference destination");
      }
    }
  }
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state = BuildDesiredState();
  resolution.desired_state.interaction->default_temperature = 0.37;
  resolution.desired_state.interaction->default_top_p = 0.73;
  for (const bool streaming : {false, true}) {
    for (const bool explicit_knobs : {false, true}) {
      auto pure = ProvidedPayload();
      pure["stream"] = streaming;
      pure["stream_options"] = {{"include_usage", true}};
      pure["chat_template_kwargs"] = {{"enable_thinking", true}};
      naim::controller::ProvidedContextPolicy{}.Validate(pure);
      if (explicit_knobs)
        pure.update({{"temperature", 0.19},
                     {"top_p", 0.83},
                     {"max_tokens", 127},
                     {"seed", 42},
                     {"stop", nlohmann::json::array({"synthetic-stop"})}});
      auto normal = pure;
      normal.erase("context_mode");
      const auto policy =
          naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(
              resolution.desired_state, pure);
      const auto provided = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              resolution, pure, streaming, policy, true));
      const auto baseline = nlohmann::json::parse(
          naim::controller::BuildInteractionUpstreamBodyPayload(
              resolution, normal, streaming, policy, true));
      for (const auto *key :
           {"model", "max_tokens", "temperature", "top_p", "seed", "stop",
            "chat_template_kwargs", "response_format", "response_mode",
            "stream", "stream_options"})
        Expect(provided.value(key, nlohmann::json{}) ==
                   baseline.value(key, nlohmann::json{}),
               "provided context changed a generation control");
      Expect(baseline.at("messages") != pure.at("messages"),
             "normal private path lost its configured enrichment");
    }
  }
  for (const auto &field : {"session_id", "skill_ids", "knowledge_scope_id",
                            "tools", "context", "principal"}) {
    auto invalid = ProvidedPayload();
    invalid[field] = secret;
    bool denied = false;
    try {
      naim::controller::ProvidedContextPolicy{}.Validate(invalid);
    } catch (const std::invalid_argument &) {
      denied = true;
    }
    Expect(denied,
           "provided context admitted an invalid field or private reference");
  }
}

#if !defined(_WIN32)
std::array<int, 2> ProvidedDownstreamTcpPair() {
  const int listener = socket(AF_INET, SOCK_STREAM, 0);
  Expect(listener >= 0, "create downstream listener");
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  Expect(bind(listener, reinterpret_cast<sockaddr*>(&address),
              sizeof(address)) == 0 &&
             listen(listener, 1) == 0,
         "listen on downstream loopback");
  socklen_t size = sizeof(address);
  Expect(
      getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) == 0,
      "read downstream address");
  const int client = socket(AF_INET, SOCK_STREAM, 0);
  Expect(connect(client, reinterpret_cast<sockaddr*>(&address), size) == 0,
         "connect downstream client");
  const int server = accept(listener, nullptr, nullptr);
  close(listener);
  Expect(server >= 0, "accept downstream client");
  return {server, client};
}

void TestRuntimeHttpTokenGateCoversAllExecutionPaths() {
  const auto exchange = [](auto& runtime, const std::string& request) {
    const auto sockets = ProvidedDownstreamTcpPair();
    std::thread worker([&] { runtime.HandleClient(sockets[0]); });
    const char* data = request.data();
    std::size_t remaining = request.size();
    while (remaining > 0) {
      const auto count = send(sockets[1], data, remaining, 0);
      if (count <= 0) break;
      data += count;
      remaining -= static_cast<std::size_t>(count);
    }
    std::string response;
    char buffer[4096];
    for (;;) {
      const auto count = recv(sockets[1], buffer, sizeof(buffer), 0);
      if (count <= 0) break;
      response.append(buffer, static_cast<std::size_t>(count));
    }
    close(sockets[1]);
    worker.join();
    return response;
  };
  for (const bool wrapped : {false, true}) {
    for (const bool streaming : {false, true}) {
      for (const int token_case : {0, 1, 2, 3}) {
        TempDir temp;
        auto state = BuildDesiredState();
        state.interaction->max_prompt_tokens = 0;
        state.protected_plane = true;
        state.inference.runtime_engine = "llama.cpp";
        state.inference.enable_prefix_caching = true;
        const auto scope = naim::controller::BuildInteractionKvScope(state, "user", 1);
        WriteSnapshot(temp.path(), state);
        ProvidedPayloadCaptureServer upstream(streaming ? 1 : 0);
        naim::interaction_runtime::InteractionRuntimeConfig config;
        config.plane_name = "test-plane";
        config.control_root = temp.path().string();
        config.upstream_base =
            "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
        config.direct_proxy_token = token_case == 3 ? "" : "expected-test-token";
        naim::interaction_runtime::InteractionRuntimeServer runtime(config);
        auto payload = ProvidedPayload();
        payload["stream"] = streaming;
        payload["__naim_kv_scope"] = std::string(64, 'a');
        payload["__naim_kv_proof"] = std::string(64, 'b');
        auto body = payload.dump();
        if (wrapped) {
          naim::controller::InteractionRuntimeExecutionRequest execution;
          execution.desired_state = state;
          execution.payload = payload;
          execution.request_kv_scope = scope;
          execution.force_stream = streaming;
          execution.structured_output_json = true;
          execution.resolved_policy =
              naim::controller::InteractionCompletionPolicySupport{}
                  .ResolvePolicy(state, payload);
          const auto encoded =
              naim::controller::InteractionRuntimeRequestCodec{}.Serialize(execution);
          auto envelope = nlohmann::json::parse(encoded);
          Expect(!envelope.at("payload").contains("__naim_kv_scope") &&
                     !envelope.at("payload").contains("__naim_kv_proof"),
                 "controller must strip client KV fields before encoding");
          envelope["payload"] = payload;
          body = envelope.dump();
        }
        std::ostringstream wire;
        wire << "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
             << "Content-Type: application/json\r\nContent-Length: "
             << body.size() << "\r\n";
        if (token_case == 1 || token_case == 2)
          wire << "x-naim-interaction-direct-proxy-token: "
               << (token_case == 1 ? "wrong-test-token" : "expected-test-token")
               << "\r\n";
        wire << "\r\n" << body;
        const auto response = exchange(runtime, wire.str());
        if (token_case < 2) {
          Expect(response.starts_with("HTTP/1.1 401") &&
                     response.find("unauthorized") != std::string::npos,
                 "missing or wrong runtime token must return 401 on raw/wrapped "
                 "streaming and nonstreaming requests");
          Expect(!upstream.connection_pending(),
                 "rejected runtime token reached inference transport");
        } else {
          Expect(response.starts_with("HTTP/1.1 200"),
                 "valid runtime token or existing unconfigured-token mode was rejected");
          Expect(upstream.request_received(),
                 "authorized runtime request did not reach synthetic peer");
          const auto upstream_payload = nlohmann::json::parse(upstream.request_body());
          if (wrapped && token_case == 2) {
            const auto key = naim::ComputeHmacSha256Hex("expected-test-token", "naim-infer-kv-v1");
            Expect(upstream_payload.value("__naim_kv_scope", "") == scope &&
                       upstream_payload.value("__naim_kv_proof", "") ==
                           naim::ComputeHmacSha256Hex(key, scope),
                   "authenticated envelope must replace spoofed KV scope and proof");
          } else {
            Expect(!upstream_payload.contains("__naim_kv_scope") &&
                       !upstream_payload.contains("__naim_kv_proof"),
                   "raw or unauthenticated route must omit client KV scope and proof");
          }
          Expect(response.find("x-naim-context-mode: provided_only") != std::string::npos,
                 "authorized provided request lost context acknowledgement");
        }
      }
    }
  }
  TempDir temp;
  naim::interaction_runtime::InteractionRuntimeConfig config;
  config.plane_name = "test-plane";
  config.control_root = temp.path().string();
  config.direct_proxy_token = "expected-test-token";
  ProvidedPayloadCaptureServer upstream;
  config.upstream_base =
      "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
  naim::interaction_runtime::InteractionRuntimeServer runtime(config);
  const auto health = exchange(runtime, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
  Expect(health.starts_with("HTTP/1.1 200"), "health must stay available without a token");
  const auto malformed = exchange(runtime,
      "POST /v1/chat/completions/stream HTTP/1.1\r\nHost: localhost\r\n"
      "Content-Length: 1\r\nx-naim-interaction-direct-proxy-token: wrong-test-token\r\n\r\n{");
  Expect(malformed.starts_with("HTTP/1.1 401"),
         "explicit stream must reject wrong token before execution parsing");
  Expect(!upstream.connection_pending(), "health or denied malformed stream reached upstream");
}

void TestProvidedContextRejectsInvalidWrappedRequestsBeforeConnect() {
  TempDir temp;
  auto state = BuildDesiredState();
  WriteSnapshot(temp.path(), state);
  ProvidedPayloadCaptureServer upstream;
  naim::interaction_runtime::InteractionRuntimeConfig config;
  config.plane_name = "test-plane";
  config.control_root = temp.path().string();
  config.upstream_base =
      "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
  naim::interaction_runtime::InteractionRuntimeServer runtime(config);
  for (const bool wrapped : {false, true}) {
    for (const bool streaming : {false, true}) {
      for (const int invalid_case : {0, 1, 2}) {
        auto payload = ProvidedPayload();
        payload["stream"] = streaming;
        if (invalid_case == 0)
          payload["private_history"] = "synthetic-private-canary";
        if (invalid_case == 1) payload["store"] = true;
        if (invalid_case == 2)
          payload["messages"][0]["tool_call_id"] = "unsupported";
        auto body = payload.dump();
        if (wrapped) {
          naim::controller::InteractionRuntimeExecutionRequest execution;
          execution.desired_state = state;
          execution.payload = payload;
          execution.force_stream = streaming;
          execution.structured_output_json = true;
          body = naim::controller::InteractionRuntimeRequestCodec{}.Serialize(
              execution);
        }
        bool rejected = false;
        const auto downstream = ProvidedDownstreamTcpPair();
        try {
          if (streaming)
            runtime.ExecuteStream(downstream[0], RawChatRequest(body));
          else
            (void)runtime.ExecuteNonStream(RawChatRequest(body));
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        close(downstream[0]);
        close(downstream[1]);
        Expect(rejected,
               "invalid provided context was accepted or fell back from a "
               "wrapped request");
        Expect(!upstream.connection_pending(),
               "invalid provided context reached the inference transport");
      }
    }
  }
}
void TestProvidedStreamFinalPayloadAndCancellation() {
  const std::string secret = "SYNTHETIC_PRIVATE_STREAM_CONTEXT";
  for (const auto& protocol : {"default", "public-v1"}) {
    for (const bool wrapped : {false, true}) {
      for (const int mode : {1, 2, 3, 4}) {
        TempDir temp;
        auto state = BuildDesiredState();
        state.interaction->response_protocol = protocol;
        state.interaction->response_skill_id = secret;
        state.interaction->system_prompt = secret;
        state.interaction->default_response_language = secret;
        state.interaction->max_prompt_tokens = 0;
        state.skills->factory_skill_ids = {secret};
        WriteSnapshot(temp.path(), state);
        ProvidedPayloadCaptureServer upstream(mode);
        naim::interaction_runtime::InteractionRuntimeConfig config;
        config.plane_name = "test-plane";
        config.control_root = temp.path().string();
        config.upstream_base =
            "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
        naim::interaction_runtime::InteractionRuntimeServer runtime(config);
        auto pure = ProvidedPayload();
        pure["stream"] = true;
        pure["stream_options"] = {{"include_usage", true}};
        auto body = pure.dump();
        if (wrapped) {
          naim::controller::InteractionRuntimeExecutionRequest request;
          request.desired_state = state;
          request.payload = pure;
          request.force_stream = true;
          request.status_payload = {{"synthetic_private_knowledge", secret}};
          request.structured_output_json = true;
          request.resolved_policy =
              naim::controller::InteractionCompletionPolicySupport{}
                  .ResolvePolicy(state, pure);
          body = naim::controller::InteractionRuntimeRequestCodec{}.Serialize(
              request);
        }
        const auto downstream = ProvidedDownstreamTcpPair();
        std::exception_ptr runtime_failure;
        std::thread relay([&] {
          try {
            runtime.ExecuteStream(downstream[0], RawChatRequest(body));
          } catch (...) {
            runtime_failure = std::current_exception();
            naim::platform::CloseSocket(downstream[0]);
          }
        });
        std::string response;
        if (mode >= 3) {
          const auto wait_started = std::chrono::steady_clock::now();
          while (!upstream.request_received() &&
                 std::chrono::steady_clock::now() - wait_started <
                     std::chrono::seconds(2))
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          // The request has been fully consumed by the server. A new byte is
          // unsupported pipelining and must not conceal FIN in MSG_PEEK.
          const char extra = 'x';
          (void)send(downstream[1], &extra, 1, 0);
          const auto cancelled_at = std::chrono::steady_clock::now();
          close(downstream[1]);
          relay.join();
          upstream.Wait();
          Expect(upstream.client_disconnected(),
                 "provided stream retained a blocked upstream after extra byte "
                 "plus FIN");
          Expect(std::chrono::steady_clock::now() - cancelled_at <
                     std::chrono::milliseconds(1500),
                 "provided cancellation waited for upstream headers or a body "
                 "delta");
        } else {
          timeval timeout{2, 0};
          setsockopt(downstream[1], SOL_SOCKET, SO_RCVTIMEO, &timeout,
                     sizeof(timeout));
          std::array<char, 4096> bytes{};
          for (;;) {
            const auto count =
                recv(downstream[1], bytes.data(), bytes.size(), 0);
            if (count <= 0) break;
            response.append(bytes.data(), static_cast<std::size_t>(count));
          }
          close(downstream[1]);
          relay.join();
          if (runtime_failure) std::rethrow_exception(runtime_failure);
          upstream.Wait();
          Expect(response.find("x-naim-context-mode: provided_only") !=
                     std::string::npos,
                 "provided runtime did not acknowledge the stream boundary: " +
                     response);
          const auto header_end = response.find("\r\n\r\n");
          Expect(
              header_end != std::string::npos &&
                  response.substr(header_end + 4) ==
                      "data: "
                      "{\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}"
                      "\n\ndata: [DONE]\n\n",
              "provided stream changed SSE bytes or leaked HTTP chunk framing");
        }
        const auto actual = nlohmann::json::parse(upstream.request_body());
        Expect(actual.at("messages") == pure.at("messages") &&
                   actual.at("stream") == true &&
                   actual.dump().find(secret) == std::string::npos,
               "provided stream leaked ambient context or changed its model "
               "messages");
      }
    }
  }
}
#endif

#if !defined(_WIN32)
void TestControllerProvidedStreamAcknowledgementBeforePublication() {
  naim::controller::ControllerRuntimeSupportService runtime_support;
  naim::controller::DesiredStatePolicyService desired_policy;
  naim::controller::InteractionRuntimeSupportService interaction_support;
  InteractionHttpSupport support(runtime_support, desired_policy,
                                 interaction_support, naim::test::kDefaultSettings.control);
  InteractionHttpService controller(support);
  naim::controller::PlaneInteractionResolution response_resolution;
  response_resolution.desired_state = BuildDesiredState();
  response_resolution.status_payload = {{"plane_name", "test-plane"},
                                        {"ready", true}};
  naim::controller::InteractionRequestContext response_context;
  response_context.payload = ProvidedPayload();
  response_context.request_id = "synthetic-provided-response";
  response_context.structured_output_json = true;
  naim::controller::InteractionSessionResult response_result;
  response_result.completion_status = "completed";
  response_result.content = R"({"answer":"public result"})";
  const auto response = controller.BuildSessionResponse(
      response_resolution, response_context, response_result);
  Expect(response.status_code == 200 &&
             response.headers.at("x-naim-context-mode") == "provided_only" &&
             nlohmann::json::parse(response.body).at("context_mode") ==
                 "provided_only",
         "nonstream controller response omitted its boundary acknowledgement");
  response_context.payload.erase("context_mode");
  const auto normal_response = controller.BuildSessionResponse(
      response_resolution, response_context, response_result);
  Expect(!normal_response.headers.contains("x-naim-context-mode"),
         "ordinary response falsely claimed provided context");
  for (const auto& protocol : {"default", "public-v1"}) {
    for (const int mode : {5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16}) {
      TempDir temp;
      ProvidedPayloadCaptureServer upstream(mode);
      auto pure = ProvidedPayload();
      pure["stream"] = true;
      naim::controller::InteractionStreamSetup setup;
      setup.plane_name = "test-plane";
      setup.resolution.desired_state = BuildDesiredState();
      setup.resolution.desired_state.interaction->response_protocol = protocol;
      setup.resolution.desired_state.interaction->response_skill_id =
          "synthetic-private-response-skill";
      setup.resolution.status_payload = {{"plane_name", "test-plane"},
                                         {"ready", true},
                                         {"interaction_enabled", true}};
      setup.resolution.target = ParseControllerEndpointTarget(
          "http://127.0.0.1:" + std::to_string(upstream.port()));
      setup.request_context.request_id = "provided-stream-test";
      setup.request_context.payload = pure;
      setup.request_context.original_payload = pure;
      setup.request_context.client_messages = pure.at("messages");
      setup.request_context.persist_conversation = false;
      setup.request_context.structured_output_json = true;
      setup.resolved_policy =
          naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(
              setup.resolution.desired_state, pure);
      const auto downstream = ProvidedDownstreamTcpPair();
      std::exception_ptr failure;
      std::thread relay([&] {
        try {
          controller.StreamPreparedInteractionSse(
              downstream[0], temp.path().string(), "provided-stream-test",
              std::move(setup));
        } catch (...) {
          failure = std::current_exception();
          close(downstream[0]);
        }
      });
      if (mode >= 14) {
        const auto waiting_at = std::chrono::steady_clock::now();
        while (!upstream.request_received() &&
               std::chrono::steady_clock::now() - waiting_at <
                   std::chrono::seconds(2))
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        bool gate_held = true;
        if (mode != 15) {
          naim::platform::PollFd waiting{};
          waiting.fd = downstream[1];
          waiting.events = POLLIN;
          gate_held = naim::platform::Poll(&waiting, 1, 100) == 0;
        }
        const char extra = 'x';
        (void)send(downstream[1], &extra, 1, 0);
        const auto cancelled_at = std::chrono::steady_clock::now();
        close(downstream[1]);
        relay.join();
        upstream.Wait();
        Expect(gate_held,
               "controller published headers or progress before "
               "final runtime acknowledgement");
        Expect(upstream.client_disconnected() &&
                   std::chrono::steady_clock::now() - cancelled_at <
                       std::chrono::milliseconds(1500),
               "controller did not close a blocked header/body connection "
               "after downstream cancellation");
        continue;
      }
      timeval timeout{3, 0};
      setsockopt(downstream[1], SOL_SOCKET, SO_RCVTIMEO, &timeout,
                 sizeof(timeout));
      std::string response;
      std::array<char, 4096> bytes{};
      for (;;) {
        const auto count = recv(downstream[1], bytes.data(), bytes.size(), 0);
        if (count <= 0) break;
        response.append(bytes.data(), static_cast<std::size_t>(count));
      }
      close(downstream[1]);
      relay.join();
      if (failure) std::rethrow_exception(failure);
      upstream.Wait();
      if (mode == 5 || mode == 10) {
        Expect(response.starts_with("HTTP/1.1 200") &&
                   response.find("x-naim-context-mode: provided_only") !=
                       std::string::npos,
               "controller did not confirm the final runtime boundary");
        Expect(
            response.find("event: delta") != std::string::npos &&
                response.find("public result") != std::string::npos,
            "controller changed the established SSE structured delta protocol");
      } else {
        Expect(response.starts_with("HTTP/1.1 502") &&
                   response.find("HTTP/1.1 200") == std::string::npos &&
                   response.find("LEAK_PRIVATE_DRAFT") == std::string::npos &&
                   response.find("event: delta") == std::string::npos,
               "controller published HTTP200 or partial model output before "
               "final context acknowledgement");
        Expect(upstream.client_disconnected(),
               "controller retained an unacknowledged runtime connection");
      }
    }
  }
}
#endif

void TestRawStructuredOutputsUsesMachineContract() {
  TempDir temp;
  WriteSnapshot(temp.path(), BuildDesiredState());
  auto server = BuildServer(temp.path());
  const HttpRequest request = RawChatRequest(
      R"({"messages":[{"role":"user","content":"Return JSON"}],"structured_outputs":{"json":{"type":"object"}}})");

  const auto execution = server.BuildDirectRuntimeExecution(request);
  Expect(execution.structured_output_json,
         "direct structured_outputs request should use the machine contract path");
  Expect(execution.request_context.structured_output_json,
         "request context should preserve the structured_outputs contract");
}

void TestStructuredOutputBrowsingReviewIsMetadataOnly() {
  TempDir temp;
  auto server = BuildServer(temp.path());
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state = BuildDesiredState();
  naim::controller::InteractionRequestContext context;
  context.structured_output_json = true;
  context.payload = nlohmann::json{
      {"_naim_webgateway_review", nlohmann::json{{"request", "review"}}},
      {"_naim_webgateway_context",
       nlohmann::json{{"decision", "unavailable"}, {"lookup_required", true}}},
      {"_naim_webgateway_policy",
       nlohmann::json{{"must_disclose_web_unavailable", true}}},
  };
  const std::string constrained = R"({"status":"ok","summary":"valid"})";
  HttpResponse response;
  response.status_code = 200;
  response.body = nlohmann::json{
      {"choices",
       nlohmann::json::array({nlohmann::json{
           {"message", nlohmann::json{{"role", "assistant"}, {"content", constrained}}}}})},
  }.dump();

  server.ReviewPlaneOwnedBrowsingResponse(resolution, context, &response);

  const auto reviewed = nlohmann::json::parse(response.body);
  Expect(
      reviewed.at("choices").at(0).at("message").at("content").get<std::string>() ==
          constrained,
      "WebGateway review must not rewrite constrained machine content");
  Expect(reviewed.at("webgateway").at("decision").get<std::string>() == "unavailable",
         "structured response should retain WebGateway diagnostics as metadata");
  Expect(response.headers.at("x-naim-webgateway-review-mode") == "metadata-only",
         "structured response should expose metadata-only review mode");
}

void TestRawRequestFallsBackWithoutSnapshot() {
  TempDir temp;
  auto server = BuildServer(temp.path());
  const HttpRequest request = RawChatRequest(
      R"({"messages":[{"role":"user","content":"Answer OK"}]})");
  Expect(server.ShouldProxyRawRequestThroughController(request),
         "raw request without local snapshot should fall back to controller");
}

void TestRawRequestOfPlaneWithSkillsUsesController() {
  TempDir temp;
  auto state = BuildDesiredState();
  state.skills->enabled = true;
  state.skills->factory_skill_ids = {"test-skill"};
  WriteSnapshot(temp.path(), state);
  naim::interaction_runtime::InteractionRuntimeConfig config;
  config.plane_name = "test-plane";
  config.instance_name = "interaction-test-plane";
  config.node_name = "buildhost";
  config.control_root = temp.path().string();
  config.controller_url = "http://controller.internal:18080";
  config.upstream_base = "http://infer-test-plane:18084/v1";
  config.direct_proxy_token = "plane-runtime-token";
  naim::interaction_runtime::InteractionRuntimeServer server(std::move(config));
  const HttpRequest request = RawChatRequest(
      R"({"messages":[{"role":"user","content":"Answer OK"}]})");
  Expect(server.ShouldProxyRawRequestThroughController(request),
         "a direct request of a plane with skills must get the controller skill index");
  Expect(!server.ShouldProxyRawRequestThroughController(
             RawChatRequest(ProvidedPayload().dump())),
         "a provided-only request of a plane with skills stays in the runtime");

  std::vector<std::pair<std::string, std::string>> headers;
  server.AddControllerProxyCredentials(request, &headers);
  const auto header = [&](const std::string& name) {
    for (const auto& [key, value] : headers) {
      if (key == name) return value;
    }
    return std::string{};
  };
  Expect(header("Authorization") == "Bearer plane-runtime-token" &&
             header("X-Naim-Plane-Runtime-Role") == "interaction" &&
             header("X-Naim-Plane-Runtime-Plane") == "test-plane" &&
             header("X-Naim-Plane-Runtime-Instance") == "interaction-test-plane" &&
             header("X-Naim-Plane-Runtime-Node") == "buildhost",
         "the runtime forwards a direct request with the plane runtime credential");

  HttpRequest with_session = request;
  with_session.headers["x-naim-session-token"] = "client-session";
  headers.clear();
  server.AddControllerProxyCredentials(with_session, &headers);
  Expect(headers.size() == 1 && header("X-Naim-Session-Token") == "client-session",
         "the runtime forwards the session of the client and adds no plane credential");
}

void TestInteractionKvScopeOwnerIsolation() {
  using namespace naim::controller;
  auto state = BuildDesiredState();
  state.protected_plane = true;
  state.inference.runtime_engine = "llama.cpp";
  state.inference.enable_prefix_caching = true;
  const auto first = BuildInteractionKvScope(state, "user", 10);
  Expect(IsInteractionKvScope(first) && first == BuildInteractionKvScope(state, "user", 10),
         "the same owner must have a stable lowercase scope");
  Expect(first != BuildInteractionKvScope(state, "user", 11) &&
             BuildInteractionKvScope(state, "user", std::nullopt).empty() &&
             BuildInteractionKvScope(state, "anonymous", 10).empty() &&
             BuildInteractionKvScope(state, "service_account:one", std::nullopt).empty(),
         "only identified owners get independent scopes");
  const auto external = BuildInteractionKvScope(state, "external_subject:one:subject", std::nullopt);
  Expect(IsInteractionKvScope(external) &&
             external != BuildInteractionKvScope(state, "external_subject:one:other", std::nullopt) &&
             external != BuildInteractionKvScope(state, "external_subject:two:subject", std::nullopt),
         "scope must bind the full external subject including the service");
  auto second_plane = state;
  second_plane.plane_name = "second-plane";
  Expect(first != BuildInteractionKvScope(second_plane, "user", 10),
         "the same user must have different scopes on different planes");

  PlaneInteractionResolution resolution;
  resolution.desired_state = state;
  auto provided = ProvidedPayload();
  provided["__naim_kv_scope"] = std::string(64, 'a');
  provided["__naim_kv_proof"] = std::string(64, 'b');
  InteractionRequestContext context;
  Expect(!InteractionRequestValidator{}.ValidateAndNormalizeRequest(resolution, provided, &context) &&
             !context.payload.contains("__naim_kv_scope") &&
             !context.original_payload.contains("__naim_kv_proof"),
         "provided-only validation must discard both spoofed fields");

  const auto proof = SignInteractionKvScope(state, "fixture-token", first);
  Expect(IsInteractionKvScope(proof) &&
             SignInteractionKvScope(state, "", first).empty() &&
             SignInteractionKvScope(state, "fixture-token", std::string(64, 'F')).empty(),
         "a proof needs a token and a well formed scope");
  {
    auto disabled = state;
    // All non-eligible configurations must omit both fields, even if a
    // previously prepared request still carries a valid value.
    disabled.protected_plane = false;
    auto payload = provided;
    ApplyInteractionKvScope(payload, disabled, first, proof);
    Expect(!payload.contains("__naim_kv_scope") && !payload.contains("__naim_kv_proof"),
           "an unprotected request must not carry a scope");
    disabled.protected_plane = true;
    disabled.inference.runtime_engine = "vllm";
    payload = provided;
    ApplyInteractionKvScope(payload, disabled, first, proof);
    Expect(!payload.contains("__naim_kv_scope") && !payload.contains("__naim_kv_proof"),
           "vLLM must not receive llama.cpp KV fields");
    disabled.inference.runtime_engine = "llama.cpp";
    disabled.inference.enable_prefix_caching = false;
    payload = provided;
    ApplyInteractionKvScope(payload, disabled, first, proof);
    Expect(!payload.contains("__naim_kv_scope") && !payload.contains("__naim_kv_proof"),
           "disabled caching must omit KV fields");
  }
}

void TestWrappedRequestNeverUsesRawProxy() {
  auto state = BuildDesiredState();
  naim::controller::InteractionRuntimeExecutionRequest wrapped;
  wrapped.desired_state = state;
  wrapped.status_payload = nlohmann::json{{"plane_name", state.plane_name}};
  wrapped.payload = nlohmann::json{
      {"messages",
       nlohmann::json::array(
           {nlohmann::json{{"role", "user"}, {"content", "Answer OK"}}})}};
  wrapped.resolved_policy =
      naim::controller::InteractionCompletionPolicySupport{}.ResolvePolicy(
          state,
          wrapped.payload);
  wrapped.resolved_policy.policy.thinking_token_budget = 128;
  const auto encoded =
      naim::controller::InteractionRuntimeRequestCodec{}.Serialize(wrapped);
  const auto decoded =
      naim::controller::InteractionRuntimeRequestCodec{}.Deserialize(encoded);
  Expect(decoded.resolved_policy.policy.thinking_token_budget == 128,
         "runtime request must preserve the server reasoning budget");

  TempDir temp;
  auto server = BuildServer(temp.path());
  const HttpRequest request = RawChatRequest(
      encoded);
  Expect(!server.ShouldProxyRawRequestThroughController(request),
         "wrapped runtime request should never use raw controller proxy");
}

void TestPlaneNetworkSkillsTargetUsesContainerPort() {
  TempDir temp;
  auto server = BuildServer(temp.path());
  const auto target = server.ResolvePlaneNetworkSkillsTarget(BuildDesiredState());
  Expect(target.has_value(), "skills plane-network target should resolve");
  Expect(target->host == "skills-test-plane", "skills target should use instance DNS name");
  Expect(target->port == 18120, "skills target should use container port");
  Expect(!target->route_via_hostd_proxy, "plane-network skills target should not use hostd proxy");
}

void TestPlaneNetworkWebGatewayTargetUsesPlaneDns() {
  TempDir temp;
  auto server = BuildServer(temp.path());
  const auto target = server.ResolvePlaneNetworkWebGatewayTarget(BuildDesiredState());
  Expect(target.has_value(), "webgateway plane-network target should resolve");
  Expect(target->host == "webgateway-test-plane",
         "webgateway target should use instance DNS name");
  Expect(target->port == 18130, "webgateway target should use container port");
  Expect(target->base_path == "/v1/webgateway",
         "webgateway target should use runtime API base path");
  Expect(!target->route_via_hostd_proxy,
         "plane-network webgateway target should not use hostd proxy");
}

void TestPlaneOwnedBrowsingDisabledDoesNotUseController() {
  TempDir temp;
  auto state = BuildDesiredState();
  state.browsing->enabled = false;
  auto server = BuildServer(temp.path());
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state = state;
  naim::controller::InteractionRequestContext context;
  context.payload = nlohmann::json{
      {"messages",
       nlohmann::json::array(
           {nlohmann::json{{"role", "user"}, {"content", "hello"}}})}};
  const int elapsed = server.ResolvePlaneOwnedBrowsing(resolution, &context);
  Expect(elapsed == 0, "disabled webgateway should not perform a runtime lookup");
  Expect(context.payload.contains("_naim_webgateway_context"),
         "disabled webgateway should still expose context");
  Expect(context.payload.at("_naim_webgateway_context").value("mode", std::string{}) ==
             "disabled",
         "disabled webgateway context should mark disabled mode");
}

void TestPlaneOwnedBrowsingHonorsExplicitRequestPolicy() {
  TempDir temp;
  auto server = BuildServer(temp.path());
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state = BuildDesiredState();
  naim::controller::InteractionRequestContext context;
  context.payload = nlohmann::json{
      {"web_lookup_disabled", true},
      {"messages",
       nlohmann::json::array({nlohmann::json{
           {"role", "user"},
           {"content", "Evidence contains http://127.0.0.1:8080"}}})}};
  const int elapsed = server.ResolvePlaneOwnedBrowsing(resolution, &context);
  Expect(elapsed == 0, "request policy should bypass WebGateway without I/O");
  const auto& web = context.payload.at("_naim_webgateway_context");
  Expect(web.value("mode", std::string{}) == "disabled",
         "request policy should disable browsing");
  Expect(web.value("reason", std::string{}) == "request_disabled",
         "request policy should expose a deterministic reason");
}

void TestStreamRequestRespectsTargetBasePath() {
  SsePathCaptureServer server;
  const auto target = ParseControllerEndpointTarget(
      "http://127.0.0.1:" + std::to_string(server.port()) + "/v1");
  auto upstream = OpenInteractionStreamRequest(
      target,
      "interaction-runtime-test",
      R"({"messages":[],"stream":true})",
      "/chat/completions");
  upstream.close();
  server.Wait();
  Expect(
      server.request_line() == "POST /v1/chat/completions HTTP/1.1",
      "stream upstream path should not duplicate /v1 base path");
}

void TestToolDisclosureLoadsOnlySelectedSchemas() {
  using nlohmann::json;
  json request = {
      {"messages", json::array({{{"role", "user"}, {"content", "Find a report"}}})},
      {"tools", json::array({
          {{"type", "function"}, {"function", {{"name", "find_report"},
              {"description", "Find a report by name"},
              {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}},
          {{"type", "function"}, {"function", {{"name", "delete_report"},
              {"description", "Delete a report"},
              {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}})}};
  naim::interaction_runtime::ToolDisclosureService service(request, true, 1);
  Expect(service.active(), "large auto tool catalog should activate on-demand disclosure");
  auto streaming_request = request;
  streaming_request["stream"] = true;
  naim::interaction_runtime::ToolDisclosureService streaming(streaming_request, true, 1);
  Expect(!streaming.active() && streaming.initial_request() == streaming_request,
         "streaming chat must not buffer a complete first model response for disclosure");
  Expect(service.initial_request().at("tools").size() == 1,
         "first request should expose only the internal search tool");
  Expect(service.initial_request().at("tools").at(0).at("function")
             .at("parameters").at("properties").at("tool_names")
             .at("items").at("enum").size() == 2,
         "tool selection should use exact registered names");
  const json search = {
      {"choices", json::array({{{"message", {{"role", "assistant"},
          {"tool_calls", json::array({{{"id", "call-1"}, {"type", "function"},
              {"function", {{"name", "naim_tool_search"},
                            {"arguments", "{\"tool_names\":[\"find_report\"]}"}}}}})}}}}})}};
  const auto continuation = service.ContinueAfter(search);
  Expect(continuation.has_value(), "internal search should create a continuation");
  Expect(continuation->at("tools").size() == 1,
         "continuation should contain only the relevant client schema");
  Expect(continuation->at("tools").at(0).at("function").at("name") == "find_report",
         "tool selection should preserve the original schema");
  Expect(request.at("tools").size() == 2,
         "on-demand disclosure must not mutate the original client request");

  json unknown = search;
  unknown["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] =
      "{\"tool_names\":[\"unknown\"]}";
  const auto fallback = service.ContinueAfter(unknown);
  Expect(fallback.has_value() && fallback->at("tools").size() == 2,
         "unknown tool names should restore the original client schemas");

  request["tool_choice"] = {{"type", "function"}, {"function", {{"name", "find_report"}}}};
  naim::interaction_runtime::ToolDisclosureService named(request, true, 1);
  Expect(!named.active(), "named tool choice must bypass discovery without throwing");

  json large = request;
  large.erase("tool_choice");
  for (auto& tool : large["tools"]) {
    tool["function"]["parameters"]["properties"]["context"] = {
        {"type", "string"}, {"description", std::string(12000, 'x')}};
  }
  naim::interaction_runtime::ToolDisclosureService large_catalog(large, true, 12288);
  Expect(large_catalog.active() &&
             large_catalog.initial_request().dump().size() * 3 < large.dump().size(),
         "large schemas should be omitted from the first model request");
}

void TestNonStreamToolDisclosureMeasuresTheFirstModelRequest() {
  using nlohmann::json;
  TempDir temp;
  auto state = BuildDesiredState();
  state.skills.reset();
  state.browsing.reset();
  state.tool_disclosure = naim::ToolDisclosureFeatureSpec{true, 1024};
  json request = {
      {"messages", json::array({{{"role", "user"}, {"content", "Answer OK"}}})},
      {"tools", json::array()}};
  for (const auto* name : {"find_note", "list_notes"}) {
    request["tools"].push_back(
        {{"type", "function"},
         {"function",
          {{"name", name},
           {"parameters", {{"type", "object"},
                           {"description", std::string(1024, 'x')}}}}}});
  }

  for (const bool admitted : {false, true}) {
    state.interaction->max_prompt_tokens = admitted ? 64 : 41;
    WriteSnapshot(temp.path(), state);
    ProvidedPayloadCaptureServer upstream(admitted ? -3 : -1);
    auto runtime = BuildServer(temp.path());
    runtime.config_.upstream_base =
        "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
    const auto response = runtime.ExecuteNonStream(RawChatRequest(request.dump()));
    upstream.Wait();
    Expect(upstream.tokenizer_requests() == 1,
           "the reduced disclosure request must be measured once before dispatch");
    Expect(upstream.chat_requests() == (admitted ? 1 : 0),
           "a prompt refused by the tokenizer must not reach generation");
    if (admitted) {
      Expect(response.status_code == 200 &&
                 response.headers.at("x-naim-tool-disclosure") == "active",
             "an admitted disclosure request must return the direct answer");
    } else {
      Expect(response.status_code == 400 &&
                 json::parse(response.body).at("error").at("code") == "context_length_exceeded",
             "disclosure must return the original budget refusal");
    }
    const auto captured = json::parse(upstream.request_body());
    Expect(captured.at("tools").size() == 1 &&
               captured.at("tools").at(0).at("function").at("name") == "naim_tool_search" &&
               !captured.contains("__naim_max_prompt_tokens"),
           "the tokenizer and generator must receive the reduced tool request");
  }
}

void TestProvidedRuntimePreservesPayloadAndAcknowledges() {
#ifndef _WIN32
  using nlohmann::json;
  TempDir temp;
  auto state = BuildDesiredState();
  state.interaction->response_protocol = "public-v1";
  state.interaction->response_skill_id = "unrequested-response-skill";
  state.skills->factory_skill_ids = {"unrequested-response-skill"};
  state.interaction->system_prompt = "UNREQUESTED_BACKEND_CONTEXT";
  WriteSnapshot(temp.path(), state);
  SsePathCaptureServer upstream;
  auto runtime = BuildServer(temp.path());
  runtime.config_.upstream_base =
      "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
  const json messages = json::array(
      {{{"role", "system"}, {"content", "Supplied instruction"}},
       {{"role", "user"},
        {"content",
         json::array(
             {{{"type", "text"}, {"text", "Use the image and observations."}},
              {{"type", "image_url"},
               {"image_url", {{"url", "data:image/png;base64,aW1hZ2U="}}}}})}},
       {{"role", "assistant"},
        {"content", nullptr},
        {"tool_calls",
         json::array({{{"id", "call-1"},
                       {"type", "function"},
                       {"function",
                        {{"name", "observe"},
                         {"arguments", "{ \"exact\": 1.00 }"}}}}})}},
       {{"role", "tool"},
        {"tool_call_id", "call-1"},
        {"content", "Exact result"}}});
  const json payload{{"context_mode", "provided_only"},
                     {"store", false},
                     {"web_lookup_disabled", true},
                     {"stream", true},
                     {"messages", messages}};
  const auto request = RawChatRequest(payload.dump());
  const auto execution = runtime.BuildRuntimeExecution(request);
  Expect(execution.request_context.payload == payload &&
             execution.skills_resolve_ms == 0,
         "provided runtime must not add Skills, context references or review");
  int sockets[2];
  Expect(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0,
         "create native stream fixture");
  runtime.ExecuteStream(sockets[0], request);
  std::string response;
  char bytes[4096];
  for (;;) {
    const auto count = recv(sockets[1], bytes, sizeof(bytes), 0);
    if (count <= 0)
      break;
    response.append(bytes, static_cast<std::size_t>(count));
  }
  close(sockets[1]);
  upstream.Wait();
  const auto received = json::parse(upstream.request_body());
  Expect(received.at("messages") == messages &&
             received.dump().find("UNREQUESTED_") == std::string::npos,
         "runtime inference body must keep exact roles, image bytes, argument "
         "strings and result IDs");
  Expect(response.find("x-naim-context-mode: provided_only") !=
                 std::string::npos &&
             response.find("[DONE]") != std::string::npos &&
             upstream.request_line() == "POST /v1/chat/completions HTTP/1.1",
         "runtime must acknowledge supplied context and stream the original "
         "response");
  auto invalid = payload;
  invalid["session_id"] = "backend-history";
  naim::controller::InteractionRuntimeExecutionRequest wrapped;
  wrapped.desired_state = state;
  wrapped.payload = invalid;
  bool rejected = false;
  try {
    (void)runtime.BuildRuntimeExecution(RawChatRequest(
        naim::controller::InteractionRuntimeRequestCodec{}.Serialize(wrapped)));
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  Expect(rejected,
         "invalid wrapped context must not fall back to direct execution");
  std::cout << "ok: provided-runtime-keeps-exact-context-and-stream-ack\n";
#endif
}

void TestProvidedPreparationUsesOnlyActualTokenizer() {
#ifndef _WIN32
  using nlohmann::json;
  for (const bool wrapped : {false, true}) {
    for (const int mode : {-1, -2}) {
      TempDir temp;
      auto state = BuildDesiredState();
      state.interaction->system_prompt = "UNREQUESTED_PREPARATION_CONTEXT";
      state.interaction->max_prompt_tokens = 1024;
      WriteSnapshot(temp.path(), state);
      ProvidedPayloadCaptureServer upstream(mode);
      auto runtime = BuildServer(temp.path());
      runtime.config_.upstream_base =
          "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
      auto payload = ProvidedPayload();
      payload["tools"] =
          json::array({{{"type", "function"},
                        {"function",
                         {{"name", "read_source"},
                          {"parameters", {{"type", "object"}}}}}}});
      payload["tool_choice"] = "auto";
      auto request = RawChatRequest(payload.dump());
      if (wrapped) {
        naim::controller::InteractionRuntimeExecutionRequest envelope;
        envelope.desired_state = state;
        envelope.payload = payload;
        envelope.resolved_policy =
            naim::controller::InteractionCompletionPolicySupport{}
                .ResolvePolicy(state, payload);
        request.body =
            naim::controller::InteractionRuntimeRequestCodec{}.Serialize(
                envelope);
      }
      request.path = "/v1/chat/completions/prepare";
      const auto response = runtime.HandlePost(request);
      upstream.Wait();
      const auto measured = json::parse(response.body);
      Expect(response.status_code == 200 &&
                 measured.at("admitted") == (mode == -1) &&
                 measured.at("generation_calls") == 0 &&
                 response.headers.at("x-naim-context-mode") == "provided_only",
             "preparation lost measured admission or its provided-only "
             "acknowledgement");
      const auto actual = json::parse(upstream.request_body());
      Expect(upstream.request_line().find("POST /tokenize ") == 0 &&
                 actual.at("messages") == payload.at("messages") &&
                 actual.at("tools") == payload.at("tools") &&
                 actual.dump().find("UNREQUESTED_PREPARATION_CONTEXT") ==
                     std::string::npos,
             "preparation generated a reply, changed sources or inserted "
             "backend context");
    }
  }
#endif
}

void TestProvidedPreparationRejectsGenerationOptions() {
#ifndef _WIN32
  TempDir temp;
  WriteSnapshot(temp.path(), BuildDesiredState());
  auto runtime = BuildServer(temp.path());
  // There is no upstream listener: refusal must precede tokenization.
  for (const int mode : {0, 1, 2}) {
    auto payload = ProvidedPayload();
    if (mode == 0)
      payload["stream"] = true;
    else if (mode == 1)
      payload["stream_options"] = {{"include_usage", true}};
    else
      payload.erase("context_mode");
    auto request = RawChatRequest(payload.dump());
    request.path = "/v1/chat/completions/prepare";
    Expect(runtime.HandlePost(request).status_code == 400,
           "Preparation admitted generation options or automatic context");
  }
  runtime.config_.direct_proxy_token = "protected-preparation";
  auto request = RawChatRequest(ProvidedPayload().dump());
  request.path = "/v1/chat/completions/prepare";
  Expect(runtime.HandlePost(request).status_code == 401,
         "Preparation bypassed the direct runtime credential");
#endif
}

void TestQuietStreamCancellation() {
#ifndef _WIN32
  int downstream[2], upstream[2];
  Expect(socketpair(AF_UNIX, SOCK_STREAM, 0, downstream) == 0,
         "create downstream fixture");
  Expect(socketpair(AF_UNIX, SOCK_STREAM, 0, upstream) == 0,
         "create quiet upstream fixture");
  std::jthread closer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    shutdown(downstream[1], SHUT_RDWR);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const char byte = 'x';
    (void)send(upstream[1], &byte, 1, 0);
  });
  bool cancelled = false;
  const auto start = std::chrono::steady_clock::now();
  {
    ScopedInteractionClientCancellation scope(downstream[0]);
    try {
      ScopedInteractionClientCancellation::WaitForRead(upstream[0]);
    } catch (const std::runtime_error &) {
      cancelled = true;
    }
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  closer.join();
  for (int fd : {downstream[0], downstream[1], upstream[0], upstream[1]})
    close(fd);
  Expect(cancelled && elapsed < std::chrono::seconds(1),
         "a disconnected client must cancel a quiet stream without another "
         "upstream byte");
  std::cout << "ok: interaction-quiet-stream-cancellation\n";
#endif
}

}  // namespace

// A provided-only request with skill_ids and naim_ctx: the controller checks
// the client fields, adds its resolution keys, and sends the envelope; the
// runtime prepares and runs it. A client cannot send the controller keys.
void TestProvidedOnlyProgramSkillsEnvelope() {
#ifndef _WIN32
  using nlohmann::json;
  auto state = BuildDesiredState();
  state.interaction->max_prompt_tokens = 1024;
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state = state;
  resolution.status_payload = {{"plane_name", "test-plane"}};
  const naim::controller::InteractionRequestValidator validator;
  auto forged = ProvidedPayload();
  forged[naim::controller::PlaneSkillsService::kAppliedSkillsPayloadKey] = json::array();
  naim::controller::InteractionRequestContext refused;
  const auto forged_error = validator.ValidateAndNormalizeRequest(resolution, forged, &refused);
  Expect(forged_error.has_value() && forged_error->code == "invalid_context_mode",
         "a client cannot send the controller key _naim_applied_skills");

  auto client = ProvidedPayload();
  client["skill_ids"] = json::array({"notes"});
  client["naim_ctx"] = {{"capabilities", {"files"}}};
  naim::controller::InteractionRequestContext context;
  Expect(!validator.ValidateAndNormalizeRequest(resolution, client, &context),
         "the controller admits skill_ids and naim_ctx in a provided-only request");
  // The keys of the skills and plane tools resolution (PlaneSkillsService,
  // ResolveRequestPlaneTools), as the live failure showed them.
  using Skills = naim::controller::PlaneSkillsService;
  context.payload[Skills::kAppliedSkillsPayloadKey] = json::array();
  context.payload[Skills::kSkillResolutionModePayloadKey] = "explicit";
  context.payload[naim::controller::PlaneSkillsService::kSystemInstructionPayloadKey] =
      "Skills currently applied for this request:\n\nSkill: Notes\nInstructions:\nBe short.";
  context.payload[naim::controller::kPlaneToolsSystemInstructionPayloadKey] =
      "Program skills of this plane.";
  const auto expect_context = [&](const json& actual, const char* stage) {
    const auto& messages = actual.at("messages");
    const auto text = messages.at(0).value("content", std::string{});
    Expect(messages.size() == client.at("messages").size() + 1 &&
               messages.at(0).at("role") == "system" &&
               text.find("Skill: Notes") != std::string::npos &&
               text.find("Program skills of this plane.") != std::string::npos &&
               json(std::vector<json>(messages.begin() + 1, messages.end())) ==
                   client.at("messages") &&
               actual.dump().find("_naim_applied_skills") == std::string::npos &&
               actual.dump().find("_naim_skill_resolution_mode") == std::string::npos,
           std::string(stage) + ": the explicit skills and the skill index come first, the "
                                "client messages stay, and no controller key reaches the model");
  };
  for (const bool preparation : {true, false}) {
    // The chat fixture answers one request: no tokenizer call before it.
    state.interaction->max_prompt_tokens = preparation ? 1024 : 0;
    naim::controller::InteractionRuntimeExecutionRequest envelope;
    envelope.desired_state = state;
    envelope.payload = context.payload;
    envelope.structured_output_json = true;
    envelope.resolved_policy = naim::controller::InteractionCompletionPolicySupport{}
                                   .ResolvePolicy(state, context.payload);
    const auto body = naim::controller::InteractionRuntimeRequestCodec{}.Serialize(envelope);
    TempDir temp;
    WriteSnapshot(temp.path(), state);
    ProvidedPayloadCaptureServer upstream(preparation ? -1 : 0);
    auto runtime = BuildServer(temp.path());
    runtime.config_.upstream_base =
        "http://127.0.0.1:" + std::to_string(upstream.port()) + "/v1";
    auto request = RawChatRequest(body);
    if (preparation) request.path = "/v1/chat/completions/prepare";
    const auto response = runtime.HandlePost(request);
    upstream.Wait();
    Expect(response.status_code == 200 &&
               response.headers.at("x-naim-context-mode") == "provided_only",
           preparation ? "the prepare of the envelope succeeds"
                       : "the chat of the envelope succeeds");
    expect_context(json::parse(upstream.request_body()), preparation ? "prepare" : "chat");
  }
#endif
}

int interaction_runtime_server_tests() {
  TestProvidedRuntimePreservesPayloadAndAcknowledges();
  TestProvidedPreparationUsesOnlyActualTokenizer();
  TestProvidedOnlyProgramSkillsEnvelope();
  TestProvidedPreparationRejectsGenerationOptions();
  TestQuietStreamCancellation();
  TestRawRequestUsesLocalSnapshot();
  TestRuntimePreservesPlaneThinking();
  TestProvidedOnlyFinalInferencePayloadAndGenerationPolicy();
#if !defined(_WIN32)
  TestRuntimeHttpTokenGateCoversAllExecutionPaths();
  TestProvidedContextRejectsInvalidWrappedRequestsBeforeConnect();
  TestProvidedStreamFinalPayloadAndCancellation();
  TestControllerProvidedStreamAcknowledgementBeforePublication();
#endif
  TestRawStructuredOutputsUsesMachineContract();
  TestStructuredOutputBrowsingReviewIsMetadataOnly();
  TestRawRequestFallsBackWithoutSnapshot();
  TestRawRequestOfPlaneWithSkillsUsesController();
  TestInteractionKvScopeOwnerIsolation();
  TestWrappedRequestNeverUsesRawProxy();
  TestPlaneNetworkSkillsTargetUsesContainerPort();
  TestPlaneNetworkWebGatewayTargetUsesPlaneDns();
  TestPlaneOwnedBrowsingDisabledDoesNotUseController();
  TestPlaneOwnedBrowsingHonorsExplicitRequestPolicy();
  TestStreamRequestRespectsTargetBasePath();
  TestToolDisclosureLoadsOnlySelectedSchemas();
  TestNonStreamToolDisclosureMeasuresTheFirstModelRequest();
  std::cout << "ok: interaction-runtime-server-fast-path-tests\n";
  return 0;
}
