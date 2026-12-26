#include "naim/runtime/infer/http/local_http_server.h"
#include "naim/runtime/infer/runtime/infer_control_support.h"
#include "naim/runtime/infer/runtime/infer_runtime_support.h"
#include "naim/runtime/infer/runtime/llama_prompt_cache_policy.h"
#include "naim/runtime/infer/runtime/replica_affinity_router.h"
#include "naim/security/crypto_utils.h"

#include <arpa/inet.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using nlohmann::json;
using Clock = std::chrono::steady_clock;

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void TestLocalHttpFailureResponse() {
  using naim::infer::runtime_support::LocalHttpFailureResponse;
  const auto invalid_json = std::make_exception_ptr(
      json::type_error::create(302, "unit test error detail", nullptr));
  const auto bad_request = LocalHttpFailureResponse(invalid_json, false);
  Check(bad_request && bad_request->status_code == 400,
        "an invalid JSON request must return HTTP 400");
  Check(json::parse(bad_request->body).at("message") == "invalid JSON request",
        "the response must omit JSON exception details");
  Check(!LocalHttpFailureResponse(invalid_json, true),
        "a running response must not get a second HTTP status line");

  const auto internal_error = LocalHttpFailureResponse(
      std::make_exception_ptr(std::runtime_error("unit test internal detail")), false);
  Check(internal_error && internal_error->status_code == 500,
        "an internal error must return HTTP 500");
  Check(json::parse(internal_error->body).at("message") == "internal inference error",
        "the response must omit internal exception details");
}

class Socket final {
 public:
  explicit Socket(int fd) : fd_(fd) { Check(fd >= 0, "socket creation failed"); }
  ~Socket() { close(fd_); }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  int get() const { return fd_; }

 private:
  int fd_;
};

class TempDir final {
 public:
  TempDir() {
    auto pattern = (std::filesystem::temp_directory_path() / "infer-proxy-test-XXXXXX").string();
    const auto* created = mkdtemp(pattern.data());
    Check(created != nullptr, "temporary directory creation failed");
    path_ = created;
  }
  ~TempDir() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

void WaitReadable(int fd, Clock::time_point deadline) {
  const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
      deadline - Clock::now()).count();
  Check(remaining > 0, "mock HTTP read timed out");
  pollfd event{fd, POLLIN, 0};
  Check(poll(&event, 1, static_cast<int>(remaining)) > 0, "mock HTTP read timed out");
}

void SendAll(int fd, const std::string& text) {
  std::size_t offset = 0;
  while (offset < text.size()) {
    const auto count = send(fd, text.data() + offset, text.size() - offset, 0);
    Check(count > 0, "mock HTTP send failed");
    offset += static_cast<std::size_t>(count);
  }
}

std::string ReadRequest(int fd) {
  const auto deadline = Clock::now() + std::chrono::seconds(2);
  std::string text;
  std::array<char, 4096> buffer{};
  while (text.size() < 16384) {
    WaitReadable(fd, deadline);
    const auto count = recv(fd, buffer.data(), buffer.size(), 0);
    Check(count > 0, "mock received an incomplete HTTP request");
    text.append(buffer.data(), static_cast<std::size_t>(count));
    const auto headers_end = text.find("\r\n\r\n");
    if (headers_end == std::string::npos) continue;
    const auto parsed = naim::infer::runtime_support::ParseHttpRequest(text);
    const auto length = parsed.headers.find("content-length");
    if (parsed.method == "GET" && parsed.path == "/props" &&
        length == parsed.headers.end() && text.size() == headers_end + 4)
      return text;
    Check(length != parsed.headers.end(), "forwarded request needs Content-Length");
    const auto expected = headers_end + 4 + std::stoul(length->second);
    if (text.size() >= expected) {
      Check(text.size() == expected, "forwarded Content-Length does not match the body");
      return text;
    }
  }
  throw std::runtime_error("mock request exceeded size limit");
}

std::string ReadResponse(int fd) {
  const auto deadline = Clock::now() + std::chrono::seconds(2);
  std::string text;
  std::array<char, 4096> buffer{};
  while (text.size() < 16384) {
    WaitReadable(fd, deadline);
    const auto count = recv(fd, buffer.data(), buffer.size(), 0);
    Check(count >= 0, "downstream response read failed");
    if (count == 0) return text;
    text.append(buffer.data(), static_cast<std::size_t>(count));
  }
  throw std::runtime_error("mock response exceeded size limit");
}

void TestNativeTokenCount() {
  using namespace naim::infer::runtime_support;
  const Socket listener(CreateListenSocket("127.0.0.1", 0));
  sockaddr_in address{};
  socklen_t size = sizeof(address);
  Check(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &size) == 0,
        "tokenizer address unavailable");
  int pair[2];
  Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "socketpair failed");
  const Socket client(pair[0]), proxy(pair[1]);
  const std::string body =
      R"({"messages":[{"role":"user","content":"test"}],"chat_template_kwargs":{"enable_thinking":false}})";
  auto upstream = std::async(std::launch::async, [&] {
    for (int step = 0; step < 2; ++step) {
      WaitReadable(listener.get(), Clock::now() + std::chrono::seconds(3));
      const Socket peer(accept(listener.get(), nullptr, nullptr));
      const auto request = ParseHttpRequest(ReadRequest(peer.get()));
      if (step == 0) {
        Check(request.path == "/v1/chat/completions/input_tokens" &&
                  nlohmann::json::parse(request.body) == nlohmann::json::parse(body),
              "native counter must receive the full template input");
      } else {
        Check(request.path == "/props", "check engine context after counting");
      }
      const std::string result = step == 0 ? R"({"input_tokens":37})"
          : R"({"default_generation_settings":{"n_ctx":8192}})";
      SendAll(peer.get(), "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
          std::to_string(result.size()) + "\r\nConnection: close\r\n\r\n" + result);
    }
  });
  std::atomic<bool> fallback{false};
  const auto response = MeasureLlamaChatTokens(
      {"POST", "/tokenize", {}, body}, {"127.0.0.1", ntohs(address.sin_port)},
      proxy.get(), fallback);
  upstream.get();
  Check(response && response->status_code == 200 && !fallback.load() &&
            nlohmann::json::parse(response->body) ==
                nlohmann::json({{"count", 37}, {"max_model_len", 8192}}),
        "native worker token measurement failed");
}

void TestWorkerGpuProbeBoundary() {
  using naim::infer::runtime_support::ProxyHttpRequest;
  naim::infer::RuntimeConfig config;
  const auto probe = [&](const std::string& method) {
    int pair[2];
    Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "test socketpair failed");
    const Socket proxy(pair[0]);
    const Socket consumer(pair[1]);
    const auto request = method + " /__naim/internal/gpu_devices HTTP/1.1\r\n"
        "Host: infer.test\r\nConnection: close\r\n\r\n";
    bool started = false;
    const bool handled = ProxyHttpRequest(
        config, proxy.get(), request, naim::infer::UpstreamTarget{"127.0.0.1", 0},
        nullptr, &started);
    Check(handled && started, "topology lookup must not reach the model endpoint");
    shutdown(proxy.get(), SHUT_WR);
    return ReadResponse(consumer.get());
  };
  Check(probe("GET").starts_with("HTTP/1.1 404"), "unknown worker topology is optional");
  config.gpu_device_ids = {std::string(64, 'a'), std::string(64, 'b')};
  const auto answer = probe("GET");
  const auto payload = answer.find("\r\n\r\n");
  Check(answer.starts_with("HTTP/1.1 200") && payload != std::string::npos,
        "worker reports known GPU devices");
  Check(json::parse(answer.substr(payload + 4)) == json{{"devices", config.gpu_device_ids}},
        "GPU topology lookup returns only device equality identifiers");
  Check(probe("POST").starts_with("HTTP/1.1 404"), "topology lookup is read only");
  config.replica_upstreams.push_back("http://127.0.0.1:0");
  Check(probe("GET").starts_with("HTTP/1.1 404"), "gateway must block the GPU probe route");
}

void TestWorkerKvProbeBoundary() {
  using naim::infer::runtime_support::ProxyHttpRequest;
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.enable_prefix_caching = true;
  config.protected_plane = true;
  const std::string key(64, '1');
  config.user_kv_slots = std::make_shared<naim::infer::UserKvSlots>(1, key);
  const std::string owner(64, 'a');
  const auto proof = naim::ComputeHmacSha256Hex(key, owner);
  nlohmann::ordered_json chat{
      {"__naim_kv_scope", owner}, {"__naim_kv_proof", proof},
      {"messages", nlohmann::ordered_json::array(
          {{{"role", "user"}, {"content", "private fixture"}}})}};
  const auto points = naim::infer::ReplicaAffinityRouter{}.PrefixHashes(chat.dump());
  config.user_kv_slots->Acquire(chat)->Commit(12);
  json query{{"__naim_kv_scope", owner}, {"__naim_kv_proof", proof},
             {"prefixes", points}};
  const auto probe = [&] {
    int pair[2];
    Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "test socketpair failed");
    const Socket proxy(pair[0]);
    const Socket consumer(pair[1]);
    const auto body = query.dump();
    const auto request = "POST /__naim/internal/kv_slots HTTP/1.1\r\n"
        "Host: infer.test\r\nConnection: close\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    bool started = false;
    const bool handled = ProxyHttpRequest(
        config, proxy.get(), request, naim::infer::UpstreamTarget{"127.0.0.1", 0},
        nullptr, &started);
    Check(handled && started, "internal probe must not reach the model endpoint");
    shutdown(proxy.get(), SHUT_WR);
    return ReadResponse(consumer.get());
  };
  const auto answer = probe();
  Check(answer.starts_with("HTTP/1.1 200"), "signed worker probe succeeds");
  const auto end = answer.find("\r\n\r\n");
  Check(end != std::string::npos, "response headers missing");
  const auto snapshot = json::parse(answer.substr(end + 4));
  Check(snapshot == json{{"free_slots", 1}, {"warm_prefix_count", 1},
                         {"busy_prefix_count", 0}, {"previous_prompt_tokens", 12}},
        "probe returns only availability and prefix counts");
  query["__naim_kv_proof"] = std::string(64, '0');
  Check(probe().starts_with("HTTP/1.1 403"), "invalid proof must fail at the worker");
  query["__naim_kv_proof"] = proof;
  config.user_kv_slots.reset();
  config.replica_upstreams.push_back("http://127.0.0.1:0");
  Check(probe().starts_with("HTTP/1.1 404"), "gateway must block the probe route");
}

void TestProtectedWorkerDiagnostics() {
  using naim::infer::runtime_support::ProxyHttpRequest;
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.protected_plane = true;
  for (const bool cache : {false, true}) {
    config.enable_prefix_caching = cache;
    if (cache) {
      config.user_kv_slots = std::make_shared<naim::infer::UserKvSlots>(1, std::string(64, '1'));
    }
    for (const std::string method : {"GET", "HEAD"}) {
      for (const std::string path : {"/slots", "/slots?fail_on_no_slot=1", "/metrics"}) {
        int pair[2];
        Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "test socketpair failed");
        const Socket proxy(pair[0]);
        const Socket consumer(pair[1]);
        const auto request = method + " " + path +
            " HTTP/1.1\r\nHost: infer.test\r\nConnection: close\r\n\r\n";
        bool started = false;
        const bool handled = ProxyHttpRequest(
            config, proxy.get(), request, naim::infer::UpstreamTarget{"127.0.0.1", 0},
            nullptr, &started);
        Check(handled && started, "protected diagnostics must not reach llama-server");
        shutdown(proxy.get(), SHUT_WR);
        Check(ReadResponse(consumer.get()).starts_with("HTTP/1.1 403"),
              "protected diagnostics must not disclose slot data");
      }
    }
  }
}

void TestDisconnectCancelsKvWait() {
  using namespace std::chrono_literals;
  using naim::infer::runtime_support::ProxyHttpRequest;
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.protected_plane = true;
  config.enable_prefix_caching = true;
  config.user_kv_slots = std::make_shared<naim::infer::UserKvSlots>(1, std::string(64, '1'));
  nlohmann::ordered_json busy_payload = nlohmann::ordered_json::object();
  auto busy_slot = config.user_kv_slots->Acquire(busy_payload);
  int pair[2];
  Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "test socketpair failed");
  const Socket proxy(pair[0]);
  const Socket consumer(pair[1]);
  const std::string body = R"({"messages":[{"role":"user","content":"wait"}]})";
  const auto request = "POST /v1/chat/completions HTTP/1.1\r\nHost: infer.test\r\n"
      "Connection: close\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\n\r\n" + body;
  std::promise<void> entered;
  auto started = entered.get_future();
  auto result = std::async(std::launch::async, [&] {
    entered.set_value();
    bool response_started = false;
    const bool forwarded = ProxyHttpRequest(
        config, proxy.get(), request, naim::infer::UpstreamTarget{"127.0.0.1", 0},
        nullptr, &response_started);
    return !forwarded && !response_started;
  });
  started.wait();
  const bool waited = result.wait_for(50ms) == std::future_status::timeout;
  shutdown(consumer.get(), SHUT_RDWR);
  const bool canceled = result.wait_for(500ms) == std::future_status::ready;
  busy_slot.reset();
  Check(waited && canceled && result.get(),
        "a disconnected caller must leave the KV wait before a slot frees");
}

void TestWorkerStopDrainsProxy(const std::filesystem::path&) {
  using namespace std::chrono_literals;
  using naim::infer::runtime_support::CreateListenSocket;
  const auto local_address = [](const Socket& listener) {
    sockaddr_in address{};
    socklen_t size = sizeof(address);
    Check(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &size) == 0,
          "failed to get a loopback listener address");
    return address;
  };
  const Socket upstream(CreateListenSocket("127.0.0.1", 0));
  const auto upstream_port = ntohs(local_address(upstream).sin_port);
  const auto proxy_address = [&] {
    const Socket probe(CreateListenSocket("127.0.0.1", 0));
    return local_address(probe);
  }();
  naim::infer::RuntimeConfig config;
  config.runtime_engine = "llama.cpp";
  config.protected_plane = true;
  config.enable_prefix_caching = true;
  config.user_kv_slots = std::make_shared<naim::infer::UserKvSlots>(1, std::string(64, '1'));
  const naim::infer::InferSignalService signals;
  naim::infer::LocalHttpServer server(
      "127.0.0.1", ntohs(proxy_address.sin_port), "test-worker", config, nullptr,
      signals, false, naim::infer::UpstreamTarget{"127.0.0.1", upstream_port});
  server.Start();

  const Socket client(socket(AF_INET, SOCK_STREAM, 0));
  Check(connect(client.get(), reinterpret_cast<const sockaddr*>(&proxy_address),
                sizeof(proxy_address)) == 0, "failed to connect to the test worker");
  const std::string body = R"({"messages":[{"role":"user","content":"wait"}]})";
  SendAll(client.get(), "POST /v1/chat/completions HTTP/1.1\r\nHost: infer.test\r\n"
      "Connection: close\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\n\r\n" + body);
  WaitReadable(upstream.get(), Clock::now() + 2s);
  const Socket peer(accept(upstream.get(), nullptr, nullptr));
  ReadRequest(peer.get());

  // The fake model stays silent. Stop must close the client, finish the
  // handler, close the upstream connection, and return the worker slot.
  server.Stop();
  Check(ReadResponse(peer.get()).empty(), "worker stop must close its upstream request");
  nlohmann::ordered_json next = nlohmann::ordered_json::object();
  Check(config.user_kv_slots->Acquire(next) != nullptr,
        "worker stop must return the lease to its KV slot pool");
}

// With llama_isolated, the plane is llama.cpp without the prompt cache: the
// proxy must replace a cache_prompt=true of the caller with false.
void TestProxyPreservesThinking(const std::filesystem::path& root,
                                bool thinking, bool stream,
                                int token_count = 0,
                                bool llama_isolated = false) {
  naim::infer::RuntimeConfig config;
  config.control_root = root.string();
  config.runtime_engine = llama_isolated ? "llama.cpp" : "vllm";
  config.enable_prefix_caching = !llama_isolated;
  config.reasoning_parser = "qwen3";
  const json active_model{{"model_id", "Qwen/test-model"},
                          {"llama_args", {"--reasoning", "off"}}};
  {
    std::ofstream output(root / "active-model.json");
    output << active_model.dump();
    Check(output.good(), "active-model fixture write failed");
  }
  Check(naim::infer::control_support::LoadActiveModel(config) == active_model,
        "test must load the legacy reasoning-off model fixture");

  const Socket listener(socket(AF_INET, SOCK_STREAM, 0));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = 0;
  Check(bind(listener.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0,
        "mock bind failed");
  Check(listen(listener.get(), 1) == 0, "mock listen failed");
  socklen_t address_size = sizeof(address);
  Check(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &address_size) == 0,
        "mock address lookup failed");

  // This is the already-normalized request received from interaction runtime.
  // Keep a public-v1 style required function call in the forwarding fixture.
  json payload{
      {"model", "test-model"},
      {"stream", stream},
      {"messages",
       json::array({{{"role", "user"}, {"content", "Test fixture"}}})},
      {"chat_template_kwargs", {{"enable_thinking", thinking}}},
      {"tool_choice", "required"},
      {"tools", json::array({{{"type", "function"},
                              {"function",
                               {{"name", "finish_response"},
                                {"parameters", {{"type", "object"}}}}}}})}};
  if (token_count) {
    payload["__naim_max_prompt_tokens"] = 8192;
    payload["max_tokens"] = 1024;
  }
  if (llama_isolated) payload["cache_prompt"] = true;
  const auto body = payload.dump();
  const auto request = "POST /v1/chat/completions HTTP/1.1\r\nHost: infer.test\r\n"
      "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\nConnection: close\r\n\r\n" + body;
  const std::string response_body = stream
      ? "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
        "data: {\"choices\":[],\"timings\":{\"cache_n\":20,\"prompt_n\":300,"
        "\"prompt_ms\":150.5,\"predicted_ms\":40.0}}\n\ndata: [DONE]\n\n"
      : R"({"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],)"
        R"("timings":{"cache_n":20,"prompt_n":300,"prompt_ms":150.5,"predicted_ms":40.0}})";
  const std::string content_type = stream ? "text/event-stream" : "application/json";

  int pair[2];
  Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "downstream socketpair failed");
  const Socket proxy_client(pair[0]);
  const Socket client(pair[1]);
  std::string captured;
  std::exception_ptr server_error;
  std::jthread mock([&] {
    try {
      if (token_count) {
        WaitReadable(listener.get(), Clock::now() + std::chrono::seconds(2));
        const Socket tokenizer(accept(listener.get(), nullptr, nullptr));
        const auto token_request =
            naim::infer::runtime_support::ParseHttpRequest(
                ReadRequest(tokenizer.get()));
        const auto token_body = json::parse(token_request.body);
        Check(token_request.path == "/tokenize",
              "count tokens before generation");
        Check(token_body.at("messages") == payload.at("messages") &&
                  token_body.at("tools") == payload.at("tools") &&
                  token_body.at("chat_template_kwargs") ==
                      payload.at("chat_template_kwargs"),
              "tokenizer must receive the final prompt and thinking policy");
        const auto result =
            json{{"count", token_count}, {"max_model_len", 9216}}.dump();
        SendAll(tokenizer.get(),
                "HTTP/1.1 200 OK\r\nContent-Type: "
                "application/json\r\nContent-Length: " +
                    std::to_string(result.size()) +
                    "\r\nConnection: close\r\n\r\n" + result);
        if (token_count > 7936) return;
      }
      WaitReadable(listener.get(), Clock::now() + std::chrono::seconds(2));
      const Socket peer(accept(listener.get(), nullptr, nullptr));
      captured = ReadRequest(peer.get());
      SendAll(peer.get(), "HTTP/1.1 200 OK\r\nContent-Type: " + content_type +
          "\r\nContent-Length: " + std::to_string(response_body.size()) +
          "\r\nConnection: close\r\n\r\n" + response_body);
    } catch (...) {
      server_error = std::current_exception();
    }
  });

  // Exercise the production function and both forwarding branches, not a copy
  // of its adaptation logic. The parent process enforces a hard case deadline.
  std::string timings;
  const bool proxied = naim::infer::runtime_support::ProxyHttpRequest(
      config, proxy_client.get(), request,
      naim::infer::UpstreamTarget{"127.0.0.1", ntohs(address.sin_port)},
      &timings);
  shutdown(proxy_client.get(), SHUT_WR);
  mock.join();
  if (server_error) std::rethrow_exception(server_error);
  Check(proxied, "production HTTP proxy failed");
  if (token_count > 7936) {
    const auto rejected = ReadResponse(client.get());
    Check(captured.empty(), "oversized input must not reach generation");
    Check(rejected.starts_with("HTTP/1.1 400") &&
              rejected.find("context_length_exceeded") != std::string::npos,
          "return a typed context rejection");
    return;
  }
  // The replica router measures the prompt speed of each replica from these
  // llama-server timings, in both forwarding branches.
  const auto timing = naim::infer::ReplicaAffinityRouter::ParseTimings(timings);
  Check(timing && timing->prompt_tokens == 300 && timing->cached_tokens == 20 &&
            timing->prompt_ms > 150,
        "proxy must return the llama-server timings of the response");
  payload.erase("__naim_max_prompt_tokens");
  if (llama_isolated) payload["cache_prompt"] = false;
  const auto forwarded = naim::infer::runtime_support::ParseHttpRequest(captured);
  Check(forwarded.method == "POST" && forwarded.path == "/v1/chat/completions",
        "proxy changed the upstream request route");
  const auto received = json::parse(forwarded.body);
  Check(received.at("chat_template_kwargs").at("enable_thinking") == thinking,
        "infer proxy overrode the interaction runtime thinking value");
  Check(received == payload, "infer proxy changed the normalized request payload");

  const auto response = ReadResponse(client.get());
  Check(response.starts_with("HTTP/1.1 200"), "proxy lost the successful response");
  Check(response.find(content_type) != std::string::npos, "proxy changed response content type");
  const auto boundary = response.find("\r\n\r\n");
  Check(boundary != std::string::npos, "proxy response headers are incomplete");
  const auto actual_body = response.substr(boundary + 4);
  if (stream) {
    Check(actual_body == response_body, "proxy lost SSE data or its terminal marker");
  } else {
    Check(json::parse(actual_body) == json::parse(response_body), "proxy changed the completion");
  }
}

// A client that leaves during a stream must stop only that request: the proxy
// returns false and closes the upstream connection, so vLLM aborts the
// generation. Writing to the closed client must not end the process with
// SIGPIPE, which restarted the whole infer runtime and vLLM on GPU01.
void TestClientDisconnectStopsUpstream(const std::filesystem::path& root) {
  naim::infer::RuntimeConfig config;
  config.control_root = root.string();
  config.runtime_engine = "vllm";
  const Socket listener(socket(AF_INET, SOCK_STREAM, 0));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  Check(bind(listener.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0,
        "mock bind failed");
  Check(listen(listener.get(), 1) == 0, "mock listen failed");
  socklen_t address_size = sizeof(address);
  Check(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &address_size) == 0,
        "mock address lookup failed");
  const auto body = json{{"model", "test-model"}, {"stream", true},
                         {"messages", json::array({{{"role", "user"}, {"content", "x"}}})}}.dump();
  const auto request = "POST /v1/chat/completions HTTP/1.1\r\nHost: infer.test\r\n"
      "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\nConnection: close\r\n\r\n" + body;
  int pair[2];
  Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "downstream socketpair failed");
  const Socket proxy_client(pair[0]);
  const int client = pair[1];
  bool upstream_closed = false;
  std::exception_ptr server_error;
  std::jthread mock([&] {
    try {
      WaitReadable(listener.get(), Clock::now() + std::chrono::seconds(2));
      const Socket peer(accept(listener.get(), nullptr, nullptr));
      ReadRequest(peer.get());
      const std::string head =
          "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
      Check(send(peer.get(), head.data(), head.size(), MSG_NOSIGNAL) > 0, "mock head send failed");
      const std::string chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";
      const auto deadline = Clock::now() + std::chrono::seconds(3);
      while (Clock::now() < deadline) {
        if (send(peer.get(), chunk.data(), chunk.size(), MSG_NOSIGNAL) <= 0) {
          upstream_closed = true;
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    } catch (...) {
      server_error = std::current_exception();
    }
  });
  std::jthread reader([&] {
    std::array<char, 256> buffer{};
    WaitReadable(client, Clock::now() + std::chrono::seconds(2));
    (void)recv(client, buffer.data(), buffer.size(), 0);
    close(client);  // The client leaves in the middle of the stream.
  });
  const bool proxied = naim::infer::runtime_support::ProxyHttpRequest(
      config, proxy_client.get(), request,
      naim::infer::UpstreamTarget{"127.0.0.1", ntohs(address.sin_port)});
  reader.join();
  mock.join();
  if (server_error) std::rethrow_exception(server_error);
  Check(!proxied, "a stream to a closed client must report a failed proxy");
  Check(upstream_closed, "the proxy must close the upstream stream after the client left");
}

// A turn that ends early (time limit or a closed caller) while vLLM still
// generates must close the upstream connection at once, so vLLM aborts the
// request and frees its sequence. The mock upstream sends nothing, like vLLM
// during a long non-stream generation or a long stream prefill.
void TestClientLeavesSilentUpstream(const std::filesystem::path& root, bool stream) {
  naim::infer::RuntimeConfig config;
  config.control_root = root.string();
  config.runtime_engine = "vllm";
  const Socket listener(socket(AF_INET, SOCK_STREAM, 0));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  Check(bind(listener.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0,
        "mock bind failed");
  Check(listen(listener.get(), 1) == 0, "mock listen failed");
  socklen_t address_size = sizeof(address);
  Check(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &address_size) == 0,
        "mock address lookup failed");
  const auto body = json{{"model", "test-model"}, {"stream", stream},
                         {"messages", json::array({{{"role", "user"}, {"content", "x"}}})}}.dump();
  const auto request = "POST /v1/chat/completions HTTP/1.1\r\nHost: infer.test\r\n"
      "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\nConnection: close\r\n\r\n" + body;
  int pair[2];
  Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "downstream socketpair failed");
  const Socket proxy_client(pair[0]);
  const int client = pair[1];
  bool upstream_closed = false;
  std::exception_ptr server_error;
  std::jthread mock([&] {
    try {
      WaitReadable(listener.get(), Clock::now() + std::chrono::seconds(2));
      const Socket peer(accept(listener.get(), nullptr, nullptr));
      ReadRequest(peer.get());
      // Generation is in progress: no bytes go back. Only a closed proxy
      // connection ends this wait.
      WaitReadable(peer.get(), Clock::now() + std::chrono::seconds(3));
      char byte = 0;
      upstream_closed = recv(peer.get(), &byte, 1, 0) <= 0;
    } catch (...) {
      server_error = std::current_exception();
    }
  });
  const auto started = Clock::now();
  std::jthread leaver([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    close(client);  // The turn ends early.
  });
  const bool proxied = naim::infer::runtime_support::ProxyHttpRequest(
      config, proxy_client.get(), request,
      naim::infer::UpstreamTarget{"127.0.0.1", ntohs(address.sin_port)});
  const auto elapsed = Clock::now() - started;
  leaver.join();
  mock.join();
  if (server_error) std::rethrow_exception(server_error);
  Check(!proxied, "a request of a closed client must report a failed proxy");
  Check(upstream_closed, "the proxy must close the silent upstream after the client left");
  Check(elapsed < std::chrono::seconds(2), "the proxy must not wait for the upstream to finish");
}

// A readiness probe reads the complete response and closes at once, before
// the upstream close arrives. This is a successful proxy, not an early turn
// end. Repeat to cover the timing.
void TestCompleteResponseThenClientClose(const std::filesystem::path& root) {
  naim::infer::RuntimeConfig config;
  config.control_root = root.string();
  config.runtime_engine = "vllm";
  for (int attempt = 0; attempt < 50; ++attempt) {
    const Socket listener(socket(AF_INET, SOCK_STREAM, 0));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    Check(bind(listener.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0,
          "mock bind failed");
    Check(listen(listener.get(), 1) == 0, "mock listen failed");
    socklen_t address_size = sizeof(address);
    Check(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&address), &address_size) == 0,
          "mock address lookup failed");
    const std::string response = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    int pair[2];
    Check(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "downstream socketpair failed");
    const Socket proxy_client(pair[0]);
    const int client = pair[1];
    std::exception_ptr server_error;
    std::jthread mock([&] {
      try {
        WaitReadable(listener.get(), Clock::now() + std::chrono::seconds(2));
        const Socket peer(accept(listener.get(), nullptr, nullptr));
        ReadRequest(peer.get());
        SendAll(peer.get(), response);
        // The HTTP server closes a little after the body, so the probe can
        // close first.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      } catch (...) {
        server_error = std::current_exception();
      }
    });
    std::jthread reader([&] {
      std::string received;
      std::array<char, 256> buffer{};
      while (received.size() < response.size()) {
        pollfd event{client, POLLIN, 0};
        if (poll(&event, 1, 2000) <= 0) break;
        const auto count = recv(client, buffer.data(), buffer.size(), 0);
        if (count <= 0) break;
        received.append(buffer.data(), static_cast<std::size_t>(count));
      }
      close(client);  // The probe has its complete answer.
    });
    const bool proxied = naim::infer::runtime_support::ProxyHttpRequest(
        config, proxy_client.get(),
        "GET /health HTTP/1.1\r\nHost: infer.test\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        naim::infer::UpstreamTarget{"127.0.0.1", ntohs(address.sin_port)});
    reader.join();
    mock.join();
    if (server_error) std::rethrow_exception(server_error);
    Check(proxied, "a complete response must not count as an early client close");
  }
}

bool RunForkedCase(const char* name,
                   const std::function<void(const std::filesystem::path&)>& test) {
  TempDir temp;
  const auto pid = fork();
  Check(pid >= 0, "test process fork failed");
  if (pid == 0) {
    // Default SIGPIPE action: the production code must not depend on callers.
    signal(SIGPIPE, SIG_DFL);
    try {
      test(temp.path());
      _exit(0);
    } catch (const std::exception& error) {
      std::cerr << name << ": " << error.what() << std::endl;
      _exit(1);
    }
  }
  const auto deadline = Clock::now() + std::chrono::seconds(8);
  int status = 0;
  while (Clock::now() < deadline) {
    const auto result = waitpid(pid, &status, WNOHANG);
    if (result == pid) {
      if (WIFSIGNALED(status))
        std::cerr << name << ": proxy process ended by signal "
                  << WTERMSIG(status) << std::endl;
      return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    if (result < 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  kill(pid, SIGKILL);
  waitpid(pid, &status, 0);
  std::cerr << name << ": case timed out\n";
  return false;
}

bool RunBoundedCase(bool thinking, bool stream, int token_count = 0) {
  TempDir temp;
  const auto pid = fork();
  Check(pid >= 0, "test process fork failed");
  if (pid == 0) {
    signal(SIGPIPE, SIG_IGN);
    try {
      TestProxyPreservesThinking(temp.path(), thinking, stream, token_count);
      _exit(0);
    } catch (const std::exception& error) {
      std::cerr << "thinking=" << thinking << " stream=" << stream << ": "
                << error.what() << std::endl;
      _exit(1);
    }
  }
  const auto deadline = Clock::now() + std::chrono::seconds(5);
  int status = 0;
  while (Clock::now() < deadline) {
    const auto result = waitpid(pid, &status, WNOHANG);
    if (result == pid) return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (result < 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  kill(pid, SIGKILL);
  waitpid(pid, &status, 0);
  std::cerr << "thinking=" << thinking << " stream=" << stream << ": case timed out\n";
  return false;
}

}  // namespace

int main() {
  try {
    TestNativeTokenCount();
    TestWorkerGpuProbeBoundary();
    std::cout << "PASS infer-worker-gpu-probe-boundary" << std::endl;
    TestWorkerKvProbeBoundary();
    std::cout << "PASS infer-worker-kv-probe-boundary" << std::endl;
    TestProtectedWorkerDiagnostics();
    std::cout << "PASS infer-protected-worker-diagnostics" << std::endl;
    TestDisconnectCancelsKvWait();
    std::cout << "PASS infer-proxy-disconnect-cancels-kv-wait" << std::endl;
    TestLocalHttpFailureResponse();
    std::cout << "PASS infer-local-http-failure-response" << std::endl;
    bool passed = RunForkedCase("worker shutdown", TestWorkerStopDrainsProxy);
    std::cout << (passed ? "PASS" : "FAIL") << " infer-worker-stop-drains-proxy" << std::endl;
    for (const bool stream : {false, true}) {
      for (const bool thinking : {false, true}) {
        const bool ok = RunBoundedCase(thinking, stream);
        std::cout << (ok ? "PASS" : "FAIL") << " infer-proxy-thinking-"
                  << thinking << "-stream-" << stream << std::endl;
        passed = passed && ok;
      }
    }
    for (const bool stream : {false, true})
      for (int count : {7936, 7937, 8193})
        passed = RunBoundedCase(true, stream, count) && passed;
    const bool disconnect =
        RunForkedCase("client disconnect", TestClientDisconnectStopsUpstream);
    std::cout << (disconnect ? "PASS" : "FAIL") << " infer-proxy-client-disconnect" << std::endl;
    passed = disconnect && passed;
    const bool complete =
        RunForkedCase("complete response", TestCompleteResponseThenClientClose);
    std::cout << (complete ? "PASS" : "FAIL") << " infer-proxy-complete-response-client-close"
              << std::endl;
    passed = complete && passed;
    for (const bool stream : {false, true}) {
      const bool closed = RunForkedCase(
          stream ? "silent stream upstream" : "silent upstream",
          [stream](const std::filesystem::path& root) {
            TestClientLeavesSilentUpstream(root, stream);
          });
      std::cout << (closed ? "PASS" : "FAIL")
                << " infer-proxy-early-end-closes-upstream-stream-" << stream << std::endl;
      passed = closed && passed;
    }
    for (const bool stream : {false, true}) {
      const bool isolated = RunForkedCase(
          stream ? "llama prompt cache off stream" : "llama prompt cache off",
          [stream](const std::filesystem::path& root) {
            TestProxyPreservesThinking(root, false, stream, 0, true);
          });
      std::cout << (isolated ? "PASS" : "FAIL")
                << " infer-proxy-llama-prompt-cache-off-stream-" << stream << std::endl;
      passed = isolated && passed;
    }
    return passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
