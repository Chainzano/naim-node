#include "naim/runtime/draft_policy.h"
#include "naim/runtime/infer/http/local_http_server.h"

#include <cerrno>
#include <cstdlib>
#include <string_view>
#include <exception>
#include <iostream>
#include <syncstream>
#include <algorithm>
#include <chrono>
#include <string>
#include <system_error>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>

#include <nlohmann/json.hpp>

#include "naim/runtime/infer/runtime/infer_runtime_support.h"

namespace naim::infer {

std::optional<SimpleResponse> runtime_support::LocalHttpFailureResponse(
    std::exception_ptr error, bool response_started) {
  if (response_started || !error) {
    return std::nullopt;
  }
  try {
    std::rethrow_exception(error);
  } catch (const nlohmann::json::exception&) {
    return SimpleResponse{
        400, "application/json", R"({"status":"error","message":"invalid JSON request"})"};
  } catch (...) {
    return SimpleResponse{
        500, "application/json", R"({"status":"error","message":"internal inference error"})"};
  }
}

LocalHttpServer::LocalHttpServer(
    std::string host,
    int port,
    std::string service_name,
    const RuntimeConfig& config,
    LlamaLibraryEngine* engine,
    const InferSignalService& signal_service,
    bool dynamic_upstream,
    std::optional<UpstreamTarget> upstream,
    bool llama_server_worker)
    : host_(std::move(host)),
      port_(port),
      service_name_(std::move(service_name)),
      config_(config),
      engine_(engine),
      signal_service_(signal_service),
      dynamic_upstream_(dynamic_upstream),
      upstream_(std::move(upstream)),
      llama_server_worker_(llama_server_worker) {}

LocalHttpServer::~LocalHttpServer() {
  Stop();
}

void LocalHttpServer::Start() {
  listen_fd_ = runtime_support::CreateListenSocket(host_, port_);
  running_ = true;
  worker_ = std::thread([this]() { AcceptLoop(); });
}

void LocalHttpServer::Stop() {
  running_ = false;
  if (listen_fd_ >= 0) {
    shutdown(listen_fd_, SHUT_RDWR);
  }
  if (worker_.joinable()) {
    worker_.join();
  }
  {
    std::unique_lock lock(clients_mutex_);
    for (const int fd : clients_) shutdown(fd, SHUT_RDWR);
    clients_done_.wait(lock, [this] { return clients_.empty(); });
  }
  if (listen_fd_ >= 0) {
    close(listen_fd_);
    listen_fd_ = -1;
  }
}

void LocalHttpServer::AcceptLoop() {
  while (running_ && !signal_service_.StopRequested()) {
    const int client_fd = accept(listen_fd_, nullptr, nullptr);
    if (client_fd < 0) {
      if (running_ && errno == EINTR) {
        continue;
      }
      break;
    }
    if (!connection_limiter_.TryAcquire()) {
      runtime_support::SendErrorResponse(client_fd, 503,
                                         "too many concurrent connections");
      shutdown(client_fd, SHUT_RDWR);
      close(client_fd);
      continue;
    }
    {
      const std::lock_guard lock(clients_mutex_);
      clients_.insert(client_fd);
    }
    const auto finish = [this, client_fd] {
      const std::lock_guard lock(clients_mutex_);
      shutdown(client_fd, SHUT_RDWR);
      close(client_fd);
      clients_.erase(client_fd);
      connection_limiter_.Release();
      if (clients_.empty()) clients_done_.notify_all();
    };
    try {
      std::thread([this, client_fd, finish] {
        HandleClient(client_fd);
        finish();
      }).detach();
    } catch (const std::system_error&) {
      finish();
    }
  }
  running_ = false;
}

void LocalHttpServer::HandleClient(int client_fd) noexcept {
  bool response_started = false;
  try {
    ServeClient(client_fd, response_started);
  } catch (...) {
    try {
      const auto response =
          runtime_support::LocalHttpFailureResponse(std::current_exception(), response_started);
      if (response) {
        runtime_support::SendResponse(client_fd, *response);
      }
    } catch (...) {
      // Close the connection if the worker cannot send an error response.
    }
  }
}

void LocalHttpServer::ServeClient(int client_fd, bool& response_started) {
  const auto read_result = naim::core::ReadBoundedHttpRequest(
      client_fd, naim::core::BoundedHttpReadLimits{},
      [](const std::string &request_data) {
        const std::size_t headers_end = request_data.find("\r\n\r\n");
        if (headers_end == std::string::npos) {
          return std::size_t{0};
        }
        const HttpRequest partial =
            runtime_support::ParseHttpRequest(request_data);
        const auto content_length = partial.headers.find("content-length");
        const std::size_t body_bytes =
            content_length == partial.headers.end()
                ? 0
                : static_cast<std::size_t>(std::stoull(content_length->second));
        return headers_end + 4 + body_bytes;
      });
  if (read_result.status == naim::core::BoundedHttpReadStatus::complete) {
    if (!running_) return;
    const std::string &request_data = read_result.request_data;
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    HttpRequest request = runtime_support::ParseHttpRequest(request_data);
    if (dynamic_upstream_) {
      // A chat request goes to the replica that has its prompt prefix
      // (ReplicaAffinityRouter). Other requests take the replicas in turn.
      const auto bytes = request.body.size();
      nlohmann::ordered_json parsed;
      const auto path = request.path;
      const auto micros = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
      };
      std::int64_t probe_us = 0;
      std::int64_t queue_us = 0;
      std::size_t feedback_count = 0;
      std::size_t devices = 1;
      std::size_t observed_devices = 0;
      std::size_t cold_bytes = 0;
      std::size_t dispatch_limit = 0;
      std::optional<PrefillAdmission::Permit> permit;
      std::string lease;
      std::optional<std::uint64_t> active_prompt;
      std::optional<UpstreamTarget> upstream;
      const bool auto_draft = config_.runtime_engine == "llama.cpp" &&
                              config_.speculative_config.is_object() &&
                              config_.speculative_config.value("method", "") == "auto";
      if (!config_.replica_upstreams.empty() && request.method == "POST" &&
          (request.path.rfind("/v1/chat/completions", 0) == 0 ||
           (auto_draft && request.path.rfind("/v1/completions", 0) == 0))) {
        parsed = nlohmann::ordered_json::parse(request.body, nullptr, false);
        const auto points = affinity_router_.PrefixPointsFromJson(parsed);
        std::size_t detected = 1;
        const auto ready_candidates = [&] {
          auto snapshot = runtime_support::SnapshotReplicaHealth(config_);
          auto candidates = std::move(snapshot.ready_upstreams);
          if (auto_draft) {
            candidates = naim::runtime::DraftCandidates(
                config_.speculative_config, config_.replica_upstreams, candidates, request.body);
          }
          detected = replica_support::CountReplicaGpuGroups(snapshot, candidates);
          devices = config_.prefill_devices > 0 ? config_.prefill_devices : detected;
          observed_devices = std::count_if(candidates.begin(), candidates.end(), [&](const auto& url) {
            const auto entry = snapshot.gpu_devices.find(url);
            return entry != snapshot.gpu_devices.end() && !entry->second.empty();
          });
          return candidates;
        };
        auto candidates = ready_candidates();
        const int slots = config_.protected_plane && config_.enable_prefix_caching
                              ? config_.max_num_seqs : 1;
        const auto before_probe = Clock::now();
        auto feedback = runtime_support::QueryReplicaKvSlots(config_, parsed, candidates, points);
        const auto before_queue = Clock::now();
        probe_us = micros(before_probe, before_queue);
        if (!points.empty() && !candidates.empty()) {
          std::size_t warm = 0;
          for (const auto& entry : feedback) warm = std::max(warm, entry.second.warm_bytes);
          cold_bytes = points.back().bytes - std::min(points.back().bytes, warm);
          const bool decision = PrefillAdmission::Interactive(parsed, bytes);
          if (decision || affinity_router_.LargePrefill(points, &feedback)) {
            static const bool coordinated = [] {
              const auto* value = std::getenv("NAIM_LLAMA_COORDINATED_ADMISSION");
              return value && std::string_view(value) == "1";
            }();
            if (coordinated && !decision && devices == 1 && candidates.size() == 1 &&
                feedback.size() == 1 && feedback.contains(candidates.front())) {
              dispatch_limit = PrefillAdmission::DispatchLimit(
                  slots, feedback.at(candidates.front()).free_slots);
            }
            permit.emplace(admission_, decision, devices, cold_bytes, dispatch_limit);
          }
        }
        queue_us = micros(before_queue, Clock::now());
        if (!running_) return;
        // A slot can be evicted during admission. Refresh health and ownership.
        if (queue_us > 10000) {
          candidates = ready_candidates();
          const auto refresh = Clock::now();
          feedback = runtime_support::QueryReplicaKvSlots(config_, parsed, candidates, points);
          probe_us += micros(refresh, Clock::now());
        }
        feedback_count = feedback.size();
        const bool shared = detected == 1 && candidates.size() > 1 &&
                            observed_devices == candidates.size();
        lease = affinity_router_.AcquirePrepared(candidates, points, slots, &active_prompt,
                                                 &feedback, shared);
        if (!lease.empty()) {
          try {
            upstream = runtime_support::ParseUpstreamUrl(lease);
          } catch (const std::exception&) {
            upstream.reset();
          }
        }
      } else {
        upstream = runtime_support::ResolveRuntimeUpstreamTarget(config_);
      }
      const auto dispatch = Clock::now();
      bool proxied = false;
      std::string timings;
      std::optional<ReplicaAffinityRouter::PromptTiming> timing;
      try {
        proxied = upstream.has_value() &&
                  runtime_support::ProxyHttpRequest(
                      config_, client_fd, request_data, *upstream,
                      lease.empty() ? nullptr : &timings, &response_started,
                      &request, parsed.is_object() ? &parsed : nullptr);
        // A telemetry failure must also release the in-flight prompt.
        if (!timings.empty()) timing = ReplicaAffinityRouter::ParseTimings(timings);
        if (timing) {
          affinity_router_.Observe(lease, bytes, *timing);
          if (timing->cached_tokens == 0 && timing->prompt_tokens >= 256)
            admission_.Observe(cold_bytes, timing->prompt_ms);
        }
      } catch (...) {
        affinity_router_.Release(lease, active_prompt);
        throw;
      }
      affinity_router_.Release(lease, active_prompt);
      if (!lease.empty() && config_.trace_inference) {
        const auto metrics = timing.value_or(ReplicaAffinityRouter::PromptTiming{});
        std::osyncstream(std::clog) << "[naim-perf] "
            << nlohmann::json{{"prepare_us", micros(started, dispatch) - probe_us - queue_us},
                              {"probe_us", probe_us}, {"queue_us", queue_us},
                              {"dispatch_limit", dispatch_limit},
                              {"gpu_groups", devices}, {"mapped_replicas", observed_devices},
                              {"replica_count", feedback_count}, {"proxied", proxied},
                              {"timings_present", timing.has_value()},
                              {"generated_tokens", metrics.predicted_tokens},
                              {"proxy_us", micros(dispatch, Clock::now())},
                              {"prompt_tokens", metrics.prompt_tokens},
                              {"cached_tokens", metrics.cached_tokens},
                              {"prefill_ms", metrics.prompt_ms},
                              {"decode_ms", metrics.predicted_ms}}.dump() << std::endl;
      }
      if (!proxied) {
        std::cerr << "[naim-infer] dynamic proxy failed path=" << path;
        if (upstream.has_value()) {
          std::cerr << " upstream=" << upstream->host << ":" << upstream->port;
        } else {
          std::cerr << " upstream=(unresolved)";
        }
        std::cerr << " replica_upstreams=" << config_.replica_upstreams.size();
        std::cerr << std::endl;
        if (!response_started) {
          response_started = true;
          runtime_support::SendErrorResponse(client_fd, 503, "upstream runtime is unavailable");
        }
      }
    } else if (upstream_.has_value()) {
      if (llama_server_worker_) {
        if (const auto measured =
                runtime_support::MeasureLlamaChatTokens(
                    request, *upstream_, client_fd, render_first_)) {
          response_started = true;
          runtime_support::SendResponse(client_fd, *measured);
          return;
        }
      }
      if (!runtime_support::ProxyHttpRequest(
              config_, client_fd, request_data, *upstream_, nullptr, &response_started, &request) &&
          !response_started) {
        response_started = true;
        runtime_support::SendErrorResponse(client_fd, 503, "upstream runtime is unavailable");
      }
    } else {
      if (runtime_support::RequestWantsStream(request)) {
        response_started = true;
        runtime_support::HandleStreamingChatRequest(client_fd, config_, request, engine_);
      } else {
        const SimpleResponse response =
            runtime_support::HandleLocalRequest(config_, request, service_name_, engine_);
        response_started = true;
        runtime_support::SendResponse(client_fd, response);
      }
    }
  } else {
    const int status_code =
        naim::core::BoundedHttpReadStatusCode(read_result.status);
    if (status_code != 0) {
      response_started = true;
      runtime_support::SendErrorResponse(client_fd, status_code,
                                         read_result.message);
    }
  }
}

}  // namespace naim::infer
