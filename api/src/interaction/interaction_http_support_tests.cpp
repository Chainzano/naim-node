#include "naim/control/interaction/interaction_knowledge_context.h"
#include "default_settings.h"
#include "naim/control/interaction/interaction_model_metrics.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "naim/api/interaction/interaction_http_service.h"
#include "naim/api/interaction/interaction_http_support.h"
#include "naim/api/server/controller_component_factory.h"
#include "naim/control/telemetry/telemetry_live_store.h"
#include "naim/control/interaction/interaction_completion_policy_support.h"
#include "naim/control/interaction/interaction_reasoning_trace.h"
#include "naim/control/interaction/interaction_service.h"
#include "naim/control/interaction/interaction_sse_frame_builder.h"
#include "naim/control/interaction/interaction_text_post_processor.h"
#include "naim/control/interaction/interaction_upstream_event_parser.h"
#include "naim/control/interaction/managed_inference_policy.h"
#include "naim/runtime/runtime_status.h"
#include "naim/security/crypto_utils.h"
#if !defined(_WIN32)
#include <httplib.h>
#include <sys/socket.h>
#include <unistd.h>
#include "naim/platform/posix_file_descriptor.h"

using naim::ParseControllerEndpointTarget;
using naim::controller::InteractionHttpService;
using naim::controller::InteractionHttpSupport;
#endif

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void TestInteractionUsesLiveHostTelemetry() {
  using namespace naim::controller;
  const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto root = std::filesystem::temp_directory_path() /
                    ("naim-interaction-live-telemetry-" + std::to_string(suffix));
  Expect(std::filesystem::create_directory(root), "must create the telemetry test directory");
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove_all(path, error);
    }
  } cleanup{root};
  const auto db_path = (root / "controller.sqlite").string();
  naim::ControllerStore store(db_path);
  store.Initialize();

  naim::DesiredState state;
  state.plane_name = "telemetry-plane";
  state.plane_shared_disk_name = "telemetry-shared";
  state.control_root = "/tmp/naim/control";
  state.bootstrap_model = naim::BootstrapModelSpec{};
  state.bootstrap_model->model_id = "test-model";
  state.bootstrap_model->served_model_name = "test-model";
  state.plane_mode = naim::PlaneMode::Llm;
  state.inference.primary_infer_node = "telemetry-host";
  state.inference.runtime_engine = "llama.cpp";
  state.gateway.listen_host = "127.0.0.1";
  state.gateway.listen_port = 48158;
  naim::NodeInventory node;
  node.name = state.inference.primary_infer_node;
  node.execution_mode = naim::HostExecutionMode::Mixed;
  state.nodes.push_back(node);
  naim::InstanceSpec instance;
  instance.name = "infer-telemetry-plane";
  instance.role = naim::InstanceRole::Infer;
  instance.node_name = state.inference.primary_infer_node;
  instance.plane_name = state.plane_name;
  state.instances.push_back(instance);
  store.ReplaceDesiredState(state, 1);
  store.UpdatePlaneState(state.plane_name, "running");

  const auto now_ms = [] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
  };
  naim::RuntimeProcessStatus infer;
  infer.instance_name = instance.name;
  infer.instance_role = "infer";
  infer.node_name = instance.node_name;
  infer.plane_name = state.plane_name;
  infer.runtime_phase = "running";
  infer.replica_health = naim::ReplicaHealthStatus{
      .expected = 1,
      .ready = 0,
      .degraded = 1,
      .active_model_ready = true,
      .gateway_ready = true,
      .observed_at_unix_ms = now_ms() - 60000,
  };
  naim::HostObservation observation;
  observation.node_name = instance.node_name;
  observation.plane_name = state.plane_name;
  observation.instance_runtime_json = naim::SerializeRuntimeStatusListJson({infer});
  store.UpsertHostObservation(observation);

  TelemetryLiveStore telemetry;
  const ControllerComponentFactory factory(naim::test::kDefaultSettings);
  const auto interaction = factory.CreateInteractionHttpService(telemetry);
  const auto before = interaction.ResolvePlane(db_path, state.plane_name);
  Expect(before.status_payload.at("replica_groups_ready") == 0,
         "the inventory observation must report no ready replicas");

  infer.ready = true;
  infer.replica_health->ready = 1;
  infer.replica_health->degraded = 0;
  infer.replica_health->launch_ready = true;
  infer.replica_health->inference_ready = true;
  infer.replica_health->observed_at_unix_ms = now_ms();
  naim::HostTelemetryFrame frame;
  frame.node_name = instance.node_name;
  frame.plane_name = "other-plane-on-the-same-host";
  frame.sequence = static_cast<std::uint64_t>(infer.replica_health->observed_at_unix_ms);
  frame.ttl_ms = 10000;
  frame.instance_runtime.push_back(infer);
  const auto wire = naim::SerializeHostTelemetryFrameJson(frame);
  Expect(telemetry.Upsert(naim::DeserializeHostTelemetryFrameJson(wire)),
         "must insert the live telemetry frame");
  const auto after = interaction.ResolvePlane(db_path, state.plane_name);
  Expect(after.status_payload.at("replica_groups_ready") == 1 &&
             after.status_payload.at("replica_groups_degraded") == 0 && after.CanServe(),
         "the API must use the live replica counts from the Controller store: " + after.status_payload.dump());
}

#if !defined(_WIN32)
void TestPrivateRuntimeReadinessCredential() {
  httplib::Server upstream;
  upstream.Get("/v1/models", [](const auto &request, auto &response) {
    response.status =
        request.get_header_value("x-naim-interaction-direct-proxy-token") ==
                "synthetic-private-probe-key"
            ? 200
            : 401;
    response.set_content("{}", "application/json");
  });
  const auto port = upstream.bind_to_any_port("127.0.0.1");
  Expect(port > 0, "private readiness fixture must bind loopback");
  std::jthread worker([&] { upstream.listen_after_bind(); });
  struct StopServer {
    httplib::Server &server;
    ~StopServer() { server.stop(); }
  } stop{upstream};
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!upstream.is_running()) {
    Expect(std::chrono::steady_clock::now() < deadline,
           "private readiness fixture deadline");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto target =
      ParseControllerEndpointTarget("http://127.0.0.1:" + std::to_string(port));
  const naim::controller::InteractionRuntimeSupportService support;
  Expect(!support.ProbeControllerTargetOk(target, "/v1/models"),
         "a private runtime must reject an unauthenticated readiness probe");
  target.direct_proxy_token = "synthetic-private-probe-key";
  Expect(
      support.ProbeControllerTargetOk(target, "/v1/models"),
      "an admitted private readiness probe must send its runtime credential");
}

void TestProvidedHttpFailureBeforeAcknowledgement(int upstream_status = 422,
                                                  int client_status = 422) {
  using namespace naim::controller;
  using nlohmann::json;
  const std::string private_marker = "SYNTHETIC_PRIVATE_RESPONSE_BODY";
  std::atomic<unsigned> calls{0};
  const auto code =
      upstream_status == 401 ? "unauthorized" : "prompt_token_budget_exceeded";
  httplib::Server upstream;
  upstream.Post(R"(/.*)", [&](const auto &, auto &response) {
    ++calls;
    response.status = upstream_status;
    response.set_content(json{{"error", {{"code", code},
        {"message", private_marker}, {"retryable", false},
        {"details", {{"prompt_tokens", 1200}, {"max_prompt_tokens", 1000},
                     {"private_data", private_marker}}}}},
        {"request_excerpt", private_marker}}.dump(), "application/json");
  });
  const auto port = upstream.bind_to_any_port("127.0.0.1");
  Expect(port > 0, "provided HTTP fixture must bind loopback");
  std::jthread worker([&] { upstream.listen_after_bind(); });
  struct StopServer {
    httplib::Server &server;
    ~StopServer() { server.stop(); }
  } stop{upstream};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!upstream.is_running()) {
    Expect(std::chrono::steady_clock::now() < deadline,
           "provided HTTP fixture must become ready");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const ControllerRuntimeSupportService runtime_support;
  const DesiredStatePolicyService desired_policy;
  const InteractionRuntimeSupportService interaction_support;
  InteractionHttpService service(InteractionHttpSupport(runtime_support, desired_policy,
                                                       interaction_support,
                                                       naim::test::kDefaultSettings.control));
  InteractionStreamSetup setup;
  setup.plane_name = "provided-http-check";
  setup.resolution.desired_state.plane_name = setup.plane_name;
  setup.resolution.target = ControllerEndpointTarget{
      "http://127.0.0.1:" + std::to_string(port), "127.0.0.1", port, ""};
  setup.request_context.request_id = "provided-http-request";
  setup.request_context.persist_conversation = false;
  setup.request_context.payload = {
      {"context_mode", "provided_only"}, {"store", false},
      {"web_lookup_disabled", true},
      {"messages", json::array({{{"role", "user"}, {"content", "Synthetic task"}}})}};
  setup.request_context.original_payload = setup.request_context.payload;
  setup.resolved_policy.policy.max_continuations = 0;
  int descriptors[2];
  Expect(::socketpair(AF_UNIX, SOCK_STREAM, 0, descriptors) == 0,
         "provided HTTP fixture must create downstream sockets");
  naim::platform::PosixFileDescriptor reader(descriptors[0]), writer(descriptors[1]);
  timeval timeout{3, 0};
  Expect(::setsockopt(reader.Get(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0,
         "provided HTTP fixture must bound its observation");
  int delivery = ::dup(writer.Get());
  Expect(delivery >= 0, "provided HTTP fixture must transfer a socket");
  try {
    service.StreamPreparedInteractionSse(delivery, "/does-not-exist/provided.sqlite",
                                         "provided-http-request", std::move(setup));
    delivery = -1; // The HTTP owner closes its descriptor.
  } catch (...) {
    ::close(delivery);
    throw;
  }
  ::shutdown(writer.Get(), SHUT_WR);
  std::string response;
  char buffer[4096];
  for (;;) {
    const auto count = ::read(reader.Get(), buffer, sizeof(buffer));
    Expect(count >= 0, "provided HTTP error response must finish before its deadline");
    if (!count) break;
    response.append(buffer, count);
  }
  const auto split = response.find("\r\n\r\n");
  Expect(split != std::string::npos && response.starts_with("HTTP/1.1 " + std::to_string(client_status)),
         "pre-acknowledgement failure must remain an HTTP error");
  auto headers = response.substr(0, split);
  std::transform(headers.begin(), headers.end(), headers.begin(),
                 [](unsigned char ch) { return std::tolower(ch); });
  const auto payload = json::parse(response.substr(split + 4));
  Expect(headers.find("x-naim-context-mode") == std::string::npos && calls == 1,
         "failure cannot acknowledge provided mode or repeat inference");
  Expect(payload.at("error").at("code") == code &&
             payload.at("error").at("retryable") == false,
         "HTTP owner hid the actual pre-acknowledgement failure");
  if (client_status == 422)
    Expect(payload.at("error").at("details").at("prompt_tokens") == 1200 &&
               payload.at("error").at("details").at("max_prompt_tokens") == 1000,
           "HTTP owner lost safe input-limit metadata");
  else
    Expect(!payload.at("error").contains("details"),
           "Public 5xx handling must retain its detail redaction policy");
  Expect(response.find(private_marker) == std::string::npos,
         "HTTP owner exposed private upstream text");
  std::cout << "ok: provided-http-pre-ack-error-without-context-confirmation\n";
}
#endif

void TestKnowledgeContextBudget() {
  const nlohmann::json record = {{"title", "Source"},
                                 {"knowledge_id", "source-1"},
                                 {"block_id", "block-1"},
                                 {"text", std::string(30000, 'x') + "текст"}};
  const nlohmann::json payload = {
      {"context", nlohmann::json::array({record, record})}};
  const auto instruction =
      naim::controller::BuildKnowledgeInstruction(payload, 4096);
  Expect(instruction.size() <= 4096,
         "first oversized Knowledge record must fit budget");
  Expect(instruction.find("knowledge_id: source-1") != std::string::npos,
         "bounded Knowledge must retain source identity");
  Expect(instruction.find("omitted") != std::string::npos,
         "omitted context must be explicit");
  Expect(payload.at("context").at(0) == record,
         "original Knowledge must remain unchanged");
  auto unicode = record;
  unicode["text"] = std::string{};
  for (int i = 0; i < 2000; ++i)
    unicode["text"].get_ref<std::string &>() += "я";
  const auto bounded = naim::controller::BuildKnowledgeInstruction(
      {{"context", nlohmann::json::array({unicode})}}, 513);
  Expect(!nlohmann::json::parse(nlohmann::json(bounded).dump()).is_discarded(),
         "bounded Knowledge must preserve UTF-8");
  auto huge_header = record;
  huge_header["title"] = std::string(8000, 'h');
  Expect(naim::controller::BuildKnowledgeInstruction(
             {{"context", nlohmann::json::array({huge_header})}}, 256)
                 .size() <= 256,
         "source headers must count toward budget");
  std::cout << "ok: knowledge-context-budget\n";
}

void TestInteractionSupportMatchesRuntimeOnlyPlaneObservation() {
  const naim::controller::ControllerRuntimeSupportService runtime_support_service;
  const naim::controller::DesiredStatePolicyService desired_state_policy_service;
  const naim::controller::InteractionRuntimeSupportService interaction_runtime_support_service;
  const InteractionHttpSupport support(
      runtime_support_service,
      desired_state_policy_service,
      interaction_runtime_support_service,
      naim::test::kDefaultSettings.control);

  naim::HostObservation observation;
  observation.node_name = "remote-app-host";
  observation.instance_runtime_json = naim::SerializeRuntimeStatusListJson({
      naim::RuntimeProcessStatus{
          "app-cypher", "app", "remote-app-host", "", "", "running", "", "", 101, 0, true},
      naim::RuntimeProcessStatus{
          "skills-cypher", "skills", "remote-app-host", "", "", "running", "", "", 102, 0,
          true},
      naim::RuntimeProcessStatus{
          "webgateway-cypher", "browsing", "remote-app-host", "", "", "running", "", "", 103,
          0, true},
  });

  Expect(
      support.ObservationMatchesPlane(observation, "cypher"),
      "interaction support should match runtime-only app/skills/webgateway observations");
  Expect(
      !support.ObservationMatchesPlane(observation, "other-plane"),
      "interaction support should reject foreign runtime-only observations");

  std::cout << "ok: interaction-support-runtime-only-plane-match" << '\n';
}

void TestInteractionUpstreamErrorPreservesTypedPolicyDenial() {
  const std::string sensitive_request = "api_key=sk-test-do-not-log";
  const nlohmann::json body = {
      {"error", "webgateway_request_blocked"},
      {"message", "WebGateway policy blocked this browsing request"},
      {"retryable", false},
      {"webgateway",
       {{"lookup_state", "blocked"},
        {"lookup_attempted", false},
        {"reason", "sensitive_egress_data"},
        {"errors", {{{"message", sensitive_request}}}}}},
      {"request_excerpt", sensitive_request}};
  const naim::controller::InteractionUpstreamHttpError error(403, body.dump());

  Expect(error.status_code() == 403,
         "typed upstream policy denial should preserve HTTP 403");
  Expect(error.code() == "webgateway_request_blocked",
         "typed upstream policy denial should preserve its error code");
  Expect(!error.retryable(),
         "typed upstream policy denial should remain non-retryable");
  Expect(error.details().at("webgateway").at("lookup_attempted") == false,
         "typed upstream policy denial should preserve egress evidence");
  Expect(std::string(error.what()).find(sensitive_request) == std::string::npos,
         "upstream transport exception must not log request or response bodies");
  Expect(error.user_message().find(sensitive_request) == std::string::npos &&
             error.details().dump().find(sensitive_request) == std::string::npos,
         "typed upstream error must expose only allow-listed safe metadata");
  std::cout << "ok: interaction-upstream-typed-policy-denial" << '\n';
}

void TestInteractionUpstreamErrorNormalizesServerFailure() {
  const naim::controller::InteractionUpstreamHttpError error(
      502, R"({"error":"runtime_failed","message":"temporary failure","retryable":true})");
  Expect(error.status_code() == 503,
         "upstream server failure should normalize to service unavailable");
  Expect(error.code() == "runtime_failed",
         "typed upstream server failure should preserve its code");
  Expect(error.retryable(),
         "typed upstream server failure should remain retryable");
  std::cout << "ok: interaction-upstream-server-failure" << '\n';
}

void TestInteractionUpstreamErrorRejectsMalformedMetadataSafely() {
  const naim::controller::InteractionUpstreamHttpError error(
      403, R"({"error":42,"message":[],"retryable":"no"})");
  Expect(error.status_code() == 403,
         "malformed upstream metadata should not discard the HTTP status");
  Expect(error.code() == "upstream_request_failed",
         "malformed upstream metadata should use the safe fallback code");
  Expect(!error.retryable(),
         "malformed 4xx metadata should remain non-retryable");
  std::cout << "ok: interaction-upstream-malformed-metadata" << '\n';
}

void TestInteractionStreamErrorPreservesSafeDetails() {
  const nlohmann::json details = {
      {"webgateway",
       {{"lookup_attempted", false}, {"reason", "sensitive_egress_data"}}}};
  const naim::controller::InteractionStreamPresenter presenter;
  const auto error_event = presenter.BuildErrorEvent(
      "request-1",
      "webgateway_request_blocked",
      "WebGateway policy blocked this browsing request",
      false,
      "sentinel-analysis",
      details);
  const auto failed_event = presenter.BuildSessionFailedEvent(
      "request-1",
      "session-1",
      "webgateway_request_blocked",
      "WebGateway policy blocked this browsing request",
      false,
      naim::controller::InteractionSessionResult{},
      std::nullopt,
      details);
  Expect(error_event.at("error").at("details") == details,
         "stream error event should preserve safe upstream details");
  Expect(failed_event.at("error").at("details") == details,
         "stream session failure should preserve safe upstream details");
  std::cout << "ok: interaction-stream-typed-error-details" << '\n';
}

naim::controller::PlaneInteractionResolution BuildToolTestResolution() {
  naim::controller::PlaneInteractionResolution resolution;
  resolution.desired_state.plane_name = "tool-plane";
  resolution.desired_state.interaction = naim::InteractionSettings{};
  resolution.status_payload = {
      {"plane_name", "tool-plane"},
      {"served_model_name", "qwen"},
      {"active_model_id", "qwen"},
  };
  resolution.target = naim::controller::ControllerEndpointTarget{
      "http://127.0.0.1:8080", "127.0.0.1", 8080, ""};
  return resolution;
}

nlohmann::json ToolCallResponse() {
  const nlohmann::json tool_call = {
      {"id", "call-1"},
      {"type", "function"},
      {"function",
       {{"name", "weather"}, {"arguments", "{\"city\":\"Kyiv\"}"}}},
  };
  const nlohmann::json message = {
      {"role", "assistant"},
      {"content", nullptr},
      {"tool_calls", nlohmann::json::array({tool_call})},
  };
  const nlohmann::json choice = {
      {"index", 0},
      {"message", message},
      {"finish_reason", "tool_calls"},
  };
  return nlohmann::json{
      {"model", "qwen"},
      {"choices", nlohmann::json::array({choice})},
      {"usage", {{"prompt_tokens", 10}, {"completion_tokens", 5}, {"total_tokens", 15}}},
  };
}

void TestSessionPreservesToolCallResponse() {
  const naim::controller::InteractionUpstreamEventParser parser;
  const naim::controller::InteractionTextPostProcessor text_processor;
  int request_count = 0;
  nlohmann::json upstream_policy;
  const naim::controller::InteractionSessionExecutor executor(
      [&](const auto&, auto, bool, const auto& policy, bool) {
        upstream_policy = naim::controller::InteractionCompletionPolicySupport{}
                              .DescribePolicy(policy);
        return std::string("{}");
      },
      [&](const auto&, const auto&, const auto&, const auto&) {
        ++request_count;
        return naim::controller::InteractionUpstreamResponse{
            200, ToolCallResponse().dump(), {}};
      },
      [&](const auto& payload) {
        return parser.ExtractInteractionUsage(payload);
      },
      [&](const auto& payload) {
        return text_processor.ExtractInteractionText(payload);
      },
      [&](const auto& payload) {
        return parser.ExtractInteractionFinishReason(payload);
      },
      [&](const std::string& input, const std::string& marker, bool* seen) {
        return text_processor.RemoveCompletionMarkers(input, marker, seen);
      },
      [](const auto&, int) { return false; },
      [](const auto&, const auto&) { return false; },
      [](const auto&, const auto&, const auto&, bool, int) {
        return nlohmann::json::object();
      });
  naim::controller::InteractionRequestContext context;
  context.request_id = "req-tool";
  context.payload = nlohmann::json{
      {"messages", nlohmann::json::array({nlohmann::json{
                       {"role", "user"}, {"content", "weather"}}})},
      {"max_tokens", 129},
  };
  const auto result = executor.Execute(BuildToolTestResolution(), context);
  Expect(request_count == 1, "tool call should not start a continuation");
  Expect(result.completion_status == "completed",
         "tool call should complete the session segment");
  Expect(result.stop_reason == "tool_calls",
         "tool call should expose its stop reason");
  Expect(result.final_finish_reason == "tool_calls",
         "tool call should preserve finish_reason");
  Expect(result.assistant_message.at("content").is_null(),
         "tool call content should stay null");
  Expect(result.effective_completion_policy == upstream_policy &&
             upstream_policy.at("max_tokens") == 129,
         "tool call session must retain the actual resolved completion policy");

  const auto response =
      naim::controller::InteractionSessionPresenter{}.BuildResponseSpec(
          BuildToolTestResolution(), context, result);
  Expect(response.status_code == 200,
         "tool call response should return HTTP 200");
  Expect(response.payload.at("session").at("effective_completion_policy") ==
             upstream_policy,
         "JSON response must expose its actual resolved completion policy");
  const auto& choice = response.payload.at("choices").at(0);
  Expect(choice.at("finish_reason").get<std::string>() == "tool_calls",
         "tool call response should preserve finish_reason");
  Expect(
      choice.at("message").at("tool_calls").at(0).at("id").get<std::string>() ==
          "call-1",
      "tool call response should preserve the assistant tool call");
  std::cout << "ok: interaction-session-preserves-tool-call-response" << '\n';
}

void TestStreamSegmentMergesToolCallDeltas(bool streaming) {
  const naim::controller::InteractionUpstreamEventParser parser;
  const naim::controller::InteractionTextPostProcessor text_processor;
  const naim::controller::InteractionStreamSegmentExecutor executor(
      [](const auto&, auto, bool, const auto&, bool) {
        return std::string("{}");
      },
      [](const auto&, const auto&, const auto&, const auto&) {
        naim::controller::InteractionStreamingUpstreamConnection stream;
        stream.initial_body =
            "data: {\"model\":\"qwen\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-1\",\"type\":\"function\",\"function\":{\"name\":\"weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n"
            "data: {\"model\":\"qwen\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Kyiv\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
            "data: {\"model\":\"qwen\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n"
            "data: [DONE]\n\n";
        const std::string wire = stream.initial_body;
        stream.initial_body.clear();
        stream.read_next_chunk = [wire, delivered = false]() mutable {
          if (delivered)
            return std::string{};
          delivered = true;
          std::this_thread::sleep_for(std::chrono::milliseconds(30));
          return wire;
        };
        stream.close = [] {};
        return stream;
      },
      [](const auto&, const auto&, const auto&, const auto&) {
        return naim::controller::InteractionUpstreamResponse{500, "", {}};
      },
      [&](std::string text) {
        return text_processor.SanitizeInteractionText(std::move(text));
      },
      [&](const auto& payload) {
        return parser.ExtractInteractionUsage(payload);
      },
      [&](const auto& payload) {
        return text_processor.ExtractInteractionText(payload);
      },
      [&](const auto& payload) {
        return parser.ExtractInteractionFinishReason(payload);
      });
  naim::controller::InteractionRequestContext context;
  context.payload = nlohmann::json{{"messages", nlohmann::json::array()}};
  naim::controller::ResolvedInteractionPolicy policy;
  int tool_delta_count = 0;
  auto resolution = BuildToolTestResolution();
  resolution.desired_state.interaction->response_streaming_enabled = streaming;
  const auto send_event = InteractionHttpService::MakeDefaultStreamEventSender(
      resolution, [&](const std::string& event_name, const nlohmann::json& payload) {
        if (event_name == "delta" && payload.contains("tool_calls")) {
          ++tool_delta_count;
        }
        return true;
      });
  const auto result = executor.Execute(
      resolution,
      context,
      policy,
      "session-tool",
      "req-tool",
      context.payload,
      0,
      [](const auto&, const auto&) { return true; },
      send_event);
  Expect(tool_delta_count == (streaming ? 2 : 0),
         "plane streaming must govern tool argument fragments");
  Expect(result.summary.finish_reason == "tool_calls", "stream should preserve tool finish reason");
  Expect(result.summary.stream_read_ms >= 25 &&
             result.summary.response_parse_ms < 25,
         "stream reading must not be reported as JSON parsing");
  Expect(result.summary.model_metrics.is_null(),
         "missing engine counters must remain unknown");

  Expect(
      result.summary.total_tokens == 15,
      "stream should preserve terminal usage from an empty-choice chunk");
  Expect(
      result.assistant_message.at("tool_calls").at(0).at("function").at("arguments").get<std::string>() ==
          "{\"city\":\"Kyiv\"}",
      "stream should merge tool-call argument fragments");
  std::cout << "ok: interaction-stream-merges-tool-call-deltas" << '\n';
}

void TestAutoReasoningRaisesAtBudget() {
  // Auto runs one request with the high budget. A reasoning that passes the
  // standard budget (3 deltas here) reports the raise; a shorter one does
  // not.
  for (const bool long_reasoning : {true, false}) {
    const naim::controller::InteractionUpstreamEventParser parser;
    const naim::controller::InteractionTextPostProcessor text_processor;
    std::vector<std::string> modes;
    int closed = 0;
    const naim::controller::InteractionStreamSegmentExecutor executor(
        [&](const auto&, auto payload, bool, const auto&, bool) {
          modes.push_back(payload.value("reasoning_mode", std::string{}));
          return std::string("{}");
        },
        [&](const auto&, const auto&, const auto&, const auto&) {
          naim::controller::InteractionStreamingUpstreamConnection stream;
          std::string wire;
          for (int index = 0; index < (long_reasoning ? 4 : 2); ++index)
            wire += "data: " +
                    nlohmann::json{
                        {"model", "inkling"},
                        {"choices",
                         nlohmann::json::array(
                             {{{"delta", {{"reasoning_content", "Step. "}}}}})}}
                        .dump() +
                    "\n\n";
          wire += "data: " +
                  nlohmann::json{{"model", "inkling"},
                                 {"choices",
                                  nlohmann::json::array(
                                      {{{"delta", {{"content", "right"}}},
                                        {"finish_reason", "stop"}}})}}
                      .dump() +
                  "\n\ndata: [DONE]\n\n";
          stream.read_next_chunk = [wire, delivered = false]() mutable {
            if (delivered)
              return std::string{};
            delivered = true;
            return wire;
          };
          stream.close = [&] { ++closed; };
          return stream;
        },
        [](const auto&, const auto&, const auto&, const auto&) {
          return naim::controller::InteractionUpstreamResponse{500, "", {}};
        },
        [&](std::string text) {
          return text_processor.SanitizeInteractionText(std::move(text));
        },
        [&](const auto& payload) { return parser.ExtractInteractionUsage(payload); },
        [&](const auto& payload) {
          return text_processor.ExtractInteractionText(payload);
        },
        [&](const auto& payload) {
          return parser.ExtractInteractionFinishReason(payload);
        });
    naim::controller::InteractionRequestContext context;
    context.payload = nlohmann::json{{"messages", nlohmann::json::array()},
                                     {"reasoning_mode", "auto"}};
    naim::controller::ResolvedInteractionPolicy policy;
    auto resolution = BuildToolTestResolution();
    resolution.desired_state.interaction->reasoning =
        naim::InteractionSettings::ReasoningBudgets{};
    resolution.desired_state.interaction->reasoning->standard = 3;
    std::string sent;
    int raised_events = 0;
    const auto result = executor.Execute(
        resolution, context, policy, "session-auto", "req-auto", context.payload,
        0,
        [&](const auto&, const auto& delta) {
          sent += delta;
          return true;
        },
        [&](const std::string& event_name, const nlohmann::json& payload) {
          if (event_name == "progress" && payload.value("reasoning_raised", false))
            ++raised_events;
          return true;
        });
    Expect(modes == std::vector<std::string>{"high"} && closed == 1 &&
               sent == "right" && result.cleaned_text == "right",
           "auto must run one request with the high budget");
    Expect(result.summary.reasoning_raised == long_reasoning &&
               raised_events == (long_reasoning ? 1 : 0),
           "auto must report the raise once, only past the standard budget");
  }
  std::cout << "ok: interaction-auto-reasoning-raises-at-budget" << '\n';
}

void TestStreamSessionDoesNotCompareFirstSegmentWithItself() {
  const naim::controller::InteractionStreamSessionExecutor executor(
      [](const auto&, int) { return false; },
      [](const auto&, const auto&) { return true; },
      [](const auto&, const auto&, const auto&, bool, int) {
        return nlohmann::json::object();
      });
  naim::controller::InteractionRequestContext context;
  context.payload = nlohmann::json{
      {"messages", nlohmann::json::array()},
  };
  naim::controller::ResolvedInteractionPolicy policy;
  int segment_count = 0;
  std::vector<std::string> event_names;
  const auto result = executor.Execute(
      "req-stream",
      "session-stream",
      "tool-plane",
      BuildToolTestResolution(),
      context,
      policy,
      [&](const auto&, int) {
        ++segment_count;
        naim::controller::StreamedInteractionSegmentResult segment;
        segment.model = "qwen";
        segment.cleaned_text = "STREAM-OK";
        segment.assistant_message = {
            {"role", "assistant"}, {"content", "STREAM-OK"}};
        segment.summary.text = "STREAM-OK";
        segment.summary.finish_reason = "stop";
        return segment;
      },
      [&](const std::string& event_name, const auto&) {
        event_names.push_back(event_name);
        return true;
      },
      [] { return true; });
  Expect(segment_count == 1, "natural stream completion should use one segment");
  Expect(
      result.stop_reason == "natural_stop",
      "first stream segment must not be classified as a duplicate continuation");
  Expect(result.segments.size() == 1, "first stream segment should be retained");
  Expect(
      std::find(event_names.begin(), event_names.end(), "segment_complete") !=
          event_names.end(),
      "first stream segment should emit segment_complete");
  std::cout << "ok: interaction-stream-first-segment-is-not-duplicate" << '\n';
}

void TestDefaultStreamRetainsFinalAnswer() {
  for (const bool streaming : {false, true}) {
    auto resolution = BuildToolTestResolution();
    resolution.desired_state.interaction->response_streaming_enabled =
        streaming;
    naim::controller::InteractionRequestContext context;
    context.payload = {{"messages", nlohmann::json::array()}};
    naim::controller::ResolvedInteractionPolicy policy;
    policy.policy.max_tokens = 77;
    policy.policy.max_total_completion_tokens = 333;
    policy.policy.max_elapsed_time_ms = 4321;
    policy.policy.max_continuations = 2;
    const naim::controller::InteractionSseFrameBuilder frames;
    std::string wire;
    nlohmann::json terminal;
    const auto send = InteractionHttpService::MakeDefaultStreamEventSender(
        resolution,
        [&](const std::string& event, const nlohmann::json& payload) {
          wire += frames.BuildEventFrame(event, payload);
          if (event == "complete") terminal = payload;
          return true;
        });
    const naim::controller::InteractionStreamSessionExecutor executor(
        [](const auto&, int) { return false; },
        [](const auto&, const auto&) { return true; },
        [](const auto&, const auto&, const auto&, bool, int) {
          return nlohmann::json::object();
        });
    const auto result = executor.Execute(
        "req-final", "session-final", "tool-plane", resolution, context, policy,
        [&](const auto&, int) {
          Expect(send("progress", {{"phase", "model"}}),
                 "runtime stage delivery failed");
          Expect(send("delta", {{"delta", "Final "}}),
                 "suppressed text must not end execution");
          Expect(send("delta", {{"delta", "answer"}}),
                 "suppressed text must not end execution");
          naim::controller::StreamedInteractionSegmentResult segment;
          segment.cleaned_text = "Final answer";
          segment.summary.text = "Final answer";
          segment.summary.finish_reason = "stop";
          segment.assistant_message = {{"role", "assistant"},
                                       {"content", "Final answer"}};
          return segment;
        },
        send,
        [&]() {
          wire += frames.BuildDoneFrame();
          return true;
        });
    Expect(
        result.completion_status == "completed" &&
            terminal.at("message").at("content") == "Final answer",
        "default SSE must deliver the final answer when streaming is disabled");
    const auto described =
        naim::controller::InteractionCompletionPolicySupport{}.DescribePolicy(
            policy);
    Expect(
        result.effective_completion_policy == described &&
            terminal.at("effective_completion_policy") == described &&
            terminal.at("session").at("effective_completion_policy") ==
                described,
        "terminal SSE and its session must retain the actual execution limits");
    Expect((wire.find("event: delta\n") != std::string::npos) == streaming,
           "default SSE text deltas must follow the plane setting");
    Expect(wire.find("event: progress\n") != std::string::npos &&
               wire.find("data: [DONE]") != std::string::npos,
           "runtime stages and stream completion must remain available");
  }
  std::cout << "ok: interaction-default-stream-retains-final-answer" << '\n';
}

void TestReasoningTraceBound() {
  naim::controller::InteractionReasoningTrace trace;
  // A two-byte UTF-8 character crosses the byte limit and is not split.
  trace.Append(std::string(naim::controller::InteractionReasoningTrace::kMaxBytes - 1, 'a'));
  trace.Append("\xC3\xA9 tail");
  nlohmann::json message = {{"role", "assistant"}, {"content", "x"}};
  trace.AttachTo(&message);
  Expect(message.at("reasoning_content").get<std::string>().size() ==
                 naim::controller::InteractionReasoningTrace::kMaxBytes - 1 &&
             message.value("reasoning_content_truncated", false),
         "reasoning trace must stop at its byte limit on a UTF-8 boundary");
  nlohmann::json empty = {{"role", "assistant"}, {"content", "x"}};
  naim::controller::InteractionReasoningTrace{}.AttachTo(&empty);
  Expect(!empty.contains("reasoning_content") &&
             !empty.contains("reasoning_content_truncated"),
         "an empty reasoning trace must not change the message");
  std::cout << "ok: interaction-reasoning-trace-bound" << '\n';
}

// The reasoning text reaches the client only when the plane allows the trace
// and the request asks for it. It never stays in the stored assistant message.
void TestReasoningTraceNeedsPlaneAndRequest() {
  const naim::controller::InteractionUpstreamEventParser parser;
  const naim::controller::InteractionTextPostProcessor text_processor;
  for (const bool plane : {false, true}) {
    for (const bool request : {false, true}) {
      const bool returned = plane && request;
      auto resolution = BuildToolTestResolution();
      resolution.desired_state.interaction->reasoning_trace = plane;
      naim::controller::InteractionRequestContext context;
      context.payload = {{"messages", nlohmann::json::array()}};
      if (request)
        context.payload["include_reasoning"] = true;

      // Non-stream response with the older field name.
      const naim::controller::InteractionSessionExecutor session_executor(
          [](const auto&, auto, bool, const auto&, bool) {
            return std::string("{}");
          },
          [](const auto&, const auto&, const auto&, const auto&) {
            const nlohmann::json body = {
                {"model", "qwen"},
                {"choices",
                 nlohmann::json::array(
                     {{{"index", 0},
                       {"message",
                        {{"role", "assistant"},
                         {"content", "Answer"},
                         {"reasoning_content", "SECRET-STEPS"}}},
                       {"finish_reason", "stop"}}})}};
            return naim::controller::InteractionUpstreamResponse{
                200, body.dump(), {}};
          },
          [&](const auto& payload) { return parser.ExtractInteractionUsage(payload); },
          [&](const auto& payload) {
            return text_processor.ExtractInteractionText(payload);
          },
          [&](const auto& payload) {
            return parser.ExtractInteractionFinishReason(payload);
          },
          [&](const std::string& input, const std::string& marker, bool* seen) {
            return text_processor.RemoveCompletionMarkers(input, marker, seen);
          },
          [](const auto&, int) { return false; },
          [](const auto&, const auto&) { return true; },
          [](const auto&, const auto&, const auto&, bool, int) {
            return nlohmann::json::object();
          });
      const auto session = session_executor.Execute(resolution, context);
      const auto response =
          naim::controller::InteractionSessionPresenter{}.BuildResponseSpec(
              resolution, context, session);
      const auto& message = response.payload.at("choices").at(0).at("message");
      Expect(message.at("content") == "Answer",
             "the visible answer must not change with the reasoning trace");
      Expect(returned ? message.value("reasoning_content", "") == "SECRET-STEPS"
                      : response.payload.dump().find("SECRET") ==
                            std::string::npos,
             "non-stream reasoning must follow the plane and request flags");
      Expect(response.payload.at("session").at("assistant_message").dump().find(
                 "SECRET") == std::string::npos,
             "the session assistant message must not carry reasoning");

      // Stream deltas with the newer field name.
      const naim::controller::InteractionStreamSegmentExecutor segment_executor(
          [](const auto&, auto, bool, const auto&, bool) {
            return std::string("{}");
          },
          [](const auto&, const auto&, const auto&, const auto&) {
            naim::controller::InteractionStreamingUpstreamConnection stream;
            stream.initial_body =
                "data: {\"model\":\"qwen\",\"choices\":[{\"delta\":{\"reasoning\":\"SECRET-\"}}]}\n\n"
                "data: {\"model\":\"qwen\",\"choices\":[{\"delta\":{\"reasoning\":\"STEPS\"}}]}\n\n"
                "data: {\"model\":\"qwen\",\"choices\":[{\"delta\":{\"content\":\"Answer\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n";
            stream.read_next_chunk = [] { return std::string{}; };
            stream.close = [] {};
            return stream;
          },
          [](const auto&, const auto&, const auto&, const auto&) {
            return naim::controller::InteractionUpstreamResponse{500, "", {}};
          },
          [&](std::string text) {
            return text_processor.SanitizeInteractionText(std::move(text));
          },
          [&](const auto& payload) { return parser.ExtractInteractionUsage(payload); },
          [&](const auto& payload) {
            return text_processor.ExtractInteractionText(payload);
          },
          [&](const auto& payload) {
            return parser.ExtractInteractionFinishReason(payload);
          });
      const naim::controller::InteractionStreamSessionExecutor stream_executor(
          [](const auto&, int) { return false; },
          [](const auto&, const auto&) { return true; },
          [](const auto&, const auto&, const auto&, bool, int) {
            return nlohmann::json::object();
          });
      naim::controller::ResolvedInteractionPolicy policy;
      std::string events;
      std::string live_reasoning;
      nlohmann::json terminal;
      const auto send = [&](const std::string& event, const nlohmann::json& payload) {
        if (event == "complete")
          terminal = payload;
        else if (event == "reasoning")
          live_reasoning += payload.at("delta").get<std::string>();
        else
          events += payload.dump();
        return true;
      };
      stream_executor.Execute(
          "req-trace", "session-trace", "tool-plane", resolution, context, policy,
          [&](const auto& payload, int index) {
            return segment_executor.Execute(
                resolution, context, policy, "session-trace", "req-trace",
                payload, index, [](const auto&, const auto&) { return true; },
                send);
          },
          send, [] { return true; });
      Expect(terminal.at("message").at("content") == "Answer",
             "the streamed answer must not change with the reasoning trace");
      Expect(returned ? terminal.at("message").value("reasoning_content", "") ==
                            "SECRET-STEPS"
                      : terminal.dump().find("SECRET") == std::string::npos,
             "stream reasoning must follow the plane and request flags");
      Expect(live_reasoning == (returned ? "SECRET-STEPS" : ""),
             "reasoning events must stream the trace only when it is allowed");
      Expect(events.find("SECRET") == std::string::npos &&
                 terminal.at("session").dump().find("SECRET") == std::string::npos,
             "only reasoning events and the terminal message may carry the "
             "reasoning text");
    }
  }
  std::cout << "ok: interaction-reasoning-trace-needs-plane-and-request" << '\n';
}

// Inkling 2 with a thinking budget: vLLM ends a thinking block at the budget,
// and the model opens a new block. The block tokens give no stream frame, so
// "answer" and "The" are adjacent deltas. The trace must be the exact join of
// all reasoning deltas, also when reads split frames and UTF-8 characters.
void TestReasoningTraceKeepsEveryDelta() {
  const naim::controller::InteractionUpstreamEventParser parser;
  const naim::controller::InteractionTextPostProcessor text_processor;
  const std::vector<std::string> reasoning = {
      "The user asks", " to cancel", " the", " current", " test", " request",
      " first", ",", " then", " answer", "The", " historical", " input", " \"",
      "Ожи", "дай", " отмены", "\" was", " cancel", "led", ".\n\n", "No",
      " tools", " needed", "."};
  const auto frame = [](const nlohmann::json& delta) {
    const nlohmann::json chunk = {
        {"id", "chatcmpl-1"},
        {"object", "chat.completion.chunk"},
        {"model", "OpenUncensored/Inkling-2-Mini-Uncensored"},
        {"choices",
         nlohmann::json::array({{{"index", 0},
                                 {"delta", delta},
                                 {"logprobs", nullptr},
                                 {"finish_reason", nullptr}}})}};
    return "data: " + chunk.dump() + "\n\n";
  };
  std::string sse = frame({{"role", "assistant"}, {"content", ""}});
  std::string expected;
  for (const auto& text : reasoning) {
    sse += frame({{"reasoning", text}});
    expected += text;
  }
  sse += frame({{"content", "6+1 = 7."}});
  sse += "data: " +
         nlohmann::json{{"model", "OpenUncensored/Inkling-2-Mini-Uncensored"},
                        {"choices",
                         nlohmann::json::array(
                             {{{"index", 0},
                               {"delta", nlohmann::json::object()},
                               {"finish_reason", "stop"}}})}}
             .dump() +
         "\n\n";
  sse += "data: [DONE]\n\n";

  for (const bool chunked : {false, true}) {
    for (const std::size_t piece : {std::size_t{1}, std::size_t{7}, std::size_t{4096}}) {
      std::string wire;
      if (chunked) {
        // Transfer chunks do not align with SSE frames.
        for (std::size_t at = 0; at < sse.size(); at += 13) {
          const auto part = sse.substr(at, 13);
          std::ostringstream size;
          size << std::hex << part.size();
          wire += size.str() + "\r\n" + part + "\r\n";
        }
        wire += "0\r\n\r\n";
      } else {
        wire = sse;
      }
      auto resolution = BuildToolTestResolution();
      resolution.desired_state.interaction->reasoning_trace = true;
      naim::controller::InteractionRequestContext context;
      context.payload = {{"messages", nlohmann::json::array()},
                         {"include_reasoning", true}};
      const naim::controller::InteractionStreamSegmentExecutor segment_executor(
          [](const auto&, auto, bool, const auto&, bool) {
            return std::string("{}");
          },
          [&](const auto&, const auto&, const auto&, const auto&) {
            naim::controller::InteractionStreamingUpstreamConnection stream;
            stream.chunked_transfer = chunked;
            auto offset = std::make_shared<std::size_t>(0);
            stream.read_next_chunk = [wire, piece, offset] {
              const auto part = wire.substr(std::min(*offset, wire.size()), piece);
              *offset += part.size();
              return part;
            };
            stream.close = [] {};
            return stream;
          },
          [](const auto&, const auto&, const auto&, const auto&) {
            return naim::controller::InteractionUpstreamResponse{500, "", {}};
          },
          [&](std::string text) {
            return text_processor.SanitizeInteractionText(std::move(text));
          },
          [&](const auto& payload) { return parser.ExtractInteractionUsage(payload); },
          [&](const auto& payload) {
            return text_processor.ExtractInteractionText(payload);
          },
          [&](const auto& payload) {
            return parser.ExtractInteractionFinishReason(payload);
          });
      const naim::controller::InteractionStreamSessionExecutor stream_executor(
          [](const auto&, int) { return false; },
          [](const auto&, const auto&) { return true; },
          [](const auto&, const auto&, const auto&, bool, int) {
            return nlohmann::json::object();
          });
      naim::controller::ResolvedInteractionPolicy policy;
      nlohmann::json terminal;
      const auto send = [&](const std::string& event, const nlohmann::json& payload) {
        if (event == "complete")
          terminal = payload;
        return true;
      };
      stream_executor.Execute(
          "req-splice", "session-splice", "tool-plane", resolution, context, policy,
          [&](const auto& payload, int index) {
            return segment_executor.Execute(
                resolution, context, policy, "session-splice", "req-splice",
                payload, index, [](const auto&, const auto&) { return true; },
                send);
          },
          send, [] { return true; });
      Expect(terminal.at("message").at("content") == "6+1 = 7.",
             "the answer after split reasoning deltas must stay complete");
      Expect(terminal.at("message").value("reasoning_content", "") == expected &&
                 !terminal.at("message").contains("reasoning_content_truncated"),
             "reasoning_content must be the exact join of all reasoning deltas "
             "(chunked=" + std::to_string(chunked) +
                 ", read size=" + std::to_string(piece) + ")");
    }
  }
  std::cout << "ok: interaction-reasoning-trace-keeps-every-delta" << '\n';
}

void TestHostdStreamArrivesBeforeCompletion(bool sequence_gap = false) {
  const auto root = std::filesystem::temp_directory_path() /
                    ("naim-stream-" + naim::RandomTokenBase64(8));
  std::filesystem::create_directories(root);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  } cleanup{root};
  const auto db = (root / "state.sqlite").string();
  {
    naim::ControllerStore store(db);
    store.Initialize();
  }
  const naim::controller::ControllerRuntimeSupportService runtime;
  const naim::controller::DesiredStatePolicyService policy;
  const naim::controller::InteractionRuntimeSupportService interaction;
  const InteractionHttpSupport support(runtime, policy, interaction,
                                       naim::test::kDefaultSettings.control);
  auto resolution = BuildToolTestResolution();
  resolution.db_path = db;
  resolution.target->route_via_hostd_proxy = true;
  resolution.target->node_name = "test-node";
  resolution.target->host = "127.0.0.1";
  std::atomic_bool opened{false};
  std::exception_ptr error;
  std::jthread host([&] {
    try {
      naim::ControllerStore store(db);
      store.Initialize();
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      std::optional<naim::HostAssignment> assignment;
      while (!assignment && std::chrono::steady_clock::now() < deadline) {
        assignment = store.ClaimNextHostAssignment("test-node");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      Expect(assignment.has_value(), "stream assignment should be queued");
      const auto request =
          nlohmann::json::parse(assignment->desired_state_json);
      Expect(request.at("stream") == true, "proxy must request streaming");
      auto encode = [](const std::string& text) {
        return naim::EncodeBytesBase64(
            std::vector<unsigned char>(text.begin(), text.end()));
      };
      auto chunks = nlohmann::json::array(
          {{{"seq", 1},
            {"bytes",
             encode(
                 "HTTP/1.1 200 OK\r\nContent-Type: "
                 "text/event-stream\r\n\r\nevent: progress\ndata: {}\n\n")}}});
      auto publish = [&](bool done) {
        store.UpdateHostAssignmentProgress(
            assignment->id, nlohmann::json{{"stream",
                                            {{"version", 1},
                                             {"chunks", chunks},
                                             {"last_sequence", chunks.size()},
                                             {"complete", done}}}}
                                .dump());
      };
      publish(false);
      while (!opened && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      Expect(
          opened,
          "controller must receive headers and first frame before completion");
      chunks.push_back({{"seq", sequence_gap ? 3 : 2},
                        {"bytes", encode("data: [DONE]\n\n")}});
      publish(true);
      store.TransitionClaimedHostAssignment(
          assignment->id, naim::HostAssignmentStatus::Applied);
    } catch (...) {
      error = std::current_exception();
    }
  });
  auto stream = support.OpenRuntimeStream(resolution, *resolution.target,
                                          "request-test", "{}");
  Expect(stream.initial_body.find("event: progress") != std::string::npos,
         "first progress frame should arrive early");
  opened = true;
  if (sequence_gap) {
    bool rejected = false;
    try {
      (void)stream.read_next_chunk();
    } catch (const std::exception&) {
      rejected = true;
    }
    Expect(rejected,
           "sequence gap must fail instead of silently truncating the stream");
  } else {
    Expect(stream.read_next_chunk() == "data: [DONE]\n\n",
           "stream cursor must not duplicate prior bytes");
    Expect(stream.read_next_chunk().empty(),
           "completed stream should return EOF");
  }
  host.join();
  stream.close();
  if (error) std::rethrow_exception(error);
  naim::ControllerStore store(db);
  const auto assignments =
      store.LoadHostAssignments("test-node", std::nullopt, std::nullopt);
  Expect(nlohmann::json::parse(assignments.back().progress_json)
             .value("compacted", false),
         "completed stream payload must be released");
  std::cout << "ok: hostd-stream-early-progress-and-compaction\n";
}

void TestEngineMetrics() {
  using namespace naim::controller;
  using Json = nlohmann::json;
  const auto metrics = ReadInteractionModelMetrics(
      {{"timings",
        {{"prompt_ms", 120.5}, {"predicted_ms", 40}, {"prompt_n", 20}}},
       {"usage", {{"prompt_tokens", 100}}}});
  Expect(metrics.at("prompt_eval_ms") == 120.5 &&
             metrics.at("generation_ms") == 40 &&
             metrics.at("processed_prompt_tokens") == 20 &&
             metrics.at("cached_prompt_tokens") == 80 &&
             metrics.at("queue_wait_ms").is_null(),
         "known engine counters must retain their units and missing values");
  Expect(ReadInteractionModelMetrics(
             {{"timings",
               {{"prompt_ms", true},
                {"predicted_ms", -1},
                {"prompt_n", 1.5},
                {"queue_ms", "private"},
                {"cache_n", std::numeric_limits<std::uint64_t>::max()}}}})
             .is_null(),
         "invalid engine counters must be rejected");
  Expect(ReadInteractionModelMetrics(Json::array()).is_null(),
         "non-object responses must have unknown counters");
  const auto cached = ReadInteractionModelMetrics(
      {{"usage",
        {{"prompt_tokens", 100},
         {"prompt_tokens_details", {{"cached_tokens", 75}}}}}});
  Expect(cached.at("processed_prompt_tokens") == 25 &&
             cached.at("cached_prompt_tokens") == 75,
         "explicit cache usage must retain its token split");
  const auto partial = SumInteractionModelMetrics({metrics, cached});
  Expect(partial.at("processed_prompt_tokens") == 45 &&
             partial.at("cached_prompt_tokens") == 155 &&
             partial.at("prompt_eval_ms").is_null(),
         "aggregation must not treat an unknown engine measurement as zero");
  Expect(SumInteractionModelMetrics({metrics, nullptr}).is_null(),
         "an unknown segment must not produce a partial total");
}

void TestManagedInferenceRuntimeReady() {
  const naim::controller::ManagedInferencePolicy policy;
  using Resolution = naim::controller::PlaneInteractionResolution;
  Resolution ready;
  ready.desired_state.protected_plane = true;
  ready.desired_state.inference.runtime_engine = "llama.cpp";
  ready.desired_state.inference.enable_prefix_caching = false;
  ready.desired_state.inference.max_num_seqs = 1;
  ready.status_payload = {{"ready", true}, {"replica_groups_expected", 1}};
  ready.target = naim::controller::ControllerEndpointTarget{};
  Expect(policy.IsRuntimeReady(ready),
         "an isolated llama.cpp plane must accept managed inference");
  auto scoped = ready;
  scoped.desired_state.inference.enable_prefix_caching = true;
  scoped.status_payload["user_kv_isolation"] = true;
  Expect(policy.IsRuntimeReady(scoped), "accept verified per-user llama.cpp KV");
  scoped.desired_state.inference.runtime_engine = "vllm";
  Expect(!policy.IsRuntimeReady(scoped), "reject unverified vLLM cache sharing");
  auto vllm = ready;
  vllm.desired_state.inference.runtime_engine = "vllm";
  Expect(policy.IsRuntimeReady(vllm),
         "an isolated vLLM plane must accept managed inference");
  for (auto parallel : {ready, vllm}) {
    parallel.desired_state.inference.max_num_seqs = 3;
    Expect(policy.IsRuntimeReady(parallel),
           "an isolated plane with parallel sequences must accept managed "
           "inference");
  }

  const std::vector<std::pair<std::string, void (*)(Resolution &)>> refused = {
      {"prompt cache",
       [](Resolution &value) {
         value.desired_state.inference.enable_prefix_caching = true;
       }},
      {"parallel sequences with a prompt cache",
       [](Resolution &value) {
         value.desired_state.inference.max_num_seqs = 3;
         value.desired_state.inference.enable_prefix_caching = true;
       }},
      {"no sequence",
       [](Resolution &value) {
         value.desired_state.inference.max_num_seqs = 0;
       }},
      {"two replicas",
       [](Resolution &value) {
         value.status_payload["replica_groups_expected"] = 2;
       }},
      {"unprotected plane",
       [](Resolution &value) { value.desired_state.protected_plane = false; }},
      {"not ready",
       [](Resolution &value) { value.status_payload["ready"] = false; }},
      {"hostd proxy",
       [](Resolution &value) { value.target->route_via_hostd_proxy = true; }},
      {"no target", [](Resolution &value) { value.target.reset(); }},
      {"other engine",
       [](Resolution &value) {
         value.desired_state.inference.runtime_engine = "sglang";
       }},
  };
  for (const auto &[name, change] : refused) {
    auto value = ready;
    change(value);
    Expect(!policy.IsRuntimeReady(value),
           "managed inference must refuse a plane with " + name);
  }
  std::cout << "ok: managed-inference-runtime-ready" << '\n';
}

}  // namespace

int interaction_http_support_tests() {
  TestInteractionUsesLiveHostTelemetry();
  TestEngineMetrics();
  TestManagedInferenceRuntimeReady();
#if !defined(_WIN32)
  TestPrivateRuntimeReadinessCredential();
  TestProvidedHttpFailureBeforeAcknowledgement();
  TestProvidedHttpFailureBeforeAcknowledgement(401, 502);
#endif
  TestKnowledgeContextBudget();
  TestHostdStreamArrivesBeforeCompletion();
  TestHostdStreamArrivesBeforeCompletion(true);
  TestInteractionSupportMatchesRuntimeOnlyPlaneObservation();
  TestInteractionUpstreamErrorPreservesTypedPolicyDenial();
  TestInteractionUpstreamErrorNormalizesServerFailure();
  TestInteractionUpstreamErrorRejectsMalformedMetadataSafely();
  TestInteractionStreamErrorPreservesSafeDetails();
  TestSessionPreservesToolCallResponse();
  TestStreamSegmentMergesToolCallDeltas(false);
  TestStreamSegmentMergesToolCallDeltas(true);
  TestDefaultStreamRetainsFinalAnswer();
  TestStreamSessionDoesNotCompareFirstSegmentWithItself();
  TestAutoReasoningRaisesAtBudget();
  TestReasoningTraceBound();
  TestReasoningTraceNeedsPlaneAndRequest();
  TestReasoningTraceKeepsEveryDelta();
  return 0;
}
