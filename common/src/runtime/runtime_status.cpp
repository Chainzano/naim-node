#include "naim/runtime/runtime_status.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <system_error>

#include <nlohmann/json.hpp>

namespace naim {

namespace {

using nlohmann::json;

json ToJson(const OfficeInboxItem& item) {
  auto arguments = json::parse(item.arguments_json, nullptr, false);
  if (!arguments.is_object()) {
    arguments = json::object();
  }
  return json{{"kind", item.kind},       {"id", item.id},
              {"approval_kind", item.approval_kind},
              {"tool", item.tool},       {"risk", item.risk},
              {"arguments", arguments},  {"text", item.text},
              {"goal_id", item.goal_id}, {"goal", item.goal},
              {"created_at", item.created_at}};
}

OfficeInboxItem OfficeInboxItemFromJson(const json& value) {
  OfficeInboxItem item;
  item.kind = value.value("kind", std::string{});
  item.id = value.value("id", std::string{});
  item.approval_kind = value.value("approval_kind", std::string{});
  item.tool = value.value("tool", std::string{});
  item.risk = value.value("risk", std::string{});
  if (value.contains("arguments") && value.at("arguments").is_object()) {
    item.arguments_json = value.at("arguments").dump();
  }
  item.text = value.value("text", std::string{});
  item.goal_id = value.value("goal_id", std::string{});
  item.goal = value.value("goal", std::string{});
  item.created_at = value.value("created_at", std::int64_t{0});
  return item;
}

json ToJson(const OfficeRuntimeSummary& office) {
  json inbox = json::array();
  for (const auto& item : office.inbox) {
    inbox.push_back(ToJson(item));
  }
  return json{
      {"agents", office.agents},
      {"working", office.working},
      {"waiting", office.waiting},
      {"idle", office.idle},
      {"stopped", office.stopped},
      {"pending_approvals", office.pending_approvals},
      {"open_questions", office.open_questions},
      {"active_goals", office.active_goals},
      {"inbox", inbox},
  };
}

json ToJson(const std::optional<OfficeRuntimeSummary>& office) {
  return office.has_value() ? ToJson(*office) : json(nullptr);
}

// The `office` object of a runtime status, or nullopt for other instances.
std::optional<OfficeRuntimeSummary> OfficeRuntimeSummaryFromJson(const json& value) {
  if (!value.contains("office") || !value.at("office").is_object()) {
    return std::nullopt;
  }
  const auto& office = value.at("office");
  OfficeRuntimeSummary summary;
  summary.agents = office.value("agents", 0);
  summary.working = office.value("working", 0);
  summary.waiting = office.value("waiting", 0);
  summary.idle = office.value("idle", 0);
  summary.stopped = office.value("stopped", 0);
  summary.pending_approvals = office.value("pending_approvals", 0);
  summary.open_questions = office.value("open_questions", 0);
  summary.active_goals = office.value("active_goals", 0);
  if (office.contains("inbox") && office.at("inbox").is_array()) {
    for (const auto& item : office.at("inbox")) {
      if (item.is_object() && summary.inbox.size() < static_cast<std::size_t>(kOfficeInboxLimit)) {
        summary.inbox.push_back(OfficeInboxItemFromJson(item));
      }
    }
  }
  return summary;
}

json ToJson(const RuntimeProcessStatus& status) {
  json result{
      {"instance_name", status.instance_name},
      {"instance_role", status.instance_role},
      {"node_name", status.node_name},
      {"model_path", status.model_path},
      {"gpu_device", status.gpu_device},
      {"runtime_phase", status.runtime_phase},
      {"started_at", status.started_at},
      {"last_activity_at", status.last_activity_at},
      {"runtime_pid", status.runtime_pid},
      {"engine_pid", status.engine_pid},
      {"ready", status.ready},
      {"plane_name", status.plane_name},
      {"status_reason", status.status_reason},
      {"failure_detail", status.failure_detail},
      {"office", ToJson(status.office)},
  };
  if (status.replica_health) {
    const auto& health = *status.replica_health;
    result["replica_health"] = {
        {"expected", health.expected},
        {"ready", health.ready},
        {"degraded", health.degraded},
        {"active_model_ready", health.active_model_ready},
        {"gateway_ready", health.gateway_ready},
        {"inference_ready", health.inference_ready},
        {"launch_ready", health.launch_ready},
        {"observed_at_unix_ms", health.observed_at_unix_ms},
    };
  }
  return result;
}

RuntimeProcessStatus RuntimeProcessStatusFromJson(const json& value) {
  RuntimeProcessStatus status;
  status.instance_name = value.value("instance_name", std::string{});
  status.instance_role = value.value("instance_role", std::string{});
  status.node_name = value.value("node_name", std::string{});
  status.model_path = value.value("model_path", std::string{});
  status.gpu_device = value.value("gpu_device", std::string{});
  status.runtime_phase = value.value("runtime_phase", std::string{});
  status.started_at = value.value("started_at", std::string{});
  status.last_activity_at = value.value("last_activity_at", std::string{});
  status.runtime_pid = value.value("runtime_pid", 0);
  status.engine_pid = value.value("engine_pid", 0);
  status.ready = value.value("ready", false);
  status.plane_name = value.value("plane_name", std::string{});
  status.status_reason = value.value("status_reason", std::string{});
  status.failure_detail = value.value("failure_detail", std::string{});
  status.office = OfficeRuntimeSummaryFromJson(value);
  if (const auto health = value.find("replica_health");
      health != value.end() && health->is_object()) {
    status.replica_health = ReplicaHealthStatus{
        .expected = health->value("expected", 0),
        .ready = health->value("ready", 0),
        .degraded = health->value("degraded", 0),
        .active_model_ready = health->value("active_model_ready", false),
        .gateway_ready = health->value("gateway_ready", false),
        .inference_ready = health->value("inference_ready", false),
        .launch_ready = health->value("launch_ready", false),
        .observed_at_unix_ms = health->value("observed_at_unix_ms", std::int64_t{0}),
    };
  }
  return status;
}

json ToJson(const GpuProcessTelemetry& process) {
  return json{
      {"pid", process.pid},
      {"used_vram_mb", process.used_vram_mb},
      {"instance_name", process.instance_name},
  };
}

GpuProcessTelemetry GpuProcessTelemetryFromJson(const json& value) {
  GpuProcessTelemetry process;
  process.pid = value.value("pid", 0);
  process.used_vram_mb = value.value("used_vram_mb", 0);
  process.instance_name = value.value("instance_name", std::string{"unknown"});
  return process;
}

json ToJson(const GpuDeviceTelemetry& device) {
  json processes = json::array();
  for (const auto& process : device.processes) {
    processes.push_back(ToJson(process));
  }
  return json{
      {"gpu_device", device.gpu_device},
      {"total_vram_mb", device.total_vram_mb},
      {"used_vram_mb", device.used_vram_mb},
      {"free_vram_mb", device.free_vram_mb},
      {"gpu_utilization_pct", device.gpu_utilization_pct},
      {"temperature_c", device.temperature_c},
      {"temperature_available", device.temperature_available},
      {"processes", std::move(processes)},
  };
}

GpuDeviceTelemetry GpuDeviceTelemetryFromJson(const json& value) {
  GpuDeviceTelemetry device;
  device.gpu_device = value.value("gpu_device", std::string{});
  device.total_vram_mb = value.value("total_vram_mb", 0);
  device.used_vram_mb = value.value("used_vram_mb", 0);
  device.free_vram_mb = value.value("free_vram_mb", 0);
  device.gpu_utilization_pct = value.value("gpu_utilization_pct", 0);
  device.temperature_c = value.value("temperature_c", 0);
  device.temperature_available = value.value("temperature_available", false);
  for (const auto& process : value.value("processes", json::array())) {
    if (process.is_object()) {
      device.processes.push_back(GpuProcessTelemetryFromJson(process));
    }
  }
  return device;
}

json ToJson(const GpuTelemetrySnapshot& snapshot) {
  json devices = json::array();
  for (const auto& device : snapshot.devices) {
    devices.push_back(ToJson(device));
  }
  return json{
      {"contract_version", snapshot.contract_version},
      {"degraded", snapshot.degraded},
      {"source", snapshot.source},
      {"backend", snapshot.backend},
      {"collected_at", snapshot.collected_at},
      {"devices", std::move(devices)},
  };
}

GpuTelemetrySnapshot GpuTelemetrySnapshotFromJson(const json& value) {
  GpuTelemetrySnapshot snapshot;
  snapshot.contract_version = value.value("contract_version", 1);
  snapshot.degraded = value.value("degraded", false);
  snapshot.source = value.value("source", std::string{});
  snapshot.backend = value.value("backend", std::string{});
  snapshot.collected_at = value.value("collected_at", std::string{});
  for (const auto& device : value.value("devices", json::array())) {
    if (device.is_object()) {
      snapshot.devices.push_back(GpuDeviceTelemetryFromJson(device));
    }
  }
  return snapshot;
}

json ToJson(const DiskTelemetryRecord& record) {
  return json{
      {"disk_name", record.disk_name},
      {"plane_name", record.plane_name},
      {"node_name", record.node_name},
      {"mount_point", record.mount_point},
      {"mount_source", record.mount_source},
      {"filesystem_type", record.filesystem_type},
      {"runtime_state", record.runtime_state},
      {"health", record.health},
      {"status_message", record.status_message},
      {"total_bytes", record.total_bytes},
      {"used_bytes", record.used_bytes},
      {"free_bytes", record.free_bytes},
      {"read_ios", record.read_ios},
      {"write_ios", record.write_ios},
      {"read_bytes", record.read_bytes},
      {"write_bytes", record.write_bytes},
      {"io_time_ms", record.io_time_ms},
      {"weighted_io_time_ms", record.weighted_io_time_ms},
      {"io_error_count", record.io_error_count},
      {"io_in_progress", record.io_in_progress},
      {"warning_count", record.warning_count},
      {"fault_count", record.fault_count},
      {"read_only", record.read_only},
      {"mounted", record.mounted},
      {"perf_counters_available", record.perf_counters_available},
      {"io_error_counters_available", record.io_error_counters_available},
      {"fault_reasons", record.fault_reasons},
  };
}

DiskTelemetryRecord DiskTelemetryRecordFromJson(const json& value) {
  DiskTelemetryRecord record;
  record.disk_name = value.value("disk_name", std::string{});
  record.plane_name = value.value("plane_name", std::string{});
  record.node_name = value.value("node_name", std::string{});
  record.mount_point = value.value("mount_point", std::string{});
  record.mount_source = value.value("mount_source", std::string{});
  record.filesystem_type = value.value("filesystem_type", std::string{});
  record.runtime_state = value.value("runtime_state", std::string{});
  record.health = value.value("health", std::string{});
  record.status_message = value.value("status_message", std::string{});
  record.total_bytes = value.value("total_bytes", static_cast<std::uint64_t>(0));
  record.used_bytes = value.value("used_bytes", static_cast<std::uint64_t>(0));
  record.free_bytes = value.value("free_bytes", static_cast<std::uint64_t>(0));
  record.read_ios = value.value("read_ios", static_cast<std::uint64_t>(0));
  record.write_ios = value.value("write_ios", static_cast<std::uint64_t>(0));
  record.read_bytes = value.value("read_bytes", static_cast<std::uint64_t>(0));
  record.write_bytes = value.value("write_bytes", static_cast<std::uint64_t>(0));
  record.io_time_ms = value.value("io_time_ms", static_cast<std::uint64_t>(0));
  record.weighted_io_time_ms =
      value.value("weighted_io_time_ms", static_cast<std::uint64_t>(0));
  record.io_error_count = value.value("io_error_count", static_cast<std::uint64_t>(0));
  record.io_in_progress = value.value("io_in_progress", 0);
  record.warning_count = value.value("warning_count", 0);
  record.fault_count = value.value("fault_count", 0);
  record.read_only = value.value("read_only", false);
  record.mounted = value.value("mounted", false);
  record.perf_counters_available = value.value("perf_counters_available", false);
  record.io_error_counters_available = value.value("io_error_counters_available", false);
  for (const auto& item : value.value("fault_reasons", json::array())) {
    if (item.is_string()) {
      record.fault_reasons.push_back(item.get<std::string>());
    }
  }
  return record;
}

json ToJson(const DiskTelemetrySnapshot& snapshot) {
  json items = json::array();
  for (const auto& item : snapshot.items) {
    items.push_back(ToJson(item));
  }
  return json{
      {"contract_version", snapshot.contract_version},
      {"degraded", snapshot.degraded},
      {"source", snapshot.source},
      {"collected_at", snapshot.collected_at},
      {"items", std::move(items)},
  };
}

DiskTelemetrySnapshot DiskTelemetrySnapshotFromJson(const json& value) {
  DiskTelemetrySnapshot snapshot;
  snapshot.contract_version = value.value("contract_version", 1);
  snapshot.degraded = value.value("degraded", false);
  snapshot.source = value.value("source", std::string{});
  snapshot.collected_at = value.value("collected_at", std::string{});
  for (const auto& item : value.value("items", json::array())) {
    if (item.is_object()) {
      snapshot.items.push_back(DiskTelemetryRecordFromJson(item));
    }
  }
  return snapshot;
}

json ToJson(const NetworkInterfaceTelemetry& interface) {
  json addresses = json::array();
  for (const auto& address : interface.addresses) {
    addresses.push_back(address);
  }
  return json{
      {"interface_name", interface.interface_name},
      {"oper_state", interface.oper_state},
      {"link_state", interface.link_state},
      {"addresses", std::move(addresses)},
      {"rx_bytes", interface.rx_bytes},
      {"tx_bytes", interface.tx_bytes},
      {"loopback", interface.loopback},
  };
}

NetworkInterfaceTelemetry NetworkInterfaceTelemetryFromJson(const json& value) {
  NetworkInterfaceTelemetry interface;
  interface.interface_name = value.value("interface_name", std::string{});
  interface.oper_state = value.value("oper_state", std::string{});
  interface.link_state = value.value("link_state", std::string{});
  for (const auto& address : value.value("addresses", json::array())) {
    if (address.is_string()) {
      interface.addresses.push_back(address.get<std::string>());
    }
  }
  interface.rx_bytes = value.value("rx_bytes", static_cast<std::uint64_t>(0));
  interface.tx_bytes = value.value("tx_bytes", static_cast<std::uint64_t>(0));
  interface.loopback = value.value("loopback", false);
  return interface;
}

json ToJson(const PeerDiscoveryTelemetry& peer) {
  return json{
      {"peer_node_name", peer.peer_node_name},
      {"peer_endpoint", peer.peer_endpoint},
      {"cluster_id", peer.cluster_id},
      {"controller_url", peer.controller_url},
      {"controller_fingerprint", peer.controller_fingerprint},
      {"local_interface", peer.local_interface},
      {"remote_address", peer.remote_address},
      {"seen_udp", peer.seen_udp},
      {"tcp_reachable", peer.tcp_reachable},
      {"rtt_ms", peer.rtt_ms},
      {"last_seen_at", peer.last_seen_at},
      {"last_probe_at", peer.last_probe_at},
  };
}

PeerDiscoveryTelemetry PeerDiscoveryTelemetryFromJson(const json& value) {
  PeerDiscoveryTelemetry peer;
  peer.peer_node_name = value.value("peer_node_name", std::string{});
  peer.peer_endpoint = value.value("peer_endpoint", std::string{});
  peer.cluster_id = value.value("cluster_id", std::string{});
  peer.controller_url = value.value("controller_url", std::string{});
  peer.controller_fingerprint = value.value("controller_fingerprint", std::string{});
  peer.local_interface = value.value("local_interface", std::string{});
  peer.remote_address = value.value("remote_address", std::string{});
  peer.seen_udp = value.value("seen_udp", false);
  peer.tcp_reachable = value.value("tcp_reachable", false);
  peer.rtt_ms = value.value("rtt_ms", 0);
  peer.last_seen_at = value.value("last_seen_at", std::string{});
  peer.last_probe_at = value.value("last_probe_at", std::string{});
  return peer;
}

json ToJson(const NetworkTelemetrySnapshot& snapshot) {
  json interfaces = json::array();
  for (const auto& interface : snapshot.interfaces) {
    interfaces.push_back(ToJson(interface));
  }
  json peers = json::array();
  for (const auto& peer : snapshot.peer_discovery) {
    peers.push_back(ToJson(peer));
  }
  return json{
      {"contract_version", snapshot.contract_version},
      {"degraded", snapshot.degraded},
      {"source", snapshot.source},
      {"collected_at", snapshot.collected_at},
      {"interfaces", std::move(interfaces)},
      {"peer_discovery", std::move(peers)},
  };
}

NetworkTelemetrySnapshot NetworkTelemetrySnapshotFromJson(const json& value) {
  NetworkTelemetrySnapshot snapshot;
  snapshot.contract_version = value.value("contract_version", 1);
  snapshot.degraded = value.value("degraded", false);
  snapshot.source = value.value("source", std::string{});
  snapshot.collected_at = value.value("collected_at", std::string{});
  for (const auto& interface : value.value("interfaces", json::array())) {
    if (interface.is_object()) {
      snapshot.interfaces.push_back(NetworkInterfaceTelemetryFromJson(interface));
    }
  }
  for (const auto& peer : value.value("peer_discovery", json::array())) {
    if (peer.is_object()) {
      snapshot.peer_discovery.push_back(PeerDiscoveryTelemetryFromJson(peer));
    }
  }
  return snapshot;
}

json ToJson(const CpuTelemetrySnapshot& snapshot) {
  return json{
      {"contract_version", snapshot.contract_version},
      {"degraded", snapshot.degraded},
      {"source", snapshot.source},
      {"collected_at", snapshot.collected_at},
      {"core_count", snapshot.core_count},
      {"utilization_pct", snapshot.utilization_pct},
      {"loadavg_1m", snapshot.loadavg_1m},
      {"loadavg_5m", snapshot.loadavg_5m},
      {"loadavg_15m", snapshot.loadavg_15m},
      {"temperature_c", snapshot.temperature_c},
      {"max_temperature_c", snapshot.max_temperature_c},
      {"temperature_available", snapshot.temperature_available},
      {"total_memory_bytes", snapshot.total_memory_bytes},
      {"available_memory_bytes", snapshot.available_memory_bytes},
      {"used_memory_bytes", snapshot.used_memory_bytes},
  };
}

CpuTelemetrySnapshot CpuTelemetrySnapshotFromJson(const json& value) {
  CpuTelemetrySnapshot snapshot;
  snapshot.contract_version = value.value("contract_version", 1);
  snapshot.degraded = value.value("degraded", false);
  snapshot.source = value.value("source", std::string{});
  snapshot.collected_at = value.value("collected_at", std::string{});
  snapshot.core_count = value.value("core_count", 0);
  snapshot.utilization_pct = value.value("utilization_pct", 0.0);
  snapshot.loadavg_1m = value.value("loadavg_1m", 0.0);
  snapshot.loadavg_5m = value.value("loadavg_5m", 0.0);
  snapshot.loadavg_15m = value.value("loadavg_15m", 0.0);
  snapshot.temperature_c = value.value("temperature_c", 0.0);
  snapshot.max_temperature_c = value.value("max_temperature_c", 0.0);
  snapshot.temperature_available = value.value("temperature_available", false);
  snapshot.total_memory_bytes =
      value.value("total_memory_bytes", static_cast<std::uint64_t>(0));
  snapshot.available_memory_bytes =
      value.value("available_memory_bytes", static_cast<std::uint64_t>(0));
  snapshot.used_memory_bytes =
      value.value("used_memory_bytes", static_cast<std::uint64_t>(0));
  return snapshot;
}

json ToJson(const HostTelemetryFrame& frame) {
  json instance_runtime = json::array();
  for (const auto& status : frame.instance_runtime) {
    instance_runtime.push_back(ToJson(status));
  }
  return json{
      {"contract_version", frame.contract_version},
      {"schema_version", frame.schema_version},
      {"channel", frame.channel},
      {"source", frame.source},
      {"node_name", frame.node_name},
      {"node_id", frame.node_id.empty() ? frame.node_name : frame.node_id},
      {"plane_name", frame.plane_name},
      {"plane_id", frame.plane_id.empty() ? frame.plane_name : frame.plane_id},
      {"sampled_at", frame.sampled_at},
      {"collected_at", frame.collected_at},
      {"expires_at", frame.expires_at},
      {"sequence", frame.sequence},
      {"monotonic_ms", frame.monotonic_ms},
      {"monotonic_timestamp_ms",
       frame.monotonic_timestamp_ms > 0 ? frame.monotonic_timestamp_ms : frame.monotonic_ms},
      {"interval_ms", frame.interval_ms},
      {"ttl_ms", frame.ttl_ms},
      {"lane", frame.lane},
      {"degraded_reason", frame.degraded_reason},
      {"collector_duration_ms", frame.collector_duration_ms},
      {"publish_duration_ms", frame.publish_duration_ms},
      {"publisher_queue_delay_ms", frame.publisher_queue_delay_ms},
      {"telemetry_bus_depth", frame.telemetry_bus_depth},
      {"telemetry_dropped_frames", frame.telemetry_dropped_frames},
      {"publish_error_count", frame.publish_error_count},
      {"adaptive_interval_ms", frame.adaptive_interval_ms},
      {"adaptive_reason", frame.adaptive_reason},
      {"last_publish_error", frame.last_publish_error},
      {"plane_instance_count", frame.plane_instance_count},
      {"plane_ready_instance_count", frame.plane_ready_instance_count},
      {"plane_not_ready_instance_count", frame.plane_not_ready_instance_count},
      {"plane_runtime_health", frame.plane_runtime_health},
      {"instance_runtime", std::move(instance_runtime)},
      {"gpu", ToJson(frame.gpu)},
      {"network", ToJson(frame.network)},
      {"cpu", ToJson(frame.cpu)},
      {"disk", ToJson(frame.disk)},
  };
}

HostTelemetryFrame HostTelemetryFrameFromJson(const json& value) {
  HostTelemetryFrame frame;
  frame.contract_version = value.value("contract_version", 1);
  frame.schema_version = value.value("schema_version", std::string{"host.telemetry.v2"});
  frame.channel = value.value("channel", std::string{"host.telemetry.v1"});
  frame.source = value.value("source", std::string{"hostd"});
  frame.node_name = value.value("node_name", std::string{});
  frame.node_id = value.value("node_id", frame.node_name);
  frame.plane_name = value.value("plane_name", std::string{});
  frame.plane_id = value.value("plane_id", frame.plane_name);
  frame.sampled_at = value.value("sampled_at", std::string{});
  frame.collected_at = value.value("collected_at", frame.sampled_at);
  frame.expires_at = value.value("expires_at", std::string{});
  if (value.contains("sequence") && value.at("sequence").is_number_unsigned()) {
    frame.sequence = value.at("sequence").get<std::uint64_t>();
  } else if (value.contains("sequence") && value.at("sequence").is_number_integer()) {
    const auto raw = value.at("sequence").get<std::int64_t>();
    if (raw > 0) {
      frame.sequence = static_cast<std::uint64_t>(raw);
    }
  }
  if (value.contains("monotonic_ms") && value.at("monotonic_ms").is_number_unsigned()) {
    frame.monotonic_ms = value.at("monotonic_ms").get<std::uint64_t>();
  } else if (
      value.contains("monotonic_ms") && value.at("monotonic_ms").is_number_integer()) {
    const auto raw = value.at("monotonic_ms").get<std::int64_t>();
    if (raw > 0) {
      frame.monotonic_ms = static_cast<std::uint64_t>(raw);
    }
  }
  if (value.contains("monotonic_timestamp_ms") &&
      value.at("monotonic_timestamp_ms").is_number_unsigned()) {
    frame.monotonic_timestamp_ms =
        value.at("monotonic_timestamp_ms").get<std::uint64_t>();
  } else if (
      value.contains("monotonic_timestamp_ms") &&
      value.at("monotonic_timestamp_ms").is_number_integer()) {
    const auto raw = value.at("monotonic_timestamp_ms").get<std::int64_t>();
    if (raw > 0) {
      frame.monotonic_timestamp_ms = static_cast<std::uint64_t>(raw);
    }
  }
  if (frame.monotonic_timestamp_ms == 0) {
    frame.monotonic_timestamp_ms = frame.monotonic_ms;
  }
  frame.interval_ms = value.value("interval_ms", 2000);
  frame.ttl_ms = value.value("ttl_ms", 10000);
  frame.lane = value.value("lane", std::string{"fast"});
  frame.degraded_reason = value.value("degraded_reason", std::string{});
  frame.collector_duration_ms =
      value.value("collector_duration_ms", static_cast<std::uint64_t>(0));
  frame.publish_duration_ms =
      value.value("publish_duration_ms", static_cast<std::uint64_t>(0));
  frame.publisher_queue_delay_ms =
      value.value("publisher_queue_delay_ms", static_cast<std::uint64_t>(0));
  frame.telemetry_bus_depth =
      value.value("telemetry_bus_depth", static_cast<std::uint64_t>(0));
  frame.telemetry_dropped_frames =
      value.value("telemetry_dropped_frames", static_cast<std::uint64_t>(0));
  frame.publish_error_count =
      value.value("publish_error_count", static_cast<std::uint64_t>(0));
  frame.adaptive_interval_ms = value.value("adaptive_interval_ms", frame.interval_ms);
  frame.adaptive_reason = value.value("adaptive_reason", std::string{});
  frame.last_publish_error = value.value("last_publish_error", std::string{});
  frame.plane_instance_count =
      value.value("plane_instance_count", static_cast<std::uint64_t>(0));
  frame.plane_ready_instance_count =
      value.value("plane_ready_instance_count", static_cast<std::uint64_t>(0));
  frame.plane_not_ready_instance_count =
      value.value("plane_not_ready_instance_count", static_cast<std::uint64_t>(0));
  frame.plane_runtime_health = value.value("plane_runtime_health", std::string{"unknown"});
  for (const auto& status : value.value("instance_runtime", json::array())) {
    if (status.is_object()) {
      frame.instance_runtime.push_back(RuntimeProcessStatusFromJson(status));
    }
  }
  if (value.contains("gpu") && value.at("gpu").is_object()) {
    frame.gpu = GpuTelemetrySnapshotFromJson(value.at("gpu"));
  }
  if (value.contains("network") && value.at("network").is_object()) {
    frame.network = NetworkTelemetrySnapshotFromJson(value.at("network"));
  }
  if (value.contains("cpu") && value.at("cpu").is_object()) {
    frame.cpu = CpuTelemetrySnapshotFromJson(value.at("cpu"));
  }
  if (value.contains("disk") && value.at("disk").is_object()) {
    frame.disk = DiskTelemetrySnapshotFromJson(value.at("disk"));
  }
  if (frame.plane_instance_count == 0 && !frame.instance_runtime.empty()) {
    frame.plane_instance_count = frame.instance_runtime.size();
    for (const auto& status : frame.instance_runtime) {
      if (status.ready) {
        ++frame.plane_ready_instance_count;
      }
    }
    frame.plane_not_ready_instance_count =
        frame.plane_instance_count - frame.plane_ready_instance_count;
    frame.plane_runtime_health =
        frame.plane_not_ready_instance_count > 0 ? "changing" : "ready";
  }
  return frame;
}

json ToJson(const RuntimeStatus& status) {
  json result{
      {"plane_name", status.plane_name},
      {"control_root", status.control_root},
      {"controller_url", status.controller_url},
      {"primary_infer_node", status.primary_infer_node},
      {"instance_name", status.instance_name},
      {"instance_role", status.instance_role},
      {"node_name", status.node_name},
      {"data_parallel_mode", status.data_parallel_mode},
      {"data_parallel_lb_mode", status.data_parallel_lb_mode},
      {"runtime_backend", status.runtime_backend},
      {"runtime_phase", status.runtime_phase},
      {"enabled_gpu_nodes", status.enabled_gpu_nodes},
      {"data_parallel_size", status.data_parallel_size},
      {"data_parallel_size_local_max", status.data_parallel_size_local_max},
      {"user_kv_isolation", status.user_kv_isolation},
      {"replica_groups_expected", status.replica_groups_expected},
      {"replica_groups_ready", status.replica_groups_ready},
      {"replica_groups_degraded", status.replica_groups_degraded},
      {"api_endpoints_expected", status.api_endpoints_expected},
      {"api_endpoints_ready", status.api_endpoints_ready},
      {"registry_entries", status.registry_entries},
      {"supervisor_pid", status.supervisor_pid},
      {"runtime_pid", status.runtime_pid},
      {"engine_pid", status.engine_pid},
      {"aliases", status.aliases},
      {"active_model_id", status.active_model_id},
      {"active_served_model_name", status.active_served_model_name},
      {"active_runtime_profile", status.active_runtime_profile},
      {"runtime_quantization", status.runtime_quantization},
      {"runtime_quantization_config", status.runtime_quantization_config},
      {"kv_cache_dtype", status.kv_cache_dtype},
      {"calculate_kv_scales", status.calculate_kv_scales},
      {"reasoning_parser", status.reasoning_parser},
      {"tool_call_parser", status.tool_call_parser},
      {"enable_auto_tool_choice", status.enable_auto_tool_choice},
      {"language_model_only", status.language_model_only},
      {"vllm_fp8_scale_artifact", status.vllm_fp8_scale_artifact},
      {"vllm_fp8_scale_policy", status.vllm_fp8_scale_policy},
      {"vllm_tuned_config_folder", status.vllm_tuned_config_folder},
      {"reasoning_parser", status.reasoning_parser},
      {"tool_call_parser", status.tool_call_parser},
      {"enable_auto_tool_choice", status.enable_auto_tool_choice},
      {"language_model_only", status.language_model_only},
      {"turboquant_enabled", status.turboquant_enabled},
      {"active_cache_type_k", status.active_cache_type_k},
      {"active_cache_type_v", status.active_cache_type_v},
      {"status_reason", status.status_reason},
      {"failure_detail", status.failure_detail},
      {"cached_local_model_path", status.cached_local_model_path},
      {"model_path", status.model_path},
      {"gpu_device", status.gpu_device},
      {"gateway_listen", status.gateway_listen},
      {"upstream_models_url", status.upstream_models_url},
      {"inference_health_url", status.inference_health_url},
      {"gateway_health_url", status.gateway_health_url},
      {"started_at", status.started_at},
      {"last_activity_at", status.last_activity_at},
      {"kv_cache_bytes",
       status.kv_cache_bytes.has_value() ? json(*status.kv_cache_bytes) : json(nullptr)},
      {"ready", status.ready},
      {"active_model_ready", status.active_model_ready},
      {"gateway_plan_ready", status.gateway_plan_ready},
      {"inference_ready", status.inference_ready},
      {"gateway_ready", status.gateway_ready},
      {"launch_ready", status.launch_ready},
      {"office", ToJson(status.office)},
  };
  if (status.replica_health_managed) {
    result["replica_health_managed"] = true;
    result["replica_health_unix_ms"] = status.replica_health_unix_ms;
  }
  return result;
}

json ToJson(const HostTotalTelemetryFrame& frame) {
  return json{
      {"cpu", frame.cpu},
      {"gpu", frame.gpu},
      {"disk", frame.disk},
      {"min", frame.min},
      {"max", frame.max},
  };
}

HostTotalTelemetryFrame HostTotalTelemetryFrameFromJson(const json& value) {
  HostTotalTelemetryFrame frame;

  frame.cpu = value.value("cpu", 0.0f);
  frame.gpu = value.value("gpu", 0.0f);
  frame.disk = value.value("disk", 0.0f);
  frame.min = value.value("min", 0.0f);
  frame.max = value.value("max", 0.0f);

  return frame;
}

}

RuntimeStatus RuntimeStatusFromJson(const json& value) {
  RuntimeStatus status;
  status.plane_name = value.value("plane_name", std::string{});
  status.control_root = value.value("control_root", std::string{});
  status.controller_url = value.value("controller_url", std::string{});
  status.primary_infer_node = value.value("primary_infer_node", std::string{});
  status.instance_name = value.value("instance_name", std::string{});
  status.instance_role = value.value("instance_role", std::string{});
  status.node_name = value.value("node_name", std::string{});
  status.data_parallel_mode = value.value("data_parallel_mode", std::string("off"));
  status.data_parallel_lb_mode =
      value.value("data_parallel_lb_mode", std::string("external"));
  status.runtime_backend = value.value("runtime_backend", std::string{});
  status.runtime_phase = value.value("runtime_phase", std::string{});
  status.enabled_gpu_nodes = value.value("enabled_gpu_nodes", 0);
  status.data_parallel_size = value.value("data_parallel_size", 0);
  status.data_parallel_size_local_max = value.value("data_parallel_size_local_max", 0);
  status.replica_health_managed = value.value("replica_health_managed", false);
  status.replica_health_unix_ms = value.value("replica_health_unix_ms", std::int64_t{0});
  status.user_kv_isolation = value.value("user_kv_isolation", false);
  status.replica_groups_expected = value.value("replica_groups_expected", 0);
  status.replica_groups_ready = value.value("replica_groups_ready", 0);
  status.replica_groups_degraded = value.value("replica_groups_degraded", 0);
  status.api_endpoints_expected = value.value("api_endpoints_expected", 0);
  status.api_endpoints_ready = value.value("api_endpoints_ready", 0);
  status.registry_entries = value.value("registry_entries", 0);
  status.supervisor_pid = value.value("supervisor_pid", 0);
  status.runtime_pid = value.value("runtime_pid", 0);
  status.engine_pid = value.value("engine_pid", 0);
  status.aliases = value.value("aliases", std::vector<std::string>{});
  status.active_model_id = value.value("active_model_id", std::string{});
  status.active_served_model_name = value.value("active_served_model_name", std::string{});
  status.active_runtime_profile = value.value("active_runtime_profile", std::string{});
  status.runtime_quantization = value.value("runtime_quantization", std::string{});
  status.runtime_quantization_config =
      value.value("runtime_quantization_config", std::string{});
  status.kv_cache_dtype = value.value("kv_cache_dtype", std::string{"auto"});
  status.calculate_kv_scales = value.value("calculate_kv_scales", false);
  status.reasoning_parser = value.value("reasoning_parser", std::string{});
  status.tool_call_parser = value.value("tool_call_parser", std::string{});
  status.enable_auto_tool_choice = value.value("enable_auto_tool_choice", false);
  status.language_model_only = value.value("language_model_only", false);
  status.vllm_fp8_scale_artifact =
      value.value("vllm_fp8_scale_artifact", std::string{});
  status.vllm_fp8_scale_policy =
      value.value("vllm_fp8_scale_policy", std::string{"disabled"});
  status.vllm_tuned_config_folder =
      value.value("vllm_tuned_config_folder", std::string{});
  status.reasoning_parser = value.value("reasoning_parser", std::string{});
  status.tool_call_parser = value.value("tool_call_parser", std::string{});
  status.enable_auto_tool_choice = value.value("enable_auto_tool_choice", false);
  status.language_model_only = value.value("language_model_only", false);
  status.turboquant_enabled = value.value("turboquant_enabled", false);
  status.active_cache_type_k = value.value("active_cache_type_k", std::string{});
  status.active_cache_type_v = value.value("active_cache_type_v", std::string{});
  status.status_reason = value.value("status_reason", std::string{});
  status.failure_detail = value.value("failure_detail", std::string{});
  status.cached_local_model_path = value.value("cached_local_model_path", std::string{});
  status.model_path = value.value("model_path", std::string{});
  status.gpu_device = value.value("gpu_device", std::string{});
  status.gateway_listen = value.value("gateway_listen", std::string{});
  status.upstream_models_url = value.value("upstream_models_url", std::string{});
  status.inference_health_url = value.value("inference_health_url", std::string{});
  status.gateway_health_url = value.value("gateway_health_url", std::string{});
  status.started_at = value.value("started_at", std::string{});
  status.last_activity_at = value.value("last_activity_at", std::string{});
  if (value.contains("kv_cache_bytes") && value.at("kv_cache_bytes").is_number_unsigned()) {
    status.kv_cache_bytes = value.at("kv_cache_bytes").get<std::uint64_t>();
  } else if (value.contains("kv_cache_bytes") && value.at("kv_cache_bytes").is_number_integer()) {
    const auto raw = value.at("kv_cache_bytes").get<std::int64_t>();
    if (raw >= 0) {
      status.kv_cache_bytes = static_cast<std::uint64_t>(raw);
    }
  }
  status.ready = value.value("ready", false);
  status.active_model_ready = value.value("active_model_ready", false);
  status.gateway_plan_ready = value.value("gateway_plan_ready", false);
  status.inference_ready = value.value("inference_ready", false);
  status.gateway_ready = value.value("gateway_ready", false);
  status.launch_ready = value.value("launch_ready", false);
  status.office = OfficeRuntimeSummaryFromJson(value);
  return status;
}

std::string SerializeHostTotalStatusJson(const HostTotalTelemetryFrame& status) {
  return ToJson(status).dump();
}

HostTotalTelemetryFrame DeserializeHostTotalStatusJson(const std::string& json_text) {
  return HostTotalTelemetryFrameFromJson(json::parse(json_text));
}

std::string SerializeRuntimeStatusJson(const RuntimeStatus& status) {
  return RuntimeStatusJsonCodec().Serialize(status);
}

RuntimeStatus DeserializeRuntimeStatusJson(const std::string& json_text) {
  return RuntimeStatusJsonCodec().Deserialize(json_text);
}

std::string SerializeRuntimeStatusListJson(const std::vector<RuntimeProcessStatus>& statuses) {
  return RuntimeStatusJsonCodec().SerializeList(statuses);
}

std::vector<RuntimeProcessStatus> DeserializeRuntimeStatusListJson(const std::string& json_text) {
  return RuntimeStatusJsonCodec().DeserializeList(json_text);
}

std::string GpuTelemetryJsonCodec::Serialize(const GpuTelemetrySnapshot& snapshot) const {
  return ToJson(snapshot).dump(2);
}

GpuTelemetrySnapshot GpuTelemetryJsonCodec::Deserialize(const std::string& json_text) const {
  return GpuTelemetrySnapshotFromJson(json::parse(json_text));
}

std::string DiskTelemetryJsonCodec::Serialize(const DiskTelemetrySnapshot& snapshot) const {
  return ToJson(snapshot).dump(2);
}

DiskTelemetrySnapshot DiskTelemetryJsonCodec::Deserialize(const std::string& json_text) const {
  return DiskTelemetrySnapshotFromJson(json::parse(json_text));
}

std::string NetworkTelemetryJsonCodec::Serialize(const NetworkTelemetrySnapshot& snapshot) const {
  return ToJson(snapshot).dump(2);
}

NetworkTelemetrySnapshot NetworkTelemetryJsonCodec::Deserialize(
    const std::string& json_text) const {
  return NetworkTelemetrySnapshotFromJson(json::parse(json_text));
}

std::string CpuTelemetryJsonCodec::Serialize(const CpuTelemetrySnapshot& snapshot) const {
  return ToJson(snapshot).dump(2);
}

CpuTelemetrySnapshot CpuTelemetryJsonCodec::Deserialize(const std::string& json_text) const {
  return CpuTelemetrySnapshotFromJson(json::parse(json_text));
}

std::string RuntimeStatusJsonCodec::Serialize(const RuntimeStatus& status) const {
  return ToJson(status).dump(2);
}

RuntimeStatus RuntimeStatusJsonCodec::Deserialize(const std::string& json_text) const {
  return RuntimeStatusFromJson(json::parse(json_text));
}

std::string RuntimeStatusJsonCodec::SerializeList(
    const std::vector<RuntimeProcessStatus>& statuses) const {
  json payload = json::array();
  for (const auto& status : statuses) {
    payload.push_back(ToJson(status));
  }
  return payload.dump(2);
}

std::vector<RuntimeProcessStatus> RuntimeStatusJsonCodec::DeserializeList(
    const std::string& json_text) const {
  const json value = json::parse(json_text);
  std::vector<RuntimeProcessStatus> statuses;
  for (const auto& entry : value) {
    if (entry.is_object()) {
      statuses.push_back(RuntimeProcessStatusFromJson(entry));
    }
  }
  return statuses;
}

std::string SerializeGpuTelemetryJson(const GpuTelemetrySnapshot& snapshot) {
  return GpuTelemetryJsonCodec().Serialize(snapshot);
}

std::string GpuTelemetrySnapshot::ReportedBackend() const {
  if (!backend.empty()) {
    return backend;
  }
  if (source == "nvidia-smi" || source == "nvml") {
    return "cuda";
  }
  if (source.rfind("ROCm", 0) == 0) {
    return "rocm";
  }
  if (source.rfind("vulkan", 0) == 0) {
    return "vulkan";
  }
  return {};
}

GpuTelemetrySnapshot DeserializeGpuTelemetryJson(const std::string& json_text) {
  return GpuTelemetryJsonCodec().Deserialize(json_text);
}

std::string SerializeDiskTelemetryJson(const DiskTelemetrySnapshot& snapshot) {
  return DiskTelemetryJsonCodec().Serialize(snapshot);
}

DiskTelemetrySnapshot DeserializeDiskTelemetryJson(const std::string& json_text) {
  return DiskTelemetryJsonCodec().Deserialize(json_text);
}

std::string SerializeNetworkTelemetryJson(const NetworkTelemetrySnapshot& snapshot) {
  return NetworkTelemetryJsonCodec().Serialize(snapshot);
}

NetworkTelemetrySnapshot DeserializeNetworkTelemetryJson(const std::string& json_text) {
  return NetworkTelemetryJsonCodec().Deserialize(json_text);
}

std::string SerializeCpuTelemetryJson(const CpuTelemetrySnapshot& snapshot) {
  return CpuTelemetryJsonCodec().Serialize(snapshot);
}

CpuTelemetrySnapshot DeserializeCpuTelemetryJson(const std::string& json_text) {
  return CpuTelemetryJsonCodec().Deserialize(json_text);
}

std::string SerializeHostTelemetryFrameJson(const HostTelemetryFrame& frame) {
  return ToJson(frame).dump(2);
}

HostTelemetryFrame DeserializeHostTelemetryFrameJson(const std::string& json_text) {
  return HostTelemetryFrameFromJson(json::parse(json_text));
}

std::optional<RuntimeStatus> RuntimeStatusFileStore::Load(const std::string& path) const {
  if (!std::filesystem::exists(path)) {
    return std::nullopt;
  }

  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("failed to open runtime status file: " + path);
  }

  std::string text(
      (std::istreambuf_iterator<char>(input)),
      std::istreambuf_iterator<char>());
  if (!input.good() && !input.eof()) {
    throw std::runtime_error("failed to read runtime status file: " + path);
  }
  const auto first_non_space = text.find_first_not_of(" \t\r\n");
  if (first_non_space == std::string::npos) {
    return std::nullopt;
  }
  const json value = json::parse(text, nullptr, false);
  if (value.is_discarded()) {
    return std::nullopt;
  }
  return RuntimeStatusFromJson(value);
}

void RuntimeStatusFileStore::Save(const RuntimeStatus& status, const std::string& path) const {
  const std::filesystem::path file_path(path);
  if (file_path.has_parent_path()) {
    std::filesystem::create_directories(file_path.parent_path());
  }

  // Readers (hostd) read the file at any time: write a temporary file and
  // rename it, so that a reader never gets a part of the status. Each write
  // has its own temporary file, so that two writers do not mix their data.
  const std::string temporary_path = path + ".tmp-" + std::to_string(std::random_device{}());
  bool written = false;
  {
    std::ofstream output(temporary_path, std::ios::binary | std::ios::trunc);
    if (output.is_open()) {
      output << SerializeRuntimeStatusJson(status) << "\n";
      output.close();
      written = !output.fail();
    }
  }
  std::error_code error;
  if (written) {
    std::filesystem::rename(temporary_path, file_path, error);
  }
  if (!written || error) {
    std::filesystem::remove(temporary_path, error);
    throw std::runtime_error("failed to write runtime status file: " + path);
  }
}

std::optional<RuntimeStatus> LoadRuntimeStatusJson(const std::string& path) {
  return RuntimeStatusFileStore().Load(path);
}

void SaveRuntimeStatusJson(const RuntimeStatus& status, const std::string& path) {
  RuntimeStatusFileStore().Save(status, path);
}

}  // namespace naim
