#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace naim {

// A permit or a question of an office that waits for the operator.
struct OfficeInboxItem {
  // approval or question.
  std::string kind;
  // The approval id, or the goal id of a question.
  std::string id;
  // action or role for an approval; empty for a question.
  std::string approval_kind;
  std::string tool;
  // high or normal for an approval; empty for a question.
  std::string risk;
  // The JSON object text of the action arguments.
  std::string arguments_json = "{}";
  // The approval summary or the question.
  std::string text;
  std::string goal_id;
  // The start of the goal text.
  std::string goal;
  std::int64_t created_at = 0;
};

// The office sends at most this number of the oldest inbox items.
inline constexpr int kOfficeInboxLimit = 20;

// The short state of a plane office. The office writes it into its runtime
// status file; hostd reports it to the controller with the instance status.
struct OfficeRuntimeSummary {
  int agents = 0;
  int working = 0;
  int waiting = 0;
  int idle = 0;
  int stopped = 0;
  int pending_approvals = 0;
  int open_questions = 0;
  int active_goals = 0;
  // The oldest pending approvals and open questions, at most
  // kOfficeInboxLimit of them.
  std::vector<OfficeInboxItem> inbox;
};

struct ReplicaHealthStatus {
  int expected = 0;
  int ready = 0;
  int degraded = 0;
  bool active_model_ready = false;
  bool gateway_ready = false;
  bool inference_ready = false;
  bool launch_ready = false;
  std::int64_t observed_at_unix_ms = 0;
};

struct RuntimeProcessStatus {
  std::string instance_name;
  std::string instance_role;
  std::string node_name;
  std::string model_path;
  std::string gpu_device;
  std::string runtime_phase;
  std::string started_at;
  std::string last_activity_at;
  int runtime_pid = 0;
  int engine_pid = 0;
  bool ready = false;
  std::string plane_name;
  std::string status_reason;
  std::string failure_detail;
  std::optional<OfficeRuntimeSummary> office;
  std::optional<ReplicaHealthStatus> replica_health;
};

struct GpuProcessTelemetry {
  int pid = 0;
  int used_vram_mb = 0;
  std::string instance_name = "unknown";
};

struct GpuDeviceTelemetry {
  std::string gpu_device;
  int total_vram_mb = 0;
  int used_vram_mb = 0;
  int free_vram_mb = 0;
  int gpu_utilization_pct = 0;
  int temperature_c = 0;
  bool temperature_available = false;
  std::vector<GpuProcessTelemetry> processes;
};

struct GpuTelemetrySnapshot {
  int contract_version = 1;
  bool degraded = false;
  std::string source;
  // GPU backend of the reporting hostd build: cpu, cuda, rocm or vulkan.
  std::string backend;
  std::string collected_at;
  std::vector<GpuDeviceTelemetry> devices;

  // The backend field, or for a hostd build that does not report it, the
  // backend of its telemetry source. Empty when the source tells nothing.
  std::string ReportedBackend() const;
};

struct DiskTelemetryRecord {
  std::string disk_name;
  std::string plane_name;
  std::string node_name;
  std::string mount_point;
  std::string mount_source;
  std::string filesystem_type;
  std::string runtime_state;
  std::string health;
  std::string status_message;
  std::uint64_t total_bytes = 0;
  std::uint64_t used_bytes = 0;
  std::uint64_t free_bytes = 0;
  std::uint64_t read_ios = 0;
  std::uint64_t write_ios = 0;
  std::uint64_t read_bytes = 0;
  std::uint64_t write_bytes = 0;
  std::uint64_t io_time_ms = 0;
  std::uint64_t weighted_io_time_ms = 0;
  std::uint64_t io_error_count = 0;
  int io_in_progress = 0;
  int warning_count = 0;
  int fault_count = 0;
  bool read_only = false;
  bool mounted = false;
  bool perf_counters_available = false;
  bool io_error_counters_available = false;
  std::vector<std::string> fault_reasons;
};

struct DiskTelemetrySnapshot {
  int contract_version = 1;
  bool degraded = false;
  std::string source;
  std::string collected_at;
  std::vector<DiskTelemetryRecord> items;
};

struct NetworkInterfaceTelemetry {
  std::string interface_name;
  std::string oper_state;
  std::string link_state;
  std::vector<std::string> addresses;
  std::uint64_t rx_bytes = 0;
  std::uint64_t tx_bytes = 0;
  bool loopback = false;
};

struct PeerDiscoveryTelemetry {
  std::string peer_node_name;
  std::string peer_endpoint;
  std::string cluster_id;
  std::string controller_url;
  std::string controller_fingerprint;
  std::string local_interface;
  std::string remote_address;
  bool seen_udp = false;
  bool tcp_reachable = false;
  int rtt_ms = 0;
  std::string last_seen_at;
  std::string last_probe_at;
};

struct NetworkTelemetrySnapshot {
  int contract_version = 1;
  bool degraded = false;
  std::string source;
  std::string collected_at;
  std::vector<NetworkInterfaceTelemetry> interfaces;
  std::vector<PeerDiscoveryTelemetry> peer_discovery;
};

struct CpuTelemetrySnapshot {
  int contract_version = 1;
  bool degraded = false;
  std::string source;
  std::string collected_at;
  int core_count = 0;
  double utilization_pct = 0.0;
  double loadavg_1m = 0.0;
  double loadavg_5m = 0.0;
  double loadavg_15m = 0.0;
  double temperature_c = 0.0;
  double max_temperature_c = 0.0;
  bool temperature_available = false;
  std::uint64_t total_memory_bytes = 0;
  std::uint64_t available_memory_bytes = 0;
  std::uint64_t used_memory_bytes = 0;
};

struct HostTelemetryFrame {
  int contract_version = 1;
  std::string schema_version = "host.telemetry.v2";
  std::string channel = "host.telemetry.v1";
  std::string source = "hostd";
  std::string node_name;
  std::string node_id;
  std::string plane_name;
  std::string plane_id;
  std::string sampled_at;
  std::string collected_at;
  std::string expires_at;
  std::uint64_t sequence = 0;
  std::uint64_t monotonic_ms = 0;
  std::uint64_t monotonic_timestamp_ms = 0;
  int interval_ms = 2000;
  int ttl_ms = 10000;
  std::string lane = "fast";
  std::string degraded_reason;
  std::uint64_t collector_duration_ms = 0;
  std::uint64_t publish_duration_ms = 0;
  std::uint64_t publisher_queue_delay_ms = 0;
  std::uint64_t telemetry_bus_depth = 0;
  std::uint64_t telemetry_dropped_frames = 0;
  std::uint64_t publish_error_count = 0;
  int adaptive_interval_ms = 2000;
  std::string adaptive_reason;
  std::string last_publish_error;
  std::uint64_t plane_instance_count = 0;
  std::uint64_t plane_ready_instance_count = 0;
  std::uint64_t plane_not_ready_instance_count = 0;
  std::string plane_runtime_health = "unknown";
  std::vector<RuntimeProcessStatus> instance_runtime;
  GpuTelemetrySnapshot gpu;
  NetworkTelemetrySnapshot network;
  CpuTelemetrySnapshot cpu;
  DiskTelemetrySnapshot disk;
};

struct HostTotalTelemetryFrame {
  float cpu = 0;
  float gpu = 0;
  float disk = 0;
  float min = 0;
  float max = 0;
};

struct RuntimeStatus {
  std::string plane_name;
  std::string control_root;
  std::string controller_url;
  std::string primary_infer_node;
  std::string instance_name;
  std::string instance_role;
  std::string node_name;
  std::string data_parallel_mode = "off";
  std::string data_parallel_lb_mode = "external";
  std::string runtime_backend;
  std::string runtime_phase;
  int enabled_gpu_nodes = 0;
  int data_parallel_size = 0;
  int data_parallel_size_local_max = 0;
  bool replica_health_managed = false;
  std::int64_t replica_health_unix_ms = 0;
  bool user_kv_isolation = false;
  int replica_groups_expected = 0;
  int replica_groups_ready = 0;
  int replica_groups_degraded = 0;
  int api_endpoints_expected = 0;
  int api_endpoints_ready = 0;
  int registry_entries = 0;
  int supervisor_pid = 0;
  int runtime_pid = 0;
  int engine_pid = 0;
  std::vector<std::string> aliases;
  std::string active_model_id;
  std::string active_served_model_name;
  std::string active_runtime_profile;
  std::string runtime_quantization;
  std::string runtime_quantization_config;
  std::string kv_cache_dtype = "auto";
  bool calculate_kv_scales = false;
  std::string reasoning_parser;
  std::string tool_call_parser;
  bool enable_auto_tool_choice = false;
  bool language_model_only = false;
  std::string vllm_fp8_scale_artifact;
  std::string vllm_fp8_scale_policy = "disabled";
  std::string vllm_tuned_config_folder;
  bool turboquant_enabled = false;
  std::string active_cache_type_k;
  std::string active_cache_type_v;
  std::string status_reason;
  std::string failure_detail;
  std::string cached_local_model_path;
  std::string model_path;
  std::string gpu_device;
  std::string gateway_listen;
  std::string upstream_models_url;
  std::string inference_health_url;
  std::string gateway_health_url;
  std::string started_at;
  std::string last_activity_at;
  std::optional<std::uint64_t> kv_cache_bytes;
  bool ready = false;
  bool active_model_ready = false;
  bool gateway_plan_ready = false;
  bool inference_ready = false;
  bool gateway_ready = false;
  bool launch_ready = false;
  std::optional<OfficeRuntimeSummary> office;
};

class RuntimeStatusJsonCodec {
 public:
  std::string Serialize(const RuntimeStatus& status) const;
  RuntimeStatus Deserialize(const std::string& json_text) const;
  std::string SerializeList(const std::vector<RuntimeProcessStatus>& statuses) const;
  std::vector<RuntimeProcessStatus> DeserializeList(const std::string& json_text) const;
};

class GpuTelemetryJsonCodec {
 public:
  std::string Serialize(const GpuTelemetrySnapshot& snapshot) const;
  GpuTelemetrySnapshot Deserialize(const std::string& json_text) const;
};

class DiskTelemetryJsonCodec {
 public:
  std::string Serialize(const DiskTelemetrySnapshot& snapshot) const;
  DiskTelemetrySnapshot Deserialize(const std::string& json_text) const;
};

class NetworkTelemetryJsonCodec {
 public:
  std::string Serialize(const NetworkTelemetrySnapshot& snapshot) const;
  NetworkTelemetrySnapshot Deserialize(const std::string& json_text) const;
};

class CpuTelemetryJsonCodec {
 public:
  std::string Serialize(const CpuTelemetrySnapshot& snapshot) const;
  CpuTelemetrySnapshot Deserialize(const std::string& json_text) const;
};

class RuntimeStatusFileStore {
 public:
  std::optional<RuntimeStatus> Load(const std::string& path) const;
  void Save(const RuntimeStatus& status, const std::string& path) const;
};

std::string SerializeHostTotalStatusJson(const HostTotalTelemetryFrame& status);
HostTotalTelemetryFrame DeserializeHostTotalStatusJson(const std::string& json_text);
std::string SerializeRuntimeStatusJson(const RuntimeStatus& status);
RuntimeStatus DeserializeRuntimeStatusJson(const std::string& json_text);
std::string SerializeRuntimeStatusListJson(const std::vector<RuntimeProcessStatus>& statuses);
std::vector<RuntimeProcessStatus> DeserializeRuntimeStatusListJson(const std::string& json_text);
std::string SerializeGpuTelemetryJson(const GpuTelemetrySnapshot& snapshot);
GpuTelemetrySnapshot DeserializeGpuTelemetryJson(const std::string& json_text);
std::string SerializeDiskTelemetryJson(const DiskTelemetrySnapshot& snapshot);
DiskTelemetrySnapshot DeserializeDiskTelemetryJson(const std::string& json_text);
std::string SerializeNetworkTelemetryJson(const NetworkTelemetrySnapshot& snapshot);
NetworkTelemetrySnapshot DeserializeNetworkTelemetryJson(const std::string& json_text);
std::string SerializeCpuTelemetryJson(const CpuTelemetrySnapshot& snapshot);
CpuTelemetrySnapshot DeserializeCpuTelemetryJson(const std::string& json_text);
std::string SerializeHostTelemetryFrameJson(const HostTelemetryFrame& frame);
HostTelemetryFrame DeserializeHostTelemetryFrameJson(const std::string& json_text);

std::optional<RuntimeStatus> LoadRuntimeStatusJson(const std::string& path);
void SaveRuntimeStatusJson(const RuntimeStatus& status, const std::string& path);

}  // namespace naim
