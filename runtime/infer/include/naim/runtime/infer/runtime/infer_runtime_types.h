#pragma once

#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace naim::infer {

class UserKvSlots;

struct RuntimeConfig {
  std::shared_ptr<UserKvSlots> user_kv_slots;
  bool protected_plane = false;
  nlohmann::json raw;
  std::string plane_name;
  std::string instance_name;
  std::string control_root;
  std::string controller_url;
  std::string primary_infer_node;
  std::string runtime_engine = "llama.cpp";
  std::string gpu_backend = "auto";
  std::string runtime_flavor = "default";
  std::string distributed_backend = "local";
  std::string data_parallel_mode = "off";
  std::string data_parallel_lb_mode = "external";
  int api_server_count = 0;
  nlohmann::json worker_group = nlohmann::json::object();
  std::string net_if;
  std::string models_root;
  std::string model_cache_dir;
  std::string gguf_cache_dir;
  std::string infer_log_dir;
  int api_port = 8000;
  int llama_port = 8000;
  int max_model_len = 8192;
  int tensor_parallel_size = 1;
  int pipeline_parallel_size = 1;
  bool enable_expert_parallel = false;
  int max_num_seqs = 16;
  int max_num_batched_tokens = 0;
  double gpu_memory_utilization = 0.9;
  long long kv_cache_memory_bytes = 0;
  bool enforce_eager = false;
  std::string dtype = "auto";
  std::string tokenizer_mode = "auto";
  std::string quantization;
  std::string quantization_config;
  std::string kv_cache_dtype = "auto";
  bool calculate_kv_scales = false;
  bool enable_prefix_caching = true;
  int prefix_match_unit = 0;
  nlohmann::json speculative_config = nlohmann::json::object();
  nlohmann::json compilation_config = nlohmann::json::object();
  std::string reasoning_parser;
  std::string reasoning_end_text;
  std::string tool_call_parser;
  bool enable_auto_tool_choice = false;
  bool language_model_only = false;
  std::string vllm_fp8_scale_artifact;
  std::string vllm_fp8_scale_policy = "disabled";
  std::string vllm_tuned_config_folder;
  std::string moe_backend = "auto";
  std::string attention_backend = "auto";
  std::string gdn_prefill_backend = "auto";
  std::string flashinfer_sampler = "auto";
  bool flashinfer_autotune = true;
  bool trust_remote_code = false;
  int llama_ctx_size = 8192;
  int llama_threads = 8;
  int llama_gpu_layers = 99;
  std::string gateway_listen_host;
  int gateway_listen_port = 80;
  std::string gateway_server_name;
  // Zero uses the physical device groups observed by replica health probes.
  std::size_t prefill_devices = 0;
  // Stable physical device identifiers for a local model process.
  std::vector<std::string> gpu_device_ids;
  bool trace_inference = false;
  std::vector<std::string> replica_upstreams;
  nlohmann::json gpu_nodes = nlohmann::json::array();
  nlohmann::json serving_workers = nlohmann::json::array();
};

}  // namespace naim::infer
