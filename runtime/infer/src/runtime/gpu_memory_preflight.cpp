#include "naim/runtime/infer/runtime/gpu_memory_preflight.h"

#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace naim::infer {

namespace {

namespace fs = std::filesystem;

struct CommandResult {
  int exit_code = -1;
  std::string output;
};

std::string ShellQuote(const std::string& value) {
  std::string quoted = "'";
  for (const char ch : value) {
    if (ch == '\'') {
      quoted += "'\\''";
    } else {
      quoted.push_back(ch);
    }
  }
  quoted.push_back('\'');
  return quoted;
}

CommandResult RunCommand(const std::string& command) {
  CommandResult result;
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    return result;
  }
  std::array<char, 4096> buffer{};
  while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
    result.output += buffer.data();
  }
  const int status = pclose(pipe);
  result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return result;
}

std::string Trim(std::string value) {
  const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
  value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
  value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
  return value;
}

bool IsNumber(const std::string& value) {
  return !value.empty() && std::all_of(value.begin(), value.end(), [](unsigned char ch) {
    return std::isdigit(ch) != 0;
  });
}

std::string EnvOrEmpty(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string{} : std::string{value};
}

void Note(const std::string& text) {
  std::cerr << "[naim-inferctl] GPU memory check: " << text << std::endl;
}

std::string NodeName() {
  const std::string node_name = EnvOrEmpty("NAIM_NODE_NAME");
  return node_name.empty() ? std::string{"this node"} : node_name;
}

long long Dflash2DraftReserveMiB(const std::vector<std::string>& args) {
  bool dflash2 = false;
  bool offload = true;
  std::string draft_path;
  for (std::size_t index = 1; index + 1 < args.size(); ++index) {
    const auto& option = args[index];
    if (option == "--spec-type") {
      dflash2 = args[++index] == "draft-dflash2";
    } else if (option == "-md" || option == "--model-draft" || option == "--spec-draft-model") {
      draft_path = args[++index];
    } else if (option == "-ngld" || option == "--n-gpu-layers-draft" ||
               option == "--gpu-layers-draft" || option == "--spec-draft-ngl") {
      offload = args[++index] != "0";
    }
  }
  if (!dflash2 || !offload || draft_path.empty()) {
    return 0;
  }
  std::error_code error;
  const auto bytes = fs::file_size(draft_path, error);
  if (error) {
    throw std::runtime_error("DFlash2 could not determine the size of the draft GGUF");
  }
  constexpr std::uintmax_t kBytesPerMiB = 1024 * 1024;
  return static_cast<long long>(bytes / kBytesPerMiB + (bytes % kBytesPerMiB != 0));
}

// The GPUs of this infer container with their free memory and the plane share.
std::optional<std::vector<GpuMemoryDevice>> LoadDevices(const RuntimeConfig& config) {
  // Docker can give the GPUs as device requests. Then NVIDIA_VISIBLE_DEVICES is
  // "void", and only nvidia-smi shows the GPUs of the container.
  const auto smi = RunCommand(
      "nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null");
  auto devices = GpuMemoryPreflight::ParseNvidiaSmi(smi.output);
  if (smi.exit_code != 0 || devices.empty()) {
    Note("skipped, the container has no NVIDIA GPU");
    return std::nullopt;
  }
  const std::string node_name = EnvOrEmpty("NAIM_NODE_NAME");
  std::string worker_gpu_devices;
  for (const auto& worker : config.serving_workers) {
    if (node_name.empty() || worker.value("node_name", node_name) == node_name) {
      worker_gpu_devices += worker.value("gpu_device", std::string{}) + ",";
    }
  }
  const auto names = GpuMemoryPreflight::DeviceNames(
      EnvOrEmpty("NVIDIA_VISIBLE_DEVICES"), worker_gpu_devices, devices.size());
  for (std::size_t index = 0; index < devices.size(); ++index) {
    auto& device = devices[index];
    device.name = names[index];
    for (const auto& worker : config.serving_workers) {
      if (worker.value("gpu_device", std::string{}) != device.name ||
          (!node_name.empty() && worker.value("node_name", node_name) != node_name) ||
          worker.value("share_mode", std::string{}) == "exclusive") {
        continue;
      }
      const long long cap = worker.value("memory_cap_mb", 0LL);
      const double fraction = worker.value("gpu_fraction", 0.0);
      if (cap > 0) {
        device.limit_mib = cap;
      } else if (fraction > 0.0 && fraction < 1.0) {
        device.limit_mib =
            static_cast<long long>(fraction * static_cast<double>(device.total_mib));
      }
    }
  }
  return devices;
}

}  // namespace

std::vector<long long> GpuMemoryPreflight::ParseFitPrint(const std::string& text) {
  std::vector<long long> result;
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream fields(line);
    std::string device;
    std::string model;
    std::string context;
    std::string compute;
    if (!(fields >> device >> model >> context >> compute) || device == "Host" ||
        !IsNumber(model) || !IsNumber(context) || !IsNumber(compute)) {
      continue;
    }
    result.push_back(std::stoll(model) + std::stoll(context) + std::stoll(compute));
  }
  return result;
}

std::vector<GpuMemoryDevice> GpuMemoryPreflight::ParseNvidiaSmi(const std::string& text) {
  std::vector<GpuMemoryDevice> result;
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    const auto comma = line.find(',');
    if (comma == std::string::npos) {
      continue;
    }
    const std::string total = Trim(line.substr(0, comma));
    const std::string free = Trim(line.substr(comma + 1));
    if (!IsNumber(total) || !IsNumber(free)) {
      continue;
    }
    GpuMemoryDevice device;
    device.total_mib = std::stoll(total);
    device.free_mib = std::stoll(free);
    result.push_back(device);
  }
  return result;
}

std::vector<std::string> GpuMemoryPreflight::HostDeviceIds(const std::string& visible_devices) {
  std::vector<long long> ids;
  std::istringstream items(visible_devices);
  std::string item;
  while (std::getline(items, item, ',')) {
    item = Trim(item);
    if (item.empty()) {
      continue;
    }
    if (!IsNumber(item)) {
      return {};
    }
    ids.push_back(std::stoll(item));
  }
  // nvidia-smi in the container lists the GPUs in PCI order, which is also the
  // order of the host ids. Two workers can share one GPU.
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::vector<std::string> result;
  for (const long long id : ids) {
    result.push_back(std::to_string(id));
  }
  return result;
}

std::vector<std::string> GpuMemoryPreflight::DeviceNames(const std::string& visible_devices,
                                                         const std::string& worker_gpu_devices,
                                                         std::size_t device_count) {
  for (const auto& source : {visible_devices, worker_gpu_devices}) {
    auto ids = HostDeviceIds(source);
    if (ids.size() == device_count) {
      return ids;
    }
  }
  std::vector<std::string> result;
  for (std::size_t index = 0; index < device_count; ++index) {
    result.push_back("index " + std::to_string(index));
  }
  return result;
}

std::optional<std::string> GpuMemoryPreflight::FindShortage(
    const std::string& node_name,
    const std::vector<GpuMemoryDevice>& devices,
    const std::vector<long long>& need_mib) {
  std::vector<std::string> shortages;
  for (std::size_t index = 0; index < devices.size() && index < need_mib.size(); ++index) {
    if (need_mib[index] <= 0) {
      continue;
    }
    const auto& device = devices[index];
    const bool share_limits = device.limit_mib > 0 && device.limit_mib < device.free_mib;
    const long long available = share_limits ? device.limit_mib : device.free_mib;
    if (need_mib[index] <= available) {
      continue;
    }
    shortages.push_back(
        "GPU " + device.name + " needs " + std::to_string(need_mib[index]) + " MiB, " +
        (share_limits ? "the plane share is " + std::to_string(available) + " MiB"
                      : std::to_string(available) + " MiB free") +
        ", short " + std::to_string(need_mib[index] - available) + " MiB");
  }
  if (shortages.empty()) {
    return std::nullopt;
  }
  std::string text = "not enough GPU memory for the model on node " + node_name + ": ";
  for (std::size_t index = 0; index < shortages.size(); ++index) {
    text += (index > 0 ? "; " : "") + shortages[index];
  }
  return text;
}

std::vector<std::string> GpuMemoryPreflight::FitArguments(
    const std::vector<std::string>& server_args) {
  static const std::set<std::string> kWithValue = {
      "--model", "-m", "--ctx-size", "-c", "--gpu-layers", "-ngl", "--n-gpu-layers",
      "--parallel", "-np", "--override-tensor", "-ot", "--cache-type-k", "-ctk",
      "--cache-type-v", "-ctv", "--batch-size", "-b", "--ubatch-size", "-ub",
      "--flash-attn", "-fa", "--split-mode", "-sm", "--tensor-split", "-ts",
      "--main-gpu", "-mg", "--n-cpu-moe", "-ncmoe"};
  static const std::set<std::string> kFlags = {
      "--no-kv-offload", "-nkvo", "--swa-full", "--kv-unified", "-kvu", "--cpu-moe", "-cmoe"};
  static const std::set<std::string> kCacheTypes = {
      "--cache-type-k", "-ctk", "--cache-type-v", "-ctv"};
  std::vector<std::string> result;
  for (std::size_t index = 0; index < server_args.size(); ++index) {
    const auto& arg = server_args[index];
    if (kWithValue.contains(arg) && index + 1 < server_args.size()) {
      result.push_back(arg);
      std::string value = server_args[++index];
      // The default llama.cpp does not know the TurboQuant cache types. q4_0
      // has about the same size (demoapp-stage: 37197 MiB estimate, 37106 MiB used).
      if (kCacheTypes.contains(arg) && value.starts_with("turbo")) {
        value = "q4_0";
      }
      result.push_back(value);
    } else if (kFlags.contains(arg)) {
      result.push_back(arg);
    }
  }
  return result;
}

std::optional<std::string> GpuMemoryPreflight::CheckLlamaServer(
    const RuntimeConfig& config,
    const std::vector<std::string>& server_args) {
  const std::string override_path = EnvOrEmpty("NAIM_LLAMA_FIT_PARAMS_BIN");
  const std::string fit_path =
      override_path.empty() ? std::string{"/runtime/bin/llama-fit-params"} : override_path;
  if (!fs::exists(fit_path)) {
    Note("skipped, " + fit_path + " is not in the image");
    return std::nullopt;
  }
  const auto devices = LoadDevices(config);
  if (!devices.has_value()) {
    return std::nullopt;
  }
  // The device order of llama.cpp must be the PCI order of nvidia-smi.
  std::string command = "CUDA_DEVICE_ORDER=PCI_BUS_ID " + ShellQuote(fit_path);
  for (const auto& arg : FitArguments(server_args)) {
    command += " " + ShellQuote(arg);
  }
  command += " --fit-print on 2>/dev/null";
  const auto fit = RunCommand(command);
  auto need = ParseFitPrint(fit.output);
  if (fit.exit_code != 0 || need.empty()) {
    Note("skipped, llama-fit-params gave no estimate (exit " +
         std::to_string(fit.exit_code) + ")");
    return std::nullopt;
  }
  // llama-fit-params sizes only the target. Reserve the full draft file on the
  // first GPU, the default device for a single-GPU replica.
  need.front() += Dflash2DraftReserveMiB(server_args);
  for (std::size_t index = 0; index < need.size() && index < devices->size(); ++index) {
    if (need[index] > 0) {
      need[index] += kMarginMiB;
    }
    const auto& device = (*devices)[index];
    Note("GPU " + device.name + " needs " + std::to_string(need[index]) + " MiB, free " +
         std::to_string(device.free_mib) + " MiB" +
         (device.limit_mib > 0 ? ", plane share " + std::to_string(device.limit_mib) + " MiB"
                               : std::string{}));
  }
  return FindShortage(NodeName(), *devices, need);
}

std::optional<std::string> GpuMemoryPreflight::CheckVllm(const RuntimeConfig& config) {
  // With kv_cache_memory_bytes, vLLM does not use gpu_memory_utilization.
  if (config.kv_cache_memory_bytes > 0 || config.gpu_memory_utilization <= 0.0) {
    return std::nullopt;
  }
  const auto devices = LoadDevices(config);
  if (!devices.has_value()) {
    return std::nullopt;
  }
  // vLLM takes gpu_memory_utilization of the total memory of each of its GPUs.
  std::vector<long long> need;
  for (const auto& device : *devices) {
    need.push_back(static_cast<long long>(
        config.gpu_memory_utilization * static_cast<double>(device.total_mib)));
    Note("GPU " + device.name + " needs " + std::to_string(need.back()) + " MiB, free " +
         std::to_string(device.free_mib) + " MiB");
  }
  return FindShortage(NodeName(), *devices, need);
}

}  // namespace naim::infer
