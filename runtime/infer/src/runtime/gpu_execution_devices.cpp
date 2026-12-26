#include "naim/runtime/infer/runtime/gpu_execution_devices.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <memory>

#include <dlfcn.h>

#include "naim/security/crypto_utils.h"

namespace naim::infer {
namespace {

bool UsesCuda(pid_t worker_pid, const std::string& backend) {
  // An RPC worker may also use devices on other nodes.
  const char* rpc = std::getenv("LLAMA_ARG_RPC");
  if (rpc && *rpc) return false;
  if (backend == "cuda") return true;
  if (backend != "auto") return false;

  // Packaged workers can choose their backend at runtime. Accept CUDA
  // visibility only when the child loaded the CUDA backend and no
  // alternative GPU backend is visible.
  std::ifstream maps("/proc/" + std::to_string(worker_pid) + "/maps");
  bool cuda_loaded = false;
  std::string line;
  while (std::getline(maps, line)) {
    if (line.contains("libggml-vulkan.so") || line.contains("libggml-hip.so") ||
        line.contains("libggml-sycl.so")) {
      return false;
    }
    cuda_loaded = cuda_loaded || line.contains("libggml-cuda.so");
  }
  return cuda_loaded;
}

bool IsPhysicalGpuUuid(const std::string& id) {
  if (!id.starts_with("GPU-") || id.size() != 40) return false;
  for (std::size_t index = 4; index < id.size(); ++index) {
    if (index == 12 || index == 17 || index == 22 || index == 27) {
      if (id[index] != '-') return false;
    } else if (std::isxdigit(static_cast<unsigned char>(id[index])) == 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::vector<std::string> DiscoverCudaExecutionDevices(pid_t worker_pid,
                                                      const std::string& gpu_backend) {
  if (!UsesCuda(worker_pid, gpu_backend)) return {};

  // Use the NVIDIA driver ABI dynamically so CPU and other GPU runtimes
  // can start on systems without CUDA/NVML.
  const auto close_library = [](void* handle) { dlclose(handle); };
  const std::unique_ptr<void, decltype(close_library)> cuda(
      dlopen("libcuda.so.1", RTLD_LOCAL | RTLD_NOW), close_library);
  const std::unique_ptr<void, decltype(close_library)> nvml(
      dlopen("libnvidia-ml.so.1", RTLD_LOCAL | RTLD_NOW), close_library);
  if (!cuda || !nvml) return {};
  const auto cu_init = reinterpret_cast<int (*)(unsigned int)>(
      dlsym(cuda.get(), "cuInit"));
  const auto cu_device_get_count = reinterpret_cast<int (*)(int*)>(
      dlsym(cuda.get(), "cuDeviceGetCount"));
  const auto cu_device_get = reinterpret_cast<int (*)(int*, int)>(
      dlsym(cuda.get(), "cuDeviceGet"));
  const auto cu_device_get_pci_bus_id = reinterpret_cast<int (*)(char*, int, int)>(
      dlsym(cuda.get(), "cuDeviceGetPCIBusId"));

  // nvmlDevice_t is an opaque pointer. A lookup by PCI bus ID returns
  // the physical device even when CUDA enumerates logical partitions.
  using NvmlDevice = struct nvmlDevice_st*;
  const auto nvml_init = reinterpret_cast<int (*)()>(dlsym(nvml.get(), "nvmlInit_v2"));
  const auto nvml_shutdown = reinterpret_cast<int (*)()>(dlsym(nvml.get(), "nvmlShutdown"));
  const auto nvml_get_handle = reinterpret_cast<int (*)(const char*, NvmlDevice*)>(
      dlsym(nvml.get(), "nvmlDeviceGetHandleByPciBusId_v2"));
  const auto nvml_get_uuid = reinterpret_cast<int (*)(NvmlDevice, char*, unsigned int)>(
      dlsym(nvml.get(), "nvmlDeviceGetUUID"));
  if (!cu_init || !cu_device_get_count || !cu_device_get || !cu_device_get_pci_bus_id ||
      !nvml_init || !nvml_shutdown || !nvml_get_handle || !nvml_get_uuid) {
    return {};
  }

  int count = 0;
  if (cu_init(0) != 0 || cu_device_get_count(&count) != 0 ||
      count < 1 || count > 128 || nvml_init() != 0) {
    return {};
  }
  struct ShutdownNvml {
    int (*shutdown)();
    ~ShutdownNvml() { shutdown(); }
  } guard{nvml_shutdown};

  std::vector<std::string> ids;
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    int cuda_device = 0;
    NvmlDevice physical = nullptr;
    std::array<char, 32> pci_bus_id{};
    std::array<char, 96> uuid{};
    if (cu_device_get(&cuda_device, ordinal) != 0 ||
        cu_device_get_pci_bus_id(pci_bus_id.data(), static_cast<int>(pci_bus_id.size()),
                                 cuda_device) != 0 ||
        nvml_get_handle(pci_bus_id.data(), &physical) != 0 ||
        nvml_get_uuid(physical, uuid.data(), static_cast<unsigned int>(uuid.size())) != 0) {
      return {};
    }
    const auto end = std::find(uuid.begin(), uuid.end(), '\0');
    std::string id(uuid.begin(), end);
    if (!IsPhysicalGpuUuid(id)) return {};
    std::transform(id.begin(), id.end(), id.begin(), [](unsigned char ch) {
      return static_cast<char>(std::tolower(ch));
    });
    // The health protocol needs stable equality, not raw GPU serials.
    ids.push_back(naim::ComputeSha256Hex(id));
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

}  // namespace naim::infer
