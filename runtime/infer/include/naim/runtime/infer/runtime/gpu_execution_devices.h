#pragma once

#include <string>
#include <vector>

#include <sys/types.h>

namespace naim::infer {

// Discover the physical devices visible to the CUDA worker. An empty set
// means the device group cannot be established.
std::vector<std::string> DiscoverCudaExecutionDevices(pid_t worker_pid,
                                                      const std::string& gpu_backend);

}  // namespace naim::infer
