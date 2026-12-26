cmake_minimum_required(VERSION 3.22)

option(CCACHE_ENABLED "Enable ccache support to improve build speed" ON)

option(NAIM_SKIP_VCPKG_TOOLCHAIN "Skip automatic vcpkg toolchain detection" OFF)
set(NAIM_CUDA_NVCC_JOBS "1" CACHE STRING
    "Maximum number of concurrent nvcc compile jobs for ggml-cuda when using Ninja")
option(NAIM_ENABLE_LLAMA_RUNTIME
       "Configure llama.cpp and inference runtime targets"
       ON)
option(NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING
       "Build the optional NAIM scheduling patch for llama.cpp b13710"
       OFF)
option(NAIM_LLAMA_CPP_DRAFT_COMPUTE
       "Enable the experimental b13710 radix and draft selector patch"
       OFF)
option(NAIM_LLAMA_CPP_DRAFT_GPU
       "Build optional b13710 fused draft convolution and GPU path selection"
       OFF)
option(NAIM_LLAMA_CPP_MMQ_PREFILL
       "Build optional b13710 full-tile prefill kernels for SM 120 and SM 121"
       OFF)
if(NAIM_LLAMA_CPP_MMQ_PREFILL AND NOT NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING)
  message(FATAL_ERROR "NAIM_LLAMA_CPP_MMQ_PREFILL requires NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING.")
endif()
option(NAIM_LLAMA_CPP_MMQ_STORE
       "Build experimental b13710 SM120 dense Q8_0 direct stores"
       OFF)
if(NAIM_LLAMA_CPP_DRAFT_GPU AND NOT NAIM_LLAMA_CPP_DRAFT_COMPUTE)
  message(FATAL_ERROR "NAIM_LLAMA_CPP_DRAFT_GPU requires NAIM_LLAMA_CPP_DRAFT_COMPUTE.")
endif()
if(NAIM_LLAMA_CPP_MMQ_STORE AND NOT NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING)
  message(FATAL_ERROR "NAIM_LLAMA_CPP_MMQ_STORE requires NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING.")
endif()
if(NAIM_LLAMA_CPP_DRAFT_COMPUTE AND NOT NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING)
  message(FATAL_ERROR "NAIM_LLAMA_CPP_DRAFT_COMPUTE requires NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING.")
endif()
if(NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING AND NOT NAIM_ENABLE_LLAMA_RUNTIME)
  message(FATAL_ERROR "NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING requires NAIM_ENABLE_LLAMA_RUNTIME.")
endif()
option(NAIM_ENABLE_TESTS "Build tests" ON)
if(NAIM_ENABLE_TESTS)
  # Root scope so CTestTestfile.cmake is generated at the build root with
  # subdirs() references to every test-bearing directory.
  enable_testing()
endif()

option(NAIM_BACKEND_AUTO_DETECT
       "Auto-detect a GPU backend when no backend was explicitly selected"
       ON)
option(NAIM_ENABLE_CUDA "Build llama.cpp runtime with CUDA backend" OFF)
option(NAIM_ENABLE_VULKAN "Build llama.cpp runtime with Vulkan backend" OFF)
option(NAIM_ENABLE_ROCM "Build llama.cpp runtime with ROCm backend" OFF)

set(_naim_cef_default OFF)
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
  set(_naim_cef_default ON)
endif()
option(NAIM_ENABLE_CEF_BROWSING "Enable CEF-backed browsing runtime support" ${_naim_cef_default})
option(NAIM_ENABLE_VOICE_MODULE
       "Configure whisper.cpp-backed Voice Listener runtime target"
       ON)
set(NAIM_CEF_DOWNLOAD_SHA256 "" CACHE STRING "SHA256 of the pinned CEF archive")
set(NAIM_CEF_ROOT "" CACHE PATH "Path to an unpacked CEF binary distribution")
set(NAIM_CEF_DOWNLOAD_URL "" CACHE STRING "Optional URL to a CEF binary distribution archive")

if (CCACHE_ENABLED)
    include(cmake/ccache.cmake)
endif()

include(cmake/GIT.cmake)
updateGitVars()
cleanConfiguredFiles()

if(DEFINED VCPKG_INSTALLED_DIR AND DEFINED VCPKG_TARGET_TRIPLET)
  list(PREPEND CMAKE_PREFIX_PATH "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}")
  if(NOT DEFINED _VCPKG_INSTALLED_DIR)
    set(_VCPKG_INSTALLED_DIR "${VCPKG_INSTALLED_DIR}")
  endif()
endif()

if(NOT DEFINED CMAKE_DISABLE_FIND_PACKAGE_ICU)
  set(CMAKE_DISABLE_FIND_PACKAGE_ICU TRUE)
endif()

if(NOT NAIM_SKIP_VCPKG_TOOLCHAIN AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
  set(_naim_vcpkg_candidates
      "$ENV{VCPKG_ROOT}"
      "${CMAKE_CURRENT_SOURCE_DIR}/.tools/vcpkg"
      "/mnt/d/example/tools/vcpkg"
      "$ENV{HOME}/vcpkg")

  find_program(_naim_vcpkg_executable NAMES vcpkg)
  if(_naim_vcpkg_executable)
    get_filename_component(_naim_vcpkg_bin_dir "${_naim_vcpkg_executable}" DIRECTORY)
    get_filename_component(_naim_vcpkg_root_from_path "${_naim_vcpkg_bin_dir}" DIRECTORY)
    list(APPEND _naim_vcpkg_candidates "${_naim_vcpkg_root_from_path}")
  endif()

  foreach(_naim_vcpkg_root IN LISTS _naim_vcpkg_candidates)
    if(_naim_vcpkg_root AND EXISTS "${_naim_vcpkg_root}/scripts/buildsystems/vcpkg.cmake")
      set(
        CMAKE_TOOLCHAIN_FILE
        "${_naim_vcpkg_root}/scripts/buildsystems/vcpkg.cmake"
        CACHE STRING "Vcpkg toolchain file"
      )
      message(STATUS "Using vcpkg toolchain: ${CMAKE_TOOLCHAIN_FILE}")
      break()
    endif()
  endforeach()

  unset(_naim_vcpkg_candidates)
  unset(_naim_vcpkg_executable CACHE)
  unset(_naim_vcpkg_bin_dir)
  unset(_naim_vcpkg_root)
  unset(_naim_vcpkg_root_from_path)
endif()

project(
  naim-node
  VERSION 0.1.${GIT_COMMIT_COUNT}
  LANGUAGES CXX
)
include(cmake/runtime-library-paths.cmake)

find_package(Threads REQUIRED)

include(cmake/NaimWarnings.cmake)
include(cmake/NaimCEF.cmake)
include(cmake/NaimPackage.cmake)

if(MSVC)
  add_compile_options(/utf-8 /bigobj)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")


# Build-control data only: CMake selects the base image and the runtime
# backend. All apt/pip package lists live in runtime/*/Dockerfile.in.
# The default matches the 24.04 base shared by the ROCm/CUDA vendor images;
# environments that build artifacts on a newer ubuntu (e.g. the x64 26.04
# release) override DOCKER_BASE_IMAGE.
set(DOCKER_BASE_IMAGE "ubuntu:24.04" CACHE STRING "Base image matching the artifact build environment")
set(DOCKER_GPU_BASE_IMAGE "${DOCKER_BASE_IMAGE}")
set(NAIM_EXTRA_DEPENDS_LIB "")
set(NAIM_RUNTIME_BACKEND "cpu")
set(NAIM_VOICE_MAKER_REQUIRED_DEVICE "cpu")

# Select one implementation. Conflicting flags must not silently choose CUDA.
set(_naim_gpu_backends "")
foreach(_naim_flag NAIM_ENABLE_CUDA NAIM_ENABLE_ROCM NAIM_ENABLE_VULKAN)
  if(${_naim_flag})
    list(APPEND _naim_gpu_backends "${_naim_flag}")
  endif()
endforeach()
list(LENGTH _naim_gpu_backends _naim_gpu_backend_count)
if(_naim_gpu_backend_count GREATER 1)
  message(FATAL_ERROR "Select only one NAIM GPU backend: CUDA, ROCm or Vulkan.")
endif()

if(NAIM_ENABLE_LLAMA_RUNTIME)
  include(FetchContent)

  set(NAIM_LLAMA_CPP_GIT_REPOSITORY "https://github.com/ggml-org/llama.cpp.git" CACHE STRING
      "llama.cpp repository of NAIM_LLAMA_CPP_GIT_TAG. A hardware-specific build can pin a fork, for example the Strix Halo Vulkan build (docs: runtime/infer/draft-vocab/README.md)")
  set(NAIM_LLAMA_CPP_GIT_TAG "5090ef2882aa8c665218b633b840ef48afd186c0" CACHE STRING
      "Pinned llama.cpp revision used for naim runtime binaries")
  set(NAIM_LLAMA_CPP_SOURCE_DIR "" CACHE PATH
      "Optional local llama.cpp source directory override for naim runtime binaries")

  if(DEFINED BUILD_SHARED_LIBS)
    set(_naim_saved_build_shared_libs "${BUILD_SHARED_LIBS}")
    set(_naim_restore_build_shared_libs ON)
  else()
    set(_naim_restore_build_shared_libs OFF)
  endif()

  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build static llama.cpp for naim runtime binaries" FORCE)
  set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
  set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
  set(LLAMA_USE_SYSTEM_GGML OFF CACHE BOOL "" FORCE)
  set(GGML_RPC OFF CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_HIP OFF CACHE BOOL "" FORCE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  set(GGML_VULKAN OFF CACHE BOOL "" FORCE)

  if(NAIM_BACKEND_AUTO_DETECT AND NOT NAIM_ENABLE_CUDA AND NOT NAIM_ENABLE_VULKAN AND NOT NAIM_ENABLE_ROCM)
    # --- Auto-detection logic ---
    message(STATUS "Detecting available GPU hardware...")

    # 1. Check for CUDA (NVIDIA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(NAIM_ENABLE_CUDA ON)
        message(STATUS "Result: NVIDIA CUDA detected and enabled.")

    # 2. Check for ROCm / HIP (AMD)
    else()
      # Looking for rocminfo to test installed rocm libraryes
      find_program(ROCMINFO_EXECUTABLE NAMES rocminfo)
      if(ROCMINFO_EXECUTABLE)
        # run info procees to get info about available devices (use rocm only if GPU is exists)
        execute_process(
          COMMAND ${ROCMINFO_EXECUTABLE}
          RESULT_VARIABLE ROCMINFO_RESULT
          OUTPUT_VARIABLE ROCMINFO_OUTPUT
          ERROR_VARIABLE ROCMINFO_ERROR
          OUTPUT_STRIP_TRAILING_WHITESPACE
        )

        if(ROCMINFO_RESULT EQUAL 0 AND ROCMINFO_OUTPUT MATCHES "Marketing Name:.*AMD")
          set(NAIM_ENABLE_ROCM ON)
          message(STATUS "Result: ROCm environment and AMD GPU successfully verified via rocminfo.")
        else()
          message(STATUS "rocminfo found, but no active AMD GPU detected or driver issue present.")
        endif()
      endif()

    # 3. Check for Vulkan (Universal fallback for Intel/AMD/NVIDIA)
      if(NOT NAIM_ENABLE_ROCM)
          find_package(Vulkan QUIET COMPONENTS glslc)
          if(Vulkan_FOUND)
              set(NAIM_ENABLE_VULKAN ON)
              message(STATUS "Result: Vulkan detected and enabled.")
          else()
              message(WARNING "Result: No supported GPU backend detected. Falling back to CPU.")
          endif()
      endif()
    endif()

  endif()

  if(NAIM_ENABLE_CUDA)
    # llama.cpp needs Blackwell FP4/MXFP4 kernels to be compiled for the
    # architecture-specific 12Xa targets. CMake's native CUDA detection reports
    # RTX PRO 6000 Blackwell as plain sm_120, which makes ptxas reject those
    # kernels. Keep native detection opt-in and let llama.cpp choose its supported
    # explicit CUDA architecture list by default. For host-specific images, set
    # NAIM_CUDA_ARCHITECTURES explicitly, for example 120a-real on buildhost.
    set(NAIM_CUDA_ARCHITECTURES "" CACHE STRING
        "Explicit CUDA architectures for ggml-cuda builds; empty lets llama.cpp choose defaults")
    option(NAIM_CUDA_NATIVE "Prefer native CUDA architectures for ggml-cuda builds" OFF)
    if(NAIM_CUDA_ARCHITECTURES)
      set(NAIM_CUDA_NATIVE OFF CACHE BOOL "" FORCE)
      set(CMAKE_CUDA_ARCHITECTURES
          "${NAIM_CUDA_ARCHITECTURES}"
          CACHE STRING "Explicit CUDA architectures for naim ggml-cuda builds" FORCE)
    endif()
    set(GGML_NATIVE ${NAIM_CUDA_NATIVE} CACHE BOOL "" FORCE)

    if(NOT DEFINED CUDAToolkit_ROOT OR "${CUDAToolkit_ROOT}" STREQUAL "")
      set(_naim_cuda_root_candidates
          "$ENV{CUDA_TOOLKIT_ROOT_DIR}"
          "$ENV{CUDA_HOME}"
          "$ENV{CUDA_PATH}"
          "/usr/local/cuda-13.1"
          "/usr/local/cuda"
          "/usr/local/cuda-13.2"
          "/usr/local/cuda-13.0"
          "/usr/local/cuda-12.9"
          "/usr/local/cuda-12.8"
          "/usr/local/cuda-12.7"
          "/usr/local/cuda-12.6"
          "/usr/local/cuda-12.5"
          "/usr/local/cuda-12.4"
          "/usr/local/cuda-12.3"
          "/usr/local/cuda-12.2"
          "/usr/local/cuda-12.1"
          "/usr/local/cuda-12.0"
          "/usr/lib/nvidia-cuda-toolkit")

      find_program(_naim_nvcc_executable NAMES nvcc)
      if(_naim_nvcc_executable)
        get_filename_component(_naim_nvcc_bin_dir "${_naim_nvcc_executable}" DIRECTORY)
        get_filename_component(_naim_nvcc_root_from_path "${_naim_nvcc_bin_dir}" DIRECTORY)
        list(PREPEND _naim_cuda_root_candidates "${_naim_nvcc_root_from_path}")
      endif()

      foreach(_naim_cuda_root IN LISTS _naim_cuda_root_candidates)
        if(_naim_cuda_root AND EXISTS "${_naim_cuda_root}/include/cuda_runtime.h")
          set(CUDAToolkit_ROOT "${_naim_cuda_root}" CACHE PATH "Detected CUDA toolkit root")
          if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "${_naim_cuda_root}/bin/nvcc")
            set(CMAKE_CUDA_COMPILER
                "${_naim_cuda_root}/bin/nvcc"
                CACHE FILEPATH "Detected CUDA compiler")
          endif()
          message(STATUS "Using detected CUDA toolkit: ${CUDAToolkit_ROOT}")
          break()
        endif()
      endforeach()

      unset(_naim_cuda_root_candidates)
      unset(_naim_nvcc_executable CACHE)
      unset(_naim_nvcc_bin_dir)
      unset(_naim_nvcc_root_from_path)
      unset(_naim_cuda_root)
    endif()

    set(_naim_cuda_available OFF)
    if(DEFINED CUDAToolkit_ROOT AND EXISTS "${CUDAToolkit_ROOT}/include/cuda_runtime.h")
      set(_naim_cuda_available ON)
    elseif(DEFINED CMAKE_CUDA_COMPILER)
      get_filename_component(_naim_cuda_bin_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
      get_filename_component(_naim_cuda_root_from_compiler "${_naim_cuda_bin_dir}" DIRECTORY)
      if(EXISTS "${_naim_cuda_root_from_compiler}/include/cuda_runtime.h")
        set(_naim_cuda_available ON)
      endif()
    endif()
    if(NOT _naim_cuda_available)
      message(FATAL_ERROR
        "CUDA toolkit is required for naim-node inference runtime builds. "
        "Provide CUDAToolkit_ROOT or CMAKE_CUDA_COMPILER so GGML_CUDA can be enabled, "
        "or configure with -DNAIM_ENABLE_CUDA=OFF.")
    endif()
    set(GGML_CUDA ON CACHE BOOL "" FORCE)

    message(STATUS "Naim runtime: CUDA")
    message(STATUS "Naim CUDA native architectures: ${NAIM_CUDA_NATIVE}")
    message(STATUS "Naim CUDA explicit architectures: ${NAIM_CUDA_ARCHITECTURES}")
    add_definitions(-DNAIM_RUNTIME_CUDA)
    set(DOCKER_GPU_BASE_IMAGE "nvidia/cuda:13.0.1-runtime-ubuntu24.04")
    set(NAIM_RUNTIME_BACKEND "cuda")
    set(NAIM_VOICE_MAKER_REQUIRED_DEVICE "cuda")

  elseif(NAIM_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    find_package(SPIRV-Headers CONFIG REQUIRED)
    message(STATUS "Vulkan Found: ${Vulkan_FOUND}")
    message(STATUS "Vulkan Include: ${Vulkan_INCLUDE_DIRS}")
    message(STATUS "Vulkan Libraries: ${Vulkan_LIBRARIES}")

    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    message(STATUS "Naim runtime: VULKAN")
    add_definitions(-DNAIM_RUNTIME_VULKAN)

    set(NAIM_EXTRA_DEPENDS_LIB Vulkan::Vulkan)
    set(NAIM_RUNTIME_BACKEND "vulkan")
    # Vulkan behaves like the other GPU backends: every runtime image line
    # shares the 24.04 base of the artifact build environment. The Vulkan
    # toolchain is not baked into the base; gpu-base installs libvulkan/mesa
    # itself.
    set(NAIM_VULKAN_BASE_IMAGE "ubuntu:24.04" CACHE STRING "Vulkan base matching the artifact build environment")
    set(DOCKER_GPU_BASE_IMAGE "${NAIM_VULKAN_BASE_IMAGE}")
    set(DOCKER_BASE_IMAGE "${NAIM_VULKAN_BASE_IMAGE}")
    # PyTorch has no Vulkan backend: vLLM, Voice Maker and Training resolve to
    # CPU dependencies in the Dockerfiles.
    set(NAIM_VOICE_MAKER_REQUIRED_DEVICE "cpu")
    message(STATUS "Vulkan supports native inference; PyTorch components (vLLM, Voice Maker, Training) use CPU dependencies.")

  elseif(NAIM_ENABLE_ROCM)

    # ROCm installs its CMake packages under its own prefix, which is not a
    # default search path (rocm/dev images and host packages: /opt/rocm).
    if(DEFINED ENV{ROCM_PATH})
      list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
    # Hostd GPU telemetry uses AMD SMI (amd_smi/amdsmi.h).
    find_package(amd_smi REQUIRED)

    set(GGML_HIP ON CACHE BOOL "" FORCE)
    # gfx1151: Radeon 8060S/8050S iGPU of Ryzen AI Max (Strix Halo).
    set(AMDGPU_TARGETS "gfx1030;gfx1100;gfx1101;gfx1102;gfx1151;gfx1200;gfx1201"
        CACHE STRING "AMD GPU architectures for the HIP runtime")
    # 7.2.4: the 7.1.1 HSA runtime stops with a segmentation fault on a
    # Strix Halo APU (gfx1151) with a Linux 7.0 kernel.
    set(NAIM_ROCM_BASE_IMAGE "rocm/dev-ubuntu-24.04:7.2.4-complete"
        CACHE STRING "ROCm base matching the HIP artifact build environment")
    set(DOCKER_GPU_BASE_IMAGE "${NAIM_ROCM_BASE_IMAGE}")
    # The non-GPU image line (skills, interaction, ...) keeps the
    # 24.04 default, matching the ROCm build environment.

    message(STATUS "Naim runtime: ROCm")
    add_definitions(-DNAIM_RUNTIME_ROCM)

    set(NAIM_EXTRA_DEPENDS_LIB amd_smi)
    set(NAIM_RUNTIME_BACKEND "rocm")
    set(NAIM_VOICE_MAKER_REQUIRED_DEVICE "rocm")

  else()
    # choose backed depends of the envirement

    message(STATUS "Naim runtime: NONE")
    add_definitions(-DNAIM_RUNTIME_NONE)
  endif()

  message(STATUS "Voice Maker runtime backend: ${NAIM_RUNTIME_BACKEND}")
  message(STATUS "Voice Maker required device: ${NAIM_VOICE_MAKER_REQUIRED_DEVICE}")

  # Every backend receives the full Dockerfile set; per-backend package
  # selection lives in the Dockerfile.in files themselves (Vulkan resolves to
  # CPU dependencies where no Vulkan package exists).
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/base/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/gpu-base/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/infer/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vllm-deps/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vllm/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/worker/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/training-deps/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/maglev-service/Dockerfile")
  configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/connector-server/Dockerfile")

  set(_naim_llama_populate_args "")
  if(NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING)
    # Fetch the source without adding its CMakeLists.txt.
    list(APPEND _naim_llama_populate_args SOURCE_SUBDIR .naim-source-only)
  endif()
  if(NAIM_LLAMA_CPP_SOURCE_DIR AND EXISTS "${NAIM_LLAMA_CPP_SOURCE_DIR}/CMakeLists.txt")
    FetchContent_Declare(
      llama_cpp
      SOURCE_DIR "${NAIM_LLAMA_CPP_SOURCE_DIR}"
      ${_naim_llama_populate_args}
    )
  else()
    FetchContent_Declare(
      llama_cpp
      GIT_REPOSITORY ${NAIM_LLAMA_CPP_GIT_REPOSITORY}
      GIT_TAG ${NAIM_LLAMA_CPP_GIT_TAG}
      GIT_SHALLOW TRUE
      GIT_PROGRESS TRUE
      ${_naim_llama_populate_args}
    )
  endif()
  FetchContent_MakeAvailable(llama_cpp)

  if(NAIM_LLAMA_CPP_ADAPTIVE_SCHEDULING)
    include(cmake/NaimLlamaAdaptiveScheduling.cmake)
    naim_stage_llama_adaptive_scheduling("${llama_cpp_SOURCE_DIR}" llama_cpp_SOURCE_DIR)
    add_subdirectory("${llama_cpp_SOURCE_DIR}" "${llama_cpp_BINARY_DIR}")
    if(TARGET server-context AND CMAKE_DL_LIBS)
      # The optional GPU load probe resolves NVML at runtime.
      target_link_libraries(server-context PRIVATE ${CMAKE_DL_LIBS})
    endif()

    if(NAIM_ENABLE_TESTS)
      add_executable(naim-llama-adaptive-scheduling-tests
        "${llama_cpp_SOURCE_DIR}/tests/test-server-adaptive-scheduling.cpp")
      naim_enable_strict_warnings(naim-llama-adaptive-scheduling-tests)
      add_test(NAME infer-llama-adaptive-scheduling COMMAND naim-llama-adaptive-scheduling-tests)
    endif()
  endif()
  if(TARGET ggml-vulkan)
    # The pinned backend finds these headers but does not attach their include path.
    target_link_libraries(ggml-vulkan PRIVATE SPIRV-Headers::SPIRV-Headers)
  endif()

  # HIP builds only in Release mode: the pinned ggml-hip Debug flags
  # (-Xarch_device -O2) are rejected by the ROCm 7.1 clang.
  if (TARGET ggml-hip)
      target_compile_options(ggml-hip PRIVATE -O3 -g0)
      # The static HIP objects link into PIE executables (llama-server).
      set_property(TARGET ggml-hip PROPERTY POSITION_INDEPENDENT_CODE ON)
  endif()

  # llama.cpp is an external dependency and should not inherit NAIM's C++23
  # requirement. Current pinned llama.cpp T5 graph specializations are accepted
  # by Apple clang under C++20 but rejected under C++23.
  foreach(_naim_llama_cpp_target
      llama
      llama-common
      llama-gguf
      llama-llava
      llama-minicpmv
      llama-server)
    if(TARGET ${_naim_llama_cpp_target})
      set_property(TARGET ${_naim_llama_cpp_target} PROPERTY CXX_STANDARD 20)
      set_property(TARGET ${_naim_llama_cpp_target} PROPERTY CXX_STANDARD_REQUIRED ON)
      set_property(TARGET ${_naim_llama_cpp_target} PROPERTY CXX_EXTENSIONS OFF)
    endif()
  endforeach()

  if(NAIM_ENABLE_CUDA AND TARGET ggml-cuda AND CMAKE_GENERATOR STREQUAL "Ninja")
    if(NAIM_CUDA_NVCC_JOBS MATCHES "^[1-9][0-9]*$")
      set_property(GLOBAL APPEND PROPERTY JOB_POOLS "naim_cuda_pool=${NAIM_CUDA_NVCC_JOBS}")
      set_property(TARGET ggml-cuda PROPERTY JOB_POOL_COMPILE naim_cuda_pool)
      message(STATUS "Using ggml-cuda compile pool size: ${NAIM_CUDA_NVCC_JOBS}")
    else()
      message(WARNING
        "NAIM_CUDA_NVCC_JOBS='${NAIM_CUDA_NVCC_JOBS}' is not a positive integer; "
        "ggml-cuda will use the default global compile pool")
    endif()
  endif()

  if(_naim_restore_build_shared_libs)
    set(BUILD_SHARED_LIBS "${_naim_saved_build_shared_libs}" CACHE BOOL "Build shared libs" FORCE)
  else()
    unset(BUILD_SHARED_LIBS CACHE)
  endif()
endif()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/naim-runtime-backend.txt" "${NAIM_RUNTIME_BACKEND}\n")

# The llama block above sets the runtime backend macro with add_definitions.
# Public headers of Naim::Host read this macro. The installed package gives it
# to consumers.
set(NAIM_RUNTIME_BACKEND_DEFINITION "")
if(NAIM_ENABLE_LLAMA_RUNTIME)
  if(NAIM_RUNTIME_BACKEND STREQUAL "cpu")
    set(NAIM_RUNTIME_BACKEND_DEFINITION NAIM_RUNTIME_NONE)
  else()
    string(TOUPPER "NAIM_RUNTIME_${NAIM_RUNTIME_BACKEND}" NAIM_RUNTIME_BACKEND_DEFINITION)
  endif()
endif()

find_package(Boost REQUIRED COMPONENTS json regex)
find_package(unofficial-sqlite3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
set(NAIM_CPP_HTTPLIB_GIT_TAG "v0.26.0" CACHE STRING
    "Pinned cpp-httplib release used by NAIM HTTP transports and voice runtime")
set(NAIM_CPP_HTTPLIB_SOURCE_DIR "" CACHE PATH
    "Optional prepared cpp-httplib source directory for mirrored CI builds")
include(FetchContent)
if(NAIM_CPP_HTTPLIB_SOURCE_DIR)
  if(NOT EXISTS "${NAIM_CPP_HTTPLIB_SOURCE_DIR}/httplib.h")
    message(FATAL_ERROR "Prepared cpp-httplib source has no httplib.h")
  endif()
  FetchContent_Declare(naim_http_decoder SOURCE_DIR "${NAIM_CPP_HTTPLIB_SOURCE_DIR}"
    SOURCE_SUBDIR naim-header-only)
else()
  FetchContent_Declare(naim_http_decoder
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG ${NAIM_CPP_HTTPLIB_GIT_TAG} GIT_SHALLOW TRUE
    SOURCE_SUBDIR naim-header-only)
endif()
FetchContent_MakeAvailable(naim_http_decoder)
add_library(naim-http-decoder-headers INTERFACE)
target_include_directories(naim-http-decoder-headers INTERFACE "${naim_http_decoder_SOURCE_DIR}")
find_package(nlohmann_json_schema_validator CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)
if(WIN32)
  find_package(reproc CONFIG REQUIRED)
  find_package(reproc++ CONFIG REQUIRED)
endif()
find_package(CURL REQUIRED)
set(_naim_disable_find_package_icu "${CMAKE_DISABLE_FIND_PACKAGE_ICU}")
set(CMAKE_DISABLE_FIND_PACKAGE_ICU FALSE)
find_package(ICU REQUIRED COMPONENTS uc)
set(CMAKE_DISABLE_FIND_PACKAGE_ICU "${_naim_disable_find_package_icu}")
if(NOT TARGET OpenSSL::Crypto AND OPENSSL_CRYPTO_LIBRARY)
  add_library(OpenSSL::Crypto UNKNOWN IMPORTED)
  set_target_properties(OpenSSL::Crypto PROPERTIES
    IMPORTED_LOCATION "${OPENSSL_CRYPTO_LIBRARY}"
  )
  if(OPENSSL_INCLUDE_DIR AND EXISTS "${OPENSSL_INCLUDE_DIR}")
    set_target_properties(OpenSSL::Crypto PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${OPENSSL_INCLUDE_DIR}"
    )
  endif()
endif()
find_package(RocksDB CONFIG REQUIRED)
find_package(unofficial-sodium CONFIG REQUIRED)
find_package(zstd CONFIG REQUIRED)
find_package(LibArchive REQUIRED)
naim_configure_cef_support()

# The built-in catalog and downloadable archive share the same maintained text.
set(NAIM_MCP_SKILL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/runtime/common/skills/naim-mcp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${NAIM_MCP_SKILL_ROOT}/SKILL.md"
  "${NAIM_MCP_SKILL_ROOT}/references/training.md")
file(READ "${NAIM_MCP_SKILL_ROOT}/SKILL.md" NAIM_MCP_SKILL_CONTENT)
file(READ "${NAIM_MCP_SKILL_ROOT}/references/training.md" NAIM_MCP_TRAINING_CONTENT)
# Skills Factory stores one content field, so resolve the archive reference here.
string(REPLACE "[training.md](references/training.md)" "the Training graphs section below"
  NAIM_MCP_SKILL_CONTENT "${NAIM_MCP_SKILL_CONTENT}")
configure_file(control/templates/mcp_common_skill.h.in
  "${CMAKE_CURRENT_BINARY_DIR}/generated/naim/control/skills/mcp_common_skill.h" @ONLY)


# ---------------------------------------------------------------------------
# Module build tree
# ---------------------------------------------------------------------------
# Every logical module is a CMake subdirectory that defines its own libraries
# and executables. Production code is compiled exactly once into a module
# library (static by default; shared when -DBUILD_SHARED_LIBS=ON is passed)
# and the executables only link it. The dependency tree is:
#
#   naim-common (types, state, planning, storage)
#   ├─ naim-http (HTTP types, client transport, server support)
#   |   ├─ naim-control (domain services of the control node)
#   |   |   ├─ naim-api (router, HTTP handlers, MCP endpoint)
#   |   |   └─ naim-interaction-runtime ─> naim-interactiond (exe)
#   |   ├─ naim-server-connector-core > naim-server-connector (exe)
#   |   ├─ naim-webgateway-runtime  ─> naim-webgatewayd (exe)
#   |   ├─ naim-knowledge-runtime   ─> naim-knowledged (exe)
#   |   ├─ naim-office-runtime      ─> naim-officed (exe)
#   |   └─ naim-skills-runtime      ─> naim-skillsd (exe)
#   ├─ naim-hostd-core (the node agent)
#   |   └─ naim-launcher-core (installation and services of a node)
#   ├─ naim-infer-runtime (llama) ─── naim-inferctl (exe)
#   ├─ naim-plane-link (exe, no llama: plane link relay)
#   └─ naim-worker-runtime (llama) └─ naim-workerd (exe)
#
# naim-operations (the operation registry) has no NAIM dependency; naim-api
# and naim-client (the client of the HTTP API) link it. The program naim-cli has its
# own repository and uses the installed package.
#
# naim-tests compiles only *_tests.cpp sources and links the module libraries.

add_subdirectory(common)
add_subdirectory(http)
add_subdirectory(control)
add_subdirectory(operations)
add_subdirectory(client)
add_subdirectory(api)
add_subdirectory(hostd)
add_subdirectory(launcher)
add_subdirectory(server-connector)
add_subdirectory(runtime/browsing)
add_subdirectory(runtime/knowledge)
add_subdirectory(runtime/skills)
add_subdirectory(runtime/interaction)
add_subdirectory(runtime/office)
# The execution SDK is also a standalone CMake project (Maglev adds it with
# FetchContent SOURCE_SUBDIR runtime/execution). Here it joins the Naim
# package as Naim::Execution.
# Local hands need Boost.Asio, which is not in the vcpkg manifest of this
# build. Maglev builds local hands from its own FetchContent copy.
set(NAIM_EXECUTION_BUILD_HANDS OFF)
set(NAIM_EXECUTION_INSTALL_SDK ON)
set(NAIM_EXECUTION_PACKAGE_EXPORT NaimTargets)
set(NAIM_EXECUTION_PACKAGE_COMPONENT Naim)
add_subdirectory(runtime/execution)
if(NAIM_ENABLE_LLAMA_RUNTIME)
  add_subdirectory(runtime/infer)
  add_subdirectory(runtime/worker)
endif()
if(NOT WIN32)
  add_subdirectory(tools/devtool)
endif()

if(NOT WIN32)
  # naim-hostd-core compiles the GPU telemetry collector, which includes the
  # vendor headers (amd_smi is not on the default include path).
  target_link_libraries(naim-hostd-core PUBLIC ${NAIM_EXTRA_DEPENDS_LIB})
  if(NAIM_ENABLE_VOICE_MODULE)

    configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/voice/Dockerfile")
    configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/voice-maker-deps/Dockerfile")
    configure_file_in(${PROJECT_NAME} "${CMAKE_CURRENT_SOURCE_DIR}/runtime/voice-maker/Dockerfile")


    set(NAIM_WHISPER_CPP_GIT_TAG "v1.8.1" CACHE STRING
        "Pinned whisper.cpp release used for the NAIM voice-module runtime")
    set(NAIM_WHISPER_CPP_SOURCE_DIR "" CACHE PATH
        "Optional prepared whisper.cpp source directory for mirrored CI builds")
    include(ExternalProject)

    set(_naim_voice_module_build_dir "${CMAKE_BINARY_DIR}/runtime/voice-module-build")
    set(_naim_voice_module_output "${CMAKE_BINARY_DIR}/naim-voice-moduled")
    set(_naim_voice_module_cmake_args
        "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
        "-DNAIM_WHISPER_CPP_GIT_TAG=${NAIM_WHISPER_CPP_GIT_TAG}"
        "-DNAIM_CPP_HTTPLIB_GIT_TAG=${NAIM_CPP_HTTPLIB_GIT_TAG}"
        "-DNAIM_ENABLE_CUDA=${NAIM_ENABLE_CUDA}"
        "-DNAIM_ENABLE_VULKAN=${NAIM_ENABLE_VULKAN}"
        "-DNAIM_ENABLE_ROCM=${NAIM_ENABLE_ROCM}"

        "-DNAIM_CUDA_NATIVE=${NAIM_CUDA_NATIVE}"
        "-DNAIM_CUDA_ARCHITECTURES=${NAIM_CUDA_ARCHITECTURES}"
        "-DNAIM_CUDA_NVCC_JOBS=${NAIM_CUDA_NVCC_JOBS}"
    )
    if(CMAKE_C_COMPILER)
      list(APPEND _naim_voice_module_cmake_args "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}")
    endif()
    if(CMAKE_CXX_COMPILER)
      list(APPEND _naim_voice_module_cmake_args "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
    endif()
    if(CMAKE_C_COMPILER_LAUNCHER)
      list(APPEND _naim_voice_module_cmake_args
           "-DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}")
    endif()
    if(CMAKE_CXX_COMPILER_LAUNCHER)
      list(APPEND _naim_voice_module_cmake_args
           "-DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}")
    endif()
    if(CUDAToolkit_ROOT)
      list(APPEND _naim_voice_module_cmake_args "-DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}")
    endif()
    if(CMAKE_CUDA_COMPILER)
      list(APPEND _naim_voice_module_cmake_args "-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
    endif()
    if(CMAKE_CUDA_COMPILER_LAUNCHER)
      list(APPEND _naim_voice_module_cmake_args
           "-DCMAKE_CUDA_COMPILER_LAUNCHER=${CMAKE_CUDA_COMPILER_LAUNCHER}")
    endif()
    if(NAIM_WHISPER_CPP_SOURCE_DIR)
      list(APPEND _naim_voice_module_cmake_args
           "-DNAIM_WHISPER_CPP_SOURCE_DIR=${NAIM_WHISPER_CPP_SOURCE_DIR}")
    endif()
    if(NAIM_CPP_HTTPLIB_SOURCE_DIR)
      list(APPEND _naim_voice_module_cmake_args
           "-DNAIM_CPP_HTTPLIB_SOURCE_DIR=${NAIM_CPP_HTTPLIB_SOURCE_DIR}")
    endif()

    ExternalProject_Add(
      naim-voice-module-runtime
      SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/runtime/voice"
      BINARY_DIR "${_naim_voice_module_build_dir}"
      CMAKE_ARGS ${_naim_voice_module_cmake_args}
      BUILD_ALWAYS TRUE
      BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --target naim-voice-moduled
      INSTALL_COMMAND
        "${CMAKE_COMMAND}" -E copy_if_different
        "<BINARY_DIR>/naim-voice-moduled"
        "${_naim_voice_module_output}"
      BUILD_BYPRODUCTS "${_naim_voice_module_output}"
    )

    add_custom_target(
      naim-voice-module-runtime-all
      ALL
      DEPENDS naim-voice-module-runtime
    )
    unset(_naim_voice_module_cmake_args)
  endif()
endif()

naim_install_package()

add_subdirectory(tests)
