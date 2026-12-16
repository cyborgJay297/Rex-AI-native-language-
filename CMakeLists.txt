cmake_minimum_required(VERSION 3.20)

# =============================================================================
# REX v4.1.0 - cross-platform build
# =============================================================================
# Primary target : Windows 11 x64 (MSVC or MinGW-w64 via MSYS2/UCRT64)
# Secondary      : Linux x86-64, macOS
#
# Usage:
#   cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-cmake
#   ctest --test-dir build-cmake --output-on-failure
#
# Optional backends (both OFF by default and honestly reported when OFF):
#   -DREX_ENABLE_CUDA=ON     requires a CUDA toolkit (nvcc)
#   -DREX_ENABLE_VULKAN=ON   requires the Vulkan SDK
# =============================================================================

project(REX VERSION 4.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(REX_ENABLE_CUDA "Build the CUDA backend (requires nvcc)" OFF)
option(REX_ENABLE_VULKAN "Build the Vulkan backend (requires Vulkan SDK)" OFF)
option(REX_BUILD_TESTS "Build the REX test suite" ON)
option(REX_BUILD_BENCHMARKS "Build the REX benchmark suite" ON)
option(REX_WERROR "Treat compiler warnings as errors" OFF)

message(STATUS "REX ${PROJECT_VERSION} | ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  system        : ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "  CUDA backend  : ${REX_ENABLE_CUDA}")
message(STATUS "  Vulkan backend: ${REX_ENABLE_VULKAN}")

# -----------------------------------------------------------------------------
# OpenSSL is the only mandatory third-party dependency (TLS + SHA-256).
# -----------------------------------------------------------------------------
find_package(OpenSSL REQUIRED)
message(STATUS "  OpenSSL       : ${OPENSSL_VERSION}")

find_package(Threads REQUIRED)

# -----------------------------------------------------------------------------
# Source lists
# -----------------------------------------------------------------------------
set(REX_FRONTEND_SOURCES
  src/frontend/diagnostics.cpp
  src/frontend/lexer.cpp
  src/frontend/ast.cpp
  src/frontend/parser.cpp
  src/frontend/types.cpp
  src/frontend/module.cpp
  src/frontend/sema.cpp
)

set(REX_PLATFORM_SOURCES
  src/platform/platform.cpp
)

set(REX_RUNTIME_SOURCES
  src/runtime/cpu_backend.cpp
  src/runtime/gpu.cpp
  src/runtime/tensor.cpp
  src/runtime/tensor_v4.cpp
  src/runtime/dataset.cpp
  src/runtime/nn.cpp
  src/runtime/nn_v4.cpp
  src/runtime/persist.cpp
  src/runtime/ffi_onnx.cpp
  src/runtime/json.cpp
  src/runtime/net.cpp
  src/runtime/data_net_v4.cpp
  src/runtime/value.cpp
  src/runtime/builtins.cpp
  src/runtime/builtins_v2.cpp
  src/runtime/builtins_v4.cpp
  src/runtime/interpreter.cpp
)

set(REX_VM_SOURCES
  src/vm/bytecode.cpp
  src/vm/compiler.cpp
  src/vm/vm.cpp
)

set(REX_PKG_SOURCES
  src/pkg/pkg_manager.cpp
)

# The platform backend is selected here, not with #ifdefs scattered through the
# runtime.
if(WIN32)
  list(APPEND REX_PLATFORM_SOURCES src/platform/platform_win.cpp)
else()
  list(APPEND REX_PLATFORM_SOURCES src/platform/platform_posix.cpp)
endif()

set(REX_CORE_SOURCES
  ${REX_FRONTEND_SOURCES}
  ${REX_PLATFORM_SOURCES}
  ${REX_RUNTIME_SOURCES}
  ${REX_VM_SOURCES}
  ${REX_PKG_SOURCES}
)

# -----------------------------------------------------------------------------
# Core static library shared by the CLI, tests, and benchmarks
# -----------------------------------------------------------------------------
add_library(rex_core STATIC ${REX_CORE_SOURCES})
target_include_directories(rex_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(rex_core PUBLIC OpenSSL::SSL OpenSSL::Crypto Threads::Threads)

if(MSVC)
  target_compile_options(rex_core PRIVATE /W4 /permissive- /EHsc /utf-8)
  if(REX_WERROR)
    target_compile_options(rex_core PRIVATE /WX)
  endif()
else()
  target_compile_options(rex_core PRIVATE -Wall -Wextra -Wpedantic)
  if(REX_WERROR)
    target_compile_options(rex_core PRIVATE -Werror)
  endif()
endif()

if(WIN32)
  # Winsock + the Win32 APIs used by the platform layer are linked explicitly so
  # the build does not depend on #pragma comment(lib) being honoured.
  target_link_libraries(rex_core PUBLIC ws2_32 shell32 advapi32)
  target_compile_definitions(rex_core PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
endif()

# -----------------------------------------------------------------------------
# Optional CUDA backend. When OFF we still compile gpu.cpp, which then reports
# every GPU backend as "not built" instead of pretending to support it.
# -----------------------------------------------------------------------------
if(REX_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
      "REX_ENABLE_CUDA=ON but no CUDA compiler was found. "
      "Install the CUDA toolkit or configure with -DREX_ENABLE_CUDA=OFF.")
  endif()
  enable_language(CUDA)
  add_library(rex_cuda_kernels STATIC src/runtime/gpu_cuda.cu)
  target_include_directories(rex_cuda_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(rex_cuda_kernels PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 60 CACHE STRING "CUDA architectures to build for")
  endif()
  target_link_libraries(rex_core PUBLIC rex_cuda_kernels)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(rex_core PUBLIC CUDA::cudart)
  target_compile_definitions(rex_core PUBLIC REX_ENABLE_CUDA)
  message(STATUS "  CUDA          : enabled (architectures ${CMAKE_CUDA_ARCHITECTURES})")
endif()

if(REX_ENABLE_VULKAN)
  find_package(Vulkan REQUIRED)
  target_link_libraries(rex_core PUBLIC Vulkan::Vulkan)
  target_compile_definitions(rex_core PUBLIC REX_ENABLE_VULKAN)
  message(STATUS "  Vulkan        : enabled")
endif()

# -----------------------------------------------------------------------------
# Executables
# -----------------------------------------------------------------------------
add_executable(rex src/cli/main.cpp)
target_link_libraries(rex PRIVATE rex_core)

if(REX_BUILD_TESTS)
  add_executable(rex_tests tests/test_main.cpp tests/test_v2.cpp tests/test_v4.cpp)
  target_link_libraries(rex_tests PRIVATE rex_core)

  add_executable(rex_fuzz tests/fuzz_v4.cpp)
  target_link_libraries(rex_fuzz PRIVATE rex_core)
endif()

if(REX_BUILD_BENCHMARKS)
  # bench_v2.cpp has its own main() and was NOT part of the v4.0.0 Makefile
  # build (BENCH_OBJ only listed bench_v4.o). It is still compiled below as a
  # standalone target so its bit-rot is visible without changing rex_bench.
  add_executable(rex_bench benchmarks/bench_v4.cpp)
  target_link_libraries(rex_bench PRIVATE rex_core)
endif()

# -----------------------------------------------------------------------------
# CTest wiring: the test binaries are the source of truth for pass/fail counts.
# -----------------------------------------------------------------------------
if(REX_BUILD_TESTS)
  enable_testing()
  add_test(NAME rex_unit_suite COMMAND rex_tests)
  add_test(NAME rex_fuzz_suite COMMAND rex_fuzz)
  set_tests_properties(rex_unit_suite PROPERTIES TIMEOUT 900)
  set_tests_properties(rex_fuzz_suite PROPERTIES TIMEOUT 900)
endif()
