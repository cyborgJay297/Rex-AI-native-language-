cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0207)
  cmake_policy(SET CMP0207 NEW)
endif()

# =============================================================================
# REX v4.1.1 - cross-platform build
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

project(REX VERSION 4.1.1 LANGUAGES CXX)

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
  src/runtime/gc.cpp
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
target_compile_definitions(rex_core PUBLIC "REX_VERSION_STRING=\"${PROJECT_VERSION}\"")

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
target_compile_definitions(rex PRIVATE
  "REX_OPENSSL_SSL_LINKER_FILE=\"$<TARGET_LINKER_FILE:OpenSSL::SSL>\""
  "REX_OPENSSL_CRYPTO_LINKER_FILE=\"$<TARGET_LINKER_FILE:OpenSSL::Crypto>\"")
if(UNIX AND OPENSSL_USE_STATIC_LIBS)
  find_package(PkgConfig REQUIRED)
  execute_process(
    COMMAND ${PKG_CONFIG_EXECUTABLE} --static --libs openssl
    RESULT_VARIABLE REX_OPENSSL_PKG_CONFIG_RESULT
    OUTPUT_VARIABLE REX_OPENSSL_PKG_CONFIG_FLAGS
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT REX_OPENSSL_PKG_CONFIG_RESULT EQUAL 0)
    message(FATAL_ERROR "pkg-config could not report static OpenSSL linker dependencies")
  endif()
  separate_arguments(REX_OPENSSL_PKG_CONFIG_ARGS UNIX_COMMAND "${REX_OPENSSL_PKG_CONFIG_FLAGS}")
  set(REX_OPENSSL_NATIVE_EXTRA_LINK_ARGS "")
  foreach(REX_OPENSSL_ARG IN LISTS REX_OPENSSL_PKG_CONFIG_ARGS)
    if(NOT REX_OPENSSL_ARG STREQUAL "-lssl" AND NOT REX_OPENSSL_ARG STREQUAL "-lcrypto")
      list(APPEND REX_OPENSSL_NATIVE_EXTRA_LINK_ARGS "${REX_OPENSSL_ARG}")
    endif()
  endforeach()
  list(JOIN REX_OPENSSL_NATIVE_EXTRA_LINK_ARGS " " REX_OPENSSL_NATIVE_EXTRA_LINK_FLAGS)
  target_compile_definitions(rex PRIVATE
    "REX_OPENSSL_NATIVE_EXTRA_LINK_FLAGS=\"${REX_OPENSSL_NATIVE_EXTRA_LINK_FLAGS}\"")
endif()

string(REGEX MATCHALL "-fsanitize=[^ ;]+" _rex_san_flags "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}")
list(REMOVE_DUPLICATES _rex_san_flags)
if(_rex_san_flags)
  list(JOIN _rex_san_flags " " REX_NATIVE_SANITIZER_FLAGS)
  target_compile_definitions(rex PRIVATE
    "REX_NATIVE_SANITIZER_FLAGS=\"${REX_NATIVE_SANITIZER_FLAGS}\"")
endif()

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
  add_test(NAME rex_unit_suite COMMAND rex_tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME rex_fuzz_suite COMMAND rex_fuzz)
  set_tests_properties(rex_unit_suite PROPERTIES TIMEOUT 900)
  set_tests_properties(rex_fuzz_suite PROPERTIES TIMEOUT 900)
endif()

include(GNUInstallDirs)
if(WIN32)
  install(TARGETS rex RUNTIME DESTINATION .)
else()
  install(TARGETS rex RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(FILES README.md LICENSE NOTICE DESTINATION .)
install(DIRECTORY docs/ DESTINATION docs)
install(DIRECTORY examples/ DESTINATION examples
  USE_SOURCE_PERMISSIONS
  PATTERN "testm.json" EXCLUDE)

if(WIN32)
  get_filename_component(REX_OPENSSL_PREFIX "${OPENSSL_INCLUDE_DIR}" DIRECTORY)
  get_filename_component(REX_COMPILER_RUNTIME_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
  get_filename_component(REX_TOOLCHAIN_PREFIX "${REX_COMPILER_RUNTIME_DIR}" DIRECTORY)
  set(REX_OPENSSL_RUNTIME_DIR "${REX_OPENSSL_PREFIX}/bin")
  set(_rex_runtime_install_code [=[
    if(POLICY CMP0207)
      cmake_policy(SET CMP0207 NEW)
    endif()
    file(GET_RUNTIME_DEPENDENCIES
      EXECUTABLES "${CMAKE_INSTALL_PREFIX}/rex.exe"
      DIRECTORIES "@REX_OPENSSL_RUNTIME_DIR@" "@REX_COMPILER_RUNTIME_DIR@"
      RESOLVED_DEPENDENCIES_VAR _rex_resolved_dependencies
      UNRESOLVED_DEPENDENCIES_VAR _rex_unresolved_dependencies
      PRE_EXCLUDE_REGEXES "api-ms-win-.*" "ext-ms-win-.*"
      POST_EXCLUDE_REGEXES ".*[Ww]indows.*")
    foreach(_rex_dependency IN LISTS _rex_resolved_dependencies)
      file(INSTALL
        DESTINATION "${CMAKE_INSTALL_PREFIX}"
        TYPE SHARED_LIBRARY
        FILES "${_rex_dependency}")
    endforeach()
    set(_rex_license_dirs
      "@REX_OPENSSL_PREFIX@/share/licenses/openssl"
      "@REX_TOOLCHAIN_PREFIX@/share/licenses/gcc"
      "@REX_TOOLCHAIN_PREFIX@/share/licenses/libgcc"
      "@REX_TOOLCHAIN_PREFIX@/share/licenses/libstdc++"
      "@REX_TOOLCHAIN_PREFIX@/share/licenses/libwinpthread")
    foreach(_rex_license_dir IN LISTS _rex_license_dirs)
      if(EXISTS "${_rex_license_dir}")
        file(COPY "${_rex_license_dir}" DESTINATION "${CMAKE_INSTALL_PREFIX}/licenses")
      endif()
    endforeach()
    if(_rex_unresolved_dependencies)
      message(FATAL_ERROR
        "REX installer has unresolved runtime dependencies: ${_rex_unresolved_dependencies}")
    endif()
  ]=])
  string(CONFIGURE "${_rex_runtime_install_code}" _rex_runtime_install_code @ONLY)
  install(CODE "${_rex_runtime_install_code}")
endif()

set(CPACK_PACKAGE_NAME "REX")
set(CPACK_PACKAGE_VENDOR "REX Project")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "REX programming language and runtime")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "REX")
set(CPACK_PACKAGE_FILE_NAME "REX-${PROJECT_VERSION}-Windows-x64")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
if(WIN32)
  set(CPACK_GENERATOR "NSIS")
  set(CPACK_NSIS_DISPLAY_NAME "REX ${PROJECT_VERSION}")
  set(CPACK_NSIS_MODIFY_PATH ON)
  set(CPACK_NSIS_ENABLE_UNINSTALL_BEFORE_INSTALL ON)
endif()
include(CPack)
