#pragma once

#include "runtime/nn.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace rex {

// C ABI FFI via dlopen / dlsym
int64_t ffi_open_lib(const std::string& path);
void ffi_close_lib(int64_t handle);
int64_t ffi_call_i64(int64_t handle, const std::string& symbol, const std::vector<int64_t>& args);
double ffi_call_f64(int64_t handle, const std::string& symbol, const std::vector<double>& args);

// Real Binary Protobuf ONNX (.onnx) Export & Import
void export_onnx_binary(const ModelPtr& model, const std::string& path);
ModelPtr import_onnx_binary(const std::string& path);

} // namespace rex
