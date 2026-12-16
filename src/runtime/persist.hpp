#pragma once

#include "runtime/nn.hpp"
#include <string>

namespace rex {

// Saves model in portable little-endian REXM v2 binary format with FNV-1a 64-bit checksum
void save_model_binary(const ModelPtr& model, const std::string& path);

// Loads REXM v1 or v2 binary model with magic, version, dimension, and checksum validation
ModelPtr load_model_binary(const std::string& path);

// Saves a training checkpoint (model + optimizer step/lr)
void save_checkpoint(const ModelPtr& model, const OptimizerPtr& opt, int64_t epoch, const std::string& path);

// Loads a training checkpoint into existing model & optimizer, returns saved epoch
int64_t load_checkpoint(const ModelPtr& model, const OptimizerPtr& opt, const std::string& path);

// Exports model architecture & weights in an ONNX-aligned JSON graph format
// Supported operators: Gemm, Relu, Sigmoid, Tanh, Softmax, Conv, BatchNormalization
void export_model_onnx_json(const ModelPtr& model, const std::string& path);

} // namespace rex
