#pragma once

#include "runtime/dataset.hpp"
#include "runtime/tensor.hpp"
#include "runtime/value.hpp"

#include <cstdint>
#include <future>
#include <mutex>
#include <string>
#include <vector>

namespace rex {

// Phase I: JSONL, Binary REXD, PPM Image, WAV Audio
DatasetPtr dataset_load_jsonl(const std::string& path, const std::vector<std::string>& feature_keys, const std::string& label_key);
void dataset_save_rexd(const DatasetPtr& ds, const std::string& path);
DatasetPtr dataset_load_rexd(const std::string& path);
TensorPtr load_ppm_image(const std::string& path);
TensorPtr load_wav_audio(const std::string& path);

// Phase J: Real RFC 6455 WebSocket Client (ws:// and wss://)
int64_t ws_connect(const std::string& url, int timeout_ms = 5000, const std::string& ca_file = "");
void ws_send_text(int64_t handle, const std::string& msg);
std::string ws_recv_text(int64_t handle);
void ws_close(int64_t handle);

// Phase N: Concurrency Primitives (Channels, Mutexes, Atomics, Futures)
int64_t chan_create(size_t capacity = 0);
void chan_send(int64_t handle, const Value& val);
Value chan_recv(int64_t handle);
void chan_close(int64_t handle);

int64_t mutex_create();
void mutex_lock(int64_t handle);
void mutex_unlock(int64_t handle);

int64_t atomic_create(int64_t initial = 0);
int64_t atomic_load(int64_t handle);
int64_t atomic_add(int64_t handle, int64_t delta);
bool atomic_cas(int64_t handle, int64_t expected, int64_t desired);

int64_t future_spawn(std::function<Value()> fn);
Value future_await(int64_t handle);

} // namespace rex
