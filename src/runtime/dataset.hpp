#pragma once

#include "runtime/tensor.hpp"
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace rex {

struct DatasetValue;
using DatasetPtr = std::shared_ptr<DatasetValue>;

struct DatasetStream;
using DatasetStreamPtr = std::shared_ptr<DatasetStream>;

struct DatasetValue {
    std::vector<std::string> columns;
    TensorPtr features; // [N, F]
    TensorPtr labels;   // [N, L] or [N]

    static DatasetPtr from_tensors(TensorPtr features, TensorPtr labels, std::vector<std::string> col_names = {});
    static DatasetPtr load_csv(const std::string& path, bool has_header = true, int64_t label_col = -1);

    int64_t size() const { return features ? features->shape[0] : 0; }
    int64_t num_features() const { return (features && features->ndim() == 2) ? features->shape[1] : 0; }

    TensorPtr get_column(const std::string& name) const;
    TensorPtr get_column_by_index(int64_t idx) const;
    std::pair<TensorPtr, TensorPtr> get_row(int64_t idx) const;

    DatasetPtr normalize() const;
    std::pair<DatasetPtr, DatasetPtr> split(double train_ratio, uint64_t seed = 42) const;
    std::tuple<DatasetPtr, DatasetPtr, DatasetPtr> split3(double train_ratio, double val_ratio, uint64_t seed = 42) const;
    std::vector<std::pair<TensorPtr, TensorPtr>> batches(int64_t batch_size, bool shuffle = false, uint64_t seed = 42) const;

    std::string to_string() const;
};

// Lazy, bounded-memory batch & CSV streaming iterator (Phase 4)
struct DatasetStream {
    // Mode 1: In-memory dataset lazy batching
    DatasetPtr dataset;
    std::vector<int64_t> order;
    size_t cursor = 0;

    // Mode 2: Streaming CSV from disk
    bool is_csv_stream = false;
    std::string csv_path;
    std::ifstream file;
    bool has_header = true;
    int64_t label_col = -1;
    size_t total_cols = 0;
    std::vector<std::string> columns;
    bool eof_reached = false;
    std::string buffered_line;
    bool has_buffered_line = false;

    int64_t batch_size = 32;
    size_t memory_limit_bytes = 0; // 0 = unlimited
    size_t rows_yielded = 0;

    static DatasetStreamPtr from_dataset(DatasetPtr ds, int64_t batch_size, bool shuffle = false, uint64_t seed = 42, size_t mem_limit = 0);
    static DatasetStreamPtr from_csv(const std::string& path, int64_t batch_size, bool has_header = true, int64_t label_col = -1, size_t mem_limit = 0);

    bool has_next();
    std::pair<TensorPtr, TensorPtr> next_batch();
    void reset();
    void close();
    std::string to_string() const;
};

} // namespace rex
