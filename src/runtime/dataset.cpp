#include "runtime/dataset.hpp"
#include "runtime/int_math.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace rex {

namespace {
std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                cur.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (c == ',' && !in_quotes) {
            fields.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur.push_back(c);
        }
    }
    if (in_quotes) throw std::runtime_error("Malformed CSV: unterminated quoted field");
    fields.push_back(cur);
    return fields;
}

double parse_csv_number(const std::string& s, const std::string& path, size_t line_no) {
    if (trim_ascii_ws(s).empty()) {
        throw std::runtime_error("Empty numeric cell in CSV '" + path + "' at line " + std::to_string(line_no));
    }
    double val = 0.0;
    const ParseNumStatus st = parse_decimal_f64(s, val);
    if (st == ParseNumStatus::OutOfRange) {
        throw std::runtime_error("Numeric cell '" + s + "' out of range in CSV '" + path + "' at line " + std::to_string(line_no));
    }
    if (st != ParseNumStatus::Ok) {
        throw std::runtime_error("Non-numeric cell '" + s + "' in CSV '" + path + "' at line " + std::to_string(line_no));
    }
    return val;
}
} // namespace

DatasetPtr DatasetValue::from_tensors(TensorPtr features, TensorPtr labels, std::vector<std::string> col_names) {
    if (!features || features->ndim() != 2) {
        throw std::runtime_error("Dataset features must be a 2D tensor [N, F]");
    }
    if (!labels || labels->ndim() < 1 || labels->shape[0] != features->shape[0]) {
        throw std::runtime_error("Dataset labels first dimension must match features row count");
    }
    auto ds = std::make_shared<DatasetValue>();
    ds->features = std::move(features);
    ds->labels = std::move(labels);
    int64_t F = ds->features->shape[1];
    if (col_names.empty()) {
        for (int64_t i = 0; i < F; ++i) {
            std::string col("f");
            col += std::to_string(i);
            ds->columns.push_back(std::move(col));
        }
    } else {
        if (static_cast<int64_t>(col_names.size()) != F) {
            throw std::runtime_error("Column names count does not match feature dimension");
        }
        ds->columns = std::move(col_names);
    }
    return ds;
}

DatasetPtr DatasetValue::load_csv(const std::string& path, bool has_header, int64_t label_col) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open CSV file: " + path);

    std::string line;
    size_t line_no = 0;
    std::vector<std::string> headers;
    size_t total_cols = 0;

    auto strip_utf8_bom = [](std::string& s) {
        if (s.size() >= 3 &&
            static_cast<unsigned char>(s[0]) == 0xEF &&
            static_cast<unsigned char>(s[1]) == 0xBB &&
            static_cast<unsigned char>(s[2]) == 0xBF) {
            s.erase(0, 3);
        }
    };

    while (std::getline(in, line)) {
        ++line_no;
        if (line_no == 1) strip_utf8_bom(line);
        if (line.empty() || line == "\r") continue;
        auto fields = parse_csv_line(line);
        total_cols = fields.size();
        if (total_cols < 2) {
            throw std::runtime_error("CSV '" + path + "' must have at least 2 columns (features + label)");
        }
        if (has_header) {
            headers = std::move(fields);
        } else {
            for (size_t i = 0; i < total_cols; ++i) headers.push_back("col" + std::to_string(i));
            in.clear();
            in.seekg(0);
            line_no = 0;
        }
        break;
    }

    if (total_cols == 0) throw std::runtime_error("CSV file is empty: " + path);
    if (label_col < 0) label_col += static_cast<int64_t>(total_cols);
    if (label_col < 0 || label_col >= static_cast<int64_t>(total_cols)) {
        throw std::runtime_error("CSV label_col out of range");
    }

    std::vector<double> feat_data;
    std::vector<double> label_data;
    int64_t row_count = 0;

    while (std::getline(in, line)) {
        ++line_no;
        if (line_no == 1) strip_utf8_bom(line);
        if (line.empty() || line == "\r") continue;
        auto fields = parse_csv_line(line);
        if (fields.size() != total_cols) {
            throw std::runtime_error("Malformed CSV '" + path + "' at line " + std::to_string(line_no) +
                                     ": expected " + std::to_string(total_cols) + " columns, got " +
                                     std::to_string(fields.size()));
        }
        for (size_t c = 0; c < total_cols; ++c) {
            double v = parse_csv_number(fields[c], path, line_no);
            if (static_cast<int64_t>(c) == label_col) label_data.push_back(v);
            else feat_data.push_back(v);
        }
        ++row_count;
    }

    if (row_count == 0) throw std::runtime_error("CSV file has no data rows: " + path);

    std::vector<std::string> feat_cols;
    for (size_t c = 0; c < total_cols; ++c) {
        if (static_cast<int64_t>(c) != label_col) feat_cols.push_back(headers[c]);
    }
    int64_t F = static_cast<int64_t>(total_cols - 1);
    auto feats = Tensor::from_flat({row_count, F}, feat_data, DType::F64, false);
    auto labs = Tensor::from_flat({row_count}, label_data, DType::F64, false);
    return from_tensors(std::move(feats), std::move(labs), std::move(feat_cols));
}

TensorPtr DatasetValue::get_column(const std::string& name) const {
    for (size_t i = 0; i < columns.size(); ++i) {
        if (columns[i] == name) return get_column_by_index(static_cast<int64_t>(i));
    }
    throw std::runtime_error("Dataset column not found: '" + name + "'");
}

TensorPtr DatasetValue::get_column_by_index(int64_t idx) const {
    int64_t N = size(), F = num_features();
    if (idx < 0 || idx >= F) throw std::runtime_error("Dataset column index out of range");
    std::vector<double> col(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
        col[static_cast<size_t>(i)] = features->get_flat(static_cast<size_t>(i * F + idx));
    }
    return Tensor::from_flat({N}, col, features->dtype, false);
}

std::pair<TensorPtr, TensorPtr> DatasetValue::get_row(int64_t idx) const {
    int64_t N = size(), F = num_features();
    if (idx < 0) idx += N;
    if (idx < 0 || idx >= N) throw std::runtime_error("Dataset row index out of range");
    std::vector<double> row_f(static_cast<size_t>(F));
    for (int64_t j = 0; j < F; ++j) {
        row_f[static_cast<size_t>(j)] = features->get_flat(static_cast<size_t>(idx * F + j));
    }
    auto x = Tensor::from_flat({F}, row_f, features->dtype, false);
    TensorPtr y;
    if (labels->ndim() == 1) {
        y = Tensor::from_flat({}, {labels->get_flat(static_cast<size_t>(idx))}, labels->dtype, false);
    } else {
        int64_t L = labels->shape[1];
        std::vector<double> row_l(static_cast<size_t>(L));
        for (int64_t j = 0; j < L; ++j) {
            row_l[static_cast<size_t>(j)] = labels->get_flat(static_cast<size_t>(idx * L + j));
        }
        y = Tensor::from_flat({L}, row_l, labels->dtype, false);
    }
    return {x, y};
}

DatasetPtr DatasetValue::normalize() const {
    int64_t N = size(), F = num_features();
    if (N == 0) throw std::runtime_error("Cannot normalize empty dataset");
    std::vector<double> norm_data(static_cast<size_t>(N * F));
    for (int64_t j = 0; j < F; ++j) {
        double mean = 0.0;
        for (int64_t i = 0; i < N; ++i) mean += features->get_flat(static_cast<size_t>(i * F + j));
        mean /= static_cast<double>(N);
        double var = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            double d = features->get_flat(static_cast<size_t>(i * F + j)) - mean;
            var += d * d;
        }
        double std_dev = std::sqrt(var / static_cast<double>(N));
        if (std_dev < 1e-12) std_dev = 1.0;
        for (int64_t i = 0; i < N; ++i) {
            size_t idx = static_cast<size_t>(i * F + j);
            norm_data[idx] = (features->get_flat(idx) - mean) / std_dev;
        }
    }
    auto nf = Tensor::from_flat({N, F}, norm_data, features->dtype, false);
    return from_tensors(std::move(nf), labels->clone(), columns);
}

std::pair<DatasetPtr, DatasetPtr> DatasetValue::split(double train_ratio, uint64_t seed) const {
    if (train_ratio <= 0.0 || train_ratio >= 1.0) {
        throw std::runtime_error("dataset_split ratio must be in (0, 1)");
    }
    int64_t N = size(), F = num_features();
    if (N < 2) throw std::runtime_error("dataset_split requires at least 2 rows");
    std::vector<int64_t> idx(static_cast<size_t>(N));
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 g(seed);
    std::shuffle(idx.begin(), idx.end(), g);

    int64_t n_train = std::max<int64_t>(1, std::min<int64_t>(N - 1, static_cast<int64_t>(N * train_ratio)));
    int64_t n_test = N - n_train;
    int64_t L = (labels->ndim() == 1) ? 1 : labels->shape[1];

    auto build_subset = [&](int64_t start, int64_t count) -> DatasetPtr {
        std::vector<double> fd(static_cast<size_t>(count * F));
        std::vector<double> ld(static_cast<size_t>(count * L));
        for (int64_t i = 0; i < count; ++i) {
            int64_t src = idx[static_cast<size_t>(start + i)];
            for (int64_t j = 0; j < F; ++j) {
                fd[static_cast<size_t>(i * F + j)] = features->get_flat(static_cast<size_t>(src * F + j));
            }
            for (int64_t j = 0; j < L; ++j) {
                ld[static_cast<size_t>(i * L + j)] = labels->get_flat(static_cast<size_t>(src * L + j));
            }
        }
        auto ft = Tensor::from_flat({count, F}, fd, features->dtype, false);
        std::vector<int64_t> lshape = (labels->ndim() == 1) ? std::vector<int64_t>{count} : std::vector<int64_t>{count, L};
        auto lt = Tensor::from_flat(lshape, ld, labels->dtype, false);
        return from_tensors(std::move(ft), std::move(lt), columns);
    };

    return {build_subset(0, n_train), build_subset(n_train, n_test)};
}

std::tuple<DatasetPtr, DatasetPtr, DatasetPtr> DatasetValue::split3(double train_ratio, double val_ratio, uint64_t seed) const {
    if (train_ratio <= 0.0 || val_ratio <= 0.0 || train_ratio + val_ratio >= 1.0) {
        throw std::runtime_error("dataset_split3 ratios must be > 0 and sum to < 1");
    }
    int64_t N = size(), F = num_features();
    if (N < 3) throw std::runtime_error("dataset_split3 requires at least 3 rows");
    std::vector<int64_t> idx(static_cast<size_t>(N));
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 g(seed);
    std::shuffle(idx.begin(), idx.end(), g);

    int64_t n_train = std::max<int64_t>(1, static_cast<int64_t>(N * train_ratio));
    int64_t n_val = std::max<int64_t>(1, static_cast<int64_t>(N * val_ratio));
    if (n_train + n_val >= N) n_val = std::max<int64_t>(1, N - n_train - 1);
    int64_t n_test = N - n_train - n_val;
    int64_t L = (labels->ndim() == 1) ? 1 : labels->shape[1];

    auto build_subset = [&](int64_t start, int64_t count) -> DatasetPtr {
        std::vector<double> fd(static_cast<size_t>(count * F));
        std::vector<double> ld(static_cast<size_t>(count * L));
        for (int64_t i = 0; i < count; ++i) {
            int64_t src = idx[static_cast<size_t>(start + i)];
            for (int64_t j = 0; j < F; ++j) {
                fd[static_cast<size_t>(i * F + j)] = features->get_flat(static_cast<size_t>(src * F + j));
            }
            for (int64_t j = 0; j < L; ++j) {
                ld[static_cast<size_t>(i * L + j)] = labels->get_flat(static_cast<size_t>(src * L + j));
            }
        }
        auto ft = Tensor::from_flat({count, F}, fd, features->dtype, false);
        std::vector<int64_t> lshape = (labels->ndim() == 1) ? std::vector<int64_t>{count} : std::vector<int64_t>{count, L};
        auto lt = Tensor::from_flat(lshape, ld, labels->dtype, false);
        return from_tensors(std::move(ft), std::move(lt), columns);
    };

    return {build_subset(0, n_train), build_subset(n_train, n_val), build_subset(n_train + n_val, n_test)};
}

std::vector<std::pair<TensorPtr, TensorPtr>> DatasetValue::batches(int64_t batch_size, bool shuffle, uint64_t seed) const {
    if (batch_size <= 0) throw std::runtime_error("batch_size must be > 0");
    int64_t N = size(), F = num_features();
    int64_t L = (labels->ndim() == 1) ? 1 : labels->shape[1];
    std::vector<int64_t> idx(static_cast<size_t>(N));
    std::iota(idx.begin(), idx.end(), 0);
    if (shuffle) {
        std::mt19937_64 g(seed);
        std::shuffle(idx.begin(), idx.end(), g);
    }

    std::vector<std::pair<TensorPtr, TensorPtr>> out;
    for (int64_t start = 0; start < N; start += batch_size) {
        int64_t count = std::min(batch_size, N - start);
        std::vector<double> fd(static_cast<size_t>(count * F));
        std::vector<double> ld(static_cast<size_t>(count * L));
        for (int64_t i = 0; i < count; ++i) {
            int64_t src = idx[static_cast<size_t>(start + i)];
            for (int64_t j = 0; j < F; ++j) {
                fd[static_cast<size_t>(i * F + j)] = features->get_flat(static_cast<size_t>(src * F + j));
            }
            for (int64_t j = 0; j < L; ++j) {
                ld[static_cast<size_t>(i * L + j)] = labels->get_flat(static_cast<size_t>(src * L + j));
            }
        }
        auto ft = Tensor::from_flat({count, F}, fd, features->dtype, false);
        std::vector<int64_t> lshape = (labels->ndim() == 1) ? std::vector<int64_t>{count} : std::vector<int64_t>{count, L};
        auto lt = Tensor::from_flat(lshape, ld, labels->dtype, false);
        out.emplace_back(std::move(ft), std::move(lt));
    }
    return out;
}

std::string DatasetValue::to_string() const {
    std::ostringstream oss;
    oss << "dataset(rows=" << size() << ", features=" << num_features() << ")";
    return oss.str();
}

// ---------- DatasetStream (Phase 4 Lazy & Streaming CSV) ----------

DatasetStreamPtr DatasetStream::from_dataset(DatasetPtr ds, int64_t batch_size, bool shuffle, uint64_t seed, size_t mem_limit) {
    if (!ds) throw std::runtime_error("Cannot create stream from null dataset");
    if (batch_size <= 0) throw std::runtime_error("batch_size must be > 0");
    auto st = std::make_shared<DatasetStream>();
    st->dataset = std::move(ds);
    st->is_csv_stream = false;
    st->batch_size = batch_size;
    st->memory_limit_bytes = mem_limit;
    st->order.resize(static_cast<size_t>(st->dataset->size()));
    std::iota(st->order.begin(), st->order.end(), 0);
    if (shuffle) {
        std::mt19937_64 g(seed);
        std::shuffle(st->order.begin(), st->order.end(), g);
    }
    return st;
}

DatasetStreamPtr DatasetStream::from_csv(const std::string& path, int64_t batch_size, bool has_header, int64_t label_col, size_t mem_limit) {
    if (batch_size <= 0) throw std::runtime_error("batch_size must be > 0");
    auto st = std::make_shared<DatasetStream>();
    st->is_csv_stream = true;
    st->csv_path = path;
    st->batch_size = batch_size;
    st->has_header = has_header;
    st->label_col = label_col;
    st->memory_limit_bytes = mem_limit;
    st->reset();
    return st;
}

void DatasetStream::reset() {
    rows_yielded = 0;
    if (!is_csv_stream) {
        cursor = 0;
        return;
    }
    if (file.is_open()) file.close();
    file.open(csv_path);
    if (!file) throw std::runtime_error("Failed to open CSV stream: " + csv_path);
    eof_reached = false;
    has_buffered_line = false;
    columns.clear();
    total_cols = 0;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line == "\r") continue;
        auto fields = parse_csv_line(line);
        total_cols = fields.size();
        if (total_cols < 2) throw std::runtime_error("CSV stream must have >= 2 columns");
        if (label_col < 0) label_col += static_cast<int64_t>(total_cols);
        if (label_col < 0 || label_col >= static_cast<int64_t>(total_cols)) {
            throw std::runtime_error("CSV stream label_col out of range");
        }
        if (has_header) {
            for (size_t c = 0; c < total_cols; ++c) {
                if (static_cast<int64_t>(c) != label_col) columns.push_back(fields[c]);
            }
        } else {
            for (size_t c = 0; c < total_cols; ++c) {
                if (static_cast<int64_t>(c) != label_col) columns.push_back("col" + std::to_string(c));
            }
            buffered_line = line;
            has_buffered_line = true;
        }
        break;
    }
    if (total_cols == 0) eof_reached = true;
}

void DatasetStream::close() {
    if (file.is_open()) file.close();
    eof_reached = true;
}

bool DatasetStream::has_next() {
    if (!is_csv_stream) {
        return cursor < order.size();
    }
    if (eof_reached) return false;
    if (has_buffered_line) return true;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line != "\r") {
            buffered_line = std::move(line);
            has_buffered_line = true;
            return true;
        }
    }
    eof_reached = true;
    return false;
}

std::pair<TensorPtr, TensorPtr> DatasetStream::next_batch() {
    if (!has_next()) throw std::runtime_error("DatasetStream exhausted");

    if (!is_csv_stream) {
        int64_t F = dataset->num_features();
        int64_t L = (dataset->labels->ndim() == 1) ? 1 : dataset->labels->shape[1];
        size_t avail = order.size() - cursor;
        size_t count = std::min(static_cast<size_t>(batch_size), avail);

        if (memory_limit_bytes > 0) {
            size_t est_bytes = count * static_cast<size_t>(F + L) * sizeof(double);
            if (est_bytes > memory_limit_bytes) {
                throw std::runtime_error("Batch allocation (" + std::to_string(est_bytes) +
                                         " bytes) exceeds configured memory_limit (" +
                                         std::to_string(memory_limit_bytes) + " bytes)");
            }
        }

        std::vector<double> fd(count * static_cast<size_t>(F));
        std::vector<double> ld(count * static_cast<size_t>(L));
        for (size_t i = 0; i < count; ++i) {
            int64_t src = order[cursor + i];
            for (int64_t j = 0; j < F; ++j) {
                fd[i * static_cast<size_t>(F) + static_cast<size_t>(j)] =
                    dataset->features->get_flat(static_cast<size_t>(src * F + j));
            }
            for (int64_t j = 0; j < L; ++j) {
                ld[i * static_cast<size_t>(L) + static_cast<size_t>(j)] =
                    dataset->labels->get_flat(static_cast<size_t>(src * L + j));
            }
        }
        cursor += count;
        rows_yielded += count;
        auto ft = Tensor::from_flat({static_cast<int64_t>(count), F}, fd, dataset->features->dtype, false);
        std::vector<int64_t> lshape = (dataset->labels->ndim() == 1)
            ? std::vector<int64_t>{static_cast<int64_t>(count)}
            : std::vector<int64_t>{static_cast<int64_t>(count), L};
        auto lt = Tensor::from_flat(lshape, ld, dataset->labels->dtype, false);
        return {std::move(ft), std::move(lt)};
    }

    // CSV streaming mode: read up to batch_size lines
    int64_t F = static_cast<int64_t>(total_cols - 1);
    if (memory_limit_bytes > 0) {
        size_t est_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(F + 1) * sizeof(double);
        if (est_bytes > memory_limit_bytes) {
            throw std::runtime_error("CSV stream batch exceeds configured memory_limit");
        }
    }

    std::vector<double> fd;
    std::vector<double> ld;
    fd.reserve(static_cast<size_t>(batch_size * F));
    ld.reserve(static_cast<size_t>(batch_size));

    int64_t count = 0;
    while (count < batch_size && has_next()) {
        std::string line = std::move(buffered_line);
        has_buffered_line = false;
        auto fields = parse_csv_line(line);
        if (fields.size() != total_cols) {
            throw std::runtime_error("Malformed CSV stream line in '" + csv_path + "'");
        }
        for (size_t c = 0; c < total_cols; ++c) {
            double v = parse_csv_number(fields[c], csv_path, rows_yielded + static_cast<size_t>(count) + 1);
            if (static_cast<int64_t>(c) == label_col) ld.push_back(v);
            else fd.push_back(v);
        }
        ++count;
    }
    rows_yielded += static_cast<size_t>(count);
    auto ft = Tensor::from_flat({count, F}, fd, DType::F64, false);
    auto lt = Tensor::from_flat({count}, ld, DType::F64, false);
    return {std::move(ft), std::move(lt)};
}

std::string DatasetStream::to_string() const {
    return "dataset_stream(batch_size=" + std::to_string(batch_size) +
           ", rows_yielded=" + std::to_string(rows_yielded) + ")";
}

} // namespace rex
