#include "lodestone/filter.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>

namespace lodestone {
namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what) {
    throw std::runtime_error(path.string() + ": " + what);
}

template <typename T>
void read_exact(std::ifstream& in, const std::filesystem::path& path, T* dst, std::size_t count) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) fail(path, "file is shorter than its header says");
}

template <typename T>
void write_raw(std::ofstream& out, const T* src, std::size_t count) {
    out.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(count * sizeof(T)));
}

// Writes through a ".part" file and renames it, as bin_io does, so a crash
// never leaves a half-written file under the real name.
template <typename Body>
void write_atomically(const std::filesystem::path& path, Body&& body) {
    std::filesystem::path tmp = path;
    tmp += ".part";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) fail(tmp, "cannot create");
        body(out);
        out.flush();
        if (!out) fail(tmp, "write failed");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) fail(path, "rename failed: " + ec.message());
}

}  // namespace

// ---- AllowSet ---------------------------------------------------------------

AllowSet::AllowSet(std::size_t n, bool all) : words_((n + 63) / 64, all ? ~std::uint64_t{0} : 0), n_(n) {
    if (all && n % 64 != 0) words_.back() = (std::uint64_t{1} << (n % 64)) - 1;
    count_ = all ? n : 0;
}

void AllowSet::intersect(const AllowSet& other) noexcept {
    for (std::size_t w = 0; w < words_.size(); ++w) words_[w] &= other.words_[w];
}

void AllowSet::recount() noexcept {
    std::size_t c = 0;
    for (const std::uint64_t w : words_) c += static_cast<std::size_t>(std::popcount(w));
    count_ = c;
}

std::size_t AllowSet::next_from(std::size_t from) const noexcept {
    if (count_ == 0 || n_ == 0) return n_;
    if (from >= n_) from = 0;
    // Two passes at most: from `from` to the end, then from 0.
    for (int pass = 0; pass < 2; ++pass) {
        std::size_t w = from / 64;
        std::uint64_t bits = words_[w] & (~std::uint64_t{0} << (from % 64));
        while (true) {
            if (bits != 0) return w * 64 + static_cast<std::size_t>(std::countr_zero(bits));
            if (++w == words_.size()) break;
            bits = words_[w];
        }
        from = 0;
    }
    return n_;
}

// ---- FilterIndex ------------------------------------------------------------

FilterIndex::FilterIndex(LabelSets labels, std::vector<std::int64_t> values)
    : has_labels_(!labels.labels.empty() || labels.rows() > 0), values_(std::move(values)) {
    if (labels.offsets.empty() || labels.offsets.front() != 0 ||
        labels.offsets.back() != labels.labels.size() ||
        !std::is_sorted(labels.offsets.begin(), labels.offsets.end())) {
        throw std::invalid_argument("FilterIndex: label offsets are not a valid CSR row index");
    }
    if (has_labels_ && !values_.empty() && labels.rows() != values_.size()) {
        throw std::invalid_argument("FilterIndex: labels and values describe different numbers of vectors");
    }
    n_ = has_labels_ ? labels.rows() : values_.size();
    if (n_ >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("FilterIndex: too many vectors for 32-bit ids");
    }

    if (has_labels_) {
        // Sort and deduplicate each row into a fresh CSR.
        labels_.offsets.assign(1, 0);
        labels_.labels.reserve(labels.labels.size());
        std::uint32_t max_label = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            auto row = labels.row(i);
            const std::size_t start = labels_.labels.size();
            labels_.labels.insert(labels_.labels.end(), row.begin(), row.end());
            auto first = labels_.labels.begin() + static_cast<std::ptrdiff_t>(start);
            std::sort(first, labels_.labels.end());
            labels_.labels.erase(std::unique(first, labels_.labels.end()), labels_.labels.end());
            if (labels_.labels.size() > start) max_label = std::max(max_label, labels_.labels.back());
            labels_.offsets.push_back(labels_.labels.size());
        }
        // Inverted lists by counting sort: ids come out sorted within a label.
        const std::size_t num_labels = labels_.labels.empty() ? 0 : std::size_t{max_label} + 1;
        post_offsets_.assign(num_labels + 1, 0);
        for (const std::uint32_t l : labels_.labels) ++post_offsets_[l + 1];
        std::partial_sum(post_offsets_.begin(), post_offsets_.end(), post_offsets_.begin());
        post_ids_.resize(labels_.labels.size());
        std::vector<std::uint64_t> fill(post_offsets_.begin(), post_offsets_.end() - 1);
        for (std::uint32_t i = 0; i < n_; ++i) {
            for (const std::uint32_t l : labels_.row(i)) post_ids_[fill[l]++] = i;
        }
    }

    if (!values_.empty()) {
        by_value_.resize(n_);
        std::iota(by_value_.begin(), by_value_.end(), 0U);
        // Ties by id keep the order, and so everything built from it, deterministic.
        std::sort(by_value_.begin(), by_value_.end(), [this](std::uint32_t a, std::uint32_t b) {
            return values_[a] < values_[b] || (values_[a] == values_[b] && a < b);
        });
        sorted_values_.resize(n_);
        for (std::size_t j = 0; j < n_; ++j) sorted_values_[j] = values_[by_value_[j]];
    }
}

std::span<const std::uint32_t> FilterIndex::postings(std::uint32_t label) const noexcept {
    if (std::size_t{label} + 1 >= post_offsets_.size()) return {};
    return {post_ids_.data() + post_offsets_[label], post_ids_.data() + post_offsets_[label + 1]};
}

std::size_t FilterIndex::label_count(std::uint32_t label) const noexcept { return postings(label).size(); }

AllowSet FilterIndex::allow(const Filter& filter) const {
    const bool label_terms = !filter.any_of.empty() || !filter.all_of.empty();
    if (label_terms && !has_labels_) throw std::invalid_argument("filter names labels, but the index has none");
    if (filter.range && values_.empty()) throw std::invalid_argument("filter has a range, but the index has no values");

    AllowSet result(n_, true);
    bool first = true;
    auto combine = [&](AllowSet term) {
        if (first) {
            result = std::move(term);
            first = false;
        } else {
            result.intersect(term);
        }
    };

    if (!filter.any_of.empty()) {
        AllowSet term(n_);
        for (const std::uint32_t l : filter.any_of) {
            for (const std::uint32_t id : postings(l)) term.set(id);
        }
        combine(std::move(term));
    }
    if (!filter.all_of.empty()) {
        // Walk the shortest list and check each id's own (sorted) labels for
        // the rest: cost is the shortest list times the term count.
        std::uint32_t shortest = filter.all_of.front();
        for (const std::uint32_t l : filter.all_of) {
            if (postings(l).size() < postings(shortest).size()) shortest = l;
        }
        AllowSet term(n_);
        for (const std::uint32_t id : postings(shortest)) {
            const auto row = labels_.row(id);
            const bool has_all = std::all_of(filter.all_of.begin(), filter.all_of.end(), [&](std::uint32_t l) {
                return std::binary_search(row.begin(), row.end(), l);
            });
            if (has_all) term.set(id);
        }
        combine(std::move(term));
    }
    if (filter.range) {
        const auto [lo, hi] = *filter.range;
        AllowSet term(n_);
        if (lo <= hi) {
            const auto begin = std::lower_bound(sorted_values_.begin(), sorted_values_.end(), lo);
            const auto end = std::upper_bound(begin, sorted_values_.end(), hi);
            for (auto it = begin; it != end; ++it) {
                term.set(by_value_[static_cast<std::size_t>(it - sorted_values_.begin())]);
            }
        }
        combine(std::move(term));
    }
    result.recount();
    return result;
}

bool FilterIndex::matches(std::uint32_t id, const Filter& filter) const {
    if (id >= n_) return false;
    if (!filter.any_of.empty() || !filter.all_of.empty()) {
        if (!has_labels_) throw std::invalid_argument("filter names labels, but the index has none");
        const auto row = labels_.row(id);
        auto has = [&](std::uint32_t l) { return std::binary_search(row.begin(), row.end(), l); };
        if (!filter.any_of.empty() && std::none_of(filter.any_of.begin(), filter.any_of.end(), has)) return false;
        if (!std::all_of(filter.all_of.begin(), filter.all_of.end(), has)) return false;
    }
    if (filter.range) {
        if (values_.empty()) throw std::invalid_argument("filter has a range, but the index has no values");
        const std::int64_t v = values_[id];
        if (v < filter.range->first || v > filter.range->second) return false;
    }
    return true;
}

std::size_t FilterIndex::memory_bytes() const noexcept {
    return sizeof(*this) + labels_.offsets.capacity() * sizeof(std::uint64_t) +
           labels_.labels.capacity() * sizeof(std::uint32_t) +
           post_offsets_.capacity() * sizeof(std::uint64_t) + post_ids_.capacity() * sizeof(std::uint32_t) +
           values_.capacity() * sizeof(std::int64_t) + by_value_.capacity() * sizeof(std::uint32_t) +
           sorted_values_.capacity() * sizeof(std::int64_t);
}

// ---- Files ------------------------------------------------------------------

LabelSets read_spmat(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open");
    std::int64_t shape[3] = {0, 0, 0};  // rows, columns, non-zeros
    read_exact(in, path, shape, 3);
    if (shape[0] < 0 || shape[1] < 0 || shape[2] < 0) fail(path, "negative size in header");
    const auto rows = static_cast<std::size_t>(shape[0]);
    const auto nnz = static_cast<std::size_t>(shape[2]);

    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) fail(path, "cannot stat: " + ec.message());
    const std::uintmax_t expected = 24 + 8 * (std::uintmax_t{rows} + 1) + 8 * std::uintmax_t{nnz};
    if (size != expected) {
        fail(path, "header implies " + std::to_string(expected) + " bytes, file has " + std::to_string(size));
    }

    LabelSets out;
    std::vector<std::int64_t> indptr(rows + 1);
    read_exact(in, path, indptr.data(), indptr.size());
    std::vector<std::int32_t> indices(nnz);
    read_exact(in, path, indices.data(), indices.size());
    if (indptr.front() != 0 || indptr.back() != static_cast<std::int64_t>(nnz)) fail(path, "bad row pointers");
    out.offsets.resize(rows + 1);
    for (std::size_t i = 0; i <= rows; ++i) {
        if (i > 0 && indptr[i] < indptr[i - 1]) fail(path, "row pointers decrease");
        out.offsets[i] = static_cast<std::uint64_t>(indptr[i]);
    }
    out.labels.resize(nnz);
    for (std::size_t j = 0; j < nnz; ++j) {
        if (indices[j] < 0 || indices[j] >= shape[1]) fail(path, "column index out of range");
        out.labels[j] = static_cast<std::uint32_t>(indices[j]);
    }
    return out;  // the float32 values that follow are not used
}

void write_spmat(const std::filesystem::path& path, const LabelSets& labels, std::size_t columns) {
    for (const std::uint32_t l : labels.labels) {
        if (l >= columns) fail(path, "label " + std::to_string(l) + " is not below the column count");
    }
    write_atomically(path, [&](std::ofstream& out) {
        const std::int64_t shape[3] = {static_cast<std::int64_t>(labels.rows()), static_cast<std::int64_t>(columns),
                                       static_cast<std::int64_t>(labels.labels.size())};
        write_raw(out, shape, 3);
        std::vector<std::int64_t> indptr(labels.offsets.begin(), labels.offsets.end());
        write_raw(out, indptr.data(), indptr.size());
        std::vector<std::int32_t> indices(labels.labels.begin(), labels.labels.end());
        write_raw(out, indices.data(), indices.size());
        const std::vector<float> ones(labels.labels.size(), 1.0f);
        write_raw(out, ones.data(), ones.size());
    });
}

std::vector<std::int64_t> read_i64bin(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open");
    std::uint32_t header[2] = {0, 0};
    read_exact(in, path, header, 2);
    if (header[1] != 1) fail(path, "dimension must be 1, header says " + std::to_string(header[1]));
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) fail(path, "cannot stat: " + ec.message());
    if (size != 8 + 8 * std::uintmax_t{header[0]}) fail(path, "size does not match the header");
    std::vector<std::int64_t> values(header[0]);
    read_exact(in, path, values.data(), values.size());
    return values;
}

void write_i64bin(const std::filesystem::path& path, std::span<const std::int64_t> values) {
    if (values.size() > std::numeric_limits<std::uint32_t>::max()) fail(path, "too many values for a uint32 count");
    write_atomically(path, [&](std::ofstream& out) {
        const std::uint32_t header[2] = {static_cast<std::uint32_t>(values.size()), 1};
        write_raw(out, header, 2);
        write_raw(out, values.data(), values.size());
    });
}

}  // namespace lodestone
