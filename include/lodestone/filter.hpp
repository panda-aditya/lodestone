#pragma once

// Attributes and filters for filtered search (D-009, D-047; design in
// docs/FILTERED_SEARCH.md section 4).
//
// Each vector may carry a set of integer labels and one int64 attribute. A
// Filter asks for vectors that have any of `any_of`, all of `all_of`, and an
// attribute inside the closed `range`; an empty part is no constraint.
//
// A FilterIndex turns a Filter into an AllowSet: a bitset over the
// collection's ids, with the exact number of ids it allows. Search code only
// ever sees the AllowSet, so the same predicate can be handed to Lodestone's
// traversal, its exact scan, or another library's filter callback.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace lodestone {

// Every member has a default, so a filter can name only the terms it uses:
// Filter{.all_of = {3}}.
struct Filter {
    std::vector<std::uint32_t> any_of{};
    std::vector<std::uint32_t> all_of{};
    std::optional<std::pair<std::int64_t, std::int64_t>> range{};  // closed [lo, hi]
};

// Labels of n vectors in compressed sparse row form: vector i's labels are
// labels[offsets[i], offsets[i + 1]). offsets has n + 1 entries.
struct LabelSets {
    std::vector<std::uint64_t> offsets{0};
    std::vector<std::uint32_t> labels;

    [[nodiscard]] std::size_t rows() const noexcept { return offsets.size() - 1; }
    [[nodiscard]] std::span<const std::uint32_t> row(std::size_t i) const noexcept {
        return {labels.data() + offsets[i], labels.data() + offsets[i + 1]};
    }
};

// A set of ids in [0, size()), stored as one bit per id.
class AllowSet {
public:
    AllowSet() = default;
    explicit AllowSet(std::size_t n, bool all = false);

    [[nodiscard]] bool test(std::uint32_t id) const noexcept {
        return ((words_[id >> 6] >> (id & 63U)) & 1U) != 0;
    }
    void set(std::uint32_t id) noexcept { words_[id >> 6] |= std::uint64_t{1} << (id & 63U); }
    void clear(std::uint32_t id) noexcept { words_[id >> 6] &= ~(std::uint64_t{1} << (id & 63U)); }
    // Keeps only ids that are also in `other` (same size).
    void intersect(const AllowSet& other) noexcept;
    // Recounts the set bits; call after set(), clear() or intersect().
    void recount() noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] std::size_t count() const noexcept { return count_; }
    // The bits: id i is bit i % 64 of word i / 64.
    [[nodiscard]] const std::vector<std::uint64_t>& words() const noexcept { return words_; }
    // The first allowed id at or after `from`, wrapping around to 0; size() if
    // the set is empty.
    [[nodiscard]] std::size_t next_from(std::size_t from) const noexcept;
    // Calls f(id) for every allowed id in increasing order.
    template <typename F>
    void for_each(F&& f) const {
        for (std::size_t w = 0; w < words_.size(); ++w) {
            std::uint64_t bits = words_[w];
            while (bits != 0) {
                const unsigned b = static_cast<unsigned>(std::countr_zero(bits));
                f(static_cast<std::uint32_t>(w * 64 + b));
                bits &= bits - 1;
            }
        }
    }

private:
    std::vector<std::uint64_t> words_;
    std::size_t n_ = 0;
    std::size_t count_ = 0;
};

class FilterIndex {
public:
    // `labels` and `values` describe the same vectors; either may be empty
    // (no labels / no attribute), but if both are given their sizes must
    // match. Each vector's labels are sorted and deduplicated on the way in.
    FilterIndex(LabelSets labels, std::vector<std::int64_t> values);

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] bool has_labels() const noexcept { return has_labels_; }
    [[nodiscard]] bool has_values() const noexcept { return !values_.empty(); }
    // Number of vectors carrying `label` (0 for a label never used).
    [[nodiscard]] std::size_t label_count(std::uint32_t label) const noexcept;

    // Ids passing `filter`. A filter that names labels or a range on an index
    // without them throws std::invalid_argument.
    [[nodiscard]] AllowSet allow(const Filter& filter) const;
    [[nodiscard]] std::size_t count(const Filter& filter) const { return allow(filter).count(); }
    // Checks one id without building a set (used by tests and as a reference).
    [[nodiscard]] bool matches(std::uint32_t id, const Filter& filter) const;

    [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
    [[nodiscard]] std::span<const std::uint32_t> postings(std::uint32_t label) const noexcept;

    std::size_t n_ = 0;
    bool has_labels_ = false;
    LabelSets labels_;                          // per vector, sorted
    std::vector<std::uint64_t> post_offsets_;   // per label, into post_ids_
    std::vector<std::uint32_t> post_ids_;       // ids carrying each label, sorted
    std::vector<std::int64_t> values_;          // per vector
    std::vector<std::uint32_t> by_value_;       // ids ordered by (value, id)
    std::vector<std::int64_t> sorted_values_;   // values_ in by_value_ order
};

// Reads labels from big-ann-benchmarks' .spmat CSR format (int64 rows,
// columns, non-zeros; int64 row pointers; int32 column indices; float32
// values, which are ignored).
[[nodiscard]] LabelSets read_spmat(const std::filesystem::path& path);
void write_spmat(const std::filesystem::path& path, const LabelSets& labels,
                 std::size_t columns);

// Reads an .i64bin file: uint32 count, uint32 dimension (must be 1), then
// count little-endian int64 values.
[[nodiscard]] std::vector<std::int64_t> read_i64bin(const std::filesystem::path& path);
void write_i64bin(const std::filesystem::path& path, std::span<const std::int64_t> values);

}  // namespace lodestone
