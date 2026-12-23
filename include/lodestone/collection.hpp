#pragma once

// A collection of records that can be changed while it is searched, and that
// survives a crash (Phase 8; D-029, D-073, D-074).
//
// Each record has a 64-bit id chosen by the caller, a vector, any number of
// labels and optionally one integer value to filter on. One writer at a time
// changes the collection; searches run on any number of threads meanwhile and
// never wait for it. A search sees the collection as it was at one moment: all
// of a batch or none of it.
//
// Removing a record hides it at once and leaves its node in the graph, where
// searches still walk through it. When enough nodes are hidden, a compaction
// links their neighbours to one another and frees the slots for new records.
//
// With a directory, every change is appended to a log and forced to disk before
// it is applied and before the call returns. Opening the directory again loads
// the last snapshot and replays the log. Changes are applied by one thread and
// decide nothing by time or thread timing, so replaying them rebuilds the same
// graph, byte for byte: state_hash() before a crash equals state_hash() after.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "lodestone/distance.hpp"
#include "lodestone/filter.hpp"
#include "lodestone/hnsw.hpp"

namespace lodestone {

// Fixed when the collection is created, and stored with it.
struct CollectionConfig {
    std::size_t dim = 0;
    Metric metric = Metric::Cosine;
    HnswParams hnsw{};
    // Most records it can hold. Memory for all of them is reserved up front.
    std::size_t capacity = 0;
    // Compact once hidden nodes are more than this share of all nodes in the
    // graph (and at least kMinHidden). 0 leaves it to compact() and to inserts
    // that need the room.
    double compact_share = 0.1;
    static constexpr std::size_t kMinHidden = 64;
};

// May differ each time the collection is opened.
struct CollectionOptions {
    // Force the log to disk before a change is acknowledged. Off, a change
    // survives the process being killed but not the machine losing power.
    bool sync = true;
    // Write a snapshot and start a new log once the log is this long; 0 never does.
    std::uint64_t checkpoint_bytes = std::uint64_t{256} << 20;
};

struct Record {
    std::uint64_t id = 0;
    std::vector<float> vector{};
    std::vector<std::uint32_t> labels{};
    std::optional<std::int64_t> value{};
};

struct Hit {
    std::uint64_t id;
    float distance;
    friend bool operator==(const Hit&, const Hit&) = default;
};

struct CollectionStats {
    std::size_t records = 0;       // visible records
    std::size_t hidden = 0;        // removed, still in the graph
    std::size_t capacity = 0;
    std::uint64_t sequence = 0;    // number of the last change applied
    std::uint64_t compactions = 0; // since it was opened
    std::uint64_t log_bytes = 0;   // current log file; 0 without a directory
};

// What opening a directory found.
struct RecoveryReport {
    std::uint64_t snapshot_sequence = 0;
    std::uint64_t replayed = 0;       // changes taken from the log
    std::uint64_t dropped_bytes = 0;  // an unfinished change cut from the log's end
};

class Collection {
public:
    // In memory only.
    explicit Collection(const CollectionConfig& config);
    // Creates `dir`, which must not hold a collection yet.
    static Collection create(const std::filesystem::path& dir, const CollectionConfig& config,
                             const CollectionOptions& options = {});
    // Opens what create() made. Throws std::runtime_error if a file is damaged
    // anywhere but at the log's end, or if another process has it open.
    static Collection open(const std::filesystem::path& dir, const CollectionOptions& options = {},
                           RecoveryReport* report = nullptr);
    ~Collection();
    Collection(Collection&&) noexcept;
    Collection& operator=(Collection&&) noexcept;

    // Adds records, replacing those whose id is already present. Checked in full
    // before anything is written: a wrong dimension, a NaN or infinity, a zero
    // vector under Cosine, or too many records throws and changes nothing.
    // A replacement takes a new slot before the old one is freed, so a batch needs
    // room for all its records, including those that replace one.
    void upsert(std::span<const Record> records);
    // Removes the ids that are present and returns how many were.
    std::size_t remove(std::span<const std::uint64_t> ids);
    // Compacts now.
    void compact();
    // Writes a snapshot and starts a new log.
    void checkpoint();

    // The k nearest visible records passing `filter`, closest first. `params`
    // are the planner's (FilterSearchParams); the defaults are D-066's.
    [[nodiscard]] std::vector<Hit> search(std::span<const float> query, std::size_t k, std::size_t ef,
                                          const Filter& filter = {},
                                          const FilterSearchParams& params = default_planner(),
                                          FilterSearchStats* stats = nullptr) const;
    [[nodiscard]] static FilterSearchParams default_planner() noexcept;
    // The record, its vector normalised if the metric is Cosine.
    [[nodiscard]] std::optional<Record> get(std::uint64_t id) const;

    [[nodiscard]] const CollectionConfig& config() const noexcept;
    [[nodiscard]] CollectionStats stats() const;
    // A hash of everything a snapshot would hold.
    [[nodiscard]] std::uint64_t state_hash() const;
    // Checks the graph against the records; empty if it holds together, or else
    // the first problem. For tests and for a check after recovery.
    [[nodiscard]] std::string verify() const;

private:
    struct Impl;
    explicit Collection(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lodestone
