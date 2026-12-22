#include "lodestone/collection.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "durable_file.hpp"

namespace lodestone {
namespace {

using Bytes = std::vector<std::byte>;
using durable::AppendFile;

constexpr std::uint32_t kFormatVersion = 1;
constexpr char kSnapshotMagic[9] = "LDSTCOLL";
constexpr char kLogMagic[9] = "LDSTWAL1";
// [magic 8][version u32][first sequence u64][crc32c u32 of the 20 bytes before]
constexpr std::size_t kLogHeaderBytes = 24;
// [payload length u32][crc32c u32][sequence u64][operation u8], then the payload.
// The checksum covers everything in the record but itself.
constexpr std::size_t kRecordHeaderBytes = 17;

enum class Op : std::uint8_t { Upsert = 1, Remove = 2, Compact = 3 };

static_assert(std::endian::native == std::endian::little, "Lodestone's files are little-endian");

template <typename T>
void put(Bytes& out, T v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}
template <typename T>
void put_all(Bytes& out, std::span<const T> v) {
    const auto b = std::as_bytes(v);
    out.insert(out.end(), b.begin(), b.end());
}

// Reads values off the front of a buffer; throws if it runs out.
class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : rest_(bytes) {}
    template <typename T>
    T get() {
        T v;
        std::memcpy(&v, take(sizeof(T)).data(), sizeof(T));
        return v;
    }
    template <typename T>
    std::vector<T> get_all(std::size_t n) {
        if (n > rest_.size() / sizeof(T)) throw std::runtime_error("unexpected end of data");
        const auto b = take(n * sizeof(T));
        std::vector<T> v(n);
        if (n > 0) std::memcpy(v.data(), b.data(), b.size());
        return v;
    }
    std::span<const std::byte> take(std::size_t n) {
        if (n > rest_.size()) throw std::runtime_error("unexpected end of data");
        const auto b = rest_.first(n);
        rest_ = rest_.subspan(n);
        return b;
    }
    [[nodiscard]] bool done() const noexcept { return rest_.empty(); }

private:
    std::span<const std::byte> rest_;
};

std::uint64_t fnv1a(std::span<const std::byte> bytes) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    for (const std::byte b : bytes) {
        h ^= static_cast<std::uint64_t>(b);
        h *= 0x100000001B3ULL;
    }
    return h;
}

std::string numbered(const char* prefix, std::uint64_t n, const char* suffix) {
    std::array<char, 64> name{};
    std::snprintf(name.data(), name.size(), "%s%020llu%s", prefix, static_cast<unsigned long long>(n), suffix);
    return name.data();
}

// The files in `dir` that numbered() named, in order of their numbers.
std::vector<std::pair<std::uint64_t, std::filesystem::path>> list_numbered(const std::filesystem::path& dir,
                                                                           const std::string& prefix,
                                                                           const std::string& suffix) {
    std::vector<std::pair<std::uint64_t, std::filesystem::path>> found;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.size() != prefix.size() + 20 + suffix.size() || !name.starts_with(prefix) || !name.ends_with(suffix)) {
            continue;
        }
        const std::string digits = name.substr(prefix.size(), 20);
        if (digits.find_first_not_of("0123456789") != std::string::npos) continue;
        found.emplace_back(std::stoull(digits), entry.path());
    }
    std::sort(found.begin(), found.end());
    return found;
}

// Lets the writer wait until every search that was running has finished, while
// new ones keep starting. Searches are counted under the current period; drain()
// starts a new period and waits for the old one's count to reach zero.
class Readers {
public:
    std::size_t enter() {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++active_[period_];
        return period_;
    }
    void leave(std::size_t period) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (--active_[period] == 0) idle_.notify_all();
    }
    // One caller at a time (the writer).
    void drain() {
        std::unique_lock<std::mutex> lock(mutex_);
        const std::size_t old = period_;
        period_ = 1 - period_;  // empty: the previous drain() waited for it
        idle_.wait(lock, [&] { return active_[old] == 0; });
    }

private:
    std::mutex mutex_;
    std::condition_variable idle_;
    std::array<std::size_t, 2> active_{};
    std::size_t period_ = 0;
};

class ReadLease {
public:
    explicit ReadLease(Readers& readers) : readers_(readers), period_(readers.enter()) {}
    ~ReadLease() { readers_.leave(period_); }
    ReadLease(const ReadLease&) = delete;
    ReadLease& operator=(const ReadLease&) = delete;

private:
    Readers& readers_;
    std::size_t period_;
};

// A shared mutex under which a stream of readers cannot keep the writer out: a
// waiting writer holds the gate, so readers that come later queue behind it.
class FairSharedMutex {
public:
    void lock() {
        gate_.lock();
        mutex_.lock();
        gate_.unlock();
    }
    void unlock() { mutex_.unlock(); }
    void lock_shared() {
        const std::lock_guard<std::mutex> through(gate_);
        mutex_.lock_shared();
    }
    void unlock_shared() { mutex_.unlock_shared(); }

private:
    std::mutex gate_;
    std::shared_mutex mutex_;
};

void check(const CollectionConfig& c) {
    if (c.dim == 0 || c.dim > 65536) throw std::invalid_argument("collection: dimension must be 1 to 65536");
    if (c.capacity == 0) throw std::invalid_argument("collection: capacity must be positive");
    if (!(c.compact_share >= 0.0 && c.compact_share <= 1.0)) {
        throw std::invalid_argument("collection: compact_share must be between 0 and 1");
    }
}

}  // namespace

struct Collection::Impl {
    CollectionConfig config;
    CollectionOptions options;

    // Changed by the writer only; searches read the graph while it does.
    HnswIndex index;
    mutable Readers readers;

    // Everything from here to `published` is written under an exclusive lock
    // and read under a shared one, both held briefly. Slot i is node i of the graph.
    mutable FairSharedMutex attributes;
    std::unordered_map<std::uint64_t, std::uint32_t> slot_of;
    std::vector<std::uint64_t> ids;
    std::vector<std::vector<std::uint32_t>> labels;               // sorted, without repeats
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> carrying;  // label -> slots
    std::vector<std::int64_t> values;
    AllowSet has_value;
    // The slots of the visible records. Replaced, never modified, by each change,
    // so a search keeps the set it started with.
    std::shared_ptr<const AllowSet> live;
    CollectionStats published;

    // The writer's own.
    mutable std::mutex writer;
    AllowSet dead;                    // hidden, still linked
    std::vector<std::uint32_t> free;  // released slots, largest first
    std::uint64_t sequence = 0;
    std::uint64_t compactions = 0;
    bool broken = false;

    std::filesystem::path dir;  // empty: in memory only
    std::unique_ptr<durable::DirectoryLock> lock;
    AppendFile log;
    std::uint64_t snapshot_sequence = 0;

    Impl(const CollectionConfig& c, HnswIndex graph)
        : config(c),
          index(std::move(graph)),
          ids(c.capacity, 0),
          labels(c.capacity),
          values(c.capacity, 0),
          has_value(c.capacity),
          live(std::make_shared<AllowSet>(c.capacity)),
          dead(c.capacity) {
        publish_stats();
    }

    // --- changes -----------------------------------------------------------

    // Under the exclusive lock, or before anyone else can see the collection.
    void publish_stats() {
        published.records = live->count();
        published.hidden = dead.count();
        published.capacity = config.capacity;
        published.sequence = sequence;
        published.compactions = compactions;
        published.log_bytes = log.size();
    }

    void apply_upsert(std::span<const Record> records) {
        if (records.size() > free.size() + (config.capacity - index.size())) compact_now();
        std::vector<std::uint32_t> slots;
        slots.reserve(records.size());
        for (const Record& r : records) {
            if (free.empty()) {
                slots.push_back(index.add_shared(r.vector));
            } else {
                slots.push_back(free.back());
                free.pop_back();
                index.reuse_shared(slots.back(), r.vector);
            }
        }
        // The nodes are linked but not in any search's allow set until here.
        auto next = std::make_shared<AllowSet>(*live);
        {
            const std::unique_lock<FairSharedMutex> exclusive(attributes);
            for (std::size_t i = 0; i < records.size(); ++i) {
                const Record& r = records[i];
                const std::uint32_t slot = slots[i];
                ids[slot] = r.id;
                std::vector<std::uint32_t> own = r.labels;
                std::sort(own.begin(), own.end());
                own.erase(std::unique(own.begin(), own.end()), own.end());
                for (const std::uint32_t l : own) carrying[l].push_back(slot);
                labels[slot] = std::move(own);
                values[slot] = r.value.value_or(0);
                if (r.value) has_value.set(slot);
                const auto [at, inserted] = slot_of.try_emplace(r.id, slot);
                if (!inserted) {
                    next->clear(at->second);
                    dead.set(at->second);
                    at->second = slot;
                }
                next->set(slot);
            }
            next->recount();
            dead.recount();
            live = std::move(next);
            publish_stats();
        }
        compact_if_due();
    }

    void apply_remove(std::span<const std::uint64_t> gone) {
        auto next = std::make_shared<AllowSet>(*live);
        {
            const std::unique_lock<FairSharedMutex> exclusive(attributes);
            for (const std::uint64_t id : gone) {
                const auto at = slot_of.find(id);
                if (at == slot_of.end()) continue;
                next->clear(at->second);
                dead.set(at->second);
                slot_of.erase(at);
            }
            next->recount();
            dead.recount();
            live = std::move(next);
            publish_stats();
        }
        compact_if_due();
    }

    void compact_if_due() {
        const auto all = static_cast<double>(live->count() + dead.count());
        if (config.compact_share > 0.0 && dead.count() >= CollectionConfig::kMinHidden &&
            static_cast<double>(dead.count()) > config.compact_share * all) {
            compact_now();
        }
    }

    void compact_now() {
        if (dead.count() == 0) return;
        index.repair_shared(*live, dead);
        // Searches that started before the repair may still be on dead nodes.
        // Later ones cannot reach them.
        readers.drain();
        std::vector<std::uint32_t> touched;
        dead.for_each([&](std::uint32_t slot) {
            index.release(slot);
            free.push_back(slot);
            touched.insert(touched.end(), labels[slot].begin(), labels[slot].end());
        });
        std::sort(free.begin(), free.end(), std::greater<>{});
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

        const std::unique_lock<FairSharedMutex> exclusive(attributes);
        for (const std::uint32_t l : touched) {
            auto& slots = carrying[l];
            std::erase_if(slots, [&](std::uint32_t s) { return dead.test(s); });
            if (slots.empty()) carrying.erase(l);
        }
        dead.for_each([&](std::uint32_t slot) {
            ids[slot] = 0;
            labels[slot].clear();
            values[slot] = 0;
            has_value.clear(slot);
        });
        dead = AllowSet(config.capacity);
        ++compactions;
        publish_stats();
    }

    // Logs a change, then applies it.
    template <typename Apply>
    void commit(Op op, const Bytes& payload, Apply&& apply) {
        if (broken) throw std::runtime_error("collection: an earlier write failed; open the directory again");
        if (!dir.empty()) {
            const std::uint64_t start = log.size();
            const Bytes record = encode_record(sequence + 1, op, payload);
            try {
                log.append(record);
            } catch (...) {
                // Part of the record may be there: take it back, or stop here.
                try {
                    log.truncate(start);
                } catch (...) {
                    broken = true;
                }
                throw;
            }
            if (options.sync) {
                try {
                    log.sync();
                } catch (...) {
                    // After a failed fsync the system may have dropped the data
                    // and report success next time, so nothing more is accepted.
                    broken = true;
                    throw;
                }
            }
        }
        ++sequence;
        try {
            apply();
        } catch (...) {
            broken = true;  // logged, but only partly applied here
            throw;
        }
        if (!dir.empty() && options.checkpoint_bytes > 0 && log.size() > options.checkpoint_bytes) {
            try {
                write_snapshot();
            } catch (const std::exception&) {
                // The change itself is safe in the log, so it is not reported as
                // failed. The next one tries again, unless `broken` was set.
            }
        }
    }

    void validate(std::span<const Record> records) const {
        if (records.size() > config.capacity - live->count()) {
            throw std::length_error("collection: no room for " + std::to_string(records.size()) + " more records");
        }
        for (const Record& r : records) {
            const std::string which = "collection: record " + std::to_string(r.id);
            if (r.vector.size() != config.dim) throw std::invalid_argument(which + " has the wrong dimension");
            if (!std::all_of(r.vector.begin(), r.vector.end(), [](float x) { return std::isfinite(x); })) {
                throw std::invalid_argument(which + " has a value that is not a finite number");
            }
            if (config.metric == Metric::Cosine) {
                const float square = inner_product(r.vector.data(), r.vector.data(), config.dim);
                if (square == 0.0f || !std::isfinite(square)) {
                    throw std::invalid_argument(which + " has a vector that cannot be normalised");
                }
            }
        }
    }

    // --- bytes ---------------------------------------------------------------

    static Bytes encode_record(std::uint64_t seq, Op op, const Bytes& payload) {
        if (payload.size() > UINT32_MAX) throw std::length_error("collection: one change is limited to 4 GiB");
        Bytes out;
        out.reserve(kRecordHeaderBytes + payload.size());
        put(out, static_cast<std::uint32_t>(payload.size()));
        put(out, std::uint32_t{0});
        put(out, seq);
        put(out, static_cast<std::uint8_t>(op));
        put_all<std::byte>(out, payload);
        const std::uint32_t crc = record_crc(out);
        std::memcpy(out.data() + 4, &crc, 4);
        return out;
    }
    static std::uint32_t record_crc(std::span<const std::byte> record) {
        return durable::crc32c(record.subspan(8), durable::crc32c(record.first(4)));
    }

    static Bytes encode(std::span<const Record> records) {
        Bytes out;
        put(out, static_cast<std::uint32_t>(records.size()));
        for (const Record& r : records) {
            put(out, r.id);
            put(out, static_cast<std::uint8_t>(r.value.has_value()));
            put(out, r.value.value_or(0));
            put(out, static_cast<std::uint32_t>(r.labels.size()));
            put_all<std::uint32_t>(out, r.labels);
            put_all<float>(out, r.vector);
        }
        return out;
    }
    static Bytes encode(std::span<const std::uint64_t> gone) {
        Bytes out;
        put(out, static_cast<std::uint32_t>(gone.size()));
        put_all(out, gone);
        return out;
    }

    void replay(Op op, std::span<const std::byte> payload) {
        Reader in(payload);
        switch (op) {
            case Op::Upsert: {
                std::vector<Record> records(in.get<std::uint32_t>());
                for (Record& r : records) {
                    r.id = in.get<std::uint64_t>();
                    const bool valued = in.get<std::uint8_t>() != 0;
                    const auto value = in.get<std::int64_t>();
                    if (valued) r.value = value;
                    r.labels = in.get_all<std::uint32_t>(in.get<std::uint32_t>());
                    r.vector = in.get_all<float>(config.dim);
                }
                apply_upsert(records);
                break;
            }
            case Op::Remove: apply_remove(in.get_all<std::uint64_t>(in.get<std::uint32_t>())); break;
            case Op::Compact: compact_now(); break;
            default: throw std::runtime_error("unknown operation in the log");
        }
        if (!in.done()) throw std::runtime_error("a log record is longer than its content");
    }

    // Snapshot, all little-endian (D-074): magic, version, sequence, config; the
    // graph in HnswIndex's format, its length first; for each slot its state
    // (0 free, 1 visible, 2 hidden), id, value and labels; a FNV-1a hash.
    [[nodiscard]] Bytes encode_state() const {
        Bytes out;
        put_all<char>(out, std::span(kSnapshotMagic, 8));
        put(out, kFormatVersion);
        put(out, sequence);
        put(out, static_cast<std::uint32_t>(config.dim));
        put(out, static_cast<std::uint32_t>(config.metric));
        put(out, config.hnsw.M);
        put(out, config.hnsw.ef_construction);
        put(out, config.hnsw.seed);
        put(out, static_cast<std::uint64_t>(config.capacity));
        put(out, config.compact_share);
        const Bytes graph = index.serialize();
        put(out, static_cast<std::uint64_t>(graph.size()));
        put_all<std::byte>(out, graph);
        for (std::uint32_t slot = 0; slot < index.size(); ++slot) {
            put(out, static_cast<std::uint8_t>(live->test(slot) ? 1 : dead.test(slot) ? 2 : 0));
            put(out, ids[slot]);
            put(out, static_cast<std::uint8_t>(has_value.test(slot)));
            put(out, values[slot]);
            put(out, static_cast<std::uint32_t>(labels[slot].size()));
            put_all<std::uint32_t>(out, labels[slot]);
        }
        put(out, fnv1a(out));
        return out;
    }

    static std::unique_ptr<Impl> decode_state(std::span<const std::byte> bytes) {
        if (bytes.size() < 20 || std::memcmp(bytes.data(), kSnapshotMagic, 8) != 0) {
            throw std::runtime_error("not a Lodestone snapshot");
        }
        std::uint64_t hash = 0;
        std::memcpy(&hash, bytes.data() + bytes.size() - 8, 8);
        if (fnv1a(bytes.first(bytes.size() - 8)) != hash) throw std::runtime_error("snapshot checksum mismatch");
        Reader in(bytes.subspan(8, bytes.size() - 16));
        if (const auto version = in.get<std::uint32_t>(); version != kFormatVersion) {
            throw std::runtime_error("snapshot format " + std::to_string(version) + ", this build reads " +
                                     std::to_string(kFormatVersion));
        }
        const auto seq = in.get<std::uint64_t>();
        CollectionConfig c;
        c.dim = in.get<std::uint32_t>();
        c.metric = static_cast<Metric>(in.get<std::uint32_t>());
        c.hnsw.M = in.get<std::uint32_t>();
        c.hnsw.ef_construction = in.get<std::uint32_t>();
        c.hnsw.seed = in.get<std::uint64_t>();
        c.capacity = static_cast<std::size_t>(in.get<std::uint64_t>());
        c.compact_share = in.get<double>();
        check(c);
        HnswIndex graph = HnswIndex::deserialize(in.take(static_cast<std::size_t>(in.get<std::uint64_t>())), c.capacity);
        if (graph.dim() != c.dim || graph.metric() != c.metric || !(graph.params() == c.hnsw) ||
            graph.capacity() != c.capacity) {
            throw std::runtime_error("the snapshot's graph does not match its configuration");
        }
        auto impl = std::make_unique<Impl>(c, std::move(graph));
        Impl& d = *impl;
        AllowSet visible(c.capacity);
        for (std::uint32_t slot = 0; slot < d.index.size(); ++slot) {
            const auto state = in.get<std::uint8_t>();
            d.ids[slot] = in.get<std::uint64_t>();
            if (in.get<std::uint8_t>() != 0) d.has_value.set(slot);
            d.values[slot] = in.get<std::int64_t>();
            d.labels[slot] = in.get_all<std::uint32_t>(in.get<std::uint32_t>());
            for (const std::uint32_t l : d.labels[slot]) d.carrying[l].push_back(slot);
            if (state == 1) {
                visible.set(slot);
                if (!d.slot_of.emplace(d.ids[slot], slot).second) throw std::runtime_error("the snapshot has an id twice");
            } else if (state == 2) {
                d.dead.set(slot);
            } else {
                d.free.push_back(slot);
            }
        }
        if (!in.done()) throw std::runtime_error("the snapshot is longer than its content");
        std::reverse(d.free.begin(), d.free.end());
        visible.recount();
        d.dead.recount();
        d.live = std::make_shared<const AllowSet>(std::move(visible));
        d.sequence = seq;
        d.snapshot_sequence = seq;
        return impl;
    }

    // --- files -----------------------------------------------------------------

    void start_log(std::uint64_t first) {
        AppendFile next(dir / numbered("log-", first, ".wal"));
        next.truncate(0);
        Bytes header;
        put_all<char>(header, std::span(kLogMagic, 8));
        put(header, kFormatVersion);
        put(header, first);
        put(header, durable::crc32c(header));
        next.append(header);
        next.sync();
        durable::sync_directory(dir);
        log = std::move(next);
    }

    void write_snapshot() {
        if (sequence == snapshot_sequence) return;
        durable::write_whole(dir / numbered("snapshot-", sequence, ".lds"), encode_state());
        snapshot_sequence = sequence;
        try {
            start_log(sequence + 1);
        } catch (...) {
            // A half-made new log would make open() skip the old one, so nothing
            // more may be written to that.
            broken = true;
            throw;
        }
        remove_superseded();
    }

    // The new snapshot and log are on disk before anything older goes.
    void remove_superseded() const {
        for (const auto& [n, path] : list_numbered(dir, "snapshot-", ".lds")) {
            if (n < snapshot_sequence) std::filesystem::remove(path);
        }
        const auto logs = list_numbered(dir, "log-", ".wal");
        for (std::size_t i = 0; i + 1 < logs.size(); ++i) {
            if (logs[i + 1].first <= snapshot_sequence + 1) std::filesystem::remove(logs[i].second);
        }
    }

    // True if a whole record numbered `at_least` or later starts anywhere in `bytes`.
    static bool has_record(std::span<const std::byte> bytes, std::uint64_t at_least) {
        for (std::size_t at = 0; at + kRecordHeaderBytes <= bytes.size(); ++at) {
            Reader in(bytes.subspan(at));
            const auto length = in.get<std::uint32_t>();
            const auto crc = in.get<std::uint32_t>();
            const auto seq = in.get<std::uint64_t>();
            const auto op = in.get<std::uint8_t>();
            if (op < 1 || op > 3 || seq < at_least || seq > at_least + bytes.size()) continue;
            if (length > bytes.size() - at - kRecordHeaderBytes) continue;
            if (record_crc(bytes.subspan(at, kRecordHeaderBytes + length)) == crc) return true;
        }
        return false;
    }

    void replay_logs(RecoveryReport& report) {
        const auto logs = list_numbered(dir, "log-", ".wal");
        for (std::size_t i = 0; i < logs.size(); ++i) {
            const auto& [first, path] = logs[i];
            const bool last = i + 1 == logs.size();
            // Everything in it is in the snapshot.
            if (!last && logs[i + 1].first <= snapshot_sequence + 1) continue;
            const auto damaged = [&](const std::string& what) {
                return std::runtime_error(path.string() + ": " + what);
            };
            if (first > sequence + 1) throw damaged("changes are missing before number " + std::to_string(first));
            const Bytes bytes = durable::read_whole(path);
            if (last && bytes.size() < kLogHeaderBytes) {
                // The crash came while the file was being created.
                report.dropped_bytes += bytes.size();
                start_log(first);
                break;
            }
            const std::span<const std::byte> all(bytes);
            if (all.size() < kLogHeaderBytes || std::memcmp(all.data(), kLogMagic, 8) != 0) throw damaged("not a Lodestone log");
            Reader header(all.subspan(8, kLogHeaderBytes - 8));
            const auto version = header.get<std::uint32_t>();
            const auto stated = header.get<std::uint64_t>();
            if (header.get<std::uint32_t>() != durable::crc32c(all.first(kLogHeaderBytes - 4)) || stated != first) {
                throw damaged("its header is damaged");
            }
            if (version != kFormatVersion) throw damaged("written by another version");

            std::size_t at = kLogHeaderBytes;
            while (at < all.size()) {
                const auto rest = all.subspan(at);
                bool whole = rest.size() >= kRecordHeaderBytes;
                std::uint32_t length = 0;
                if (whole) {
                    std::memcpy(&length, rest.data(), 4);
                    whole = length <= rest.size() - kRecordHeaderBytes;
                }
                if (whole) {
                    std::uint32_t crc = 0;
                    std::memcpy(&crc, rest.data() + 4, 4);
                    whole = record_crc(rest.first(kRecordHeaderBytes + length)) == crc;
                }
                if (!whole) {
                    // Changes are written one after another, so an unfinished one
                    // can only be the last. Anything after it means damage.
                    if (!last || has_record(rest.subspan(1), sequence + 1)) {
                        throw damaged("damaged at byte " + std::to_string(at));
                    }
                    report.dropped_bytes += rest.size();
                    break;
                }
                Reader in(rest.subspan(8, kRecordHeaderBytes - 8 + length));
                const auto seq = in.get<std::uint64_t>();
                const auto op = static_cast<Op>(in.get<std::uint8_t>());
                if (seq > sequence + 1) throw damaged("changes are missing before number " + std::to_string(seq));
                if (seq == sequence + 1) {
                    ++sequence;
                    replay(op, in.take(length));
                    ++report.replayed;
                }
                at += kRecordHeaderBytes + length;
            }
            if (last) {
                log = AppendFile(path);
                if (at < all.size()) {
                    log.truncate(at);
                    log.sync();
                }
            }
        }
        if (logs.empty()) start_log(sequence + 1);
    }

    // --- reading -----------------------------------------------------------------

    // The visible slots passing `filter`. Under a shared lock on `attributes`.
    [[nodiscard]] AllowSet allow(const Filter& filter) const {
        std::optional<AllowSet> set;
        if (!filter.any_of.empty()) {
            set.emplace(config.capacity);
            for (const std::uint32_t l : filter.any_of) add_carrying(l, *set);
        }
        for (const std::uint32_t l : filter.all_of) {
            AllowSet with(config.capacity);
            add_carrying(l, with);
            if (set) {
                set->intersect(with);
            } else {
                set = std::move(with);
            }
        }
        if (!set) set = *live;
        set->intersect(*live);
        if (filter.range) {
            const auto [lo, hi] = *filter.range;
            set->intersect(has_value);
            set->for_each([&, lo = lo, hi = hi](std::uint32_t slot) {
                if (values[slot] < lo || values[slot] > hi) set->clear(slot);
            });
        }
        set->recount();
        return std::move(*set);
    }
    void add_carrying(std::uint32_t label, AllowSet& set) const {
        const auto at = carrying.find(label);
        if (at == carrying.end()) return;
        for (const std::uint32_t slot : at->second) set.set(slot);
    }
};

Collection::Collection(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Collection::Collection(const CollectionConfig& config) {
    check(config);
    impl_ = std::make_unique<Impl>(config, HnswIndex(config.dim, config.metric, config.hnsw, config.capacity));
}
Collection::~Collection() = default;
Collection::Collection(Collection&&) noexcept = default;
Collection& Collection::operator=(Collection&&) noexcept = default;

Collection Collection::create(const std::filesystem::path& dir, const CollectionConfig& config,
                              const CollectionOptions& options) {
    Collection made(config);
    Impl& d = *made.impl_;
    std::filesystem::create_directories(dir);
    d.lock = std::make_unique<durable::DirectoryLock>(dir);
    if (!list_numbered(dir, "snapshot-", ".lds").empty()) {
        throw std::runtime_error(dir.string() + " already holds a collection");
    }
    d.dir = dir;
    d.options = options;
    // The log first: a directory with a snapshot always has what open() needs.
    d.start_log(1);
    durable::write_whole(dir / numbered("snapshot-", 0, ".lds"), d.encode_state());
    d.publish_stats();
    return made;
}

Collection Collection::open(const std::filesystem::path& dir, const CollectionOptions& options, RecoveryReport* report) {
    if (!std::filesystem::is_directory(dir)) throw std::runtime_error(dir.string() + " is not a directory");
    auto lock = std::make_unique<durable::DirectoryLock>(dir);
    const auto snapshots = list_numbered(dir, "snapshot-", ".lds");
    if (snapshots.empty()) throw std::runtime_error(dir.string() + " holds no collection");
    std::unique_ptr<Impl> impl;
    try {
        impl = Impl::decode_state(durable::read_whole(snapshots.back().second));
    } catch (const std::exception& e) {
        throw std::runtime_error(snapshots.back().second.string() + ": " + e.what());
    }
    Impl& d = *impl;
    d.lock = std::move(lock);
    d.dir = dir;
    d.options = options;
    RecoveryReport found;
    found.snapshot_sequence = d.snapshot_sequence;
    d.replay_logs(found);
    d.remove_superseded();
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".part") std::filesystem::remove(entry.path());
    }
    d.publish_stats();
    if (report != nullptr) *report = found;
    return Collection(std::move(impl));
}

void Collection::upsert(std::span<const Record> records) {
    if (records.empty()) return;
    Impl& d = *impl_;
    const std::lock_guard<std::mutex> one(d.writer);
    d.validate(records);
    d.commit(Op::Upsert, d.dir.empty() ? Bytes{} : Impl::encode(records), [&] { d.apply_upsert(records); });
}

std::size_t Collection::remove(std::span<const std::uint64_t> ids) {
    Impl& d = *impl_;
    const std::lock_guard<std::mutex> one(d.writer);
    std::vector<std::uint64_t> present;
    for (const std::uint64_t id : ids) {
        if (d.slot_of.contains(id)) present.push_back(id);
    }
    std::sort(present.begin(), present.end());
    present.erase(std::unique(present.begin(), present.end()), present.end());
    if (present.empty()) return 0;
    d.commit(Op::Remove, Impl::encode(std::span<const std::uint64_t>(present)), [&] { d.apply_remove(present); });
    return present.size();
}

void Collection::compact() {
    Impl& d = *impl_;
    const std::lock_guard<std::mutex> one(d.writer);
    if (d.dead.count() == 0) return;
    d.commit(Op::Compact, {}, [&] { d.compact_now(); });
}

void Collection::checkpoint() {
    Impl& d = *impl_;
    const std::lock_guard<std::mutex> one(d.writer);
    if (d.dir.empty()) throw std::logic_error("collection: nothing to checkpoint without a directory");
    if (d.broken) throw std::runtime_error("collection: an earlier write failed; open the directory again");
    d.write_snapshot();
    const std::unique_lock<FairSharedMutex> exclusive(d.attributes);
    d.publish_stats();
}

FilterSearchParams Collection::default_planner() noexcept {
    return {.exact_threshold = 2000, .probe_limit = 200.0, .navigate_rate = 0.3};
}

std::vector<Hit> Collection::search(std::span<const float> query, std::size_t k, std::size_t ef, const Filter& filter,
                                    const FilterSearchParams& params, FilterSearchStats* stats) const {
    const Impl& d = *impl_;
    if (query.size() != d.config.dim) throw std::invalid_argument("collection: the query has the wrong dimension");
    if (!std::all_of(query.begin(), query.end(), [](float x) { return std::isfinite(x); })) {
        throw std::invalid_argument("collection: the query has a value that is not a finite number");
    }
    // Slots this search can see are not reused until the lease ends.
    const ReadLease lease(d.readers);
    const bool filtered = !filter.any_of.empty() || !filter.all_of.empty() || filter.range.has_value();
    std::shared_ptr<const AllowSet> allow;
    {
        const std::shared_lock<FairSharedMutex> shared(d.attributes);
        allow = filtered ? std::make_shared<const AllowSet>(d.allow(filter)) : d.live;
    }
    std::vector<Hit> hits;
    for (const Neighbor& n : d.index.search_shared(query, k, ef, *allow, params, stats)) {
        hits.push_back({d.ids[n.id], n.distance});
    }
    return hits;
}

std::optional<Record> Collection::get(std::uint64_t id) const {
    const Impl& d = *impl_;
    const std::shared_lock<FairSharedMutex> shared(d.attributes);
    const auto at = d.slot_of.find(id);
    if (at == d.slot_of.end()) return std::nullopt;
    const std::uint32_t slot = at->second;
    Record r{.id = id, .labels = d.labels[slot]};
    r.vector = d.index.vector_shared(slot);
    if (d.has_value.test(slot)) r.value = d.values[slot];
    return r;
}

const CollectionConfig& Collection::config() const noexcept { return impl_->config; }

CollectionStats Collection::stats() const {
    const std::shared_lock<FairSharedMutex> shared(impl_->attributes);
    return impl_->published;
}

std::uint64_t Collection::state_hash() const {
    const std::lock_guard<std::mutex> one(impl_->writer);
    return fnv1a(impl_->encode_state());
}

std::string Collection::verify() const {
    const Impl& d = *impl_;
    const std::lock_guard<std::mutex> one(d.writer);
    const auto at = [](std::uint32_t slot, int level) {
        return "slot " + std::to_string(slot) + ", level " + std::to_string(level) + ": ";
    };
    if (d.slot_of.size() != d.live->count()) return "the ids and the visible slots differ in number";
    for (const auto& [id, slot] : d.slot_of) {
        if (!d.live->test(slot) || d.ids[slot] != id) return "id " + std::to_string(id) + " points at the wrong slot";
    }
    for (const std::uint32_t slot : d.free) {
        if (d.live->test(slot) || d.dead.test(slot)) return "a free slot is in use";
    }
    if (d.live->count() + d.dead.count() + d.free.size() != d.index.size()) return "some slot is neither used nor free";
    const auto linked = [&](std::uint32_t slot) { return d.live->test(slot) || d.dead.test(slot); };
    if (d.live->count() > 0 && !linked(d.index.entry_point())) return "the entry point is a free slot";
    for (std::uint32_t slot = 0; slot < d.index.size(); ++slot) {
        for (int level = 0; level <= d.index.level(slot); ++level) {
            const auto links = d.index.links(slot, level);
            if (!linked(slot) && !links.empty()) return at(slot, level) + "a free slot has links";
            for (std::size_t i = 0; i < links.size(); ++i) {
                if (links[i] == slot) return at(slot, level) + "links to itself";
                if (!linked(links[i])) return at(slot, level) + "links to a free slot";
                if (d.index.level(links[i]) < level) return at(slot, level) + "links to a node that is not on that level";
                if (std::find(links.begin(), links.begin() + static_cast<std::ptrdiff_t>(i), links[i]) !=
                    links.begin() + static_cast<std::ptrdiff_t>(i)) {
                    return at(slot, level) + "has the same link twice";
                }
            }
        }
    }
    return {};
}

}  // namespace lodestone
