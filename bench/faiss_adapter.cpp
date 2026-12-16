#include "faiss_adapter.hpp"

#include <omp.h>

#include <faiss/IndexACORN.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/ACORN.h>
#include <faiss/impl/HNSW.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/index_io.h>

#include <bit>
#include <stdexcept>
#include <vector>

namespace lodestone::bench {

namespace {
constexpr int kM = 32;
constexpr int kGamma = 12;
constexpr int kMBeta = 64;
constexpr int kHnswEfConstruction = 200;
}  // namespace

struct FaissIndex::Impl {
    Kind kind;
    std::size_t dim;
    std::size_t capacity;
    // ACORN keeps a pointer to per-vector metadata, which it reads while
    // building and walking the graph even when a filter map is given. The
    // benchmark filters through the map, so every entry is 0.
    std::vector<int> metadata;
    std::unique_ptr<faiss::Index> index;
    std::vector<char> map;
    std::vector<float> distances;
    std::vector<faiss::idx_t> labels;
    int ef = 16;

    faiss::IndexACORN& acorn() { return static_cast<faiss::IndexACORN&>(*index); }
};

FaissIndex::Kind FaissIndex::kind_of(const std::string& method) {
    if (method == "acorn-gamma") return Kind::AcornGamma;
    if (method == "acorn-1") return Kind::Acorn1;
    if (method == "faiss-hnsw") return Kind::Hnsw;
    throw std::invalid_argument("not a FAISS method: " + method);
}

std::string FaissIndex::tag(Kind kind) {
    switch (kind) {
        case Kind::AcornGamma: return "acorn-gamma-M32-g12-Mb64";
        case Kind::Acorn1: return "acorn-1-M32-g1-Mb64";
        case Kind::Hnsw: return "faiss-hnsw-M32-efc200";
    }
    return "";
}

FaissIndex::FaissIndex(Kind kind, std::size_t dim, std::size_t capacity) : impl_(std::make_unique<Impl>()) {
    impl_->kind = kind;
    impl_->dim = dim;
    impl_->capacity = capacity;
    impl_->metadata.assign(capacity, 0);
    const int d = static_cast<int>(dim);
    switch (kind) {
        case Kind::AcornGamma:
            impl_->index = std::make_unique<faiss::IndexACORNFlat>(d, kM, kGamma, impl_->metadata, kMBeta);
            break;
        case Kind::Acorn1:
            impl_->index = std::make_unique<faiss::IndexACORNFlat>(d, kM, 1, impl_->metadata, kMBeta);
            break;
        case Kind::Hnsw: {
            auto h = std::make_unique<faiss::IndexHNSWFlat>(d, kM);
            h->hnsw.efConstruction = kHnswEfConstruction;
            impl_->index = std::move(h);
            break;
        }
    }
}

FaissIndex::~FaissIndex() = default;
FaissIndex::FaissIndex(FaissIndex&&) noexcept = default;
FaissIndex& FaissIndex::operator=(FaissIndex&&) noexcept = default;

void FaissIndex::add_all(const float* base, std::size_t n, int threads) {
    if (n != impl_->capacity) throw std::invalid_argument("add_all expects every vector at once");
    omp_set_num_threads(threads);
    impl_->index->add(static_cast<faiss::idx_t>(n), base);
    omp_set_num_threads(1);  // searches are single-threaded (section 5.5)
}

void FaissIndex::save(const std::filesystem::path& path) const {
    const std::filesystem::path part = path.string() + ".part";
    faiss::write_index(impl_->index.get(), part.string().c_str());
    std::filesystem::rename(part, path);
}

void FaissIndex::load(const std::filesystem::path& path) {
    impl_->index.reset(faiss::read_index(path.string().c_str()));
    if (static_cast<std::size_t>(impl_->index->ntotal) != impl_->capacity ||
        static_cast<std::size_t>(impl_->index->d) != impl_->dim) {
        throw std::runtime_error(path.string() + " does not match the data");
    }
    if (impl_->kind != Kind::Hnsw) impl_->acorn().acorn.metadata = impl_->metadata.data();
    omp_set_num_threads(1);
}

void FaissIndex::set_ef(std::size_t ef) { impl_->ef = static_cast<int>(ef); }

void FaissIndex::prepare(const AllowSet& allow) {
    if (impl_->kind == Kind::Hnsw) return;  // reads the allow set's bits directly
    impl_->map.assign(impl_->capacity, 0);
    allow.for_each([&](std::uint32_t id) { impl_->map[id] = 1; });
}

std::size_t FaissIndex::search(const float* query, std::size_t k, const AllowSet& allow, std::uint32_t* ids) {
    impl_->distances.resize(k);
    impl_->labels.assign(k, -1);
    const auto kk = static_cast<faiss::idx_t>(k);
    if (impl_->kind == Kind::Hnsw) {
        // The allow set's 64-bit words hold id i at bit i % 64 of word i / 64,
        // which on a little-endian machine is FAISS's byte layout: bit i % 8
        // of byte i / 8.
        static_assert(std::endian::native == std::endian::little);
        const faiss::IDSelectorBitmap sel((allow.size() + 7) / 8,
                                          reinterpret_cast<const std::uint8_t*>(allow.words().data()));
        faiss::SearchParametersHNSW p;
        p.efSearch = impl_->ef;
        p.sel = &sel;
        impl_->index->search(1, query, kk, impl_->distances.data(), impl_->labels.data(), &p);
    } else {
        faiss::SearchParametersACORN p;
        p.efSearch = impl_->ef;
        impl_->acorn().search(1, query, kk, impl_->distances.data(), impl_->labels.data(), impl_->map.data(), &p);
    }
    std::size_t found = 0;
    for (const faiss::idx_t id : impl_->labels) {
        if (id >= 0) ids[found++] = static_cast<std::uint32_t>(id);
    }
    return found;
}

}  // namespace lodestone::bench
