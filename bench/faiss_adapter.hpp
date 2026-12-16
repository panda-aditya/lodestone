// The filtered-search baselines from the ACORN authors' FAISS fork (D-045):
// ACORN-gamma, ACORN-1, and FAISS HNSW with a bitmap ID selector. Built only
// when CMake is given LODESTONE_ACORN_DIR, so the library and its CI never
// depend on FAISS or BLAS.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "lodestone/filter.hpp"

namespace lodestone::bench {

class FaissIndex {
public:
    // The settings are fixed by docs/FILTERED_SEARCH.md section 5.6:
    // ACORN-gamma is M 32, gamma 12, M_beta 64; ACORN-1 is M 32, gamma 1,
    // M_beta 64; FAISS HNSW is M 32 and efConstruction 200, like Lodestone's.
    enum class Kind { AcornGamma, Acorn1, Hnsw };

    // "acorn-gamma", "acorn-1" or "faiss-hnsw".
    static Kind kind_of(const std::string& method);
    // A file-name tag naming the kind and its settings.
    static std::string tag(Kind kind);

    FaissIndex(Kind kind, std::size_t dim, std::size_t capacity);
    ~FaissIndex();
    FaissIndex(FaissIndex&&) noexcept;
    FaissIndex& operator=(FaissIndex&&) noexcept;
    FaissIndex(const FaissIndex&) = delete;
    FaissIndex& operator=(const FaissIndex&) = delete;

    // Vectors must already be prepared for the metric (unit length for cosine).
    void add_all(const float* base, std::size_t n, int threads);
    void save(const std::filesystem::path& path) const;
    void load(const std::filesystem::path& path);
    void set_ef(std::size_t ef);

    // ACORN takes its filter as one byte per base vector. This fills that map
    // from the allow set; it is kept out of the timed search, as allow sets are.
    void prepare(const AllowSet& allow);
    // The k nearest passing ids; returns how many were found. For ACORN the
    // map from the last prepare() is used, and must be for this allow set.
    std::size_t search(const float* query, std::size_t k, const AllowSet& allow, std::uint32_t* ids);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lodestone::bench
