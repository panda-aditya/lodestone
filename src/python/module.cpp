// Python bindings for Lodestone (module lodestone._core), built with pybind11.
//
// The bindings are thin: arrays come in as C-contiguous float32 numpy arrays,
// are copied once into the engine's own Matrix type, and results go back as
// numpy arrays. Every call that does real work releases the GIL, so Python
// threads (and the embedding model on the GPU) keep running meanwhile.
//
// Batch search splits the queries across threads. Each query is searched on
// its own and the index is read-only during search, so the results are the
// same for any thread count.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "lodestone/bin_io.hpp"
#include "lodestone/build_info.hpp"
#include "lodestone/distance.hpp"
#include "lodestone/exact_search.hpp"
#include "lodestone/filter.hpp"
#include "lodestone/hnsw.hpp"
#include "lodestone/pq.hpp"

namespace py = pybind11;
using namespace lodestone;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using I64Array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using U32Array = py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast>;

// Copies a 2-d float32 array into a Matrix.
Matrix<float> to_matrix(const FloatArray& a, const char* name) {
    if (a.ndim() != 2) throw std::invalid_argument(std::string(name) + " must be a 2-d array");
    Matrix<float> m;
    m.rows = static_cast<std::size_t>(a.shape(0));
    m.cols = static_cast<std::size_t>(a.shape(1));
    m.data.assign(a.data(), a.data() + m.rows * m.cols);
    return m;
}

// Results of a batch search: ids (int64, -1 where fewer than k were found)
// and distances (float32, +inf there).
struct Batch {
    std::vector<std::int64_t> ids;
    std::vector<float> dists;
};

py::tuple to_numpy(Batch&& b, std::size_t q, std::size_t k) {
    py::array_t<std::int64_t> ids({q, k});
    py::array_t<float> dists({q, k});
    std::copy(b.ids.begin(), b.ids.end(), ids.mutable_data());
    std::copy(b.dists.begin(), b.dists.end(), dists.mutable_data());
    return py::make_tuple(ids, dists);
}

void store(Batch& b, std::size_t row, std::size_t k, const std::vector<Neighbor>& found) {
    for (std::size_t j = 0; j < k; ++j) {
        if (j < found.size()) {
            b.ids[row * k + j] = found[j].id;
            b.dists[row * k + j] = found[j].distance;
        } else {
            b.ids[row * k + j] = -1;
            b.dists[row * k + j] = std::numeric_limits<float>::infinity();
        }
    }
}

// Runs body(i) for i in [0, n) on up to `threads` threads (0 = all cores).
template <typename F>
void parallel_for(std::size_t n, unsigned threads, F&& body) {
    if (threads == 0) threads = std::max(1U, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, std::max<std::size_t>(n, 1)));
    if (threads <= 1) {
        for (std::size_t i = 0; i < n; ++i) body(i);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (std::size_t i = t; i < n; i += threads) body(i);
        });
    }
}

Filter make_filter(std::optional<std::vector<std::uint32_t>> any_of,
                   std::optional<std::vector<std::uint32_t>> all_of,
                   std::optional<std::pair<std::int64_t, std::int64_t>> range) {
    Filter f;
    if (any_of) f.any_of = std::move(*any_of);
    if (all_of) f.all_of = std::move(*all_of);
    f.range = range;
    return f;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Lodestone vector search engine (C++20), Python bindings";
    m.attr("__version__") = std::string(build_info().version);
    m.attr("FORMAT_VERSION") = kHnswFormatVersion;

    py::enum_<Metric>(m, "Metric")
        .value("L2", Metric::L2)
        .value("INNER_PRODUCT", Metric::InnerProduct)
        .value("COSINE", Metric::Cosine);

    py::enum_<FilterPlan>(m, "FilterPlan")
        .value("AUTO", FilterPlan::Auto)
        .value("EXACT", FilterPlan::Exact)
        .value("TRAVERSE", FilterPlan::Traverse)
        .value("NAVIGATE", FilterPlan::Navigate);

    m.def("active_isa", [] { return std::string(to_string(active_isa())); },
          "The SIMD instruction set the distance kernels use on this CPU.");

    m.def(
        "exact_knn",
        [](const FloatArray& base, const FloatArray& queries, Metric metric, std::size_t k,
           unsigned threads) {
            Matrix<float> b = to_matrix(base, "base");
            Matrix<float> q = to_matrix(queries, "queries");
            if (b.cols != q.cols) throw std::invalid_argument("base and queries differ in dimension");
            if (k == 0 || k > b.rows) throw std::invalid_argument("k must be in [1, len(base)]");
            Batch out;
            {
                py::gil_scoped_release release;
                prepare_for_metric(metric, b);
                prepare_for_metric(metric, q);
                KnnResult r = exact_knn(b, q, metric, k, threads);
                out.ids.resize(q.rows * k);
                out.dists.resize(q.rows * k);
                for (std::size_t i = 0; i < q.rows; ++i) {
                    store(out, i, k, std::vector<Neighbor>(r.row(i), r.row(i) + k));
                }
            }
            return to_numpy(std::move(out), q.rows, k);
        },
        py::arg("base"), py::arg("queries"), py::arg("metric"), py::arg("k"),
        py::arg("threads") = 0,
        "Brute-force k nearest neighbours: (ids, distances), each of shape (queries, k).");

    py::class_<FilterIndex>(m, "FilterIndex")
        .def(py::init([](std::optional<U32Array> offsets, std::optional<U32Array> labels,
                         std::optional<I64Array> values, std::size_t n) {
                 LabelSets sets;
                 if (offsets.has_value() != labels.has_value()) {
                     throw std::invalid_argument("give label_offsets and labels together");
                 }
                 if (offsets) {
                     const auto& o = *offsets;
                     if (o.ndim() != 1 || o.size() < 1) throw std::invalid_argument("bad label_offsets");
                     sets.offsets.assign(o.data(), o.data() + o.size());
                     sets.labels.assign(labels->data(), labels->data() + labels->size());
                     if (sets.offsets.back() != sets.labels.size()) {
                         throw std::invalid_argument("label_offsets[-1] must equal len(labels)");
                     }
                 } else {
                     sets.offsets.assign(n + 1, 0);
                 }
                 std::vector<std::int64_t> v;
                 if (values) v.assign(values->data(), values->data() + values->size());
                 return FilterIndex(std::move(sets), std::move(v));
             }),
             py::arg("label_offsets") = py::none(), py::arg("labels") = py::none(),
             py::arg("values") = py::none(), py::arg("n") = 0,
             "Per-vector labels in CSR form (row i is labels[label_offsets[i]:label_offsets[i+1]])"
             " and one int64 value per vector. Either part may be left out; give n when labels are.")
        .def("__len__", &FilterIndex::size)
        .def("count",
             [](const FilterIndex& self, std::optional<std::vector<std::uint32_t>> any_of,
                std::optional<std::vector<std::uint32_t>> all_of,
                std::optional<std::pair<std::int64_t, std::int64_t>> range) {
                 return self.count(make_filter(std::move(any_of), std::move(all_of), range));
             },
             py::arg("any_of") = py::none(), py::arg("all_of") = py::none(),
             py::arg("range") = py::none(), "Number of vectors the filter allows.")
        .def("allowed",
             [](const FilterIndex& self, std::optional<std::vector<std::uint32_t>> any_of,
                std::optional<std::vector<std::uint32_t>> all_of,
                std::optional<std::pair<std::int64_t, std::int64_t>> range) {
                 AllowSet a = self.allow(make_filter(std::move(any_of), std::move(all_of), range));
                 std::vector<std::uint32_t> ids;
                 ids.reserve(a.count());
                 a.for_each([&](std::uint32_t id) { ids.push_back(id); });
                 py::array_t<std::uint32_t> out(static_cast<py::ssize_t>(ids.size()));
                 std::copy(ids.begin(), ids.end(), out.mutable_data());
                 return out;
             },
             py::arg("any_of") = py::none(), py::arg("all_of") = py::none(),
             py::arg("range") = py::none(), "Sorted ids the filter allows.")
        .def("memory_bytes", &FilterIndex::memory_bytes);

    py::class_<FilterSearchParams>(m, "FilterSearchParams")
        .def(py::init<>())
        .def_readwrite("exact_threshold", &FilterSearchParams::exact_threshold)
        .def_readwrite("probe_limit", &FilterSearchParams::probe_limit)
        .def_readwrite("navigate_rate", &FilterSearchParams::navigate_rate)
        .def_readwrite("force", &FilterSearchParams::force)
        .def_readwrite("expansion", &FilterSearchParams::expansion)
        .def_readwrite("max_neighbors", &FilterSearchParams::max_neighbors);

    py::class_<HnswIndex>(m, "HnswIndex")
        .def(py::init([](std::size_t dim, Metric metric, std::uint32_t M,
                         std::uint32_t ef_construction, std::uint64_t seed, std::size_t capacity) {
                 return HnswIndex(dim, metric, HnswParams{M, ef_construction, seed}, capacity);
             }),
             py::arg("dim"), py::arg("metric"), py::arg("M") = 16,
             py::arg("ef_construction") = 200, py::arg("seed") = 0, py::arg("capacity"))
        .def(
            "add",
            [](HnswIndex& self, const FloatArray& vectors, unsigned threads) {
                Matrix<float> v = to_matrix(vectors, "vectors");
                if (v.cols != self.dim()) throw std::invalid_argument("dimension mismatch");
                py::gil_scoped_release release;
                self.add_all(v, threads);
            },
            py::arg("vectors"), py::arg("threads") = 1,
            "Adds vectors with consecutive ids. threads=1 gives the seeded, byte-identical build.")
        .def(
            "search",
            [](const HnswIndex& self, const FloatArray& queries, std::size_t k, std::size_t ef,
               unsigned threads) {
                Matrix<float> q = to_matrix(queries, "queries");
                if (q.cols != self.dim()) throw std::invalid_argument("dimension mismatch");
                Batch out;
                out.ids.resize(q.rows * k);
                out.dists.resize(q.rows * k);
                {
                    py::gil_scoped_release release;
                    parallel_for(q.rows, threads, [&](std::size_t i) {
                        store(out, i, k, self.search(q.row(i), k, ef));
                    });
                }
                return to_numpy(std::move(out), q.rows, k);
            },
            py::arg("queries"), py::arg("k"), py::arg("ef"), py::arg("threads") = 0,
            "Approximate k-NN for each query row: (ids, distances).")
        .def(
            "search_filtered",
            [](const HnswIndex& self, const FloatArray& queries, std::size_t k, std::size_t ef,
               const FilterIndex& attributes, std::optional<std::vector<std::uint32_t>> any_of,
               std::optional<std::vector<std::uint32_t>> all_of,
               std::optional<std::pair<std::int64_t, std::int64_t>> range,
               const FilterSearchParams& params, unsigned threads) {
                Matrix<float> q = to_matrix(queries, "queries");
                if (q.cols != self.dim()) throw std::invalid_argument("dimension mismatch");
                if (attributes.size() != self.size()) {
                    throw std::invalid_argument("attributes and index differ in size");
                }
                const Filter f = make_filter(std::move(any_of), std::move(all_of), range);
                Batch out;
                out.ids.resize(q.rows * k);
                out.dists.resize(q.rows * k);
                {
                    py::gil_scoped_release release;
                    const AllowSet allow = attributes.allow(f);
                    parallel_for(q.rows, threads, [&](std::size_t i) {
                        store(out, i, k, self.search(q.row(i), k, ef, allow, params));
                    });
                }
                return to_numpy(std::move(out), q.rows, k);
            },
            py::arg("queries"), py::arg("k"), py::arg("ef"), py::arg("attributes"),
            py::arg("any_of") = py::none(), py::arg("all_of") = py::none(),
            py::arg("range") = py::none(), py::arg("params") = FilterSearchParams{},
            py::arg("threads") = 0,
            "Filtered k-NN: every query carries the same filter. Ids are -1 past the last match.")
        .def(
            "search_allowed",
            [](const HnswIndex& self, const FloatArray& queries, std::size_t k, std::size_t ef,
               const U32Array& allowed, const FilterSearchParams& params, unsigned threads) {
                Matrix<float> q = to_matrix(queries, "queries");
                if (q.cols != self.dim()) throw std::invalid_argument("dimension mismatch");
                AllowSet allow(self.size());
                for (py::ssize_t i = 0; i < allowed.size(); ++i) {
                    const std::uint32_t id = allowed.data()[i];
                    if (id >= self.size()) throw std::invalid_argument("allowed id out of range");
                    allow.set(id);
                }
                allow.recount();
                Batch out;
                out.ids.resize(q.rows * k);
                out.dists.resize(q.rows * k);
                {
                    py::gil_scoped_release release;
                    parallel_for(q.rows, threads, [&](std::size_t i) {
                        store(out, i, k, self.search(q.row(i), k, ef, allow, params));
                    });
                }
                return to_numpy(std::move(out), q.rows, k);
            },
            py::arg("queries"), py::arg("k"), py::arg("ef"), py::arg("allowed"),
            py::arg("params") = FilterSearchParams{}, py::arg("threads") = 0,
            "Filtered k-NN over an explicit list of allowed ids.")
        .def("save", &HnswIndex::save, py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def_static("load", &HnswIndex::load, py::arg("path"),
                    py::call_guard<py::gil_scoped_release>())
        .def("__len__", &HnswIndex::size)
        .def_property_readonly("dim", &HnswIndex::dim)
        .def_property_readonly("metric", &HnswIndex::metric)
        .def_property_readonly("M", [](const HnswIndex& s) { return s.params().M; })
        .def_property_readonly("ef_construction",
                               [](const HnswIndex& s) { return s.params().ef_construction; })
        .def_property_readonly("seed", [](const HnswIndex& s) { return s.params().seed; })
        .def("memory_bytes", &HnswIndex::memory_bytes)
        .def("serialize", [](const HnswIndex& s) {
            const std::vector<std::byte> b = s.serialize();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        });

    py::class_<ProductQuantizer>(m, "ProductQuantizer")
        .def_static(
            "train",
            [](const HnswIndex& index, std::uint32_t m_, std::uint32_t iterations,
               std::uint32_t train_size, std::uint64_t seed, unsigned threads) {
                py::gil_scoped_release release;
                return ProductQuantizer::train(index, PqParams{m_, iterations, train_size, seed}, threads);
            },
            py::arg("index"), py::arg("m"), py::arg("iterations") = 25, py::arg("train_size") = 100000,
            py::arg("seed") = 0, py::arg("threads") = 0,
            "Trains m codebooks of 256 centroids on a seeded sample of the index's vectors.")
        .def_property_readonly("dim", &ProductQuantizer::dim)
        .def_property_readonly("m", &ProductQuantizer::m)
        .def_property_readonly("metric", &ProductQuantizer::metric)
        .def_property_readonly("centroids",
                               [](const ProductQuantizer& self) {
                                   const auto& c = self.centroids();
                                   py::array_t<float> out(
                                       {self.m(), ProductQuantizer::kCentroids, self.dsub()});
                                   std::copy(c.begin(), c.end(), out.mutable_data());
                                   return out;
                               })
        .def("serialize", [](const ProductQuantizer& self) {
            const auto b = self.serialize();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        });

    py::class_<PqIndex>(m, "PqIndex")
        .def(py::init([](const HnswIndex& index, const ProductQuantizer& pq, unsigned threads) {
                 py::gil_scoped_release release;
                 return PqIndex(index, pq, threads);
             }),
             py::arg("index"), py::arg("pq"), py::arg("threads") = 0,
             "Copies the graph into compact arrays and encodes every vector.")
        .def(
            "search",
            [](const PqIndex& self, const FloatArray& queries, std::size_t k, std::size_t ef,
               std::size_t rerank, unsigned threads) {
                Matrix<float> q = to_matrix(queries, "queries");
                if (q.cols != self.quantizer().dim()) throw std::invalid_argument("dimension mismatch");
                Batch out;
                out.ids.resize(q.rows * k);
                out.dists.resize(q.rows * k);
                {
                    py::gil_scoped_release release;
                    parallel_for(q.rows, threads, [&](std::size_t i) {
                        store(out, i, k, self.search(q.row(i), k, ef, rerank));
                    });
                }
                return to_numpy(std::move(out), q.rows, k);
            },
            py::arg("queries"), py::arg("k"), py::arg("ef"), py::arg("rerank"), py::arg("threads") = 0,
            "k-NN on codes; the best `rerank` candidates are re-scored exactly (0: no re-rank).")
        .def("__len__", &PqIndex::size)
        .def_property_readonly("search_bytes", &PqIndex::search_bytes)
        .def_property_readonly("rerank_bytes", &PqIndex::rerank_bytes)
        .def_property_readonly("codes", [](const PqIndex& self) {
            const auto c = self.codes();
            const std::size_t m_ = self.quantizer().m();
            py::array_t<std::uint8_t> out({self.size(), m_});
            std::copy(c.begin(), c.end(), out.mutable_data());
            return out;
        });
}
