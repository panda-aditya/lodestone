#include "api.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "lodestone/build_info.hpp"

namespace lodestone {
namespace {

using nlohmann::json;

constexpr std::size_t kMaxBody = std::size_t{64} << 20;
constexpr std::size_t kMaxK = 10000;
constexpr std::size_t kMaxEf = 100000;

// A request the client must change before it can succeed.
struct Refused {
    int status;
    std::string message;
};
[[noreturn]] void refuse(std::string message, int status = 400) { throw Refused{status, std::move(message)}; }

// Bodies with one field are written json::object({{...}}): compilers disagree
// on whether {{"a", 1}} alone is an object or an array.
void reply(httplib::Response& res, const json& body, int status = 200) {
    res.status = status;
    // Text from the request can be quoted in an error, so it may not be valid UTF-8.
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace) + "\n", "application/json");
}

// --- reading fields: strict, since a misspelt "filter" that was ignored would
// quietly search everything ---------------------------------------------------

void only_fields(const json& object, const std::string& what, std::initializer_list<std::string_view> known) {
    if (!object.is_object()) refuse(what + " must be a JSON object");
    for (const auto& [name, value] : object.items()) {
        if (std::find(known.begin(), known.end(), name) == known.end()) refuse(what + " has an unknown field \"" + name + "\"");
    }
}

template <typename T>
T integer(const json& j, const std::string& what) {
    // Numbers without a fraction or exponent are the only ones the parser calls integers.
    if (j.is_number_unsigned()) {
        const auto v = j.get<std::uint64_t>();
        if (std::in_range<T>(v)) return static_cast<T>(v);
    } else if (j.is_number_integer()) {
        const auto v = j.get<std::int64_t>();
        if (std::in_range<T>(v)) return static_cast<T>(v);
    }
    refuse(what + " must be an integer from " + std::to_string(std::numeric_limits<T>::min()) + " to " +
           std::to_string(std::numeric_limits<T>::max()));
}

void check_array(const json& j, const std::string& what) {
    if (!j.is_array()) refuse(what + " must be an array");
}

template <typename T>
std::vector<T> integers(const json& j, const std::string& what) {
    std::vector<T> out;
    check_array(j, what);
    out.reserve(j.size());
    for (const json& x : j) out.push_back(integer<T>(x, "each of " + what));
    return out;
}

std::vector<float> vector_of(const json& j, const std::string& what) {
    std::vector<float> out;
    check_array(j, what);
    out.reserve(j.size());
    for (const json& x : j) {
        if (!x.is_number()) refuse(what + " must hold only numbers");
        const auto v = x.get<double>();
        if (!(v >= -std::numeric_limits<float>::max() && v <= std::numeric_limits<float>::max())) {
            refuse(what + " has a number too large for a 32-bit float");
        }
        out.push_back(static_cast<float>(v));
    }
    return out;
}

const json& required(const json& object, const char* name, const std::string& what) {
    const auto at = object.find(name);
    if (at == object.end()) refuse(what + " needs \"" + name + "\"");
    return *at;
}

json body_of(const httplib::Request& req) {
    json body = json::parse(req.body, nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded()) refuse("the body is not valid JSON");
    return body;
}

Record record_of(const json& j) {
    only_fields(j, "a record", {"id", "vector", "labels", "value"});
    Record r;
    r.id = integer<std::uint64_t>(required(j, "id", "a record"), "\"id\"");
    r.vector = vector_of(required(j, "vector", "a record"), "\"vector\"");
    if (j.contains("labels")) r.labels = integers<std::uint32_t>(j["labels"], "\"labels\"");
    if (j.contains("value") && !j["value"].is_null()) r.value = integer<std::int64_t>(j["value"], "\"value\"");
    return r;
}

Filter filter_of(const json& j) {
    only_fields(j, "\"filter\"", {"any_of", "all_of", "range"});
    Filter f;
    if (j.contains("any_of")) {
        f.any_of = integers<std::uint32_t>(j["any_of"], "\"any_of\"");
        // "Any of nothing" passes no record; the library reads an empty list as no condition.
        if (f.any_of.empty()) refuse("\"any_of\" must not be empty; leave it out for no condition");
    }
    if (j.contains("all_of")) f.all_of = integers<std::uint32_t>(j["all_of"], "\"all_of\"");
    if (j.contains("range")) {
        const auto ends = integers<std::int64_t>(j["range"], "\"range\"");
        if (ends.size() != 2 || ends[0] > ends[1]) refuse("\"range\" must be [lowest, highest], both included");
        f.range = {ends[0], ends[1]};
    }
    return f;
}

std::uint64_t id_in_path(const httplib::Request& req) {
    const std::string& text = req.path_params.at("id");
    std::uint64_t id = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
    if (error != std::errc{} || end != text.data() + text.size()) refuse("the id must be an integer from 0 to 2^64 - 1");
    return id;
}

const char* name_of(FilterPlan plan) {
    switch (plan) {
        case FilterPlan::Exact: return "exact";
        case FilterPlan::Navigate: return "navigate";
        case FilterPlan::Traverse: return "traverse";
        default: return "auto";
    }
}

// --- who may call --------------------------------------------------------------

bool is_local_host(std::string host) {
    if (const auto end = host.rfind(':'); end != std::string::npos && host.find(']', end) == std::string::npos) host.resize(end);
    return host == "localhost" || host == "127.0.0.1" || host == "[::1]";
}

// The server has no login: whoever can reach it can use it. A web page open in
// a browser on this machine can reach it too, so two things only such a page
// would do are refused: a request sent under another site's name (DNS
// rebinding), and a POST of a type that a browser sends without asking first.
void check_caller(const httplib::Request& req, const ApiOptions& options) {
    if (options.local_only && !is_local_host(req.get_header_value("Host"))) {
        refuse("this server answers only to localhost", 403);
    }
    if (req.method == "POST") {
        const std::string type = req.get_header_value("Content-Type");
        if (type != "application/json" && !type.starts_with("application/json;")) {
            refuse("send Content-Type: application/json", 415);
        }
    }
}

}  // namespace

void mount_api(httplib::Server& server, Collection& c, const ApiOptions& options) {
    server.set_payload_max_length(kMaxBody);

    // Runs a handler and turns whatever it throws into a JSON error.
    const auto route = [options](auto handler) {
        return [options, handler](const httplib::Request& req, httplib::Response& res) {
            try {
                check_caller(req, options);
                handler(req, res);
            } catch (const Refused& e) {
                reply(res, json::object({{"error", e.message}}), e.status);
            } catch (const std::invalid_argument& e) {
                reply(res, json::object({{"error", e.what()}}), 400);
            } catch (const std::length_error& e) {
                reply(res, json::object({{"error", e.what()}}), 507);  // the collection is full
            } catch (const std::exception& e) {
                std::fprintf(stderr, "%s %s: %s\n", req.method.c_str(), req.path.c_str(), e.what());
                reply(res, json::object({{"error", "the server could not do this; its log says why"}}), 500);
            }
        };
    };

    server.Get("/v1/stats", route([&c](const httplib::Request&, httplib::Response& res) {
        const CollectionConfig& g = c.config();
        const CollectionStats s = c.stats();
        reply(res, {{"version", build_info().version},
                    {"dim", g.dim},
                    {"metric", to_string(g.metric)},
                    {"m", g.hnsw.M},
                    {"ef_construction", g.hnsw.ef_construction},
                    {"seed", g.hnsw.seed},
                    {"capacity", s.capacity},
                    {"records", s.records},
                    {"hidden", s.hidden},
                    {"sequence", s.sequence},
                    {"compactions", s.compactions},
                    {"log_bytes", s.log_bytes}});
    }));

    server.Post("/v1/records", route([&c](const httplib::Request& req, httplib::Response& res) {
        const json body = body_of(req);
        only_fields(body, "the body", {"records"});
        const auto list = body.find("records");
        if (list == body.end()) refuse("the body needs \"records\"");
        check_array(*list, "\"records\"");
        std::vector<Record> records;
        for (const json& j : *list) records.push_back(record_of(j));
        c.upsert(records);
        reply(res, json::object({{"upserted", records.size()}}));
    }));

    server.Post("/v1/records/delete", route([&c](const httplib::Request& req, httplib::Response& res) {
        const json body = body_of(req);
        only_fields(body, "the body", {"ids"});
        reply(res, json::object({{"removed", c.remove(integers<std::uint64_t>(required(body, "ids", "the body"), "\"ids\""))}}));
    }));

    server.Get("/v1/records/:id", route([&c](const httplib::Request& req, httplib::Response& res) {
        const std::uint64_t id = id_in_path(req);
        const auto r = c.get(id);
        if (!r) refuse("no record " + std::to_string(id), 404);
        json out = {{"id", r->id}, {"vector", r->vector}, {"labels", r->labels}, {"value", nullptr}};
        if (r->value) out["value"] = *r->value;
        reply(res, out);
    }));

    server.Delete("/v1/records/:id", route([&c](const httplib::Request& req, httplib::Response& res) {
        const std::uint64_t id[] = {id_in_path(req)};
        if (c.remove(id) == 0) refuse("no record " + std::to_string(id[0]), 404);
        reply(res, json::object({{"removed", 1}}));
    }));

    server.Post("/v1/search", route([&c](const httplib::Request& req, httplib::Response& res) {
        const json body = body_of(req);
        only_fields(body, "the body", {"vector", "k", "ef", "filter"});
        const auto query = vector_of(required(body, "vector", "the body"), "\"vector\"");
        const auto k = body.contains("k") ? integer<std::uint32_t>(body["k"], "\"k\"") : 10U;
        if (k < 1 || k > kMaxK) refuse("\"k\" must be from 1 to " + std::to_string(kMaxK));
        const auto ef = body.contains("ef") ? integer<std::uint32_t>(body["ef"], "\"ef\"") : std::max(100U, k);
        if (ef < k || ef > kMaxEf) refuse("\"ef\" must be from k to " + std::to_string(kMaxEf));
        const Filter filter = body.contains("filter") ? filter_of(body["filter"]) : Filter{};
        FilterSearchStats stats;
        json hits = json::array();
        for (const Hit& h : c.search(query, k, ef, filter, Collection::default_planner(), &stats)) {
            hits.push_back({{"id", h.id}, {"distance", h.distance}});
        }
        reply(res, json::object({{"hits", std::move(hits)}, {"plan", name_of(stats.plan)}, {"matching", stats.passing}}));
    }));

    server.Post("/v1/compact", route([&c](const httplib::Request&, httplib::Response& res) {
        c.compact();
        reply(res, json::object({{"hidden", c.stats().hidden}}));
    }));
    server.Post("/v1/checkpoint", route([&c](const httplib::Request&, httplib::Response& res) {
        c.checkpoint();
        reply(res, json::object({{"log_bytes", c.stats().log_bytes}}));
    }));

    // Errors the library raises itself: no such path, body too large, malformed request.
    server.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (!res.body.empty()) return httplib::Server::HandlerResponse::Unhandled;
        reply(res, json::object({{"error", httplib::status_message(res.status)}}), res.status);
        return httplib::Server::HandlerResponse::Handled;
    });
}

}  // namespace lodestone
