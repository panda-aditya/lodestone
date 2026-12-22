// The HTTP interface, through real sockets on the loopback address.

#include "api.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace {

using lodestone::Collection;
using lodestone::Metric;
using nlohmann::json;

class Http : public testing::Test {
protected:
    Http() : collection({.dim = 2, .metric = Metric::L2, .capacity = 200}) {
        mount_api(server, collection);
        port = server.bind_to_any_port("127.0.0.1");
        listener = std::jthread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }
    ~Http() override { server.stop(); }

    struct Answer {
        int status;
        json body;
    };
    static Answer read(const httplib::Result& r) {
        if (!r) return {-1, httplib::to_string(r.error())};
        EXPECT_EQ(r->get_header_value("Content-Type"), "application/json");
        return {r->status, json::parse(r->body)};
    }
    Answer post(const std::string& path, const std::string& body) {
        return read(httplib::Client("127.0.0.1", port).Post(path, body, "application/json"));
    }
    Answer get(const std::string& path) { return read(httplib::Client("127.0.0.1", port).Get(path)); }
    Answer del(const std::string& path) { return read(httplib::Client("127.0.0.1", port).Delete(path)); }
    // Records 0 to 9 at (id, 0); even ones carry label 1; value is id * 10, absent for 9.
    void fill() {
        json records = json::array();
        for (int i = 0; i < 10; ++i) {
            json r = {{"id", i}, {"vector", {i, 0}}};
            if (i % 2 == 0) r["labels"] = {1};
            if (i != 9) r["value"] = i * 10;
            records.push_back(r);
        }
        const Answer a = post("/v1/records", json{{"records", records}}.dump());
        ASSERT_EQ(a.status, 200) << a.body;
        ASSERT_EQ(a.body, json::object({{"upserted", 10}}));
    }
    static std::vector<std::uint64_t> ids(const Answer& a) {
        std::vector<std::uint64_t> out;
        for (const json& h : a.body.at("hits")) out.push_back(h.at("id").get<std::uint64_t>());
        return out;
    }

    Collection collection;
    httplib::Server server;
    int port = 0;
    std::jthread listener;
};

using Ids = std::vector<std::uint64_t>;

TEST_F(Http, StoresFindsFetchesAndDeletesRecords) {
    fill();
    Answer a = post("/v1/search", R"({"vector": [3.2, 0], "k": 3})");
    ASSERT_EQ(a.status, 200) << a.body;
    EXPECT_EQ(ids(a), (Ids{3, 4, 2}));
    EXPECT_NEAR(a.body["hits"][0]["distance"].get<double>(), 0.04, 1e-6);
    EXPECT_EQ(a.body["matching"], 10);

    EXPECT_EQ(get("/v1/records/4").body, json::parse(R"({"id": 4, "vector": [4.0, 0.0], "labels": [1], "value": 40})"));
    EXPECT_EQ(get("/v1/records/9").body["value"], nullptr);

    EXPECT_EQ(del("/v1/records/3").status, 200);
    EXPECT_EQ(del("/v1/records/3").status, 404);
    EXPECT_EQ(get("/v1/records/3").status, 404);
    EXPECT_EQ(post("/v1/records/delete", R"({"ids": [4, 2, 99]})").body, json::object({{"removed", 2}}));
    EXPECT_EQ(ids(post("/v1/search", R"({"vector": [3.2, 0], "k": 2})")), (Ids{5, 1}));

    a = get("/v1/stats");
    EXPECT_EQ(a.body["records"], 7);
    EXPECT_EQ(a.body["hidden"], 3);
    EXPECT_EQ(a.body["metric"], "l2");
    EXPECT_EQ(post("/v1/compact", "").body, json::object({{"hidden", 0}}));
    EXPECT_EQ(ids(post("/v1/search", R"({"vector": [3.2, 0], "k": 2})")), (Ids{5, 1}));
}

TEST_F(Http, Filters) {
    fill();
    const auto search = [&](const std::string& filter) {
        return ids(post("/v1/search", R"({"vector": [0, 0], "k": 10, "filter": )" + filter + "}"));
    };
    EXPECT_EQ(search(R"({"any_of": [1, 7]})"), (Ids{0, 2, 4, 6, 8}));
    EXPECT_EQ(search(R"({"range": [25, 60]})"), (Ids{3, 4, 5, 6}));
    EXPECT_EQ(search(R"({"all_of": [1], "range": [25, 60]})"), (Ids{4, 6}));
    EXPECT_EQ(search(R"({"any_of": [5]})"), Ids{});
    EXPECT_EQ(search("{}").size(), 10U);
}

TEST_F(Http, KeepsAll64BitsOfAnId) {
    ASSERT_EQ(post("/v1/records", R"({"records": [{"id": 18446744073709551615, "vector": [1, 1]}]})").status, 200);
    EXPECT_EQ(ids(post("/v1/search", R"({"vector": [1, 1]})")), Ids{18446744073709551615ULL});
    EXPECT_EQ(get("/v1/records/18446744073709551615").status, 200);
    EXPECT_EQ(get("/v1/records/18446744073709551616").status, 400);
}

TEST_F(Http, RefusesWhatItCannotReadAndChangesNothing) {
    fill();
    const auto before = collection.state_hash();
    const char* bad_records[] = {
        "", "{", "[]", R"({"records": 3})", R"({"record": []})",
        R"({"records": [{"id": 1}]})",
        R"({"records": [{"id": -1, "vector": [0, 0]}]})",
        R"({"records": [{"id": 1.5, "vector": [0, 0]}]})",
        R"({"records": [{"id": "1", "vector": [0, 0]}]})",
        R"({"records": [{"id": 50, "vector": [0, 0]}, {"id": 51, "vector": [0]}]})",
        R"({"records": [{"id": 1, "vector": [0, "x"]}]})",
        R"({"records": [{"id": 1, "vector": [0, 1e39]}]})",
        R"({"records": [{"id": 1, "vector": [0, 1e999]}]})",
        R"({"records": [{"id": 1, "vector": [0, 0], "labels": [4294967296]}]})",
        R"({"records": [{"id": 1, "vector": [0, 0], "lables": [1]}]})",
    };
    for (const char* body : bad_records) {
        const Answer a = post("/v1/records", body);
        EXPECT_EQ(a.status, 400) << body << " -> " << a.body;
        EXPECT_TRUE(a.body.contains("error")) << body;
    }
    const char* bad_searches[] = {
        R"({"k": 3})", R"({"vector": [1]})", R"({"vector": [1, 2], "k": 0})", R"({"vector": [1, 2], "k": 10001})",
        R"({"vector": [1, 2], "k": 10, "ef": 5})", R"({"vector": [1, 2], "filer": {}})",
        R"({"vector": [1, 2], "filter": {"any_of": []}})", R"({"vector": [1, 2], "filter": {"range": [5, 1]}})",
        R"({"vector": [1, 2], "filter": {"range": [5]}})", "{\"\xff\": 1}",
    };
    for (const char* body : bad_searches) EXPECT_EQ(post("/v1/search", body).status, 400) << body;
    EXPECT_EQ(get("/v1/nothing").status, 404);
    EXPECT_EQ(get("/v1/records/x").status, 400);

    json many = json::array();
    for (int i = 0; i < 191; ++i) many.push_back({{"id", 100 + i}, {"vector", {0, 0}}});
    EXPECT_EQ(post("/v1/records", json{{"records", many}}.dump()).status, 507);
    EXPECT_EQ(collection.state_hash(), before);
}

TEST_F(Http, RefusesWhatOnlyAWebPageWouldSend) {
    httplib::Client client("127.0.0.1", port);
    EXPECT_EQ(client.Post("/v1/compact", "", "text/plain")->status, 415);
    EXPECT_EQ(client.Post("/v1/records/delete", "ids=1", "application/x-www-form-urlencoded")->status, 415);
    EXPECT_EQ(client.Get("/v1/stats", httplib::Headers{{"Host", "example.com"}})->status, 403);
    EXPECT_EQ(client.Get("/v1/stats", httplib::Headers{{"Host", "localhost.example.com:8080"}})->status, 403);
    EXPECT_EQ(client.Get("/v1/stats", httplib::Headers{{"Host", "localhost:8080"}})->status, 200);
    EXPECT_EQ(client.Get("/v1/stats", httplib::Headers{{"Host", "[::1]:8080"}})->status, 200);
    EXPECT_FALSE(client.Get("/v1/stats")->has_header("Access-Control-Allow-Origin"));
}

TEST_F(Http, AnswersManyClientsAtOnce) {
    fill();
    std::atomic<int> wrong{0};
    {
        std::vector<std::jthread> clients;
        for (int t = 0; t < 4; ++t) {
            clients.emplace_back([&, t] {
                httplib::Client client("127.0.0.1", port);
                for (int i = 0; i < 40; ++i) {
                    if (t == 0) {
                        const json r = {{"records", json::array({{{"id", 100 + i}, {"vector", {50 + i, 9}}}})}};
                        const auto a = client.Post("/v1/records", r.dump(), "application/json");
                        if (!a || a->status != 200) ++wrong;
                    } else {
                        const auto a = client.Post("/v1/search", R"({"vector": [4.1, 0], "k": 1})", "application/json");
                        if (!a || a->status != 200 || json::parse(a->body)["hits"][0]["id"] != 4) ++wrong;
                    }
                }
            });
        }
    }
    EXPECT_EQ(wrong.load(), 0);
    EXPECT_EQ(get("/v1/stats").body["records"], 50);
}

}  // namespace
