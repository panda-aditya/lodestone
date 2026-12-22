// lodestone_server: one collection over HTTP (docs/HTTP.md).
//
//   lodestone_server --dir papers --create --dim 768 --capacity 100000
//   lodestone_server --dir papers

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include <httplib.h>

#include "api.hpp"

namespace {

volatile std::sig_atomic_t g_stop = 0;
extern "C" void on_signal(int) { g_stop = 1; }

constexpr const char* kUsage = R"(usage: lodestone_server --dir DIR [options]

  --host ADDRESS        address to listen on (default 127.0.0.1)
  --port N              port (default 8080; 0 picks a free one)
  --no-sync             don't force each change to disk: faster, but a power
                        cut can lose the latest changes

To make a new collection in DIR, add --create and:
  --dim N               numbers per vector (required)
  --capacity N          most records it can hold (required)
  --metric NAME         cosine (default), l2 or ip
  --m N                 links per node (default 16)
  --ef-construction N   effort when inserting (default 200)
  --seed N              seed for the graph's levels (default 0)
)";

struct Usage : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <typename T>
T number(const std::string& flag, const std::string& text) {
    T v{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (error != std::errc{} || end != text.data() + text.size()) throw Usage(flag + " needs a whole number, got " + text);
    return v;
}

// The library's default lets a second server share the port without a word.
void exclusive_port(socket_t sock) {
#ifdef _WIN32
    httplib::set_socket_opt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
    httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);  // only skips the wait after a restart
#endif
}

int run(int argc, char** argv) {
    using namespace lodestone;
    std::string dir, host = "127.0.0.1", create_only;
    std::uint16_t port = 8080;
    bool create = false;
    CollectionOptions options;
    CollectionConfig config;
    config.hnsw = {.M = 16, .ef_construction = 200, .seed = 0};
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::fputs(kUsage, stdout);
            return 0;
        }
        if (flag == "--create") { create = true; continue; }
        if (flag == "--no-sync") { options.sync = false; continue; }
        if (i + 1 == argc) throw Usage(flag + " needs a value, or is not an option");
        const std::string v = argv[++i];
        if (flag == "--dir") dir = v;
        else if (flag == "--host") host = v;
        else if (flag == "--port") port = number<std::uint16_t>(flag, v);
        else {
            create_only = flag;
            if (flag == "--dim") config.dim = number<std::size_t>(flag, v);
            else if (flag == "--capacity") config.capacity = number<std::size_t>(flag, v);
            else if (flag == "--m") config.hnsw.M = number<std::uint32_t>(flag, v);
            else if (flag == "--ef-construction") config.hnsw.ef_construction = number<std::uint32_t>(flag, v);
            else if (flag == "--seed") config.hnsw.seed = number<std::uint64_t>(flag, v);
            else if (flag == "--metric") {
                if (v == "cosine") config.metric = Metric::Cosine;
                else if (v == "l2") config.metric = Metric::L2;
                else if (v == "ip") config.metric = Metric::InnerProduct;
                else throw Usage("--metric must be cosine, l2 or ip");
            } else throw Usage("unknown option " + flag);
        }
    }
    if (dir.empty()) throw Usage("--dir is required");
    if (!create && !create_only.empty()) throw Usage(create_only + " only goes with --create: a collection keeps what it was made with");
    if (create && (config.dim == 0 || config.capacity == 0)) throw Usage("--create needs --dim and --capacity");

    RecoveryReport found;
    Collection collection = create ? Collection::create(dir, config, options) : Collection::open(dir, options, &found);
    const CollectionStats stats = collection.stats();
    std::fprintf(stderr, "%s: %zu of %zu records", dir.c_str(), stats.records, stats.capacity);
    if (found.replayed > 0) std::fprintf(stderr, ", %llu changes replayed from the log", static_cast<unsigned long long>(found.replayed));
    if (found.dropped_bytes > 0) std::fprintf(stderr, ", an unfinished change of %llu bytes dropped", static_cast<unsigned long long>(found.dropped_bytes));
    std::fputc('\n', stderr);

    httplib::Server server;
    server.set_socket_options(exclusive_port);
    const bool loopback = host == "127.0.0.1" || host == "::1" || host == "localhost";
    mount_api(server, collection, {.local_only = loopback});
    if (!loopback) std::fprintf(stderr, "warning: there is no login or encryption; anyone who can reach %s can read and change this collection\n", host.c_str());
    const int bound = port == 0 ? server.bind_to_any_port(host) : (server.bind_to_port(host, port) ? port : -1);
    if (bound < 0) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port) + "; is the port in use?");
    std::fprintf(stderr, "listening on http://%s:%d\n", host.c_str(), bound);

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::atomic<bool> finished{false};
    std::jthread watcher([&] {
        while (g_stop == 0 && !finished.load()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        server.stop();
    });
    const bool ok = server.listen_after_bind();
    const bool asked = g_stop != 0;
    finished.store(true);
    return ok || asked ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const Usage& e) {
        std::fprintf(stderr, "%s\n\n%s", e.what(), kUsage);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
