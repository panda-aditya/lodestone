#pragma once

// The HTTP/JSON interface to one collection (D-011, D-076; docs/HTTP.md).

#include "lodestone/collection.hpp"

namespace httplib {
class Server;
}

namespace lodestone {

struct ApiOptions {
    // Refuse requests whose Host header doesn't name this machine. Leave on
    // unless the server listens on more than the loopback address.
    bool local_only = true;
};

// Adds the /v1 routes to `server`. `collection` must outlive it.
void mount_api(httplib::Server& server, Collection& collection, const ApiOptions& options = {});

}  // namespace lodestone
