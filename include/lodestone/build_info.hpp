#pragma once

#include <string_view>

namespace lodestone {

// How this copy of the library was built. Every benchmark result records it,
// so a number can always be traced to the compiler and build that produced it.
struct BuildInfo {
    std::string_view version;     // project version, e.g. "0.1.0"
    std::string_view compiler;    // e.g. "GCC 15.2.0" or "MSVC 1950"
    std::string_view build_type;  // CMake configuration, e.g. "Release"
    std::string_view sanitizer;   // "", "address" or "thread"
};

[[nodiscard]] BuildInfo build_info() noexcept;

}  // namespace lodestone
