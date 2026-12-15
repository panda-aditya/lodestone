#include "lodestone/build_info.hpp"

namespace lodestone {
namespace {

#define LODESTONE_STR2(x) #x
#define LODESTONE_STR(x) LODESTONE_STR2(x)

// Clang also defines __GNUC__, so it is checked first.
#if defined(__clang__)
constexpr std::string_view kCompiler =
    "Clang " LODESTONE_STR(__clang_major__) "." LODESTONE_STR(__clang_minor__) "." LODESTONE_STR(
        __clang_patchlevel__);
#elif defined(__GNUC__)
constexpr std::string_view kCompiler =
    "GCC " LODESTONE_STR(__GNUC__) "." LODESTONE_STR(__GNUC_MINOR__) "." LODESTONE_STR(
        __GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
constexpr std::string_view kCompiler = "MSVC " LODESTONE_STR(_MSC_FULL_VER);
#else
constexpr std::string_view kCompiler = "unknown";
#endif

}  // namespace

BuildInfo build_info() noexcept {
    return BuildInfo{
        .version = LODESTONE_VERSION,
        .compiler = kCompiler,
        .build_type = LODESTONE_BUILD_TYPE,
        .sanitizer = LODESTONE_SANITIZER_NAME,
    };
}

}  // namespace lodestone
