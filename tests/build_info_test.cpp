#include "lodestone/build_info.hpp"

#include <gtest/gtest.h>

namespace {

TEST(BuildInfo, ReportsTheProjectVersion) {
    EXPECT_EQ(lodestone::build_info().version, LODESTONE_EXPECTED_VERSION);
}

TEST(BuildInfo, NamesAKnownCompiler) {
    const auto compiler = lodestone::build_info().compiler;
    EXPECT_NE(compiler, "unknown");
    EXPECT_TRUE(compiler.starts_with("GCC ") || compiler.starts_with("Clang ") ||
                compiler.starts_with("MSVC "))
        << compiler;
}

TEST(BuildInfo, SanitizerIsOneOfTheSupportedModes) {
    const auto sanitizer = lodestone::build_info().sanitizer;
    EXPECT_TRUE(sanitizer.empty() || sanitizer == "address" || sanitizer == "thread") << sanitizer;
}

}  // namespace
