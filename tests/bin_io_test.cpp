#include "lodestone/bin_io.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;

class BinIo : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("lodestone_bin_io_" + std::string(info->name()));
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }

    fs::path dir_;
};

lodestone::Matrix<float> sample(std::size_t rows, std::size_t cols) {
    lodestone::Matrix<float> m{rows, cols, {}};
    for (std::size_t i = 0; i < rows * cols; ++i) m.data.push_back(static_cast<float>(i) * 0.5f - 3.0f);
    return m;
}

// Written by python/lodestone/binfile.py (see python/tests/test_binfile.py).
TEST_F(BinIo, ReadsTheFixturesNumpyWrote) {
    const auto f = lodestone::read_fbin(fs::path(LODESTONE_TEST_DATA_DIR) / "small.fbin");
    ASSERT_EQ(f.rows, 2u);
    ASSERT_EQ(f.cols, 3u);
    const float expected[] = {1.5f, -2.0f, 0.0f, 3.25f, 1e-30f, -7.0f};
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(f.data[i]), std::bit_cast<std::uint32_t>(expected[i]));
    }
    const auto g = lodestone::read_ibin(fs::path(LODESTONE_TEST_DATA_DIR) / "small.ibin");
    ASSERT_EQ(g.rows, 3u);
    ASSERT_EQ(g.cols, 2u);
    EXPECT_EQ(g.row(1)[0], 2147483647);
    EXPECT_EQ(g.row(1)[1], -1);
    EXPECT_EQ(g.row(2)[1], 6);
}

TEST_F(BinIo, RoundTripsEveryType) {
    const auto f = sample(5, 4);
    lodestone::write_fbin(dir_ / "x.fbin", f);
    const auto f2 = lodestone::read_fbin(dir_ / "x.fbin");
    EXPECT_EQ(f2.rows, 5u);
    EXPECT_EQ(f2.cols, 4u);
    EXPECT_EQ(f2.data, f.data);
    EXPECT_FALSE(fs::exists(dir_ / "x.fbin.part"));

    lodestone::Matrix<std::uint8_t> u{2, 3, {0, 1, 2, 253, 254, 255}};
    lodestone::write_u8bin(dir_ / "x.u8bin", u);
    EXPECT_EQ(lodestone::read_u8bin(dir_ / "x.u8bin").data, u.data);

    lodestone::Matrix<std::int32_t> i{1, 2, {-5, 7}};
    lodestone::write_ibin(dir_ / "x.ibin", i);
    EXPECT_EQ(lodestone::read_ibin(dir_ / "x.ibin").data, i.data);
}

TEST_F(BinIo, ReadsARangeOfRowsClampedToTheFile) {
    lodestone::write_fbin(dir_ / "x.fbin", sample(10, 3));
    const auto part = lodestone::read_fbin(dir_ / "x.fbin", 4, 3);
    ASSERT_EQ(part.rows, 3u);
    EXPECT_EQ(part.row(0)[0], sample(10, 3).row(4)[0]);
    EXPECT_EQ(lodestone::read_fbin(dir_ / "x.fbin", 8, 100).rows, 2u);
    EXPECT_EQ(lodestone::read_fbin(dir_ / "x.fbin", 50).rows, 0u);
}

TEST_F(BinIo, EmptyMatrixRoundTrips) {
    lodestone::write_fbin(dir_ / "e.fbin", lodestone::Matrix<float>{0, 7, {}});
    const auto e = lodestone::read_fbin(dir_ / "e.fbin");
    EXPECT_EQ(e.rows, 0u);
    EXPECT_EQ(e.cols, 7u);
}

TEST_F(BinIo, RefusesFilesWhoseSizeDisagreesWithTheHeader) {
    lodestone::write_fbin(dir_ / "x.fbin", sample(3, 2));
    const auto full = fs::file_size(dir_ / "x.fbin");
    fs::resize_file(dir_ / "x.fbin", full - 1);
    EXPECT_THROW((void)lodestone::read_fbin(dir_ / "x.fbin"), std::runtime_error);
    fs::resize_file(dir_ / "x.fbin", full + 1);
    EXPECT_THROW((void)lodestone::read_fbin(dir_ / "x.fbin"), std::runtime_error);
    fs::resize_file(dir_ / "x.fbin", 5);
    EXPECT_THROW((void)lodestone::read_fbin(dir_ / "x.fbin"), std::runtime_error);
    // The right byte count for floats is the wrong one for uint8.
    lodestone::write_fbin(dir_ / "y.fbin", sample(3, 2));
    EXPECT_THROW((void)lodestone::read_u8bin(dir_ / "y.fbin"), std::runtime_error);
}

TEST_F(BinIo, MissingFileNamesThePath) {
    try {
        (void)lodestone::read_fbin(dir_ / "missing.fbin");
        FAIL() << "expected an exception";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("missing.fbin"), std::string::npos) << e.what();
    }
}

TEST_F(BinIo, RefusesAMatrixWhoseDataDoesNotMatchItsShape) {
    lodestone::Matrix<float> bad{2, 2, {1.0f, 2.0f, 3.0f}};
    EXPECT_THROW(lodestone::write_fbin(dir_ / "bad.fbin", bad), std::runtime_error);
}

}  // namespace
