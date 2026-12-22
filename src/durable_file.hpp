#pragma once

// The few file operations a log needs that the standard library lacks: forcing
// data to the disk, replacing a file in one step, and keeping a second process
// out of a directory.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace lodestone::durable {

// A file written only at its end.
class AppendFile {
public:
    AppendFile() = default;
    // Opens `path` for writing, creating it if absent, positioned at its end.
    explicit AppendFile(const std::filesystem::path& path);
    ~AppendFile();
    AppendFile(AppendFile&& other) noexcept;
    AppendFile& operator=(AppendFile&& other) noexcept;
    AppendFile(const AppendFile&) = delete;
    AppendFile& operator=(const AppendFile&) = delete;

    void append(std::span<const std::byte> bytes);
    // Returns once everything appended is on the disk.
    void sync();
    // Cuts the file to `size` bytes and continues from there.
    void truncate(std::uint64_t size);
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

private:
    int fd_ = -1;
    std::uint64_t size_ = 0;
};

// Puts `bytes` at `path` so that after a crash the file is either whole or absent
// (or what it was before).
void write_whole(const std::filesystem::path& path, std::span<const std::byte> bytes);
// Makes files created in, renamed into or removed from `dir` permanent.
void sync_directory(const std::filesystem::path& dir);
[[nodiscard]] std::vector<std::byte> read_whole(const std::filesystem::path& path);

// Held for as long as the object lives; the system drops it if the process dies.
class DirectoryLock {
public:
    explicit DirectoryLock(const std::filesystem::path& dir);
    ~DirectoryLock();
    DirectoryLock(const DirectoryLock&) = delete;
    DirectoryLock& operator=(const DirectoryLock&) = delete;

private:
    int fd_ = -1;
};

// CRC-32C (Castagnoli) of `bytes`, continuing from `crc`.
[[nodiscard]] std::uint32_t crc32c(std::span<const std::byte> bytes, std::uint32_t crc = 0) noexcept;

}  // namespace lodestone::durable
