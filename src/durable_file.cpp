#include "durable_file.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lodestone::durable {
namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::system_error(errno, std::generic_category(), what);
}

#ifdef _WIN32
int open_file(const std::filesystem::path& path, bool exclusive) {
    int fd = -1;
    const int share = exclusive ? _SH_DENYRW : _SH_DENYNO;
    if (_wsopen_s(&fd, path.c_str(), _O_CREAT | _O_RDWR | _O_BINARY | _O_NOINHERIT, share, _S_IREAD | _S_IWRITE) != 0) {
        return -1;
    }
    return fd;
}
void close_file(int fd) { _close(fd); }
std::int64_t write_some(int fd, const std::byte* p, std::size_t n) {
    return _write(fd, p, static_cast<unsigned>(std::min<std::size_t>(n, 1U << 30)));
}
bool flush(int fd) { return _commit(fd) == 0; }
bool cut(int fd, std::uint64_t size) { return _chsize_s(fd, static_cast<__int64>(size)) == 0; }
bool seek(int fd, std::uint64_t at) { return _lseeki64(fd, static_cast<__int64>(at), SEEK_SET) >= 0; }
#else
int open_file(const std::filesystem::path& path, bool exclusive) {
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd >= 0 && exclusive && ::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}
void close_file(int fd) { ::close(fd); }
std::int64_t write_some(int fd, const std::byte* p, std::size_t n) { return ::write(fd, p, n); }
bool flush(int fd) { return ::fsync(fd) == 0; }
bool cut(int fd, std::uint64_t size) { return ::ftruncate(fd, static_cast<off_t>(size)) == 0; }
bool seek(int fd, std::uint64_t at) { return ::lseek(fd, static_cast<off_t>(at), SEEK_SET) >= 0; }
#endif

constexpr std::array<std::uint32_t, 256> kCrcTable = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) c = (c & 1U) != 0 ? (c >> 1) ^ 0x82F63B78U : c >> 1;
        table[i] = c;
    }
    return table;
}();

}  // namespace

AppendFile::AppendFile(const std::filesystem::path& path) : fd_(open_file(path, false)) {
    if (fd_ < 0) fail("cannot open " + path.string());
    size_ = std::filesystem::file_size(path);
    if (!seek(fd_, size_)) fail("cannot seek in " + path.string());
}
AppendFile::~AppendFile() {
    if (fd_ >= 0) close_file(fd_);
}
AppendFile::AppendFile(AppendFile&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), size_(std::exchange(other.size_, 0)) {}
AppendFile& AppendFile::operator=(AppendFile&& other) noexcept {
    std::swap(fd_, other.fd_);
    std::swap(size_, other.size_);
    return *this;
}

void AppendFile::append(std::span<const std::byte> bytes) {
    while (!bytes.empty()) {
        const std::int64_t n = write_some(fd_, bytes.data(), bytes.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            fail("write failed");
        }
        size_ += static_cast<std::uint64_t>(n);
        bytes = bytes.subspan(static_cast<std::size_t>(n));
    }
}
void AppendFile::sync() {
    if (!flush(fd_)) fail("could not force the file to disk");
}
void AppendFile::truncate(std::uint64_t size) {
    if (!cut(fd_, size) || !seek(fd_, size)) fail("could not cut the file");
    size_ = size;
}

void write_whole(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::filesystem::path part = path;
    part += ".part";
    {
        AppendFile f(part);
        f.truncate(0);
        f.append(bytes);
        f.sync();
    }
    std::filesystem::rename(part, path);
    sync_directory(path.parent_path());
}

void sync_directory([[maybe_unused]] const std::filesystem::path& dir) {
#ifndef _WIN32  // Windows has no equivalent; NTFS journals its own directory changes.
    const int fd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open " + dir.string());
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    if (!ok) fail("could not force " + dir.string() + " to disk");
#endif
}

std::vector<std::byte> read_whole(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::vector<std::byte> bytes(static_cast<std::size_t>(std::filesystem::file_size(path)));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return bytes;
}

DirectoryLock::DirectoryLock(const std::filesystem::path& dir) : fd_(open_file(dir / "LOCK", true)) {
    if (fd_ < 0) throw std::runtime_error(dir.string() + " is in use by another process, or cannot be written");
}
DirectoryLock::~DirectoryLock() { close_file(fd_); }

std::uint32_t crc32c(std::span<const std::byte> bytes, std::uint32_t crc) noexcept {
    crc = ~crc;
    for (const std::byte b : bytes) crc = (crc >> 8) ^ kCrcTable[(crc ^ static_cast<std::uint32_t>(b)) & 0xFFU];
    return ~crc;
}

}  // namespace lodestone::durable
