// Run-time detection of the instruction sets the kernels need. A CPU may
// support AVX while the operating system does not save the wider registers on a
// context switch, so both CPUID and the OS-enabled state (XCR0) are checked.

#include <cstdint>

#include "distance_kernels.hpp"

#if defined(LODESTONE_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace lodestone::simd {

#if defined(LODESTONE_X86)
namespace {

struct Regs {
    std::uint32_t eax, ebx, ecx, edx;
};

Regs cpuid(std::uint32_t leaf, std::uint32_t subleaf) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<std::uint32_t>(r[0]), static_cast<std::uint32_t>(r[1]),
            static_cast<std::uint32_t>(r[2]), static_cast<std::uint32_t>(r[3])};
#else
    Regs r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

std::uint64_t xgetbv0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    std::uint32_t eax = 0;
    std::uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<std::uint64_t>(edx) << 32) | eax;
#endif
}

constexpr bool bit(std::uint32_t reg, int n) noexcept { return ((reg >> n) & 1u) != 0; }

struct Features {
    bool avx2_fma = false;
    bool avx512f = false;
};

Features detect() noexcept {
    Features f;
    if (cpuid(0, 0).eax < 7) return f;
    const Regs l1 = cpuid(1, 0);
    const bool osxsave = bit(l1.ecx, 27);
    const bool avx = bit(l1.ecx, 28);
    const bool fma = bit(l1.ecx, 12);
    if (!osxsave || !avx) return f;
    const std::uint64_t xcr0 = xgetbv0();
    const bool os_ymm = (xcr0 & 0x6) == 0x6;     // SSE and AVX state
    const bool os_zmm = (xcr0 & 0xE0) == 0xE0;   // opmask and both halves of the ZMM state
    const Regs l7 = cpuid(7, 0);
    f.avx2_fma = os_ymm && fma && bit(l7.ebx, 5);
    f.avx512f = f.avx2_fma && os_zmm && bit(l7.ebx, 16);
    return f;
}

const Features& features() noexcept {
    static const Features f = detect();
    return f;
}

}  // namespace

bool cpu_has_avx2_fma() noexcept { return features().avx2_fma; }
bool cpu_has_avx512f() noexcept { return features().avx512f; }

#else

bool cpu_has_avx2_fma() noexcept { return false; }
bool cpu_has_avx512f() noexcept { return false; }

#endif

}  // namespace lodestone::simd
