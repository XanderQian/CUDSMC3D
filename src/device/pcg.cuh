#pragma once
#include <cstdint>
namespace dsmc {
/// PCG-XSH-RR 32-bit RNG.  Cheap, deterministic, seedable per use-site.
struct Pcg {
    std::uint64_t st, inc;
    __device__ void seed(std::uint64_t s, std::uint64_t seq,
                         std::uint64_t offset) {
        // Strong mix of (s, seq, offset) through splitmix64 rounds.  The old
        // scheme folded seq/offset together as (seq ^ offset): any two pairs
        // with equal XOR produce the SAME stream, so e.g. emitted particle i
        // cloned the velocity of init particle i^offset every step — a
        // coherent, self-reinforcing density defect at the inlet.
        std::uint64_t z = s + 0x9E3779B97F4A7C15ULL * (seq + 1)
                          + 0xD1B54A32D192ED03ULL * (offset + 1);
        z   = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z   = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        st  = z ^ (z >> 31);
        inc = ((st ^ (st >> 32)) << 1u) | 1u;
        next();
    }
    __device__ std::uint32_t next() {
        const std::uint64_t old = st;
        st = old * 6364136223846793005ULL + inc;
        const std::uint32_t x =
            static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
        const std::uint32_t r = static_cast<std::uint32_t>(old >> 59u);
        return (x >> r) | (x << ((32u - r) & 31u));
    }
    __device__ float uniform() { return static_cast<float>(next()) * 0x1.0p-32f; }
};

} // namespace dsmc
