// core/arena.hpp — device memory: one-shot Arena + stream-ordered scratch pool.
//
// Arena: a single contiguous cudaMalloc carved by hand; never reallocs.
// All persistent buffers (particles, migration, cell tables) are carved once
// at start-up — run-time code must not cudaMalloc (see AGENTS.md history:
// runtime allocation for inlet emission once caused a severe stall).
//
// TempPool: a cudaMemPool (cudaMallocAsync) backing cub/thrust temporary
// storage.  We query each algorithm's exact temp bytes once at start-up and
// carve a fixed scratch from the Arena instead, so the pool exists only for
// generic host-side use — device algorithms stay arena-clean.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <new>
#include <stdexcept>

namespace dsmc {

class Arena {
public:
    explicit Arena(std::size_t bytes) {
        if (bytes && cudaMalloc(&base_, bytes) != cudaSuccess)
            throw std::bad_alloc();
        size_ = bytes;
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() { if (base_) cudaFree(base_); }

    template <typename T>
    T* carve(std::size_t n) {
        const std::size_t bytes = n * sizeof(T);
        constexpr std::size_t align = 256;
        offset_ = (offset_ + align - 1) / align * align;
        if (offset_ + bytes > size_) throw std::bad_alloc();
        T* p = reinterpret_cast<T*>(reinterpret_cast<char*>(base_) + offset_);
        offset_ += bytes;
        return p;
    }
    void* carve_bytes(std::size_t bytes) { return carve<std::byte>(bytes); }

    std::size_t remaining() const { return size_ - offset_; }
    std::size_t size()      const { return size_; }
private:
    void* base_ = nullptr;
    std::size_t size_ = 0, offset_ = 0;
};

} // namespace dsmc
