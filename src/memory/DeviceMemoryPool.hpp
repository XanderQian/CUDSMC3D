// memory/DeviceMemoryPool.hpp — contiguous one-shot device memory allocator.
// All persistent particle, migration, cell, and kernel-reduction buffers are
// carved once at initialization to prevent runtime cudaMalloc stalls.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <new>

namespace dsmc {

class DeviceMemoryPool {
public:
    explicit DeviceMemoryPool(std::size_t bytes) {
        if (bytes && cudaMalloc(&base_, bytes) != cudaSuccess)
            throw std::bad_alloc();
        capacity_ = bytes;
    }
    DeviceMemoryPool(const DeviceMemoryPool&) = delete;
    DeviceMemoryPool& operator=(const DeviceMemoryPool&) = delete;
    ~DeviceMemoryPool() {
        if (base_) cudaFree(base_);
    }

    template <typename T>
    [[nodiscard]] T* allocate(std::size_t count) {
        constexpr std::size_t alignment = 256;
        offset_ = (offset_ + alignment - 1) / alignment * alignment;
        const std::size_t bytes = count * sizeof(T);
        if (offset_ + bytes > capacity_) throw std::bad_alloc();
        auto* pointer = reinterpret_cast<T*>(static_cast<char*>(base_) + offset_);
        offset_ += bytes;
        return pointer;
    }

    [[nodiscard]] void* allocateBytes(std::size_t bytes) {
        return allocate<std::byte>(bytes);
    }

    [[nodiscard]] std::size_t remainingBytes() const noexcept { return capacity_ - offset_; }
    [[nodiscard]] std::size_t capacityBytes() const noexcept { return capacity_; }

private:
    void* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
};

} // namespace dsmc
