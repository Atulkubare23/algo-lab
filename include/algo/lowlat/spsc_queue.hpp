// Lock-free single-producer / single-consumer ring buffer.
//
// The standard way to hand messages between pinned threads in a trading
// system (feed handler -> strategy -> order gateway) without locks or
// allocation. Design points:
//   * capacity is a power of two, so index wrap is a mask, not a modulo
//   * head and tail live on separate cache lines (no false sharing)
//   * each side keeps a cached copy of the other side's index and only
//     reloads it (an acquire load that may miss in cache) when the cached
//     value says the ring looks full/empty -- the "cached index" trick from
//     Rigtorp's SPSCQueue and the LMAX Disruptor
//   * release on publish, acquire on observe: the minimum ordering that
//     makes the slot contents visible before the index moves
#pragma once
#include <atomic>
#include <cstddef>
#include <new>
#include <optional>
#include <type_traits>
#include <vector>

namespace algo {

inline constexpr std::size_t kCacheLine = 64;

template <class T>
class SpscQueue {
    static_assert(std::is_nothrow_move_constructible_v<T> || std::is_trivially_copyable_v<T>);

public:
    explicit SpscQueue(std::size_t capacity_pow2) : mask_(round_up(capacity_pow2) - 1), buf_(mask_ + 1) {}

    std::size_t capacity() const { return mask_ + 1; }

    // Producer side.
    bool try_push(const T& v) {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (t - head_cache_ > mask_) {  // looks full: refresh the cached head
            head_cache_ = head_.load(std::memory_order_acquire);
            if (t - head_cache_ > mask_) return false;
        }
        buf_[t & mask_] = v;
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    // Consumer side.
    bool try_pop(T& out) {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_cache_) {  // looks empty: refresh the cached tail
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h == tail_cache_) return false;
        }
        out = std::move(buf_[h & mask_]);
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    std::size_t size_approx() const {
        return tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire);
    }

private:
    static std::size_t round_up(std::size_t n) {
        std::size_t p = 2;
        while (p < n) p <<= 1;
        return p;
    }

    const std::size_t mask_;
    std::vector<T> buf_;
    alignas(kCacheLine) std::atomic<std::size_t> head_{0};  // written by consumer
    alignas(kCacheLine) std::size_t tail_cache_ = 0;        // consumer's view of tail
    alignas(kCacheLine) std::atomic<std::size_t> tail_{0};  // written by producer
    alignas(kCacheLine) std::size_t head_cache_ = 0;        // producer's view of head
    char pad_[kCacheLine - sizeof(std::size_t)]{};
};

}  // namespace algo
