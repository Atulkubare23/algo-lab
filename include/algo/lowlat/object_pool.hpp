// Fixed-capacity object pool with an intrusive free list.
//
// Hot paths in a trading system never call new/delete: the allocator takes a
// lock or walks size classes, and page faults on fresh memory cost
// microseconds. A pool preallocates every slot up front (and touches it, so
// the pages are resident), then allocate/free are a couple of pointer moves.
// Slots are reused LIFO, which keeps recently-freed (cache-hot) memory in use.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace algo {

template <class T>
class ObjectPool {
    union Slot {
        Slot* next;
        alignas(T) unsigned char storage[sizeof(T)];
    };

public:
    explicit ObjectPool(std::size_t capacity) : slots_(capacity) {
        for (std::size_t i = 0; i + 1 < capacity; ++i) slots_[i].next = &slots_[i + 1];
        if (capacity) slots_[capacity - 1].next = nullptr;
        free_ = capacity ? &slots_[0] : nullptr;
    }
    ObjectPool(const ObjectPool&) = delete;
    ObjectPool& operator=(const ObjectPool&) = delete;

    template <class... Args>
    T* create(Args&&... args) {
        if (!free_) throw std::bad_alloc();
        Slot* s = free_;
        free_ = s->next;
        ++in_use_;
        return ::new (static_cast<void*>(s->storage)) T(std::forward<Args>(args)...);
    }

    void destroy(T* p) {
        p->~T();
        Slot* s = reinterpret_cast<Slot*>(p);
        s->next = free_;
        free_ = s;
        --in_use_;
    }

    std::size_t capacity() const { return slots_.size(); }
    std::size_t in_use() const { return in_use_; }
    bool owns(const T* p) const {
        auto* b = reinterpret_cast<const unsigned char*>(slots_.data());
        auto* q = reinterpret_cast<const unsigned char*>(p);
        return q >= b && q < b + slots_.size() * sizeof(Slot);
    }

private:
    std::vector<Slot> slots_;
    Slot* free_ = nullptr;
    std::size_t in_use_ = 0;
};

}  // namespace algo
