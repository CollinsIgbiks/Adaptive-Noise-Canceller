// Replacement global operator new/delete that count allocations while a
// counting window is open. Linked only into anc_alloc_tests.

#include "alloc_counter.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>  // _aligned_malloc, _aligned_free
#endif

namespace {

std::atomic<bool> g_counting{false};
std::atomic<std::size_t> g_count{0};

void note() noexcept {
    if (g_counting.load(std::memory_order_relaxed))
        g_count.fetch_add(1, std::memory_order_relaxed);
}

void* plain_alloc(std::size_t size) noexcept {
    note();
    return std::malloc(size == 0 ? 1 : size);
}

void* aligned_alloc_impl(std::size_t size, std::align_val_t al) noexcept {
    note();
    const std::size_t a = static_cast<std::size_t>(al);
    if (size == 0) size = 1;
#if defined(_MSC_VER)
    return _aligned_malloc(size, a);
#else
    const std::size_t rounded = (size + a - 1) / a * a;  // std::aligned_alloc needs a multiple
    return std::aligned_alloc(a, rounded);
#endif
}

void aligned_free_impl(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

}  // namespace

namespace anc::test {

void begin_counting() noexcept {
    g_count.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_seq_cst);
}

std::size_t end_counting() noexcept {
    g_counting.store(false, std::memory_order_seq_cst);
    return g_count.load(std::memory_order_relaxed);
}

}  // namespace anc::test

// ---------------------------------------------------------------------------
// Replacement operators
// ---------------------------------------------------------------------------
void* operator new(std::size_t size) {
    if (void* p = plain_alloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    if (void* p = plain_alloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return plain_alloc(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return plain_alloc(size); }

void* operator new(std::size_t size, std::align_val_t al) {
    if (void* p = aligned_alloc_impl(size, al)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t al) {
    if (void* p = aligned_alloc_impl(size, al)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return aligned_alloc_impl(size, al);
}
void* operator new[](std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return aligned_alloc_impl(size, al);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

void operator delete(void* p, std::align_val_t) noexcept { aligned_free_impl(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free_impl(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free_impl(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free_impl(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    aligned_free_impl(p);
}
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    aligned_free_impl(p);
}