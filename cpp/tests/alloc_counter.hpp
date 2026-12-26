#pragma once

// Counts heap allocations made through global operator new (every form:
// plain, array, nothrow, aligned). Only linked into anc_alloc_tests, which
// replaces the global operators in alloc_counter.cpp.
//
// Usage:
//     anc::test::AllocationScope scope;   // starts counting
//     ... code under test ...
//     EXPECT_EQ(scope.count(), 0u);       // stops counting on first call
//
// Do not call GoogleTest assertions inside the scope: they may allocate.

#include <cstddef>

namespace anc::test {

void begin_counting() noexcept;
std::size_t end_counting() noexcept;  // returns allocations since begin_counting()

class AllocationScope {
public:
    AllocationScope() noexcept { begin_counting(); }
    ~AllocationScope() { if (!done_) end_counting(); }
    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;

    std::size_t count() noexcept {
        if (!done_) { result_ = end_counting(); done_ = true; }
        return result_;
    }

private:
    bool done_ = false;
    std::size_t result_ = 0;
};

}  // namespace anc::test