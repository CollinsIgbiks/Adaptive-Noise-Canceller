// Real-time safety: step(), process() and reset() must never allocate.
// Built as its own binary (anc_alloc_tests) because it replaces the global
// operator new/delete to count allocations.

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "alloc_counter.hpp"
#include "anc/lms.hpp"

namespace {

using anc::LMS;
using anc::NLMS;
using anc::test::AllocationScope;

// Allocated pointers escape here, so the compiler cannot remove the new/delete
// pairs in the counter self-test (allowed for new-expressions since C++14).
void* volatile g_sink[8];

// ---------------------------------------------------------------------------
// The counter itself works (otherwise a zero below would prove nothing)
// ---------------------------------------------------------------------------
TEST(AllocationCounter, CountsEveryKindOfNew) {
    std::size_t n = 0;
    {
        AllocationScope scope;
        auto* a = new int(1);
        auto* b = new int[4];
        auto* c = new (std::nothrow) double(2.0);
        struct alignas(64) Wide { double v[8]; };
        auto* d = new Wide;
        std::vector<int> v(100);
        n = scope.count();
        g_sink[0] = a; g_sink[1] = b; g_sink[2] = c; g_sink[3] = d; g_sink[4] = v.data();
        delete a;
        delete[] b;
        delete c;
        delete d;
    }
    EXPECT_EQ(n, 5u);
}

TEST(AllocationCounter, ZeroWhenNothingAllocates) {
    AllocationScope scope;
    volatile int x = 0;
    for (int i = 0; i < 100; ++i) x = x + i;
    const std::size_t allocations = scope.count();
    EXPECT_EQ(allocations, 0u);
}

// ---------------------------------------------------------------------------
// Filters: no allocation after construction
// ---------------------------------------------------------------------------
template <typename F> struct Maker;
template <typename T> struct Maker<LMS<T>> {
    static LMS<T> make() { return LMS<T>(32, T(0.005)); }
};
template <typename T> struct Maker<NLMS<T>> {
    static NLMS<T> make() { return NLMS<T>(32, T(0.5), T(1e-8)); }
};

template <typename F>
class NoAllocation : public ::testing::Test {
protected:
    using Scalar = typename F::value_type;
    static constexpr std::size_t kN = 1024;

    // Buffers are created before any counting window opens.
    std::vector<Scalar> d_ = std::vector<Scalar>(kN), x_ = std::vector<Scalar>(kN),
                        e_ = std::vector<Scalar>(kN), y_ = std::vector<Scalar>(kN);

    void SetUp() override {
        for (std::size_t i = 0; i < kN; ++i) {
            x_[i] = static_cast<Scalar>(static_cast<double>(i * 7919u % 1000u) / 500.0 - 1.0);
            d_[i] = static_cast<Scalar>(0.5) * x_[i];
        }
    }
};

using FilterTypes = ::testing::Types<LMS<double>, NLMS<double>, LMS<float>, NLMS<float>>;

struct FilterName {
    template <typename F>
    static std::string GetName(int) {
        const std::string algo = std::is_same<F, LMS<typename F::value_type>>::value ? "LMS" : "NLMS";
        return algo + (std::is_same<typename F::value_type, float>::value ? "_float" : "_double");
    }
};
TYPED_TEST_SUITE(NoAllocation, FilterTypes, FilterName);

TYPED_TEST(NoAllocation, ProcessStepAndReset) {
    using T = typename TestFixture::Scalar;
    TypeParam f = Maker<TypeParam>::make();
    const std::size_t N = TestFixture::kN;
    T y1 = T(0);

    AllocationScope scope;
    f.process(this->d_.data(), this->x_.data(), this->e_.data(), this->y_.data(), N);
    f.process(this->d_.data(), this->x_.data(), this->e_.data(), nullptr, N);
    f.process(this->d_.data(), this->x_.data(), this->d_.data(), this->x_.data(), 256);  // in place
    for (std::size_t i = 0; i < 64; ++i) f.step(this->d_[i], this->x_[i], &y1);
    f.step(T(1), T(1));
    f.reset();
    f.process(this->d_.data(), this->x_.data(), this->e_.data(), this->y_.data(), 1);
    const std::size_t allocations = scope.count();

    EXPECT_EQ(allocations, 0u);
}

TYPED_TEST(NoAllocation, ThroughBaseClass) {
    using T = typename TestFixture::Scalar;
    std::unique_ptr<anc::AdaptiveFilter<T>> f =
        std::make_unique<TypeParam>(Maker<TypeParam>::make());

    AllocationScope scope;
    f->process(this->d_.data(), this->x_.data(), this->e_.data(), this->y_.data(),
               TestFixture::kN);
    f->step(T(1), T(1));
    f->reset();
    const std::size_t allocations = scope.count();

    EXPECT_EQ(allocations, 0u);
}

// Construction is allowed to allocate (all buffers are created there).
TEST(NoAllocation, ConstructionAllocates) {
    AllocationScope scope;
    NLMS<double> f(32, 0.5);
    const std::size_t allocations = scope.count();
    EXPECT_GT(allocations, 0u);
    EXPECT_EQ(f.length(), 32u);
}

}  // namespace