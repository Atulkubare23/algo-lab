#include <thread>

#include "algo/core/rng.hpp"
#include "algo/lowlat/latency_histogram.hpp"
#include "algo/lowlat/object_pool.hpp"
#include "algo/lowlat/spsc_queue.hpp"
#include "check.hpp"

using namespace algo;

TEST(rng_moments_and_reproducibility) {
    Rng a(1), b(1);
    for (int i = 0; i < 100; ++i) CHECK(a.next() == b.next());
    Rng r(3);
    double s = 0, s2 = 0, e = 0;
    const int n = 400000;
    for (int i = 0; i < n; ++i) {
        const double z = r.normal();
        s += z;
        s2 += z * z;
        e += r.exponential(2.0);
    }
    CHECK_NEAR(s / n, 0.0, 0.01);
    CHECK_NEAR(s2 / n, 1.0, 0.01);
    CHECK_NEAR(e / n, 0.5, 0.005);
    double ps = 0;
    for (int i = 0; i < 100000; ++i) ps += static_cast<double>(r.poisson(3.5));
    CHECK_NEAR(ps / 100000, 3.5, 0.03);
}

TEST(norm_inv_round_trip) {
    for (double p : {1e-10, 1e-4, 0.01, 0.2, 0.5, 0.8, 0.975, 0.9999}) CHECK_NEAR(norm_cdf(norm_inv(p)), p, 1e-13 + 1e-12 * p);
    CHECK_NEAR(norm_inv(0.975), 1.959963984540054, 1e-12);
}

TEST(spsc_single_thread_semantics) {
    SpscQueue<int> q(4);
    CHECK(q.capacity() == 4);
    int v = -1;
    CHECK(!q.try_pop(v));
    for (int i = 0; i < 4; ++i) CHECK(q.try_push(i));
    CHECK(!q.try_push(99));  // full
    for (int i = 0; i < 4; ++i) {
        CHECK(q.try_pop(v));
        CHECK(v == i);
    }
    CHECK(!q.try_pop(v));
}

TEST(spsc_two_threads_preserve_order) {
    SpscQueue<std::uint64_t> q(1024);
    const std::uint64_t n = 2'000'000;
    std::thread prod([&] {
        for (std::uint64_t i = 1; i <= n; ++i)
            while (!q.try_push(i)) {}
    });
    std::uint64_t expect = 1, sum = 0;
    bool in_order = true;
    while (expect <= n) {
        std::uint64_t v;
        if (q.try_pop(v)) {
            if (v != expect) in_order = false;
            sum += v;
            ++expect;
        }
    }
    prod.join();
    CHECK(in_order);
    CHECK(sum == n * (n + 1) / 2);
}

TEST(object_pool_reuses_slots) {
    struct X { int a; double b; };
    ObjectPool<X> pool(3);
    X* p1 = pool.create(X{1, 1.0});
    X* p2 = pool.create(X{2, 2.0});
    X* p3 = pool.create(X{3, 3.0});
    CHECK(pool.in_use() == 3);
    bool threw = false;
    try { pool.create(X{4, 4.0}); } catch (const std::bad_alloc&) { threw = true; }
    CHECK(threw);
    pool.destroy(p2);
    X* p4 = pool.create(X{5, 5.0});
    CHECK(p4 == p2);  // LIFO reuse: hot slot first
    CHECK(p1->a == 1 && p3->a == 3 && p4->a == 5);
    CHECK(pool.owns(p1) && pool.owns(p4));
}

TEST(latency_histogram_percentiles) {
    LatencyHistogram h(7);
    for (std::uint64_t v = 1; v <= 100000; ++v) h.record(v);
    CHECK(h.count() == 100000);
    // Relative error bounded by 1/128 per bucket.
    CHECK_NEAR(static_cast<double>(h.percentile(0.5)), 50000, 50000 / 100.0);
    CHECK_NEAR(static_cast<double>(h.percentile(0.99)), 99000, 99000 / 100.0);
    CHECK(h.percentile(1.0) == 100000);
    CHECK(h.min() == 1 && h.max() == 100000);
    LatencyHistogram small;
    for (std::uint64_t v : {5, 5, 5, 7}) small.record(v);
    CHECK(small.percentile(0.5) == 5);  // exact below 2^precision
    CHECK(small.percentile(1.0) == 7);
}
