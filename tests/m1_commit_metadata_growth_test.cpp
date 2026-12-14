// Commit-boundary metadata must grow geometrically: per-point registration
// (plain addPoint, or batch_insert with one row per batch) used to reallocate
// and copy the whole vector on every commit.
#include <ANNchor/annchor.hpp>

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr size_t kDim = 16;
constexpr size_t kMaxGrowths = 40;  // doubling from 1 covers 2^40 commits

std::vector<float> random_vectors(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> v(n * kDim);
    for (float& x : v) x = g(rng);
    return v;
}

struct GrowthCount {
    size_t last{0}, growths{0};
    void see(size_t capacity) {
        if (capacity != last) ++growths;
        last = capacity;
    }
};

}  // namespace

int main() {
    // Plain graph inserts, as the Segment and Copy-refresh arms run them.
    {
        constexpr size_t n = 20000;
        const std::vector<float> data = random_vectors(n, 1);
        annchor::L2Space space(kDim);
        annchor::HierarchicalNSW<float> graph(&space, n, 16, 40, 100, false, 1);
        graph.setEnableSnapshot(false);
        GrowthCount count;
        for (size_t i = 0; i < n; ++i) {
            graph.addPoint(data.data() + i * kDim, static_cast<annchor::labeltype>(i));
            count.see(graph.testCommitBoundaryCapacity());
        }
        if (count.growths > kMaxGrowths) {
            std::cerr << "addPoint: " << count.growths << " reallocations for "
                      << n << " commits\n";
            return 1;
        }
    }
    // ANNchor with one row per batch.
    {
        constexpr size_t base = 1000, n = 3000;
        const std::vector<float> data = random_vectors(n, 2);
        std::vector<uint32_t> tags(n);
        for (size_t i = 0; i < n; ++i) tags[i] = static_cast<uint32_t>(i);
        ANNchorConfig cfg;
        cfg.batch_size = 1;
        ANNchor<float> index(n, kDim, 1, 16, 40, METRIC_L2, cfg);
        index.build(data.data(), tags.data(), base);
        GrowthCount count;
        for (size_t i = base; i < n; ++i) {
            if (index.batch_insert(data.data() + i * kDim, tags.data() + i, 1) != 0)
                return 2;
            count.see(index.test_commit_boundary_capacity());
        }
        if (count.growths > kMaxGrowths) {
            std::cerr << "batch_insert W=1: " << count.growths
                      << " reallocations for " << n - base << " commits\n";
            return 3;
        }
    }
    std::cout << "m1 commit metadata growth test ok\n";
    return 0;
}
