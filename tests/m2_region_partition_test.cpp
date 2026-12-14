#include <ANNchor/annchor.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void fill_points(std::vector<float>& data, size_t rows, size_t dim,
                 uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < rows * dim; ++i) data[i] = dist(rng);
}

ANNchorConfig region_cfg(size_t batch_size, size_t anchor_cap,
                         size_t arena_threads = 1) {
    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.batch_size = batch_size;
    cfg.max_points_per_region = anchor_cap;
    cfg.arena_threads = arena_threads;
    return cfg;
}

bool check_partition(const ANNchor<float>& index, size_t anchors,
                     size_t anchor_cap, size_t storage_capacity,
                     const std::string& label) {
    const auto occupancy = index.test_region_anchor_occupancies();
    const size_t region_count = index.test_region_count();
    const size_t sum =
        std::accumulate(occupancy.begin(), occupancy.end(), size_t{0});
    const size_t lower = anchors / anchor_cap + (anchors % anchor_cap != 0);

    if (index.test_region_storage_capacity() != storage_capacity) {
        std::cerr << label << ": storage capacity="
                  << index.test_region_storage_capacity()
                  << " expected=" << storage_capacity << "\n";
        return false;
    }
    if (occupancy.size() != region_count || region_count < lower ||
        region_count > anchors) {
        std::cerr << label << ": region count=" << region_count
                  << " expected range=[" << lower << "," << anchors << "]\n";
        return false;
    }
    if (sum != anchors) {
        std::cerr << label << ": reserved anchors=" << sum
                  << " expected=" << anchors << "\n";
        return false;
    }
    for (size_t region = 0; region < occupancy.size(); ++region) {
        if (occupancy[region] == 0 || occupancy[region] > anchor_cap) {
            std::cerr << label << ": region " << region
                      << " occupancy=" << occupancy[region]
                      << " cap=" << anchor_cap << "\n";
            return false;
        }
    }
    return true;
}

int run_zero_cap_case() {
    auto cfg = region_cfg(1, 1);
    cfg.max_points_per_region = 0;
    try {
        ANNchor<float> index(16, 4, 1, 4, 20, METRIC_L2, cfg);
        (void)index;
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "H=0 should be rejected\n";
    return 1;
}

int run_region_id_domain_case() {
    if (std::numeric_limits<size_t>::max() <=
        static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
        return 0;
    auto cfg = region_cfg(1, 1);
    const size_t too_many =
        static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1;
    try {
        ANNchor<float> index(too_many, 4, 1, 4, 20, METRIC_L2, cfg);
        (void)index;
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "out-of-domain max_elements should be rejected before allocation\n";
    return 6;
}

int run_atomic_contention_case() {
    constexpr size_t workers = 32;
    auto cfg = region_cfg(1, 2);
    ANNchor<float> index(workers + 1, 4, workers, 4, 20, METRIC_L2, cfg);

    const uint32_t shared_region = index.test_open_region_with_anchor();
    std::atomic<size_t> ready{0};
    std::atomic<bool> go{false};
    std::atomic<size_t> successes{0};
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (size_t i = 0; i < workers; ++i) {
        threads.emplace_back([&] {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            if (index.test_try_reserve_anchor(shared_region, 2))
                successes.fetch_add(1, std::memory_order_relaxed);
        });
    }
    while (ready.load(std::memory_order_acquire) != workers)
        std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& thread : threads) thread.join();

    auto occupancy = index.test_region_anchor_occupancies();
    if (successes.load(std::memory_order_relaxed) != 1 ||
        occupancy.size() != 1 || occupancy[0] != 2) {
        std::cerr << "same-region CAS should admit exactly one contender at H=2\n";
        return 7;
    }

    ready.store(0, std::memory_order_relaxed);
    go.store(false, std::memory_order_relaxed);
    threads.clear();
    std::vector<uint32_t> opened(workers);
    for (size_t i = 0; i < workers; ++i) {
        threads.emplace_back([&, i] {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            opened[i] = index.test_open_region_with_anchor();
        });
    }
    while (ready.load(std::memory_order_acquire) != workers)
        std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& thread : threads) thread.join();

    std::sort(opened.begin(), opened.end());
    for (size_t i = 0; i < opened.size(); ++i) {
        if (opened[i] != i + 1) {
            std::cerr << "open-region CAS produced a duplicate or skipped ID\n";
            return 8;
        }
    }
    occupancy = index.test_region_anchor_occupancies();
    if (index.test_region_count() != workers + 1 ||
        occupancy.size() != workers + 1 ||
        !std::all_of(occupancy.begin() + 1, occupancy.end(),
                     [](size_t value) { return value == 1; })) {
        std::cerr << "parallel region opens did not publish one anchor per ID\n";
        return 9;
    }
    return 0;
}

int run_sequential_cases() {
    constexpr size_t dim = 8;
    constexpr size_t rows = 37;
    constexpr size_t max_elements = 43;
    std::vector<float> data(rows * dim);
    std::vector<uint32_t> tags(rows);
    fill_points(data, rows, dim, 20260715);
    std::iota(tags.begin(), tags.end(), uint32_t{0});

    for (size_t cap : {size_t{1}, size_t{8}, size_t{64}}) {
        auto cfg = region_cfg(1, cap);
        ANNchor<float> index(max_elements, dim, 1, 8, 40, METRIC_L2, cfg);
        index.build(data.data(), tags.data(), rows);
        if (!check_partition(index, rows, cap, max_elements,
                             "sequential H=" + std::to_string(cap)))
            return 2;
        if (cap == 1 && index.test_region_count() != rows) {
            std::cerr << "H=1 should create one anchor region per point\n";
            return 3;
        }
    }
    return 0;
}

int run_parallel_insert_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_rows = 64;
    constexpr size_t insert_rows = 256;
    constexpr size_t total_rows = base_rows + insert_rows;
    constexpr size_t max_elements = total_rows + 16;
    constexpr size_t anchor_cap = 2;

    std::vector<float> base(base_rows * dim);
    std::vector<float> inserts(insert_rows * dim);
    std::vector<uint32_t> base_tags(base_rows);
    std::vector<uint32_t> insert_tags(insert_rows);
    fill_points(base, base_rows, dim, 20260716);
    fill_points(inserts, insert_rows, dim, 20260717);
    std::iota(base_tags.begin(), base_tags.end(), uint32_t{0});
    std::iota(insert_tags.begin(), insert_tags.end(),
              static_cast<uint32_t>(base_rows));

    auto cfg = region_cfg(insert_rows, anchor_cap, 8);
    ANNchor<float> index(max_elements, dim, 8, 8, 40, METRIC_L2, cfg);
    index.build(base.data(), base_tags.data(), base_rows);
    if (index.batch_insert(inserts.data(), insert_tags.data(), insert_rows) != 0) {
        std::cerr << "parallel region insert failed\n";
        return 4;
    }
    if (!check_partition(index, total_rows, anchor_cap, max_elements,
                         "parallel H=2"))
        return 5;
    return 0;
}

}  // namespace

int main() {
    if (const int rc = run_zero_cap_case()) return rc;
    if (const int rc = run_region_id_domain_case()) return rc;
    if (const int rc = run_atomic_contention_case()) return rc;
    if (const int rc = run_sequential_cases()) return rc;
    if (const int rc = run_parallel_insert_case()) return rc;
    std::cout << "m2 region partition test ok\n";
    return 0;
}
