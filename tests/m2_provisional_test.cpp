#include <ANNchor/annchor.hpp>

#include <atomic>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace {

void fill_random(std::vector<float>& data, size_t row, size_t dim,
                 std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t d = 0; d < dim; ++d) data[row * dim + d] = dist(rng);
}

}  // namespace

int main() {
    constexpr size_t dim = 64;
    constexpr size_t base_n = 5000;
    constexpr size_t batch_n = 1024;
    constexpr size_t query_n = 16;
    constexpr size_t k = 10;
    constexpr size_t max_elements = base_n + batch_n + 100;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;  // isolate fresh validation; coop has its own overlap test.
    cfg.enable_two_stage_insert = true;
    cfg.enable_insert_first = false;
    cfg.batch_size = batch_n;
    cfg.slide_window_cap_batches = 4;
    cfg.region_filter_min_backlog = 1;
    cfg.fn_budget_frac = 0.08;
    cfg.audit_every = 8;
    cfg.debug_rows = true;
    cfg.arena_threads = 1;

    std::mt19937 rng(456);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        base_tags[i] = static_cast<uint32_t>(i);
        fill_random(base, i, dim, rng);
    }

    ANNchor<float> index(max_elements, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);

    std::vector<float> inserts(batch_n * dim);
    std::vector<uint32_t> insert_tags(batch_n);
    for (size_t i = 0; i < batch_n; ++i) {
        insert_tags[i] = static_cast<uint32_t>(base_n + i);
        fill_random(inserts, i, dim, rng);
    }

    std::vector<float> queries(query_n * dim);
    for (size_t i = 0; i < query_n; ++i) {
        const size_t src = i % batch_n;
        for (size_t d = 0; d < dim; ++d)
            queries[i * dim + d] = inserts[src * dim + d];
    }

    std::atomic<bool> writer_done{false};
    std::thread writer([&] {
        index.batch_insert(inserts.data(), insert_tags.data(), batch_n);
        writer_done.store(true, std::memory_order_release);
    });

    size_t searches = 0;
    size_t non_empty = 0;
    while (!writer_done.load(std::memory_order_acquire) || searches < 8) {
        std::vector<uint32_t> results(query_n * k,
                                      std::numeric_limits<uint32_t>::max());
        std::vector<uint32_t*> rows(query_n);
        for (size_t i = 0; i < query_n; ++i) rows[i] = results.data() + i * k;

        index.batch_search(queries.data(), k, query_n, rows.data());
        for (uint32_t id : results)
            if (id != std::numeric_limits<uint32_t>::max()) ++non_empty;
        ++searches;

        // Writer is heavy enough to expose provisional rows; bail cleanly if a slow sanitizer hits the cap.
        if (searches >= 24 && !writer_done.load(std::memory_order_acquire))
            break;
    }

    writer.join();

    if (non_empty == 0) {
        std::cerr << "m2 provisional test returned only sentinels\n";
        return 2;
    }

    std::cout << "m2 provisional test ok searches=" << searches
              << " non_empty=" << non_empty << "\n";
    return 0;
}
