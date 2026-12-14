#include <ANNchor/annchor.hpp>

#include <atomic>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

namespace {

void fill_vec(std::vector<float>& data, size_t row, size_t dim, float base) {
    for (size_t d = 0; d < dim; ++d)
        data[row * dim + d] =
            base + 0.001f * static_cast<float>((row * 13 + d) % 17);
}

}  // namespace

int main() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 256;
    constexpr size_t batch_n = 32;
    constexpr size_t query_n = 32;
    constexpr size_t k = 5;

    ANNchorConfig cfg;
    cfg.batch_size = batch_n;
    cfg.arena_threads = 2;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = true;
    cfg.enable_two_stage_insert = true;
    cfg.enable_coop = true;
    cfg.coop_k = 1;
    cfg.coop_queue_cap = 64;
    cfg.coop_engage_frac = 0.5;
    cfg.coop_read_starve_frac = 1.0;
    cfg.enable_insert_first = true;
    cfg.insert_first_tau_ms = 1.0;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(4096, dim, 2, 12, 80, METRIC_L2, cfg);
    index.set_query_params(QParams(40));

    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        fill_vec(base, i, dim, static_cast<float>(i % 32));
        base_tags[i] = static_cast<uint32_t>(i);
    }
    index.build(base.data(), base_tags.data(), base_n);

    std::atomic<bool> started{false};
    std::atomic<bool> done{false};
    std::thread writer([&] {
        started.store(true, std::memory_order_release);
        for (size_t b = 0; b < 8; ++b) {
            std::vector<float> ins(batch_n * dim);
            std::vector<uint32_t> tags(batch_n);
            for (size_t i = 0; i < batch_n; ++i) {
                fill_vec(ins, i, dim, static_cast<float>((b + i) % 32));
                tags[i] = static_cast<uint32_t>(base_n + b * batch_n + i);
            }
            index.batch_insert(ins.data(), tags.data(), batch_n);
        }
        done.store(true, std::memory_order_release);
    });

    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();

    size_t searches = 0;
    size_t non_empty = 0;
    while (!done.load(std::memory_order_acquire) || searches < 4) {
        std::vector<float> queries(query_n * dim);
        for (size_t i = 0; i < query_n; ++i)
            fill_vec(queries, i, dim,
                     static_cast<float>((i + searches) % 32));
        std::vector<uint32_t> results(query_n * k,
                                      std::numeric_limits<uint32_t>::max());
        std::vector<uint32_t*> rows(query_n);
        for (size_t i = 0; i < query_n; ++i) rows[i] = results.data() + i * k;
        index.batch_search(queries.data(), k, query_n, rows.data());
        for (uint32_t id : results)
            if (id != std::numeric_limits<uint32_t>::max()) ++non_empty;
        ++searches;
    }

    writer.join();

    if (non_empty == 0) {
        std::cerr << "m3 overlap test returned only sentinels\n";
        return 2;
    }

    std::cout << "m3 overlap test ok searches=" << searches
              << " non_empty=" << non_empty << "\n";
    return 0;
}
