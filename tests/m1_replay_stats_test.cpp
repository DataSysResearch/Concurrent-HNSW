// enable_query_replay_stats: a read paused at its view while later batches prune
// must replay; replay_queries/replay_edges count it only while the flag is on.
#include <ANNchor/annchor.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr size_t kDim = 16;
constexpr size_t kBase = 2000;
constexpr size_t kBatch = 128;
constexpr size_t kBatchesPerPause = 4;
constexpr size_t kQueries = 32;
constexpr size_t kK = 10;

template <typename Pred>
bool wait_for(Pred&& pred) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pred() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return pred();
}

struct Fixture {
    std::mt19937 rng{20261214};
    std::normal_distribution<float> dist{0.0f, 1.0f};
    uint32_t next_tag{0};

    std::vector<float> vectors(size_t n) {
        std::vector<float> v(n * kDim);
        for (float& x : v) x = dist(rng);
        return v;
    }
    std::vector<uint32_t> tags(size_t n) {
        std::vector<uint32_t> t(n);
        for (uint32_t& x : t) x = next_tag++;
        return t;
    }
};

ANNchorConfig make_config(bool replay_stats) {
    ANNchorConfig cfg;
    cfg.enable_coop = false;
    cfg.batch_size = kBatch;
    cfg.arena_threads = 2;
    cfg.enable_query_replay_stats = replay_stats;
    return cfg;
}

// One batch of reads pinned before kBatchesPerPause batches insert and prune.
int paused_read(ANNchor<float>& index, Fixture& fx) {
    std::vector<float> queries = fx.vectors(kQueries);
    std::vector<uint32_t> out(kQueries * kK);
    std::vector<uint32_t*> rows(kQueries);
    for (size_t i = 0; i < kQueries; ++i) rows[i] = out.data() + i * kK;
    index.test_arm_pause_after_query_setup();
    std::thread reader([&] {
        index.batch_search(queries.data(), kK, kQueries, rows.data());
    });
    if (!wait_for([&] { return index.test_pause_after_query_setup_entered(); })) {
        index.test_release_pause_after_query_setup();
        reader.join();
        return 1;
    }
    int rc = 0;
    for (size_t b = 0; b < kBatchesPerPause; ++b) {
        std::vector<float> data = fx.vectors(kBatch);
        std::vector<uint32_t> tags = fx.tags(kBatch);
        if (index.batch_insert(data.data(), tags.data(), kBatch) != 0) rc = 2;
    }
    index.test_release_pause_after_query_setup();
    reader.join();
    return rc;
}

int fresh_read(ANNchor<float>& index, Fixture& fx) {
    std::vector<float> queries = fx.vectors(kQueries);
    std::vector<uint32_t> out(kQueries * kK);
    std::vector<uint32_t*> rows(kQueries);
    for (size_t i = 0; i < kQueries; ++i) rows[i] = out.data() + i * kK;
    return index.batch_search(queries.data(), kK, kQueries, rows.data());
}

int run_case(bool flag_in_config) {
    Fixture fx;
    ANNchor<float> index(kBase + 3 * kBatchesPerPause * kBatch, kDim, 2,
                         /*M=*/8, /*ef_construction=*/64, METRIC_L2,
                         make_config(flag_in_config));
    index.set_query_params(QParams(64));
    std::vector<float> base = fx.vectors(kBase);
    std::vector<uint32_t> base_tags = fx.tags(kBase);
    index.build(base.data(), base_tags.data(), kBase);
    if (index.is_query_replay_stats_enabled() != flag_in_config) return 10;

    if (paused_read(index, fx) != 0) return 11;
    const size_t q1 = index.replay_queries(), e1 = index.replay_edges();
    if (!flag_in_config) {
        // Off: the same replaying read counts nothing; then turn it on.
        if (q1 != 0 || e1 != 0) {
            std::cerr << "flag off counted q=" << q1 << " e=" << e1 << "\n";
            return 12;
        }
        index.set_enable_query_replay_stats(true);
        if (paused_read(index, fx) != 0) return 13;
    }
    const size_t q2 = index.replay_queries(), e2 = index.replay_edges();
    if (q2 == 0 || q2 > kQueries || e2 < q2) {
        std::cerr << "flag on: q=" << q2 << " e=" << e2 << "\n";
        return 14;
    }
    // A read at the current view after every batch committed has nothing to replay.
    if (fresh_read(index, fx) != 0) return 15;
    if (index.replay_queries() != q2 || index.replay_edges() != e2) {
        std::cerr << "fresh read replayed\n";
        return 16;
    }
    // Off again: a replaying read leaves the totals alone.
    index.set_enable_query_replay_stats(false);
    if (paused_read(index, fx) != 0) return 17;
    if (index.replay_queries() != q2 || index.replay_edges() != e2) {
        std::cerr << "counted after turning the flag off\n";
        return 18;
    }
    std::cout << "case cfg=" << flag_in_config << " replay_queries=" << q2
              << " replay_edges=" << e2 << "\n";
    return 0;
}

}  // namespace

int main() {
    if (int rc = run_case(/*flag_in_config=*/true)) return rc;
    if (int rc = run_case(/*flag_in_config=*/false)) return rc + 20;
    std::cout << "m1 replay stats test ok\n";
    return 0;
}
