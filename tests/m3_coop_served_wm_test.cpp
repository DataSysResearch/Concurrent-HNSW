// batch_search reports its served commit view on both coop paths (it used to
// leave 0 whenever coop was on): transparent, engaged, and after a commit.
#include <ANNchor/annchor.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr size_t kDim = 16;
constexpr size_t kBase = 2000;
constexpr size_t kBatch = 128;
constexpr size_t kK = 10;
constexpr size_t kQueries = 8;

template <typename Pred>
bool wait_for(Pred&& pred) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pred() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return pred();
}

}  // namespace

int main() {
    std::mt19937 rng(11);
    std::normal_distribution<float> g(0.f, 1.f);
    auto vectors = [&](size_t n) {
        std::vector<float> v(n * kDim);
        for (float& x : v) x = g(rng);
        return v;
    };
    ANNchorConfig cfg;
    cfg.enable_coop = true;
    cfg.coop_read_starve_frac = 1.0;
    cfg.batch_size = kBatch;
    cfg.arena_threads = 2;
    ANNchor<float> index(kBase + kBatch, kDim, 2, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    std::vector<float> base = vectors(kBase), batch = vectors(kBatch),
                       queries = vectors(kQueries);
    std::vector<uint32_t> tags(kBase + kBatch);
    for (size_t i = 0; i < tags.size(); ++i) tags[i] = static_cast<uint32_t>(i);
    index.build(base.data(), tags.data(), kBase);

    std::vector<uint32_t> out(kQueries * kK);
    std::vector<uint32_t*> rows(kQueries);
    for (size_t i = 0; i < kQueries; ++i) rows[i] = out.data() + i * kK;
    auto search = [&](size_t& served) {
        served = 0;
        return index.batch_search(queries.data(), kK, kQueries, rows.data(),
                                  &served);
    };

    // No writer: coop stays transparent.
    size_t served = 0;
    const uint64_t engaged0 = annchor::coop_batches_engaged.load();
    if (search(served) != 0 || served != kBase) {
        std::cerr << "transparent served=" << served << "\n";
        return 1;
    }
    if (annchor::coop_batches_engaged.load() != engaged0) return 2;

    // A writer paused mid-insert engages coop; its batch is not committed yet.
    index.test_arm_pause_before_add(tags[kBase + kBatch / 2]);
    int insert_rc = -1;
    std::thread writer([&] {
        insert_rc = index.batch_insert(batch.data(), tags.data() + kBase, kBatch);
    });
    if (!wait_for([&] { return index.test_pause_before_add_entered(); })) {
        index.test_release_pause_before_add();
        writer.join();
        return 3;
    }
    // The read pins at entry, then waits while the batch commits.
    index.test_arm_pause_after_query_setup();
    int engaged_rc = -1;
    std::thread reader([&] { engaged_rc = search(served); });
    const bool pinned =
        wait_for([&] { return index.test_pause_after_query_setup_entered(); });
    const bool engaged = annchor::coop_batches_engaged.load() == engaged0 + 1;
    index.test_release_pause_before_add();
    writer.join();
    index.test_release_pause_after_query_setup();
    reader.join();
    if (!pinned || !engaged || engaged_rc != 0 || insert_rc != 0 ||
        served != kBase) {
        std::cerr << "engaged=" << engaged << " served=" << served << "\n";
        return 4;
    }

    if (search(served) != 0 || served != kBase + kBatch) {
        std::cerr << "after commit served=" << served << "\n";
        return 5;
    }
    std::cout << "m3 coop served wm test ok\n";
    return 0;
}
