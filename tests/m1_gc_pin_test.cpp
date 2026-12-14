#include <ANNchor/annchor.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

namespace {

void fill_row(std::vector<float>& data, size_t row, size_t dim, float seed) {
    for (size_t d = 0; d < dim; ++d)
        data[row * dim + d] =
            seed + 0.01f * static_cast<float>((row * 11 + d * 7) % 23);
}

size_t live_records(const annchor::UndoLogManager& log, uint32_t node,
                    const annchor::PruneRecord** records = nullptr) {
    const annchor::PruneRecord* local_records = nullptr;
    const size_t count = log.getRecoverRecords(
        node, /*level=*/0, &local_records);
    if (records) *records = local_records;
    return count;
}

}  // namespace

int main() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 64;
    constexpr size_t k = 1;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = false;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;
    cfg.arena_threads = 2;

    ANNchor<float> index(base_n + 8, dim, 2, 12, 80, METRIC_L2, cfg);
    index.set_query_params(QParams(32));

    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        fill_row(base, i, dim, static_cast<float>(i % 13));
        base_tags[i] = static_cast<uint32_t>(1000 + i);
    }
    index.build(base.data(), base_tags.data(), base_n);
    if (index.test_commit_view_limit() != base_n) {
        std::cerr << "unexpected initial commit boundary\n";
        return 1;
    }

    std::vector<float> query(dim);
    fill_row(query, 0, dim, 3.0f);
    uint32_t answer = std::numeric_limits<uint32_t>::max();
    uint32_t* answer_row = &answer;
    size_t served_wm = 0;
    std::atomic<int> query_rc{-1};
    std::atomic<bool> query_threw{false};

    index.test_arm_pause_after_query_setup();
    std::thread reader([&] {
        try {
            query_rc.store(index.batch_search(query.data(), k, 1,
                                              &answer_row, &served_wm),
                           std::memory_order_release);
        } catch (...) {
            query_threw.store(true, std::memory_order_release);
        }
    });

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!index.test_pause_after_query_setup_entered() &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!index.test_pause_after_query_setup_entered()) {
        index.test_release_pause_after_query_setup();
        reader.join();
        std::cerr << "reader did not pause after boundary freeze\n";
        return 2;
    }

    const long frozen = static_cast<long>(base_n);
    if (index.test_min_active_snapshot() != frozen) {
        index.test_release_pause_after_query_setup();
        reader.join();
        std::cerr << "frozen batch watermark was not active before dispatch\n";
        return 3;
    }

    // x is exactly the reader's exclusive boundary.  It must remain replayable
    // while that reader is active, even after the writer commits past x.
    const uint32_t x = static_cast<uint32_t>(base_n);
    annchor::UndoLogManager log(1);
    log.recordPrune(/*node_id=*/0, /*level=*/0,
                    /*deleted_neighbor=*/7, /*pruning_batch=*/x);

    std::vector<float> inserted(2 * dim);
    fill_row(inserted, 0, dim, 21.0f);
    fill_row(inserted, 1, dim, 22.0f);
    const uint32_t inserted_tags[2] = {900001u, 900002u};
    if (index.batch_insert(inserted.data(), inserted_tags, 2) != 0 ||
        index.test_commit_view_limit() != base_n + 2) {
        index.test_release_pause_after_query_setup();
        reader.join();
        std::cerr << "writer did not advance commit boundary past x\n";
        return 4;
    }

    const long active_horizon = index.test_gc_horizon();
    log.truncateBefore(0, static_cast<uint32_t>(active_horizon));
    const annchor::PruneRecord* active_records = nullptr;
    if (active_horizon != frozen ||
        live_records(log, 0, &active_records) != 1 || !active_records ||
        active_records[0].pruning_batch != x) {
        index.test_release_pause_after_query_setup();
        reader.join();
        std::cerr << "active watermark failed to retain prune record x\n";
        return 5;
    }

    index.test_release_pause_after_query_setup();
    reader.join();
    if (query_threw.load(std::memory_order_acquire) ||
        query_rc.load(std::memory_order_acquire) != 0 ||
        served_wm != base_n ||
        index.test_min_active_snapshot() !=
            annchor::SnapshotTracker::INACTIVE) {
        std::cerr << "reader did not release the frozen watermark cleanly\n";
        return 6;
    }

    // No further commit is needed: once the reader is inactive, pin release
    // refreshes the horizon to the already-current exclusive commit boundary.
    const long inactive_horizon = index.test_gc_horizon();
    log.truncateBefore(0, static_cast<uint32_t>(inactive_horizon));
    if (inactive_horizon != static_cast<long>(base_n + 2) ||
        live_records(log, 0) != 0) {
        std::cerr << "inactive watermark still prevented GC below commit\n";
        return 7;
    }

    std::cout << "m1 gc pin test ok frozen=" << frozen
              << " active_horizon=" << active_horizon
              << " inactive_horizon=" << inactive_horizon << "\n";
    return 0;
}
