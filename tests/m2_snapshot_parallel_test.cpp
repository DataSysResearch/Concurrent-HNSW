// Deterministic watermark-gap coverage plus a parallel snapshot stress test.
#include <ANNchor/annchor.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

void fill_random(std::vector<float>& data, size_t row, size_t dim,
                 std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t d = 0; d < dim; ++d) data[row * dim + d] = dist(rng);
}

bool contains(const std::vector<uint32_t>& row, uint32_t tag) {
    return std::find(row.begin(), row.end(), tag) != row.end();
}

template <typename Fn>
bool throws_any(Fn&& fn) {
    try {
        fn();
    } catch (...) {
        return true;
    }
    return false;
}

ANNchorConfig fixed_m2_config(size_t batch_size, size_t arena_threads = 4) {
    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.enable_two_stage_insert = true;
    cfg.batch_size = batch_size;
    cfg.slide_window_cap_batches = 8;
    cfg.region_filter_min_backlog = 1;
    cfg.arena_threads = arena_threads;
    return cfg;
}

}  // namespace

int run_reservation_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 32;
    std::mt19937 rng(20260714);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        fill_random(base, i, dim, rng);
        base_tags[i] = static_cast<uint32_t>(20000 + i * 3);
    }
    std::vector<float> rows(3 * dim);
    for (size_t i = 0; i < 3; ++i) fill_random(rows, i, dim, rng);

    auto cfg = fixed_m2_config(2);
    ANNchor<float> index(base_n + 8, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);
    const size_t count0 = index.test_current_element_count();
    const size_t wm0 = index.test_commit_view_limit();
    const uint32_t duplicate[2] = {900001u, 900001u};
    if (!throws_any([&] { index.batch_insert(rows.data(), duplicate, 2); }) ||
        index.test_service_failed() ||
        index.test_current_element_count() != count0 ||
        index.test_commit_view_limit() != wm0 ||
        index.test_reserved_label_count() != 0 ||
        index.test_active_insert_batch_count() != 0) {
        std::cerr << "same-batch duplicate was not a clean preflight failure\n";
        return 67;
    }
    const uint32_t accepted = duplicate[0];
    if (index.batch_insert(rows.data(), &accepted, 1) != 0) {
        std::cerr << "label was not reusable after duplicate rejection\n";
        return 68;
    }
    const size_t count1 = index.test_current_element_count();
    const uint32_t existing_and_new[2] = {accepted, 900002u};
    if (!throws_any([&] {
            index.batch_insert(rows.data() + dim, existing_and_new, 2);
        }) ||
        index.test_service_failed() ||
        index.test_current_element_count() != count1 ||
        index.test_reserved_label_count() != 0) {
        std::cerr << "mixed existing/new batch mutated before rejection\n";
        return 69;
    }

    auto one_cfg = fixed_m2_config(1);
    ANNchor<float> race(base_n + 1, dim, 1, 16, 200, METRIC_L2, one_cfg);
    race.set_query_params(QParams(64));
    race.build(base.data(), base_tags.data(), base_n);
    const uint32_t contested = 910001u;
    race.test_arm_pause_before_add(contested);
    std::atomic<int> writer_rc{-1};
    std::atomic<bool> writer_threw{false};
    std::thread writer([&] {
        try {
            writer_rc.store(race.batch_insert(rows.data(), &contested, 1),
                            std::memory_order_release);
        } catch (...) {
            writer_threw.store(true, std::memory_order_release);
        }
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!race.test_pause_before_add_entered() &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!race.test_pause_before_add_entered()) {
        race.test_release_pause_before_add();
        writer.join();
        std::cerr << "reservation race did not reach pause\n";
        return 70;
    }
    if (!throws_any([&] { race.batch_insert(rows.data() + dim, &contested, 1); }) ||
        race.test_service_failed() || race.test_reserved_label_count() != 1) {
        race.test_release_pause_before_add();
        writer.join();
        std::cerr << "concurrent same-label reservation was not rejected\n";
        return 71;
    }
    const uint32_t unrelated = 910002u;
    if (!throws_any([&] { race.insert(rows.data() + 2 * dim, unrelated); }) ||
        race.test_service_failed() ||
        race.test_current_element_count() != base_n + 1) {
        race.test_release_pause_before_add();
        writer.join();
        std::cerr << "unrelated insert stole reserved capacity\n";
        return 72;
    }
    race.test_release_pause_before_add();
    writer.join();
    if (writer_threw.load(std::memory_order_acquire) ||
        writer_rc.load(std::memory_order_acquire) != 0 ||
        race.test_current_element_count() != base_n + 1 ||
        race.test_commit_view_limit() != base_n + 1 ||
        race.test_reserved_label_count() != 0) {
        std::cerr << "winning reservation did not commit exactly once\n";
        return 73;
    }
    return 0;
}

int run_failstop_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 32;
    std::mt19937 rng(20260715);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        fill_random(base, i, dim, rng);
        tags[i] = static_cast<uint32_t>(30000 + i * 5);
    }
    std::vector<float> point(dim);
    fill_random(point, 0, dim, rng);
    const uint32_t failed_tag = 920001u;
    auto cfg = fixed_m2_config(1);
    ANNchor<float> index(base_n + 8, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), tags.data(), base_n);
    index.test_arm_fail_after_registry();
    if (!throws_any([&] { index.batch_insert(point.data(), &failed_tag, 1); }) ||
        !index.test_service_failed() ||
        index.test_current_element_count() != base_n + 1 ||
        index.test_commit_view_limit() != base_n ||
        index.test_active_insert_batch_count() != 1 ||
        index.test_failed_retained_batch_count() != 1 ||
        index.test_reserved_label_count() != 0) {
        std::cerr << "post-registry failure did not retain+poison\n";
        return 74;
    }
    std::vector<uint32_t> result;
    std::vector<uint32_t> row(4, 0);
    uint32_t* out = row.data();
    if (!throws_any([&] { index.insert(point.data(), failed_tag + 1); }) ||
        !throws_any([&] { index.batch_insert(point.data(), &failed_tag, 1); }) ||
        !throws_any([&] { index.search(point.data(), 4, result); }) ||
        !throws_any([&] { index.batch_search(point.data(), 4, 1, &out); })) {
        std::cerr << "fail-stopped facade accepted a later operation\n";
        return 75;
    }

    ANNchor<float> partial(base_n + 8, dim, 1, 16, 200, METRIC_L2, cfg);
    partial.set_query_params(QParams(64));
    partial.build(base.data(), tags.data(), base_n);
    partial.test_arm_fail_after_add(failed_tag);
    if (!throws_any(
            [&] { partial.batch_insert(point.data(), &failed_tag, 1); }) ||
        !partial.test_service_failed() ||
        partial.test_current_element_count() != base_n + 1 ||
        partial.test_commit_view_limit() != base_n ||
        partial.test_failed_retained_batch_count() != 1 ||
        partial.test_reserved_label_count() != 0) {
        std::cerr << "post-add failure did not retain partial ID+poison\n";
        return 76;
    }
    return 0;
}

int run_watermark_gap_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 128;
    constexpr size_t k = 10;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.enable_two_stage_insert = true;
    cfg.batch_size = 1;
    cfg.slide_window_cap_batches = 8;
    // Both one and two active rows are below this existing gate, so M2 must use
    // the exact arm while the test isolates registry/watermark semantics.
    cfg.region_filter_min_backlog = 3;
    cfg.arena_threads = 4;

    std::mt19937 rng(20260710);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        base_tags[i] = static_cast<uint32_t>(i);
        fill_random(base, i, dim, rng);
    }

    ANNchor<float> index(base_n + 32, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);

    std::vector<float> inserts(2 * dim);
    fill_random(inserts, 0, dim, rng);
    fill_random(inserts, 1, dim, rng);
    const uint32_t tags[2] = {static_cast<uint32_t>(base_n),
                              static_cast<uint32_t>(base_n + 1)};

    auto query_twin = [&](size_t row, size_t expected_fresh_scores,
                          const char* phase) {
        std::vector<uint32_t> result(k,
                                     std::numeric_limits<uint32_t>::max());
        uint32_t* out = result.data();
        index.test_reset_fresh_val_exact_scores();
        index.batch_search(inserts.data() + row * dim, k, 1, &out);
        const uint64_t scores = index.test_fresh_val_exact_scores();
        if (!contains(result, tags[row]) || scores != expected_fresh_scores) {
            std::cerr << "watermark-gap " << phase << " failed: twin="
                      << contains(result, tags[row]) << " fresh_scores="
                      << scores << " expected=" << expected_fresh_scores
                      << "\n";
            return false;
        }
        return true;
    };

    // Writer 1 has allocated the earliest id but cannot mark it ready. This
    // freezes the commit watermark while leaving its registered row queryable.
    index.test_arm_pause_after_add(tags[0]);
    std::atomic<int> writer1_rc{-1};
    std::thread writer1([&] {
        writer1_rc.store(index.batch_insert(inserts.data(), tags, 1),
                         std::memory_order_release);
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!index.test_pause_after_add_entered() &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!index.test_pause_after_add_entered()) {
        index.test_release_pause_after_add();
        writer1.join();
        std::cerr << "watermark-gap writer 1 did not reach the barrier\n";
        return 2;
    }

    int failure = 0;
    if (!query_twin(0, 1, "registered-uncommitted")) failure = 3;

    // Writer 2 gets the later id, finishes, and retires. It must remain in the
    // active registry because writer 1 still blocks the watermark below it.
    const int writer2_rc =
        index.batch_insert(inserts.data() + dim, tags + 1, 1);
    if (writer2_rc != 0) {
        std::cerr << "watermark-gap writer 2 failed rc=" << writer2_rc
                  << "\n";
        failure = 4;
    } else if (!query_twin(1, 2, "retired-above-watermark")) {
        failure = 5;
    }

    index.test_release_pause_after_add();
    writer1.join();
    if (writer1_rc.load(std::memory_order_acquire) != 0) {
        std::cerr << "watermark-gap writer 1 failed rc="
                  << writer1_rc.load(std::memory_order_relaxed) << "\n";
        return 6;
    }
    if (failure != 0) return failure;

    // After the gap closes both rows are committed, and no fresh row remains.
    if (!query_twin(0, 0, "post-commit-first") ||
        !query_twin(1, 0, "post-commit-second"))
        return 7;
    return 0;
}

int run_runtime_enable_fresh_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 128;
    constexpr size_t k = 10;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = false;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.enable_two_stage_insert = true;
    cfg.batch_size = 1;
    cfg.slide_window_cap_batches = 8;
    cfg.region_filter_min_backlog = 3;
    cfg.arena_threads = 4;

    std::mt19937 rng(20260711);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        base_tags[i] = static_cast<uint32_t>(i);
        fill_random(base, i, dim, rng);
    }

    ANNchor<float> index(base_n + 16, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);
    index.set_enable_fresh_validation(true);

    std::vector<float> point(dim);
    fill_random(point, 0, dim, rng);
    const uint32_t tag = static_cast<uint32_t>(base_n);
    index.test_arm_pause_after_add(tag);
    std::atomic<int> writer_rc{-1};
    std::thread writer([&] {
        writer_rc.store(index.batch_insert(point.data(), &tag, 1),
                        std::memory_order_release);
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!index.test_pause_after_add_entered() &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!index.test_pause_after_add_entered()) {
        index.test_release_pause_after_add();
        writer.join();
        std::cerr << "runtime-enable writer did not reach the barrier\n";
        return 8;
    }

    std::vector<uint32_t> result(k, std::numeric_limits<uint32_t>::max());
    uint32_t* out = result.data();
    index.test_reset_fresh_val_exact_scores();
    index.batch_search(point.data(), k, 1, &out);
    const uint64_t scores = index.test_fresh_val_exact_scores();
    const bool saw_fresh = contains(result, tag);

    index.test_release_pause_after_add();
    writer.join();
    if (writer_rc.load(std::memory_order_acquire) != 0) {
        std::cerr << "runtime-enable writer failed rc="
                  << writer_rc.load(std::memory_order_relaxed) << "\n";
        return 9;
    }
    if (!saw_fresh || scores != 1) {
        std::cerr << "runtime-enable fresh merge failed: twin=" << saw_fresh
                  << " fresh_scores=" << scores << " expected=1\n";
        return 10;
    }
    return 0;
}

int run_filter_off_production_exact_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 128;
    constexpr size_t k = 10;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;
    cfg.enable_two_stage_insert = true;
    cfg.batch_size = 2;
    cfg.slide_window_cap_batches = 8;
    cfg.region_filter_min_backlog = 1;
    cfg.arena_threads = 4;

    std::mt19937 rng(20260712);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        base_tags[i] = static_cast<uint32_t>(i);
        fill_random(base, i, dim, rng);
    }

    ANNchor<float> index(base_n + 16, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);
    if (index.test_region_built_limit() != 0 ||
        index.test_region_count() != 0) {
        std::cerr << "filter-off build unexpectedly constructed regions\n";
        return 11;
    }

    std::vector<float> points(2 * dim);
    fill_random(points, 0, dim, rng);
    fill_random(points, 1, dim, rng);
    const uint32_t tags[2] = {static_cast<uint32_t>(base_n),
                              static_cast<uint32_t>(base_n + 1)};
    index.test_arm_pause_after_add(tags[0]);
    std::atomic<int> writer_rc{-1};
    std::thread writer([&] {
        writer_rc.store(index.batch_insert(points.data(), tags, 2),
                        std::memory_order_release);
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!index.test_pause_after_add_entered() &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!index.test_pause_after_add_entered()) {
        index.test_release_pause_after_add();
        writer.join();
        std::cerr << "filter-off writer did not reach the barrier\n";
        return 11;
    }

    std::vector<uint32_t> result(k, std::numeric_limits<uint32_t>::max());
    uint32_t* out = result.data();
    index.test_reset_fresh_val_exact_scores();
    index.batch_search(points.data(), k, 1, &out);
    const uint64_t scores = index.test_fresh_val_exact_scores();
    const bool saw_fresh = contains(result, tags[0]);

    index.test_release_pause_after_add();
    writer.join();
    if (writer_rc.load(std::memory_order_acquire) != 0) {
        std::cerr << "filter-off writer failed rc="
                  << writer_rc.load(std::memory_order_relaxed) << "\n";
        return 12;
    }
    if (index.test_region_built_limit() != 0 ||
        index.test_region_count() != 0) {
        std::cerr << "filter-off online insert unexpectedly maintained regions\n";
        return 13;
    }
    if (!saw_fresh || scores != 2) {
        std::cerr << "filter-off production exact merge failed: twin="
                  << saw_fresh << " fresh_scores=" << scores
                  << " expected=2\n";
        return 14;
    }
    return 0;
}

int run_overlapping_batch_atomicity_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 128;
    constexpr size_t k = 10;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;
    cfg.enable_two_stage_insert = true;
    cfg.batch_size = 2;
    cfg.slide_window_cap_batches = 8;
    cfg.region_filter_min_backlog = 1;
    cfg.arena_threads = 4;

    std::mt19937 rng(20260711);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        base_tags[i] = static_cast<uint32_t>(i);
        fill_random(base, i, dim, rng);
    }
    ANNchor<float> index(base_n + 32, dim, 4, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);

    std::vector<float> inserts(3 * dim);
    for (size_t i = 0; i < 3; ++i) fill_random(inserts, i, dim, rng);
    // Deliberately outside the dense label-cache range: visibility must come
    // from the batch-local atomic iid, never from tag->id cacheability.
    const uint32_t tags[3] = {1000000001u, 1000000002u, 1000000003u};

    auto query_twin = [&](size_t row, size_t expected_fresh_scores,
                          const char* phase) {
        std::vector<uint32_t> result(k,
                                     std::numeric_limits<uint32_t>::max());
        uint32_t* out = result.data();
        index.test_reset_fresh_val_exact_scores();
        index.batch_search(inserts.data() + row * dim, k, 1, &out);
        const uint64_t scores = index.test_fresh_val_exact_scores();
        if (!contains(result, tags[row]) || scores != expected_fresh_scores) {
            std::cerr << "batch-atomic " << phase << " failed: twin="
                      << contains(result, tags[row]) << " fresh_scores="
                      << scores << " expected=" << expected_fresh_scores
                      << "\n";
            return false;
        }
        return true;
    };

    // Row 0 is installed and ready while row 1 from the same registered batch
    // is paused. A later one-row batch may finish, but neither batch can move
    // c_R through the middle of A's contiguous block.
    index.test_watch_mark_ready(tags[0]);
    index.test_arm_pause_before_add(tags[1]);
    std::atomic<int> writer_a_rc{-1};
    std::thread writer_a([&] {
        writer_a_rc.store(index.batch_insert(inserts.data(), tags, 2),
                          std::memory_order_release);
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while ((!index.test_pause_before_add_entered() ||
            !index.test_mark_ready_seen()) &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!index.test_pause_before_add_entered() ||
        !index.test_mark_ready_seen()) {
        index.test_release_pause_before_add();
        writer_a.join();
        std::cerr << "batch-atomic barriers were not reached\n";
        return 20;
    }

    const int writer_b_rc =
        index.batch_insert(inserts.data() + 2 * dim, tags + 2, 1);
    if (writer_b_rc != 0) {
        index.test_release_pause_before_add();
        writer_a.join();
        std::cerr << "batch-atomic sibling writer failed rc=" << writer_b_rc
                  << "\n";
        return 21;
    }
    if (index.test_current_element_count() != base_n + 3 ||
        index.test_commit_view_limit() != base_n) {
        index.test_release_pause_before_add();
        writer_a.join();
        std::cerr << "batch-atomic registration/boundary invariant failed\n";
        return 22;
    }
    if (!query_twin(0, 3, "row-a0-stays-in-gap") ||
        !query_twin(1, 3, "row-a1-stays-in-gap") ||
        !query_twin(2, 3, "later-batch-stays-in-gap")) {
        index.test_release_pause_before_add();
        writer_a.join();
        return 23;
    }

    index.test_release_pause_before_add();
    writer_a.join();
    if (writer_a_rc.load(std::memory_order_acquire) != 0) {
        std::cerr << "batch-atomic writer A failed rc="
                  << writer_a_rc.load(std::memory_order_relaxed) << "\n";
        return 24;
    }
    if (index.test_commit_view_limit() != base_n + 3 ||
        !query_twin(1, 0, "post-commit"))
        return 25;
    return 0;
}

int run_parallel_stress_case() {
    constexpr size_t dim = 64;
    constexpr size_t base_n = 5000;
    constexpr size_t batch_n = 1024;
    constexpr size_t writers = 2;
    constexpr size_t batches_per_writer = 3;
    constexpr size_t readers = 2;
    constexpr size_t query_n = 16;
    constexpr size_t k = 10;
    constexpr size_t insert_total = writers * batches_per_writer * batch_n;
    constexpr size_t max_elements = base_n + insert_total + 100;

    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.enable_two_stage_insert = true;
    cfg.enable_insert_first = false;
    cfg.batch_size = batch_n;
    cfg.slide_window_cap_batches = 8;
    cfg.region_filter_min_backlog = 1;
    cfg.arena_threads = 4;  // real parallelism: pre-registration + insert loops

    std::mt19937 rng(20260706);
    std::vector<float> base(base_n * dim);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) {
        base_tags[i] = static_cast<uint32_t>(i);
        fill_random(base, i, dim, rng);
    }

    ANNchor<float> index(max_elements, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);

    std::vector<float> inserts(insert_total * dim);
    std::vector<uint32_t> insert_tags(insert_total);
    for (size_t i = 0; i < insert_total; ++i) {
        insert_tags[i] = static_cast<uint32_t>(base_n + i);
        fill_random(inserts, i, dim, rng);
    }

    // Queries = twins of scattered inserts (spread across writers) so coverage is observable mid-flight.
    std::vector<float> queries(query_n * dim);
    std::vector<uint32_t> twin_tags(query_n);
    for (size_t i = 0; i < query_n; ++i) {
        const size_t src = (i * insert_total) / query_n;
        twin_tags[i] = insert_tags[src];
        for (size_t d = 0; d < dim; ++d)
            queries[i * dim + d] = inserts[src * dim + d];
    }

    std::atomic<size_t> writers_done{0};
    std::atomic<size_t> readers_ready{0};
    std::atomic<size_t> readers_primed{0};
    std::atomic<size_t> reader_rounds{0};
    std::vector<std::thread> ws;
    for (size_t w = 0; w < writers; ++w) {
        ws.emplace_back([&, w] {
            while (readers_ready.load(std::memory_order_acquire) < readers)
                std::this_thread::yield();
            while (readers_primed.load(std::memory_order_acquire) < readers)
                std::this_thread::yield();
            for (size_t b = 0; b < batches_per_writer; ++b) {
                const size_t off = (w * batches_per_writer + b) * batch_n;
                index.batch_insert(inserts.data() + off * dim,
                                   insert_tags.data() + off, batch_n);
            }
            writers_done.fetch_add(1, std::memory_order_release);
        });
    }

    std::atomic<size_t> fresh_twins_seen{0};
    std::atomic<size_t> duplicate_rows{0};
    std::vector<std::thread> rs;
    for (size_t r = 0; r < readers; ++r) {
        rs.emplace_back([&] {
            readers_ready.fetch_add(1, std::memory_order_release);
            bool primed = false;
            while (writers_done.load(std::memory_order_acquire) < writers) {
                std::vector<uint32_t> results(
                    query_n * k, std::numeric_limits<uint32_t>::max());
                std::vector<uint32_t*> rows(query_n);
                for (size_t i = 0; i < query_n; ++i)
                    rows[i] = results.data() + i * k;
                index.batch_search(queries.data(), k, query_n, rows.data());
                for (size_t i = 0; i < query_n; ++i) {
                    // A tag must appear at most once per row: the commit search
                    // and the fresh merge cover disjoint boundary sides.
                    std::array<uint32_t, 16> seen{};
                    size_t sn = 0;
                    for (size_t j = 0; j < k; ++j) {
                        const uint32_t t = results[i * k + j];
                        if (t == std::numeric_limits<uint32_t>::max()) continue;
                        for (size_t s = 0; s < sn; ++s)
                            if (seen[s] == t)
                                duplicate_rows.fetch_add(
                                    1, std::memory_order_relaxed);
                        if (sn < seen.size()) seen[sn++] = t;
                        if (t == twin_tags[i])
                            fresh_twins_seen.fetch_add(
                                1, std::memory_order_relaxed);
                    }
                }
                reader_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!primed) {
                    primed = true;
                    readers_primed.fetch_add(1, std::memory_order_release);
                }
            }
        });
    }

    for (auto& t : ws) t.join();
    for (auto& t : rs) t.join();

    // Post-join oracle: every twin is a distance-0 duplicate, so it must be in the top-k.
    std::vector<uint32_t> results(query_n * k,
                                  std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t*> rows(query_n);
    for (size_t i = 0; i < query_n; ++i) rows[i] = results.data() + i * k;
    index.batch_search(queries.data(), k, query_n, rows.data());
    size_t recalled = 0;
    for (size_t i = 0; i < query_n; ++i)
        for (size_t j = 0; j < k; ++j)
            if (results[i * k + j] == twin_tags[i]) { ++recalled; break; }

    if (index.test_current_element_count() != base_n + insert_total ||
        index.test_commit_view_limit() != base_n + insert_total) {
        std::cerr << "snapshot parallel test: count/commit mismatch "
                  << index.test_current_element_count() << "/"
                  << index.test_commit_view_limit() << " expected="
                  << base_n + insert_total << "\n";
        return 2;
    }
    if (duplicate_rows.load() != 0) {
        std::cerr << "snapshot parallel test: " << duplicate_rows.load()
                  << " duplicate tags in concurrent result rows\n";
        return 3;
    }
    if (reader_rounds.load(std::memory_order_acquire) == 0 ||
        fresh_twins_seen.load(std::memory_order_acquire) == 0) {
        std::cerr << "snapshot parallel test did not exercise overlapping "
                     "fresh reads rounds="
                  << reader_rounds.load() << " fresh_twins_seen="
                  << fresh_twins_seen.load() << "\n";
        return 4;
    }
    std::cout << "m2 snapshot parallel test ok rounds="
              << reader_rounds.load() << " fresh_twins_seen="
              << fresh_twins_seen.load() << " self_recall=" << recalled << "/"
              << query_n << "\n";
    return 0;
}

int main() {
    if (const int rc = run_reservation_case()) return rc;
    if (const int rc = run_failstop_case()) return rc;
    if (const int rc = run_watermark_gap_case()) return rc;
    if (const int rc = run_runtime_enable_fresh_case()) return rc;
    if (const int rc = run_filter_off_production_exact_case()) return rc;
    if (const int rc = run_overlapping_batch_atomicity_case()) return rc;
    return run_parallel_stress_case();
}
