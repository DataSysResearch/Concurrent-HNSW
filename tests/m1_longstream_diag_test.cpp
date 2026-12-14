// Long-stream diagnostics: pin_at_exec_start and BatchSearchDiag on the arena and
// coop paths, quick-stats counters behind their flag, and the coop / H setters.
#include <ANNchor/annchor.hpp>

#include <algorithm>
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
constexpr size_t kK = 10;
constexpr size_t kQueries = 16;

template <typename Pred>
bool wait_for(Pred&& pred) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pred() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return pred();
}

struct Data {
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

ANNchorConfig base_config() {
    ANNchorConfig cfg;
    cfg.enable_coop = false;
    cfg.batch_size = kBatch;
    cfg.arena_threads = 2;
    return cfg;
}

struct Rows {
    std::vector<uint32_t> out;
    std::vector<uint32_t*> ptr;
    explicit Rows(size_t n) : out(n * kK), ptr(n) {
        for (size_t i = 0; i < n; ++i) ptr[i] = out.data() + i * kK;
    }
    bool row_has(size_t i, uint32_t tag) const {
        return std::find(out.begin() + i * kK, out.begin() + (i + 1) * kK,
                         tag) != out.begin() + (i + 1) * kK;
    }
};

// A read enters, a batch commits before it executes; the pin decides its view.
int run_exec_start_case(bool pin_at_exec_start) {
    Data d;
    ANNchorConfig cfg = base_config();
    cfg.pin_at_exec_start = pin_at_exec_start;
    ANNchor<float> index(kBase + 2 * kBatch, kDim, 2, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    std::vector<float> base = d.vectors(kBase);
    std::vector<uint32_t> base_tags = d.tags(kBase);
    index.build(base.data(), base_tags.data(), kBase);
    if (index.is_pin_at_exec_start() != pin_at_exec_start) return 1;

    std::vector<float> batch = d.vectors(2 * kBatch);
    std::vector<uint32_t> batch_tags = d.tags(2 * kBatch);
    // Query 0 is an inserted row: visible only to a view taken after its commit.
    std::vector<float> queries = d.vectors(kQueries);
    std::copy(batch.begin(), batch.begin() + kDim, queries.begin());
    Rows rows(kQueries);
    size_t served = 0;
    BatchSearchDiag diag{};
    int search_rc = -1;
    const size_t w0 = index.commit_view_limit();

    index.test_arm_pause_before_exec();
    std::thread reader([&] {
        search_rc = index.batch_search(queries.data(), kK, kQueries,
                                       rows.ptr.data(), &served, &diag);
    });
    if (!wait_for([&] { return index.test_pause_before_exec_entered(); })) {
        index.test_release_pause_before_exec();
        reader.join();
        return 2;
    }
    for (size_t b = 0; b < 2; ++b)
        if (index.batch_insert(batch.data() + b * kBatch * kDim,
                               batch_tags.data() + b * kBatch, kBatch) != 0)
            return 3;
    const size_t w1 = index.commit_view_limit();
    index.test_release_pause_before_exec();
    reader.join();
    if (search_rc != 0 || w1 != w0 + 2 * kBatch) return 4;

    const size_t want_view = pin_at_exec_start ? w1 : w0;
    const bool sees_row = rows.row_has(0, batch_tags[0]);
    if (served != want_view || diag.served_wm != served ||
        diag.entry_wm != w0 || diag.entry_to_exec_wm_advance != w1 - w0 ||
        diag.exec_start_wm_lag != (pin_at_exec_start ? 0 : w1 - w0) ||
        diag.pin_hold_ns == 0 || sees_row != pin_at_exec_start) {
        std::cerr << "exec-start case pin=" << pin_at_exec_start
                  << " served=" << served << " w0=" << w0 << " w1=" << w1
                  << " diag entry=" << diag.entry_wm
                  << " served=" << diag.served_wm
                  << " advance=" << diag.entry_to_exec_wm_advance
                  << " lag=" << diag.exec_start_wm_lag
                  << " hold_ns=" << diag.pin_hold_ns
                  << " sees_row=" << sees_row << "\n";
        return 5;
    }
    // Pinned before the batches: their prunes are replayed. After: nothing to replay.
    if (pin_at_exec_start ? diag.scanned_records != 0
                          : (diag.scanned_records == 0 ||
                             diag.replayed_edges == 0)) {
        std::cerr << "replay sums pin=" << pin_at_exec_start
                  << " scanned=" << diag.scanned_records
                  << " replayed=" << diag.replayed_edges << "\n";
        return 6;
    }
    // Batch sums need no flag; the lifetime totals do.
    if (index.replay_queries() != 0) return 7;
    std::cout << "exec-start pin=" << pin_at_exec_start << " served=" << served
              << " advance=" << diag.entry_to_exec_wm_advance
              << " replayed=" << diag.replayed_edges << "\n";
    return 0;
}

// The coop path reports its served view (it used to leave it at 0).
int run_coop_served_case() {
    Data d;
    ANNchorConfig cfg = base_config();
    cfg.enable_coop = true;
    ANNchor<float> index(kBase, kDim, 2, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    std::vector<float> base = d.vectors(kBase);
    std::vector<uint32_t> tags = d.tags(kBase);
    index.build(base.data(), tags.data(), kBase);
    std::vector<float> queries = d.vectors(kQueries);
    Rows rows(kQueries);
    size_t served = 0;
    BatchSearchDiag diag{};
    if (index.batch_search(queries.data(), kK, kQueries, rows.ptr.data(),
                           &served, &diag) != 0)
        return 1;
    if (served != kBase || diag.served_wm != kBase) {
        std::cerr << "coop served=" << served << " diag=" << diag.served_wm
                  << "\n";
        return 2;
    }
    return 0;
}

// Engaged coop batch: a paused writer engages coop; batch B commits while the
// read waits before execution, so the pin decides whether B is in its view.
int run_coop_exec_start_case(bool pin_at_exec_start) {
    Data d;
    ANNchorConfig cfg = base_config();
    cfg.enable_coop = true;
    cfg.coop_read_starve_frac = 1.0;
    cfg.pin_at_exec_start = pin_at_exec_start;
    ANNchor<float> index(kBase + 2 * kBatch, kDim, 2, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    std::vector<float> base = d.vectors(kBase);
    std::vector<uint32_t> base_tags = d.tags(kBase);
    index.build(base.data(), base_tags.data(), kBase);
    std::vector<float> a = d.vectors(kBatch), b = d.vectors(kBatch);
    std::vector<uint32_t> a_tags = d.tags(kBatch), b_tags = d.tags(kBatch);
    std::vector<float> queries = d.vectors(kQueries);
    std::copy(b.begin(), b.begin() + kDim, queries.begin());  // a row of B
    Rows rows(kQueries);
    size_t served = 0;
    BatchSearchDiag diag{};
    int search_rc = -1, insert_rc = 0;
    const size_t w0 = index.commit_view_limit();
    const uint64_t engaged0 =
        annchor::coop_batches_engaged.load(std::memory_order_relaxed);

    index.test_arm_pause_before_add(a_tags[kBatch / 2]);
    std::thread writer([&] {
        insert_rc |= index.batch_insert(a.data(), a_tags.data(), kBatch);
        insert_rc |= index.batch_insert(b.data(), b_tags.data(), kBatch);
    });
    if (!wait_for([&] { return index.test_pause_before_add_entered(); })) {
        index.test_release_pause_before_add();
        writer.join();
        return 1;
    }
    index.test_arm_pause_before_exec();
    std::thread reader([&] {
        search_rc = index.batch_search(queries.data(), kK, kQueries,
                                       rows.ptr.data(), &served, &diag);
    });
    const bool paused =
        wait_for([&] { return index.test_pause_before_exec_entered(); });
    index.test_release_pause_before_add();
    writer.join();  // A and B commit while the read waits
    const size_t w1 = index.commit_view_limit();
    index.test_release_pause_before_exec();
    reader.join();
    if (!paused || insert_rc != 0 || search_rc != 0 || w1 != w0 + 2 * kBatch)
        return 2;
    if (annchor::coop_batches_engaged.load(std::memory_order_relaxed) !=
        engaged0 + 1)
        return 3;
    const size_t want_view = pin_at_exec_start ? w1 : w0;
    const bool sees_row = rows.row_has(0, b_tags[0]);
    if (served != want_view || diag.served_wm != served ||
        diag.entry_wm != w0 || diag.entry_to_exec_wm_advance != w1 - w0 ||
        diag.exec_start_wm_lag != (pin_at_exec_start ? 0 : w1 - w0) ||
        sees_row != pin_at_exec_start) {
        std::cerr << "coop exec-start pin=" << pin_at_exec_start
                  << " served=" << served << " w0=" << w0 << " w1=" << w1
                  << " advance=" << diag.entry_to_exec_wm_advance
                  << " lag=" << diag.exec_start_wm_lag
                  << " sees_row=" << sees_row << "\n";
        return 4;
    }
    return 0;
}

// set_max_points_per_region caps regions built later (0 keeps H);
// set_coop_params moves the engage threshold (a one-row batch keeps one of two
// slots inserting).
int run_setters_case() {
    Data d;
    for (size_t cap : {size_t{0}, size_t{2}}) {
        ANNchorConfig cfg = base_config();
        cfg.enable_region_filter = true;
        cfg.max_points_per_region = 64;
        ANNchor<float> index(kBase, kDim, 2, 8, 64, METRIC_L2, cfg);
        index.set_max_points_per_region(cap);
        std::vector<float> v = d.vectors(kBase);
        std::vector<uint32_t> t = d.tags(kBase);
        index.build(v.data(), t.data(), kBase);
        const auto occ = index.test_region_anchor_occupancies();
        const size_t top = occ.empty() ? 0 : *std::max_element(occ.begin(), occ.end());
        if (occ.empty() || (cap == 2 ? top > 2 : top <= 2)) {
            std::cerr << "H setter cap=" << cap << " regions=" << occ.size()
                      << " max occupancy=" << top << "\n";
            return 1;
        }
    }

    ANNchorConfig cfg = base_config();
    cfg.enable_coop = true;
    cfg.coop_read_starve_frac = 1.0;
    cfg.batch_size = 1;
    ANNchor<float> index(kBase + 1, kDim, 2, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(32));
    std::vector<float> base = d.vectors(kBase), row = d.vectors(1),
                       queries = d.vectors(kQueries);
    std::vector<uint32_t> base_tags = d.tags(kBase), row_tag = d.tags(1);
    index.build(base.data(), base_tags.data(), kBase);
    index.test_arm_pause_before_add(row_tag[0]);
    std::thread writer([&] { index.batch_insert(row.data(), row_tag.data(), 1); });
    int rc = 0;
    if (!wait_for([&] { return index.test_pause_before_add_entered(); })) rc = 2;
    const uint64_t e0 = annchor::coop_batches_engaged.load();
    Rows rows(kQueries);
    if (rc == 0) {
        index.set_coop_params(0, 0, 1.0, 0.0);  // engage needs 2 of 2 slots
        if (index.batch_search(queries.data(), kK, kQueries, rows.ptr.data()) != 0 ||
            annchor::coop_batches_engaged.load() != e0)
            rc = 3;
    }
    std::thread reader;
    if (rc == 0) {
        index.set_coop_params(0, 0, 0.5, 0.0);  // 1 of 2 suffices
        reader = std::thread([&] {
            index.batch_search(queries.data(), kK, kQueries, rows.ptr.data());
        });
        if (!wait_for([&] { return annchor::coop_batches_engaged.load() == e0 + 1; }))
            rc = 4;
    }
    index.test_release_pause_before_add();
    writer.join();
    if (reader.joinable()) reader.join();
    return rc;
}

// Counters off: quick-stats totals stay 0 although the census sees records.
int run_counters_case(bool counters) {
    Data d;
    ANNchorConfig cfg = base_config();
    cfg.enable_undo_log_counters = counters;
    ANNchor<float> index(kBase + 4 * kBatch, kDim, 2, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(64));
    std::vector<float> base = d.vectors(kBase);
    std::vector<uint32_t> base_tags = d.tags(kBase);
    index.build(base.data(), base_tags.data(), kBase);
    auto held = index.pin_read_view();
    for (size_t b = 0; b < 4; ++b) {
        std::vector<float> v = d.vectors(kBatch);
        std::vector<uint32_t> t = d.tags(kBatch);
        if (index.batch_insert(v.data(), t.data(), kBatch) != 0) return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto census = index.undo_log_stats();
    const auto q = index.undo_log_quick_stats();
    if (census.records == 0 || q.active_pins != 1 ||
        q.commit_wm != kBase + 4 * kBatch || q.gc_horizon != long(kBase) ||
        q.fixed_bytes != census.fixed_bytes)
        return 2;
    if (!counters) {
        if (q.appended_records || q.retired_records || q.freed_records ||
            q.live_records || q.capacity_bytes || q.oldest_pin_age_ms != 0.0)
            return 3;
    } else if (q.live_records != census.live ||
               q.retained_records != census.records ||
               q.capacity_bytes !=
                   census.layer_header_bytes + census.record_buf_bytes ||
               q.oldest_pin_age_ms < 5.0) {
        std::cerr << "counters: live " << q.live_records << "/" << census.live
                  << " retained " << q.retained_records << "/"
                  << census.records << " cap " << q.capacity_bytes << "/"
                  << census.layer_header_bytes + census.record_buf_bytes
                  << " age_ms " << q.oldest_pin_age_ms << "\n";
        return 4;
    }
    size_t hist = 0, cold = 0;
    for (size_t c : census.hist_total) hist += c;
    for (size_t c : census.cold_nodes) cold += c;
    // Every inserted node is counted once; pruned nodes are all <=100k rows old.
    if (hist != kBase + 4 * kBatch || cold != hist ||
        census.cold_nodes[1] + census.cold_nodes[0] != hist ||
        census.cold_nodes[1] == 0)
        return 5;
    return 0;
}

// Writers and coop-served reads with pin_at_exec_start (engagement is timing-dependent).
int run_coop_stress_case() {
    Data d;
    ANNchorConfig cfg = base_config();
    cfg.enable_coop = true;
    cfg.coop_k = 1;
    cfg.coop_read_starve_frac = 1.0;
    cfg.pin_at_exec_start = true;
    cfg.enable_undo_log_counters = true;
    cfg.enable_query_replay_stats = true;
    constexpr size_t kBatches = 16;
    ANNchor<float> index(kBase + kBatches * kBatch, kDim, 2, 8, 64, METRIC_L2,
                         cfg);
    index.set_query_params(QParams(32));
    std::vector<float> base = d.vectors(kBase);
    std::vector<uint32_t> base_tags = d.tags(kBase);
    index.build(base.data(), base_tags.data(), kBase);
    std::vector<float> stream = d.vectors(kBatches * kBatch);
    std::vector<uint32_t> stream_tags = d.tags(kBatches * kBatch);
    std::vector<float> queries = d.vectors(kQueries);
    const uint64_t engaged0 =
        annchor::coop_batches_engaged.load(std::memory_order_relaxed);
    std::atomic<bool> done{false};
    std::atomic<int> failures{0};
    std::thread writer([&] {
        for (size_t b = 0; b < kBatches; ++b)
            if (index.batch_insert(stream.data() + b * kBatch * kDim,
                                   stream_tags.data() + b * kBatch, kBatch) != 0)
                failures.fetch_add(1);
        done.store(true, std::memory_order_release);
    });
    size_t reads = 0;
    while (!done.load(std::memory_order_acquire) || reads < 4) {
        Rows rows(kQueries);
        size_t served = 0;
        BatchSearchDiag diag{};
        if (index.batch_search(queries.data(), kK, kQueries, rows.ptr.data(),
                               &served, &diag) != 0 ||
            diag.exec_start_wm_lag != 0 || diag.served_wm != served ||
            served < kBase || served > index.commit_view_limit())
            failures.fetch_add(1);
        (void)index.undo_log_quick_stats();  // sampled mid-run (TSan target)
        ++reads;
    }
    writer.join();
    const auto q = index.undo_log_quick_stats();
    const auto census = index.undo_log_stats();
    if (failures.load() != 0 || q.live_records != census.live ||
        q.retained_records != census.records) {
        std::cerr << "coop stress failures=" << failures.load() << "\n";
        return 1;
    }
    std::cout << "coop stress reads=" << reads << " engaged="
              << annchor::coop_batches_engaged.load(std::memory_order_relaxed) -
                     engaged0
              << " replay_queries=" << index.replay_queries() << "\n";
    return 0;
}

}  // namespace

int main() {
    if (int rc = run_exec_start_case(false)) return 10 + rc;
    if (int rc = run_exec_start_case(true)) return 20 + rc;
    if (int rc = run_coop_served_case()) return 30 + rc;
    if (int rc = run_coop_exec_start_case(false)) return 70 + rc;
    if (int rc = run_coop_exec_start_case(true)) return 80 + rc;
    if (int rc = run_counters_case(false)) return 40 + rc;
    if (int rc = run_counters_case(true)) return 50 + rc;
    if (int rc = run_coop_stress_case()) return 60 + rc;
    if (int rc = run_setters_case()) return 90 + rc;
    std::cout << "m1 longstream diag test ok\n";
    return 0;
}
