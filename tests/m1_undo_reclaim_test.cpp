#include <ANNchor/annchor.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <random>
#include <thread>
#include <vector>

// Reclaim must be invisible to readers: a view held across a long insert
// stream returns the same results with physical reclamation on or off, and
// once the view is released the retired records are actually freed.
namespace {

constexpr size_t kDim = 16;
constexpr size_t kBase = 2000;
constexpr size_t kStream = 6000;
constexpr size_t kTail = 1000;  // streamed after release
constexpr size_t kBatch = 50;
constexpr size_t kQueries = 32;
constexpr size_t kK = 10;

struct Outcome {
    std::vector<uint32_t> held;  // results at the held view
    annchor::UndoLogManager::Stats during, after;
    annchor::UndoLogQuickStats q_during, q_after;
    HeldViewSearchStats held_stats{};
    int rc{0};
};

// Running totals agree with the latched census while writers are quiescent.
int check_invariants(const annchor::UndoLogManager::Stats& s,
                     const annchor::UndoLogQuickStats& q, size_t nodes) {
    if (s.live != q.live_records) return 101;
    if (s.records != q.retained_records) return 102;
    if (s.records * sizeof(annchor::PruneRecord) != q.record_bytes) return 103;
    if (s.layer_header_bytes + s.record_buf_bytes != q.capacity_bytes) return 104;
    if (s.fixed_bytes != q.fixed_bytes) return 105;
    size_t l0 = 0, up = 0, tot = 0, cold = 0, cold_live = 0;
    for (size_t b = 0; b < annchor::UndoLogManager::Stats::kHistBuckets; ++b) {
        l0 += s.hist_l0[b];
        up += s.hist_upper[b];
        tot += s.hist_total[b];
    }
    for (size_t b = 0; b < annchor::UndoLogManager::Stats::kColdBuckets; ++b) {
        cold += s.cold_nodes[b];
        cold_live += s.cold_live_records[b];
    }
    if (l0 != nodes || up != nodes || tot != nodes || cold != nodes ||
        cold_live != s.live)
        return 106;
    return 0;
}

Outcome run(bool reclaim, const std::vector<float>& data,
            const std::vector<float>& queries) {
    Outcome out;
    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = false;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;
    cfg.arena_threads = 1;  // deterministic graph and logs
    cfg.enable_undo_reclaim = reclaim;
    cfg.enable_undo_log_counters = true;
    ANNchor<float> index(kBase + kStream + kTail, kDim, 1, 8, 40, METRIC_L2,
                         cfg);
    index.set_query_params(QParams(64));

    std::vector<uint32_t> tags(kBase + kStream + kTail);
    for (size_t i = 0; i < tags.size(); ++i) tags[i] = static_cast<uint32_t>(i);
    index.build(data.data(), tags.data(), kBase);

    out.held.assign(kQueries * kK, 0);
    std::vector<uint32_t*> rows(kQueries);
    for (size_t q = 0; q < kQueries; ++q) rows[q] = out.held.data() + q * kK;
    size_t served = 0;
    int search_rc = -1;

    index.test_arm_pause_after_query_setup();
    std::thread reader([&] {
        search_rc = index.batch_search(queries.data(), kK, kQueries,
                                       rows.data(), &served);
    });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!index.test_pause_after_query_setup_entered() &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!index.test_pause_after_query_setup_entered()) {
        index.test_release_pause_after_query_setup();
        reader.join();
        out.rc = 2;
        return out;
    }

    auto explicit_pin = index.pin_read_view();
    for (size_t b = kBase; b < kBase + kStream; b += kBatch)
        if (index.batch_insert(data.data() + b * kDim, tags.data() + b,
                               kBatch) != 0) {
            out.rc = 3;
            break;
        }
    out.during = index.undo_log_stats();
    out.q_during = index.undo_log_quick_stats();
    if (int inv = check_invariants(out.during, out.q_during, kBase + kStream))
        out.rc = inv;
    if (index.gc_horizon() != static_cast<long>(kBase)) out.rc = 4;
    if (out.q_during.active_pins != 2 || out.q_during.oldest_pin_age_ms <= 0.0)
        out.rc = 11;

    // The same view, searched through an explicit pin, replays the stream's prunes.
    std::vector<uint32_t> pinned(kQueries * kK, 0);
    std::vector<uint32_t*> pinned_rows(kQueries);
    for (size_t q = 0; q < kQueries; ++q) pinned_rows[q] = pinned.data() + q * kK;
    if (index.search_held_view(explicit_pin, queries.data(), kK, kQueries,
                               pinned_rows.data(), &out.held_stats) != 0)
        out.rc = 7;
    for (uint32_t id : pinned)
        if (id >= kBase) out.rc = 8;
    if (out.held_stats.view_wm != kBase || out.held_stats.scanned_records == 0 ||
        out.held_stats.replayed_edges == 0)
        out.rc = 9;
    { auto release = std::move(explicit_pin); }

    index.test_release_pause_after_query_setup();
    reader.join();
    if (search_rc != 0 || served != kBase) out.rc = 5;
    if (pinned != out.held) out.rc = 10;

    // Release advanced the horizon; the tail's commits sweep every node.
    for (size_t b = kBase + kStream; b < kBase + kStream + kTail; b += kBatch)
        if (index.batch_insert(data.data() + b * kDim, tags.data() + b,
                               kBatch) != 0) {
            out.rc = 6;
            break;
        }
    out.after = index.undo_log_stats();
    out.q_after = index.undo_log_quick_stats();
    if (int inv = check_invariants(out.after, out.q_after,
                                   kBase + kStream + kTail))
        out.rc = inv;
    return out;
}

// Concurrent writers, looping readers, a held view and a stats monitor all
// run against reclamation (the TSan target).  Returns 0 on success.
int concurrent_phase(const std::vector<float>& data,
                     const std::vector<float>& queries) {
    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_fresh_validation = false;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;
    cfg.arena_threads = 4;
    cfg.enable_undo_reclaim = true;
    cfg.enable_undo_log_counters = true;
    cfg.pin_at_exec_start = true;
    const size_t n = kBase + kStream + kTail;
    ANNchor<float> index(n, kDim, 4, 8, 40, METRIC_L2, cfg);
    index.set_query_params(QParams(32));
    std::vector<uint32_t> tags(n);
    for (size_t i = 0; i < n; ++i) tags[i] = static_cast<uint32_t>(i);
    index.build(data.data(), tags.data(), kBase);

    std::atomic<bool> stop{false};
    std::atomic<int> failures{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < 2; ++r)
        readers.emplace_back([&, r] {
            std::vector<uint32_t> res(kK);
            uint32_t* row = res.data();
            size_t q = static_cast<size_t>(r);
            while (!stop.load(std::memory_order_acquire)) {
                size_t served = 0;
                BatchSearchDiag diag{};
                if (index.batch_search(queries.data() + (q % kQueries) * kDim,
                                       kK, 1, &row, &served, &diag) != 0 ||
                    diag.exec_start_wm_lag != 0 || diag.served_wm != served)
                    failures.fetch_add(1);
                q += 2;
            }
        });
    std::thread monitor([&] {
        while (!stop.load(std::memory_order_acquire)) {
            const auto st = index.undo_log_stats();
            (void)index.undo_log_quick_stats();  // sampled mid-run (TSan target)
            if (st.live > st.records || st.needed > st.live)
                failures.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });

    long held_horizon = -1;
    {
        // Hold a view across the middle third of the stream.
        std::unique_ptr<annchor::CommitViewPin> held;
        const size_t pin_at = kBase + kStream / 3;
        const size_t release_at = kBase + 2 * kStream / 3;
        for (size_t b = kBase; b < n; b += kBatch) {
            if (b == pin_at)
                held = std::make_unique<annchor::CommitViewPin>(
                    index.pin_read_view());
            if (b == release_at) {
                held_horizon = index.gc_horizon();
                held.reset();
            }
            if (index.batch_insert(data.data() + b * kDim, tags.data() + b,
                                   kBatch) != 0)
                failures.fetch_add(1);
        }
    }
    stop.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();
    monitor.join();
    const auto st = index.undo_log_stats();
    const auto qst = index.undo_log_quick_stats();
    const int inv = check_invariants(st, qst, n);
    if (failures.load() != 0 || inv != 0 || qst.sweep_passes == 0 ||
        held_horizon > static_cast<long>(kBase + kStream / 3)) {
        std::cerr << "concurrent phase failed: failures=" << failures.load()
                  << " invariants=" << inv << " held_horizon=" << held_horizon
                  << "\n";
        return 1;
    }
    std::cout << "concurrent phase ok held_horizon=" << held_horizon
              << " final records=" << st.records << " live=" << st.live
              << " needed=" << st.needed << " sweep_passes=" << qst.sweep_passes
              << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool concurrent_only = argc > 1 && std::string(argv[1]) == "--concurrent";
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> data((kBase + kStream + kTail) * kDim);
    for (float& x : data) x = g(rng);
    std::vector<float> queries(kQueries * kDim);
    // Queries near streamed rows, where prunes concentrate.
    for (size_t q = 0; q < kQueries; ++q)
        for (size_t d = 0; d < kDim; ++d)
            queries[q * kDim + d] =
                data[(kBase + q * 97) * kDim + d] + 0.05f * g(rng);

    if (concurrent_only) return concurrent_phase(data, queries) ? 30 : 0;
    const Outcome off = run(false, data, queries);
    const Outcome on = run(true, data, queries);
    if (off.rc || on.rc) {
        std::cerr << "run failed off=" << off.rc << " on=" << on.rc << "\n";
        return 10 + (off.rc ? off.rc : on.rc);
    }
    if (off.held != on.held) {
        std::cerr << "held-view results differ with reclamation on\n";
        return 20;
    }
    // While held, every record a view at the horizon may replay is retained.
    if (on.during.needed != off.during.needed || on.during.needed == 0) {
        std::cerr << "needed records differ while held: off="
                  << off.during.needed << " on=" << on.during.needed << "\n";
        return 21;
    }
    if (on.during.records > off.during.records) {
        std::cerr << "reclamation stored more records than retirement\n";
        return 22;
    }
    // After release, reclamation frees what retirement only skips.
    if (on.after.live > on.after.records || on.after.records * 4 > off.after.records ||
        on.after.record_bytes * 2 > off.after.record_bytes) {
        std::cerr << "release did not free retired records: off="
                  << off.after.records << "/" << off.after.record_bytes
                  << "B on=" << on.after.records << "/"
                  << on.after.record_bytes << "B\n";
        return 23;
    }
    std::cout << "m1 undo reclaim test ok held_needed=" << on.during.needed
              << " records off/on=" << off.during.records << "/"
              << on.during.records << " record_bytes off/on="
              << off.during.record_bytes << "/" << on.during.record_bytes
              << " after records off/on=" << off.after.records << "/"
              << on.after.records << " bytes off/on=" << off.after.record_bytes
              << "/" << on.after.record_bytes << "\n";
    return concurrent_phase(data, queries) ? 30 : 0;
}
