#pragma once

// Concurrent HNSW with snapshot reads, fresh validation, and read-priority
// scheduling.

#include <sched.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "slide_window.hpp"
#include "types.hpp"

// Online tuning. 0-sentinel knobs resolve against dim/num_threads at
// construction; enable_* are initial state (runtime toggle via set_enable_*).
struct ANNchorConfig {
    bool enable_snapshot = true;
    // Off (snapshot on): Lock-free + Exact ablation; reads walk the live graph
    // unlatched, the view gates admission only, no prune log.
    bool enable_committed_traversal = true;
    bool enable_fresh_validation = true;
    bool enable_region_filter = true;
    size_t max_points_per_region =
        8;  // per-region anchor cap (smaller -> more regions, lower scored%)
    size_t overlaps_per_point =
        0;  // # regions each point overlaps; 0 => dim-based
    size_t region_filter_min_backlog =
        2000;  // filter engage gate on region-carrying backlog; below it brute is trivially cheap
    double fn_budget_frac =
        0.0;  // FN budget of the adaptive cut; <= 0 keeps the fixed phi cut
    double provisional_neighbor_frac =
        0.5;  // phi: nearest landing-neighbor fraction a provisional row takes, (0, 1]
    size_t slide_window_cap_batches =
        16;                    // window capacity = first-batch size x this
    size_t arena_threads = 0;  // shared arena thread count; 0 => num_threads
    size_t batch_size = 0;  // fixed batch size (read/insert); must be >0 when fresh validation is on
    // cooperative read-priority scheduling (coop). L2-only; ON by default.
    bool enable_coop =
        true;  // master switch: writers serve late reads at search checkpoints
    size_t coop_k = 256;  // writer progress quantum: loads between donations (read-p99 vs insert-tput)
    size_t coop_queue_cap =
        256;  // bounded late-read queue cap; full => the read runs inline
    double coop_engage_frac =
        0.5;  // engage coop when >= frac*arena mid-insert (concurrency bimodal, 0.5 = valley)
    double coop_read_starve_frac =
        0.125;  // AND reads-in-service < frac*arena: reads starved behind writes
    // two-stage insert: stage 1 runs the upper-layer descent inline at registration
    // (provisional row for the filter); stage 2 addPoint reuses the landing (~free).
    bool enable_two_stage_insert = true;
    // insert-first (asymmetric batch-FIFO): a search batch waits (<= tau ms) for
    // earlier insert batches to retire; inserts never wait for reads.
    bool enable_insert_first = false;
    double insert_first_tau_ms = 50.0;
    // Free prune records below the GC horizon; off retires them logically only.
    bool enable_undo_reclaim = false;
    // Pin a read batch's view when it starts executing (arena entry or first
    // served read) rather than at batch entry.
    bool pin_at_exec_start = false;
    // Prune-log totals, sweep passes and pin ages for undo_log_quick_stats();
    // set before inserts start (off: those fields read 0).
    bool enable_undo_log_counters = false;
    // Diagnostic sink (gated, zero cost off): dir for id-correlated logs
    // query.bin + insert.bin, joined offline. Empty = off.
    std::string fresh_validation_probe_dir;
    // stderr diagnostics, off by default. Timing prints one FVTIMING line per period queries.
    bool fresh_validation_timing = false;
    size_t fresh_validation_timing_period = 20000;  // 0 => 20000
    bool debug_rows = false;    // gap row split (resolved/provisional/missing) + audit samples
    bool debug_slices = false;  // audited queries check window slices against committed copies
    uint32_t audit_every = 0;   // FN-audit sampling period; 0 => adaptive (16, then 64)
    // Count prune-log replay per query into replay_queries()/replay_edges().
    bool enable_query_replay_stats = false;
};

// Feature tags for host adapters compiled against several ANNchor trees.
#define ANNCHOR_HAS_TWO_STAGE_INSERT 1
#define ANNCHOR_HAS_INSERT_FIRST 1
// Undo-recovery toggle + undo-log memory accessors.
#define ANNCHOR_HAS_UNDO_RECOVERY_TOGGLE 1
// batch_search reports its served commit watermark.
#define ANNCHOR_HAS_SERVED_WM 1
// Prune-log reclamation toggle, held read views, latched prune-log stats.
#define ANNCHOR_HAS_UNDO_RECLAIM 1
// enable_committed_traversal + set_enable_committed_traversal.
#define ANNCHOR_HAS_COMMITTED_TRAVERSAL_TOGGLE 1
// provisional_neighbor_frac, diagnostics as config fields (no env reads), and
// set_region_filter_min_backlog / set_fn_budget_frac / set_provisional_neighbor_frac.
#define ANNCHOR_HAS_M2_TUNING_SETTERS 1
// enable_query_replay_stats + replay_queries / replay_edges.
#define ANNCHOR_HAS_REPLAY_STATS 1
// Long-stream diagnostics: pin_at_exec_start, enable_undo_log_counters, BatchSearchDiag,
// search_held_view, undo_log_quick_stats, census histograms, set_coop_params, set_max_points_per_region.
#define ANNCHOR_HAS_LONGSTREAM_DIAG 1

// Committed-only searches at a held view (see search_held_view).
struct HeldViewSearchStats {
    size_t view_wm{0};
    size_t num_queries{0};
    uint64_t scanned_records{0};
    uint64_t replayed_edges{0};
    double replay_us{0.0};
    double search_us{0.0};
};

// One search batch, filled only when batch_search is given a pointer.
struct BatchSearchDiag {
    size_t entry_wm{0};                  // commit limit at batch entry
    size_t served_wm{0};                 // view searched (0 = snapshot off)
    size_t entry_to_exec_wm_advance{0};  // commits between entry and execution start
    size_t exec_start_wm_lag{0};         // served view behind the limit at execution start
    uint64_t pin_hold_ns{0};
    uint64_t scanned_records{0};
    uint64_t replayed_edges{0};
    uint64_t replay_ns{0};
};

template <typename T, typename TagT = uint32_t, typename LabelT = uint32_t>
class ANNchor {
   private:
    static size_t checked_max_elements(size_t max_elements) {
        if (max_elements >
            static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::invalid_argument(
                "max_elements exceeds the uint32 region-id domain");
        }
        return max_elements;
    }

   public:
    ANNchor(size_t max_elements, size_t dim, size_t num_threads, size_t M,
            size_t ef_construction, MetricType metric = METRIC_L2,
            ANNchorConfig cfg = {})
        : num_threads_(num_threads),
          dim_(dim),
          M_(M),
          ef_c_(ef_construction),
          ef_s_(0),
          max_elements_(checked_max_elements(max_elements)),
          metric_(metric),
          cfg_(cfg),
          index_(nullptr),
          label_to_id_cache_(max_elements_),
          arena_(cfg.arena_threads ? cfg.arena_threads : num_threads) {
        // Online adapters provide a fixed batch size; fresh-validation window
        // setup requires that contract to be explicit.
        if (cfg_.enable_fresh_validation && cfg_.batch_size == 0) {
            throw std::invalid_argument(
                "ANNchorConfig::batch_size must be > 0 when fresh_validation "
                "is enabled");
        }
        if (cfg_.max_points_per_region == 0) {
            throw std::invalid_argument(
                "ANNchorConfig::max_points_per_region must be > 0");
        }
        provisional_neighbor_frac_ =
            checked_provisional_neighbor_frac(cfg_.provisional_neighbor_frac);
        fn_budget_frac_ = normalized_fn_budget(cfg_.fn_budget_frac);
        fn_budget_enabled_ = fn_budget_frac_ > 0.0;
        region_filter_gate_ = cfg_.region_filter_min_backlog;
        // fresh validation + coop compose (a served read runs the same search + merge).
        fresh_validation_probe_dir_ =
            cfg_.fresh_validation_probe_dir;  // diagnostic sink (gated)
        if (!fresh_validation_probe_dir_.empty()) open_probe_logs();
        if (metric_ == METRIC_IP || metric_ == METRIC_COSINE) {
            space_.reset(new annchor::InnerProductSpace(dim));
        } else {
            space_.reset(new annchor::L2Space(dim));
        }
        index_ = new annchor::HierarchicalNSW<T>(space_.get(), max_elements, M,
                                                 ef_construction, 100, false,
                                                 num_threads_);
        // M2 consumes only the already-paid HNSW expansion path and adds no
        // graph-hop read on the query path.
        reset_label_cache();
        // Lock-free region storage: fixed-size node_regions_; the packed anchor
        // slot doubles as the publish flag (kNoRegion = unpublished).
        node_regions_.assign(max_elements, RegionSet{});
        node_anchor_ = std::vector<std::atomic<uint32_t>>(max_elements);
        for (auto& a : node_anchor_) a.store(kNoRegion, std::memory_order_relaxed);
        // Each point opens at most one anchor region.
        region_sizes_ = std::vector<std::atomic<size_t>>(max_elements);
        region_count_.store(0, std::memory_order_relaxed);
        // Before the snapshot toggle, so an off setting never builds the prune log.
        set_enable_committed_traversal(cfg.enable_committed_traversal);
        set_enable_snapshot(cfg.enable_snapshot);
        set_enable_fresh_validation(cfg.enable_fresh_validation);
        set_enable_region_filter(cfg.enable_region_filter);
        set_enable_two_stage_insert(cfg.enable_two_stage_insert);
        set_enable_insert_first(cfg.enable_insert_first);
        set_insert_first_tau_ms(cfg.insert_first_tau_ms);
        set_enable_undo_reclaim(cfg.enable_undo_reclaim);
        set_enable_query_replay_stats(cfg.enable_query_replay_stats);
        set_pin_at_exec_start(cfg.pin_at_exec_start);
        set_enable_undo_log_counters(cfg.enable_undo_log_counters);
        coopInit();  // arm coop scheduling (L2-only)
    }

    ~ANNchor() {
        if (coop_registered_) {
            uint64_t d = annchor::coop_drops.load(std::memory_order_relaxed);
            if (d)
                std::fprintf(
                    stderr,
                    "[ANNchor coop] WARNING: %llu served read(s) failed "
                    "and returned sentinels\n",
                    (unsigned long long)d);
            // Gate decision tally: where coop engaged this run.
            uint64_t e =
                annchor::coop_batches_engaged.load(std::memory_order_relaxed);
            uint64_t t = annchor::coop_batches_transparent.load(
                std::memory_order_relaxed);
            if (e + t)
                std::fprintf(stderr,
                             "[ANNchor coop] gate: %llu engaged / %llu "
                             "transparent batches (%.1f%% engaged)\n",
                             (unsigned long long)e, (unsigned long long)t,
                             100.0 * (double)e / (double)(e + t));
        }
        // Insert-first tally (printed only when the feature is on).
        if (insert_first_enabled_.load(std::memory_order_relaxed))
            std::fprintf(
                stderr,
                "[ANNchor insert-first] gated_batches=%llu "
                "waited_ms_total=%.3f "
                "timeouts=%llu\n",
                (unsigned long long)insert_first_gated_batches_.load(
                    std::memory_order_relaxed),
                insert_first_waited_ns_total_.load(std::memory_order_relaxed) /
                    1e6,
                (unsigned long long)insert_first_timeouts_.load(
                    std::memory_order_relaxed));

        probe_query_log_.close();  // no-op when the probe is off
        probe_insert_log_.close();
        delete index_;
    }

    void build(const T* data, const TagT* tags, size_t num_points) {
        ensure_service_healthy();
        LabelReservationGuard label_reservation(
            index_, reserve_new_labels(tags, num_points));
        if (is_region_filter_enabled()) {
            reset_graph_regions();
        } else {
            // Exact-only baseline: no region assignment is consumed. A later
            // quiescent false -> true toggle resets and rebuilds the substrate.
            region_built_limit_.store(0, std::memory_order_relaxed);
            region_count_.store(0, std::memory_order_release);
        }
        reset_label_cache();
        // Bulk load: build graph, then assign regions over the commit prefix.
        // Must not register as an online batch nor size the window from base data.
        (void)batch_insert_impl(data, tags, num_points,
                                /*online_inflight=*/false);
        if (is_fresh_validation_enabled() && is_snapshot_enabled() &&
            is_region_filter_enabled()) {
            try {
                prebuild_graph_regions(num_points);
            } catch (...) {
                // The graph is committed, so report a failed substrate build.
                service_failed_.store(true, std::memory_order_release);
                insert_first_cv_.notify_all();
                throw;
            }
        }
    }

    int insert(const T* data, const TagT tag) {
        ensure_service_healthy();
        LabelReservationGuard label_reservation(
            index_, reserve_new_labels(&tag, 1));
        const int rc = batch_insert_impl(data, &tag, 1,
                                         /*online_inflight=*/true);
        ensure_service_healthy();
        return rc;
    }

    int batch_insert(const T* batch_data, const TagT* batch_tags,
                     size_t num_points) {
        ensure_service_healthy();
        LabelReservationGuard label_reservation(
            index_, reserve_new_labels(batch_tags, num_points));
        const int rc = batch_insert_impl(batch_data, batch_tags, num_points,
                                         /*online_inflight=*/true);
        ensure_service_healthy();
        return rc;
    }

   private:
    void ensure_service_healthy() const {
        if (service_failed_.load(std::memory_order_acquire))
            throw std::runtime_error(
                "ANNchor index is fail-stopped after a partial insert failure");
    }

    std::vector<annchor::labeltype> reserve_new_labels(
        const TagT* tags, size_t count) {
        if (count == 0) return {};
        if (!tags) throw std::invalid_argument("null ANNchor label batch");
        std::vector<annchor::labeltype> labels(count);
        for (size_t i = 0; i < count; ++i)
            labels[i] = static_cast<annchor::labeltype>(tags[i]);
        auto sorted = labels;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument(
                "duplicate labels inside one ANNchor insert batch");
        index_->reserveNewLabels(labels);
        return labels;
    }

    struct LabelReservationGuard {
        annchor::HierarchicalNSW<T>* index{nullptr};
        std::vector<annchor::labeltype> labels;
        LabelReservationGuard(annchor::HierarchicalNSW<T>* owner,
                              std::vector<annchor::labeltype> reserved)
            : index(owner), labels(std::move(reserved)) {}
        LabelReservationGuard(const LabelReservationGuard&) = delete;
        LabelReservationGuard& operator=(const LabelReservationGuard&) = delete;
        ~LabelReservationGuard() noexcept {
            if (index && !labels.empty()) index->cancelReservedLabels(labels);
        }
    };

    int batch_insert_impl(const T* batch_data, const TagT* batch_tags,
                          size_t num_points, bool online_inflight) {
        if (num_points == 0) return 0;
        const bool snapshot_enabled = index_->isSnapshotEnabled();
        const bool fresh_validation_enabled =
            snapshot_enabled &&
            fresh_validation_enabled_.load(std::memory_order_acquire);
        const bool run_fresh_validation_insert_path =
            online_inflight && fresh_validation_enabled;
        const bool run_region_filter_insert_path =
            run_fresh_validation_insert_path &&
            region_filter_enabled_.load(std::memory_order_acquire);
        const bool build_filter_provisional_rows =
            run_region_filter_insert_path;
        // Freeze the region-evidence boundary once per batch: nodes this batch
        // allocates stay ineligible even if a sibling finishes them first.
        const size_t commit_limit = index_->getCommitViewLimit();
        struct ActiveBatchGuard {
            ANNchor* owner;
            size_t id{0};
            annchor::tableint version_begin{kUnassignedInternalId};
            size_t version_end{0};
            std::atomic<annchor::tableint>* ids{
                nullptr};  // pre-sized per-row publication buffer
            size_t ids_count{0};
            bool completed{false};
            ~ActiveBatchGuard() noexcept {
                if (!owner || id == 0) return;
                try {
                    if (completed) {
                        owner->retire_active_insert_batch_impl(id);
                    } else {
                        // Registration is the acceptance boundary: once the
                        // window is query-visible it can never be rolled back.
                        owner->service_failed_.store(
                            true, std::memory_order_release);
                        owner->fail_active_insert_batch_impl(id);
                    }
                } catch (...) {
                    owner->service_failed_.store(true,
                                                 std::memory_order_release);
                }
            }
        } active_batch_guard{this, 0, kUnassignedInternalId, 0, nullptr, 0,
                             false};

        std::vector<T> normalized_batch;
        const T* insert_data = batch_data;
        if (metric_ == METRIC_COSINE) {
            normalized_batch.assign(batch_data, batch_data + num_points * dim_);
            normalize_vector(normalized_batch.data(), num_points);
            insert_data = normalized_batch.data();
        }
        std::vector<annchor::labeltype> graph_labels(num_points);
        for (size_t i = 0; i < num_points; ++i)
            graph_labels[i] =
                static_cast<annchor::labeltype>(batch_tags[i]);

        // Catch up committed regions before publishing the batch.
        if (run_region_filter_insert_path)
            prebuild_graph_regions(commit_limit);

        // Two-stage stage 1: upper-layer descent inline on the registering thread
        // so the landing node exists the moment the batch is published.
        std::vector<annchor::tableint> landings;
        std::vector<uint32_t> provisional_rows;  // registration-time ordinal-cut rows, stride-flattened
        if (online_inflight &&
            two_stage_insert_enabled_.load(std::memory_order_acquire)) {
            landings.resize(num_points);
            const bool need_provisional_rows = build_filter_provisional_rows;
            const size_t pstride =
                need_provisional_rows ? provisional_row_stride() : 0;
            if (need_provisional_rows)
                provisional_rows.resize(num_points * pstride);
            // Parallel: per-point landing/provisional work is independent and read-only.
            arena_.execute([&] {
                tbb::parallel_for(size_t(0), num_points, [&](size_t i) {
                    landings[i] =
                        index_->locateLanding(insert_data + i * dim_);
                    if (need_provisional_rows)
                        compute_provisional_row(
                            insert_data + i * dim_, landings[i],
                            provisional_rows.data() + i * pstride, pstride);
                });
            });
        }
        const annchor::tableint* landing_arr =
            landings.empty() ? nullptr : landings.data();
        const uint32_t* provisional_rows_arr =
            provisional_rows.empty() ? nullptr : provisional_rows.data();

        // Publish in-flight assignment (window = sole source) before region catch-up or graph insert.
        if (run_fresh_validation_insert_path) {
            active_batch_guard.id = register_active_insert_batch(
                insert_data, batch_tags, graph_labels, num_points,
                provisional_rows_arr, &active_batch_guard.version_begin,
                &active_batch_guard.version_end, &active_batch_guard.ids,
                &active_batch_guard.ids_count);
            // Cache only: fingerprint mismatch makes readers rebuild locally.
            rebuild_fresh_snapshot_best_effort();
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
            if (test_fail_after_registry_.exchange(
                    false, std::memory_order_acq_rel))
                throw std::runtime_error(
                    "injected failure after M2 registry publication");
#endif
        }

        try {
            if (!run_fresh_validation_insert_path) {
                const auto range = index_->reserveBatchRange(graph_labels);
                active_batch_guard.version_begin = range.begin;
                active_batch_guard.version_end = range.end;
            }
            if (active_batch_guard.version_begin == kUnassignedInternalId ||
                active_batch_guard.version_end !=
                    static_cast<size_t>(active_batch_guard.version_begin) +
                        num_points)
                throw std::logic_error(
                    "ANNchor batch registration returned an invalid ID block");
            arena_.execute([&] {
                tbb::parallel_for(size_t(0), num_points, [&](size_t i) {
                // coop ON: this insert is a writer (mints L2-kernel quota + sets its
                // arena-slot bit); gated so OFF costs nothing, no stale writer-load.
                const bool coop_on =
                    coop_enabled_.load(std::memory_order_relaxed);
                CoopRole coop_w(/*writer=*/coop_on, /*coop_active=*/coop_on);
                const T* point = insert_data + i * dim_;
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                if (static_cast<uint64_t>(batch_tags[i]) ==
                    test_pause_before_add_tag_.load(std::memory_order_acquire)) {
                    test_pause_before_add_entered_.store(
                        true, std::memory_order_release);
                    while (test_pause_before_add_blocked_.load(
                        std::memory_order_acquire))
                        std::this_thread::yield();
                }
#endif
                bool inserted_new = false;
                auto id = index_->addPoint(
                    point, static_cast<annchor::labeltype>(batch_tags[i]), -1,
                    /*defer_watermark=*/true, snapshot_enabled,
                    landing_arr ? landing_arr[i]
                                : annchor::HierarchicalNSW<T>::kNoLanding,
                    &inserted_new,
                    /*reject_existing=*/true,
                    /*consume_reservation=*/true,
                    static_cast<annchor::tableint>(
                        active_batch_guard.version_begin + i),
                    active_batch_guard.version_begin);
                if (!inserted_new)
                    throw std::logic_error(
                        "ANNchor batch insert did not allocate a new id");
                cache_label_id(batch_tags[i], id);
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                if (static_cast<uint64_t>(batch_tags[i]) ==
                    test_pause_after_add_tag_.load(std::memory_order_acquire)) {
                    test_pause_after_add_entered_.store(
                        true, std::memory_order_release);
                    while (test_pause_after_add_blocked_.load(
                        std::memory_order_acquire))
                        std::this_thread::yield();
                }
#endif
                if (run_fresh_validation_insert_path) {
                    // Each row consumes its slot in the registered block.
                    if (!active_batch_guard.ids ||
                        i >= active_batch_guard.ids_count ||
                        active_batch_guard.ids[i].load(
                            std::memory_order_acquire) != id)
                        throw std::logic_error(
                            "ANNchor row escaped its registered batch block");
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                    if (static_cast<uint64_t>(batch_tags[i]) ==
                        test_fail_after_add_tag_.load(
                            std::memory_order_acquire)) {
                        service_failed_.store(true, std::memory_order_release);
                        throw std::runtime_error(
                            "injected failure after ANNchor addPoint");
                    }
#endif
                    if (run_region_filter_insert_path)
                        assign_region_at_insert(id, commit_limit);
                }
                index_->markReadyToCommit(id);
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                if (static_cast<uint64_t>(batch_tags[i]) ==
                    test_watch_ready_tag_.load(std::memory_order_acquire))
                    test_watch_ready_seen_.store(true,
                                                 std::memory_order_release);
#endif
                });
            });
            index_->commitBatch(active_batch_guard.version_begin,
                                active_batch_guard.version_end);
            if (run_fresh_validation_insert_path) {
                publish_final_region_shard(active_batch_guard.id,
                                           active_batch_guard.ids,
                                           active_batch_guard.ids_count);
                // Retirement below publishes the final shard and state together.
            }
            // All required graph, watermark, and final-region publication is
            // complete.  Only now may destruction use normal retirement.
            active_batch_guard.completed = true;
        } catch (...) {
            service_failed_.store(true, std::memory_order_release);
            throw;
        }
        // Probe-only: append label->id map + commit ts/watermark to insert.bin (after the join).
        if (run_fresh_validation_insert_path &&
            is_fresh_validation_probe_on() && active_batch_guard.ids) {
            try {
                std::vector<annchor::tableint> probe_ids(
                    active_batch_guard.ids_count);
                for (size_t i = 0; i < active_batch_guard.ids_count; ++i)
                    probe_ids[i] = active_batch_guard.ids[i].load(
                        std::memory_order_acquire);
                const int64_t t_commit_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
                probe_record_insert_batch(
                    active_batch_guard.id, t_commit_ns,
                    index_->getCommitViewLimit(), batch_tags,
                    probe_ids.data(), probe_ids.size());
            } catch (...) {
                // Diagnostics must not turn a committed insert into an API
                // failure or poison an otherwise healthy index.
            }
        }
        if (active_batch_guard.id != 0) {
            retire_active_insert_batch_impl(active_batch_guard.id);
            active_batch_guard.id = 0;
            rebuild_fresh_snapshot_best_effort();
        }
        // After retirement, so reclamation delays neither visibility nor the
        // fresh snapshot rebuild.
        index_->reclaimUndoSlice(active_batch_guard.version_end -
                                 active_batch_guard.version_begin);
        return 0;
    }

   public:
    void set_query_params(const QParams& params) {
        ef_s_ = params.ef_search;
        index_->setEf(ef_s_);
    }

    // Snapshot-read ablation. Fresh validation requires snapshot reads (inactive while off).
    void set_enable_snapshot(bool enabled) {
        const bool was_enabled = index_->isSnapshotEnabled();
        index_->setEnableSnapshot(enabled);
        if (enabled && !was_enabled &&
            fresh_validation_enabled_.load(std::memory_order_acquire) &&
            is_region_filter_enabled())
            prebuild_graph_regions(index_->getCommitViewLimit());
    }
    bool is_snapshot_enabled() const { return index_->isSnapshotEnabled(); }

    // Off = Lock-free + Exact (live-graph reads, view gates admission, no prune
    // log). Set before inserts start.
    void set_enable_committed_traversal(bool enabled) {
        index_->setEnableCommittedTraversal(enabled);
    }
    bool is_committed_traversal_enabled() const {
        return index_->isCommittedTraversalEnabled();
    }

    // Vis-only ablation: visibility on, pruned-edge restore off.
    void set_enable_undo_recovery(bool enabled) {
        index_->setEnableUndoRecovery(enabled);
    }
    bool is_undo_recovery_enabled() const {
        return index_->isUndoRecoveryEnabled();
    }

    // Undo-log footprint, unlatched; exact only while writers are quiescent.
    size_t undo_log_bytes() const { return index_->undoLogBytes(); }
    size_t undo_log_records() const { return index_->undoLogRecords(); }

    // Counted while enable_query_replay_stats is on: searches that restored
    // pruned edges, and edges restored.
    size_t replay_queries() const {
        return replay_queries_.load(std::memory_order_relaxed);
    }
    size_t replay_edges() const {
        return replay_edges_.load(std::memory_order_relaxed);
    }
    void set_enable_query_replay_stats(bool enabled) {
        enable_query_replay_stats_.store(enabled, std::memory_order_relaxed);
    }
    bool is_query_replay_stats_enabled() const {
        return enable_query_replay_stats_.load(std::memory_order_relaxed);
    }

    // Set before inserts start.
    void set_enable_undo_reclaim(bool enabled) {
        index_->setEnableUndoReclaim(enabled);
    }
    bool is_undo_reclaim_enabled() const {
        return index_->isUndoReclaimEnabled();
    }

    // Call between batches.
    void set_pin_at_exec_start(bool enabled) {
        pin_at_exec_start_.store(enabled, std::memory_order_relaxed);
    }
    bool is_pin_at_exec_start() const {
        return pin_at_exec_start_.load(std::memory_order_relaxed);
    }

    // Set before inserts and reads start.
    void set_enable_undo_log_counters(bool enabled) {
        index_->setEnableUndoLogCounters(enabled);
    }
    bool is_undo_log_counters_enabled() const {
        return index_->isUndoLogCountersEnabled();
    }

    // Holds the current commit view open, as a stalled reader would: prune-log
    // GC stays behind it until the pin is destroyed, which must precede the
    // index.  Uses one snapshot slot; throws while snapshots are disabled.
    annchor::CommitViewPin pin_read_view() {
        return index_->pinCurrentCommitView();
    }

    // Latched prune-log census, safe under concurrent reclamation.
    annchor::UndoLogManager::Stats undo_log_stats() const {
        return index_->undoLogStats();
    }
    long gc_horizon() const { return index_->gcHorizon(); }
    // Totals need enable_undo_log_counters; exact only while writers are quiescent.
    annchor::UndoLogQuickStats undo_log_quick_stats() const {
        return index_->undoLogQuickStats();
    }
    size_t commit_view_limit() const { return index_->getCommitViewLimit(); }

    // Committed-only searches at a held view (no gap merge), with replay stats;
    // not added to replay_queries(). Throws std::logic_error unless pin is live here.
    int search_held_view(const annchor::CommitViewPin& pin,
                         const T* batch_queries, size_t k, size_t num_queries,
                         TagT** batch_results,
                         HeldViewSearchStats* stats_out = nullptr) const {
        ensure_service_healthy();
        const size_t wm = pin.view_limit();
        annchor::QueryReplayStats total;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<T> normalized;
        for (size_t i = 0; i < num_queries; ++i) {
            const T* q = batch_queries + i * dim_;
            if (metric_ == METRIC_COSINE) {
                normalized.assign(q, q + dim_);
                normalize_vector(normalized.data(), 1);
                q = normalized.data();
            }
            annchor::QueryReplayStats replay;
            std::priority_queue<std::pair<T, annchor::labeltype>> result;
            {
                annchor::QueryReplayScope sink(&replay);
                result = index_->searchKnnPinned(q, k, nullptr, wm, pin);
            }
            if (batch_results && batch_results[i]) {
                TagT* out = batch_results[i];
                const size_t sz = std::min(result.size(), k);
                std::fill(out, out + k, std::numeric_limits<TagT>::max());
                for (size_t j = 0; j < sz; ++j) {
                    out[sz - j - 1] = static_cast<TagT>(result.top().second);
                    result.pop();
                }
            }
            total.scanned_records += replay.scanned_records;
            total.replayed_edges += replay.replayed_edges;
            total.replay_ns += replay.replay_ns;
        }
        if (stats_out) {
            *stats_out = HeldViewSearchStats{};
            stats_out->view_wm = wm;
            stats_out->num_queries = num_queries;
            stats_out->scanned_records = total.scanned_records;
            stats_out->replayed_edges = total.replayed_edges;
            stats_out->replay_us = static_cast<double>(total.replay_ns) / 1e3;
            stats_out->search_us = std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - t0)
                                       .count();
        }
        return 0;
    }

    // Fresh-validation ablation; effective only while snapshot reads are on.
    void set_enable_fresh_validation(bool enabled) {
        const bool was_enabled = fresh_validation_enabled_.exchange(
            enabled, std::memory_order_acq_rel);
        if (enabled && !was_enabled && index_->isSnapshotEnabled() &&
            is_region_filter_enabled())
            prebuild_graph_regions(index_->getCommitViewLimit());
    }
    bool is_fresh_validation_enabled() const {
        return fresh_validation_enabled_.load(std::memory_order_acquire);
    }

    // Region-filter ablation (off => brute-score every in-flight vector); effective only while fresh validation is on.
    void set_enable_region_filter(bool enabled) {
        const bool was_enabled =
            region_filter_enabled_.load(std::memory_order_acquire);
        if (!enabled) {
            region_filter_enabled_.store(false, std::memory_order_release);
            return;
        }
        if (was_enabled) return;
        // Re-enable only at a quiescent boundary.
        reset_graph_regions();
        if (is_fresh_validation_enabled() && index_->isSnapshotEnabled())
            prebuild_graph_regions(index_->getCommitViewLimit());
        region_filter_enabled_.store(true, std::memory_order_release);
    }
    bool is_region_filter_enabled() const {
        return region_filter_enabled_.load(std::memory_order_acquire);
    }

    // Filter gate beta: min region-carrying gap size. Call between batches.
    void set_region_filter_min_backlog(size_t min_backlog) {
        cfg_.region_filter_min_backlog = min_backlog;
        region_filter_gate_ = min_backlog;
    }

    // Adaptive-cut FN budget; <= 0 keeps the fixed phi cut. Restarts the
    // controller at cut 1.0. Call between batches.
    void set_fn_budget_frac(double frac) {
        cfg_.fn_budget_frac = frac;
        fn_budget_frac_ = normalized_fn_budget(frac);
        fn_budget_enabled_ = fn_budget_frac_ > 0.0;
        reset_audit_controller();
    }

    // phi in (0, 1]; applies to provisional rows built after the call. Call between batches.
    void set_provisional_neighbor_frac(double frac) {
        provisional_neighbor_frac_ = checked_provisional_neighbor_frac(frac);
        cfg_.provisional_neighbor_frac = frac;
    }

    // Two-stage insert toggle: stage 1 and stage 2 switch together (no half-enabled state).
    void set_enable_two_stage_insert(bool enabled) {
        two_stage_insert_enabled_.store(enabled, std::memory_order_release);
    }
    bool is_two_stage_insert_enabled() const {
        return two_stage_insert_enabled_.load(std::memory_order_acquire);
    }

    // Insert-first toggle + grace bound (read at each search-batch entry). Zero cost off; see insert_first_gate().
    void set_enable_insert_first(bool enabled) {
        insert_first_enabled_.store(enabled, std::memory_order_release);
    }
    bool is_insert_first_enabled() const {
        return insert_first_enabled_.load(std::memory_order_acquire);
    }
    void set_insert_first_tau_ms(double tau_ms) {
        if (tau_ms < 0.0)
            tau_ms = 0.0;  // 0 => read never waits; huge => strict FIFO
        insert_first_tau_ns_.store(static_cast<int64_t>(tau_ms * 1e6),
                                   std::memory_order_release);
    }

    // Coop knobs as in ANNchorConfig; 0 or out-of-range keeps the current value.
    // Call before the workload starts (writers read them unsynchronized).
    void set_coop_params(size_t coop_k, size_t coop_queue_cap,
                         double coop_engage_frac, double coop_read_starve_frac) {
        if (coop_k > 0) cfg_.coop_k = coop_k;
        if (coop_queue_cap > 0) cfg_.coop_queue_cap = coop_queue_cap;
        if (coop_engage_frac > 0.0 && coop_engage_frac <= 1.0)
            cfg_.coop_engage_frac = coop_engage_frac;
        if (coop_read_starve_frac > 0.0 && coop_read_starve_frac <= 1.0)
            cfg_.coop_read_starve_frac = coop_read_starve_frac;
        if (coop_registered_) derive_coop_params();
    }

    // H for regions built from now on; 0 keeps the current cap. Call before inserts.
    void set_max_points_per_region(size_t cap) {
        if (cap > 0) cfg_.max_points_per_region = cap;
    }

    // coop master switch. No-op unless coop was armed at construction (L2-only).
    // Flips dispatch flag + checkpoint gate, so OFF disarms the yield entirely.
    void set_enable_coop(bool enabled) {
        if (!coop_registered_)
            return;  // coop never armed (non-L2) -> stays off
        coop_enabled_.store(enabled, std::memory_order_release);
        index_->setFineGrainYieldActive(enabled);
    }

    // Non-empty dir opens the raw logs and enables all gated probes. Empty = off.
    void set_fresh_validation_probe_dir(const char* dir) {
        fresh_validation_probe_dir_ =
            (dir && dir[0]) ? std::string(dir) : std::string();
        if (!fresh_validation_probe_dir_.empty()) open_probe_logs();
    }
    // SET-ONCE (before the workload): the hot-path gate reads the string unsynchronized.
    bool is_fresh_validation_probe_on() const {
        return !fresh_validation_probe_dir_.empty();
    }

    // Plain synchronous search: no snapshot, no fresh validation (use batch_search for those).
    int search(const T* query, size_t k, std::vector<TagT>& result_tags) {
        ensure_service_healthy();
        std::priority_queue<std::pair<T, annchor::labeltype>> result;
        if (metric_ == METRIC_COSINE) {
            std::vector<T> normalized(query, query + dim_);
            normalize_vector(normalized.data(), 1);
            result = index_->searchKnn(normalized.data(), k);
        } else {
            result = index_->searchKnn(query, k);
        }
        while (!result.empty()) {
            result_tags.push_back(result.top().second);
            result.pop();
        }
        if (service_failed_.load(std::memory_order_acquire)) {
            result_tags.clear();
            ensure_service_healthy();
        }
        return 0;
    }

    // Default batch search: commit boundary at entry (or execution start with
    // pin_at_exec_start), snapshot search + fresh merge.
    // served_wm_out: commit watermark this batch searched at (0 = snapshot off).
    int batch_search(const T* batch_queries, size_t k, size_t num_queries,
                     TagT** batch_results, size_t* served_wm_out = nullptr,
                     BatchSearchDiag* diag_out = nullptr) {
        ensure_service_healthy();
        if (served_wm_out) *served_wm_out = 0;
        if (diag_out) *diag_out = BatchSearchDiag{};
        // coop on: writers serve late reads at construction-search checkpoints; off => normal merge path.
        const int rc = coop_enabled_
                           ? coopServeBatch(batch_queries, k, num_queries,
                                            batch_results, served_wm_out,
                                            diag_out)
                           : batch_search_with_arena(
                                 arena_, batch_queries, k, num_queries,
                                 batch_results, true, served_wm_out, diag_out);
        if (service_failed_.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < num_queries; ++i)
                if (batch_results && batch_results[i])
                    std::fill(batch_results[i], batch_results[i] + k,
                              std::numeric_limits<TagT>::max());
            ensure_service_healthy();
        }
        return rc;
    }

    // Compatibility overload for matched A/B runs.
    int batch_search(const T* batch_queries, size_t k, size_t num_queries,
                     TagT** batch_results, size_t* served_wm_out,
                     size_t visible_ts) {
        (void)visible_ts;
        return batch_search(batch_queries, k, num_queries, batch_results,
                            served_wm_out);
    }

   private:
    struct FreshRegionCtx;      // in-flight region substrate for fresh validation
    struct FreshEpochSnapshot;  // insert-side epoch-cached fresh substrate
    struct FreshBatchSetup;     // shared per-batch fresh-validation setup
    struct CoopBatch;           // one engaged coop batch, shared by its reads
    struct InflightRun {
        uint32_t begin{0};       // first flattened in-flight index
        uint32_t count{0};       // contiguous points from base
        const T* base{nullptr};  // points are base + off * dim_
    };
    // Replay sums of one batch for BatchSearchDiag; each query adds once.
    struct ReplaySum {
        std::atomic<uint64_t> scanned_records{0};
        std::atomic<uint64_t> replayed_edges{0};
        std::atomic<uint64_t> replay_ns{0};
        void add(const annchor::QueryReplayStats& r) {
            scanned_records.fetch_add(r.scanned_records, std::memory_order_relaxed);
            replayed_edges.fetch_add(r.replayed_edges, std::memory_order_relaxed);
            replay_ns.fetch_add(r.replay_ns, std::memory_order_relaxed);
        }
    };

    // Writers may serve blocked reads at L2 construction safe-points.

    // Per-arena-task role guard: a writer mints L2 quota + sets its arena_insert_mask
    // bit; a top-level task bumps arena_occupied; a nested served read recounts neither.
    struct CoopRole {
        bool prev;
        bool counted{false};
        int wbit{-1};
        CoopRole(bool writer, bool coop_active) {
            prev = annchor::coop_role_writer;
            annchor::coop_role_writer = writer;
            if (coop_active &&
                !prev) {  // top-level arena task -> occupies a worker
                annchor::arena_occupied.fetch_add(1, std::memory_order_relaxed);
                counted = true;
            }
            if (writer) {
                wbit = tbb::this_task_arena::current_thread_index();
                if (wbit >= 0 && wbit < 64 * annchor::ARENA_INSERT_MASK_WORDS)
                    annchor::arena_insert_mask[wbit >> 6].fetch_or(
                        1ull << (wbit & 63), std::memory_order_relaxed);
            }
        }
        ~CoopRole() {
            annchor::coop_role_writer = prev;
            if (counted)
                annchor::arena_occupied.fetch_sub(1, std::memory_order_relaxed);
            if (wbit >= 0 && wbit < 64 * annchor::ARENA_INSERT_MASK_WORDS)
                annchor::arena_insert_mask[wbit >> 6].fetch_and(
                    ~(1ull << (wbit & 63)), std::memory_order_relaxed);
        }
    };
    struct CoopTask {
        const T* q{nullptr};
        size_t k{0};
        TagT* out{nullptr};  // -> caller's result slot, written directly
        CoopBatch* batch{nullptr};  // shared batch state + fresh-validation setup
        std::vector<annchor::tableint>
            path;  // per-query commit-search path (owned)
        std::vector<TagT>
            admitted;  // probe: exact-scored fresh (filled iff ctx->probe_on)
        uint8_t was_brute{0};       // probe
        int64_t done_ns{0};         // probe
        std::atomic<int> state{0};  // 0 queued, 1 claimed, 2 done
    };
    std::atomic<bool> coop_enabled_{false};
    bool coop_registered_{
        false};                  // checkpoint callback wired at ctor (L2 only)
    size_t coop_k_{0};           // set from cfg_ in coopInit (L2 path only)
    size_t coop_engage_num_{0};  // ceil(engage_frac * width): coop entry threshold
    size_t coop_read_starve_num_{
        0};  // ceil(starve_frac * width): reads-in-service below this = starved
    mutable std::atomic<bool> coop_engaged_state_{
        false};  // debounced gate state (see coopEngage)
    mutable std::atomic<int> coop_disengage_streak_{0};
    size_t coop_qcap_{0};  // set from cfg_ in coopInit (L2 path only)
    size_t coop_arena_width_{
        0};  // resolved arena concurrency (saturation bound)
    std::mutex coop_mu_;
    std::deque<CoopTask*> coop_q_;
    std::atomic<int> coop_qsize_{0};

    // Await-loop gate: keep waiting only while the arena is full (occupied >= width)
    // AND a writer is mid-insert; else reclaim and run it. occupied excludes served reads.
    bool arenaServeRead() const {
        if (annchor::arena_occupied.load(std::memory_order_relaxed) <
            (int)coop_arena_width_)
            return false;  // a worker is free -> run the read now
        int inserting = 0;
        for (int w = 0; w < annchor::ARENA_INSERT_MASK_WORDS; ++w)
            inserting += __builtin_popcountll(
                annchor::arena_insert_mask[w].load(std::memory_order_relaxed));
        return inserting >
               0;  // arena full AND a writer can serve -> cooperative path
    }
    // Coop entry gate: engage when writes saturate (mask >= frac) AND reads
    // starve (in-service < starve_num); engage instantly, disengage after 5 flowing.
    static constexpr int kCoopDisengageStreak = 5;
    bool coopEngage() const {
        int inserting = 0;
        for (int w = 0; w < annchor::ARENA_INSERT_MASK_WORDS; ++w)
            inserting += __builtin_popcountll(
                annchor::arena_insert_mask[w].load(std::memory_order_relaxed));
        const bool desired =
            (size_t)inserting >= coop_engage_num_ &&
            (size_t)annchor::arena_reads_in_service.load(
                std::memory_order_relaxed) < coop_read_starve_num_;
        if (desired) {
            coop_disengage_streak_.store(0, std::memory_order_relaxed);
            coop_engaged_state_.store(true, std::memory_order_relaxed);
            return true;
        }
        if (!coop_engaged_state_.load(std::memory_order_relaxed)) return false;
        if (coop_disengage_streak_.fetch_add(1, std::memory_order_relaxed) +
                1 >=
            kCoopDisengageStreak) {
            coop_engaged_state_.store(false, std::memory_order_relaxed);
            coop_disengage_streak_.store(0, std::memory_order_relaxed);
            return false;
        }
        return true;
    }
    // Offer a caller-owned task to the writers' queue; false if full => caller runs it inline.
    bool coopTryEnqueue(CoopTask* t) {
        // (only reached from coopServeBatch, which runs iff coop_enabled_)
        if (coop_qsize_.load(std::memory_order_relaxed) >= (int)coop_qcap_)
            return false;
        {
            std::lock_guard<std::mutex> g(coop_mu_);
            coop_q_.push_back(t);
            coop_qsize_.fetch_add(
                1, std::memory_order_relaxed);  // inside lock: never transiently negative
        }
        return true;
    }
    // Owner reclaims its own queued task: true = was queued (removed, run inline),
    // false = a writer claimed it (wait for state==2). CAS under the lock: one wins.
    bool coopReclaimOrClaim(CoopTask* t) {
        std::lock_guard<std::mutex> g(coop_mu_);
        int exp = 0;
        if (!t->state.compare_exchange_strong(exp, 1)) return false;
        for (auto it = coop_q_.begin(); it != coop_q_.end(); ++it)
            if (*it == t) {
                coop_q_.erase(it);
                coop_qsize_.fetch_sub(1, std::memory_order_relaxed);
                break;
            }
        return true;
    }
    // Run one served read via the shared per-query path (search + optional merge),
    // on a writer's thread. Reader role so its loads never mint writer quota.
    void coopRunTask(CoopTask* t) {
        // A writer serving a read isn't progressing its addPoint: drop its
        // insert-mask bit for the serve, else coopEngage over-counts inserting.
        struct MaskYield {
            int wbit;
            bool restore;
            MaskYield()
                : wbit(tbb::this_task_arena::current_thread_index()),
                  restore(false) {
                if (wbit >= 0 && wbit < 64 * annchor::ARENA_INSERT_MASK_WORDS) {
                    uint64_t prev =
                        annchor::arena_insert_mask[wbit >> 6].fetch_and(
                            ~(1ull << (wbit & 63)), std::memory_order_relaxed);
                    restore = (prev >> (wbit & 63)) &
                              1;  // was set => inside an addPoint
                }
            }
            ~MaskYield() {
                if (restore)
                    annchor::arena_insert_mask[wbit >> 6].fetch_or(
                        1ull << (wbit & 63), std::memory_order_relaxed);
            }
        } mask_yield;
        CoopRole coop_role_r(/*writer=*/false, /*coop_active=*/true);
        // Exception boundary: on throw, state MUST still reach 2 (else the owner spins)
        // and the throw must not escape into the insert. Publish sentinels; store(2) unconditional.
        try {
            const FreshBatchSetup* c = &t->batch->ready();
            run_query_and_validate(
                t->q, t->k, t->out, c->wm,
                c->commit_view_pin ? &*c->commit_view_pin : nullptr,
                c->fresh_on, c->collect_path,
                c->inflight_ptr, c->inflight_count, c->inflight_src_ptr,
                c->inflight_run_ptr, c->inflight_run_count,
                c->use_inflight_runs, c->query_filter_enabled, &t->path,
                c->probe_on ? &t->admitted : nullptr,
                c->probe_on ? &t->was_brute : nullptr,
                c->probe_on ? &t->done_ns : nullptr, c->shared_rg_ptr,
                c->inflight_rows_ptr,
                t->batch->replay_sum ? &*t->batch->replay_sum : nullptr);
        } catch (...) {
            for (size_t j = 0; j < t->k; ++j)
                t->out[j] = std::numeric_limits<TagT>::max();
            annchor::coop_drops.fetch_add(1, std::memory_order_relaxed);
        }
        t->state.store(2, std::memory_order_release);
    }
    // Init from cfg_: arm coop (L2-only) and register the construction-search checkpoint callback.
    void coopInit() {
        if (metric_ != METRIC_L2) {
            // Coop is L2-only (quota minted in the L2 kernel); warn loudly, no silent no-op.
            std::fprintf(stderr,
                         "[ANNchor] coop disabled: L2-only (metric=%d)\n",
                         (int)metric_);
            return;
        }
        derive_coop_params();
        coop_registered_ = true;
        // Register the checkpoint callback ONCE here (single-threaded ctor); the
        // runtime toggle only flips the atomic gate, so no std::function race.
        index_->setFineGrainYieldCallback([this] { coopCheckpoint(); });
        set_enable_coop(cfg_.enable_coop);
    }
    // Coop thresholds from cfg_ (coopInit and set_coop_params).
    void derive_coop_params() {
        // The arena's actual width (= what arena_ was constructed with).
        coop_arena_width_ =
            cfg_.arena_threads ? cfg_.arena_threads : num_threads_;
        coop_k_ = cfg_.coop_k ? cfg_.coop_k : 256;
        coop_qcap_ = cfg_.coop_queue_cap ? cfg_.coop_queue_cap : 256;
        double ef = cfg_.coop_engage_frac > 0.0 ? cfg_.coop_engage_frac : 0.5;
        if (ef > 1.0) ef = 1.0;
        coop_engage_num_ = (size_t)std::ceil(ef * (double)coop_arena_width_);
        if (coop_engage_num_ == 0) coop_engage_num_ = 1;
        double sf = cfg_.coop_read_starve_frac > 0.0
                        ? cfg_.coop_read_starve_frac
                        : 0.125;
        if (sf > 1.0) sf = 1.0;
        coop_read_starve_num_ =
            (size_t)std::ceil(sf * (double)coop_arena_width_);
        if (coop_read_starve_num_ == 0) coop_read_starve_num_ = 1;
    }
    // Fires at each expansion-batch boundary: check quota, then emptiness, then pop one read.
    void coopCheckpoint() {
        // The read-side gate keeps read-dense traffic out of the queue, so a checkpoint just drains what's queued.
        if (annchor::coop_writer_loads < (uint64_t)coop_k_)
            return;  // quota not yet earned
        if (coop_qsize_.load(std::memory_order_relaxed) == 0) {
            annchor::coop_writer_loads =
                (uint64_t)coop_k_;  // bank at most one credit (DRR carryover)
            return;
        }
        CoopTask* t = nullptr;
        {
            std::lock_guard<std::mutex> g(coop_mu_);
            for (auto it = coop_q_.begin(); it != coop_q_.end(); ++it) {
                int exp = 0;
                if ((*it)->state.compare_exchange_strong(exp, 1)) {
                    t = *it;
                    coop_q_.erase(it);
                    coop_qsize_.fetch_sub(1, std::memory_order_relaxed);
                    break;
                }
            }
        }
        if (!t) return;
        annchor::coop_writer_loads -= (uint64_t)coop_k_;
        coopRunTask(t);
    }

    // Insert-first (asymmetric batch-FIFO): a search batch waits (<= tau) off-arena for earlier insert batches to retire.
    void insert_first_gate() {
        if (!insert_first_enabled_.load(std::memory_order_relaxed))
            return;  // zero cost when off: one relaxed bool load, single branch
        std::unique_lock<std::mutex> lock(active_insert_batch_mu_);
        // S = last insert batch id registered before this read (ids start at 1,
        // so S==0 means none registered => predicate true).
        const size_t S = active_insert_batch_next_id_ - 1;
        auto all_earlier_retired = [&] {
            return service_failed_.load(std::memory_order_acquire) ||
                   active_insert_batches_.empty() ||
                   active_insert_batches_.front().id > S;
        };
        if (all_earlier_retired()) {
            ensure_service_healthy();
            return;  // nothing earlier still pending -> no wait
        }
        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::nanoseconds(
                insert_first_tau_ns_.load(std::memory_order_relaxed));
        const auto t0 = std::chrono::steady_clock::now();
        insert_first_gated_batches_.fetch_add(1, std::memory_order_relaxed);
        const bool satisfied =
            insert_first_cv_.wait_until(lock, deadline, all_earlier_retired);
        insert_first_waited_ns_total_.fetch_add(
            (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0)
                .count(),
            std::memory_order_relaxed);
        if (!satisfied)  // tau elapsed, an earlier insert still pending -> overtake
            insert_first_timeouts_.fetch_add(1, std::memory_order_relaxed);
        ensure_service_healthy();
    }

    // coop search entry: committed reads on the shared arena_ with checkpoint offload.
    int coopServeBatch(const T* batch_queries, size_t k, size_t num_queries,
                       TagT** batch_results, size_t* served_wm_out = nullptr,
                       BatchSearchDiag* diag = nullptr) {
        // Order this read behind earlier inserts before the engage decision (coop and arena paths order identically).
        insert_first_gate();
        // Entry gate: engage coop only under write pressure; read-dense batches stay transparent on the plain arena path.
        if (!coopEngage()) {
            annchor::coop_batches_transparent.fetch_add(
                1, std::memory_order_relaxed);
            // Already gated above -> don't re-gate here (exactly once).
            return batch_search_with_arena(arena_, batch_queries, k,
                                           num_queries, batch_results,
                                           /*run_insert_first_gate=*/false,
                                           served_wm_out, diag);
        }
        annchor::coop_batches_engaged.fetch_add(1, std::memory_order_relaxed);
        // Fresh-validation substrate, shared read-only by the served reads. On this
        // stack; the await loop finishes every read before return, so it outlives them.
        CoopBatch batch(*this, num_queries,
                        pin_at_exec_start_.load(std::memory_order_relaxed),
                        diag);
        const FreshBatchSetup& setup = batch.setup;
        if (!batch.defer_pin) {
            batch.prepare();
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
            test_pause_after_query_setup_if_armed();
#endif
        }
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
        test_pause_before_exec_if_armed();
#endif
        const bool probe_requested = batch.defer_pin
                                         ? is_fresh_validation_probe_on()
                                         : setup.probe_on;
        std::chrono::steady_clock::time_point probe_start{};
        if (probe_requested) probe_start = std::chrono::steady_clock::now();
        std::vector<CoopTask> tasks(num_queries);
        for (size_t i = 0; i < num_queries; ++i) {
            tasks[i].q = batch_queries + i * dim_;
            tasks[i].k = k;
            tasks[i].out = batch_results[i];
            tasks[i].batch = &batch;
            tasks[i].state.store(0, std::memory_order_relaxed);
        }
        // Register each read for checkpoint service; queue full => run inline. Inline
        // tasks aren't enqueued and arena_.execute is synchronous, so exactly-once holds.
        for (size_t i = 0; i < num_queries; ++i) {
            if (!coopTryEnqueue(&tasks[i]))
                arena_.execute([&] { coopRunTask(&tasks[i]); });
        }
        // Await completion; if inserts drain, finish any unserved read ourselves.
        for (size_t i = 0; i < num_queries; ++i) {
            while (tasks[i].state.load(std::memory_order_acquire) != 2) {
                if (!arenaServeRead() && coopReclaimOrClaim(&tasks[i])) {
                    arena_.execute([&] { coopRunTask(&tasks[i]); });
                    break;
                }
                std::this_thread::yield();  // don't busy-burn the serving writer's core
            }
        }
        batch.ready();  // deferred and no reads ran: pin now to report a view
        const size_t served_wm =
            setup.wm == std::numeric_limits<size_t>::max() ? 0 : setup.wm;
        if (served_wm_out) *served_wm_out = served_wm;
        if (diag)
            fill_batch_diag(*diag, batch.entry_wm, batch.exec_wm, setup.wm,
                            batch.defer_pin, batch.pin_t0, *batch.replay_sum);
        // Probe: gather per-task captures into the batch log.
        if (setup.probe_on) {
            std::vector<std::vector<TagT>> query_admitted(num_queries);
            std::vector<uint8_t> query_was_brute(num_queries);
            std::vector<int64_t> query_done_ns(num_queries);
            for (size_t i = 0; i < num_queries; ++i) {
                query_admitted[i] = std::move(tasks[i].admitted);
                query_was_brute[i] = tasks[i].was_brute;
                query_done_ns[i] = tasks[i].done_ns;
            }
            probe_record_query_batch(k, setup.inflight_ptr,
                                     setup.inflight_count, num_queries,
                                     batch_queries, batch_results,
                                     query_was_brute, query_admitted,
                                     query_done_ns, probe_start,
                                     std::chrono::steady_clock::now());
        }
        return 0;
    }

    // Running top-k for the merge: max-heap of (dist, tag) pairs, worst on top
    // (lexicographic), so final order is (dist asc, tag asc).
    using MergeHeap = std::priority_queue<std::pair<T, TagT>>;

    // Run committed search and, when enabled, fresh merge.
    void run_query_and_validate(
        const T* q, size_t k, TagT* out, size_t wm,
        const annchor::CommitViewPin* commit_view_pin, bool fresh_on,
        bool collect_path, const TagT* inflight_ptr, size_t inflight_count,
        const T* const* inflight_src_ptr, const InflightRun* inflight_runs,
        size_t inflight_run_count, bool use_inflight_runs, bool filter_enabled,
        std::vector<annchor::tableint>* path_buf,
        std::vector<TagT>* admitted_out = nullptr,
        uint8_t* was_brute_out = nullptr, int64_t* done_ns_out = nullptr,
        const FreshRegionCtx* shared_rg = nullptr,
        const uint32_t* inflight_rows = nullptr,
        ReplaySum* replay_sum = nullptr) {
        // In-service read counter (both paths); coopEngage's starvation signal.
        struct ReadInService {
            ReadInService() {
                annchor::arena_reads_in_service.fetch_add(
                    1, std::memory_order_relaxed);
            }
            ~ReadInService() {
                annchor::arena_reads_in_service.fetch_sub(
                    1, std::memory_order_relaxed);
            }
        } read_in_service;
        std::priority_queue<std::pair<T, annchor::labeltype>> result;
        annchor::M2SearchResultIds* search_results = nullptr;
        if (collect_path) {
            thread_local annchor::M2SearchResultIds result_storage;
            size_t expansion_hint = 0;
            const bool expansion_hint_valid =
                annchor::M2SearchResultIds::checked_expansion_hint(
                    std::max(ef_s_, k), expansion_hint);
            result_storage.reset(k, expansion_hint);
            if (!expansion_hint_valid) {
                result_storage.expansion_overflow = true;
                result_storage.complete = false;
            }
            search_results = &result_storage;
        }
        if (path_buf) path_buf->clear();
        const bool count_totals =
            enable_query_replay_stats_.load(std::memory_order_relaxed);
        const bool count_replay = count_totals || replay_sum;
        annchor::QueryReplayStats replay;
        {
            annchor::QueryReplayScope replay_sink(count_replay ? &replay
                                                               : nullptr);
            struct SearchResultSinkGuard {
                annchor::M2SearchResultIds* previous;
                explicit SearchResultSinkGuard(
                    annchor::M2SearchResultIds* sink)
                    : previous(annchor::g_m2_result_ids_collect) {
                    annchor::g_m2_result_ids_collect = sink;
                }
                ~SearchResultSinkGuard() {
                    annchor::g_m2_result_ids_collect = previous;
                }
            } result_sink(search_results);
            if (metric_ == METRIC_COSINE) {
                std::vector<T> temp_query(q, q + dim_);
                normalize_vector(temp_query.data(), 1);
                result = commit_view_pin
                    ? index_->searchKnnPinned(temp_query.data(), k, nullptr,
                                              wm, *commit_view_pin)
                    : index_->searchKnn(temp_query.data(), k, nullptr, wm);
            } else {
                result = commit_view_pin
                    ? index_->searchKnnPinned(q, k, nullptr, wm,
                                              *commit_view_pin)
                    : index_->searchKnn(q, k, nullptr, wm);
            }
        }
        if (count_totals && replay.replayed_edges > 0) {
            replay_queries_.fetch_add(1, std::memory_order_relaxed);
            replay_edges_.fetch_add(replay.replayed_edges,
                                    std::memory_order_relaxed);
        }
        if (replay_sum) replay_sum->add(replay);
        if (search_results &&
            search_results->ids.size() != result.size())
            search_results->complete = false;
        if (!fresh_on) {
            // Commit-only: write the top-k straight from the search.
            size_t sz = std::min(result.size(), k);
            for (size_t j = 0; j < k; ++j)
                out[j] = std::numeric_limits<TagT>::max();
            for (size_t j = 0; j < sz; ++j) {
                out[sz - j - 1] = (TagT)result.top().second;
                result.pop();
            }
        } else {
            const bool fv_timing = cfg_.fresh_validation_timing;
            std::chrono::steady_clock::time_point tt0, tt1, tt2;
            if (fv_timing) tt0 = std::chrono::steady_clock::now();
            // A missing region view falls back to exact fresh scoring.
            FreshRegionCtx local_rg;
            const FreshRegionCtx* rgp = shared_rg;
            if (!rgp) {
                if (filter_enabled) {
                    local_rg.missing_idx.resize(inflight_count);
                    std::iota(local_rg.missing_idx.begin(),
                              local_rg.missing_idx.end(), 0u);
                }
                rgp = &local_rg;
            }
            if (fv_timing) tt1 = std::chrono::steady_clock::now();
            // fresh validation phase 2: seed top-k from the commit result, validate the backlog, write merged top-k.
            MergeHeap top;
            while (!result.empty()) {
                const std::pair<T, TagT> row{
                    result.top().first, static_cast<TagT>(result.top().second)};
                top.emplace(row.first, row.second);
                result.pop();
            }
            bool wb = false;
            const bool capture_brute_arm = was_brute_out || fv_timing;
            fresh_validation(q, top, *rgp, inflight_ptr, inflight_count,
                             inflight_src_ptr, k, out,
                             /*path_nodes=*/nullptr, admitted_out,
                             capture_brute_arm ? &wb : nullptr, inflight_runs,
                             inflight_run_count, use_inflight_runs,
                             filter_enabled, search_results);
            if (was_brute_out) *was_brute_out = wb ? 1 : 0;
            if (fv_timing) {
                tt2 = std::chrono::steady_clock::now();
                fresh_val_timing_accum(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(tt1 -
                                                                         tt0)
                        .count(),
                    std::chrono::duration_cast<std::chrono::nanoseconds>(tt2 -
                                                                         tt1)
                        .count(),
                    inflight_count, rgp->missing_idx.size(), rgp->resolved,
                    rgp->provisional, wb);
            }
        }
        if (done_ns_out)
            *done_ns_out =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
    }

    // Fresh-validation merge is internal: build the shared precompute once,
    // self-fetch the backlog, run commit search + per-query merge per thread (no barrier).
    int batch_search_with_arena(tbb::task_arena& task_arena,
                                const T* batch_queries, size_t k,
                                size_t num_queries, TagT** batch_results,
                                bool run_insert_first_gate = true,
                                size_t* served_wm_out = nullptr,
                                BatchSearchDiag* diag = nullptr) {
        // Non-coop entry gate; coop passes false (already gated) so the gate fires exactly once per batch.
        if (run_insert_first_gate) insert_first_gate();
        const bool defer_pin = pin_at_exec_start_.load(std::memory_order_relaxed);
        const size_t entry_wm = diag ? index_->getCommitViewLimit() : 0;
        size_t exec_wm = 0;
        std::chrono::steady_clock::time_point pin_t0{};
        std::optional<ReplaySum> replay_sum;
        if (diag) replay_sum.emplace();
        // Each query runs commit search + merge in-thread; commit-only when no backlog or not float+L2.
        FreshBatchSetup s;
        // Per-query probe capture.  M2 graph evidence is thread-local and is
        // consumed inside run_query_and_validate; no batch-sized path scratch.
        std::vector<std::vector<TagT>>
            query_admitted;  // per-query exact-scored fresh (probe log)
        std::vector<uint8_t> query_was_brute;  // per-query brute? (probe log)
        // Probe-only timestamps (gated, zero cost off): batch entry/complete + per-query completion.
        std::chrono::steady_clock::time_point arena_start{}, arena_end{};
        std::vector<int64_t> query_done_ns;
        // Pin the view + capture the gap, at entry or (pin_at_exec_start) in the arena.
        auto setup_batch = [&] {
            prepare_fresh_batch(s, num_queries);
            if (diag) pin_t0 = std::chrono::steady_clock::now();
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
            test_pause_after_query_setup_if_armed();
#endif
            if (s.probe_on) {
                query_admitted.resize(num_queries);
                query_was_brute.assign(num_queries, 0);
                query_done_ns.assign(num_queries, 0);
                arena_start = std::chrono::steady_clock::now();
            }
        };
        if (!defer_pin) setup_batch();
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
        test_pause_before_exec_if_armed();
#endif
        auto search_and_validate = [&](size_t i) {
            // Same per-query worker the coop path uses (one impl, so the two paths never drift).
            run_query_and_validate(
                batch_queries + i * dim_, k, batch_results[i], s.wm,
                s.commit_view_pin ? &*s.commit_view_pin : nullptr,
                s.fresh_on, s.collect_path, s.inflight_ptr, s.inflight_count,
                s.inflight_src_ptr, s.inflight_run_ptr, s.inflight_run_count,
                s.use_inflight_runs, s.query_filter_enabled,
                /*path_buf=*/nullptr,
                s.probe_on ? &query_admitted[i] : nullptr,
                s.probe_on ? &query_was_brute[i] : nullptr,
                s.probe_on ? &query_done_ns[i] : nullptr, s.shared_rg_ptr,
                /*inflight_rows=*/nullptr,
                replay_sum ? &*replay_sum : nullptr);
        };
        // One validation pass; region-less points are always exact-scored (FN-safe),
        // queued points with provisional rows are indexed provisionally.
        task_arena.execute([&] {
            if (defer_pin) setup_batch();
            if (diag) exec_wm = index_->getCommitViewLimit();
            tbb::parallel_for(size_t(0), num_queries,
                              [&](size_t i) { search_and_validate(i); });
        });
        // Watermark searched at; SIZE_MAX (snapshot off) => report 0.
        if (served_wm_out)
            *served_wm_out =
                (s.wm == std::numeric_limits<size_t>::max()) ? 0 : s.wm;
        if (diag)
            fill_batch_diag(*diag, entry_wm, exec_wm, s.wm, defer_pin, pin_t0,
                            *replay_sum);
        if (s.probe_on) {  // per-batch query-log append (raw capture only)
            arena_end = std::chrono::steady_clock::now();
            probe_record_query_batch(k, s.inflight_ptr, s.inflight_count,
                                     num_queries, batch_queries, batch_results,
                                     query_was_brute, query_admitted,
                                     query_done_ns, arena_start, arena_end);
        }
        // Phase 2 ran per thread; batch_results holds merged top-k. Setup dtor releases the window pin.
        return 0;
    }

    size_t dim() const { return dim_; }

    // Per-point region sentinel: an unresolved/region-less in-flight reads this -> MISSING -> brute (FN-safe).
    static constexpr uint32_t kNoRegion = std::numeric_limits<uint32_t>::max();
    // Provisional row: anchors of the nearest ceil(nc*phi) ready landing-neighbors by
    // Rank cut built at registration; queries do not recompute it.

    // FN-budgeted cut; a budget <= 0 selects the fixed phi cut.
    // Sampled queries run an exact FN scan; a bang-bang hysteresis controller steers the cut.
    static double normalized_fn_budget(double budget) {
        return (!std::isfinite(budget) || budget <= 0.0) ? 0.0 : budget;
    }
    static double checked_provisional_neighbor_frac(double frac) {
        if (!std::isfinite(frac) || frac <= 0.0 || frac > 1.0)
            throw std::invalid_argument(
                "ANNchorConfig::provisional_neighbor_frac must be in (0, 1]");
        return frac;
    }
    double fn_budget() const {
        return fn_budget_frac_;
    }
    double cut_fraction() const {
        return fn_budget_enabled_ ? audited_cut_.load(std::memory_order_relaxed)
                                  : provisional_neighbor_frac_;
    }
    static constexpr uint32_t kAuditEvery =
        64;  // steady sampling (1/64, ~1.6%)
    static constexpr uint32_t kAuditEveryFast =
        16;  // descent-phase sampling (until steady)
    static constexpr uint32_t kAuditWindow =
        256;  // fresh samples per steering decision
    static constexpr uint32_t kAuditWindowClean =
        96;  // early decision when zero drops seen
    static constexpr double kCutStep = 0.0625;  // widen step (additive, 1/16)
    static constexpr double kCutNarrow =
        0.75;  // narrow factor (multiplicative)
    static constexpr double kCutFloor = 0.125, kCutCeil = 1.0;
    // Start WIDE (1.0 = full neighborhoods, FN-safe) and narrow only on windowed
    // evidence, so the convergence path never spends more FN than the budget.
    mutable std::atomic<double> audited_cut_{1.0};
    mutable std::atomic<uint32_t> audit_tick_{0};
    mutable std::atomic<uint32_t> audit_holds_{
        0};  // consecutive no-move decisions (steady detector)
    mutable std::atomic<uint64_t> audit_fresh_{0}, audit_dropped_{0};
    void reset_audit_controller() {
        audited_cut_.store(1.0, std::memory_order_relaxed);
        audit_tick_.store(0, std::memory_order_relaxed);
        audit_holds_.store(0, std::memory_order_relaxed);
        audit_fresh_.store(0, std::memory_order_relaxed);
        audit_dropped_.store(0, std::memory_order_relaxed);
    }
    // Update the row-worst FN sample.
    void audit_update(uint64_t fresh_seen, uint64_t dropped) const {
        const uint64_t f =
            audit_fresh_.fetch_add(fresh_seen, std::memory_order_relaxed) +
            fresh_seen;
        const uint64_t d =
            audit_dropped_.fetch_add(dropped, std::memory_order_relaxed) +
            dropped;
        if (cfg_.debug_rows)
            std::fprintf(
                stderr,
                "[audit] fresh+=%llu drop+=%llu f=%llu d=%llu cut=%.3f\n",
                (unsigned long long)fresh_seen, (unsigned long long)dropped,
                (unsigned long long)f, (unsigned long long)d,
                audited_cut_.load(std::memory_order_relaxed));
        // One steering decision per window, then restart, so the estimate always
        // reflects the cut it was measured under. A clean window decides early.
        if (f < kAuditWindow && !(d == 0 && f >= kAuditWindowClean)) return;
        const double est = static_cast<double>(d) / static_cast<double>(f);
        const double budget = fn_budget();
        double cur = audited_cut_.load(std::memory_order_relaxed);
        double next = cur;
        // Asymmetric steering: narrowing multiplicative (geometric descent), widening additive.
        if (est > budget)
            next = std::min(kCutCeil, cur + kCutStep);
        else if (est < 0.5 * budget)
            next = std::max(kCutFloor, cur * kCutNarrow);
        if (next != cur) {
            audited_cut_.store(next, std::memory_order_relaxed);
            audit_holds_.store(0, std::memory_order_relaxed);
        } else {
            audit_holds_.fetch_add(1, std::memory_order_relaxed);
        }
        audit_fresh_.store(0, std::memory_order_relaxed);
        audit_dropped_.store(0, std::memory_order_relaxed);
    }
    // Structural row bound: landing's own membership + one anchor per landing neighbor.
    size_t provisional_row_stride() const {
        return kMaxRegionMembership + index_->maxM0_;
    }
    // Copy one live level-0 list under M1's existing per-node latch. Callers
    // consume only the copied ids, so no adjacency pointer escapes the lock.
    bool copy_level0_neighbors(annchor::tableint id, size_t elem_count,
                               std::vector<annchor::tableint>& dst) const {
        dst.clear();
        if (static_cast<size_t>(id) >= elem_count ||
            static_cast<size_t>(id) >= index_->link_list_locks_.size())
            return false;
        if (!index_->insertion_complete_[id].load(std::memory_order_acquire))
            return false;
        if (dst.capacity() < index_->maxM0_)
            dst.reserve(index_->maxM0_);
        std::shared_lock<std::shared_mutex> lock(
            index_->link_list_locks_[id]);
        annchor::linklistsizeint* ll = index_->get_linklist0(id);
        const size_t deg = index_->getListCount(ll);
        if (deg > index_->maxM0_) return false;
        const annchor::tableint* nbrs =
            reinterpret_cast<const annchor::tableint*>(ll + 1);
        dst.assign(nbrs, nbrs + deg);
        return true;
    }
    // Fill row[0..stride) with the gated provisional set (kNoRegion-padded).
    void compute_provisional_row(const T* x, annchor::tableint land,
                                 uint32_t* row, size_t stride) const {
        std::fill(row, row + stride, kNoRegion);
        if (land == annchor::HierarchicalNSW<T>::kNoLanding ||
            static_cast<size_t>(land) >= node_anchor_.size() ||
            node_anchor_[land].load(std::memory_order_acquire) == kNoRegion)
            return;
        size_t w = 0;
        auto push = [&](uint32_t rr) {
            if (rr == kNoRegion || w >= stride) return;
            for (size_t d = 0; d < w; ++d)
                if (row[d] == rr) return;
            row[w++] = rr;
        };
        for (uint32_t rr : node_regions_[land]) push(rr);
        thread_local std::vector<annchor::tableint> landing_neighbors;
        (void)copy_level0_neighbors(land, index_->getCurrentElementCount(),
                                    landing_neighbors);
        thread_local std::vector<std::pair<float, annchor::tableint>> cand;
        cand.clear();
        if (cand.capacity() < index_->maxM0_) cand.reserve(index_->maxM0_);
        thread_local std::vector<annchor::tableint> ready_neighbors;
        ready_neighbors.clear();
        if (ready_neighbors.capacity() < index_->maxM0_)
            ready_neighbors.reserve(index_->maxM0_);
        for (annchor::tableint nb : landing_neighbors) {
            if (static_cast<size_t>(nb) >= node_anchor_.size() ||
                node_anchor_[nb].load(std::memory_order_acquire) == kNoRegion)
                continue;
            ready_neighbors.push_back(nb);
        }
        size_t pos = 0;
#if defined(USE_AVX512)
        using Batch8Fn =
            void (*)(const void*, const void* const*, const void*, float*);
        Batch8Fn batch8 = nullptr;
        if constexpr (std::is_same<T, float>::value) {
            if (index_->fstdistfunc_ == annchor::L2SqrSIMD16ExtAVX512)
                batch8 = annchor::L2SqrSIMD16ExtAVX512Batch8;
            else if (index_->fstdistfunc_ ==
                         annchor::L2SqrSIMD16ExtResiduals &&
                     annchor::L2SqrSIMD16Ext ==
                         annchor::L2SqrSIMD16ExtAVX512)
                batch8 = annchor::L2SqrSIMD16ExtResidualsAVX512Batch8;
        }
        if (batch8) {
            const void* rows[8];
            float distances[8];
            for (; pos + 8 <= ready_neighbors.size(); pos += 8) {
                for (size_t lane = 0; lane < 8; ++lane)
                    rows[lane] = data_by_id(ready_neighbors[pos + lane]);
                batch8(x, rows, index_->dist_func_param_, distances);
                for (size_t lane = 0; lane < 8; ++lane)
                    cand.emplace_back(distances[lane],
                                      ready_neighbors[pos + lane]);
            }
        }
#endif
        for (; pos < ready_neighbors.size(); ++pos) {
            const annchor::tableint nb = ready_neighbors[pos];
            cand.emplace_back(static_cast<float>(index_->fstdistfunc_(
                                  x, data_by_id(nb), index_->dist_func_param_)),
                              nb);
        }
        const size_t nc = cand.size();
        const double phi = cut_fraction();
        size_t keep =
            std::min<size_t>(nc, static_cast<size_t>(std::ceil(nc * phi)));
        if (keep == 0 && nc > 0) keep = 1;
        if (keep < nc)
            std::nth_element(cand.begin(), cand.begin() + keep,
                             cand.begin() + nc);
        for (size_t i = 0; i < keep; ++i) {
            const RegionSet& nm = node_regions_[cand[i].second];
            if (!nm.empty()) push(nm[0]);
        }
    }

    enum class FreshRegionRowKind : uint8_t {
        kMissing = 0,
        kProvisional = 1,
        kResolved = 2,
    };

    struct FreshRegionPosting {
        uint16_t first_local{0};
        uint16_t multi{UINT16_MAX};
    };

    // Immutable batch-local provisional or final region rows.
    struct FreshRegionShard {
        size_t row_count = 0;
        size_t region_stride = 0;
        size_t region_id_limit = 0;
        std::vector<uint8_t> row_kind;       // FreshRegionRowKind per local row
        std::vector<uint32_t> region_tags;   // compact row memberships
        std::vector<uint32_t> region_row_off;
        // UINT16_MAX means absent; oversized indexes use the row predicate.
        std::vector<uint16_t> posting_slot;
        std::vector<FreshRegionPosting> postings;
        size_t posting_word_count{0};
        std::vector<uint64_t> posting_multi_bits;
    };

    static void build_dense_region_postings(
        FreshRegionShard& shard) noexcept {
        shard.posting_slot.clear();
        shard.postings.clear();
        shard.posting_multi_bits.clear();
        shard.posting_word_count = (shard.row_count + 63) / 64;
        if (shard.row_count == 0 || shard.row_count > UINT16_MAX ||
            shard.region_id_limit == 0 ||
            shard.posting_word_count == 0)
            return;
        try {
            shard.posting_slot.assign(shard.region_id_limit, UINT16_MAX);
            shard.postings.reserve(
                std::min<size_t>(shard.region_tags.size(), UINT16_MAX));
            if (shard.region_tags.size() >
                shard.posting_multi_bits.max_size() /
                    shard.posting_word_count)
                throw std::length_error(
                    "ANNchor M2 dense posting reserve overflow");
            shard.posting_multi_bits.reserve(
                std::min(shard.region_tags.size() / 2, shard.row_count) *
                shard.posting_word_count);
            for (size_t row = 0; row < shard.row_count; ++row) {
                const uint32_t b = shard.region_row_off[row];
                const uint32_t e = shard.region_row_off[row + 1];
                for (uint32_t p = b; p < e; ++p) {
                    const uint32_t region = shard.region_tags[p];
                    if (region >= shard.posting_slot.size()) continue;
                    uint16_t& slot = shard.posting_slot[region];
                    if (slot == UINT16_MAX) {
                        if (shard.postings.size() >= UINT16_MAX)
                            throw std::length_error(
                                "ANNchor M2 dense posting slot overflow");
                        slot = static_cast<uint16_t>(
                            shard.postings.size());
                        shard.postings.push_back(FreshRegionPosting{
                            static_cast<uint16_t>(row), UINT16_MAX});
                        continue;
                    }
                    FreshRegionPosting& posting = shard.postings[slot];
                    if (posting.multi == UINT16_MAX) {
                        const size_t multi_count =
                            shard.posting_multi_bits.size() /
                            shard.posting_word_count;
                        if (multi_count >= UINT16_MAX)
                            throw std::length_error(
                                "ANNchor M2 dense posting bitmap overflow");
                        posting.multi =
                            static_cast<uint16_t>(multi_count);
                        shard.posting_multi_bits.resize(
                            shard.posting_multi_bits.size() +
                                shard.posting_word_count,
                            uint64_t{0});
                        uint64_t* bits =
                            shard.posting_multi_bits.data() +
                            multi_count * shard.posting_word_count;
                        bits[posting.first_local >> 6] |=
                            uint64_t{1}
                            << (posting.first_local & 63u);
                    }
                    uint64_t* bits =
                        shard.posting_multi_bits.data() +
                        static_cast<size_t>(posting.multi) *
                            shard.posting_word_count;
                    bits[row >> 6] |=
                        uint64_t{1} << (row & 63u);
                }
            }
        } catch (...) {
            shard.posting_slot.clear();
            shard.postings.clear();
            shard.posting_multi_bits.clear();
            shard.posting_word_count = 0;
        }
    }

    // Use the directory only when row metadata is cheap relative to payload.
    bool dense_region_postings_worthwhile() const {
        return dim_ * sizeof(T) < size_t{2048};
    }

    struct FreshRegionShardView {
        std::shared_ptr<const FreshRegionShard> shard;
        // Live ordinals map to the contiguous range at flat_begin.
        uint32_t flat_begin{0};
        uint32_t local_begin{0};
        uint32_t live_count{0};
        // Empty for the common dense-local-range case. Materialized only when
        // commit-visible holes split the batch-local ordinals.
        std::vector<uint32_t> live_local;

        size_t size() const {
            return live_local.empty() ? static_cast<size_t>(live_count)
                                      : live_local.size();
        }
        uint32_t local_at(size_t pos) const {
            return live_local.empty()
                       ? local_begin + static_cast<uint32_t>(pos)
                       : live_local[pos];
        }
    };

    // Production uses row shards; tests also use the monolithic CSR oracle.
    struct FreshRegionCtx {
        size_t region_stride = 0;           // 1 + region_overlap_budget()
        std::vector<FreshRegionShardView> shard_views;
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
        std::vector<uint32_t> region_tags;  // compact memberships for CSR build
        std::vector<uint32_t> region_row_off;  // [Δ+1] offsets into region_tags
#endif
        size_t resolved = 0;  // # in-flight with a published region
        size_t provisional =
            0;  // # region-less carrying a precomputed provisional row
        // Sparse monolithic CSR arrays are retained only as a unit-test oracle.
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
        std::vector<uint32_t>
            region_csr_regions;                // [U] sorted active region ids
        std::vector<uint32_t> region_csr_off;  // [U+1] prefix offsets
        std::vector<uint32_t>
            region_csr_idx;  // in-flight indices bucketed by region
#endif
        std::vector<uint32_t> missing_idx;  // in-flight with no published region -> always scored (FN-safe)
        size_t region_id_limit = 0;  // captured region count
    };

    // Per-batch fresh-validation setup, shared read-only across both entry paths.
    // Owns every buffer behind the pointers; dtor drops the window pin (incl. unwind).
    struct FreshBatchSetup {
        bool fresh_on{false};
        bool collect_path{false};
        size_t wm{0};
        const TagT* inflight_ptr{nullptr};
        size_t inflight_count{0};
        const T* const* inflight_src_ptr{nullptr};
        const InflightRun* inflight_run_ptr{nullptr};
        size_t inflight_run_count{0};
        bool use_inflight_runs{false};
        bool query_filter_enabled{
            false};  // batch-entry snapshot; keeps the arm stable
        bool probe_on{false};  // collect probe outputs
        const FreshRegionCtx* shared_rg_ptr{
            nullptr};  // region index built once per batch (or from epoch snapshot); nullptr => filter off
        const uint32_t* inflight_rows_ptr{nullptr};  // test fallback
        std::vector<TagT> tags;
        std::vector<const T*> src;  // per-label in-flight-window slice ptrs
        std::vector<InflightRun> runs;  // batch-contiguous in-flight slices
        std::shared_ptr<const FreshEpochSnapshot> epoch_snap;
        FreshRegionCtx local_rg;  // lightweight local view on a snapshot race
        std::optional<annchor::CommitViewPin> commit_view_pin;
        annchor::SlideWindow<T>* window{nullptr};
        typename annchor::SlideWindow<T>::Hold hold{nullptr};
        FreshBatchSetup() = default;
        FreshBatchSetup(const FreshBatchSetup&) = delete;
        FreshBatchSetup& operator=(const FreshBatchSetup&) = delete;
        ~FreshBatchSetup() {
            if (window) window->release(hold);
        }
    };

    // One engaged coop batch. With pin_at_exec_start the first read to run
    // prepares the setup; every other read waits on start_mu until it is done.
    struct CoopBatch {
        ANNchor& owner;
        const size_t num_queries;
        const bool defer_pin;
        BatchSearchDiag* const diag;
        FreshBatchSetup setup;
        std::mutex start_mu;
        std::atomic<bool> started{false};
        size_t entry_wm{0};
        size_t exec_wm{0};
        std::chrono::steady_clock::time_point pin_t0{};
        std::optional<ReplaySum> replay_sum;  // diag only

        CoopBatch(ANNchor& o, size_t n, bool defer, BatchSearchDiag* d)
            : owner(o), num_queries(n), defer_pin(defer), diag(d) {
            if (diag) {
                entry_wm = owner.index_->getCommitViewLimit();
                replay_sum.emplace();
            }
        }
        void prepare() {
            owner.prepare_fresh_batch(setup, num_queries);
            if (diag) {
                pin_t0 = std::chrono::steady_clock::now();
                exec_wm = owner.index_->getCommitViewLimit();
            }
        }
        // Setup for a read about to run (diag: the first one marks execution start).
        const FreshBatchSetup& ready() {
            if ((defer_pin || diag) && !started.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(start_mu);
                if (!started.load(std::memory_order_relaxed)) {
                    if (defer_pin)
                        prepare();  // a throw leaves started unset: next read retries
                    else
                        exec_wm = owner.index_->getCommitViewLimit();
                    started.store(true, std::memory_order_release);
                }
            }
            return setup;
        }
    };

    static void fill_batch_diag(BatchSearchDiag& d, size_t entry_wm,
                                size_t exec_wm, size_t view_wm, bool deferred,
                                std::chrono::steady_clock::time_point pin_t0,
                                const ReplaySum& replay) {
        const bool has_view = view_wm != std::numeric_limits<size_t>::max();
        d.entry_wm = entry_wm;
        d.served_wm = has_view ? view_wm : 0;
        d.entry_to_exec_wm_advance = exec_wm > entry_wm ? exec_wm - entry_wm : 0;
        d.exec_start_wm_lag =
            (has_view && !deferred && exec_wm > view_wm) ? exec_wm - view_wm : 0;
        d.pin_hold_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - pin_t0)
                .count());
        d.scanned_records = replay.scanned_records.load(std::memory_order_relaxed);
        d.replayed_edges = replay.replayed_edges.load(std::memory_order_relaxed);
        d.replay_ns = replay.replay_ns.load(std::memory_order_relaxed);
    }

    // Capture the commit boundary + snapshot the in-flight set/slices under the
    // register mutex (none disappears before pinning). Epoch snapshot on fp match, else local build.
    void prepare_fresh_batch(FreshBatchSetup& s, size_t num_queries) {
        const bool snapshot_enabled = index_->isSnapshotEnabled();
        const bool fresh_validation_enabled =
            snapshot_enabled &&
            fresh_validation_enabled_.load(std::memory_order_acquire);
        const bool filter_enabled =
            region_filter_enabled_.load(std::memory_order_acquire);
        s.wm = snapshot_enabled ? 0 : std::numeric_limits<size_t>::max();
        s.window = &inflight_window_;
        size_t latest_wm = index_->getCurrentElementCount();
        if (fresh_validation_enabled && std::is_same<T, float>::value &&
            metric_ == METRIC_L2) {
            const bool want_region_view = filter_enabled;
            const size_t n = capture_fresh_batch(
                s, want_region_view, latest_wm);
            // Window is the sole in-flight source: merge only when on; disabled -> commit-only (not abort).
            s.fresh_on = (n > 0) && inflight_window_.enabled();
        } else if (snapshot_enabled) {
            s.commit_view_pin.emplace(index_->pinCurrentCommitView());
            s.wm = s.commit_view_pin->view_limit();
        }
        const FreshEpochSnapshot* es = s.epoch_snap.get();
        s.inflight_ptr = es ? (es->tags.empty() ? nullptr : es->tags.data())
                            : (s.tags.empty() ? nullptr : s.tags.data());
        s.inflight_src_ptr = es
            ? (es->src.empty() ? nullptr : es->src.data())
            : (s.src.empty() ? nullptr : s.src.data());
        s.inflight_count = es ? es->tags.size() : s.tags.size();
        const InflightRun* runs_data = es
            ? (es->runs.empty() ? nullptr : es->runs.data())
            : (s.runs.empty() ? nullptr : s.runs.data());
        const size_t runs_size = es ? es->runs.size() : s.runs.size();
        s.use_inflight_runs = inflight_runs_cover_inflight(
            runs_data, runs_size, s.inflight_count);
        s.inflight_run_ptr = s.use_inflight_runs ? runs_data : nullptr;
        s.inflight_run_count = s.use_inflight_runs ? runs_size : 0;
        const bool filter_gate_possible =
            filter_enabled && s.inflight_count >= region_filter_gate();
        if (s.fresh_on && filter_enabled)
            s.shared_rg_ptr = es ? &es->rg : &s.local_rg;
        if (s.fresh_on && filter_gate_possible) {
            // Gate phase-1 collection on the same predicate the filter uses (backlog >= gate);
            // below-gate brutes every query, so skipping collection is FN-free.
            s.collect_path =
                s.shared_rg_ptr && backlog_engages_filter(*s.shared_rg_ptr);
        }
        s.query_filter_enabled = filter_enabled && filter_gate_possible;
        s.probe_on = s.fresh_on && is_fresh_validation_probe_on();
    }

#ifdef ANNCHOR_ENABLE_TEST_HOOKS
    void test_pause_after_query_setup_if_armed() const {
        if (!test_pause_after_query_setup_blocked_.load(
                std::memory_order_acquire))
            return;
        test_pause_after_query_setup_entered_.store(true,
                                                     std::memory_order_release);
        while (test_pause_after_query_setup_blocked_.load(
            std::memory_order_acquire))
            std::this_thread::yield();
    }
    // Between batch entry and execution start (before the arena / the reads).
    void test_pause_before_exec_if_armed() const {
        if (!test_pause_before_exec_blocked_.load(std::memory_order_acquire))
            return;
        test_pause_before_exec_entered_.store(true, std::memory_order_release);
        while (test_pause_before_exec_blocked_.load(std::memory_order_acquire))
            std::this_thread::yield();
    }
#endif

    // Probe accumulators (fresh_validation_timing; _period = print cadence,
    // default 20k): split fresh cost into resolve vs brute and the opening walk.
    static std::atomic<uint64_t>& fresh_val_open_ns_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_open_evidence_ns_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_evidence_nodes_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_evidence_fallback_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_memberships_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_expanded_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_expansion_overflow_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }
    static std::atomic<uint64_t>& fresh_val_result_invariant_acc() {
        static std::atomic<uint64_t> v{0};
        return v;
    }

    void fresh_val_timing_accum(int64_t resolve_ns, int64_t fresh_ns, size_t delta,
                         size_t missing, size_t resolved, size_t provisional,
                         bool was_brute) const {
        static std::atomic<uint64_t> R{0}, F{0}, D{0}, M{0}, RES{0}, PROV{0},
            BR{0}, N{0};
        R.fetch_add(resolve_ns, std::memory_order_relaxed);
        F.fetch_add(fresh_ns, std::memory_order_relaxed);
        D.fetch_add(delta, std::memory_order_relaxed);
        M.fetch_add(missing, std::memory_order_relaxed);
        RES.fetch_add(resolved, std::memory_order_relaxed);
        PROV.fetch_add(provisional, std::memory_order_relaxed);
        BR.fetch_add(was_brute ? 1u : 0u, std::memory_order_relaxed);
        uint64_t n = N.fetch_add(1, std::memory_order_relaxed) + 1;
        const uint64_t period = cfg_.fresh_validation_timing_period
                                    ? cfg_.fresh_validation_timing_period
                                    : 20000ULL;
        if (n % period == 0) {
            uint64_t r = R.load(), f = F.load(), d = D.load(), m = M.load();
            uint64_t res = RES.load(), prov = PROV.load(), br = BR.load();
            std::fprintf(
                stderr,
                "FVTIMING q=%llu | resolve=%.1f us/q  fresh=%.1f us/q  "
                "openUs=%.1f  resolve/fresh=%.2f"
                " evidenceUs=%.1f evidenceNodes=%llu memberships=%llu"
                " expandedN=%llu"
                " evidenceFallback=%llu expansionOverflow=%llu"
                " resultInvariant=%llu"
                " | brute=%.1f%% meanDelta=%llu meanMissing=%llu"
                " meanResolved=%llu meanProvisional=%llu "
                "meanGateBacklog=%llu\n",
                (unsigned long long)n, (double)r / n / 1000.0,
                (double)f / n / 1000.0,
                (double)fresh_val_open_ns_acc().load(std::memory_order_relaxed) /
                    (double)n / 1000.0,
                f ? (double)r / (double)f : 0.0,
                (double)fresh_val_open_evidence_ns_acc().load(
                    std::memory_order_relaxed) /
                    (double)n / 1000.0,
                (unsigned long long)(fresh_val_evidence_nodes_acc().load(
                                         std::memory_order_relaxed) /
                                     n),
                (unsigned long long)(fresh_val_memberships_acc().load(
                                         std::memory_order_relaxed) /
                                     n),
                (unsigned long long)(fresh_val_expanded_acc().load(
                                         std::memory_order_relaxed) /
                                     n),
                (unsigned long long)fresh_val_evidence_fallback_acc().load(
                    std::memory_order_relaxed),
                (unsigned long long)fresh_val_expansion_overflow_acc().load(
                    std::memory_order_relaxed),
                (unsigned long long)fresh_val_result_invariant_acc().load(
                    std::memory_order_relaxed),
                (double)br * 100.0 / (double)n, (unsigned long long)(d / n),
                (unsigned long long)(m / n), (unsigned long long)(res / n),
                (unsigned long long)(prov / n),
                (unsigned long long)((res + prov) / n));
        }
    }

    void fresh_val_shard_build_accum(int64_t build_ns, size_t rows,
                                     bool final) const {
        static std::atomic<uint64_t> NS{0}, ROWS{0}, N{0}, FINAL{0};
        NS.fetch_add(build_ns, std::memory_order_relaxed);
        ROWS.fetch_add(rows, std::memory_order_relaxed);
        FINAL.fetch_add(final ? 1u : 0u, std::memory_order_relaxed);
        const uint64_t n = N.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % 200 == 0)
            std::fprintf(
                stderr,
                "FVSHARD builds=%llu final=%llu | build=%.1f us/build "
                "rows=%.1f/build ns/row=%.1f\n",
                (unsigned long long)n,
                (unsigned long long)FINAL.load(std::memory_order_relaxed),
                (double)NS.load(std::memory_order_relaxed) / n / 1000.0,
                (double)ROWS.load(std::memory_order_relaxed) / n,
                ROWS.load(std::memory_order_relaxed)
                    ? (double)NS.load(std::memory_order_relaxed) /
                          ROWS.load(std::memory_order_relaxed)
                    : 0.0);
    }

    void fresh_val_view_build_accum(int64_t build_ns, size_t rows) const {
        static std::atomic<uint64_t> NS{0}, ROWS{0}, N{0};
        NS.fetch_add(build_ns, std::memory_order_relaxed);
        ROWS.fetch_add(rows, std::memory_order_relaxed);
        const uint64_t n = N.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % 200 == 0)
            std::fprintf(
                stderr,
                "FVVIEW builds=%llu | build=%.1f us/build rows=%.1f/build "
                "ns/row=%.1f\n",
                (unsigned long long)n,
                (double)NS.load(std::memory_order_relaxed) / n / 1000.0,
                (double)ROWS.load(std::memory_order_relaxed) / n,
                ROWS.load(std::memory_order_relaxed)
                    ? (double)NS.load(std::memory_order_relaxed) /
                          ROWS.load(std::memory_order_relaxed)
                    : 0.0);
    }

    // Build a provisional shard, or a final shard when final_ids is set.
    std::shared_ptr<const FreshRegionShard> build_batch_region_shard(
        size_t row_count, const annchor::tableint* final_ids,
        const uint32_t* provisional_rows,
        const FreshRegionShard* provisional_shard = nullptr) const {
        auto sh = std::make_shared<FreshRegionShard>();
        sh->row_count = row_count;
        if (provisional_rows) {
            sh->region_stride = std::max<size_t>(
                1 + region_overlap_budget(), provisional_row_stride());
        } else if (provisional_shard) {
            sh->region_stride = provisional_shard->region_stride;
        } else {
            sh->region_stride = 1 + region_overlap_budget();
        }
        const size_t R = region_count_.load(std::memory_order_acquire);
        sh->region_id_limit = R;
        sh->row_kind.assign(
            row_count, static_cast<uint8_t>(FreshRegionRowKind::kMissing));
        sh->region_row_off.resize(row_count + 1, 0u);
        if (row_count == 0 || sh->region_stride == 0) return sh;
        if (row_count > sh->region_tags.max_size() / sh->region_stride)
            throw std::length_error(
                "ANNchor M2 shard region row reserve overflow");
        sh->region_tags.reserve(row_count * sh->region_stride);

        for (size_t row = 0; row < row_count; ++row) {
            if (sh->region_tags.size() >
                std::numeric_limits<uint32_t>::max())
                throw std::overflow_error(
                    "ANNchor M2 shard row offset overflow");
            sh->region_row_off[row] =
                static_cast<uint32_t>(sh->region_tags.size());
            bool has_region = false;
            auto push_region = [&](uint32_t rr) {
                if (rr >= R) return;
                const uint32_t row_begin = sh->region_row_off[row];
                for (size_t p = row_begin; p < sh->region_tags.size(); ++p)
                    if (sh->region_tags[p] == rr) return;
                sh->region_tags.push_back(rr);
                has_region = true;
            };

            if (final_ids) {
                const annchor::tableint iid = final_ids[row];
                if (iid != kUnassignedInternalId &&
                    static_cast<size_t>(iid) < node_anchor_.size() &&
                    node_anchor_[iid].load(std::memory_order_acquire) !=
                        kNoRegion) {
                    const RegionSet& regs = node_regions_[iid];
                    for (size_t p = 0;
                         p < regs.size() && p < sh->region_stride; ++p)
                        push_region(regs[p]);
                    if (has_region)
                        sh->row_kind[row] = static_cast<uint8_t>(
                            FreshRegionRowKind::kResolved);
                }
            }

            if (!has_region && provisional_rows) {
                const uint32_t* src =
                    provisional_rows + row * provisional_row_stride();
                for (size_t p = 0;
                     p < provisional_row_stride() &&
                     sh->region_tags.size() - sh->region_row_off[row] <
                         sh->region_stride;
                     ++p) {
                    if (src[p] == kNoRegion) break;
                    push_region(src[p]);
                }
            } else if (!has_region && provisional_shard &&
                       row + 1 < provisional_shard->region_row_off.size()) {
                const uint32_t b = provisional_shard->region_row_off[row];
                const uint32_t e = provisional_shard->region_row_off[row + 1];
                for (uint32_t p = b;
                     p < e && sh->region_tags.size() -
                                      sh->region_row_off[row] <
                                  sh->region_stride;
                     ++p)
                    push_region(provisional_shard->region_tags[p]);
            }
            if (has_region &&
                sh->row_kind[row] ==
                    static_cast<uint8_t>(FreshRegionRowKind::kMissing))
                sh->row_kind[row] = static_cast<uint8_t>(
                    FreshRegionRowKind::kProvisional);
            if (sh->region_tags.size() >
                std::numeric_limits<uint32_t>::max())
                throw std::overflow_error(
                    "ANNchor M2 shard row offset overflow");
            sh->region_row_off[row + 1] =
                static_cast<uint32_t>(sh->region_tags.size());
        }

        if (dense_region_postings_worthwhile())
            build_dense_region_postings(*sh);

        return sh;
    }

#ifdef ANNCHOR_ENABLE_TEST_HOOKS
    FreshRegionCtx resolve_query_regions(
        const TagT* inflight_tags, size_t inflight_count,
        const uint32_t* inflight_rows = nullptr) const {
        FreshRegionCtx rg;
        // Stride = widest membership row: resolved set (1+overlap) or a provisional row.
        // Keyed off the collected rows pointer, not a fresh load (a mid-run toggle would truncate).
        rg.region_stride = inflight_rows
                               ? std::max<size_t>(1 + region_overlap_budget(),
                                                  provisional_row_stride())
                               : 1 + region_overlap_budget();
        build_region_index(inflight_tags, inflight_count, rg, inflight_rows);
        return rg;
    }

    // Sort active region ids, prefix-sum counts, scatter each in-flight point into
    // region_csr_idx. Sparse layout avoids O(global-region-count) work when Δ is small.
    void scatter_csr(FreshRegionCtx& sh, size_t inflight_count,
                     const std::vector<uint32_t>& slot_stamp,
                     std::vector<uint32_t>& slot_lookup,
                     uint32_t slot_epoch) const {
        const size_t U = sh.region_csr_regions.size();
        if (U == 0) {
            sh.region_csr_off.resize(1);
            sh.region_csr_off[0] = 0u;
            sh.region_csr_idx.clear();
            return;
        }

        bool active_regions_sorted = true;
        for (size_t i = 1; i < U; ++i) {
            if (sh.region_csr_regions[i] < sh.region_csr_regions[i - 1]) {
                active_regions_sorted = false;
                break;
            }
        }
        sh.region_csr_off.resize(U + 1);
        if (active_regions_sorted) {
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
            test_fresh_val_sorted_csr_fast_path_hits_.fetch_add(
                1, std::memory_order_relaxed);
#endif
            uint32_t prefix = 0u;
            for (size_t i = 0; i < U; ++i) {
                const uint32_t count = sh.region_csr_off[i];
                sh.region_csr_off[i] = prefix;
                if (count > std::numeric_limits<uint32_t>::max() - prefix)
                    throw std::overflow_error(
                        "ANNchor M2 sparse CSR prefix overflow");
                prefix += count;
            }
            sh.region_csr_off[U] = prefix;
        } else {
            thread_local std::vector<std::pair<uint32_t, uint32_t>>
                region_counts;
            region_counts.resize(U);
            for (size_t i = 0; i < U; ++i) {
                region_counts[i] = {sh.region_csr_regions[i],
                                    sh.region_csr_off[i]};
            }
            std::sort(region_counts.begin(), region_counts.begin() + U);

            sh.region_csr_regions.resize(U);
            sh.region_csr_off[0] = 0u;
            for (size_t i = 0; i < U; ++i) {
                sh.region_csr_regions[i] = region_counts[i].first;
                if (region_counts[i].second >
                    std::numeric_limits<uint32_t>::max() - sh.region_csr_off[i])
                    throw std::overflow_error(
                        "ANNchor M2 sparse CSR prefix overflow");
                sh.region_csr_off[i + 1] =
                    sh.region_csr_off[i] + region_counts[i].second;
            }
        }
        sh.region_csr_idx.resize(sh.region_csr_off[U]);

        // Reuse build_region_index's touched-region lookup, not a second global-sized table.
        for (size_t i = 0; i < U; ++i) {
            const uint32_t rr = sh.region_csr_regions[i];
            slot_lookup[rr] = static_cast<uint32_t>(i);
        }

        // running cursor per active region (thread_local to avoid an alloc/batch)
        thread_local std::vector<uint32_t> cursor;
        if (cursor.size() < U) cursor.resize(U);
        for (size_t i = 0; i < U; ++i) cursor[i] = sh.region_csr_off[i];
        for (size_t inflight_idx = 0; inflight_idx < inflight_count;
             ++inflight_idx) {
            const uint32_t b = sh.region_row_off[inflight_idx];
            const uint32_t e = sh.region_row_off[inflight_idx + 1];
            for (uint32_t j = b; j < e; ++j) {
                const uint32_t rr = sh.region_tags[j];
                if (slot_stamp[rr] != slot_epoch)
                    throw std::logic_error(
                        "ANNchor M2 sparse CSR slot missing");
                const uint32_t slot = slot_lookup[rr];
                sh.region_csr_idx[cursor[slot]++] =
                    static_cast<uint32_t>(inflight_idx);
            }
        }
    }
#endif

    size_t region_filter_gate() const {
        return region_filter_gate_;
    }

    // The one filter gate: region-carrying backlog (resolved + provisional) >= threshold; below it queries brute.
    bool backlog_engages_filter(const FreshRegionCtx& sh) const {
        return sh.resolved + sh.provisional >= region_filter_gate();
    }

#ifdef ANNCHOR_ENABLE_TEST_HOOKS
    // Build the monolithic differential-test oracle.
    void build_region_index(const TagT* inflight_tags, size_t inflight_count,
                            FreshRegionCtx& sh,
                            const uint32_t* inflight_rows = nullptr) const {
        const size_t stride = sh.region_stride;
        sh.region_tags.clear();
        sh.region_row_off.resize(inflight_count + 1);
        sh.region_csr_regions.clear();
        sh.region_csr_off.clear();
        sh.region_csr_idx.clear();
        sh.missing_idx.clear();
        sh.provisional = 0;
        sh.region_id_limit = 0;
        if (stride == 0) {
            std::fill(sh.region_row_off.begin(), sh.region_row_off.end(), 0u);
            sh.resolved = 0;
            return;
        }
        if (inflight_count > sh.region_tags.max_size() / stride)
            throw std::length_error(
                "ANNchor M2 compact region row reserve overflow");
        sh.region_tags.reserve(inflight_count * stride);
        // Index a point under EVERY membership region (anchor + overlaps), so the
        // filter is FN-equivalent to "score if ANY membership is open".
        const size_t R = region_count_.load(std::memory_order_acquire);
        sh.region_id_limit = R;

        // Sparse counting map: dense stamp/slot vectors never cleared per batch; only touched regions get a live slot.
        thread_local std::vector<uint32_t> count_slot_stamp;
        thread_local std::vector<uint32_t> count_slot_lookup;
        thread_local uint32_t count_slot_epoch = 0;
        if (count_slot_stamp.size() < R) {
            count_slot_stamp.resize(R, 0u);
            count_slot_lookup.resize(R, 0u);
        }
        ++count_slot_epoch;
        if (count_slot_epoch == 0) {
            std::fill(count_slot_stamp.begin(), count_slot_stamp.end(), 0u);
            ++count_slot_epoch;
        }

        // Resolve ids first so both loops share the prefetch pipeline.
        constexpr size_t kBuildPf = 16;
        thread_local std::vector<uint32_t> resolved_iid;
        resolved_iid.resize(inflight_count);
        for (size_t i = 0; i < inflight_count; ++i) {
            if (i + kBuildPf < inflight_count) {
                const uint64_t t =
                    static_cast<uint64_t>(inflight_tags[i + kBuildPf]);
                if (t < label_to_id_cache_.size())
                    __builtin_prefetch(&label_to_id_cache_[t], 0, 2);
            }
            annchor::tableint iid;
            resolved_iid[i] =
                label_to_internal_cached(inflight_tags[i], iid)
                    ? static_cast<uint32_t>(iid)
                    : kNoRegion;
        }
        // pass1: resolve regions, count per-region occupancy, collect region-less.
        size_t resolved = 0;
        for (size_t inflight_idx = 0; inflight_idx < inflight_count;
             ++inflight_idx) {
            if (inflight_idx + kBuildPf < inflight_count) {
                const uint32_t pid = resolved_iid[inflight_idx + kBuildPf];
                if (pid != kNoRegion &&
                    static_cast<size_t>(pid) < node_anchor_.size()) {
                    __builtin_prefetch(&node_anchor_[pid], 0, 2);
                    __builtin_prefetch(&node_regions_[pid], 0, 2);
                }
            }
            bool has_region = false;
            if (sh.region_tags.size() > std::numeric_limits<uint32_t>::max())
                throw std::overflow_error(
                    "ANNchor M2 compact region row offset overflow");
            sh.region_row_off[inflight_idx] =
                static_cast<uint32_t>(sh.region_tags.size());
            auto push_row_region = [&](uint32_t rr) {
                if (rr >= R) return;
                if (count_slot_stamp[rr] != count_slot_epoch) {
                    if (sh.region_csr_regions.size() >=
                        std::numeric_limits<uint32_t>::max())
                        throw std::overflow_error(
                            "ANNchor M2 sparse CSR slot overflow");
                    count_slot_stamp[rr] = count_slot_epoch;
                    count_slot_lookup[rr] =
                        static_cast<uint32_t>(sh.region_csr_regions.size());
                    sh.region_csr_regions.push_back(rr);
                    sh.region_csr_off.push_back(
                        0u);  // count, prefix-summed later
                }
                if (sh.region_csr_off[count_slot_lookup[rr]] ==
                    std::numeric_limits<uint32_t>::max())
                    throw std::overflow_error(
                        "ANNchor M2 sparse CSR count overflow");
                ++sh.region_csr_off[count_slot_lookup[rr]];
                sh.region_tags.push_back(rr);
                has_region = true;
            };
            const uint32_t iid = resolved_iid[inflight_idx];
            if (iid != kNoRegion &&
                static_cast<size_t>(iid) < node_anchor_.size() &&
                node_anchor_[iid].load(std::memory_order_acquire) !=
                    kNoRegion) {
                const RegionSet& m = node_regions_[iid];
                if (!m.empty()) {
                    // RegionSet rows are unique when published: no per-region duplicate scan here.
                    const auto& regs = m;
                    for (size_t srr = 0; srr < regs.size() && srr < stride;
                         ++srr)
                        push_row_region(regs[srr]);
                    if (has_region) ++resolved;
                }
            }
            if (!has_region && inflight_rows) {
                // Provisional-row path: copy the ordinal-cut row (no graph walk); empty row -> missing.
                const uint32_t* src_row =
                    inflight_rows + inflight_idx * provisional_row_stride();
                size_t w = 0;
                for (size_t s = 0; s < provisional_row_stride() && w < stride;
                     ++s) {
                    const uint32_t rr = src_row[s];
                    if (rr == kNoRegion) break;  // kNoRegion-padded tail
                    const size_t before = sh.region_tags.size();
                    // Provisional rows are precomputed unique and kNoRegion-padded.
                    push_row_region(
                        rr);  // ignores regions outside this CSR snapshot
                    if (sh.region_tags.size() != before) ++w;
                }
                if (has_region) ++sh.provisional;
            }
            if (!has_region)
                sh.missing_idx.push_back(
                    (uint32_t)inflight_idx);  // region-less -> always score
            if (sh.region_tags.size() > std::numeric_limits<uint32_t>::max())
                throw std::overflow_error(
                    "ANNchor M2 compact region row offset overflow");
            sh.region_row_off[inflight_idx + 1] =
                static_cast<uint32_t>(sh.region_tags.size());
        }
        sh.resolved = resolved;
        // Bench debug (debug_rows): per-build backlog split resolved/provisional/missing + gate state.
        if (cfg_.debug_rows) {
            static std::atomic<uint64_t> dbg_n{0};
            if ((dbg_n.fetch_add(1, std::memory_order_relaxed) & 63) == 0)
                std::fprintf(stderr,
                             "[rows] n=%zu resolved=%zu prov=%zu missing=%zu "
                             "rows=%s gate=%s cut=%.3f\n",
                             inflight_count, sh.resolved, sh.provisional,
                             sh.missing_idx.size(),
                             inflight_rows ? "yes" : "no",
                             backlog_engages_filter(sh) ? "OPEN" : "closed",
                             cut_fraction());
        }
        // pass2: build the CSR only when the filter engages (else every query brutes).
        if (backlog_engages_filter(sh))
            scatter_csr(sh, inflight_count, count_slot_stamp, count_slot_lookup,
                        count_slot_epoch);
    }
#endif

    // Merge one query: brute scans all fresh rows; filter opens rows from the
    // committed search evidence. Missing memberships are exact-scored.
    void fresh_validation(
        const T* query, MergeHeap& top, const FreshRegionCtx& rg,
        const TagT* inflight_tags, size_t inflight_count,
        const T* const* inflight_src, size_t k, TagT* out_row,
        const std::vector<annchor::tableint>* result_ids_hint = nullptr,
        std::vector<TagT>* admitted_out = nullptr,
        bool* was_brute_out = nullptr,
        const InflightRun* inflight_runs = nullptr,
        size_t inflight_run_count = 0, bool use_run_vectors = false,
        bool filter_enabled = true,
        const annchor::M2SearchResultIds* search_results = nullptr) {
        // Per-query arm: final committed results dynamically select region rows.
        const size_t stride = rg.region_stride;
        // Filter only when the region-carrying backlog clears the gate; else brute.
        const bool eligible = !top.empty() && stride > 0 && filter_enabled &&
                              backlog_engages_filter(rg);

        // Materialize open-set scratch only for filter queries with a non-empty active CSR; others skip the setup.
        const bool filter_arm_q =
            eligible && (rg.resolved + rg.provisional) >
                            0;  // > 0 only bites at threshold 0
        // Batch scoring only when the kernel is the AVX512 16-lane variant (or its
        // residuals wrapper): the batch twin is bit-identical, so FN is unchanged.
        bool batch8_ok = false;
#if defined(USE_AVX512)
        using Batch8Fn =
            void (*)(const void*, const void* const*, const void*, float*);
        Batch8Fn batch8 = nullptr;
        if constexpr (std::is_same<T, float>::value) {
            if (index_->fstdistfunc_ == annchor::L2SqrSIMD16ExtAVX512)
                batch8 = annchor::L2SqrSIMD16ExtAVX512Batch8;
            else if (index_->fstdistfunc_ == annchor::L2SqrSIMD16ExtResiduals &&
                     annchor::L2SqrSIMD16Ext == annchor::L2SqrSIMD16ExtAVX512)
                batch8 = annchor::L2SqrSIMD16ExtResidualsAVX512Batch8;
            batch8_ok = (batch8 != nullptr);
        }
#endif
        const bool fv_open_timing = cfg_.fresh_validation_timing;
        std::chrono::steady_clock::time_point open_t0;
        if (fv_open_timing && filter_arm_q)
            open_t0 = std::chrono::steady_clock::now();
        std::vector<uint64_t>* open_region_bits_q = nullptr;
        const std::vector<uint32_t>* open_region_ids_q = nullptr;
        bool force_brute_open = false;
        bool result_invariant_failure = false;
        if (filter_arm_q) {
            const std::vector<annchor::tableint>* result_ids =
                search_results ? &search_results->ids : result_ids_hint;
            if ((search_results && !search_results->complete) ||
                !result_ids || result_ids->empty() ||
                result_ids->size() != top.size() ||
                (search_results && search_results->expanded_ids.empty()))
                force_brute_open = true;
            bool has_region_rows = false;
            for (const auto& view : rg.shard_views) {
                if (view.shard && !view.shard->region_tags.empty()) {
                    has_region_rows = true;
                    break;
                }
            }
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
            if (!has_region_rows)
                test_fresh_val_empty_csr_open_skip_hits_.fetch_add(
                    1, std::memory_order_relaxed);
#endif
            if (!has_region_rows || rg.region_id_limit == 0)
                force_brute_open = true;
            if (!force_brute_open && has_region_rows &&
                rg.region_id_limit != 0) {
                thread_local std::vector<uint64_t> open_region_bits_storage;
                auto& open_region_bits = open_region_bits_storage;
                thread_local std::vector<uint32_t> open_region_ids_storage;
                auto& open_region_ids = open_region_ids_storage;
                const bool use_dense_postings =
                    dense_region_postings_worthwhile();
                if (use_dense_postings) open_region_ids.clear();
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                test_fresh_val_open_scratch_init_hits_.fetch_add(
                    1, std::memory_order_relaxed);
#endif
                const size_t open_region_words =
                    (rg.region_id_limit + 63) / 64;
                if (open_region_bits.size() < open_region_words)
                    open_region_bits.resize(open_region_words, uint64_t{0});
                std::fill(open_region_bits.begin(),
                          open_region_bits.begin() + open_region_words,
                          uint64_t{0});
                bool has_open_region = false;
                auto mark = [&](uint32_t r) {
                    if (r == UINT32_MAX || r >= rg.region_id_limit) return;
                    uint64_t& word = open_region_bits[r >> 6];
                    const uint64_t bit = uint64_t{1} << (r & 63u);
                    if ((word & bit) == 0) {
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                        test_fresh_val_open_region_marks_.fetch_add(
                            1, std::memory_order_relaxed);
#endif
                        word |= bit;
                        if (use_dense_postings) open_region_ids.push_back(r);
                        has_open_region = true;
                    }
                };
                std::chrono::steady_clock::time_point evidence_t0;
                if (fv_open_timing) evidence_t0 = std::chrono::steady_clock::now();
                size_t memberships = 0;
                size_t evidence_nodes = 0;
                const size_t elem_count = index_->getCurrentElementCount();
                thread_local std::vector<uint8_t> result_seen;
                result_seen.assign(result_ids->size(), uint8_t{0});
                auto mark_node_memberships =
                    [&](annchor::tableint id, bool require_published,
                        bool require_snapshot_region) -> bool {
                    if (static_cast<size_t>(id) >= node_anchor_.size())
                        return false;
                    const uint32_t anchor =
                        node_anchor_[id].load(std::memory_order_acquire);
                    if (anchor == kNoRegion) return !require_published;
                    const RegionSet& regions = node_regions_[id];
                    if (regions.empty() ||
                        regions.size() > kMaxRegionMembership ||
                        regions[0] != anchor)
                        return false;
                    ++evidence_nodes;
                    for (uint32_t region : regions) {
                        if (region >= rg.region_id_limit) {
                            if (require_snapshot_region) return false;
                            continue;
                        }
                        mark(region);
                        ++memberships;
                    }
                    return true;
                };
                for (size_t result_i = 0; result_i < result_ids->size();
                     ++result_i) {
                    const annchor::tableint id = (*result_ids)[result_i];
                    if (search_results &&
                        (static_cast<size_t>(id) >= elem_count ||
                         !index_->insertion_complete_[id].load(
                             std::memory_order_acquire))) {
                        force_brute_open = true;
                        break;
                    }
                    for (size_t prev = 0; prev < result_i; ++prev) {
                        if ((*result_ids)[prev] == id) {
                            force_brute_open = true;
                            break;
                        }
                    }
                    if (force_brute_open) break;
                    // Reject results outside the captured region universe.
                    if (!mark_node_memberships(
                            id, /*require_published=*/true,
                            /*require_snapshot_region=*/true)) {
                        force_brute_open = true;
                        break;
                    }
                }
                // Reuse nodes already expanded by this HNSW search.
                if (!force_brute_open && search_results) {
                    for (annchor::tableint expanded :
                         search_results->expanded_ids) {
                        bool is_result = false;
                        for (size_t result_i = 0;
                             result_i < result_ids->size(); ++result_i) {
                            if ((*result_ids)[result_i] != expanded) continue;
                            result_seen[result_i] = 1;
                            is_result = true;
                            break;
                        }
                        if (is_result) continue;
                        if (static_cast<size_t>(expanded) >= elem_count ||
                            !index_->insertion_complete_[expanded].load(
                                std::memory_order_acquire) ||
                            !mark_node_memberships(
                                expanded, /*require_published=*/false,
                                /*require_snapshot_region=*/false)) {
                            force_brute_open = true;
                            break;
                        }
                    }
                    if (!force_brute_open &&
                        std::find(result_seen.begin(), result_seen.end(),
                                  uint8_t{0}) != result_seen.end()) {
                        result_invariant_failure = true;
                        force_brute_open = true;
                    }
                }
                if (fv_open_timing) {
                    fresh_val_open_evidence_ns_acc().fetch_add(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - evidence_t0)
                            .count(),
                        std::memory_order_relaxed);
                    fresh_val_evidence_nodes_acc().fetch_add(
                        evidence_nodes, std::memory_order_relaxed);
                    fresh_val_memberships_acc().fetch_add(
                        memberships, std::memory_order_relaxed);
                    if (search_results)
                        fresh_val_expanded_acc().fetch_add(
                            search_results->expanded_ids.size(),
                            std::memory_order_relaxed);
                }
                if (!has_open_region) force_brute_open = true;
                if (!force_brute_open) {
                    open_region_bits_q = &open_region_bits;
                    if (use_dense_postings)
                        open_region_ids_q = &open_region_ids;
                }
            }
        }
        if (force_brute_open) {
            fresh_val_evidence_fallback_acc().fetch_add(
                1, std::memory_order_relaxed);
            if (search_results && search_results->expansion_overflow)
                fresh_val_expansion_overflow_acc().fetch_add(
                    1, std::memory_order_relaxed);
            if (result_invariant_failure)
                fresh_val_result_invariant_acc().fetch_add(
                    1, std::memory_order_relaxed);
        }

        auto inflight_vec_at = [&](uint32_t inflight_idx,
                                   size_t& run_cursor) -> const T* {
            const size_t idx = static_cast<size_t>(inflight_idx);
            if (idx >= inflight_count) inflight_window_miss_abort();
            if (use_run_vectors) {
                while (run_cursor < inflight_run_count) {
                    const InflightRun& run = inflight_runs[run_cursor];
                    const size_t begin = static_cast<size_t>(run.begin);
                    const size_t end = begin + static_cast<size_t>(run.count);
                    if (idx < end) {
                        if (idx < begin) inflight_window_miss_abort();
                        return run.base + (idx - begin) * dim_;
                    }
                    ++run_cursor;
                }
                inflight_window_miss_abort();
            }
            if (!inflight_src || !inflight_src[idx])
                inflight_window_miss_abort();
            return inflight_src[idx];
        };

        if (fv_open_timing && filter_arm_q)
            fresh_val_open_ns_acc().fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - open_t0)
                    .count(),
                std::memory_order_relaxed);
        bool audit_q =
            false;  // sampled FN audit
        auto score_all_inflight = [&]() {
            if (use_run_vectors) {
                for (size_t r = 0; r < inflight_run_count; ++r) {
                    const InflightRun& run = inflight_runs[r];
                    uint32_t off = 0;
#if defined(USE_AVX512)
                    if (batch8) {
                        // Contiguous run: eight sequential rows per call.
                        const void* rows[8];
                        float d8[8];
                        for (; off + 8 <= run.count; off += 8) {
                            for (int j = 0; j < 8; ++j)
                                rows[j] = run.base +
                                          static_cast<size_t>(off + j) * dim_;
                            batch8(query, rows, index_->dist_func_param_, d8);
                            for (int j = 0; j < 8; ++j)
                                admit_scored(
                                    static_cast<T>(d8[j]),
                                    inflight_tags
                                        [static_cast<size_t>(run.begin) + off +
                                         j],
                                    k, top);
                        }
                    }
#endif
                    for (; off < run.count; ++off) {
                        const size_t inflight_idx =
                            static_cast<size_t>(run.begin) + off;
                        admit_scored(
                            index_->fstdistfunc_(
                                query,
                                run.base + static_cast<size_t>(off) * dim_,
                                index_->dist_func_param_),
                            inflight_tags[inflight_idx], k, top);
                    }
                }
                return;
            }
            size_t inflight_idx = 0;
#if defined(USE_AVX512)
            if (batch8) {
                const void* rows[8];
                float d8[8];
                for (; inflight_idx + 8 <= inflight_count; inflight_idx += 8) {
                    for (int j = 0; j < 8; ++j) {
                        const T* pv = inflight_src
                                          ? inflight_src[inflight_idx + j]
                                          : nullptr;
                        if (!pv) inflight_window_miss_abort();
                        rows[j] = pv;
                    }
                    batch8(query, rows, index_->dist_func_param_, d8);
                    for (int j = 0; j < 8; ++j)
                        admit_scored(static_cast<T>(d8[j]),
                                     inflight_tags[inflight_idx + j], k, top);
                }
            }
#endif
            for (; inflight_idx < inflight_count; ++inflight_idx) {
                if (!inflight_src || !inflight_src[inflight_idx])
                    inflight_window_miss_abort();
                admit_scored(
                    index_->fstdistfunc_(query, inflight_src[inflight_idx],
                                         index_->dist_func_param_),
                    inflight_tags[inflight_idx], k, top);
            }
        };

        if (!filter_arm_q || force_brute_open) {
            if (was_brute_out) *was_brute_out = true;
            score_all_inflight();
        } else {
            constexpr size_t kTinySurvivorMax = 64;
            // FILTER score (inverted postings, epoch-based stamp). Survivors = MISSING +
            // opened active-CSR postings. The engaged filter uses this candidate set directly.
            auto consider_inflight = [&](uint32_t inflight_idx,
                                         size_t& run_cursor) {
                if (admitted_out)
                    admitted_out->push_back(inflight_tags[inflight_idx]);
                const T* vec = inflight_vec_at(inflight_idx, run_cursor);
                admit_scored(
                    index_->fstdistfunc_(query, vec, index_->dist_func_param_),
                    inflight_tags[inflight_idx], k, top);
            };
            // Batched consider_inflight over an ascending index span: same set, order, distances as per-point.
            auto consider_span_batched = [&](const uint32_t* idxs, size_t n,
                                             size_t& run_cursor) {
                size_t i = 0;
#if defined(USE_AVX512)
                if (batch8) {
                    const void* rows[8];
                    float d8[8];
                    for (; i + 8 <= n; i += 8) {
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t idx = idxs[i + j];
                            if (admitted_out)
                                admitted_out->push_back(inflight_tags[idx]);
                            rows[j] = inflight_vec_at(idx, run_cursor);
                        }
                        batch8(query, rows, index_->dist_func_param_, d8);
                        for (int j = 0; j < 8; ++j)
                            admit_scored(static_cast<T>(d8[j]),
                                         inflight_tags[idxs[i + j]], k, top);
                    }
                }
#endif
                for (; i < n; ++i) consider_inflight(idxs[i], run_cursor);
            };
            auto maybe_enable_audit = [&]() {
                // audit_every pins the sampling period (1 = every filter query).
                const uint32_t every =
                    cfg_.audit_every
                        ? cfg_.audit_every
                        : (audit_holds_.load(std::memory_order_relaxed) < 2
                               ? kAuditEveryFast
                               : kAuditEvery);
                audit_q = (audit_tick_.fetch_add(1, std::memory_order_relaxed) %
                           every) == 0;
            };
            auto score_inflight_direct = [&](uint32_t inflight_idx) {
                if (admitted_out)
                    admitted_out->push_back(inflight_tags[inflight_idx]);
                if (static_cast<size_t>(inflight_idx) >= inflight_count ||
                    !inflight_src || !inflight_src[inflight_idx])
                    inflight_window_miss_abort();
                admit_scored(
                    index_->fstdistfunc_(query, inflight_src[inflight_idx],
                                         index_->dist_func_param_),
                    inflight_tags[inflight_idx], k, top);
            };
            const size_t missing_count = rg.missing_idx.size();
            auto score_missing = [&]() {
                if (missing_count == 0) return;
                if (inflight_src && missing_count <= kTinySurvivorMax) {
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                    test_fresh_val_tiny_missing_direct_hits_.fetch_add(
                        1, std::memory_order_relaxed);
#endif
                    for (uint32_t inflight_idx : rg.missing_idx)
                        score_inflight_direct(inflight_idx);
                    return;
                }
                size_t missing_run_cursor = 0;
                consider_span_batched(rg.missing_idx.data(),
                                      rg.missing_idx.size(),
                                      missing_run_cursor);
            };
            thread_local std::vector<uint32_t> survivors;
            survivors.clear();
            thread_local std::vector<uint64_t> shard_candidate_bits;
            // Probe opened regions against each immutable shard.
            if (open_region_bits_q) {
                for (const FreshRegionShardView& view : rg.shard_views) {
                    if (!view.shard) continue;
                    const FreshRegionShard& shard = *view.shard;
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                    test_fresh_val_row_stream_selects_.fetch_add(
                        1, std::memory_order_relaxed);
#endif
                    const size_t live_count = view.size();
                    auto scan_row = [&](uint32_t local, uint32_t flat) {
                        const uint32_t b = shard.region_row_off[local];
                        const uint32_t e = shard.region_row_off[local + 1];
                        for (uint32_t p = b; p < e; ++p) {
                            const uint32_t rr = shard.region_tags[p];
                            if (rr < rg.region_id_limit &&
                                ((*open_region_bits_q)[rr >> 6] &
                                 (uint64_t{1} << (rr & 63u))) != 0) {
                                survivors.push_back(flat);
                                return;
                            }
                        }
                    };
                    const size_t expected_words =
                        (shard.row_count + 63) / 64;
                    bool direct_ok = open_region_ids_q &&
                                     shard.posting_word_count ==
                                         expected_words &&
                                     expected_words != 0 &&
                                     shard.posting_slot.size() ==
                                         shard.region_id_limit &&
                                     shard.posting_multi_bits.size() %
                                             expected_words ==
                                         0;
                    if (direct_ok) {
                        if (shard_candidate_bits.size() < expected_words)
                            shard_candidate_bits.resize(expected_words);
                        std::fill(shard_candidate_bits.begin(),
                                  shard_candidate_bits.begin() +
                                      expected_words,
                                  uint64_t{0});
                        for (uint32_t region : *open_region_ids_q) {
                            if (region >= shard.posting_slot.size()) continue;
                            const uint16_t slot =
                                shard.posting_slot[region];
                            if (slot == UINT16_MAX) continue;
                            if (slot >= shard.postings.size()) {
                                direct_ok = false;
                                break;
                            }
                            const FreshRegionPosting& posting =
                                shard.postings[slot];
                            if (posting.multi == UINT16_MAX) {
                                if (posting.first_local >= shard.row_count) {
                                    direct_ok = false;
                                    break;
                                }
                                shard_candidate_bits
                                    [posting.first_local >> 6] |=
                                    uint64_t{1}
                                    << (posting.first_local & 63u);
                                continue;
                            }
                            const size_t bit_begin =
                                static_cast<size_t>(posting.multi) *
                                expected_words;
                            if (shard.posting_multi_bits.size() <
                                    expected_words ||
                                bit_begin >
                                    shard.posting_multi_bits.size() -
                                        expected_words) {
                                direct_ok = false;
                                break;
                            }
                            const uint64_t* posting_bits =
                                shard.posting_multi_bits.data() + bit_begin;
                            for (size_t word = 0; word < expected_words;
                                 ++word)
                                shard_candidate_bits[word] |=
                                    posting_bits[word];
                        }
                    }
                    if (!direct_ok) {
                        if (view.live_local.empty()) {
                            uint32_t local = view.local_begin;
                            uint32_t flat = view.flat_begin;
                            for (size_t pos = 0; pos < live_count;
                                 ++pos, ++local, ++flat)
                                scan_row(local, flat);
                        } else {
                            uint32_t flat = view.flat_begin;
                            for (uint32_t local : view.live_local)
                                scan_row(local, flat++);
                        }
                        continue;
                    }
                    if (view.live_local.empty()) {
                        const size_t begin = view.local_begin;
                        const size_t end = begin + live_count;
                        if (end > shard.row_count)
                            throw std::logic_error(
                                "ANNchor M2 dense posting view overflow");
                        const size_t first_word = begin >> 6;
                        const size_t last_word = (end + 63) >> 6;
                        for (size_t word = first_word; word < last_word;
                             ++word) {
                            uint64_t bits = shard_candidate_bits[word];
                            if (word == first_word)
                                bits &= ~uint64_t{0} << (begin & 63u);
                            if (word + 1 == last_word && (end & 63u) != 0)
                                bits &= (uint64_t{1} << (end & 63u)) - 1;
                            while (bits != 0) {
                                const uint32_t bit = static_cast<uint32_t>(
                                    __builtin_ctzll(bits));
                                const size_t local = word * 64 + bit;
                                survivors.push_back(
                                    view.flat_begin +
                                    static_cast<uint32_t>(local - begin));
                                bits &= bits - 1;
                            }
                        }
                    } else {
                        uint32_t flat = view.flat_begin;
                        for (uint32_t local : view.live_local) {
                            if (local >= shard.row_count)
                                throw std::logic_error(
                                    "ANNchor M2 sparse posting view overflow");
                            if ((shard_candidate_bits[local >> 6] &
                                 (uint64_t{1} << (local & 63u))) != 0)
                                survivors.push_back(flat);
                            ++flat;
                        }
                    }
                }
            }

            if (was_brute_out) *was_brute_out = false;
            if (fn_budget_enabled_) maybe_enable_audit();
            if (missing_count != 0) score_missing();

            const size_t nsurv = survivors.size();
            const bool direct_tiny_survivors =
                !admitted_out && inflight_src && nsurv <= kTinySurvivorMax;
            size_t survivor_run_cursor = 0;
            constexpr size_t kScorePrefetch = 8;
            constexpr size_t kScorePrefetchMinSurvivors = 64;
            const size_t vec_bytes = dim_ * sizeof(T);
            if (direct_tiny_survivors) {
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
                test_fresh_val_direct_survivor_hits_.fetch_add(
                    1, std::memory_order_relaxed);
#endif
                for (uint32_t inflight_idx : survivors)
                    score_inflight_direct(inflight_idx);
            } else if (batch8_ok) {
                consider_span_batched(survivors.data(), nsurv,
                                      survivor_run_cursor);
            } else {
                const bool prefetch_survivors =
                    nsurv >= kScorePrefetchMinSurvivors;
                for (size_t i = 0; i < nsurv; ++i) {
                    if (prefetch_survivors &&
                        i + kScorePrefetch < nsurv) {
                        size_t pf_cursor = survivor_run_cursor;
                        const char* pf = (const char*)inflight_vec_at(
                            survivors[i + kScorePrefetch], pf_cursor);
                        if (pf)
                            for (size_t off = 0; off < vec_bytes; off += 64)
                                __builtin_prefetch(pf + off, 0, 3);
                    }
                    consider_inflight(survivors[i], survivor_run_cursor);
                }
            }
        }

        // row_worst = worst distance the row delivers (max of the merged heap);
        // INF when the row is not full. Captured before the pops drain the heap.
        const float row_worst = (top.size() >= k && !top.empty())
                                    ? static_cast<float>(top.top().first)
                                    : std::numeric_limits<float>::max();

        // Finalize: drain the merged top-k heap into the row ascending; max-heap pops largest first, so fill from the back.
        const size_t sz = std::min(top.size(), k);
        for (size_t j = 0; j < k; ++j)
            out_row[j] = std::numeric_limits<TagT>::max();
        for (size_t j = 0; j < sz; ++j) {
            out_row[sz - j - 1] = top.top().second;
            top.pop();
        }

        if (audit_q) {
            // Row-worst FN caliber (matches the offline analyzer): a fresh point not in the
            // row is a miss iff its exact distance beats row_worst. fresh_seen = delivered + missed.
            uint64_t fresh_in_row = 0, dropped = 0;
            size_t audit_run_cursor = 0;
            for (size_t idx = 0; idx < inflight_count; ++idx) {
                const TagT t = inflight_tags[idx];
                bool in_row = false;
                for (size_t j = 0; j < k; ++j)
                    if (out_row[j] == t) {
                        in_row = true;
                        break;
                    }
                if (in_row) {
                    ++fresh_in_row;
                    continue;
                }
                const T* vec = inflight_vec_at(static_cast<uint32_t>(idx),
                                               audit_run_cursor);
                const float d = static_cast<float>(
                    index_->fstdistfunc_(query, vec, index_->dist_func_param_));
                if (d < row_worst * (1.0f - 1e-6f)) ++dropped;
            }
            const uint64_t fresh_seen = fresh_in_row + dropped;
            if (cfg_.debug_rows)
                std::fprintf(
                    stderr,
                    "[auditcmp] h=%016llx fresh=%llu dropped=%llu dl=%zu\n",
                    (unsigned long long)probe_qvec_hash(query, dim_),
                    (unsigned long long)fresh_seen, (unsigned long long)dropped,
                    inflight_count);
            audit_update(fresh_seen, dropped);

            // Slice integrity (debug_slices): a commit-visible backlog member's
            // window slice must equal its committed copy; a mismatch = stale slice served.
            if (cfg_.debug_slices) {
                uint64_t checked = 0, bad = 0;
                for (size_t idx = 0; idx < inflight_count && checked < 64;
                     ++idx) {
                    annchor::tableint iid;
                    if (!label_to_internal_cached(inflight_tags[idx], iid))
                        continue;
                    if (static_cast<size_t>(iid) >=
                        index_->getCurrentElementCount())
                        continue;
                    if (!inflight_src || !inflight_src[idx]) continue;
                    ++checked;
                    if (std::memcmp(inflight_src[idx],
                                    index_->getDataByInternalId(iid),
                                    dim_ * sizeof(T)) != 0)
                        ++bad;
                }
                static std::atomic<uint64_t> sl_checked{0}, sl_bad{0};
                sl_checked.fetch_add(checked, std::memory_order_relaxed);
                sl_bad.fetch_add(bad, std::memory_order_relaxed);
                if ((audit_tick_.load(std::memory_order_relaxed) & 1023) == 1)
                    std::fprintf(stderr, "[slices] checked=%llu bad=%llu\n",
                                 (unsigned long long)sl_checked.load(),
                                 (unsigned long long)sl_bad.load());
            }
        }
    }

    bool inflight_runs_cover_inflight(const InflightRun* inflight_runs,
                                      size_t inflight_run_count,
                                      size_t inflight_count) const {
        if (!inflight_runs || inflight_run_count == 0) return false;
        size_t expected_begin = 0;
        for (size_t r = 0; r < inflight_run_count; ++r) {
            const InflightRun& run = inflight_runs[r];
            const size_t begin = static_cast<size_t>(run.begin);
            const size_t count = static_cast<size_t>(run.count);
            if (!run.base || begin != expected_begin ||
                begin > inflight_count || count > inflight_count - begin)
                return false;
            expected_begin = begin + count;
        }
        return expected_begin == inflight_count;
    }

#ifdef ANNCHOR_ENABLE_TEST_HOOKS
   public:
    using TestMergeHeap = MergeHeap;
    using TestFreshRegionCtx = FreshRegionCtx;
    using TestInflightRun = InflightRun;
    using TestM2SearchResultIds = annchor::M2SearchResultIds;

    void test_arm_pause_before_add(TagT tag) const {
        test_pause_before_add_entered_.store(false,
                                              std::memory_order_relaxed);
        test_pause_before_add_tag_.store(static_cast<uint64_t>(tag),
                                         std::memory_order_relaxed);
        test_pause_before_add_blocked_.store(true,
                                              std::memory_order_release);
    }

    bool test_pause_before_add_entered() const {
        return test_pause_before_add_entered_.load(std::memory_order_acquire);
    }

    void test_release_pause_before_add() const {
        test_pause_before_add_blocked_.store(false, std::memory_order_release);
        test_pause_before_add_tag_.store(std::numeric_limits<uint64_t>::max(),
                                         std::memory_order_release);
    }

    void test_watch_mark_ready(TagT tag) const {
        test_watch_ready_seen_.store(false, std::memory_order_relaxed);
        test_watch_ready_tag_.store(static_cast<uint64_t>(tag),
                                    std::memory_order_release);
    }

    bool test_mark_ready_seen() const {
        return test_watch_ready_seen_.load(std::memory_order_acquire);
    }

    void test_arm_pause_after_add(TagT tag) const {
        test_pause_after_add_entered_.store(false, std::memory_order_relaxed);
        test_pause_after_add_tag_.store(static_cast<uint64_t>(tag),
                                        std::memory_order_relaxed);
        test_pause_after_add_blocked_.store(true, std::memory_order_release);
    }

    bool test_pause_after_add_entered() const {
        return test_pause_after_add_entered_.load(std::memory_order_acquire);
    }

    void test_release_pause_after_add() const {
        test_pause_after_add_blocked_.store(false, std::memory_order_release);
        test_pause_after_add_tag_.store(std::numeric_limits<uint64_t>::max(),
                                        std::memory_order_release);
    }

    void test_arm_fail_after_registry() const {
        test_fail_after_registry_.store(true, std::memory_order_release);
    }

    void test_arm_pause_after_query_setup() const {
        test_pause_after_query_setup_entered_.store(
            false, std::memory_order_relaxed);
        test_pause_after_query_setup_blocked_.store(
            true, std::memory_order_release);
    }

    bool test_pause_after_query_setup_entered() const {
        return test_pause_after_query_setup_entered_.load(
            std::memory_order_acquire);
    }

    void test_release_pause_after_query_setup() const {
        test_pause_after_query_setup_blocked_.store(
            false, std::memory_order_release);
    }

    void test_arm_pause_before_exec() const {
        test_pause_before_exec_entered_.store(false, std::memory_order_relaxed);
        test_pause_before_exec_blocked_.store(true, std::memory_order_release);
    }
    bool test_pause_before_exec_entered() const {
        return test_pause_before_exec_entered_.load(std::memory_order_acquire);
    }
    void test_release_pause_before_exec() const {
        test_pause_before_exec_blocked_.store(false, std::memory_order_release);
    }

    void test_arm_fail_after_add(TagT tag) const {
        test_fail_after_add_tag_.store(static_cast<uint64_t>(tag),
                                       std::memory_order_release);
    }

    void test_fill_row_shard(FreshRegionShard& shard,
                             const TestFreshRegionCtx& rg, size_t begin,
                             size_t end) const {
        if (begin > end)
            throw std::invalid_argument("invalid test row-shard range");
        shard.row_count = end - begin;
        shard.region_stride = rg.region_stride;
        shard.region_id_limit = rg.region_id_limit;
        shard.row_kind.assign(
            shard.row_count,
            static_cast<uint8_t>(FreshRegionRowKind::kResolved));
        shard.region_row_off.resize(shard.row_count + 1, 0u);
        for (uint32_t global : rg.missing_idx) {
            if (global < begin || global >= end) continue;
            const uint32_t local = static_cast<uint32_t>(global - begin);
            shard.row_kind[local] =
                static_cast<uint8_t>(FreshRegionRowKind::kMissing);
        }

        const bool compact_rows_valid =
            rg.region_row_off.size() >= end + 1 &&
            rg.region_row_off[end] <= rg.region_tags.size();
        for (size_t global = begin; global < end; ++global) {
            const size_t local = global - begin;
            shard.region_row_off[local] =
                static_cast<uint32_t>(shard.region_tags.size());
            if (compact_rows_valid) {
                const uint32_t b = rg.region_row_off[global];
                const uint32_t e = rg.region_row_off[global + 1];
                if (b > e || e > rg.region_tags.size())
                    throw std::logic_error("invalid compact test region rows");
                shard.region_tags.insert(shard.region_tags.end(),
                                         rg.region_tags.begin() + b,
                                         rg.region_tags.begin() + e);
            } else {
                if (!rg.region_csr_regions.empty() &&
                    rg.region_csr_off.size() !=
                        rg.region_csr_regions.size() + 1)
                    throw std::logic_error("invalid test region CSR shape");
                for (size_t slot = 0; slot < rg.region_csr_regions.size();
                     ++slot) {
                    const uint32_t b = rg.region_csr_off[slot];
                    const uint32_t e = rg.region_csr_off[slot + 1];
                    if (b > e || e > rg.region_csr_idx.size())
                        throw std::logic_error("invalid test region CSR offset");
                    for (uint32_t p = b; p < e; ++p) {
                        if (rg.region_csr_idx[p] == global) {
                            shard.region_tags.push_back(
                                rg.region_csr_regions[slot]);
                            break;
                        }
                    }
                }
            }
            if (shard.region_tags.size() >
                std::numeric_limits<uint32_t>::max())
                throw std::overflow_error("test row-shard offset overflow");
            shard.region_row_off[local + 1] =
                static_cast<uint32_t>(shard.region_tags.size());
        }
        if (dense_region_postings_worthwhile())
            build_dense_region_postings(shard);
    }

    void test_fresh_validation(
        const T* query, TestMergeHeap& top, const TestFreshRegionCtx& rg,
        const TagT* inflight_tags, size_t inflight_count,
        const T* const* inflight_src, size_t k, TagT* out_row,
        std::vector<annchor::tableint>* result_ids_hint = nullptr,
        std::vector<TagT>* admitted_out = nullptr,
        bool* was_brute_out = nullptr,
        const TestInflightRun* inflight_runs = nullptr,
        size_t inflight_run_count = 0,
        const TestM2SearchResultIds* search_results = nullptr) {
        TestFreshRegionCtx adapted = rg;
        if (adapted.shard_views.empty()) {
            auto shard = std::make_shared<FreshRegionShard>();
            test_fill_row_shard(*shard, rg, 0, inflight_count);
            FreshRegionShardView view;
            view.shard = std::move(shard);
            view.flat_begin = 0;
            view.local_begin = 0;
            view.live_count = static_cast<uint32_t>(inflight_count);
            adapted.shard_views.push_back(std::move(view));
        }
        fresh_validation(
            query, top, adapted, inflight_tags, inflight_count, inflight_src, k,
            out_row, result_ids_hint, admitted_out, was_brute_out, inflight_runs,
            inflight_run_count,
            inflight_runs_cover_inflight(inflight_runs, inflight_run_count,
                                         inflight_count),
            /*filter_enabled=*/true, search_results);
    }

    TestFreshRegionCtx test_resolve_query_regions(
        const TagT* inflight_tags, size_t inflight_count,
        const uint32_t* inflight_rows = nullptr) const {
        return resolve_query_regions(inflight_tags, inflight_count,
                                     inflight_rows);
    }

    TestFreshRegionCtx test_shardify_region_ctx(
        const TestFreshRegionCtx& monolithic, size_t inflight_count,
        size_t rows_per_shard) const {
        if (rows_per_shard == 0)
            throw std::invalid_argument("rows_per_shard must be nonzero");
        TestFreshRegionCtx out = monolithic;
        out.shard_views.clear();
        for (size_t begin = 0; begin < inflight_count;
             begin += rows_per_shard) {
            const size_t end =
                std::min(inflight_count, begin + rows_per_shard);
            auto shard = std::make_shared<FreshRegionShard>();
            test_fill_row_shard(*shard, monolithic, begin, end);
            FreshRegionShardView view;
            view.shard = std::move(shard);
            view.flat_begin = static_cast<uint32_t>(begin);
            view.live_local.resize(end - begin);
            std::iota(view.live_local.begin(), view.live_local.end(), 0u);
            out.shard_views.push_back(std::move(view));
        }
        return out;
    }

    void test_reset_audit() const {
        audit_tick_.store(0, std::memory_order_relaxed);
        audit_fresh_.store(0, std::memory_order_relaxed);
        audit_dropped_.store(0, std::memory_order_relaxed);
    }

    void test_reset_fresh_val_direct_survivor_hits() const {
        test_fresh_val_direct_survivor_hits_.store(0, std::memory_order_relaxed);
    }

    void test_reset_fresh_val_exact_scores() const {
        test_fresh_val_exact_scores_.store(0, std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_exact_scores() const {
        return test_fresh_val_exact_scores_.load(std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_direct_survivor_hits() const {
        return test_fresh_val_direct_survivor_hits_.load(std::memory_order_relaxed);
    }

    void test_reset_fresh_val_tiny_missing_direct_hits() const {
        test_fresh_val_tiny_missing_direct_hits_.store(0, std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_tiny_missing_direct_hits() const {
        return test_fresh_val_tiny_missing_direct_hits_.load(std::memory_order_relaxed);
    }

    void test_reset_fresh_val_open_region_marks() const {
        test_fresh_val_open_region_marks_.store(0, std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_open_region_marks() const {
        return test_fresh_val_open_region_marks_.load(
            std::memory_order_relaxed);
    }

    void test_reset_fresh_val_evidence_fallbacks() const {
        fresh_val_evidence_fallback_acc().store(0,
                                                std::memory_order_relaxed);
        fresh_val_expansion_overflow_acc().store(0,
                                                 std::memory_order_relaxed);
        fresh_val_result_invariant_acc().store(0,
                                               std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_evidence_fallbacks() const {
        return fresh_val_evidence_fallback_acc().load(
            std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_expansion_overflows() const {
        return fresh_val_expansion_overflow_acc().load(
            std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_result_invariant_failures() const {
        return fresh_val_result_invariant_acc().load(
            std::memory_order_relaxed);
    }

    TestM2SearchResultIds test_capture_m2_search_results(
        const T* query, size_t k, size_t result_hint = 0,
        std::vector<TagT>* external_results = nullptr,
        size_t expansion_hint = 0) const {
        TestM2SearchResultIds results;
        size_t default_expansion_hint = 0;
        const bool expansion_hint_valid =
            TestM2SearchResultIds::checked_expansion_hint(
                std::max(ef_s_, k), default_expansion_hint);
        results.reset(result_hint != 0 ? result_hint : k,
                      expansion_hint != 0 ? expansion_hint
                                          : default_expansion_hint);
        if (!expansion_hint_valid && expansion_hint == 0) {
            results.expansion_overflow = true;
            results.complete = false;
        }
        struct SearchResultSinkGuard {
            annchor::M2SearchResultIds* previous;
            explicit SearchResultSinkGuard(TestM2SearchResultIds* sink)
                : previous(annchor::g_m2_result_ids_collect) {
                annchor::g_m2_result_ids_collect = sink;
            }
            ~SearchResultSinkGuard() {
                annchor::g_m2_result_ids_collect = previous;
            }
        } guard(&results);
        auto result = index_->searchKnn(query, k, nullptr,
                                        index_->getCurrentElementCount());
        if (external_results) {
            external_results->clear();
            while (!result.empty()) {
                external_results->push_back(
                    static_cast<TagT>(result.top().second));
                result.pop();
            }
        }
        return results;
    }

    void test_reset_fresh_val_sorted_csr_fast_path_hits() const {
        test_fresh_val_sorted_csr_fast_path_hits_.store(0, std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_sorted_csr_fast_path_hits() const {
        return test_fresh_val_sorted_csr_fast_path_hits_.load(
            std::memory_order_relaxed);
    }

    void test_reset_fresh_val_empty_csr_open_skip_hits() const {
        test_fresh_val_empty_csr_open_skip_hits_.store(0, std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_empty_csr_open_skip_hits() const {
        return test_fresh_val_empty_csr_open_skip_hits_.load(
            std::memory_order_relaxed);
    }

    void test_reset_fresh_val_open_scratch_init_hits() const {
        test_fresh_val_open_scratch_init_hits_.store(0, std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_open_scratch_init_hits() const {
        return test_fresh_val_open_scratch_init_hits_.load(std::memory_order_relaxed);
    }

    void test_reset_fresh_val_row_stream_selects() const {
        test_fresh_val_row_stream_selects_.store(0,
                                                 std::memory_order_relaxed);
    }

    uint64_t test_fresh_val_row_stream_selects() const {
        return test_fresh_val_row_stream_selects_.load(
            std::memory_order_relaxed);
    }

    uint64_t test_audit_fresh() const {
        return audit_fresh_.load(std::memory_order_relaxed);
    }

    uint64_t test_audit_dropped() const {
        return audit_dropped_.load(std::memory_order_relaxed);
    }

    double test_cut_fraction() const { return cut_fraction(); }
    double test_fn_budget() const { return fn_budget(); }
    size_t test_region_filter_gate() const { return region_filter_gate(); }
    // Registration-time provisional row for x landing at land (kNoRegion-padded).
    std::vector<uint32_t> test_provisional_row(const T* x,
                                               annchor::tableint land) const {
        std::vector<uint32_t> row(provisional_row_stride());
        compute_provisional_row(x, land, row.data(), row.size());
        return row;
    }
    size_t test_region_built_limit() const {
        return region_built_limit_.load(std::memory_order_acquire);
    }
    size_t test_region_count() const {
        return region_count_.load(std::memory_order_acquire);
    }
    size_t test_region_storage_capacity() const {
        return region_sizes_.size();
    }
    std::vector<size_t> test_region_anchor_occupancies() const {
        const size_t count = std::min(
            region_count_.load(std::memory_order_acquire), region_sizes_.size());
        std::vector<size_t> out(count);
        for (size_t i = 0; i < count; ++i)
            out[i] = region_sizes_[i].load(std::memory_order_relaxed);
        return out;
    }
    uint32_t test_open_region_with_anchor() const {
        return open_region_with_anchor();
    }
    bool test_try_reserve_anchor(uint32_t region, size_t region_cap) const {
        return try_reserve_anchor(region, region_cap);
    }
    size_t test_current_element_count() const {
        return index_->getCurrentElementCount();
    }

    size_t test_commit_view_limit() const {
        return index_->getCommitViewLimit();
    }

    long test_min_active_snapshot() const {
        return index_->testMinActiveSnapshot();
    }

    long test_gc_horizon() const { return index_->testGcHorizon(); }

    size_t test_commit_boundary_capacity() const {
        return index_->testCommitBoundaryCapacity();
    }

    std::mutex &test_global_mutex() const { return index_->testGlobalMutex(); }

    bool test_service_failed() const {
        return service_failed_.load(std::memory_order_acquire);
    }

    size_t test_reserved_label_count() const {
        return index_->testReservedLabelCount();
    }

    size_t test_active_insert_batch_count() const {
        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        return active_insert_batches_.size();
    }

    size_t test_failed_retained_batch_count() const {
        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        return static_cast<size_t>(std::count_if(
            active_insert_batches_.begin(), active_insert_batches_.end(),
            [](const auto& batch) {
                return batch.failed_retained;
            }));
    }

    void test_set_node_region(annchor::tableint id,
                              std::initializer_list<uint32_t> regions) const {
        // Unit-test helper only (single-thread setup); does not maintain global region counters.
        RegionSet rs;
        for (uint32_t r : regions) {
            bool seen = false;
            for (uint32_t existing : rs)
                if (existing == r) {
                    seen = true;
                    break;
                }
            if (!seen) rs.push_back(r);
        }
        if (static_cast<size_t>(id) >= node_regions_.size())
            throw std::out_of_range("test_set_node_region id");
        node_regions_[id] = rs;
        node_anchor_[id].store(rs.empty() ? kNoRegion : rs[0],
                               std::memory_order_release);
    }

    std::vector<annchor::tableint> test_level0_neighbors(
        annchor::tableint id) const {
        std::vector<annchor::tableint> out;
        if (static_cast<size_t>(id) >= index_->getCurrentElementCount())
            return out;
        std::shared_lock<std::shared_mutex> lock(index_->link_list_locks_[id]);
        annchor::linklistsizeint* ll = index_->get_linklist0(id);
        const size_t count = index_->getListCount(ll);
        const annchor::tableint* neighbors =
            reinterpret_cast<const annchor::tableint*>(ll + 1);
        out.assign(neighbors, neighbors + count);
        return out;
    }

    void test_set_region_count_bound(size_t count) const {
        region_count_.store(count, std::memory_order_release);
    }

   private:
#endif

    // Append little-endian POD `v` to the buffer (probe-log record builder).
    template <typename U>
    static void probe_put(std::vector<char>& buf, U v) {
        const char* p = reinterpret_cast<const char*>(&v);
        buf.insert(buf.end(), p, p + sizeof(U));
    }

    // Open the two probe logs under fresh_validation_probe_dir_: query.bin
    // (FVQLOG02) + insert.bin (FVILOG01). Once on dir-set.
    void open_probe_logs() const {
        probe_query_batch_seq_.store(
            0, std::memory_order_relaxed);  // fresh file => seq from 0
        probe_query_log_.open(fresh_validation_probe_dir_ + "/query.bin",
                              "FVQLOG02");
        probe_insert_log_.open(fresh_validation_probe_dir_ + "/insert.bin",
                               "FVILOG01");
    }

    // 64-bit FNV-1a over a query's raw bytes: fingerprint logged instead of the vector; the offline tool matches it.
    static uint64_t probe_qvec_hash(const T* v, size_t dim) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v);
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0, n = dim * sizeof(T); i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Append one batch record to query.bin (FVQLOG02). Single buffered fwrite.
    void probe_record_query_batch(
        size_t k, const TagT* inflight_tags, size_t inflight_count,
        size_t num_queries, const T* batch_queries, TagT** batch_results,
        const std::vector<uint8_t>& was_brute,
        const std::vector<std::vector<TagT>>& admitted,
        const std::vector<int64_t>& query_done_ns,
        std::chrono::steady_clock::time_point arena_start,
        std::chrono::steady_clock::time_point arena_end) const {
        std::vector<char> buf;
        buf.reserve(48 + inflight_count * 8 + num_queries * (32 + k * 8));
        probe_put<uint64_t>(buf, probe_query_batch_seq_++);
        probe_put<uint32_t>(buf, static_cast<uint32_t>(k));
        probe_put<int64_t>(
            buf, arena_start.time_since_epoch().count());  // t_entry_ns
        probe_put<int64_t>(
            buf, arena_end.time_since_epoch().count());  // t_complete_ns
        probe_put<uint32_t>(buf, static_cast<uint32_t>(inflight_count));
        for (size_t i = 0; i < inflight_count; ++i)
            probe_put<uint64_t>(buf, static_cast<uint64_t>(inflight_tags[i]));
        probe_put<uint32_t>(buf, static_cast<uint32_t>(num_queries));
        for (size_t i = 0; i < num_queries; ++i) {
            probe_put<uint8_t>(buf, was_brute[i]);
            probe_put<int64_t>(buf,
                               query_done_ns[i]);  // per-query completion (steady ns since epoch)
            probe_put<uint32_t>(buf, static_cast<uint32_t>(admitted[i].size()));
            for (TagT a : admitted[i])
                probe_put<uint64_t>(buf, static_cast<uint64_t>(a));
            uint32_t tk = 0;
            for (size_t j = 0; j < k; ++j)
                if (batch_results[i][j] != std::numeric_limits<TagT>::max())
                    ++tk;
            probe_put<uint32_t>(buf, tk);
            for (size_t j = 0; j < k; ++j)
                if (batch_results[i][j] != std::numeric_limits<TagT>::max())
                    probe_put<uint64_t>(
                        buf, static_cast<uint64_t>(batch_results[i][j]));
            probe_put<uint64_t>(
                buf,
                probe_qvec_hash(batch_queries + i * dim_,
                                dim_));  // query fingerprint; vector resolved offline
        }
        probe_query_log_.append(buf.data(), buf.size());
    }

    // Append one record to insert.bin (FVILOG01) after commit: (label -> id) map + commit ts/watermark.
    void probe_record_insert_batch(size_t epoch, int64_t t_commit_ns,
                                   size_t commit_wm, const TagT* labels,
                                   const annchor::tableint* internal_ids,
                                   size_t count) const {
        std::vector<char> buf;
        buf.reserve(28 + count * 12);
        probe_put<uint64_t>(buf, static_cast<uint64_t>(epoch));
        probe_put<int64_t>(buf, t_commit_ns);
        probe_put<uint64_t>(buf, static_cast<uint64_t>(commit_wm));
        probe_put<uint32_t>(buf, static_cast<uint32_t>(count));
        for (size_t i = 0; i < count; ++i) {
            probe_put<uint64_t>(buf, static_cast<uint64_t>(labels[i]));
            probe_put<uint32_t>(buf, static_cast<uint32_t>(internal_ids[i]));
        }
        probe_insert_log_.append(buf.data(), buf.size());
    }

    size_t num_threads_;
    size_t dim_;
    size_t M_;
    size_t ef_c_;
    size_t ef_s_;
    size_t max_elements_;
    MetricType metric_;
    ANNchorConfig cfg_;
    double provisional_neighbor_frac_{0.5};
    double fn_budget_frac_{0.0};
    bool fn_budget_enabled_{false};
    size_t region_filter_gate_{0};
    std::unique_ptr<annchor::SpaceInterface<T>> space_;
    annchor::HierarchicalNSW<T>* index_;
    std::atomic<bool> fresh_validation_enabled_{true};
    std::atomic<bool> region_filter_enabled_{true};
    std::atomic<bool> two_stage_insert_enabled_{false};
    std::atomic<bool> enable_query_replay_stats_{false};
    std::atomic<size_t> replay_queries_{0};
    std::atomic<size_t> replay_edges_{0};
    std::atomic<bool> pin_at_exec_start_{false};
    // Append-only binary log writer (one per stream); mutex serializes producers.
    // The caller pre-builds each record, so the lock wraps a single fwrite.
    class ProbeLog {
       public:
        void open(const std::string& path, const char* magic8) {
            std::lock_guard<std::mutex> g(mu_);
            if (f_) {
                std::fclose(f_);
                f_ = nullptr;
            }  // re-open: don't leak / split
            f_ = std::fopen(path.c_str(), "wb");
            if (f_) std::fwrite(magic8, 1, 8, f_);
        }
        void append(const void* data, size_t n) {
            std::lock_guard<std::mutex> g(mu_);
            if (!f_) return;
            std::fwrite(data, 1, n, f_);
        }
        void close() {
            std::lock_guard<std::mutex> g(mu_);
            if (f_) {
                std::fclose(f_);
                f_ = nullptr;
            }
        }
        ~ProbeLog() {
            if (f_) std::fclose(f_);
        }

       private:
        std::mutex mu_;
        std::FILE* f_ = nullptr;
    };

    // Probe writer state. Empty dir = off, zero cost; set once before the workload.
    mutable std::string fresh_validation_probe_dir_;
    mutable ProbeLog probe_query_log_;   // <dir>/query.bin   (magic "FVQLOG02")
    mutable ProbeLog probe_insert_log_;  // <dir>/insert.bin  (magic "FVILOG01")
    mutable std::atomic<uint64_t> probe_query_batch_seq_{0};
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
    mutable std::atomic<uint64_t> test_pause_before_add_tag_{
        std::numeric_limits<uint64_t>::max()};
    mutable std::atomic<bool> test_pause_before_add_blocked_{false};
    mutable std::atomic<bool> test_pause_before_add_entered_{false};
    mutable std::atomic<uint64_t> test_watch_ready_tag_{
        std::numeric_limits<uint64_t>::max()};
    mutable std::atomic<bool> test_watch_ready_seen_{false};
    mutable std::atomic<uint64_t> test_pause_after_add_tag_{
        std::numeric_limits<uint64_t>::max()};
    mutable std::atomic<bool> test_pause_after_add_blocked_{false};
    mutable std::atomic<bool> test_pause_after_add_entered_{false};
    mutable std::atomic<bool> test_fail_after_registry_{false};
    mutable std::atomic<bool> test_pause_after_query_setup_blocked_{false};
    mutable std::atomic<bool> test_pause_after_query_setup_entered_{false};
    mutable std::atomic<bool> test_pause_before_exec_blocked_{false};
    mutable std::atomic<bool> test_pause_before_exec_entered_{false};
    mutable std::atomic<uint64_t> test_fail_after_add_tag_{
        std::numeric_limits<uint64_t>::max()};
    mutable std::atomic<uint64_t> test_fresh_val_exact_scores_{0};
    mutable std::atomic<uint64_t> test_fresh_val_direct_survivor_hits_{0};
    mutable std::atomic<uint64_t> test_fresh_val_tiny_missing_direct_hits_{0};
    mutable std::atomic<uint64_t> test_fresh_val_open_region_marks_{0};
    mutable std::atomic<uint64_t> test_fresh_val_sorted_csr_fast_path_hits_{0};
    mutable std::atomic<uint64_t> test_fresh_val_empty_csr_open_skip_hits_{0};
    mutable std::atomic<uint64_t> test_fresh_val_open_scratch_init_hits_{0};
    mutable std::atomic<uint64_t> test_fresh_val_row_stream_selects_{0};
#endif
    std::vector<std::atomic<uint32_t>> label_to_id_cache_;
    static constexpr uint32_t kInvalidCachedId =
        std::numeric_limits<uint32_t>::max();

    // Reset region storage to empty; node_regions_ stays fixed-size so the search
    // path reads it lock-free (ready-flag gated). REQUIRES unique region_mu_.
    void reset_region_storage() const {
        if (node_regions_.size() != max_elements_)
            node_regions_.assign(max_elements_, RegionSet{});
        else
            std::fill(node_regions_.begin(), node_regions_.end(), RegionSet{});
        if (node_anchor_.size() != max_elements_)
            node_anchor_ = std::vector<std::atomic<uint32_t>>(max_elements_);
        for (auto& a : node_anchor_)
            a.store(kNoRegion, std::memory_order_relaxed);
        const size_t rcap = max_elements_;
        if (region_sizes_.size() != rcap)
            region_sizes_ = std::vector<std::atomic<size_t>>(rcap);
        else
            for (auto& s : region_sizes_) s.store(0, std::memory_order_relaxed);
        region_count_.store(0, std::memory_order_release);
    }

    void reset_graph_regions() {
        std::unique_lock<std::shared_mutex> guard(region_mu_);
        region_built_limit_.store(0, std::memory_order_relaxed);
        reset_region_storage();
    }

    // Per-node overlap budget: regions beyond the anchor a point joins (stride =
    // 1 + this). Default 1 for dim<512, 2 for dim>=512; cfg override capped at 2.
    size_t region_overlap_budget() const {
        // Cap at 2 (RegionSet holds kMaxRegionMembership = 1 + 2); default 1/2 by dim.
        return cfg_.overlaps_per_point
                   ? std::min<size_t>(cfg_.overlaps_per_point, 2)
                   : (dim_ < 512 ? 1 : 2);
    }

    // One-time region assignment for the bulk prefix + catch-up: assign [built, lim)
    // in one pass, same rule as online. Under unique region_mu_, never on query/merge.
    void prebuild_graph_regions(size_t commit_limit) const {
        if (commit_limit == 0) return;
        const size_t overlap_budget = region_overlap_budget();
        const size_t region_cap = cfg_.max_points_per_region;
        std::unique_lock<std::shared_mutex> guard(region_mu_);
        const size_t lim =
            std::min(commit_limit, index_->getCurrentElementCount());
        const size_t built =
            region_built_limit_.load(std::memory_order_relaxed);
        if (lim <= built)
            return;  // already assigned up to lim

        for (size_t raw = built; raw < lim; ++raw) {
            // An immutable row from a failed catch-up can be reused.
            if (node_anchor_[raw].load(std::memory_order_acquire) !=
                kNoRegion) {
                region_built_limit_.store(raw + 1,
                                          std::memory_order_release);
                continue;
            }
            const annchor::tableint id = static_cast<annchor::tableint>(raw);
            auto candidates = gather_region_candidates(id, raw);
            if (!candidates.empty())  // sort ONCE; reserve_anchor + build_region_set share this order
                sort_region_candidates(candidates, region_sizes_);
            const uint32_t anchor = reserve_anchor(candidates, region_cap);
            if (anchor >= region_count_.load(std::memory_order_acquire)) {
                region_sizes_[anchor].fetch_sub(1, std::memory_order_relaxed);
                region_built_limit_.store(raw + 1,
                                          std::memory_order_release);
                continue;
            }

            RegionSet rs =
                build_region_set(candidates, anchor, overlap_budget);
            node_regions_[raw] = std::move(rs);
            node_anchor_[raw].store(anchor,
                                    std::memory_order_release);  // publish
            // Publish restart progress per row.  Every potentially-throwing
            // operation precedes the immutable row publication above.
            region_built_limit_.store(raw + 1, std::memory_order_release);
        }
    }

    // Insert-time region assignment from a node's forward out-edges, using only
    // neighbors below the batch's commit boundary (same-batch in-flight never propagate).
    void assign_region_at_insert(annchor::tableint id,
                                 size_t commit_limit) const {
        if (id >= index_->getCurrentElementCount()) return;
        const size_t region_cap = cfg_.max_points_per_region;
        const size_t overlap_budget = region_overlap_budget();
        // The owning insert is this slot's only writer.
        auto candidates = gather_region_candidates(id, commit_limit);
        if (!node_regions_[id].empty())
            return;               // already assigned
        if (!candidates.empty())  // sort ONCE; reserve_anchor + build_region_set share this order
            sort_region_candidates(candidates, region_sizes_);
        const uint32_t anchor = reserve_anchor(candidates, region_cap);
        if (anchor >= region_count_.load(std::memory_order_acquire)) {
            region_sizes_[anchor].fetch_sub(1, std::memory_order_relaxed);
            return;
        }

        node_regions_[id] =
            build_region_set(candidates, anchor, overlap_budget);
        node_anchor_[id].store(anchor,
                               std::memory_order_release);  // publish
        size_t want = static_cast<size_t>(id) + 1;
        size_t cur = region_built_limit_.load(std::memory_order_relaxed);
        while (cur < want && !region_built_limit_.compare_exchange_weak(
                                 cur, want, std::memory_order_release,
                                 std::memory_order_relaxed)) {
        }
    }

    static constexpr size_t kMaxRegionMembership =
        3;  // anchor + up to 2 overlaps (= region_overlap_budget cap)

    struct RegionSet {
        std::array<uint32_t, kMaxRegionMembership> values{};
        uint8_t count{0};

        bool empty() const { return count == 0; }
        size_t size() const { return count; }
        uint32_t operator[](size_t i) const { return values[i]; }
        void push_back(uint32_t region) {
            if (count >= values.size())
                throw std::logic_error("region membership overflow");
            values[count++] = region;
        }
        const uint32_t* begin() const { return values.data(); }
        const uint32_t* end() const { return values.data() + count; }
    };

    struct RegionCandidate {
        uint32_t region{
            std::numeric_limits<uint32_t>::max()};  // candidate region id
        bool anchor_vote{
            false};  // recommended via a neighbor's anchor (strong vote)
        T nearest_dist{
            std::numeric_limits<T>::max()};  // nearest voting-neighbor's distance to the new point
        size_t size_snapshot{
            std::numeric_limits<size_t>::max()};  // captured before sort
    };

    // Build a point's region set: [0] = anchor, then up to overlap_budget overlaps.
    // Pure builder (no shared writes), called from both the online assign and locked prebuild.
    RegionSet build_region_set(const std::vector<RegionCandidate>& sorted,
                               uint32_t anchor,
                               size_t overlap_budget) const noexcept {
        RegionSet rs;
        // Build directly into the fixed-size membership row.
        rs.values[rs.count++] = anchor;  // [0] = the anchor it attached to
        if (overlap_budget > 0 && !sorted.empty()) {
            for (const auto& entry : sorted) {
                if (rs.size() >= 1 + overlap_budget ||
                    rs.size() >= kMaxRegionMembership)
                    break;
                if (entry.region == anchor) continue;
                rs.values[rs.count++] = entry.region;
            }
        }
        return rs;
    }

    const T* data_by_id(annchor::tableint id) const {
        return reinterpret_cast<const T*>(index_->getDataByInternalId(id));
    }

    // Fresh validation reads in-flight vectors ONLY from the window. A null slice
    // is a FATAL sizing fault (cap too small), never a reason to read the graph.
    [[noreturn]] void inflight_window_miss_abort() const {
        std::fprintf(stderr,
                     "[annchor] FATAL: in-flight-window miss during in-flight "
                     "validation -- the "
                     "window is the sole source of in-flight vectors (the "
                     "graph is never read "
                     "here). Raise ANNchorConfig::slide_window_cap_batches. "
                     "Aborting.\n");
        std::abort();
    }

    void reset_label_cache() {
        for (auto& cached : label_to_id_cache_)
            cached.store(kInvalidCachedId, std::memory_order_relaxed);
    }

    void cache_label_id(TagT label, annchor::tableint id) {
        const uint64_t idx = static_cast<uint64_t>(label);
        if (idx >= label_to_id_cache_.size()) return;
        label_to_id_cache_[idx].store(static_cast<uint32_t>(id),
                                      std::memory_order_release);
    }

    // Dense labels are cached; uncached labels remain exact-scored.
    bool label_to_internal_cached(TagT label, annchor::tableint& out) const {
        const uint64_t idx = static_cast<uint64_t>(label);
        if (idx >= label_to_id_cache_.size()) return false;
        const uint32_t c =
            label_to_id_cache_[idx].load(std::memory_order_acquire);
        if (c == kInvalidCachedId || c >= index_->getCurrentElementCount())
            return false;
        out = static_cast<annchor::tableint>(c);
        return true;
    }

    void add_region_candidate(std::vector<RegionCandidate>& candidates,
                              uint32_t region, bool anchor_vote,
                              T neighbor_dist) const {
        if (region == std::numeric_limits<uint32_t>::max()) return;
        // Lock-free (runs outside region_mu_): bound on the published region count.
        if (region >= region_count_.load(std::memory_order_acquire)) return;
        for (auto& entry : candidates) {
            if (entry.region == region) {
                entry.anchor_vote = entry.anchor_vote || anchor_vote;
                if (neighbor_dist < entry.nearest_dist)
                    entry.nearest_dist = neighbor_dist;
                return;
            }
        }
        RegionCandidate entry;
        entry.region = region;
        entry.anchor_vote = anchor_vote;
        entry.nearest_dist = neighbor_dist;
        candidates.push_back(entry);
    }

    // Poll node `id`'s insert-time forward neighbors (immutable snapshot) for their
    // regions -> deduped candidate votes. Runs OUTSIDE region_mu_ (lock-free, ready-flag gated).
    std::vector<RegionCandidate> gather_region_candidates(
        annchor::tableint id, size_t commit_limit) const {
        std::vector<RegionCandidate> candidates;
        if (id >= index_->getCurrentElementCount()) return candidates;
        const T* x = data_by_id(id);

        // Immutable forward-neighbor snapshot: the live HNSW adjacency may be
        // rewritten by sibling inserts and is not protected by region_mu_.
        const auto neighbors = index_->getInsertNeighbors(id);
        for (annchor::tableint nb : neighbors) {
            if (nb >= commit_limit || nb >= node_regions_.size()) continue;
            // Lock-free read of a committed neighbor's region set: gate on the
            // packed anchor (acquire) so the release-ordered write is visible.
            if (node_anchor_[nb].load(std::memory_order_acquire) == kNoRegion)
                continue;
            const RegionSet& nb_regions = node_regions_[nb];
            if (nb_regions.empty()) continue;
            const T neighbor_dist = index_->fstdistfunc_(
                x, data_by_id(nb), index_->dist_func_param_);
            auto add = [&](uint32_t region, bool anchor_vote) {
                // add_region_candidate already rejects invalid/out-of-range regions
                add_region_candidate(candidates, region, anchor_vote,
                                     neighbor_dist);
            };
            // [0] (the neighbor's anchor) = stronger evidence than its other memberships.
            add(nb_regions[0], true);
            for (size_t s = 1; s < nb_regions.size(); ++s)
                add(nb_regions[s], false);
        }
        return candidates;
    }

    uint32_t open_region_with_anchor() const {
        size_t region = region_count_.load(std::memory_order_relaxed);
        while (region < region_sizes_.size() &&
               region < static_cast<size_t>(kNoRegion)) {
            if (region_count_.compare_exchange_weak(
                    region, region + 1, std::memory_order_acq_rel,
                    std::memory_order_relaxed)) {
                // The region is unreachable until the caller publishes the node.
                region_sizes_[region].store(1, std::memory_order_relaxed);
                return static_cast<uint32_t>(region);
            }
        }
        throw std::overflow_error(
            "region count exceeded the index's data-derived capacity");
    }

    bool try_reserve_anchor(uint32_t region, size_t region_cap) const {
        if (region >= region_count_.load(std::memory_order_acquire) ||
            region >= region_sizes_.size())
            return false;
        auto& occupancy = region_sizes_[region];
        size_t observed = occupancy.load(std::memory_order_relaxed);
        while (observed < region_cap) {
            if (occupancy.compare_exchange_weak(
                    observed, observed + 1, std::memory_order_relaxed,
                    std::memory_order_relaxed))
                return true;
        }
        return false;
    }

    static void sort_region_candidates(
        std::vector<RegionCandidate>& candidates,
        const std::vector<std::atomic<size_t>>& region_sizes) {
        for (auto& candidate : candidates) {
            candidate.size_snapshot =
                candidate.region < region_sizes.size()
                    ? region_sizes[candidate.region].load(
                          std::memory_order_relaxed)
                    : std::numeric_limits<size_t>::max();
        }
        std::sort(
            candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) {
                if (a.anchor_vote != b.anchor_vote)
                    return a.anchor_vote > b.anchor_vote;
                const bool a_nan =
                    std::isnan(static_cast<double>(a.nearest_dist));
                const bool b_nan =
                    std::isnan(static_cast<double>(b.nearest_dist));
                if (a_nan != b_nan) return !a_nan;
                if (!a_nan && a.nearest_dist != b.nearest_dist)
                    return a.nearest_dist < b.nearest_dist;
                if (a.size_snapshot != b.size_snapshot)
                    return a.size_snapshot < b.size_snapshot;
                return a.region < b.region;
            });
    }

    // `sorted` is pre-sorted by the caller (no re-sort here). Candidate
    // occupancy is claimed with CAS, so concurrent inserts cannot overshoot H.
    uint32_t reserve_anchor(const std::vector<RegionCandidate>& sorted,
                            size_t region_cap) const {
        for (const auto& entry : sorted) {
            if (try_reserve_anchor(entry.region, region_cap))
                return entry.region;
        }
        return open_region_with_anchor();
    }

    // Admit an in-flight vector with an already-computed distance into the top-k
    // heap. Keeps the k smallest (dist, tag) pairs; ties keep the smaller tag.
    void admit_scored(T dist, TagT tag, size_t k, MergeHeap& top) const {
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
        test_fresh_val_exact_scores_.fetch_add(1, std::memory_order_relaxed);
#endif
        const std::pair<T, TagT> cand(dist, tag);
        if (top.size() < k) {
            top.push(cand);
            return;
        }
        // Full: drop unless better than the current worst (covers farther dist and equal-dist larger tag).
        if (!(cand < top.top())) return;
        top.push(cand);
        top.pop();  // evict the worst (largest (dist, tag))
    }

    void normalize_vector(T* data, size_t count) const {
        for (size_t i = 0; i < count; ++i) {
            T* vec = data + i * dim_;
            float norm = 0;
            for (size_t j = 0; j < dim_; ++j) norm += vec[j] * vec[j];
            norm = 1.0f / (sqrt(norm) + 1e-30f);
            for (size_t j = 0; j < dim_; ++j) vec[j] *= norm;
        }
    }

    // Oldest still-active batch id = the window reclaim horizon (older batches a
    // reader needs are held by pins). REQUIRES active_insert_batch_mu_.
    uint64_t oldest_active_epoch() const {
        return active_insert_batches_.empty()
                   ? annchor::SlideWindow<T>::kInf
                   : active_insert_batches_.front().id;
    }

    // Allocate the window from the first online batch, never during build.
    void maybe_init_slide_window(size_t count) const {
        if (inflight_window_inited_) return;
        // Allocate after a runtime false-to-true toggle as well.
        if (dim_ == 0 || count == 0 ||
            !(std::is_same<T, float>::value && metric_ == METRIC_L2)) {
            inflight_window_inited_ = true;
            return;
        }
        const size_t batches = cfg_.slide_window_cap_batches;
        const size_t rows_per_batch = std::max(count, cfg_.batch_size);
        const size_t max_capacity = std::numeric_limits<uint32_t>::max();
        if (batches == 0 || rows_per_batch > max_capacity / batches)
            throw std::length_error("invalid slide-window capacity");

        inflight_window_.configure(dim_, rows_per_batch * batches);
        inflight_window_inited_ = true;
    }

    size_t register_active_insert_batch(
                                        const T* data, const TagT* tags,
                                        const std::vector<annchor::labeltype>&
                                            graph_labels,
                                        size_t count,
                                        const uint32_t* provisional_rows,
                                        annchor::tableint* version_begin_out,
                                        size_t* version_end_out,
                                        std::atomic<annchor::tableint>** ids_out,
                                        size_t* ids_count_out) const {
        *version_begin_out = kUnassignedInternalId;
        *version_end_out = 0;
        *ids_out = nullptr;
        *ids_count_out = 0;
        if (!data || !tags || count == 0 || graph_labels.size() != count)
            return 0;
        ActiveInsertBatch batch;
        batch.labels.assign(tags, tags + count);  // independent work, off-lock
        batch.internal_ids =
            std::make_unique<std::atomic<annchor::tableint>[]>(count);
        batch.internal_id_count = count;
        for (size_t i = 0; i < count; ++i)
            batch.internal_ids[i].store(kUnassignedInternalId,
                                        std::memory_order_relaxed);
        if (is_region_filter_enabled()) {
            const bool shard_timing = cfg_.fresh_validation_timing;
            std::chrono::steady_clock::time_point shard_t0;
            if (shard_timing) shard_t0 = std::chrono::steady_clock::now();
            batch.region_shard = build_batch_region_shard(
                count, /*final_ids=*/nullptr, provisional_rows);
            if (shard_timing)
                fresh_val_shard_build_accum(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - shard_t0)
                        .count(),
                    count, /*final=*/false);
            batch.shard_generation = 1;
        }
        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        cleanup_retired_insert_batches(index_->getCommitViewLimit());
        // Assign the batch id UNDER the lock so id order == push order == window-
        // append order (SlideWindow's ascending-epoch invariant).
        const size_t bid = active_insert_batch_next_id_++;
        batch.id = bid;
        active_insert_batches_.push_back(std::move(batch));
        try {
            // Registry insert + window append are one transaction: a failed alloc
            // cannot leave a ghost active batch behind.
            maybe_init_slide_window(count);
            if (inflight_window_.enabled()) {
                if (!inflight_window_.append(bid, data, (uint32_t)count))
                    throw std::runtime_error(
                        "in-flight batch exceeds slide-window capacity");
                inflight_window_.reclaim(oldest_active_epoch());
            }
        } catch (...) {
            active_insert_batches_.pop_back();
            --active_insert_batch_next_id_;
            *ids_out = nullptr;
            *ids_count_out = 0;
            throw;
        }
        try {
            // M1 registration and M2 staging share the read-entry mutex.
            const auto range = index_->reserveBatchRange(graph_labels);
            ActiveInsertBatch& registered = active_insert_batches_.back();
            registered.version_begin = range.begin;
            registered.version_end = range.end;
            for (size_t i = 0; i < count; ++i)
                registered.internal_ids[i].store(
                    static_cast<annchor::tableint>(range.begin + i),
                    std::memory_order_release);
            *version_begin_out = range.begin;
            *version_end_out = range.end;
            *ids_out = registered.internal_ids.get();
            *ids_count_out = count;
        } catch (...) {
            // Registration is already visible, so failure is fail-stop.
            ActiveInsertBatch& failed = active_insert_batches_.back();
            failed.failed_retained = true;
            failed.retired = true;
            service_failed_.store(true, std::memory_order_release);
            ++active_view_generation_;
            throw;
        }
        ++active_view_generation_;
        // Regions are NOT windowed: recorded in node_regions_ at assign; the merge reads them, no per-batch slice.
        return bid;
    }

    // Publish the final shard unless the whole batch is already committed.
    void publish_final_region_shard(size_t id,
                                    const std::atomic<annchor::tableint>*
                                        internal_ids,
                                    size_t count) const {
        if (id == 0 || !internal_ids || count == 0 ||
            !is_region_filter_enabled())
            return;
        const size_t commit_wm = index_->getCommitViewLimit();
        bool has_fresh = false;
        for (size_t i = 0; i < count; ++i) {
            const annchor::tableint iid =
                internal_ids[i].load(std::memory_order_acquire);
            if (iid == kUnassignedInternalId ||
                static_cast<size_t>(iid) >= commit_wm) {
                has_fresh = true;
                break;
            }
        }
        if (!has_fresh) return;
        std::vector<annchor::tableint> final_ids(count);
        for (size_t i = 0; i < count; ++i)
            final_ids[i] =
                internal_ids[i].load(std::memory_order_acquire);

        std::shared_ptr<const FreshRegionShard> provisional;
        uint64_t generation = 0;
        {
            std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
            const auto it = std::find_if(
                active_insert_batches_.begin(), active_insert_batches_.end(),
                [id](const ActiveInsertBatch& batch) {
                    return batch.id == id;
                });
            if (it == active_insert_batches_.end()) return;
            provisional = it->region_shard;
            generation = it->shard_generation;
        }
        const bool shard_timing = cfg_.fresh_validation_timing;
        std::chrono::steady_clock::time_point shard_t0;
        if (shard_timing) shard_t0 = std::chrono::steady_clock::now();
        auto final_shard = build_batch_region_shard(
            count, final_ids.data(), /*provisional_rows=*/nullptr,
            provisional.get());
        if (shard_timing)
            fresh_val_shard_build_accum(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - shard_t0)
                    .count(),
                count, /*final=*/true);
        {
            std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
            const auto it = std::find_if(
                active_insert_batches_.begin(), active_insert_batches_.end(),
                [id](const ActiveInsertBatch& batch) {
                    return batch.id == id;
                });
            if (it == active_insert_batches_.end() ||
                it->shard_generation != generation)
                return;
            it->region_shard = std::move(final_shard);
            ++it->shard_generation;
            ++active_view_generation_;
        }
    }

    void retire_active_insert_batch_impl(size_t id) const {
        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        auto it = std::find_if(
            active_insert_batches_.begin(), active_insert_batches_.end(),
            [id](const ActiveInsertBatch& batch) { return batch.id == id; });
        if (it == active_insert_batches_.end()) return;
        // Keep a blocked later batch in Delta until c_R reaches its end.
        it->retired = true;
        cleanup_retired_insert_batches(index_->getCommitViewLimit());
        if (inflight_window_.enabled())
            inflight_window_.reclaim(oldest_active_epoch());
    }

    void fail_active_insert_batch_impl(size_t id) const {
        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        auto it = std::find_if(
            active_insert_batches_.begin(), active_insert_batches_.end(),
            [id](const ActiveInsertBatch& batch) { return batch.id == id; });
        if (it == active_insert_batches_.end()) return;
        // Keep published batches for prior answers; poison blocks new reads.
        it->failed_retained = true;
        it->retired = true;
        ++active_view_generation_;
        // Wake any control-plane waiter so it can observe the service poison.
        if (insert_first_enabled_.load(std::memory_order_relaxed))
            insert_first_cv_.notify_all();
    }

    void cleanup_retired_insert_batches(size_t commit_wm) const {
        const size_t before = active_insert_batches_.size();
        active_insert_batches_.erase(
            std::remove_if(
                active_insert_batches_.begin(), active_insert_batches_.end(),
                [commit_wm](const ActiveInsertBatch& batch) {
                    if (batch.failed_retained || !batch.retired ||
                        batch.internal_id_count != batch.labels.size() ||
                        batch.version_begin == kUnassignedInternalId)
                        return false;
                    return batch.version_end <= commit_wm;
                }),
            active_insert_batches_.end());
        // Insert-first: a removed batch may advance the oldest active id -> wake waiters (~free when off).
        if (active_insert_batches_.size() != before &&
            insert_first_enabled_.load(std::memory_order_relaxed))
            insert_first_cv_.notify_all();
        if (active_insert_batches_.size() != before)
            ++active_view_generation_;
    }

    // Capture active in-flight batches (labels + slice pointers) under the register
    // mutex (none disappears before the hold). REQUIRES the mutex; returns the oldest needed id.
    uint64_t collect_inflight_locked(
        std::vector<TagT>& out, std::vector<const T*>& out_src,
        size_t& commit_wm, size_t& latest_wm,
        FreshRegionCtx* region_out = nullptr,
        std::vector<InflightRun>* runs_out = nullptr,
        bool commit_wm_is_frozen = false) const {
        out.clear();
        out_src.clear();
        if (runs_out) runs_out->clear();
        if (region_out) {
            region_out->region_stride = 0;
            region_out->shard_views.clear();
#ifdef ANNCHOR_ENABLE_TEST_HOOKS
            region_out->region_tags.clear();
            region_out->region_row_off.clear();
            region_out->region_csr_regions.clear();
            region_out->region_csr_off.clear();
            region_out->region_csr_idx.clear();
#endif
            region_out->missing_idx.clear();
            region_out->resolved = 0;
            region_out->provisional = 0;
            region_out->region_id_limit =
                region_count_.load(std::memory_order_acquire);
        }
        if (!commit_wm_is_frozen)
            commit_wm = index_->getCommitViewLimit();
        cleanup_retired_insert_batches(commit_wm);
        if (inflight_window_.enabled())
            inflight_window_.reclaim(oldest_active_epoch());
        // Visibility uses whole batch ranges, not this diagnostic high-water.
        latest_wm = index_->getCurrentElementCount();
        const bool win = inflight_window_.enabled();
        // Record which batches are in-flight + each vector slice; the reader hold
        // keeps them alive to the merge. Regions read separately at merge.
        uint64_t oldest = annchor::SlideWindow<T>::kInf;
        for (const auto& batch : active_insert_batches_) {
            if (batch.version_begin == kUnassignedInternalId) {
                if (batch.failed_retained) continue;
                throw std::logic_error(
                    "ANNchor active batch has no registered M1 version");
            }
            if (static_cast<size_t>(batch.version_begin) < commit_wm &&
                batch.version_end > commit_wm)
                throw std::logic_error(
                    "ANNchor commit watermark split a registered batch");
            if (batch.version_end <= commit_wm) continue;
            FreshRegionShardView shard_view;
            if (region_out && batch.region_shard) {
                shard_view.shard = batch.region_shard;
                region_out->region_stride = std::max(
                    region_out->region_stride,
                    shard_view.shard->region_stride);
                region_out->region_id_limit = std::max(
                    region_out->region_id_limit,
                    shard_view.shard->region_id_limit);
            }
            bool shard_has_live = false;
            uint32_t wc = 0;
            const T* wbase =
                win ? inflight_window_.locate(batch.id, wc) : nullptr;
            size_t j = 0;
            uint32_t run_begin = 0;
            uint32_t run_count = 0;
            const T* run_base = nullptr;
            auto close_run = [&] {
                if (runs_out && run_count > 0)
                    runs_out->push_back(
                        InflightRun{run_begin, run_count, run_base});
                run_begin = 0;
                run_count = 0;
                run_base = nullptr;
            };
            for (TagT label : batch.labels) {
                // Per-row IDs only validate the batch-level decision.
                const annchor::tableint iid =
                    j < batch.internal_id_count
                        ? batch.internal_ids[j].load(std::memory_order_acquire)
                        : kUnassignedInternalId;
                if (iid == kUnassignedInternalId ||
                    static_cast<size_t>(iid) < commit_wm)
                    throw std::logic_error(
                        "ANNchor registered row escaped its batch boundary");
                if (batch.id < oldest) oldest = batch.id;
                if (out.size() >= std::numeric_limits<uint32_t>::max())
                    throw std::overflow_error(
                        "ANNchor M2 active-delta index overflow");
                const uint32_t flat = static_cast<uint32_t>(out.size());
                const T* src = (wbase && j < wc) ? wbase + j * dim_ : nullptr;
                out.push_back(label);
                out_src.push_back(src);
                if (src) {
                    const bool extends =
                        run_count > 0 &&
                        flat == static_cast<uint32_t>(run_begin + run_count) &&
                        src == run_base + static_cast<size_t>(run_count) * dim_;
                    if (extends) {
                        ++run_count;
                    } else {
                        close_run();
                        run_begin = flat;
                        run_count = 1;
                        run_base = src;
                    }
                } else {
                    close_run();
                }
                if (region_out) {
                    FreshRegionRowKind kind = FreshRegionRowKind::kMissing;
                    if (shard_view.shard &&
                        j < shard_view.shard->row_kind.size()) {
                        if (j >= std::numeric_limits<uint32_t>::max())
                            throw std::overflow_error(
                                "ANNchor M2 row-shard ordinal overflow");
                        if (!shard_has_live) {
                            shard_view.flat_begin = flat;
                            shard_view.local_begin =
                                static_cast<uint32_t>(j);
                            shard_view.live_count = 1;
                        } else if (flat != shard_view.flat_begin +
                                               shard_view.live_count) {
                            throw std::logic_error(
                                "ANNchor M2 row-shard flat range split");
                        } else {
                            const uint32_t local =
                                static_cast<uint32_t>(j);
                            const uint32_t dense_next =
                                shard_view.local_begin +
                                shard_view.live_count;
                            if (shard_view.live_local.empty() &&
                                local != dense_next) {
                                shard_view.live_local.reserve(
                                    batch.labels.size());
                                for (uint32_t prior = 0;
                                     prior < shard_view.live_count; ++prior)
                                    shard_view.live_local.push_back(
                                        shard_view.local_begin + prior);
                            }
                            if (!shard_view.live_local.empty())
                                shard_view.live_local.push_back(local);
                            ++shard_view.live_count;
                        }
                        shard_has_live = true;
                        kind = static_cast<FreshRegionRowKind>(
                            shard_view.shard->row_kind[j]);
                    }
                    if (kind == FreshRegionRowKind::kResolved)
                        ++region_out->resolved;
                    else if (kind == FreshRegionRowKind::kProvisional)
                        ++region_out->provisional;
                    else
                        region_out->missing_idx.push_back(flat);
                }
                ++j;
            }
            close_run();
            if (region_out && shard_has_live) {
                const FreshRegionShard& shard = *shard_view.shard;
                const size_t view_size = shard_view.size();
                if (shard.region_row_off.size() != shard.row_count + 1 ||
                    shard.region_row_off.back() > shard.region_tags.size() ||
                    view_size == 0 ||
                    shard_view.local_at(view_size - 1) >= shard.row_count ||
                    static_cast<size_t>(shard_view.flat_begin) +
                            view_size >
                        out.size())
                    throw std::logic_error(
                        "ANNchor M2 immutable row-shard invariant failure");
                region_out->shard_views.push_back(std::move(shard_view));
            }
        }
        return oldest;
    }

    size_t collect_inflight(
        std::vector<TagT>& out, std::vector<const T*>& out_src,
        size_t& commit_wm, size_t& latest_wm,
        typename annchor::SlideWindow<T>::Hold& hold,
        FreshRegionCtx* region_out = nullptr,
        std::vector<InflightRun>* runs_out = nullptr) const {
        hold = nullptr;
        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        const uint64_t oldest = collect_inflight_locked(
            out, out_src, commit_wm, latest_wm, region_out, runs_out);
        if (inflight_window_.enabled() && !out.empty() &&
            oldest != annchor::SlideWindow<T>::kInf) {
            // Hold the oldest needed batch; reclaim is front-to-back, so this protects every newer slice until the merge releases.
            hold = inflight_window_.acquire(oldest);
            // Absent only if that batch vanished (impossible under this mutex); null the slices so the merge aborts, not read freed memory.
            if (!hold) std::fill(out_src.begin(), out_src.end(), nullptr);
        }
        return out.size();
    }

    // Epoch-cached fresh snapshot. The per-query setup depends only on (batch ids, next id,
    // commit wm), which change only on insert events; rebuilt there, queries reuse it after a fp check.
    struct FreshEpochSnapshot {
        uint64_t seq{0};   // build sequence; publish is newest-wins gated
        uint64_t fp{0};
        size_t commit_wm{0};
        size_t latest_wm{0};
        bool want_region_view{false};
        std::vector<TagT> tags;
        std::vector<const T*> src;
        std::vector<InflightRun> runs;
        FreshRegionCtx rg;
    };

    // Fingerprint of everything the collected set depends on. REQUIRES
    // active_insert_batch_mu_.
    uint64_t fresh_state_fp_locked(size_t commit_wm) const {
        uint64_t h = 1469598103934665603ull;  // FNV-1a
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(commit_wm);
        // next_id is fingerprinted too: a register-then-abort keeps the same id-set but advances next_id (and latest_wm).
        mix(active_insert_batch_next_id_);
        mix(active_view_generation_);
        return h;
    }

    // Rebuild + publish the snapshot (insert-side events only).
    void rebuild_fresh_snapshot() const {
        if (!cfg_.enable_fresh_validation ||
            !fresh_validation_enabled_.load(std::memory_order_acquire))
            return;
        const bool view_timing = cfg_.fresh_validation_timing;
        std::chrono::steady_clock::time_point view_t0;
        if (view_timing) view_t0 = std::chrono::steady_clock::now();
        auto snap = std::make_shared<FreshEpochSnapshot>();
        snap->want_region_view = is_region_filter_enabled();
        {
            std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
            collect_inflight_locked(snap->tags, snap->src, snap->commit_wm,
                                    snap->latest_wm,
                                    snap->want_region_view ? &snap->rg
                                                           : nullptr,
                                    &snap->runs);
            snap->fp = fresh_state_fp_locked(snap->commit_wm);
            snap->seq = ++fresh_snapshot_seq_;  // under the registry mutex
        }
        if (view_timing)
            fresh_val_view_build_accum(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - view_t0)
                    .count(),
                snap->tags.size());
        if (cfg_.debug_rows && snap->want_region_view) {
            static std::atomic<uint64_t> dbg_n{0};
            if ((dbg_n.fetch_add(1, std::memory_order_relaxed) & 63) == 0)
                std::fprintf(stderr,
                             "[rows] n=%zu resolved=%zu prov=%zu missing=%zu "
                             "rows=sharded gate=%s cut=%.3f\n",
                             snap->tags.size(), snap->rg.resolved,
                             snap->rg.provisional,
                             snap->rg.missing_idx.size(),
                             backlog_engages_filter(snap->rg) ? "OPEN"
                                                              : "closed",
                             cut_fraction());
        }
        std::lock_guard<std::mutex> pub(fresh_snapshot_mu_);
        // Newest-wins: a slower rebuild of an older state must not clobber a newer snapshot.
        if (!fresh_snapshot_ || snap->seq > fresh_snapshot_->seq)
            fresh_snapshot_ = std::move(snap);
    }

    void rebuild_fresh_snapshot_best_effort() const noexcept {
        // Coalesce structural rebuild requests behind one builder.
        const uint64_t request =
            fresh_snapshot_rebuild_requested_.fetch_add(
                1, std::memory_order_acq_rel) +
            1;
        try {
            std::unique_lock<std::mutex> build_guard(
                fresh_snapshot_build_mu_);
            if (fresh_snapshot_rebuild_completed_ >= request) return;
            const uint64_t target = fresh_snapshot_rebuild_requested_.load(
                std::memory_order_acquire);
            try {
                rebuild_fresh_snapshot();
            } catch (...) {
                // Cache-only: leave this generation incomplete so a later
                // structural event retries; readers reject the stale cache.
                return;
            }
            fresh_snapshot_rebuild_completed_ = target;
        } catch (...) {
            // A mutex failure cannot make the cache authoritative; queries
            // continue through the fingerprint-checked local exact fallback.
        }
    }

    // Capture the commit view and matching registry state atomically.
    size_t capture_fresh_batch(FreshBatchSetup& setup,
                               bool want_region_view,
                               size_t& latest_wm) const {
        std::shared_ptr<const FreshEpochSnapshot> candidate;
        {
            std::lock_guard<std::mutex> pub(fresh_snapshot_mu_);
            candidate = fresh_snapshot_;
        }

        std::lock_guard<std::mutex> guard(active_insert_batch_mu_);
        setup.commit_view_pin.emplace(index_->pinCurrentCommitView());
        setup.wm = setup.commit_view_pin->view_limit();

        if (candidate && candidate->want_region_view == want_region_view &&
            candidate->commit_wm == setup.wm &&
            fresh_state_fp_locked(setup.wm) == candidate->fp) {
            if (inflight_window_.enabled() && !candidate->tags.empty()) {
                setup.hold =
                    inflight_window_.acquire(oldest_active_epoch());
            }
            if (candidate->tags.empty() || setup.hold) {
                setup.epoch_snap = std::move(candidate);
                latest_wm = setup.epoch_snap->latest_wm;
                return setup.epoch_snap->tags.size();
            }
        }

        setup.hold = nullptr;
        const uint64_t oldest = collect_inflight_locked(
            setup.tags, setup.src, setup.wm, latest_wm,
            want_region_view ? &setup.local_rg : nullptr, &setup.runs,
            /*commit_wm_is_frozen=*/true);
        if (inflight_window_.enabled() && !setup.tags.empty() &&
            oldest != annchor::SlideWindow<T>::kInf) {
            setup.hold = inflight_window_.acquire(oldest);
            if (!setup.hold)
                std::fill(setup.src.begin(), setup.src.end(), nullptr);
        }
        return setup.tags.size();
    }

    struct ActiveInsertBatch {
        size_t id{0};
        annchor::tableint version_begin{kUnassignedInternalId};
        size_t version_end{0};
        std::vector<TagT> labels;
        std::unique_ptr<std::atomic<annchor::tableint>[]> internal_ids;
        size_t internal_id_count{0};
        bool retired{false};
        bool failed_retained{false};
        std::shared_ptr<const FreshRegionShard> region_shard;
        uint64_t shard_generation{0};
    };

    static constexpr annchor::tableint kUnassignedInternalId =
        std::numeric_limits<annchor::tableint>::max();

    mutable std::mutex active_insert_batch_mu_;
    mutable std::vector<ActiveInsertBatch> active_insert_batches_;
    mutable std::mutex fresh_snapshot_mu_;
    mutable std::mutex fresh_snapshot_build_mu_;
    mutable std::atomic<uint64_t> fresh_snapshot_rebuild_requested_{0};
    mutable uint64_t fresh_snapshot_rebuild_completed_{0};
    mutable std::shared_ptr<const FreshEpochSnapshot> fresh_snapshot_;
    mutable uint64_t fresh_snapshot_seq_ = 0;  // guarded by active_insert_batch_mu_
    // Contiguous in-flight-vector window: inserts copy each batch in and reclaim the commit tail. Guarded by active_insert_batch_mu_.
    mutable annchor::SlideWindow<T> inflight_window_;
    mutable bool inflight_window_inited_ = false;
    mutable size_t active_insert_batch_next_id_{1};  // guarded by batch mutex
    mutable uint64_t active_view_generation_{0};  // guarded by batch mutex
    // Insert-first state; guarded by active_insert_batch_mu_ + cv. Default OFF; see insert_first_gate().
    std::atomic<bool> insert_first_enabled_{false};
    std::atomic<int64_t> insert_first_tau_ns_{
        50000000};  // read's grace bound (50ms default)
    mutable std::condition_variable
        insert_first_cv_;  // notified at batch retire/cleanup/abort
    std::atomic<uint64_t> insert_first_gated_batches_{
        0};  // reads that actually waited
    std::atomic<uint64_t> insert_first_waited_ns_total_{
        0};  // total gated wait time (ns)
    std::atomic<uint64_t> insert_first_timeouts_{
        0};  // reads that overtook after tau

    mutable std::shared_mutex region_mu_;
    mutable std::atomic<bool> service_failed_{false};
    mutable std::atomic<size_t> region_built_limit_{0};
    mutable std::vector<RegionSet>
        node_regions_;  // fixed-size (max_elements), never resized after ctor
    // Packed anchor and publish flag used for open-set marking.
    mutable std::vector<std::atomic<uint32_t>>
        node_anchor_;  // fixed-size (max_elements)
    mutable std::vector<std::atomic<size_t>> region_sizes_;
    // region_sizes_ is pre-sized to max_elements. Only opened slots are live;
    // each is an atomic anchor reservation count bounded by H.
    mutable std::atomic<size_t> region_count_{0};
    tbb::task_arena arena_;
};
