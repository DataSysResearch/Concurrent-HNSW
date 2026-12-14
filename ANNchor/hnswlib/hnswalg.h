#ifndef ANNCHOR_MVCC_HNSWALG_H
#define ANNCHOR_MVCC_HNSWALG_H

#include <assert.h>
#include <stdlib.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hnswlib.h"
#include "undo_log.h"
#include "visited_list_pool.h"

namespace annchor {

// Pin table for commit views: 256-slot chunks appended on demand and kept for
// the tracker's lifetime, so a held slot stays valid and registration never fails.
class SnapshotTracker {
   public:
    static constexpr size_t kChunkSlots = 256;
    static constexpr long INACTIVE = std::numeric_limits<long>::max();

   private:
    struct alignas(64) Slot {  // Cache-line aligned
        std::atomic<long> timestamp{INACTIVE};
        std::atomic<int64_t> acquired_ns{0};  // 0 = unknown; stamped only with ages on
    };
    struct Chunk {
        Slot slots[kChunkSlots];
        std::atomic<Chunk *> next{nullptr};
    };

    Chunk head_;
    std::atomic<size_t> next_slot_{0};
    std::mutex grow_mu_;
    bool record_ages_{false};  // set before the first pin

    static int64_t now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    static bool try_enter(Slot &slot, long timestamp) {
        long expected = INACTIVE;
        return slot.timestamp.compare_exchange_strong(
            expected, timestamp, std::memory_order_acq_rel,
            std::memory_order_relaxed);
    }

    // Returns the tail chunk if every slot from `from` onward is taken.
    static Slot *try_enter_from(Chunk *from, size_t start, long timestamp,
                                Chunk **tail) {
        for (Chunk *c = from; c; c = c->next.load(std::memory_order_acquire)) {
            for (size_t off = 0; off < kChunkSlots; ++off) {
                Slot &slot = c->slots[(start + off) % kChunkSlots];
                if (try_enter(slot, timestamp)) return &slot;
            }
            *tail = c;
        }
        return nullptr;
    }

    Slot *acquire_and_enter(long timestamp) {
        const size_t start =
            next_slot_.fetch_add(1, std::memory_order_relaxed) % kChunkSlots;
        Chunk *tail = &head_;
        if (Slot *slot = try_enter_from(&head_, start, timestamp, &tail))
            return slot;
        std::lock_guard<std::mutex> lock(grow_mu_);
        // Recheck from the tail: another pin may have appended a chunk.
        if (Slot *slot = try_enter_from(tail, start, timestamp, &tail))
            return slot;
        Chunk *fresh = new Chunk;
        fresh->slots[0].timestamp.store(timestamp, std::memory_order_relaxed);
        tail->next.store(fresh, std::memory_order_release);  // publishes the pin
        return &fresh->slots[0];
    }

    static void exit(Slot *slot) {
        slot->timestamp.store(INACTIVE, std::memory_order_release);
    }

   public:
    SnapshotTracker() = default;
    SnapshotTracker(const SnapshotTracker &) = delete;
    SnapshotTracker &operator=(const SnapshotTracker &) = delete;
    ~SnapshotTracker() {
        Chunk *c = head_.next.load(std::memory_order_relaxed);
        while (c) {
            Chunk *next = c->next.load(std::memory_order_relaxed);
            delete c;
            c = next;
        }
    }

    class Guard {
       private:
        Slot *slot_{nullptr};
        bool aged_{false};

       public:
        Guard() noexcept = default;

        Guard(SnapshotTracker *tracker, long timestamp) {
            if (!tracker) return;
            slot_ = tracker->acquire_and_enter(timestamp);
            if (tracker->record_ages_) {
                aged_ = true;
                slot_->acquired_ns.store(now_ns(), std::memory_order_relaxed);
            }
        }

        ~Guard() { release(); }

        void release() noexcept {
            if (!slot_) return;
            if (aged_) slot_->acquired_ns.store(0, std::memory_order_relaxed);
            exit(slot_);
            slot_ = nullptr;
        }

        Guard(const Guard &) = delete;
        Guard &operator=(const Guard &) = delete;

        Guard(Guard &&other) noexcept : slot_(other.slot_), aged_(other.aged_) {
            other.slot_ = nullptr;
        }

        Guard &operator=(Guard &&other) noexcept {
            if (this != &other) {
                release();
                slot_ = other.slot_;
                aged_ = other.aged_;
                other.slot_ = nullptr;
            }
            return *this;
        }
    };

    // Stamp pin acquisition times (for the oldest pin age); set before any pin.
    void setRecordAges(bool enabled) noexcept { record_ages_ = enabled; }

    size_t capacity() const {
        size_t n = 0;
        for (const Chunk *c = &head_; c; c = c->next.load(std::memory_order_acquire))
            n += kChunkSlots;
        return n;
    }

    long min_active_snapshot() const {
        long min_ts = INACTIVE;
        for (const Chunk *c = &head_; c; c = c->next.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < kChunkSlots; i++) {
                const long ts = c->slots[i].timestamp.load(std::memory_order_acquire);
                if (ts != INACTIVE && ts < min_ts) min_ts = ts;
            }
        }
        return min_ts;
    }

    // Active pins and the age of the oldest stamped one (0 without ages).
    void active_pin_stats(size_t &active, int64_t &oldest_age_ns) const {
        active = 0;
        int64_t oldest = 0;
        for (const Chunk *c = &head_; c; c = c->next.load(std::memory_order_acquire)) {
            for (size_t i = 0; i < kChunkSlots; i++) {
                const Slot &s = c->slots[i];
                if (s.timestamp.load(std::memory_order_acquire) == INACTIVE)
                    continue;
                ++active;
                const int64_t t = s.acquired_ns.load(std::memory_order_relaxed);
                if (t > 0 && (oldest == 0 || t < oldest)) oldest = t;
            }
        }
        const int64_t now = now_ns();
        oldest_age_ns = (oldest > 0 && now > oldest) ? now - oldest : 0;
    }
};

// Move-only ownership of one active commit-view watermark.  The owner keeps
// the prune-log GC horizon behind view_limit() until destruction.
class CommitViewPin {
   private:
    size_t view_limit_{0};
    SnapshotTracker::Guard guard_;
    SnapshotTracker *tracker_{nullptr};
    std::mutex *watermark_mu_{nullptr};
    std::atomic<long> *global_commit_wm_{nullptr};
    std::atomic<long> *gc_horizon_{nullptr};

    void release() noexcept {
        if (!tracker_) return;
        // Retire the view before refreshing the safe GC threshold.
        guard_.release();
        try {
            std::lock_guard<std::mutex> lock(*watermark_mu_);
            long safe = tracker_->min_active_snapshot();
            const long committed =
                global_commit_wm_->load(std::memory_order_acquire);
            const long committed_limit = committed < 0 ? 0 : committed + 1;
            if (safe == SnapshotTracker::INACTIVE || safe > committed_limit)
                safe = committed_limit;
            gc_horizon_->store(safe, std::memory_order_release);
        } catch (...) {
            // A failed refresh is conservative: the previous horizon remains
            // in force and a later commit/pin release retries it.
        }
        tracker_ = nullptr;
        watermark_mu_ = nullptr;
        global_commit_wm_ = nullptr;
        gc_horizon_ = nullptr;
    }

   public:
    CommitViewPin(SnapshotTracker *tracker, size_t view_limit,
                  std::mutex *watermark_mu,
                  std::atomic<long> *global_commit_wm,
                  std::atomic<long> *gc_horizon)
        : view_limit_(view_limit),
          guard_(tracker, static_cast<long>(view_limit)),
          tracker_(tracker),
          watermark_mu_(watermark_mu),
          global_commit_wm_(global_commit_wm),
          gc_horizon_(gc_horizon) {}
    ~CommitViewPin() { release(); }
    CommitViewPin(const CommitViewPin &) = delete;
    CommitViewPin &operator=(const CommitViewPin &) = delete;
    CommitViewPin(CommitViewPin &&other) noexcept
        : view_limit_(other.view_limit_),
          guard_(std::move(other.guard_)),
          tracker_(other.tracker_),
          watermark_mu_(other.watermark_mu_),
          global_commit_wm_(other.global_commit_wm_),
          gc_horizon_(other.gc_horizon_) {
        other.tracker_ = nullptr;
        other.watermark_mu_ = nullptr;
        other.global_commit_wm_ = nullptr;
        other.gc_horizon_ = nullptr;
    }
    CommitViewPin &operator=(CommitViewPin &&other) noexcept {
        if (this != &other) {
            release();
            view_limit_ = other.view_limit_;
            guard_ = std::move(other.guard_);
            tracker_ = other.tracker_;
            watermark_mu_ = other.watermark_mu_;
            global_commit_wm_ = other.global_commit_wm_;
            gc_horizon_ = other.gc_horizon_;
            other.tracker_ = nullptr;
            other.watermark_mu_ = nullptr;
            other.global_commit_wm_ = nullptr;
            other.gc_horizon_ = nullptr;
        }
        return *this;
    }

    size_t view_limit() const noexcept { return view_limit_; }

    bool protects(const SnapshotTracker *tracker,
                  size_t view_limit) const noexcept {
        return tracker_ == tracker && view_limit_ == view_limit;
    }
};

typedef unsigned int tableint;
typedef unsigned int linklistsizeint;

// Bounded search evidence: final ids and expanded level-0 nodes only.
struct M2SearchResultIds {
    static constexpr size_t kExpansionFactor = 4;
    std::vector<tableint> ids;
    std::vector<tableint> expanded_ids;
    size_t limit{0};
    size_t expansion_limit{0};
    bool result_overflow{false};
    bool expansion_overflow{false};
    bool complete{true};

    static bool checked_expansion_hint(size_t effective_ef,
                                       size_t& hint) noexcept {
        if (effective_ef > std::numeric_limits<size_t>::max() /
                               kExpansionFactor) {
            hint = 0;
            return false;
        }
        hint = effective_ef * kExpansionFactor;
        return true;
    }

    void reset(size_t result_hint, size_t expansion_hint) {
        ids.clear();
        expanded_ids.clear();
        limit = result_hint;
        expansion_limit = expansion_hint;
        result_overflow = false;
        expansion_overflow = false;
        complete = true;
        if (ids.capacity() < result_hint) ids.reserve(result_hint);
        if (expanded_ids.capacity() < expansion_hint)
            expanded_ids.reserve(expansion_hint);
    }

    bool append_no_grow(tableint id) noexcept {
        if (!complete) return false;
        if (ids.size() >= limit || ids.size() >= ids.capacity()) {
            result_overflow = true;
            complete = false;
            return false;
        }
        ids.push_back(id);
        return true;
    }

    bool append_expansion_no_grow(tableint id) noexcept {
        if (!complete) return false;
        if (expanded_ids.size() >= expansion_limit ||
            expanded_ids.size() >= expanded_ids.capacity()) {
            expansion_overflow = true;
            complete = false;
            return false;
        }
        expanded_ids.push_back(id);
        return true;
    }
};

// Per-thread sink set immediately around searchKnn; never escapes that query.
inline thread_local M2SearchResultIds* g_m2_result_ids_collect = nullptr;

// Prune-log replay of one query; filled only while a sink is installed.
struct QueryReplayStats {
    uint64_t scanned_records{0};  // records read at nodes needing recovery
    uint64_t replayed_edges{0};   // pruned edges restored into the view
    uint64_t replay_ns{0};
};
inline thread_local QueryReplayStats* g_query_replay_stats_collect = nullptr;

// Installs a replay sink on this thread for one query; null leaves counting off.
class QueryReplayScope {
    QueryReplayStats* sink_;
    QueryReplayStats* prev_{nullptr};

   public:
    explicit QueryReplayScope(QueryReplayStats* sink) : sink_(sink) {
        if (sink_) {
            prev_ = g_query_replay_stats_collect;
            g_query_replay_stats_collect = sink_;
        }
    }
    ~QueryReplayScope() {
        if (sink_) g_query_replay_stats_collect = prev_;
    }
    QueryReplayScope(const QueryReplayScope&) = delete;
    QueryReplayScope& operator=(const QueryReplayScope&) = delete;
};

// Prune-log and pin state for frequent sampling; see undoLogQuickStats().
struct UndoLogQuickStats {
    size_t commit_wm{0};
    long gc_horizon{-1};
    size_t active_pins{0};
    double oldest_pin_age_ms{0.0};
    size_t appended_records{0};
    size_t retired_records{0};
    size_t freed_records{0};
    size_t live_records{0};      // appended - retired
    size_t retained_records{0};  // appended - freed
    size_t record_bytes{0};
    size_t capacity_bytes{0};
    size_t fixed_bytes{0};
    size_t sweep_passes{0};
    size_t sweep_cursor{0};
};

template <typename dist_t>
class HierarchicalNSW : public AlgorithmInterface<dist_t> {
   public:
    static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
    static const unsigned char DELETE_MARK = 0x01;
    // two-stage insert landing sentinel: no precomputed level-0 entry.
    static constexpr tableint kNoLanding =
        std::numeric_limits<tableint>::max();

    size_t max_elements_{0};
    mutable std::atomic<size_t> cur_element_count{
        0};  // current number of elements
    size_t size_data_per_element_{0};
    size_t size_links_per_element_{0};
    mutable std::atomic<size_t> num_deleted_{0};  // number of deleted elements
    size_t M_{0};
    size_t maxM_{0};
    size_t maxM0_{0};
    size_t ef_construction_{0};
    size_t ef_{0};

    double mult_{0.0}, revSize_{0.0};
    int maxlevel_{0};
    size_t num_threads_{1};

    std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

    // Locks operations with element by label value
    mutable std::vector<std::mutex> label_op_locks_;

    // Serializes inserts that raise the top layer; they write the entry point under it.
    mutable std::mutex global;
    mutable std::vector<std::shared_mutex> link_list_locks_;

    tableint enterpoint_node_{0};
    // (enterpoint_node_, maxlevel_) as one word, so readers need not take global.
    std::atomic<uint64_t> entry_point_{~uint64_t{0}};

    static uint64_t packEntryPoint(tableint node, int level) {
        return (static_cast<uint64_t>(node) << 32) | static_cast<uint32_t>(level);
    }
    // Writers hold global (or run single-threaded).
    void publishEntryPoint() {
        entry_point_.store(packEntryPoint(enterpoint_node_, maxlevel_),
                           std::memory_order_release);
    }
    std::pair<tableint, int> loadEntryPoint() const {
        const uint64_t v = entry_point_.load(std::memory_order_acquire);
        return {static_cast<tableint>(v >> 32),
                static_cast<int>(static_cast<int32_t>(static_cast<uint32_t>(v)))};
    }
    struct EntryPointVersion {
        size_t begin_version{0};
        tableint node{0};
        int level{0};
    };
    // One entry-point version per batch that raises the maximum layer.
    mutable std::mutex commit_entrypoint_mu_;
    std::mutex watermark_advance_mu_;
    std::vector<EntryPointVersion> commit_entrypoint_history_;
    int commit_entrypoint_level_{-1};

    struct PendingCommitBatch {
        size_t end{0};
        bool graph_ready{false};
    };
    // Registered ID blocks keyed by their shared batch version.
    std::map<size_t, PendingCommitBatch> pending_commit_batches_;
    std::vector<size_t> committed_batch_boundaries_{0};

    size_t size_links_level0_{0};
    size_t offsetData_{0}, offsetLevel0_{0}, label_offset_{0};

    char *data_level0_memory_{nullptr};
    char **linkLists_{nullptr};
    std::vector<int> element_levels_;  // keeps level of each element

    std::vector<tableint> base_insert_neighbors_;
    std::vector<uint16_t> base_insert_neighbor_counts_;
    size_t base_insert_neighbor_stride_{0};

    size_t data_size_{0};

    DISTFUNC<dist_t> fstdistfunc_;
    void *dist_func_param_{nullptr};

    mutable std::mutex label_lookup_lock;  // lock for label_lookup_
    std::unordered_map<labeltype, tableint> label_lookup_;
    std::unordered_set<labeltype> reserved_labels_;
    // Registered label-to-slot assignments awaiting addPoint.
    std::unordered_map<labeltype, tableint> reserved_label_ids_;

    std::default_random_engine level_generator_;
    std::mutex level_generator_mu_;
    std::default_random_engine update_probability_generator_;

    mutable std::atomic<long> metric_distance_computations{0};
    mutable std::atomic<long> metric_hops{0};
    mutable std::atomic<size_t> metric_future_skip_queries{0};
    mutable std::atomic<size_t> metric_future_skip_hop_max{0};
    mutable std::atomic<size_t> metric_future_skip_hops_total{0};
    bool allow_replace_deleted_ = false;

    std::mutex deleted_elements_lock;  // lock for deleted_elements
    std::unordered_set<tableint>
        deleted_elements;  // contains internal ids of deleted elements

    std::unique_ptr<std::atomic<bool>[]> insertion_complete_;
    std::atomic<long> global_commit_wm_{-1};

    // MVCC / commit-snapshot components
    bool enable_snapshot_{true};
    // Vis-only ablation: keep watermark visibility, skip pruned-edge restore.
    bool enable_undo_recovery_{true};
    // Physically free prune records below the GC horizon (else retire logically).
    bool enable_undo_reclaim_{false};
    // Off: view reads walk the live graph unlatched, the view gates only result
    // admission, and writers log no prunes (Lock-free + Exact ablation).
    bool enable_committed_traversal_{true};
    // Running prune-log totals, sweep passes and pin ages for undoLogQuickStats().
    bool enable_undo_log_counters_{false};
    std::atomic<size_t> undo_reclaim_cursor_{0};
    std::atomic<size_t> undo_reclaim_passes_{0};
    std::unique_ptr<UndoLogManager> undo_log_;
    mutable SnapshotTracker snapshot_tracker_;
    std::atomic<long> gc_horizon_{-1};
    // Per-node max pruning-batch version + 1; zero means never pruned.
    std::atomic<uint32_t> *node_last_modified_id_{nullptr};

    struct CompareByFirst {
        constexpr bool operator()(
            std::pair<dist_t, tableint> const &a,
            std::pair<dist_t, tableint> const &b) const noexcept {
            return a.first < b.first;
        }
    };

    HierarchicalNSW(SpaceInterface<dist_t> *s) {}

    HierarchicalNSW(SpaceInterface<dist_t> *s, const std::string &location,
                    bool nmslib = false, size_t max_elements = 0,
                    bool allow_replace_deleted = false)
        : allow_replace_deleted_(allow_replace_deleted) {
        loadIndex(location, s, max_elements);
    }

    HierarchicalNSW(SpaceInterface<dist_t> *s, size_t max_elements,
                    size_t M = 16, size_t ef_construction = 200,
                    size_t random_seed = 100,
                    bool allow_replace_deleted = false, size_t num_threads = 1)
        : label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
          link_list_locks_(max_elements),
          element_levels_(max_elements),
          allow_replace_deleted_(allow_replace_deleted),
          num_threads_(num_threads) {
        max_elements_ = max_elements;
        num_deleted_ = 0;
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        if (M <= 10000) {
            M_ = M;
        } else {
            HNSWERR << "warning: M parameter exceeds 10000 which may lead to "
                       "adverse effects."
                    << std::endl;
            HNSWERR << "         Cap to 10000 will be applied for the rest of "
                       "the processing."
                    << std::endl;
            M_ = 10000;
        }
        maxM_ = M_;
        maxM0_ = M_ * 2;
        initBaseInsertNeighborStorage(max_elements);
        ef_construction_ = std::max(ef_construction, M_);
        ef_ = 10;

        level_generator_.seed(random_seed);
        update_probability_generator_.seed(random_seed + 1);

        size_links_level0_ =
            maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        size_data_per_element_ =
            size_links_level0_ + data_size_ + sizeof(labeltype);
        offsetData_ = size_links_level0_;
        label_offset_ = size_links_level0_ + data_size_;
        offsetLevel0_ = 0;

        data_level0_memory_ =
            (char *)malloc(max_elements_ * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error("Not enough memory");

        cur_element_count = 0;

        visited_list_pool_ = std::unique_ptr<VisitedListPool>(
            new VisitedListPool(1, max_elements));

        // initializations for special treatment of the first node
        enterpoint_node_ = -1;
        maxlevel_ = -1;
        publishEntryPoint();

        linkLists_ = (char **)malloc(sizeof(void *) * max_elements_);
        if (linkLists_ == nullptr)
            throw std::runtime_error(
                "Not enough memory: HierarchicalNSW failed to allocate "
                "linklists");
        size_links_per_element_ =
            maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
        mult_ = 1 / log(1.0 * M_);
        revSize_ = 1.0 / mult_;
        initWatermarkState(max_elements_);

        // MVCC substrate built lazily in setEnableSnapshot(true); snapshot-off pays nothing.
    }

    ~HierarchicalNSW() { clear(); }

    void clear() {
        free(data_level0_memory_);
        data_level0_memory_ = nullptr;
        for (tableint i = 0; i < cur_element_count; i++) {
            if (element_levels_[i] > 0) free(linkLists_[i]);
        }
        free(linkLists_);
        linkLists_ = nullptr;
        cur_element_count = 0;
        visited_list_pool_.reset(nullptr);
        insertion_complete_.reset();
        global_commit_wm_.store(-1, std::memory_order_relaxed);
        pending_commit_batches_.clear();
        committed_batch_boundaries_.assign(1, 0);
        commit_entrypoint_history_.clear();
        commit_entrypoint_level_ = -1;
        reserved_label_ids_.clear();

        // Clean up MVCC components
        if (node_last_modified_id_) {
            delete[] node_last_modified_id_;
            node_last_modified_id_ = nullptr;
        }
        undo_log_.reset();
    }

    void initWatermarkState(size_t max_elements) {
        insertion_complete_.reset(new std::atomic<bool>[max_elements]);
        for (size_t i = 0; i < max_elements; ++i)
            insertion_complete_[i].store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> advance_guard(watermark_advance_mu_);
            global_commit_wm_.store(-1, std::memory_order_relaxed);
            pending_commit_batches_.clear();
            committed_batch_boundaries_.assign(1, 0);
        }
        std::lock_guard<std::mutex> guard(commit_entrypoint_mu_);
        commit_entrypoint_history_.clear();
        commit_entrypoint_level_ = -1;
    }

    void initBaseInsertNeighborStorage(size_t max_elements) {
        base_insert_neighbor_stride_ = std::max<size_t>(1, M_);
        base_insert_neighbor_counts_.assign(max_elements, 0);
        base_insert_neighbors_.assign(
            max_elements * base_insert_neighbor_stride_, tableint{0});
    }

    void resizeBaseInsertNeighborStorage(size_t new_max_elements) {
        if (base_insert_neighbor_stride_ == 0) {
            initBaseInsertNeighborStorage(new_max_elements);
            return;
        }
        base_insert_neighbor_counts_.resize(new_max_elements, 0);
        base_insert_neighbors_.resize(
            new_max_elements * base_insert_neighbor_stride_, tableint{0});
    }

#ifdef ANNCHOR_ENABLE_TEST_HOOKS
    size_t testReservedLabelCount() const {
        std::lock_guard<std::mutex> guard(label_lookup_lock);
        return reserved_labels_.size();
    }
#endif

    struct ReservedBatchRange {
        tableint begin{kNoLanding};
        size_t end{0};
    };

    void markReadyToCommit(tableint internal_id) {
        insertion_complete_[internal_id].store(true, std::memory_order_release);
    }

    // Record a batch only when it raises the committed maximum layer.
    void recordCommitBatch(size_t begin, size_t end) {
        std::lock_guard<std::mutex> guard(commit_entrypoint_mu_);
        tableint best_node = std::numeric_limits<tableint>::max();
        int best_level = commit_entrypoint_level_;
        for (size_t raw = begin; raw < end; ++raw) {
            const int level = element_levels_[raw];
            if (level > best_level) {
                best_level = level;
                best_node = static_cast<tableint>(raw);
            }
        }
        if (best_node != std::numeric_limits<tableint>::max()) {
            commit_entrypoint_history_.push_back(
                EntryPointVersion{begin, best_node, best_level});
            commit_entrypoint_level_ = best_level;
        }
    }

    // Grow to at least need, doubling: an exact reserve reallocates on every call.
    template <typename Vec>
    static void reserveGeometric(Vec &v, size_t need) {
        if (need > v.capacity()) v.reserve(std::max(need, 2 * v.capacity()));
    }

    // watermark_advance_mu_ is held by the caller; publishing then never allocates.
    void reserveCommitMetadataLocked() {
        const size_t pending = pending_commit_batches_.size() + 1;
        reserveGeometric(committed_batch_boundaries_,
                         committed_batch_boundaries_.size() + pending);
        std::lock_guard<std::mutex> guard(commit_entrypoint_mu_);
        reserveGeometric(commit_entrypoint_history_,
                         commit_entrypoint_history_.size() + pending);
    }

    void refreshGcHorizonLocked(long committed_inclusive) {
        if (!enable_snapshot_) return;
        long min_snap = snapshot_tracker_.min_active_snapshot();
        const long committed_limit = committed_inclusive + 1;
        if (min_snap == SnapshotTracker::INACTIVE ||
            min_snap > committed_limit)
            min_snap = committed_limit;
        gc_horizon_.store(min_snap, std::memory_order_release);
    }

    void publishReadyBatchesLocked(
        size_t upper_exclusive = std::numeric_limits<size_t>::max()) {
        const long current = global_commit_wm_.load(std::memory_order_acquire);
        size_t boundary = current < 0 ? 0 : static_cast<size_t>(current) + 1;
        size_t published = boundary;
        while (true) {
            auto it = pending_commit_batches_.find(boundary);
            if (it == pending_commit_batches_.end() ||
                !it->second.graph_ready || it->second.end > upper_exclusive)
                break;
            const size_t end = it->second.end;
            if (end <= boundary)
                throw std::logic_error("invalid ANNchor commit-batch range");
            recordCommitBatch(boundary, end);
            committed_batch_boundaries_.push_back(end);
            pending_commit_batches_.erase(it);
            published = end;
            boundary = end;
        }
        if (published == (current < 0 ? 0 : static_cast<size_t>(current) + 1))
            return;
        const long desired = static_cast<long>(published) - 1;
        global_commit_wm_.store(desired, std::memory_order_release);
        refreshGcHorizonLocked(desired);
    }

    void commitBatch(tableint begin, size_t end) {
        std::lock_guard<std::mutex> advance_guard(watermark_advance_mu_);
        auto it = pending_commit_batches_.find(static_cast<size_t>(begin));
        if (it == pending_commit_batches_.end() || it->second.end != end)
            throw std::logic_error("unknown ANNchor commit batch");
        for (size_t raw = static_cast<size_t>(begin); raw < end; ++raw) {
            if (!insertion_complete_[raw].load(std::memory_order_acquire))
                throw std::logic_error(
                    "ANNchor batch became ready before every row installed");
        }
        it->second.graph_ready = true;
        publishReadyBatchesLocked();
    }

    // Lazy truncation only touches nodes pruned again, so each commit also
    // sweeps a slice of nodes; contended nodes are skipped until the next pass.
    static constexpr size_t kUndoReclaimNodesPerRow = 10;
    void reclaimUndoSlice(size_t committed_rows) {
        if (!enable_undo_reclaim_ || !undo_log_) return;
        const long horizon = gc_horizon_.load(std::memory_order_acquire);
        const size_t n = cur_element_count.load(std::memory_order_acquire);
        if (horizon <= 0 || n == 0) return;
        const size_t slice = std::min(
            n, std::max<size_t>(1024, kUndoReclaimNodesPerRow * committed_rows));
        size_t expected = undo_reclaim_cursor_.load(std::memory_order_relaxed);
        size_t first;
        do {
            first = expected >= n ? 0 : expected;
        } while (!undo_reclaim_cursor_.compare_exchange_weak(
            expected, first + slice, std::memory_order_relaxed));
        if (enable_undo_log_counters_ && first + slice >= n)
            undo_reclaim_passes_.fetch_add(1, std::memory_order_relaxed);
        for (size_t k = 0; k < slice; ++k) {
            const size_t id = (first + k) % n;
            std::unique_lock<std::shared_mutex> lock(link_list_locks_[id],
                                                     std::try_to_lock);
            if (!lock.owns_lock()) continue;
            undo_log_->truncateBefore(static_cast<uint32_t>(id),
                                      static_cast<uint32_t>(horizon), true);
            if (!undo_log_->hasLiveRecords(static_cast<uint32_t>(id)))
                node_last_modified_id_[id].store(0, std::memory_order_release);
        }
    }

    // Compatibility path for direct HNSW callers; never commits partial blocks.
    void commitWatermark(long upper_bound = -1) {
        std::lock_guard<std::mutex> advance_guard(watermark_advance_mu_);
        const size_t upper_exclusive =
            upper_bound < 0
                ? std::numeric_limits<size_t>::max()
                : static_cast<size_t>(upper_bound) + 1;
        for (auto& entry : pending_commit_batches_) {
            if (entry.second.end > upper_exclusive) break;
            bool ready = true;
            for (size_t raw = entry.first; raw < entry.second.end; ++raw) {
                if (!insertion_complete_[raw].load(std::memory_order_acquire)) {
                    ready = false;
                    break;
                }
            }
            if (ready) entry.second.graph_ready = true;
        }
        publishReadyBatchesLocked(upper_exclusive);
    }

    void commitNode(tableint internal_id, long upper_bound = -1) {
        markReadyToCommit(internal_id);
        commitWatermark(upper_bound);
    }

    void setEf(size_t ef) { ef_ = ef; }
    size_t getEf() const { return ef_; }

    // coop callback: construction search fires it at each expansion safe-point (after
    // the link-list lock is released); use_yield is the active flag from search entry.
    std::function<void()> fine_grain_yield_cb_;
    std::atomic<bool> fine_grain_yield_active_{false};
    void setFineGrainYieldCallback(std::function<void()> cb) {
        fine_grain_yield_cb_ = std::move(cb);
    }
    void setFineGrainYieldActive(bool active) {
        fine_grain_yield_active_.store(active, std::memory_order_release);
    }

    inline std::mutex &getLabelOpMutex(labeltype label) const {
        // calculate hash
        size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
        return label_op_locks_[lock_id];
    }

    inline labeltype getExternalLabel(tableint internal_id) const {
        labeltype return_label;
        memcpy(&return_label,
               (data_level0_memory_ + internal_id * size_data_per_element_ +
                label_offset_),
               sizeof(labeltype));
        return return_label;
    }

    inline void setExternalLabel(tableint internal_id, labeltype label) const {
        memcpy((data_level0_memory_ + internal_id * size_data_per_element_ +
                label_offset_),
               &label, sizeof(labeltype));
    }

    inline labeltype *getExternalLabeLp(tableint internal_id) const {
        return (labeltype *)(data_level0_memory_ +
                             internal_id * size_data_per_element_ +
                             label_offset_);
    }

    inline char *getDataByInternalId(tableint internal_id) const {
        return (data_level0_memory_ + internal_id * size_data_per_element_ +
                offsetData_);
    }

    int getRandomLevel(double reverse_size) {
        std::lock_guard<std::mutex> guard(level_generator_mu_);
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int)r;
    }

    size_t getMaxElements() { return max_elements_; }

    size_t getCurrentElementCount() { return cur_element_count; }

    // Reserve one contiguous ID block and use its start as the batch version.
    ReservedBatchRange reserveBatchRange(
        const std::vector<labeltype>& labels) {
        if (labels.empty()) return {};
        std::lock_guard<std::mutex> label_guard(label_lookup_lock);
        const size_t begin = cur_element_count.load(std::memory_order_relaxed);
        if (labels.size() > max_elements_ - begin)
            throw std::length_error(
                "batch exceeds the remaining ANNchor index capacity");
        const size_t end = begin + labels.size();
        for (labeltype label : labels) {
            if (reserved_labels_.find(label) == reserved_labels_.end() ||
                reserved_label_ids_.find(label) != reserved_label_ids_.end() ||
                label_lookup_.find(label) != label_lookup_.end())
                throw std::logic_error(
                    "ANNchor batch range does not match its label reservation");
        }

        reserved_label_ids_.reserve(reserved_label_ids_.size() + labels.size());
        size_t assigned = 0;
        try {
            for (; assigned < labels.size(); ++assigned) {
                const auto inserted = reserved_label_ids_.emplace(
                    labels[assigned], static_cast<tableint>(begin + assigned));
                if (!inserted.second)
                    throw std::logic_error(
                        "ANNchor reserved label acquired two internal ids");
            }
            std::lock_guard<std::mutex> advance_guard(watermark_advance_mu_);
            reserveCommitMetadataLocked();
            const auto inserted = pending_commit_batches_.emplace(
                begin, PendingCommitBatch{end, false});
            if (!inserted.second)
                throw std::logic_error(
                    "ANNchor commit-batch ranges overlap");
        } catch (...) {
            for (size_t i = 0; i < assigned; ++i)
                reserved_label_ids_.erase(labels[i]);
            throw;
        }
        cur_element_count.store(end, std::memory_order_release);
        return ReservedBatchRange{static_cast<tableint>(begin), end};
    }

    void reserveNewLabels(const std::vector<labeltype> &labels) {
        // The reservation loop also rejects same-batch duplicates.
        std::lock_guard<std::mutex> guard(label_lookup_lock);
        const size_t current =
            cur_element_count.load(std::memory_order_acquire);
        if (reserved_label_ids_.size() > reserved_labels_.size())
            throw std::logic_error("ANNchor label reservation accounting drift");
        const size_t unassigned =
            reserved_labels_.size() - reserved_label_ids_.size();
        if (current > max_elements_ || unassigned > max_elements_ - current ||
            labels.size() >
                max_elements_ - current - unassigned)
            throw std::length_error(
                "batch exceeds the remaining ANNchor index capacity");
        for (labeltype label : labels) {
            if (label_lookup_.find(label) != label_lookup_.end() ||
                reserved_labels_.find(label) != reserved_labels_.end())
                throw std::invalid_argument(
                    "duplicate-label update is unsupported with ANNchor "
                    "snapshot region filtering");
        }
        size_t inserted = 0;
        try {
            for (; inserted < labels.size(); ++inserted) {
                const auto result = reserved_labels_.insert(labels[inserted]);
                if (!result.second)
                    throw std::logic_error(
                        "ANNchor label reservation changed under its lock");
            }
        } catch (...) {
            for (size_t i = 0; i < inserted; ++i)
                reserved_labels_.erase(labels[i]);
            throw;
        }
    }

    void cancelReservedLabels(
        const std::vector<labeltype> &labels) noexcept {
        try {
            std::lock_guard<std::mutex> guard(label_lookup_lock);
            for (labeltype label : labels) {
                reserved_label_ids_.erase(label);
                reserved_labels_.erase(label);
            }
        } catch (...) {
            // A failed rollback conservatively leaves the label reserved.
        }
    }

    size_t getDeletedCount() { return num_deleted_; }

    std::pair<tableint, int> getEntryPointForView(size_t commit_wm) const {
        if (commit_wm == std::numeric_limits<size_t>::max())
            return loadEntryPoint();
        std::lock_guard<std::mutex> guard(commit_entrypoint_mu_);
        if (commit_wm == 0 || commit_entrypoint_history_.empty()) {
            return {std::numeric_limits<tableint>::max(), -1};
        }
        auto it = std::lower_bound(
            commit_entrypoint_history_.begin(),
            commit_entrypoint_history_.end(), commit_wm,
            [](const EntryPointVersion &entry, size_t limit) {
                return entry.begin_version < limit;
            });
        if (it == commit_entrypoint_history_.begin()) {
            return {std::numeric_limits<tableint>::max(), -1};
        }
        --it;
        return {it->node, it->level};
    }

    // Exclusive commit-snapshot boundary: ids below this are visible. Stored watermark
    // is inclusive, -1 for an empty index.
    size_t getCommitViewLimit() const {
        const long watermark =
            global_commit_wm_.load(std::memory_order_acquire);
        return watermark < 0 ? 0 : static_cast<size_t>(watermark) + 1;
    }

    // Pin the snapshot under the commit-watermark mutex.
    CommitViewPin pinCurrentCommitView() {
        if (!enable_snapshot_)
            throw std::logic_error(
                "cannot pin a commit view while snapshots are disabled");
        std::lock_guard<std::mutex> advance_guard(watermark_advance_mu_);
        const long watermark =
            global_commit_wm_.load(std::memory_order_acquire);
        const size_t view_limit =
            watermark < 0 ? 0 : static_cast<size_t>(watermark) + 1;
        return CommitViewPin(&snapshot_tracker_, view_limit,
                             &watermark_advance_mu_, &global_commit_wm_,
                             &gc_horizon_);
    }

    // Reject historical views already passed by logical GC.
    CommitViewPin pinCommitView(size_t view_limit) {
        if (!enable_snapshot_)
            throw std::logic_error(
                "cannot pin a commit view while snapshots are disabled");
        std::lock_guard<std::mutex> advance_guard(watermark_advance_mu_);
        const long watermark =
            global_commit_wm_.load(std::memory_order_acquire);
        const size_t current_limit =
            watermark < 0 ? 0 : static_cast<size_t>(watermark) + 1;
        const long horizon = gc_horizon_.load(std::memory_order_acquire);
        if (view_limit > current_limit ||
            (horizon >= 0 && view_limit < static_cast<size_t>(horizon)) ||
            !std::binary_search(committed_batch_boundaries_.begin(),
                                committed_batch_boundaries_.end(), view_limit))
            throw std::out_of_range(
                "ANNchor commit view is outside the retained snapshot range");
        return CommitViewPin(&snapshot_tracker_, view_limit,
                             &watermark_advance_mu_, &global_commit_wm_,
                             &gc_horizon_);
    }

#ifdef ANNCHOR_ENABLE_TEST_HOOKS
    long testMinActiveSnapshot() const {
        return snapshot_tracker_.min_active_snapshot();
    }

    long testGcHorizon() const {
        return gc_horizon_.load(std::memory_order_acquire);
    }

    size_t testCommitBoundaryCapacity() {
        std::lock_guard<std::mutex> guard(watermark_advance_mu_);
        return committed_batch_boundaries_.capacity();
    }

    std::mutex &testGlobalMutex() const { return global; }

    bool testEntryPointPublished() const {
        std::lock_guard<std::mutex> guard(global);
        return loadEntryPoint() == std::make_pair(enterpoint_node_, maxlevel_);
    }
#endif

    void setEnableSnapshot(bool enabled) {
        enable_snapshot_ = enabled;
        if (enabled) buildReplaySubstrate();
    }
    bool isSnapshotEnabled() const { return enable_snapshot_; }

    // Set before inserts start: prunes made while off are never logged.
    void setEnableCommittedTraversal(bool enabled) {
        const bool was_enabled = enable_committed_traversal_;
        enable_committed_traversal_ = enabled;
        if (enabled && !was_enabled && enable_snapshot_) buildReplaySubstrate();
    }
    bool isCommittedTraversalEnabled() const {
        return enable_committed_traversal_;
    }

    // Prune log for replay: built on first need (idempotent), never freed by a toggle.
    void buildReplaySubstrate() {
        if (!enable_committed_traversal_ || undo_log_) return;
        initNodeLastModified(max_elements_);
        undo_log_ = std::make_unique<UndoLogManager>(max_elements_);
        undo_log_->setCounting(enable_undo_log_counters_);
    }

    // Set before inserts and reads start; off keeps the hot paths unchanged.
    void setEnableUndoLogCounters(bool enabled) {
        enable_undo_log_counters_ = enabled;
        snapshot_tracker_.setRecordAges(enabled);
        if (undo_log_) undo_log_->setCounting(enabled);
    }
    bool isUndoLogCountersEnabled() const { return enable_undo_log_counters_; }

    // Vis-only ablation: gates read-side recovery only; recording unchanged.
    void setEnableUndoRecovery(bool enabled) { enable_undo_recovery_ = enabled; }
    bool isUndoRecoveryEnabled() const { return enable_undo_recovery_; }

    // Set before inserts start, like the other substrate toggles.
    void setEnableUndoReclaim(bool enabled) { enable_undo_reclaim_ = enabled; }
    bool isUndoReclaimEnabled() const { return enable_undo_reclaim_; }

    // Unlatched prune-log footprint; exact only when writers are quiescent.
    size_t undoLogBytes() const { return undo_log_ ? undo_log_->bytes() : 0; }
    size_t undoLogRecords() const { return undo_log_ ? undo_log_->records() : 0; }

    // Latched pass over inserted nodes; safe while writers compact.
    UndoLogManager::Stats undoLogStats() const {
        UndoLogManager::Stats s;
        if (!undo_log_) return s;
        const long h = gc_horizon_.load(std::memory_order_acquire);
        const uint32_t horizon = h > 0 ? static_cast<uint32_t>(h) : 0;
        const size_t n = cur_element_count.load(std::memory_order_acquire);
        const size_t committed = getCommitViewLimit();
        for (size_t id = 0; id < n; ++id) {
            std::shared_lock<std::shared_mutex> lock(link_list_locks_[id]);
            const UndoLogManager::NodeCensus c =
                undo_log_->addNodeStats(static_cast<uint32_t>(id), horizon, s);
            // Age = rows committed since the node's last prune.
            const uint32_t mod =
                node_last_modified_id_
                    ? node_last_modified_id_[id].load(std::memory_order_relaxed)
                    : 0;
            size_t b = 0;
            if (mod > 0) {
                const size_t last = static_cast<size_t>(mod - 1);
                const size_t age = committed > last ? committed - last : 0;
                b = age <= 100000 ? 1 : age <= 1000000 ? 2 : age <= 10000000 ? 3 : 4;
            }
            s.cold_nodes[b]++;
            s.cold_live_records[b] += c.live;
            s.cold_reclaimable_unswept[b] += c.reclaimable;
            s.cold_retired_uncompacted[b] += c.retired;
        }
        s.fixed_bytes = undo_log_->fixedBytes();
        return s;
    }

    // O(1) except the pin scan; counters are 0 unless enabled before inserts.
    UndoLogQuickStats undoLogQuickStats() const {
        UndoLogQuickStats q;
        q.commit_wm = getCommitViewLimit();
        q.gc_horizon = gc_horizon_.load(std::memory_order_acquire);
        int64_t oldest_ns = 0;
        snapshot_tracker_.active_pin_stats(q.active_pins, oldest_ns);
        q.oldest_pin_age_ms = static_cast<double>(oldest_ns) / 1e6;
        if (undo_log_) {
            // Read in reverse event order; the counters still race, so clamp live <= retained.
            q.freed_records = undo_log_->freedRecords();
            q.retired_records = undo_log_->retiredRecords();
            q.appended_records = undo_log_->appendedRecords();
            q.retained_records = q.appended_records > q.freed_records
                                     ? q.appended_records - q.freed_records
                                     : 0;
            q.live_records = q.appended_records > q.retired_records
                                 ? q.appended_records - q.retired_records
                                 : 0;
            q.live_records = std::min(q.live_records, q.retained_records);
            q.record_bytes = q.retained_records * sizeof(PruneRecord);
            q.capacity_bytes = undo_log_->capacityBytes();
            q.fixed_bytes = undo_log_->fixedBytes();
        }
        q.sweep_passes = undo_reclaim_passes_.load(std::memory_order_relaxed);
        const size_t n = cur_element_count.load(std::memory_order_acquire);
        const size_t cur = undo_reclaim_cursor_.load(std::memory_order_relaxed);
        q.sweep_cursor = (n > 0 && cur >= n) ? 0 : cur;
        return q;
    }

    long gcHorizon() const { return gc_horizon_.load(std::memory_order_acquire); }

    void initNodeLastModified(size_t max_elements) {
        if (node_last_modified_id_) {
            delete[] node_last_modified_id_;
        }
        node_last_modified_id_ = new std::atomic<uint32_t>[max_elements];
        for (size_t i = 0; i < max_elements; i++) {
            node_last_modified_id_[i].store(0, std::memory_order_relaxed);
        }
    }

    // Caller holds node_id's exclusive latch.
    void markNodeModified(tableint node_id, tableint pruning_batch) {
        if (node_id >= max_elements_ || !node_last_modified_id_) return;
        // +1 would wrap to "never pruned" at UINT32_MAX (needs max_elements < 2^32).
        assert(static_cast<uint32_t>(pruning_batch) !=
               std::numeric_limits<uint32_t>::max());
        const uint32_t v = static_cast<uint32_t>(pruning_batch) + 1;
        std::atomic<uint32_t> &slot = node_last_modified_id_[node_id];
        // Exclusive caller lock means no concurrent writer: guarded store, no CAS.
        uint32_t cur = slot.load(std::memory_order_relaxed);
        if (cur < v) slot.store(v, std::memory_order_release);
    }

    // Read at commit_wm needs recovery only if an edge was pruned by an id it can't see
    // (stored max pruner-id > wm).
    bool nodeNeedsRecovery(tableint node_id, size_t commit_wm) const {
        return node_id < max_elements_ && node_last_modified_id_ &&
               node_last_modified_id_[node_id].load(std::memory_order_acquire) >
                   commit_wm;
    }

    // Caller holds node_id's shared latch.
    template <typename Visit>
    void forEachReplayEdgeAtLevelLocked(tableint node_id, int level,
                                        size_t commit_wm,
                                        Visit&& visit) const {
        if (level < 0 || !undo_log_ || !enable_undo_recovery_ ||
            !nodeNeedsRecovery(node_id, commit_wm))
            return;
        QueryReplayStats* const stats = g_query_replay_stats_collect;
        std::chrono::steady_clock::time_point t0;
        if (stats) t0 = std::chrono::steady_clock::now();
        const PruneRecord* records = nullptr;
        const size_t count = undo_log_->getRecoverRecords(
            node_id, static_cast<uint32_t>(level), &records);
        for (size_t i = 0; i < count; ++i) {
            const PruneRecord& record = records[i];
            if (static_cast<size_t>(record.pruning_batch) < commit_wm) continue;
            if (static_cast<size_t>(record.old_neighbor) >= commit_wm) continue;
            visit(static_cast<tableint>(record.old_neighbor));
        }
        if (stats) countReplay(*stats, records, count, commit_wm, t0);
    }

    // Counted off the replay loop so a query without a sink runs it unchanged.
    static void countReplay(QueryReplayStats& stats, const PruneRecord* records,
                            size_t count, size_t commit_wm,
                            std::chrono::steady_clock::time_point t0) {
        stats.replay_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        stats.scanned_records += count;
        for (size_t i = 0; i < count; ++i)
            if (static_cast<size_t>(records[i].pruning_batch) >= commit_wm &&
                static_cast<size_t>(records[i].old_neighbor) < commit_wm)
                ++stats.replayed_edges;
    }

    std::priority_queue<std::pair<dist_t, tableint>,
                        std::vector<std::pair<dist_t, tableint>>,
                        CompareByFirst>
    searchBaseLayer(tableint ep_id, const void *data_point, int layer,
                    bool use_yield = false) {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst>
            top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst>
            candidateSet;

        dist_t lowerBound;
        if (!isMarkedDeleted(ep_id)) {
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id),
                                       dist_func_param_);
            top_candidates.emplace(dist, ep_id);
            lowerBound = dist;
            candidateSet.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidateSet.emplace(-lowerBound, ep_id);
        }
        visited_array[ep_id] = visited_array_tag;

        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound &&
                top_candidates.size() == ef_construction_) {
                break;
            }
            candidateSet.pop();

            tableint curNodeNum = curr_el_pair.second;

            std::unique_lock<std::shared_mutex> lock(
                link_list_locks_[curNodeNum]);

            int *data;
            if (layer == 0) {
                data = (int *)get_linklist0(curNodeNum);
            } else {
                data = (int *)get_linklist(curNodeNum, layer);
            }
            size_t size = getListCount((linklistsizeint *)data);
            tableint *datal = (tableint *)(data + 1);
#ifdef USE_SSE
            _mm_prefetch((char *)(visited_array + *(data + 1)), _MM_HINT_T0);
            _mm_prefetch((char *)(visited_array + *(data + 1) + 64),
                         _MM_HINT_T0);
            _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
            _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
#endif

            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = *(datal + j);
#ifdef USE_SSE
                if (j + 1 < size) {
                    _mm_prefetch((char *)(visited_array + *(datal + j + 1)),
                                 _MM_HINT_T0);
                    _mm_prefetch(getDataByInternalId(*(datal + j + 1)),
                                 _MM_HINT_T0);
                }
#endif
                if (visited_array[candidate_id] == visited_array_tag) continue;
                visited_array[candidate_id] = visited_array_tag;
                char *currObj1 = (getDataByInternalId(candidate_id));

                dist_t dist1 =
                    fstdistfunc_(data_point, currObj1, dist_func_param_);
                if (top_candidates.size() < ef_construction_ ||
                    lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
                    _mm_prefetch(getDataByInternalId(candidateSet.top().second),
                                 _MM_HINT_T0);
#endif

                    if (!isMarkedDeleted(candidate_id))
                        top_candidates.emplace(dist1, candidate_id);

                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();

                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
            lock.unlock();
            // coop safe-point: adjacency scanned, link-list lock released. A writer
            // serves one queued late read here; only addPoint passes use_yield.
            if (use_yield) fine_grain_yield_cb_();
        }
        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    // bare_bone_search means there is no check for deletions and stop condition
    // is ignored in return of extra performance
    template <bool bare_bone_search = true, bool collect_metrics = false>
    std::priority_queue<std::pair<dist_t, tableint>,
                        std::vector<std::pair<dist_t, tableint>>,
                        CompareByFirst>
    searchBaseLayerST(tableint ep_id, const void *data_point, size_t ef,
                      BaseFilterFunctor *isIdAllowed = nullptr,
                      BaseSearchStopCondition<dist_t> *stop_condition = nullptr,
                      size_t commit_wm =
                          std::numeric_limits<size_t>::max()) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst>
            top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst>
            candidate_set;

        const bool has_commit_wm =
            commit_wm != std::numeric_limits<size_t>::max();
        // Committed traversal: latch, skip in-flight nodes, replay prunes. Otherwise an
        // unlatched live walk; a watermark then gates result admission only.
        const bool traversal_filter =
            has_commit_wm && enable_committed_traversal_;
        const bool effective_bare = bare_bone_search && !has_commit_wm;
        size_t future_skip_hops = 0;
        M2SearchResultIds* const m2_search = g_m2_result_ids_collect;

        auto is_visible = [&](tableint internal_id) -> bool {
            if (!has_commit_wm) return true;
            return static_cast<size_t>(internal_id) < commit_wm;
        };

        dist_t lowerBound;
        bool ep_allowed =
            effective_bare ||
            (!isMarkedDeleted(ep_id) &&
             ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))));
        if (ep_allowed) {
            char *ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
            lowerBound = dist;
            const bool ep_visible = is_visible(ep_id);
            if (ep_visible) {
                top_candidates.emplace(dist, ep_id);
            } else if (has_commit_wm) {
                future_skip_hops++;
            }
            if (!effective_bare && stop_condition && ep_visible) {
                stop_condition->add_point_to_result(getExternalLabel(ep_id),
                                                    ep_data, dist);
            }
            if (!traversal_filter || ep_visible) {
                candidate_set.emplace(-dist, ep_id);
            }
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            if (!traversal_filter || is_visible(ep_id)) {
                candidate_set.emplace(-lowerBound, ep_id);
            }
        }

        visited_array[ep_id] = visited_array_tag;

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t candidate_dist = -current_node_pair.first;

            bool flag_stop_search;
            if (effective_bare) {
                flag_stop_search = candidate_dist > lowerBound;
            } else {
                if (stop_condition) {
                    flag_stop_search = stop_condition->should_stop_search(
                        candidate_dist, lowerBound);
                } else {
                    flag_stop_search = candidate_dist > lowerBound &&
                                       top_candidates.size() == ef;
                }
            }
            if (flag_stop_search) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            // Capture expanded nodes before taking the adjacency latch.
            if (m2_search)
                m2_search->append_expansion_no_grow(current_node_id);
            // Committed traversal enqueues only visible ids, so no re-check here.
            // Read lock belongs to M1; otherwise a raw unlocked read.
            std::shared_lock<std::shared_mutex> lock(
                link_list_locks_[current_node_id], std::defer_lock);
            if (traversal_filter) lock.lock();
            int *data = (int *)get_linklist0(current_node_id);
            size_t size = getListCount((linklistsizeint *)data);

            if (collect_metrics) {
                metric_hops++;
                metric_distance_computations += size;
            }

#ifdef USE_SSE
            _mm_prefetch((char *)(visited_array + *(data + 1)), _MM_HINT_T0);
            _mm_prefetch((char *)(visited_array + *(data + 1) + 64),
                         _MM_HINT_T0);
            _mm_prefetch(data_level0_memory_ +
                             (*(data + 1)) * size_data_per_element_ +
                             offsetData_,
                         _MM_HINT_T0);
            _mm_prefetch((char *)(data + 2), _MM_HINT_T0);
#endif

            for (size_t j = 1; j <= size; j++) {
                int candidate_id = *(data + j);
#ifdef USE_SSE
                if (j < size) {
                    _mm_prefetch((char *)(visited_array + *(data + j + 1)),
                                 _MM_HINT_T0);
                    _mm_prefetch(
                        data_level0_memory_ +
                            (*(data + j + 1)) * size_data_per_element_ +
                            offsetData_,
                        _MM_HINT_T0);  ////////////
                }
#endif
                if (!(visited_array[candidate_id] == visited_array_tag)) {
                    visited_array[candidate_id] = visited_array_tag;

                    char *currObj1 = (getDataByInternalId(candidate_id));
                    const bool candidate_visible = is_visible(candidate_id);
                    if (traversal_filter && !candidate_visible) {
                        // Invisible in-flight neighbor; fresh validation scores it separately.
                        future_skip_hops++;
                        continue;
                    }
                    dist_t dist =
                        fstdistfunc_(data_point, currObj1, dist_func_param_);

                    bool flag_consider_candidate;
                    if (!effective_bare && stop_condition) {
                        flag_consider_candidate =
                            stop_condition->should_consider_candidate(
                                dist, lowerBound);
                    } else {
                        flag_consider_candidate =
                            top_candidates.size() < ef || lowerBound > dist;
                    }

                    if (flag_consider_candidate) {
                        candidate_set.emplace(-dist, candidate_id);
#ifdef USE_SSE
                        _mm_prefetch(data_level0_memory_ +
                                         candidate_set.top().second *
                                             size_data_per_element_ +
                                         offsetLevel0_,  ///////////
                                     _MM_HINT_T0);  ////////////////////////
#endif

                        bool candidate_allowed =
                            effective_bare ||
                            (!isMarkedDeleted(candidate_id) &&
                             ((!isIdAllowed) ||
                              (*isIdAllowed)(getExternalLabel(candidate_id))));
                        if (candidate_allowed) {
                            if (candidate_visible) {
                                top_candidates.emplace(dist, candidate_id);
                                if (!effective_bare && stop_condition) {
                                    stop_condition->add_point_to_result(
                                        getExternalLabel(candidate_id),
                                        currObj1, dist);
                                }
                            } else if (has_commit_wm) {
                                future_skip_hops++;
                            }
                        }

                        bool flag_remove_extra = false;
                        if (!effective_bare && stop_condition) {
                            flag_remove_extra =
                                stop_condition->should_remove_extra();
                        } else {
                            flag_remove_extra = top_candidates.size() > ef;
                        }
                        while (flag_remove_extra) {
                            tableint id = top_candidates.top().second;
                            top_candidates.pop();
                            if (!effective_bare && stop_condition) {
                                stop_condition->remove_point_from_result(
                                    getExternalLabel(id),
                                    getDataByInternalId(id), dist);
                                flag_remove_extra =
                                    stop_condition->should_remove_extra();
                            } else {
                                flag_remove_extra = top_candidates.size() > ef;
                            }
                        }

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }

            // Restore only level-0 records pruned by batches outside this view.
            // The node latch remains held while the layer-partitioned log is read.
            if (traversal_filter) {
                forEachReplayEdgeAtLevelLocked(
                    current_node_id, /*level=*/0, commit_wm,
                    [&](tableint rec_id) {
                        if (visited_array[rec_id] == visited_array_tag) return;
                        visited_array[rec_id] = visited_array_tag;
                        char *rec_data_ptr = getDataByInternalId(rec_id);
                        dist_t rec_dist = fstdistfunc_(
                            data_point, rec_data_ptr, dist_func_param_);
                        bool flag_consider = top_candidates.size() < ef ||
                                             lowerBound > rec_dist;
                        if (flag_consider) {
                            candidate_set.emplace(-rec_dist, rec_id);
                            bool rec_allowed =
                                effective_bare ||
                                (!isMarkedDeleted(rec_id) &&
                                 ((!isIdAllowed) ||
                                  (*isIdAllowed)(getExternalLabel(rec_id))));
                            if (rec_allowed)
                                top_candidates.emplace(rec_dist, rec_id);
                            while (top_candidates.size() > ef)
                                top_candidates.pop();
                            if (!top_candidates.empty())
                                lowerBound = top_candidates.top().first;
                        }
                    });
                // No GC on the read path: inserts own logical reclamation.
            }
        }

        if (has_commit_wm && future_skip_hops > 0) {
            metric_future_skip_queries.fetch_add(1, std::memory_order_relaxed);
            metric_future_skip_hops_total.fetch_add(future_skip_hops,
                                                    std::memory_order_relaxed);
            size_t prev =
                metric_future_skip_hop_max.load(std::memory_order_relaxed);
            while (future_skip_hops > prev &&
                   !metric_future_skip_hop_max.compare_exchange_weak(
                       prev, future_skip_hops, std::memory_order_relaxed)) {
            }
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    void getNeighborsByHeuristic(
        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst> &top_candidates,
        const size_t M) {
        if (top_candidates.size() < M) {
            return;
        }

        std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
        std::vector<std::pair<dist_t, tableint>> return_list;
        while (top_candidates.size() > 0) {
            queue_closest.emplace(-top_candidates.top().first,
                                  top_candidates.top().second);
            top_candidates.pop();
        }

        while (queue_closest.size()) {
            if (return_list.size() >= M) break;
            std::pair<dist_t, tableint> curent_pair = queue_closest.top();
            dist_t dist_to_query = -curent_pair.first;
            queue_closest.pop();
            bool good = true;

            for (std::pair<dist_t, tableint> second_pair : return_list) {
                dist_t curdist = fstdistfunc_(
                    getDataByInternalId(second_pair.second),
                    getDataByInternalId(curent_pair.second), dist_func_param_);
                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back(curent_pair);
            }
        }

        for (std::pair<dist_t, tableint> curent_pair : return_list) {
            top_candidates.emplace(-curent_pair.first, curent_pair.second);
        }
    }

    linklistsizeint *get_linklist0(tableint internal_id) const {
        return (linklistsizeint *)(data_level0_memory_ +
                                   internal_id * size_data_per_element_ +
                                   offsetLevel0_);
    }

    linklistsizeint *get_linklist0(tableint internal_id,
                                   char *data_level0_memory_) const {
        return (linklistsizeint *)(data_level0_memory_ +
                                   internal_id * size_data_per_element_ +
                                   offsetLevel0_);
    }

    linklistsizeint *get_linklist(tableint internal_id, int level) const {
        return (linklistsizeint *)(linkLists_[internal_id] +
                                   (level - 1) * size_links_per_element_);
    }

    linklistsizeint *get_linklist_at_level(tableint internal_id,
                                           int level) const {
        return level == 0 ? get_linklist0(internal_id)
                          : get_linklist(internal_id, level);
    }

    tableint mutuallyConnectNewElement(
        const void *data_point, tableint cur_c,
        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst> &top_candidates,
        int level, bool isUpdate, bool record_snapshot = true,
        tableint pruning_batch = kNoLanding) {
        if (pruning_batch == kNoLanding) pruning_batch = cur_c;
        size_t Mcurmax = level ? maxM_ : maxM0_;
        getNeighborsByHeuristic(top_candidates, M_);
        if (top_candidates.size() > M_)
            throw std::runtime_error(
                "Should be not be more than M_ candidates returned by the "
                "heuristic");

        std::vector<tableint> selectedNeighbors;
        selectedNeighbors.reserve(M_);
        while (top_candidates.size() > 0) {
            selectedNeighbors.push_back(top_candidates.top().second);
            top_candidates.pop();
        }
        tableint next_closest_entry_point = selectedNeighbors.back();
        // Updates must not mutate the published insertion snapshot.
        if (!isUpdate && level == 0 &&
            static_cast<size_t>(cur_c) < base_insert_neighbor_counts_.size() &&
            base_insert_neighbor_stride_ > 0) {
            const size_t count = std::min(
                selectedNeighbors.size(),
                std::min<size_t>(base_insert_neighbor_stride_,
                                 std::numeric_limits<uint16_t>::max()));
            const size_t base =
                static_cast<size_t>(cur_c) * base_insert_neighbor_stride_;
            for (size_t i = 0; i < count; ++i) {
                base_insert_neighbors_[base + i] = selectedNeighbors[i];
            }
            base_insert_neighbor_counts_[cur_c] = static_cast<uint16_t>(count);
        }

        {
            // The add path already holds cur_c's lock.
            std::unique_lock<std::shared_mutex> lock(link_list_locks_[cur_c],
                                                     std::defer_lock);
            if (isUpdate) {
                lock.lock();
            }
            linklistsizeint *ll_cur;
            if (level == 0)
                ll_cur = get_linklist0(cur_c);
            else
                ll_cur = get_linklist(cur_c, level);

            if (*ll_cur && !isUpdate) {
                throw std::runtime_error(
                    "The newly inserted element should have blank link list");
            }
            tableint *data = (tableint *)(ll_cur + 1);
            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                if (data[idx] && !isUpdate)
                    throw std::runtime_error("Possible memory corruption");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error(
                        "Trying to make a link on a non-existent level");
            }
            setListCount(ll_cur, selectedNeighbors.size());
            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++)
                data[idx] = selectedNeighbors[idx];
        }

        for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
            const tableint neighbor = selectedNeighbors[idx];
            std::unique_lock<std::shared_mutex> lock(link_list_locks_[neighbor]);
            linklistsizeint *ll_other;
            size_t sz_link_list_other = 0;
            tableint *data = nullptr;
            bool is_cur_c_present = false;
            {
                if (level == 0)
                    ll_other = get_linklist0(neighbor);
                else
                    ll_other = get_linklist(neighbor, level);

                sz_link_list_other = getListCount(ll_other);

                if (sz_link_list_other > Mcurmax)
                    throw std::runtime_error("Bad value of sz_link_list_other");
                if (neighbor == cur_c)
                    throw std::runtime_error(
                        "Trying to connect an element to itself");
                if (level > element_levels_[neighbor])
                    throw std::runtime_error(
                        "Trying to make a link on a non-existent level");

                data = (tableint *)(ll_other + 1);

                if (isUpdate) {
                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        if (data[j] == cur_c) {
                            is_cur_c_present = true;
                            break;
                        }
                    }
                }
            }
            // Existing reverse edges need no update.
            if (!is_cur_c_present) {
                if (sz_link_list_other < Mcurmax) {
                    data[sz_link_list_other] = cur_c;
                    setListCount(ll_other, sz_link_list_other + 1);
                } else {
                    // finding the "weakest" element to replace it with the new
                    // one
                    dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c),
                                                getDataByInternalId(neighbor),
                                                dist_func_param_);
                    // Heuristic:
                    std::priority_queue<
                        std::pair<dist_t, tableint>,
                        std::vector<std::pair<dist_t, tableint>>,
                        CompareByFirst>
                        candidates;
                    candidates.emplace(d_max, cur_c);

                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        candidates.emplace(
                            fstdistfunc_(getDataByInternalId(data[j]),
                                         getDataByInternalId(neighbor),
                                         dist_func_param_),
                            data[j]);
                    }

                    getNeighborsByHeuristic(candidates, Mcurmax);

                    std::vector<tableint> old_edges(data,
                                                    data + sz_link_list_other);
                    std::vector<tableint> new_edges;
                    auto candidates_copy = candidates;
                    while (candidates_copy.size() > 0) {
                        new_edges.push_back(candidates_copy.top().second);
                        candidates_copy.pop();
                    }

                    const bool record_undo = record_snapshot &&
                                             enable_snapshot_ &&
                                             enable_committed_traversal_ &&
                                             undo_log_;
                    bool wrote_undo = false;
                    for (tableint old_edge : old_edges) {
                        bool found = false;
                        for (tableint new_edge : new_edges) {
                            if (old_edge == new_edge) {
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            if (record_undo) {
                                undo_log_->recordPrune(
                                    neighbor, static_cast<uint32_t>(level),
                                    old_edge, pruning_batch);
                                markNodeModified(neighbor, pruning_batch);
                                wrote_undo = true;
                            }
                        }
                    }

                    if (wrote_undo) {
                        const long horizon =
                            gc_horizon_.load(std::memory_order_relaxed);
                        if (horizon > 0) {
                            undo_log_->truncateBefore(
                                neighbor, static_cast<uint32_t>(horizon),
                                enable_undo_reclaim_);
                            if (!undo_log_->hasLiveRecords(neighbor))
                                node_last_modified_id_[neighbor].store(
                                    0, std::memory_order_release);
                        }
                    }

                    {
                        int indx = 0;
                        while (candidates.size() > 0) {
                            data[indx] = candidates.top().second;
                            candidates.pop();
                            indx++;
                        }
                        setListCount(ll_other, indx);
                    }
                }
            }
        }
        return next_closest_entry_point;
    }

    void resizeIndex(size_t new_max_elements) {
        if (new_max_elements < cur_element_count)
            throw std::runtime_error(
                "Cannot resize, max element is less than the current number of "
                "elements");
        visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));

        element_levels_.resize(new_max_elements);
        resizeBaseInsertNeighborStorage(new_max_elements);

        std::vector<std::shared_mutex>(new_max_elements).swap(link_list_locks_);

        // Reallocate base layer
        char *data_level0_memory_new = (char *)realloc(
            data_level0_memory_, new_max_elements * size_data_per_element_);
        if (data_level0_memory_new == nullptr)
            throw std::runtime_error(
                "Not enough memory: resizeIndex failed to allocate base layer");
        data_level0_memory_ = data_level0_memory_new;

        // Reallocate all other layers
        char **linkLists_new =
            (char **)realloc(linkLists_, sizeof(void *) * new_max_elements);
        if (linkLists_new == nullptr)
            throw std::runtime_error(
                "Not enough memory: resizeIndex failed to allocate other "
                "layers");
        linkLists_ = linkLists_new;

        max_elements_ = new_max_elements;
    }

    size_t indexFileSize() const {
        size_t size = 0;
        size += sizeof(offsetLevel0_);
        size += sizeof(max_elements_);
        size += sizeof(cur_element_count);
        size += sizeof(size_data_per_element_);
        size += sizeof(label_offset_);
        size += sizeof(offsetData_);
        size += sizeof(maxlevel_);
        size += sizeof(enterpoint_node_);
        size += sizeof(maxM_);

        size += sizeof(maxM0_);
        size += sizeof(M_);
        size += sizeof(mult_);
        size += sizeof(ef_construction_);

        size += cur_element_count * size_data_per_element_;

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize =
                element_levels_[i] > 0
                    ? size_links_per_element_ * element_levels_[i]
                    : 0;
            size += sizeof(linkListSize);
            size += linkListSize;
        }
        return size;
    }

    void saveIndex(const std::string &location) {
        std::ofstream output(location, std::ios::binary);
        std::streampos position;

        writeBinaryPOD(output, offsetLevel0_);
        writeBinaryPOD(output, max_elements_);
        writeBinaryPOD(output, cur_element_count);
        writeBinaryPOD(output, size_data_per_element_);
        writeBinaryPOD(output, label_offset_);
        writeBinaryPOD(output, offsetData_);
        writeBinaryPOD(output, maxlevel_);
        writeBinaryPOD(output, enterpoint_node_);
        writeBinaryPOD(output, maxM_);

        writeBinaryPOD(output, maxM0_);
        writeBinaryPOD(output, M_);
        writeBinaryPOD(output, mult_);
        writeBinaryPOD(output, ef_construction_);

        output.write(data_level0_memory_,
                     cur_element_count * size_data_per_element_);

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize =
                element_levels_[i] > 0
                    ? size_links_per_element_ * element_levels_[i]
                    : 0;
            writeBinaryPOD(output, linkListSize);
            if (linkListSize) output.write(linkLists_[i], linkListSize);
        }
        output.close();
    }

    // TODO(mvcc): loadIndex does not rebuild MVCC structures, so a post-load insert
    // corrupts commit reads; fix before using persistence.
    void loadIndex(const std::string &location, SpaceInterface<dist_t> *s,
                   size_t max_elements_i = 0) {
        std::ifstream input(location, std::ios::binary);

        if (!input.is_open()) throw std::runtime_error("Cannot open file");

        clear();
        // get file size:
        input.seekg(0, input.end);
        std::streampos total_filesize = input.tellg();
        input.seekg(0, input.beg);

        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);

        size_t max_elements = max_elements_i;
        if (max_elements < cur_element_count) max_elements = max_elements_;
        max_elements_ = max_elements;
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);
        publishEntryPoint();

        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);

        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();

        auto pos = input.tellg();

        /// Optional - check if index is ok:
        input.seekg(cur_element_count * size_data_per_element_, input.cur);
        for (size_t i = 0; i < cur_element_count; i++) {
            if (input.tellg() < 0 || input.tellg() >= total_filesize) {
                throw std::runtime_error(
                    "Index seems to be corrupted or unsupported");
            }

            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize != 0) {
                input.seekg(linkListSize, input.cur);
            }
        }

        if (input.tellg() != total_filesize)
            throw std::runtime_error(
                "Index seems to be corrupted or unsupported");

        input.clear();

        input.seekg(pos, input.beg);

        data_level0_memory_ =
            (char *)malloc(max_elements * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error(
                "Not enough memory: loadIndex failed to allocate level0");
        input.read(data_level0_memory_,
                   cur_element_count * size_data_per_element_);

        size_links_per_element_ =
            maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

        size_links_level0_ =
            maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        std::vector<std::shared_mutex>(max_elements).swap(link_list_locks_);
        std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS)
            .swap(label_op_locks_);

        visited_list_pool_.reset(new VisitedListPool(1, max_elements));

        linkLists_ = (char **)malloc(sizeof(void *) * max_elements);
        if (linkLists_ == nullptr)
            throw std::runtime_error(
                "Not enough memory: loadIndex failed to allocate linklists");
        element_levels_ = std::vector<int>(max_elements);
        initBaseInsertNeighborStorage(max_elements);
        revSize_ = 1.0 / mult_;
        ef_ = 10;
        initWatermarkState(max_elements_);
        for (size_t i = 0; i < cur_element_count; i++) {
            label_lookup_[getExternalLabel(i)] = i;
            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize == 0) {
                element_levels_[i] = 0;
                linkLists_[i] = nullptr;
            } else {
                element_levels_[i] = linkListSize / size_links_per_element_;
                linkLists_[i] = (char *)malloc(linkListSize);
                if (linkLists_[i] == nullptr)
                    throw std::runtime_error(
                        "Not enough memory: loadIndex failed to allocate "
                        "linklist");
                input.read(linkLists_[i], linkListSize);
            }
        }

        for (size_t i = 0; i < cur_element_count; ++i) {
            const linklistsizeint *ll = get_linklist0(
                static_cast<tableint>(i));
            const size_t count = std::min<size_t>(
                getListCount(ll), base_insert_neighbor_stride_);
            const tableint *neighbors =
                reinterpret_cast<const tableint *>(ll + 1);
            const size_t base = i * base_insert_neighbor_stride_;
            for (size_t j = 0; j < count; ++j)
                base_insert_neighbors_[base + j] = neighbors[j];
            base_insert_neighbor_counts_[i] =
                static_cast<uint16_t>(count);
            insertion_complete_[i].store(true, std::memory_order_relaxed);
        }
        if (cur_element_count > 0) {
            recordCommitBatch(0, cur_element_count);
            committed_batch_boundaries_.push_back(cur_element_count);
        }
        global_commit_wm_.store(
            cur_element_count ? static_cast<long>(cur_element_count - 1) : -1,
            std::memory_order_relaxed);

        for (size_t i = 0; i < cur_element_count; i++) {
            if (isMarkedDeleted(i)) {
                num_deleted_ += 1;
                if (allow_replace_deleted_) deleted_elements.insert(i);
            }
        }

        input.close();

        return;
    }

    template <typename data_t>
    std::vector<data_t> getDataByLabel(labeltype label) const {
        // lock all operations with element by label
        std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock<std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        char *data_ptrv = getDataByInternalId(internalId);
        size_t dim = *((size_t *)dist_func_param_);
        std::vector<data_t> data;
        data_t *data_ptr = (data_t *)data_ptrv;
        for (size_t i = 0; i < dim; i++) {
            data.push_back(*data_ptr);
            data_ptr += 1;
        }
        return data;
    }

    // Mark a label deleted without rewiring the graph.
    void markDelete(labeltype label) {
        // lock all operations with element by label
        std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock<std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        markDeletedInternal(internalId);
    }

    // Store the deletion flag in link-list metadata.
    void markDeletedInternal(tableint internalId) {
        assert(internalId < cur_element_count);
        if (!isMarkedDeleted(internalId)) {
            unsigned char *ll_cur =
                ((unsigned char *)get_linklist0(internalId)) + 2;
            *ll_cur |= DELETE_MARK;
            num_deleted_ += 1;
            if (allow_replace_deleted_) {
                std::unique_lock<std::mutex> lock_deleted_elements(
                    deleted_elements_lock);
                deleted_elements.insert(internalId);
            }
        } else {
            throw std::runtime_error(
                "The requested to delete element is already deleted");
        }
    }

    // Clear a deletion flag; unsafe while deleted slots may be replaced.
    void unmarkDelete(labeltype label) {
        // lock all operations with element by label
        std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock<std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        unmarkDeletedInternal(internalId);
    }

    // Clear a node's deletion flag.
    void unmarkDeletedInternal(tableint internalId) {
        assert(internalId < cur_element_count);
        if (isMarkedDeleted(internalId)) {
            unsigned char *ll_cur =
                ((unsigned char *)get_linklist0(internalId)) + 2;
            *ll_cur &= ~DELETE_MARK;
            num_deleted_ -= 1;
            if (allow_replace_deleted_) {
                std::unique_lock<std::mutex> lock_deleted_elements(
                    deleted_elements_lock);
                deleted_elements.erase(internalId);
            }
        } else {
            throw std::runtime_error(
                "The requested to undelete element is not deleted");
        }
    }

    // Read the deletion flag from link-list metadata.
    bool isMarkedDeleted(tableint internalId) const {
        unsigned char *ll_cur =
            ((unsigned char *)get_linklist0(internalId)) + 2;
        return *ll_cur & DELETE_MARK;
    }

    unsigned short int getListCount(const linklistsizeint *ptr) const {
        return *((unsigned short int *)ptr);
    }

    void setListCount(linklistsizeint *ptr, unsigned short int size) const {
        *((unsigned short int *)(ptr)) = *((unsigned short int *)&size);
    }

    // Add or update a point, optionally reusing a deleted slot.
    void addPoint(const void *data_point, labeltype label,
                  bool replace_deleted = false) override {
        if ((allow_replace_deleted_ == false) && (replace_deleted == true)) {
            throw std::runtime_error(
                "Replacement of deleted elements is disabled in constructor");
        }

        // lock all operations with element by label
        std::unique_lock<std::mutex> lock_label(getLabelOpMutex(label));
        if (!replace_deleted) {
            addPoint(data_point, label, -1);
            return;
        }
        // check if there is vacant place
        tableint internal_id_replaced;
        std::unique_lock<std::mutex> lock_deleted_elements(
            deleted_elements_lock);
        bool is_vacant_place = !deleted_elements.empty();
        if (is_vacant_place) {
            internal_id_replaced = *deleted_elements.begin();
            deleted_elements.erase(internal_id_replaced);
        }
        lock_deleted_elements.unlock();

        // if there is no vacant place then add or update point
        // else add point to vacant place
        if (!is_vacant_place) {
            addPoint(data_point, label, -1);
        } else {
            // we assume that there are no concurrent operations on deleted
            // element
            labeltype label_replaced = getExternalLabel(internal_id_replaced);
            setExternalLabel(internal_id_replaced, label);

            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            label_lookup_.erase(label_replaced);
            label_lookup_[label] = internal_id_replaced;
            lock_table.unlock();

            unmarkDeletedInternal(internal_id_replaced);
            updatePoint(data_point, internal_id_replaced, 1.0);
        }
    }

    // Unsupported under MVCC: rewrites a link list without an undo prune, so commit reads
    // can't reconstruct dropped edges. ANNchor's unique-tag usage never reaches this path.
    void updatePoint(const void *dataPoint, tableint internalId,
                     float updateNeighborProbability) {
        // update the feature vector associated with existing point with new
        // vector
        memcpy(getDataByInternalId(internalId), dataPoint, data_size_);

        const auto entry = loadEntryPoint();
        const tableint entryPointCopy = entry.first;
        const int maxLevelCopy = entry.second;
        if (maxLevelCopy < 0) return;  // nothing linked yet
        // If point to be updated is entry point and graph just contains single
        // element then just return.
        if (entryPointCopy == internalId && cur_element_count == 1) return;

        int elemLevel = element_levels_[internalId];
        std::uniform_real_distribution<float> distribution(0.0, 1.0);
        for (int layer = 0; layer <= elemLevel; layer++) {
            std::unordered_set<tableint> sCand;
            std::unordered_set<tableint> sNeigh;
            std::vector<tableint> listOneHop =
                getConnectionsWithLock(internalId, layer);
            if (listOneHop.size() == 0) continue;

            sCand.insert(internalId);

            for (auto &&elOneHop : listOneHop) {
                sCand.insert(elOneHop);

                if (distribution(update_probability_generator_) >
                    updateNeighborProbability)
                    continue;

                sNeigh.insert(elOneHop);

                std::vector<tableint> listTwoHop =
                    getConnectionsWithLock(elOneHop, layer);
                for (auto &&elTwoHop : listTwoHop) {
                    sCand.insert(elTwoHop);
                }
            }

            for (auto &&neigh : sNeigh) {
                // if (neigh == internalId)
                //     continue;

                std::priority_queue<std::pair<dist_t, tableint>,
                                    std::vector<std::pair<dist_t, tableint>>,
                                    CompareByFirst>
                    candidates;
                size_t size =
                    sCand.find(neigh) == sCand.end()
                        ? sCand.size()
                        : sCand.size() -
                              1;  // sCand guaranteed to have size >= 1
                size_t elementsToKeep = std::min(ef_construction_, size);
                for (auto &&cand : sCand) {
                    if (cand == neigh) continue;

                    dist_t distance = fstdistfunc_(getDataByInternalId(neigh),
                                                   getDataByInternalId(cand),
                                                   dist_func_param_);
                    if (candidates.size() < elementsToKeep) {
                        candidates.emplace(distance, cand);
                    } else {
                        if (distance < candidates.top().first) {
                            candidates.pop();
                            candidates.emplace(distance, cand);
                        }
                    }
                }

                // Retrieve neighbours using heuristic and set connections.
                getNeighborsByHeuristic(candidates,
                                        layer == 0 ? maxM0_ : maxM_);

                {
                    std::unique_lock<std::shared_mutex> lock(
                        link_list_locks_[neigh]);
                    linklistsizeint *ll_cur;
                    ll_cur = get_linklist_at_level(neigh, layer);
                    size_t candSize = candidates.size();
                    setListCount(ll_cur, candSize);
                    tableint *data = (tableint *)(ll_cur + 1);
                    for (size_t idx = 0; idx < candSize; idx++) {
                        data[idx] = candidates.top().second;
                        candidates.pop();
                    }
                }
            }
        }

        repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId,
                                   elemLevel, maxLevelCopy);
    }

    void repairConnectionsForUpdate(const void *dataPoint,
                                    tableint entryPointInternalId,
                                    tableint dataPointInternalId,
                                    int dataPointLevel, int maxLevel) {
        tableint currObj = entryPointInternalId;
        if (dataPointLevel < maxLevel) {
            dist_t curdist = fstdistfunc_(
                dataPoint, getDataByInternalId(currObj), dist_func_param_);
            for (int level = maxLevel; level > dataPointLevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    unsigned int *data;
                    std::unique_lock<std::shared_mutex> lock(
                        link_list_locks_[currObj]);
                    data = get_linklist_at_level(currObj, level);
                    int size = getListCount(data);
                    tableint *datal = (tableint *)(data + 1);
#ifdef USE_SSE
                    _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
#endif
                    for (int i = 0; i < size; i++) {
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(*(datal + i + 1)),
                                     _MM_HINT_T0);
#endif
                        tableint cand = datal[i];
                        dist_t d =
                            fstdistfunc_(dataPoint, getDataByInternalId(cand),
                                         dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        if (dataPointLevel > maxLevel)
            throw std::runtime_error(
                "Level of item to be updated cannot be bigger than max level");

        for (int level = dataPointLevel; level >= 0; level--) {
            std::priority_queue<std::pair<dist_t, tableint>,
                                std::vector<std::pair<dist_t, tableint>>,
                                CompareByFirst>
                topCandidates = searchBaseLayer(currObj, dataPoint, level);

            std::priority_queue<std::pair<dist_t, tableint>,
                                std::vector<std::pair<dist_t, tableint>>,
                                CompareByFirst>
                filteredTopCandidates;
            while (topCandidates.size() > 0) {
                if (topCandidates.top().second != dataPointInternalId)
                    filteredTopCandidates.push(topCandidates.top());

                topCandidates.pop();
            }

            // Filtering the entry point can leave no candidate.
            if (filteredTopCandidates.size() > 0) {
                bool epDeleted = isMarkedDeleted(entryPointInternalId);
                if (epDeleted) {
                    filteredTopCandidates.emplace(
                        fstdistfunc_(dataPoint,
                                     getDataByInternalId(entryPointInternalId),
                                     dist_func_param_),
                        entryPointInternalId);
                    if (filteredTopCandidates.size() > ef_construction_)
                        filteredTopCandidates.pop();
                }

                currObj = mutuallyConnectNewElement(
                    dataPoint, dataPointInternalId, filteredTopCandidates,
                    level, true);
            }
        }
    }

    std::vector<tableint> getConnectionsWithLock(tableint internalId,
                                                 int level) {
        std::unique_lock<std::shared_mutex> lock(link_list_locks_[internalId]);
        unsigned int *data = get_linklist_at_level(internalId, level);
        int size = getListCount(data);
        std::vector<tableint> result(size);
        tableint *ll = (tableint *)(data + 1);
        memcpy(result.data(), ll, size * sizeof(tableint));
        return result;
    }

    struct InsertNeighborView {
        const tableint *data{nullptr};
        size_t count{0};

        const tableint *begin() const { return data; }
        const tableint *end() const {
            return data ? data + count : nullptr;
        }
        size_t size() const { return count; }
        bool empty() const { return count == 0; }
    };

    // View over a node's insertion-time neighbor ids. Valid only after that node's
    // addPoint returned; storage is fixed for the lifetime (resizeIndex must not overlap).
    InsertNeighborView getInsertNeighbors(
        tableint internalId) const {
        if (static_cast<size_t>(internalId) >=
            base_insert_neighbor_counts_.size()) {
            return {};
        }
        const size_t count =
            std::min<size_t>(base_insert_neighbor_counts_[internalId],
                             base_insert_neighbor_stride_);
        const size_t base =
            static_cast<size_t>(internalId) * base_insert_neighbor_stride_;
        return InsertNeighborView{
            base_insert_neighbors_.data() + base, count};
    }

    // Two-stage stage 1: upper-layer greedy descent to the level-0 entry (read-only).
    // kNoLanding = empty graph.
    tableint locateLanding(const void *data_point) const {
        const auto entry = loadEntryPoint();
        tableint currObj = entry.first;
        const int maxlevelcopy = entry.second;
        if ((signed)currObj == -1) return kNoLanding;
        dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj),
                                      dist_func_param_);
        for (int level = maxlevelcopy; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                std::shared_lock<std::shared_mutex> lock(
                    link_list_locks_[currObj]);
                unsigned int *data = get_linklist(currObj, level);
                int size = getListCount(data);
                tableint *datal = (tableint *)(data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand >= max_elements_ ||
                        !insertion_complete_[cand].load(
                            std::memory_order_acquire))
                        continue;  // skip dirty/incomplete candidate (concurrent insert)
                    dist_t d = fstdistfunc_(data_point,
                                            getDataByInternalId(cand),
                                            dist_func_param_);
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }
        return currObj;
    }

    tableint addPoint(const void *data_point, labeltype label, int level,
                      bool defer_watermark = false,
                      bool record_snapshot = true,
                      tableint landing = kNoLanding,
                      bool *inserted_new = nullptr,
                      bool reject_existing = false,
                      bool consume_reservation = false,
                      tableint assigned_id = kNoLanding,
                      tableint batch_version = kNoLanding) {
        if (inserted_new) *inserted_new = false;
        tableint cur_c = 0;
        {
            // Checking if the element with the same label already exists
            // if so, updating it *instead* of creating a new element.
            std::unique_lock<std::mutex> lock_table(label_lookup_lock);
            const auto reserved = reserved_labels_.find(label);
            const auto reserved_id = reserved_label_ids_.find(label);
            const bool has_assigned_id = assigned_id != kNoLanding;
            if (consume_reservation) {
                if (reserved == reserved_labels_.end())
                    throw std::logic_error(
                        "ANNchor addPoint is missing its label reservation");
                if (has_assigned_id &&
                    (reserved_id == reserved_label_ids_.end() ||
                     reserved_id->second != assigned_id))
                    throw std::logic_error(
                        "ANNchor addPoint received the wrong reserved id");
                if (!has_assigned_id &&
                    reserved_id != reserved_label_ids_.end())
                    throw std::logic_error(
                        "ANNchor addPoint omitted its assigned batch id");
            } else if (reserved != reserved_labels_.end()) {
                throw std::invalid_argument(
                    "label is reserved by a concurrent ANNchor insert batch");
            }
            auto search = label_lookup_.find(label);
            if (search != label_lookup_.end()) {
                tableint existingInternalId = search->second;
                if (reject_existing) {
                    throw std::invalid_argument(
                        "duplicate-label update is unsupported with "
                        "ANNchor snapshot region filtering");
                }
                if (allow_replace_deleted_) {
                    if (isMarkedDeleted(existingInternalId)) {
                        throw std::runtime_error(
                            "Can't use addPoint to update deleted elements if "
                            "replacement of deleted elements is enabled.");
                    }
                }
                lock_table.unlock();

                if (isMarkedDeleted(existingInternalId)) {
                    unmarkDeletedInternal(existingInternalId);
                }
                updatePoint(data_point, existingInternalId, 1.0);

                return existingInternalId;
            }

            const size_t current = cur_element_count.load(
                std::memory_order_relaxed);
            if (reserved_label_ids_.size() > reserved_labels_.size())
                throw std::logic_error(
                    "ANNchor label reservation accounting drift");
            const size_t unassigned =
                reserved_labels_.size() - reserved_label_ids_.size();
            if (!has_assigned_id &&
                (current >= max_elements_ ||
                 unassigned > max_elements_ - current - 1))
                throw std::runtime_error(
                    "The number of elements exceeds the specified limit");

            cur_c = has_assigned_id ? assigned_id
                                    : static_cast<tableint>(current);
            // Allocate before minting the id to avoid holes on failure.
            const auto inserted = label_lookup_.try_emplace(label, cur_c);
            if (!inserted.second)
                throw std::logic_error(
                    "ANNchor label appeared during locked ID allocation");
            if (!has_assigned_id) {
                try {
                    std::lock_guard<std::mutex> advance_guard(
                        watermark_advance_mu_);
                    reserveCommitMetadataLocked();
                    const auto batch_inserted = pending_commit_batches_.emplace(
                        current, PendingCommitBatch{current + 1, false});
                    if (!batch_inserted.second)
                        throw std::logic_error(
                            "ANNchor implicit commit batch overlaps a range");
                } catch (...) {
                    label_lookup_.erase(inserted.first);
                    throw;
                }
                cur_element_count.store(current + 1,
                                        std::memory_order_release);
            }
            if (consume_reservation) {
                if (reserved_id != reserved_label_ids_.end())
                    reserved_label_ids_.erase(reserved_id);
                reserved_labels_.erase(reserved);
            }
            if (inserted_new) *inserted_new = true;
        }

        const tableint pruning_batch =
            batch_version == kNoLanding ? cur_c : batch_version;

        insertion_complete_[cur_c].store(false, std::memory_order_relaxed);
        int curlevel = getRandomLevel(mult_);
        if (level > 0) curlevel = level;

        // Keep the global-before-link lock order used by top-level inserts.
        std::unique_lock<std::mutex> templock(global);
        int maxlevelcopy = maxlevel_;
        tableint currObj = enterpoint_node_;
        tableint enterpoint_copy = enterpoint_node_;

        std::unique_lock<std::shared_mutex> lock_el(link_list_locks_[cur_c]);
        element_levels_[cur_c] = curlevel;
        if (curlevel <= maxlevelcopy) templock.unlock();

        memset(data_level0_memory_ + cur_c * size_data_per_element_ +
                   offsetLevel0_,
               0, size_data_per_element_);

        // Initialisation of the data and label
        memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
        memcpy(getDataByInternalId(cur_c), data_point, data_size_);

        if (curlevel) {
            linkLists_[cur_c] =
                (char *)malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[cur_c] == nullptr)
                throw std::runtime_error(
                    "Not enough memory: addPoint failed to allocate linklist");
            memset(linkLists_[cur_c], 0,
                   size_links_per_element_ * curlevel + 1);
        }

        if ((signed)currObj != -1) {
            // Two-stage stage 2: reuse the registration-time landing; stale/invalid
            // landing falls back to descent.
            bool landed = false;
            if (curlevel == 0 && landing != kNoLanding &&
                static_cast<size_t>(landing) <
                    cur_element_count.load(std::memory_order_acquire) &&
                insertion_complete_[landing].load(
                    std::memory_order_acquire) &&
                !isMarkedDeleted(landing)) {
                currObj = landing;
                landed = true;
            }
            if (!landed && curlevel < maxlevelcopy) {
                dist_t curdist = fstdistfunc_(
                    data_point, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxlevelcopy; level > curlevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock<std::shared_mutex> lock(
                            link_list_locks_[currObj]);
                        data = get_linklist(currObj, level);
                        int size = getListCount(data);
                        tableint *datal = (tableint *)(data + 1);
                        for (int i = 0; i < size; i++) {
                            tableint cand = datal[i];
                            if (cand >= max_elements_ ||
                                !insertion_complete_[cand].load(
                                    std::memory_order_acquire))
                                continue;  // skip dirty/incomplete candidate (concurrent insert)
                            dist_t d = fstdistfunc_(data_point,
                                                    getDataByInternalId(cand),
                                                    dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            bool epDeleted = isMarkedDeleted(enterpoint_copy);
            for (int level = std::min(curlevel, maxlevelcopy); level >= 0;
                 level--) {
                if (level > maxlevelcopy || level < 0)  // possible?
                    throw std::runtime_error("Level error");

                auto make_live_top_candidates = [&]() {
                    std::priority_queue<
                        std::pair<dist_t, tableint>,
                        std::vector<std::pair<dist_t, tableint>>,
                        CompareByFirst>
                        // Gate on coop's runtime flag; don't yield while holding `global`
                        // (every other insert waits on it).
                        tc = searchBaseLayer(
                            currObj, data_point, level,
                            fine_grain_yield_active_.load(std::memory_order_acquire) &&
                                !templock.owns_lock());
                    if (epDeleted) {
                        tc.emplace(
                            fstdistfunc_(data_point,
                                         getDataByInternalId(enterpoint_copy),
                                         dist_func_param_),
                            enterpoint_copy);
                        if (tc.size() > ef_construction_) tc.pop();
                    }
                    return tc;
                };

                auto top_candidates = make_live_top_candidates();

                currObj = mutuallyConnectNewElement(
                    data_point, cur_c, top_candidates, level, false,
                    record_snapshot, pruning_batch);
            }
        } else {
            // Do nothing for the first element
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }

        // Releasing lock for the maximum level
        if ((signed)enterpoint_copy != -1 && curlevel > maxlevelcopy) {
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }
        if (!defer_watermark) {
            commitNode(cur_c, -1);
        }
        // Readers see a new entry point where they used to acquire global.
        if (templock.owns_lock()) publishEntryPoint();
        return cur_c;
    }

    // The facade may supply an existing batch pin.
    std::priority_queue<std::pair<dist_t, labeltype>> searchKnn(
        const void *query_data, size_t k,
        BaseFilterFunctor *isIdAllowed = nullptr,
        size_t commit_wm = std::numeric_limits<size_t>::max())
        const override {
        if (enable_snapshot_ &&
            commit_wm != std::numeric_limits<size_t>::max()) {
            auto pin = const_cast<HierarchicalNSW *>(this)->pinCommitView(
                commit_wm);
            return searchKnnImpl(query_data, k, isIdAllowed, commit_wm);
        }
        return searchKnnImpl(query_data, k, isIdAllowed, commit_wm);
    }

    std::priority_queue<std::pair<dist_t, labeltype>> searchKnnPinned(
        const void *query_data, size_t k, BaseFilterFunctor *isIdAllowed,
        size_t commit_wm, const CommitViewPin &pin) const {
        if (!enable_snapshot_ ||
            !pin.protects(&snapshot_tracker_, commit_wm))
            throw std::logic_error(
                "ANNchor committed search does not match its active pin");
        return searchKnnImpl(query_data, k, isIdAllowed, commit_wm);
    }

    // searchKnn over the commit view: commit_wm bounds the result (committed
    // traversal also skips in-flight ids); the caller merges the backlog separately.
    std::priority_queue<std::pair<dist_t, labeltype>> searchKnnImpl(
        const void *query_data, size_t k, BaseFilterFunctor *isIdAllowed,
        size_t commit_wm) const {
        std::priority_queue<std::pair<dist_t, labeltype>> result;
        if (cur_element_count == 0) return result;

        const auto entry = getEntryPointForView(commit_wm);
        tableint currObj = entry.first;
        const int entry_maxlevel = entry.second;
        if (entry_maxlevel < 0 ||
            currObj == std::numeric_limits<tableint>::max())
            return result;
        dist_t curdist =
            fstdistfunc_(query_data, getDataByInternalId(currObj),
                         dist_func_param_);
        // Off: route through the live graph; the base layer applies the view.
        const bool committed_traversal =
            commit_wm != std::numeric_limits<size_t>::max() &&
            enable_committed_traversal_;

        for (int level = entry_maxlevel; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                const tableint expanded = currObj;
                // Read lock belongs to M1; otherwise a raw unlocked read.
                std::shared_lock<std::shared_mutex> lock(
                    link_list_locks_[expanded], std::defer_lock);
                if (committed_traversal) lock.lock();
                unsigned int *data;

                data = (unsigned int *)get_linklist(expanded, level);
                int size = getListCount(data);
                metric_hops++;
                metric_distance_computations += size;

                auto consider = [&](tableint cand) {
                    if (cand >= max_elements_) return;
                    if (committed_traversal &&
                        (!insertion_complete_[cand].load(
                             std::memory_order_acquire) ||
                         static_cast<size_t>(cand) >= commit_wm))
                        return;
                    dist_t d = fstdistfunc_(query_data,
                                            getDataByInternalId(cand),
                                            dist_func_param_);
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                };
                tableint *datal = (tableint *)(data + 1);
                for (int i = 0; i < size; i++) consider(datal[i]);
                if (committed_traversal) {
                    forEachReplayEdgeAtLevelLocked(
                        expanded, level, commit_wm, [&](tableint restored) {
                            metric_distance_computations++;
                            consider(restored);
                        });
                }
            }
        }

        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst>
            top_candidates;
        bool bare_bone_search = !num_deleted_ && !isIdAllowed;
        if (bare_bone_search) {
            top_candidates = searchBaseLayerST<true>(
                currObj, query_data, std::max(ef_, k), isIdAllowed, nullptr,
                commit_wm);
        } else {
            top_candidates = searchBaseLayerST<false>(
                currObj, query_data, std::max(ef_, k), isIdAllowed, nullptr,
                commit_wm);
        }

        while (top_candidates.size() > k) {
            top_candidates.pop();
        }
        M2SearchResultIds* const m2_result_ids = g_m2_result_ids_collect;
        while (top_candidates.size() > 0) {
            std::pair<dist_t, tableint> rez = top_candidates.top();
            if (m2_result_ids) m2_result_ids->append_no_grow(rez.second);
            result.push(std::pair<dist_t, labeltype>(
                rez.first, getExternalLabel(rez.second)));
            top_candidates.pop();
        }
        return result;
    }

    std::vector<std::pair<dist_t, labeltype>> searchStopConditionClosest(
        const void *query_data, BaseSearchStopCondition<dist_t> &stop_condition,
        BaseFilterFunctor *isIdAllowed = nullptr) const {
        std::vector<std::pair<dist_t, labeltype>> result;
        if (cur_element_count == 0) return result;

        const auto entry =
            getEntryPointForView(std::numeric_limits<size_t>::max());
        tableint currObj = entry.first;
        const int entry_maxlevel = entry.second;
        if (entry_maxlevel < 0 ||
            currObj == std::numeric_limits<tableint>::max())
            return result;
        dist_t curdist =
            fstdistfunc_(query_data, getDataByInternalId(currObj),
                         dist_func_param_);

        for (int level = entry_maxlevel; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                std::shared_lock<std::shared_mutex> lock(
                    link_list_locks_[currObj]);

                data = (unsigned int *)get_linklist(currObj, level);
                int size = getListCount(data);
                metric_hops++;
                metric_distance_computations += size;

                tableint *datal = (tableint *)(data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand >= max_elements_ ||
                        !insertion_complete_[cand].load(
                            std::memory_order_acquire))
                        continue;  // skip dirty/incomplete candidate (concurrent insert)
                    dist_t d =
                        fstdistfunc_(query_data, getDataByInternalId(cand),
                                     dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::priority_queue<std::pair<dist_t, tableint>,
                            std::vector<std::pair<dist_t, tableint>>,
                            CompareByFirst>
            top_candidates;
        top_candidates = searchBaseLayerST<false>(currObj, query_data, 0,
                                                  isIdAllowed, &stop_condition);

        size_t sz = top_candidates.size();
        result.resize(sz);
        while (!top_candidates.empty()) {
            result[--sz] = top_candidates.top();
            top_candidates.pop();
        }

        stop_condition.filter_results(result);

        return result;
    }

    void checkIntegrity() {
        int connections_checked = 0;
        std::vector<int> inbound_connections_num(cur_element_count, 0);
        for (int i = 0; i < cur_element_count; i++) {
            for (int l = 0; l <= element_levels_[i]; l++) {
                linklistsizeint *ll_cur = get_linklist_at_level(i, l);
                int size = getListCount(ll_cur);
                tableint *data = (tableint *)(ll_cur + 1);
                std::unordered_set<tableint> s;
                for (int j = 0; j < size; j++) {
                    assert(data[j] < cur_element_count);
                    assert(data[j] != i);
                    inbound_connections_num[data[j]]++;
                    s.insert(data[j]);
                    connections_checked++;
                }
                assert(s.size() == size);
            }
        }
        if (cur_element_count > 1) {
            int min1 = inbound_connections_num[0],
                max1 = inbound_connections_num[0];
            for (int i = 0; i < cur_element_count; i++) {
                assert(inbound_connections_num[i] > 0);
                min1 = std::min(inbound_connections_num[i], min1);
                max1 = std::max(inbound_connections_num[i], max1);
            }
            std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1
                      << "\n";
        }
        std::cout << "integrity ok, checked " << connections_checked
                  << " connections\n";
    }
};
}  // namespace annchor

#endif  // ANNCHOR_MVCC_HNSWALG_H
