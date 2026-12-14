#ifndef ANNCHOR_MVCC_UNDO_LOG_H
#define ANNCHOR_MVCC_UNDO_LOG_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace annchor {

// One edge removed by a write batch.
struct PruneRecord {
    uint32_t pruning_batch{0};
    uint32_t old_neighbor{0};
};

// Changes made by one truncation, for the optional running totals.
struct UndoLogDelta {
    size_t retired{0};
    size_t freed{0};
    size_t cap_bytes_freed{0};
};

// Records for one node and one HNSW layer.
struct LayerUndoLog {
    std::vector<PruneRecord> records;
    std::atomic<uint32_t> gc_start_{0};

    LayerUndoLog() = default;
    LayerUndoLog(LayerUndoLog&& other) noexcept
        : records(std::move(other.records)),
          gc_start_(other.gc_start_.load(std::memory_order_relaxed)) {}
    LayerUndoLog& operator=(LayerUndoLog&& other) noexcept {
        records = std::move(other.records);
        gc_start_.store(other.gc_start_.load(std::memory_order_relaxed),
                        std::memory_order_relaxed);
        return *this;
    }
    LayerUndoLog(const LayerUndoLog&) = delete;
    LayerUndoLog& operator=(const LayerUndoLog&) = delete;

    // cap_added (optional) receives the growth of the record buffer, in bytes.
    void append(uint32_t pruning_batch, uint32_t old_neighbor,
                size_t* cap_added = nullptr) {
        const size_t before = cap_added ? records.capacity() : 0;
        records.push_back(PruneRecord{pruning_batch, old_neighbor});
        if (cap_added)
            *cap_added += (records.capacity() - before) * sizeof(PruneRecord);
    }

    size_t getRecoverRecords(const PruneRecord** out) const noexcept {
        const uint32_t start = gc_start_.load(std::memory_order_acquire);
        const size_t count = records.size();
        if (start >= count) {
            *out = nullptr;
            return 0;
        }
        *out = records.data() + start;
        return count - start;
    }

    // Batch versions are unordered, so GC removes only a safe leading run.
    // With compact, the retired run is also freed; the caller then holds this
    // node's exclusive latch, so no reader holds a pointer into the buffer.
    void truncateBefore(uint32_t safe_batch, bool compact = false,
                        UndoLogDelta* delta = nullptr) noexcept {
        if (records.empty()) return;
        uint32_t start = gc_start_.load(std::memory_order_relaxed);
        const size_t count = records.size();
        uint32_t next = start;
        while (next < count && records[next].pruning_batch < safe_batch) ++next;
        if (next > start) {
            uint32_t expected = start;
            while (expected < next) {
                if (gc_start_.compare_exchange_weak(expected, next,
                                                    std::memory_order_release,
                                                    std::memory_order_relaxed)) {
                    if (delta) delta->retired += next - expected;
                    break;
                }
                if (expected >= next) break;
            }
        }
        if (compact) compactRetired(delta);
    }

    bool hasLiveRecords() const noexcept {
        return gc_start_.load(std::memory_order_acquire) < records.size();
    }

   private:
    // Free the retired prefix once it is at least half the buffer, so each
    // record is moved O(1) times amortized.
    void compactRetired(UndoLogDelta* delta) noexcept {
        const size_t retired = gc_start_.load(std::memory_order_relaxed);
        const size_t count = records.size();
        if (retired == 0) return;
        const size_t before = records.capacity();
        if (retired >= count) {
            std::vector<PruneRecord>().swap(records);
        } else if (retired * 2 >= count) {
            records.erase(records.begin(),
                          records.begin() + static_cast<std::ptrdiff_t>(retired));
            if (records.capacity() > 2 * records.size()) records.shrink_to_fit();
        } else {
            return;
        }
        gc_start_.store(0, std::memory_order_release);
        if (delta) {
            delta->freed += std::min(retired, count);
            delta->cap_bytes_freed +=
                (before - records.capacity()) * sizeof(PruneRecord);
        }
    }
};

// Per-node logs partitioned by HNSW layer.
struct NodeUndoLog {
    std::vector<LayerUndoLog> layers;

    void append(uint32_t level, uint32_t pruning_batch, uint32_t old_neighbor,
                size_t* cap_added = nullptr) {
        if (layers.size() <= level) {
            const size_t before = cap_added ? layers.capacity() : 0;
            layers.resize(static_cast<size_t>(level) + 1);
            if (cap_added)
                *cap_added +=
                    (layers.capacity() - before) * sizeof(LayerUndoLog);
        }
        layers[level].append(pruning_batch, old_neighbor, cap_added);
    }

    size_t getRecoverRecords(uint32_t level,
                             const PruneRecord** out) const noexcept {
        if (level >= layers.size()) {
            *out = nullptr;
            return 0;
        }
        return layers[level].getRecoverRecords(out);
    }

    void truncateBefore(uint32_t safe_batch, bool compact = false,
                        UndoLogDelta* delta = nullptr) noexcept {
        for (LayerUndoLog& layer : layers)
            layer.truncateBefore(safe_batch, compact, delta);
    }

    bool hasLiveRecords() const noexcept {
        for (const LayerUndoLog& layer : layers)
            if (layer.hasLiveRecords()) return true;
        return false;
    }
};

class UndoLogManager {
   public:
    explicit UndoLogManager(size_t max_nodes = 0) : max_nodes_(max_nodes) {
        if (max_nodes > 0) logs_.resize(max_nodes);
    }

    // Running totals for quickStats-style readers; set before the first prune.
    void setCounting(bool enabled) noexcept { counting_ = enabled; }
    bool isCounting() const noexcept { return counting_; }

    void recordPrune(uint32_t node_id, uint32_t level,
                     uint32_t deleted_neighbor, uint32_t pruning_batch) {
        if (!isCounting()) {
            logs_[node_id].append(level, pruning_batch, deleted_neighbor);
            return;
        }
        size_t cap_added = 0;
        logs_[node_id].append(level, pruning_batch, deleted_neighbor,
                              &cap_added);
        appended_.fetch_add(1, std::memory_order_relaxed);
        if (cap_added) capacity_bytes_.fetch_add(cap_added, std::memory_order_relaxed);
    }

    size_t getRecoverRecords(uint32_t node_id, uint32_t level,
                             const PruneRecord** out) const noexcept {
        if (node_id >= max_nodes_) {
            *out = nullptr;
            return 0;
        }
        return logs_[node_id].getRecoverRecords(level, out);
    }

    void truncateBefore(uint32_t node_id, uint32_t safe_batch,
                        bool compact = false) noexcept {
        if (node_id >= max_nodes_) return;
        if (!isCounting()) {
            logs_[node_id].truncateBefore(safe_batch, compact);
            return;
        }
        UndoLogDelta d;
        logs_[node_id].truncateBefore(safe_batch, compact, &d);
        if (d.retired) retired_.fetch_add(d.retired, std::memory_order_relaxed);
        if (d.freed) freed_.fetch_add(d.freed, std::memory_order_relaxed);
        if (d.cap_bytes_freed)
            capacity_bytes_.fetch_sub(d.cap_bytes_freed, std::memory_order_relaxed);
    }

    // Running totals; all zero unless counting was on from the first prune.
    size_t appendedRecords() const noexcept {
        return appended_.load(std::memory_order_relaxed);
    }
    size_t retiredRecords() const noexcept {
        return retired_.load(std::memory_order_relaxed);
    }
    size_t freedRecords() const noexcept {
        return freed_.load(std::memory_order_relaxed);
    }
    size_t capacityBytes() const noexcept {
        return capacity_bytes_.load(std::memory_order_relaxed);
    }

    bool hasLiveRecords(uint32_t node_id) const noexcept {
        return node_id < max_nodes_ && logs_[node_id].hasLiveRecords();
    }

    size_t bytes() const noexcept {
        size_t total = logs_.capacity() * sizeof(NodeUndoLog);
        for (const NodeUndoLog& node : logs_) {
            total += node.layers.capacity() * sizeof(LayerUndoLog);
            for (const LayerUndoLog& layer : node.layers)
                total += layer.records.capacity() * sizeof(PruneRecord);
        }
        return total;
    }

    size_t records() const noexcept {
        size_t total = 0;
        for (const NodeUndoLog& node : logs_)
            for (const LayerUndoLog& layer : node.layers)
                total += layer.records.size();
        return total;
    }

    struct Stats {
        static constexpr size_t kHistBuckets = 8;
        static constexpr size_t kColdBuckets = 5;
        size_t records{0};       // stored records
        size_t live{0};          // not yet retired by the GC horizon
        size_t needed{0};        // live and >= horizon (replayable by a pinned view)
        size_t record_bytes{0};  // per-node layer vectors + record buffers
        size_t fixed_bytes{0};   // per-node directory, independent of records
        size_t layer_header_bytes{0};  // layer vectors only
        size_t record_buf_bytes{0};    // record buffers only
        // Nodes by live records: 0, 1, 2, 3-4, 5-8, 9-16, 17-32, 33+.
        std::array<size_t, kHistBuckets> hist_l0{};
        std::array<size_t, kHistBuckets> hist_upper{};
        std::array<size_t, kHistBuckets> hist_total{};
        size_t max_node_live_l0{0};
        size_t max_node_live_upper{0};
        size_t max_node_live_total{0};
        // By rows committed since the node's last prune: never (or cleared),
        // <=100k, (100k,1M], (1M,10M], >10M.
        std::array<size_t, kColdBuckets> cold_nodes{};
        std::array<size_t, kColdBuckets> cold_live_records{};
        std::array<size_t, kColdBuckets> cold_reclaimable_unswept{};  // live, below horizon
        std::array<size_t, kColdBuckets> cold_retired_uncompacted{};
    };

    // One node's share of the census, for the caller's age bucketing.
    struct NodeCensus {
        size_t live{0};
        size_t reclaimable{0};  // live but below the horizon
        size_t retired{0};      // retired, not yet compacted
    };

    static size_t histBucket(size_t live) noexcept {
        if (live <= 2) return live;
        if (live <= 4) return 3;
        if (live <= 8) return 4;
        if (live <= 16) return 5;
        if (live <= 32) return 6;
        return 7;
    }

    // Caller holds node_id's latch (shared suffices).
    NodeCensus addNodeStats(uint32_t node_id, uint32_t horizon,
                            Stats& s) const noexcept {
        NodeCensus c;
        if (node_id >= max_nodes_) return c;
        const NodeUndoLog& node = logs_[node_id];
        const size_t header = node.layers.capacity() * sizeof(LayerUndoLog);
        s.layer_header_bytes += header;
        s.record_bytes += header;
        size_t live_l0 = 0, live_upper = 0;
        for (size_t lvl = 0; lvl < node.layers.size(); ++lvl) {
            const LayerUndoLog& layer = node.layers[lvl];
            const size_t count = layer.records.size();
            const size_t start = std::min<size_t>(
                layer.gc_start_.load(std::memory_order_acquire), count);
            const size_t buf = layer.records.capacity() * sizeof(PruneRecord);
            s.records += count;
            s.record_buf_bytes += buf;
            s.record_bytes += buf;
            c.retired += start;
            for (size_t i = start; i < count; ++i) {
                if (layer.records[i].pruning_batch >= horizon)
                    ++s.needed;
                else
                    ++c.reclaimable;
            }
            (lvl == 0 ? live_l0 : live_upper) += count - start;
        }
        c.live = live_l0 + live_upper;
        s.live += c.live;
        ++s.hist_l0[histBucket(live_l0)];
        ++s.hist_upper[histBucket(live_upper)];
        ++s.hist_total[histBucket(c.live)];
        s.max_node_live_l0 = std::max(s.max_node_live_l0, live_l0);
        s.max_node_live_upper = std::max(s.max_node_live_upper, live_upper);
        s.max_node_live_total = std::max(s.max_node_live_total, c.live);
        return c;
    }

    size_t fixedBytes() const noexcept {
        return logs_.capacity() * sizeof(NodeUndoLog);
    }

   private:
    size_t max_nodes_{0};
    std::vector<NodeUndoLog> logs_;
    bool counting_{false};  // plain: set before inserts, like the index's flags
    std::atomic<size_t> appended_{0};
    std::atomic<size_t> retired_{0};
    std::atomic<size_t> freed_{0};
    std::atomic<size_t> capacity_bytes_{0};
};

}  // namespace annchor

#endif  // ANNCHOR_MVCC_UNDO_LOG_H
