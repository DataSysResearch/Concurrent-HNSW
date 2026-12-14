#include <ANNchor/hnswlib/hnswalg.h>
#include <ANNchor/hnswlib/space_l2.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace {

using Index = annchor::HierarchicalNSW<float>;
using Id = annchor::tableint;

std::vector<Id> read_level0_locked(const Index& index, Id node) {
    const annchor::linklistsizeint* list = index.get_linklist0(node);
    const size_t count = index.getListCount(list);
    const Id* data = reinterpret_cast<const Id*>(list + 1);
    return std::vector<Id>(data, data + count);
}

void publish_level0_locked(Index& index, Id node,
                           const std::vector<Id>& edges) {
    annchor::linklistsizeint* list = index.get_linklist0(node);
    Id* data = reinterpret_cast<Id*>(list + 1);
    std::copy(edges.begin(), edges.end(), data);
    index.setListCount(list, static_cast<unsigned short>(edges.size()));
}

bool wait_until(const std::atomic<bool>& flag) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!flag.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return flag.load(std::memory_order_acquire);
}

std::vector<annchor::labeltype> drain(
    std::priority_queue<std::pair<float, annchor::labeltype>> heap) {
    std::vector<annchor::labeltype> labels;
    while (!heap.empty()) {
        labels.push_back(heap.top().second);
        heap.pop();
    }
    return labels;
}

bool contains(const std::vector<annchor::labeltype>& labels,
              annchor::labeltype label) {
    return std::find(labels.begin(), labels.end(), label) != labels.end();
}

}  // namespace

int main() {
    constexpr size_t dim = 4;
    constexpr size_t max_elements = 8;
    constexpr Id u = 0;
    constexpr Id p = 1;
    constexpr Id q = 2;
    constexpr Id r = 3;
    constexpr Id x_a = 4;
    constexpr Id x_b = 5;
    constexpr size_t c_a = 5;  // A is visible; B is excluded.
    constexpr Id b_a = x_a;
    constexpr Id b_b = x_b;

    annchor::L2Space space(dim);
    Index index(&space, max_elements, /*M=*/4, /*ef_construction=*/32,
                /*random_seed=*/17, /*allow_replace_deleted=*/false,
                /*num_threads=*/2);

    // Build six committed singleton batches without M1, then enable the M1
    // substrate and install the exact node-local conflict from Figure 5.
    index.setEnableSnapshot(false);
    const float vectors[6][dim] = {
        {100.0f, 0.0f, 0.0f, 0.0f},  // u
        {0.0f, 0.0f, 0.0f, 0.0f},    // p: nearest to the query
        {1.0f, 0.0f, 0.0f, 0.0f},    // q
        {50.0f, 0.0f, 0.0f, 0.0f},   // r
        {80.0f, 0.0f, 0.0f, 0.0f},   // x_A
        {-1.0f, 0.0f, 0.0f, 0.0f},   // x_B: would be visible if filtering failed
    };
    const annchor::labeltype labels[6] = {100, 101, 102, 103, 104, 105};
    for (Id id = 0; id <= x_b; ++id) {
        const Id inserted = index.addPoint(vectors[id], labels[id], -1);
        if (inserted != id) {
            std::cerr << "unexpected internal id while building fixture\n";
            return 1;
        }
    }
    index.setEnableSnapshot(true);
    index.setEf(16);

    // Make u the only level-0 entry and remove incidental build edges so the
    // query result can only reach p through M1 replay.
    for (Id id = 0; id <= x_b; ++id) {
        std::unique_lock<std::shared_mutex> lock(index.link_list_locks_[id]);
        publish_level0_locked(index, id, {});
    }
    {
        std::lock_guard<std::mutex> lock(index.commit_entrypoint_mu_);
        index.commit_entrypoint_history_.clear();
        index.commit_entrypoint_history_.push_back({0, u, 0});
        index.commit_entrypoint_level_ = 0;
    }
    {
        std::unique_lock<std::shared_mutex> lock(index.link_list_locks_[u]);
        publish_level0_locked(index, u, {p, q, r});
    }

    std::atomic<bool> b_holds_u{false};
    std::atomic<bool> a_waiting_for_u{false};
    std::atomic<bool> a_holds_u{false};
    std::atomic<bool> release_b{false};
    std::atomic<int> writer_error{0};

    std::thread writer_b([&] {
        std::unique_lock<std::shared_mutex> lock(index.link_list_locks_[u]);
        b_holds_u.store(true, std::memory_order_release);
        while (!release_b.load(std::memory_order_acquire))
            std::this_thread::yield();
        if (read_level0_locked(index, u) != std::vector<Id>({p, q, r})) {
            writer_error.store(1, std::memory_order_release);
            return;
        }
        // Production order: append the repair record before publishing N_B.
        index.undo_log_->recordPrune(u, /*level=*/0, p, b_b);
        index.markNodeModified(u, b_b);
        publish_level0_locked(index, u, {q, r, x_b});
    });

    if (!wait_until(b_holds_u)) {
        release_b.store(true, std::memory_order_release);
        writer_b.join();
        std::cerr << "B did not acquire u's exclusive latch\n";
        return 2;
    }

    std::thread writer_a([&] {
        a_waiting_for_u.store(true, std::memory_order_release);
        std::unique_lock<std::shared_mutex> lock(index.link_list_locks_[u]);
        a_holds_u.store(true, std::memory_order_release);
        if (read_level0_locked(index, u) != std::vector<Id>({q, r, x_b})) {
            writer_error.store(2, std::memory_order_release);
            return;
        }
        // A is logically older, but it must continue from B's published list.
        index.undo_log_->recordPrune(u, /*level=*/0, q, b_a);
        index.markNodeModified(u, b_a);
        publish_level0_locked(index, u, {r, x_b, x_a});
    });

    if (!wait_until(a_waiting_for_u) ||
        a_holds_u.load(std::memory_order_acquire)) {
        release_b.store(true, std::memory_order_release);
        writer_b.join();
        writer_a.join();
        std::cerr << "A was not blocked behind B on u's exclusive latch\n";
        return 3;
    }
    release_b.store(true, std::memory_order_release);
    writer_b.join();
    writer_a.join();
    if (writer_error.load(std::memory_order_acquire) != 0 ||
        !a_holds_u.load(std::memory_order_acquire)) {
        std::cerr << "out-of-order writers did not publish B then A\n";
        return 4;
    }

    const annchor::PruneRecord* records = nullptr;
    const size_t record_count =
        index.undo_log_->getRecoverRecords(u, /*level=*/0, &records);
    if (record_count != 2 || records[0].old_neighbor != p ||
        records[0].pruning_batch != b_b || records[1].old_neighbor != q ||
        records[1].pruning_batch != b_a) {
        std::cerr << "physical B-before-A prune order was not retained\n";
        return 5;
    }

    const auto pin = index.pinCommitView(c_a);
    index.setEnableUndoRecovery(false);
    annchor::QueryReplayStats filtered_replay;
    std::vector<annchor::labeltype> filtered;
    {
        annchor::QueryReplayScope sink(&filtered_replay);
        filtered = drain(index.searchKnnPinned(
            vectors[p], /*k=*/4, /*isIdAllowed=*/nullptr, c_a, pin));
    }
    if (contains(filtered, labels[p]) || contains(filtered, labels[x_b])) {
        std::cerr << "visibility-only search leaked p or future x_B\n";
        return 6;
    }
    if (filtered_replay.scanned_records != 0 ||
        filtered_replay.replayed_edges != 0) {
        std::cerr << "visibility-only search counted a replay\n";
        return 8;
    }

    index.setEnableUndoRecovery(true);
    annchor::QueryReplayStats replay;
    std::vector<annchor::labeltype> repaired;
    {
        annchor::QueryReplayScope sink(&replay);
        repaired = drain(index.searchKnnPinned(
            vectors[p], /*k=*/4, /*isIdAllowed=*/nullptr, c_a, pin));
    }
    if (!contains(repaired, labels[p]) || contains(repaired, labels[q]) ||
        contains(repaired, labels[x_b]) ||
        index.metric_future_skip_queries.load(std::memory_order_acquire) == 0) {
        std::cerr << "c_A search did not filter x_B and replay only B's prune\n";
        return 7;
    }
    // u holds both records; only B's (p, b_B >= c_A) is restorable at c_A.
    if (replay.scanned_records != 2 || replay.replayed_edges != 1 ||
        annchor::g_query_replay_stats_collect != nullptr) {
        std::cerr << "replay sink: scanned=" << replay.scanned_records
                  << " replayed=" << replay.replayed_edges << ", want 2/1\n";
        return 9;
    }

    std::cout << "m1 out-of-order replay test ok"
              << " filtered=" << filtered.size()
              << " repaired=" << repaired.size() << "\n";
    return 0;
}
