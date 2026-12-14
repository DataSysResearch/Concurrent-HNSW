#include <ANNchor/annchor.hpp>

#include <atomic>
#include <cstdint>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace {

using annchor::SnapshotTracker;

bool fail(const char* what) {
    std::cerr << "FAIL: " << what << "\n";
    return false;
}

// Far more pins than one chunk: registration never fails and the minimum
// tracks the oldest held pin; freed slots are reused before the table grows.
bool many_pins() {
    SnapshotTracker t;
    std::vector<SnapshotTracker::Guard> pins;
    for (long ts = 1000; ts < 3000; ++ts) pins.emplace_back(&t, ts);
    if (t.min_active_snapshot() != 1000) return fail("min over 2000 pins");
    if (t.capacity() < 2000) return fail("capacity below held pins");
    pins.erase(pins.begin(), pins.begin() + 500);  // releases 1000..1499
    if (t.min_active_snapshot() != 1500) return fail("min after partial release");
    pins.clear();
    if (t.min_active_snapshot() != SnapshotTracker::INACTIVE)
        return fail("pins left after release");
    const size_t cap = t.capacity();
    for (int i = 0; i < 2000; ++i) pins.emplace_back(&t, 7);
    if (t.capacity() != cap) return fail("table grew instead of reusing slots");
    return true;
}

// Concurrent growth never hides a pin held throughout.
bool concurrent_growth() {
    SnapshotTracker t;
    SnapshotTracker::Guard oldest(&t, 1);
    std::atomic<bool> stop{false}, hidden{false};
    std::thread scanner([&] {
        while (!stop.load(std::memory_order_acquire))
            if (t.min_active_snapshot() != 1) hidden.store(true);
    });
    std::vector<std::thread> workers;
    for (int w = 0; w < 8; ++w) {
        workers.emplace_back([&t, w] {
            std::mt19937 rng(static_cast<uint32_t>(w));
            std::vector<SnapshotTracker::Guard> held;
            for (int i = 0; i < 20000; ++i) {
                if (held.size() < 300 && (rng() & 1))
                    held.emplace_back(&t, 2 + static_cast<long>(rng() % 1000));
                else if (!held.empty())
                    held.pop_back();
            }
        });
    }
    for (auto& w : workers) w.join();
    stop.store(true, std::memory_order_release);
    scanner.join();
    if (hidden.load()) return fail("scan missed a held pin during growth");
    if (t.capacity() <= SnapshotTracker::kChunkSlots)
        return fail("test never grew the table");
    oldest.release();
    if (t.min_active_snapshot() != SnapshotTracker::INACTIVE)
        return fail("pins left after concurrent run");
    return true;
}

}  // namespace

int main() {
    if (!many_pins() || !concurrent_growth()) return 1;
    std::cout << "PASS m1_pin_table_test\n";
    return 0;
}
