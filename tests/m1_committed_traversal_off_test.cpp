// enable_committed_traversal = false (Lock-free + Exact): reads walk the live
// graph, the commit view gates admission, the gap scan supplies uncommitted rows,
// and writers keep no prune log.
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

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

void fill_random(std::vector<float>& data, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : data) v = dist(rng);
}

bool contains(const std::vector<uint32_t>& row, uint32_t tag) {
    return std::find(row.begin(), row.end(), tag) != row.end();
}

template <typename Pred>
bool wait_for(Pred&& pred) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pred() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return pred();
}

ANNchorConfig lockfree_exact_config(size_t batch_size) {
    ANNchorConfig cfg;
    cfg.enable_snapshot = true;
    cfg.enable_committed_traversal = false;
    cfg.enable_fresh_validation = true;
    cfg.enable_region_filter = false;  // Exact gap scan
    cfg.enable_coop = false;
    cfg.batch_size = batch_size;
    cfg.slide_window_cap_batches = 8;
    cfg.arena_threads = 4;
    return cfg;
}

// Deterministic view checks with paused writers and readers.
int run_view_admission_case() {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 128;
    constexpr size_t k = 10;
    std::mt19937 rng(20261214);
    std::vector<float> base(base_n * dim);
    fill_random(base, rng);
    std::vector<uint32_t> base_tags(base_n);
    for (size_t i = 0; i < base_n; ++i) base_tags[i] = static_cast<uint32_t>(i);
    std::vector<float> rows(3 * dim);
    fill_random(rows, rng);
    const uint32_t a = base_n, b = base_n + 1, c = base_n + 2;
    const float* va = rows.data();
    const float* vb = rows.data() + dim;
    const float* vc = rows.data() + 2 * dim;

    ANNchor<float> index(base_n + 8, dim, 1, 16, 200, METRIC_L2,
                         lockfree_exact_config(1));
    if (index.is_committed_traversal_enabled()) {
        std::cerr << "config did not turn committed traversal off\n";
        return 2;
    }
    index.set_query_params(QParams(64));
    index.build(base.data(), base_tags.data(), base_n);

    auto query = [&](const float* q, std::vector<uint32_t>& row, size_t& wm) {
        row.assign(k, kNone);
        uint32_t* out = row.data();
        wm = 0;
        index.batch_search(q, k, 1, &out, &wm);
    };

    // A is linked but uncommitted: only the gap scan may return it.
    index.test_arm_pause_after_add(a);
    std::atomic<int> a_rc{-1};
    std::thread writer_a([&] {
        a_rc.store(index.batch_insert(va, &a, 1), std::memory_order_release);
    });
    if (!wait_for([&] { return index.test_pause_after_add_entered(); })) {
        index.test_release_pause_after_add();
        writer_a.join();
        std::cerr << "writer A did not pause\n";
        return 3;
    }
    int failure = 0;
    std::vector<uint32_t> row;
    size_t wm = 0;
    index.test_reset_fresh_val_exact_scores();
    query(va, row, wm);
    if (wm != base_n || !contains(row, a) ||
        index.test_fresh_val_exact_scores() != 1) {
        std::cerr << "gap row A: wm=" << wm << " found=" << contains(row, a)
                  << " gap_scores=" << index.test_fresh_val_exact_scores()
                  << "\n";
        failure = 4;
    }

    // B registers after a read captured its view and stays uncommitted behind A.
    std::vector<uint32_t> row_b;
    size_t wm_b = 0;
    index.test_arm_pause_after_query_setup();
    std::thread reader_b([&] { query(vb, row_b, wm_b); });
    if (!wait_for([&] { return index.test_pause_after_query_setup_entered(); })) {
        index.test_release_pause_after_query_setup();
        index.test_release_pause_after_add();
        reader_b.join();
        writer_a.join();
        std::cerr << "reader B did not pause\n";
        return 5;
    }
    const int b_rc = index.batch_insert(vb, &b, 1);
    const size_t wm_after_b = index.test_commit_view_limit();
    index.test_release_pause_after_query_setup();
    reader_b.join();
    if (b_rc != 0 || wm_after_b != base_n) {
        std::cerr << "B insert rc=" << b_rc << " wm=" << wm_after_b << "\n";
        failure = failure ? failure : 6;
    } else if (wm_b != base_n || contains(row_b, b)) {
        std::cerr << "read returned B, registered after its view: wm="
                  << wm_b << "\n";
        failure = failure ? failure : 7;
    }

    index.test_release_pause_after_add();
    writer_a.join();
    if (a_rc.load(std::memory_order_acquire) != 0 ||
        index.test_commit_view_limit() != base_n + 2) {
        std::cerr << "A/B did not commit\n";
        return 8;
    }
    if (failure) return failure;

    // C registers and commits while a read is paused after its capture.
    std::vector<uint32_t> row_c;
    size_t wm_c = 0;
    index.test_arm_pause_after_query_setup();
    std::thread reader_c([&] { query(vc, row_c, wm_c); });
    if (!wait_for([&] { return index.test_pause_after_query_setup_entered(); })) {
        index.test_release_pause_after_query_setup();
        reader_c.join();
        std::cerr << "reader C did not pause\n";
        return 9;
    }
    const int c_rc = index.batch_insert(vc, &c, 1);
    index.test_release_pause_after_query_setup();
    reader_c.join();
    if (c_rc != 0 || index.test_commit_view_limit() != base_n + 3) {
        std::cerr << "C did not commit\n";
        return 10;
    }
    if (wm_c != base_n + 2 || contains(row_c, c)) {
        std::cerr << "read returned C, committed after its view: wm=" << wm_c
                  << "\n";
        return 11;
    }

    // Committed now: later reads find the twins through the graph walk.
    index.test_reset_fresh_val_exact_scores();
    query(vb, row, wm);
    if (wm != base_n + 3 || !contains(row, b)) return 12;
    query(vc, row, wm);
    if (!contains(row, c) || index.test_fresh_val_exact_scores() != 0) return 13;

    if (index.undo_log_records() != 0 || index.undo_log_bytes() != 0) {
        std::cerr << "committed traversal off still built a prune log\n";
        return 14;
    }
    return 0;
}

struct StreamResult {
    size_t prune_records{0};
    size_t prune_bytes{0};
    size_t reads{0};
    size_t gap_hits{0};
    int rc{0};
};

// One sequential writer, so the only possible gap at a view w is [w, w + batch).
StreamResult run_stream(bool committed_traversal, size_t readers) {
    constexpr size_t dim = 16;
    constexpr size_t base_n = 2000;
    constexpr size_t batch = 64;
    constexpr size_t batches = 40;
    constexpr size_t total = batch * batches;
    constexpr size_t k = 10;
    constexpr size_t qn = 4;
    StreamResult res;

    std::mt19937 rng(7);
    std::vector<float> base(base_n * dim), fresh(total * dim);
    fill_random(base, rng);
    fill_random(fresh, rng);
    std::vector<uint32_t> base_tags(base_n), fresh_tags(total);
    for (size_t i = 0; i < base_n; ++i) base_tags[i] = static_cast<uint32_t>(i);
    for (size_t i = 0; i < total; ++i)
        fresh_tags[i] = static_cast<uint32_t>(base_n + i);

    ANNchorConfig cfg = lockfree_exact_config(batch);
    cfg.enable_committed_traversal = committed_traversal;
    ANNchor<float> index(base_n + total + 8, dim, 1, 8, 64, METRIC_L2, cfg);
    index.set_query_params(QParams(32));
    index.build(base.data(), base_tags.data(), base_n);

    std::atomic<size_t> next_batch{0};
    std::atomic<bool> done{false};
    std::atomic<size_t> violations{0}, duplicates{0}, reads{0}, gap_hits{0};
    std::vector<std::thread> rs;
    for (size_t r = 0; r < readers; ++r) {
        rs.emplace_back([&, r] {
            std::mt19937 qrng(100 + static_cast<unsigned>(r));
            std::vector<float> q(qn * dim);
            std::vector<uint32_t> out(qn * k);
            std::vector<uint32_t*> ptrs(qn);
            while (!done.load(std::memory_order_acquire)) {
                // Twins of the batch in flight and the next one.
                const size_t nb = next_batch.load(std::memory_order_acquire);
                for (size_t i = 0; i < qn; ++i) {
                    const size_t lo = std::min(nb, batches - 1) * batch;
                    const size_t hi = std::min(total, lo + 2 * batch);
                    const size_t src = lo + qrng() % (hi - lo);
                    std::copy(fresh.begin() + src * dim,
                              fresh.begin() + (src + 1) * dim,
                              q.begin() + i * dim);
                    ptrs[i] = out.data() + i * k;
                }
                std::fill(out.begin(), out.end(), kNone);
                size_t wm = 0;
                index.batch_search(q.data(), k, qn, ptrs.data(), &wm);
                for (size_t i = 0; i < qn; ++i) {
                    for (size_t j = 0; j < k; ++j) {
                        const uint32_t t = out[i * k + j];
                        if (t == kNone) continue;
                        if (t >= wm + batch) violations.fetch_add(1);
                        if (t >= wm) gap_hits.fetch_add(1);
                        for (size_t p = 0; p < j; ++p)
                            if (out[i * k + p] == t) duplicates.fetch_add(1);
                    }
                }
                reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (size_t bi = 0; bi < batches; ++bi) {
        next_batch.store(bi, std::memory_order_release);
        if (index.batch_insert(fresh.data() + bi * batch * dim,
                               fresh_tags.data() + bi * batch, batch) != 0) {
            res.rc = 20;
            break;
        }
    }
    done.store(true, std::memory_order_release);
    for (auto& t : rs) t.join();

    res.prune_records = index.undo_log_records();
    res.prune_bytes = index.undo_log_bytes();
    res.reads = reads.load();
    res.gap_hits = gap_hits.load();
    if (res.rc) return res;
    if (index.test_commit_view_limit() != base_n + total) res.rc = 21;
    else if (violations.load() != 0) {
        std::cerr << violations.load() << " results outside their read view\n";
        res.rc = 22;
    } else if (duplicates.load() != 0) {
        std::cerr << duplicates.load() << " duplicate result tags\n";
        res.rc = 23;
    }
    return res;
}

int run_stream_case() {
    const StreamResult off = run_stream(/*committed_traversal=*/false, 2);
    if (off.rc) return off.rc;
    if (off.reads == 0) return 24;
    if (off.prune_records != 0 || off.prune_bytes != 0) {
        std::cerr << "off: prune log records=" << off.prune_records
                  << " bytes=" << off.prune_bytes << "\n";
        return 25;
    }
    // Same writes with committed traversal on do prune, so the zero above is real.
    const StreamResult on = run_stream(/*committed_traversal=*/true, 0);
    if (on.rc) return on.rc;
    if (on.prune_records == 0 || on.prune_bytes == 0) {
        std::cerr << "on: workload logged no prunes\n";
        return 26;
    }
    std::cout << "stream reads=" << off.reads << " gap_hits=" << off.gap_hits
              << " prune_records_on=" << on.prune_records << "\n";
    return 0;
}

// Off -> on at runtime builds the prune log; on -> off stops recording.
int run_toggle_case() {
    constexpr size_t dim = 8;
    constexpr size_t n = 256;
    ANNchorConfig cfg = lockfree_exact_config(1);
    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);
    if (index.undo_log_bytes() != 0) return 30;
    index.set_enable_committed_traversal(true);
    if (!index.is_committed_traversal_enabled() || index.undo_log_bytes() == 0)
        return 31;

    std::mt19937 rng(11);
    std::vector<float> data(n * dim);
    fill_random(data, rng);
    std::vector<uint32_t> tags(n);
    for (size_t i = 0; i < n; ++i) tags[i] = static_cast<uint32_t>(i);
    ANNchorConfig on_cfg = lockfree_exact_config(1);
    on_cfg.enable_committed_traversal = true;
    ANNchor<float> control(n, dim, 1, 4, 20, METRIC_L2, on_cfg);
    control.build(data.data(), tags.data(), n);
    ANNchor<float> toggled(n, dim, 1, 4, 20, METRIC_L2, on_cfg);
    toggled.set_enable_committed_traversal(false);
    toggled.build(data.data(), tags.data(), n);
    if (control.undo_log_records() == 0 || toggled.undo_log_records() != 0) {
        std::cerr << "prune records on=" << control.undo_log_records()
                  << " toggled off=" << toggled.undo_log_records() << "\n";
        return 33;
    }

    ANNchorConfig snap_off = lockfree_exact_config(1);
    snap_off.enable_snapshot = false;
    snap_off.enable_fresh_validation = false;
    snap_off.enable_committed_traversal = true;
    ANNchor<float> plain(64, dim, 1, 4, 20, METRIC_L2, snap_off);
    if (plain.undo_log_bytes() != 0) return 32;  // snapshot off builds nothing
    return 0;
}

}  // namespace

int main() {
    if (int rc = run_view_admission_case()) return rc;
    if (int rc = run_toggle_case()) return rc;
    if (int rc = run_stream_case()) return rc;
    std::cout << "m1 committed traversal off test ok\n";
    return 0;
}
