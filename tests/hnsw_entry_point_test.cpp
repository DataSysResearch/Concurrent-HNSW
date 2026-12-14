// Readers take the entry point from one atomic word: searches and the
// two-stage landing descent must not wait on the insert mutex `global`.
#include <ANNchor/annchor.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

constexpr size_t kDim = 16;
constexpr size_t kQueries = 20;
constexpr size_t kK = 10;

std::vector<float> random_vectors(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> v(n * kDim);
    for (float& x : v) x = g(rng);
    return v;
}

// Runs fn on another thread while this thread holds mu; false if fn waits on mu.
template <typename Fn>
bool completes_while_held(std::mutex& mu, Fn fn) {
    std::unique_lock<std::mutex> hold(mu);
    auto done = std::async(std::launch::async, fn);
    const bool ok =
        done.wait_for(std::chrono::seconds(60)) == std::future_status::ready;
    hold.unlock();
    done.get();
    return ok;
}

using Graph = annchor::HierarchicalNSW<float>;

std::vector<annchor::labeltype> knn(const Graph& g, const float* q) {
    auto pq = g.searchKnn(q, kK);
    std::vector<annchor::labeltype> out;
    for (; !pq.empty(); pq.pop()) out.push_back(pq.top().second);
    return out;
}

int run_graph_case() {
    constexpr size_t n = 2000;
    const auto data = random_vectors(n, 1);
    const auto queries = random_vectors(kQueries, 2);
    annchor::L2Space space(kDim);
    Graph graph(&space, n, 16, 40, 100, false, 1);
    graph.setEnableSnapshot(false);
    for (size_t i = 0; i < n; ++i) graph.addPoint(data.data() + i * kDim, i);
    if (!graph.testEntryPointPublished()) return 10;

    const bool ok = completes_while_held(graph.testGlobalMutex(), [&] {
        for (size_t q = 0; q < kQueries; ++q) {
            const float* v = queries.data() + q * kDim;
            if (knn(graph, v).size() != kK)
                throw std::runtime_error("short search result");
            if (graph.locateLanding(v) == Graph::kNoLanding)
                throw std::runtime_error("no landing on a built graph");
            annchor::EpsilonSearchStopCondition<float> stop(1e9f, kK, 50);  // radius covers all
            if (graph.searchStopConditionClosest(v, stop).empty())
                throw std::runtime_error("empty stop-condition search");
        }
    });
    if (!ok) return 11;

    // A loaded index publishes its entry point and searches the same graph.
    const std::string path = "hnsw_entry_point_test.bin";
    graph.saveIndex(path);
    Graph loaded(&space, path);
    std::remove(path.c_str());
    if (!loaded.testEntryPointPublished()) return 12;
    for (size_t q = 0; q < kQueries; ++q) {
        const float* v = queries.data() + q * kDim;
        if (knn(loaded, v) != knn(graph, v)) return 13;
    }
    return 0;
}

int run_facade_case(bool snapshot) {
    constexpr size_t n = 2000;
    const auto data = random_vectors(n, 3);
    const auto queries = random_vectors(kQueries, 4);
    std::vector<uint32_t> tags(n);
    for (size_t i = 0; i < n; ++i) tags[i] = static_cast<uint32_t>(i);
    ANNchorConfig cfg;
    cfg.enable_snapshot = snapshot;
    cfg.batch_size = kQueries;
    ANNchor<float> index(n, kDim, 2, 16, 40, METRIC_L2, cfg);
    index.build(data.data(), tags.data(), n);

    std::vector<uint32_t> res(kQueries * kK, UINT32_MAX);
    std::vector<uint32_t*> ptrs(kQueries);
    for (size_t q = 0; q < kQueries; ++q) ptrs[q] = res.data() + q * kK;
    const bool ok = completes_while_held(index.test_global_mutex(), [&] {
        if (index.batch_search(queries.data(), kK, kQueries, ptrs.data()) != 0)
            throw std::runtime_error("batch_search failed");
    });
    if (!ok) return 20;
    for (uint32_t tag : res)
        if (tag >= n) return 21;
    return 0;
}

// Concurrent inserts raise the top layer while readers load the entry point.
int run_concurrent_case() {
    constexpr size_t n = 4000, writers = 4, readers = 2;
    const auto data = random_vectors(n, 5);
    const auto queries = random_vectors(kQueries, 6);
    annchor::L2Space space(kDim);
    Graph graph(&space, n, 16, 40, 100, false, writers);
    graph.setEnableSnapshot(false);
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    for (size_t w = 0; w < writers; ++w)
        threads.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < n;)
                graph.addPoint(data.data() + i * kDim, i);
        });
    for (size_t r = 0; r < readers; ++r)
        threads.emplace_back([&, r] {
            for (size_t it = 0; !stop.load(); ++it) {
                const float* v = queries.data() + (it + r) % kQueries * kDim;
                for (auto label : knn(graph, v))
                    if (label >= n) bad.fetch_add(1);
                const auto landing = graph.locateLanding(v);
                if (landing != Graph::kNoLanding && landing >= n) bad.fetch_add(1);
            }
        });
    for (size_t w = 0; w < writers; ++w) threads[w].join();
    stop.store(true);
    for (size_t t = writers; t < threads.size(); ++t) threads[t].join();
    if (bad.load() != 0) return 30;
    if (!graph.testEntryPointPublished()) return 31;
    return 0;
}

}  // namespace

int main() {
    if (int rc = run_graph_case()) return rc;
    if (int rc = run_facade_case(false)) return rc;
    if (int rc = run_facade_case(true)) return rc + 2;
    if (int rc = run_concurrent_case()) return rc;
    std::cout << "hnsw entry point test ok\n";
    return 0;
}
