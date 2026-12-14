#include <ANNchor/annchor.hpp>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

float l2(const float* a, const float* b, size_t dim) {
    float sum = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        const float diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

std::vector<uint32_t> top_tags(std::vector<std::pair<float, uint32_t>> rows,
                               size_t k) {
    std::sort(rows.begin(), rows.end());
    if (rows.size() > k) rows.resize(k);
    std::vector<uint32_t> out;
    out.reserve(rows.size());
    for (const auto& row : rows) out.push_back(row.second);
    return out;
}

bool equal_tags(const std::vector<uint32_t>& actual,
                const std::vector<uint32_t>& expected) {
    if (actual.size() != expected.size()) return false;
    for (size_t i = 0; i < actual.size(); ++i)
        if (actual[i] != expected[i]) return false;
    return true;
}

bool nearly_equal(double a, double b) {
    const double diff = a > b ? a - b : b - a;
    return diff < 1e-12;
}

std::vector<uint32_t> postings_for(const ANNchor<float>::TestFreshRegionCtx& rg,
                                   uint32_t region) {
    const auto it = std::lower_bound(rg.region_csr_regions.begin(),
                                     rg.region_csr_regions.end(), region);
    if (it == rg.region_csr_regions.end() || *it != region) return {};
    const size_t slot = static_cast<size_t>(it - rg.region_csr_regions.begin());
    return std::vector<uint32_t>(
        rg.region_csr_idx.begin() + rg.region_csr_off[slot],
        rg.region_csr_idx.begin() + rg.region_csr_off[slot + 1]);
}

ANNchorConfig small_cfg() {
    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_coop = false;
    return cfg;
}

int run_cut_default_case() {
    constexpr size_t dim = 4;

    ANNchor<float> frozen(64, dim, 1, 4, 20, METRIC_L2, small_cfg());
    if (!nearly_equal(frozen.test_fn_budget(), 0.0)) {
        std::cerr << "default FN budget should be disabled, got "
                  << frozen.test_fn_budget() << "\n";
        return 12;
    }
    if (!nearly_equal(frozen.test_cut_fraction(), 0.5)) {
        std::cerr << "default cut should stay frozen at 0.5, got "
                  << frozen.test_cut_fraction() << "\n";
        return 10;
    }

    ANNchorConfig audited_cfg = small_cfg();
    audited_cfg.fn_budget_frac = 0.08;
    ANNchor<float> audited(64, dim, 1, 4, 20, METRIC_L2, audited_cfg);
    if (!nearly_equal(audited.test_fn_budget(), 0.08)) {
        std::cerr << "audited FN budget should be 0.08, got "
                  << audited.test_fn_budget() << "\n";
        return 13;
    }
    if (!nearly_equal(audited.test_cut_fraction(), 1.0)) {
        std::cerr << "audited cut should start at 1.0, got "
                  << audited.test_cut_fraction() << "\n";
        return 11;
    }

    // The setter replaces the old percent env override (12.5 => 0.125).
    frozen.set_fn_budget_frac(0.125);
    if (!nearly_equal(frozen.test_fn_budget(), 0.125) ||
        !nearly_equal(frozen.test_cut_fraction(), 1.0)) {
        std::cerr << "set_fn_budget_frac(0.125) should enable the audited cut, got "
                  << frozen.test_fn_budget() << "/"
                  << frozen.test_cut_fraction() << "\n";
        return 14;
    }
    audited.set_fn_budget_frac(0.0);
    if (!nearly_equal(audited.test_fn_budget(), 0.0) ||
        !nearly_equal(audited.test_cut_fraction(), 0.5)) {
        std::cerr << "set_fn_budget_frac(0) should restore the fixed cut, got "
                  << audited.test_fn_budget() << "/"
                  << audited.test_cut_fraction() << "\n";
        return 15;
    }

    // phi is the fixed cut while the FN budget is off.
    ANNchorConfig phi_cfg = small_cfg();
    phi_cfg.provisional_neighbor_frac = 0.25;
    ANNchor<float> phi(64, dim, 1, 4, 20, METRIC_L2, phi_cfg);
    if (!nearly_equal(phi.test_cut_fraction(), 0.25)) {
        std::cerr << "configured phi 0.25 not used as the cut, got "
                  << phi.test_cut_fraction() << "\n";
        return 16;
    }
    phi.set_provisional_neighbor_frac(1.0);
    if (!nearly_equal(phi.test_cut_fraction(), 1.0)) {
        std::cerr << "set_provisional_neighbor_frac(1.0) not used, got "
                  << phi.test_cut_fraction() << "\n";
        return 17;
    }
    for (const double bad : {0.0, -0.5, 1.5}) {
        ANNchorConfig bad_cfg = small_cfg();
        bad_cfg.provisional_neighbor_frac = bad;
        bool threw = false;
        try {
            ANNchor<float> rejected(64, dim, 1, 4, 20, METRIC_L2, bad_cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        bool setter_threw = false;
        try {
            phi.set_provisional_neighbor_frac(bad);
        } catch (const std::invalid_argument&) {
            setter_threw = true;
        }
        if (!threw || !setter_threw) {
            std::cerr << "phi " << bad << " was not rejected\n";
            return 18;
        }
    }
    if (!nearly_equal(phi.test_cut_fraction(), 1.0)) {
        std::cerr << "rejected phi changed the cut\n";
        return 19;
    }
    return 0;
}

int run_filter_gate_config_case() {
    constexpr size_t dim = 4;

    ANNchor<float> default_index(64, dim, 1, 4, 20, METRIC_L2, small_cfg());
    if (default_index.test_region_filter_gate() != 2000) {
        std::cerr << "default filter gate should be 2000, got "
                  << default_index.test_region_filter_gate() << "\n";
        return 21;
    }

    ANNchorConfig cfg_override = small_cfg();
    cfg_override.region_filter_min_backlog = 3333;
    ANNchor<float> cfg_index(64, dim, 1, 4, 20, METRIC_L2, cfg_override);
    if (cfg_index.test_region_filter_gate() != 3333) {
        std::cerr << "cfg filter gate should be 3333, got "
                  << cfg_index.test_region_filter_gate() << "\n";
        return 22;
    }

    // The setter replaces the old ANNCHOR_MIN_BACKLOG override, per index.
    cfg_index.set_region_filter_min_backlog(1234);
    if (cfg_index.test_region_filter_gate() != 1234 ||
        default_index.test_region_filter_gate() != 2000) {
        std::cerr << "set_region_filter_min_backlog should be index-local\n";
        return 23;
    }
    cfg_index.set_region_filter_min_backlog(0);
    if (cfg_index.test_region_filter_gate() != 0) {
        std::cerr << "filter gate 0 should be accepted\n";
        return 24;
    }
    return 0;
}

int run_brute_exact_merge_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 4;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<std::pair<float, uint32_t>> committed = {
        {25.0f, 10}, {64.0f, 11}, {100.0f, 12}, {121.0f, 13}};

    ANNchor<float>::TestMergeHeap top;
    for (const auto& row : committed) top.emplace(row.first, row.second);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f,  0.0f, 15.0f, 0.0f,
        0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f,  0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22, 23, 24};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride =
        0;  // ineligible for filter; all fresh rows are exact-scored.
    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    bool was_brute = false;

    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), nullptr, nullptr, &was_brute);

    std::vector<std::pair<float, uint32_t>> expected_rows = committed;
    for (size_t i = 0; i < fresh_tags.size(); ++i) {
        expected_rows.emplace_back(l2(query, fresh_src[i], dim), fresh_tags[i]);
    }
    const auto expected = top_tags(expected_rows, k);

    if (!was_brute) {
        std::cerr << "expected brute arm\n";
        return 2;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "exact merge mismatch\n";
        return 3;
    }
    return 0;
}

int run_sparse_csr_builder_case() {
    constexpr size_t dim = 4;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    std::vector<float> base = {
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> tags = {10, 11, 12};
    for (size_t i = 0; i < tags.size(); ++i)
        index.insert(base.data() + i * dim, tags[i]);

    index.test_set_node_region(0, {5, 2, 5});
    index.test_set_node_region(1, {2});
    index.test_set_node_region(2, {});
    index.test_set_region_count_bound(6);

    const std::vector<uint32_t> inflight_tags = {10, 11, 12, 99};
    auto rg = index.test_resolve_query_regions(inflight_tags.data(),
                                               inflight_tags.size());

    if (rg.resolved != 2 || rg.provisional != 0) {
        std::cerr << "sparse CSR resolved/provisional mismatch: " << rg.resolved
                  << "/" << rg.provisional << "\n";
        return 20;
    }
    const std::vector<uint32_t> expected_regions = {2, 5};
    if (!equal_tags(rg.region_csr_regions, expected_regions)) {
        std::cerr << "sparse CSR active regions mismatch\n";
        return 21;
    }
    if (!equal_tags(rg.missing_idx, {2, 3})) {
        std::cerr << "sparse CSR missing rows mismatch\n";
        return 22;
    }
    if (!equal_tags(postings_for(rg, 2), {0, 1}) ||
        !equal_tags(postings_for(rg, 5), {0}) || !postings_for(rg, 7).empty()) {
        std::cerr << "sparse CSR postings mismatch\n";
        return 23;
    }
    return 0;
}

int run_sparse_csr_sorted_builder_case() {
    constexpr size_t dim = 4;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    std::vector<float> base = {
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
        2.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> tags = {30, 31, 32, 33};
    for (size_t i = 0; i < tags.size(); ++i)
        index.insert(base.data() + i * dim, tags[i]);

    index.test_set_node_region(0, {1});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {3});
    index.test_set_node_region(3, {3});
    index.test_set_region_count_bound(4);
    index.test_reset_fresh_val_sorted_csr_fast_path_hits();

    const std::vector<uint32_t> inflight_tags = {30, 31, 32, 33};
    auto rg = index.test_resolve_query_regions(inflight_tags.data(),
                                               inflight_tags.size());

    const std::vector<uint32_t> expected_regions = {1, 3};
    if (!equal_tags(rg.region_csr_regions, expected_regions)) {
        std::cerr << "sorted sparse CSR active regions mismatch\n";
        return 31;
    }
    if (!rg.missing_idx.empty()) {
        std::cerr << "sorted sparse CSR missing rows mismatch\n";
        return 32;
    }
    if (!equal_tags(postings_for(rg, 1), {0, 1}) ||
        !equal_tags(postings_for(rg, 3), {2, 3})) {
        std::cerr << "sorted sparse CSR postings mismatch\n";
        return 33;
    }
    if (index.test_fresh_val_sorted_csr_fast_path_hits() != 1) {
        std::cerr << "sorted sparse CSR fast path was not covered\n";
        return 34;
    }
    return 0;
}

int run_brute_run_vector_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 4;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = false;
    cfg.enable_coop = false;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<std::pair<float, uint32_t>> committed = {
        {25.0f, 10}, {64.0f, 11}, {100.0f, 12}, {121.0f, 13}};

    ANNchor<float>::TestMergeHeap top;
    for (const auto& row : committed) top.emplace(row.first, row.second);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f,  0.0f, 15.0f, 0.0f,
        0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f,  0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22, 23, 24};
    std::vector<ANNchor<float>::TestInflightRun> runs = {
        {0, 3, fresh.data()},
        {3, 2, fresh.data() + 3 * dim},
    };

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride =
        0;  // ineligible for filter; all fresh rows are exact-scored.
    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    bool was_brute = false;

    index.test_fresh_validation(
        query, top, rg, fresh_tags.data(), fresh_tags.size(), nullptr, k,
        out.data(), nullptr, nullptr, &was_brute, runs.data(), runs.size());

    std::vector<std::pair<float, uint32_t>> expected_rows = committed;
    for (size_t i = 0; i < fresh_tags.size(); ++i) {
        expected_rows.emplace_back(l2(query, fresh.data() + i * dim, dim),
                                   fresh_tags[i]);
    }
    const auto expected = top_tags(expected_rows, k);

    if (!was_brute) {
        std::cerr << "expected run-backed brute arm\n";
        return 12;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "run-backed brute exact merge mismatch\n";
        return 13;
    }
    return 0;
}

int run_filter_run_vector_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);
    index.test_reset_fresh_val_empty_csr_open_skip_hits();
    index.test_reset_fresh_val_open_region_marks();
    index.test_reset_fresh_val_open_scratch_init_hits();

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        8.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
        7.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22, 23};
    std::vector<ANNchor<float>::TestInflightRun> runs = {
        {0, 2, fresh.data()},
        {2, 2, fresh.data() + 2 * dim},
    };

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 2;  // clears the region-filter gate.
    rg.provisional = 0;
    rg.region_id_limit = 1;
    rg.region_csr_regions.clear();
    rg.region_csr_off = {0};  // no open postings in this unit hook.
    rg.region_csr_idx.clear();
    rg.missing_idx = {1,
                      3};  // MISSING is always exact-scored on the filter arm.

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    bool was_brute = true;

    index.test_fresh_validation(
        query, top, rg, fresh_tags.data(), fresh_tags.size(), nullptr, k,
        out.data(), nullptr, &admitted, &was_brute, runs.data(), runs.size());

    const std::vector<uint32_t> expected = {21, 23, 10};
    if (!was_brute) {
        std::cerr << "empty region rows must exact-fallback\n";
        return 14;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "run-backed filter MISSING exact merge mismatch\n";
        return 15;
    }
    if (!admitted.empty()) {
        std::cerr << "exact fallback must not report filter admissions\n";
        return 16;
    }
    if (index.test_fresh_val_empty_csr_open_skip_hits() != 1) {
        std::cerr << "empty-CSR filter should skip open-set construction\n";
        return 44;
    }
    if (index.test_fresh_val_open_region_marks() != 0) {
        std::cerr << "empty-CSR filter should not look up open-set regions\n";
        return 45;
    }
    if (index.test_fresh_val_open_scratch_init_hits() != 0) {
        std::cerr
            << "empty-CSR filter should not initialize open-set scratch\n";
        return 46;
    }
    return 0;
}

int run_filter_duplicate_open_region_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 2;
    rg.provisional = 0;
    rg.region_id_limit = 1;
    rg.region_csr_regions = {0};
    rg.region_csr_off = {0, 2};
    rg.region_csr_idx = {0, 1};

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    std::vector<uint32_t> duplicate_path = {0, 1, 2};
    bool was_brute = true;

    index.test_reset_fresh_val_open_scratch_init_hits();
    index.test_reset_fresh_val_open_region_marks();
    index.test_reset_fresh_val_tiny_missing_direct_hits();
    index.test_set_node_region(0, {0});
    index.test_set_node_region(1, {0});
    index.test_set_node_region(2, {0});
    index.test_fresh_validation(
        query, top, rg, fresh_tags.data(), fresh_tags.size(), fresh_src.data(),
        k, out.data(), &duplicate_path, &admitted, &was_brute);

    const std::vector<uint32_t> expected = {20, 21, 10};
    const std::vector<uint32_t> expected_admitted = {20, 21};
    if (was_brute) {
        std::cerr << "expected duplicate-open filter arm\n";
        return 17;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "duplicate-open filter exact merge mismatch\n";
        return 18;
    }
    if (!equal_tags(admitted, expected_admitted)) {
        std::cerr << "duplicate-open admitted should be deduplicated\n";
        return 19;
    }
    if (index.test_fresh_val_open_region_marks() != 1) {
        std::cerr << "duplicate-open region should be marked once, got "
                  << index.test_fresh_val_open_region_marks() << "\n";
        return 30;
    }
    if (index.test_fresh_val_open_scratch_init_hits() != 1) {
        std::cerr << "non-empty CSR filter should initialize open-set scratch "
                     "once, got "
                  << index.test_fresh_val_open_scratch_init_hits() << "\n";
        return 31;
    }
    if (index.test_fresh_val_tiny_missing_direct_hits() != 0) {
        std::cerr << "empty MISSING should not exercise tiny MISSING direct path\n";
        return 59;
    }
    return 0;
}

int run_filter_no_open_source_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);
    index.test_reset_fresh_val_open_scratch_init_hits();
    index.test_reset_fresh_val_tiny_missing_direct_hits();

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 2;
    rg.provisional = 0;
    rg.region_id_limit = 1;
    rg.region_csr_regions = {0};
    rg.region_csr_off = {0, 2};
    rg.region_csr_idx = {0, 1};
    rg.missing_idx = {0};  // no opened regions: only MISSING is scored.

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    bool was_brute = true;

    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), nullptr, &admitted, &was_brute);

    const std::vector<uint32_t> expected = {20, 10, 11};
    if (!was_brute) {
        std::cerr << "missing result evidence must exact-fallback\n";
        return 47;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "no-open-source filter exact merge mismatch\n";
        return 48;
    }
    if (!admitted.empty()) {
        std::cerr << "no-open-source exact fallback reported admissions\n";
        return 49;
    }
    if (index.test_fresh_val_open_scratch_init_hits() != 0) {
        std::cerr
            << "no-open-source filter should not initialize open-set scratch\n";
        return 50;
    }
    if (index.test_fresh_val_tiny_missing_direct_hits() != 0) {
        std::cerr << "exact fallback unexpectedly used MISSING-only path\n";
        return 58;
    }
    return 0;
}

int run_filter_repeated_open_region_cache_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 2;
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0, 1};
    rg.region_csr_off = {0, 1, 2};
    rg.region_csr_idx = {0, 1};

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    std::vector<uint32_t> repeated_path = {0, 1, 2};
    bool was_brute = true;

    index.test_reset_fresh_val_open_region_marks();
    index.test_set_node_region(0, {0});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {0, 1});
    index.test_fresh_validation(
        query, top, rg, fresh_tags.data(), fresh_tags.size(), fresh_src.data(),
        k, out.data(), &repeated_path, &admitted, &was_brute);

    const std::vector<uint32_t> expected = {20, 21, 10};
    const std::vector<uint32_t> expected_admitted = {20, 21};
    if (was_brute) {
        std::cerr << "expected repeated-open filter arm\n";
        return 35;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "repeated-open filter exact merge mismatch\n";
        return 36;
    }
    if (!equal_tags(admitted, expected_admitted)) {
        std::cerr << "repeated-open admitted should be deduplicated\n";
        return 37;
    }
    if (index.test_fresh_val_open_region_marks() != 2) {
        std::cerr
            << "repeated-open should mark each region once, got "
            << index.test_fresh_val_open_region_marks() << "\n";
        return 38;
    }
    return 0;
}

int run_filter_multi_open_dedup_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 2;
    rg.resolved = 2;
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0, 1};
    rg.region_csr_off = {0, 2, 3};
    rg.region_csr_idx = {
        0, 1,  // region 0
        0,     // region 1 also contains index 0; score it once.
    };

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    std::vector<uint32_t> path = {0, 1, 2};
    bool was_brute = true;

    index.test_set_node_region(0, {0});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {0});
    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), &path, &admitted, &was_brute);

    const std::vector<uint32_t> expected = {20, 21, 10};
    const std::vector<uint32_t> expected_admitted = {20, 21};
    if (was_brute) {
        std::cerr << "expected multi-open filter arm\n";
        return 24;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "multi-open filter exact merge mismatch\n";
        return 25;
    }
    if (!equal_tags(admitted, expected_admitted)) {
        std::cerr
            << "multi-open admitted should deduplicate multi-membership hits\n";
        return 26;
    }
    return 0;
}

int run_filter_small_disordered_survivor_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);
    index.test_reset_fresh_val_direct_survivor_hits();

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 2;
    rg.resolved = 2;
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0, 1};
    rg.region_csr_off = {0, 1, 3};
    rg.region_csr_idx = {
        1,  // region 0 appends the later point first
        0,  // region 1 makes the survivor list disordered but still tiny
        1,  // duplicate membership deduped without the large stamp table
    };

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> path = {0, 1, 2};
    bool was_brute = true;

    index.test_set_node_region(0, {0});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {0});
    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), &path, nullptr, &was_brute);

    const std::vector<uint32_t> expected = {20, 21, 10};
    if (was_brute) {
        std::cerr << "expected small-disordered survivor filter arm\n";
        return 27;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "small-disordered survivor direct-score mismatch\n";
        return 28;
    }
    if (index.test_fresh_val_direct_survivor_hits() != 1) {
        std::cerr
            << "small-disordered survivor direct path was not exercised\n";
        return 29;
    }
    return 0;
}

int run_filter_small_sorted_survivor_direct_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);
    index.test_reset_fresh_val_direct_survivor_hits();

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 9.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 2;
    rg.resolved = 2;
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0, 1};
    rg.region_csr_off = {0, 1, 2};
    rg.region_csr_idx = {
        0,  // survivor list is already in forward order
        1,
    };

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> path = {0, 1, 2};
    bool was_brute = true;

    index.test_set_node_region(0, {0});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {0});
    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), &path, nullptr, &was_brute);

    const std::vector<uint32_t> expected = {20, 21, 10};
    if (was_brute) {
        std::cerr << "expected small-sorted survivor filter arm\n";
        return 51;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "small-sorted survivor direct-score mismatch\n";
        return 52;
    }
    if (index.test_fresh_val_direct_survivor_hits() != 1) {
        std::cerr << "small-sorted survivor direct path was not exercised\n";
        return 53;
    }
    return 0;
}

int run_row_worst_audit_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;
    cfg.fn_budget_frac = 0.08;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);
    index.test_reset_audit();

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f,  // dropped: beats delivered row worst
        8.0f, 0.0f, 0.0f, 0.0f,  // not dropped: worse than row worst
        7.0f, 0.0f, 0.0f, 0.0f,  // exact tie with row worst, not charged
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 1;  // clears the region-filter gate.
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0};
    rg.region_csr_off = {0, 1};
    rg.region_csr_idx = {1};  // valid active rows, but result region 1 misses them.

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> result_ids = {0, 1, 2};
    bool was_brute = true;

    index.test_set_node_region(0, {1});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {1});
    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), &result_ids, nullptr, &was_brute);

    const std::vector<uint32_t> expected = {10, 11, 12};
    if (was_brute) {
        std::cerr << "expected filter arm\n";
        return 4;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "filter row mismatch\n";
        return 5;
    }
    if (index.test_audit_fresh() != 1 || index.test_audit_dropped() != 1) {
        std::cerr << "row-worst audit mismatch fresh="
                  << index.test_audit_fresh()
                  << " dropped=" << index.test_audit_dropped() << "\n";
        return 6;
    }
    return 0;
}

int run_empty_candidate_filter_case() {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;

    ANNchor<float> index(64, dim, 1, 4, 20, METRIC_L2, cfg);

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);

    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 1;  // clears the region-filter gate.
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0};
    rg.region_csr_off = {0, 1};
    rg.region_csr_idx = {0};  // result region 1 yields zero candidates.

    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    std::vector<uint32_t> result_ids = {0, 1, 2};
    bool was_brute = true;

    index.test_set_node_region(0, {1});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {1});
    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), &result_ids, &admitted,
                                &was_brute);

    const std::vector<uint32_t> expected = {10, 11, 12};
    if (was_brute) {
        std::cerr << "empty candidate set should remain on the filter arm\n";
        return 7;
    }
    if (!admitted.empty()) {
        std::cerr << "empty candidate set should not admit fresh points\n";
        return 8;
    }
    if (!equal_tags(out, expected)) {
        std::cerr << "empty candidate filter merge mismatch\n";
        return 9;
    }
    return 0;
}

int run_expanded_evidence_case() {
    constexpr size_t dim = 4;
    constexpr size_t graph_n = 128;
    constexpr size_t fresh_n = 5;
    constexpr size_t k = 5;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_region_filter = true;
    cfg.enable_coop = false;
    cfg.region_filter_min_backlog = 1;
    ANNchor<float> index(256, dim, 1, 16, 200, METRIC_L2, cfg);
    index.set_query_params(QParams(64));

    std::vector<float> committed(graph_n * dim, 0.0f);
    std::vector<uint32_t> committed_tags(graph_n);
    for (size_t i = 0; i < graph_n; ++i) {
        committed_tags[i] = static_cast<uint32_t>(i);
        committed[i * dim] = static_cast<float>(i);
        committed[i * dim + 1] = static_cast<float>((i * 7) % 11);
    }
    index.build(committed.data(), committed_tags.data(), graph_n);

    uint32_t result_id = UINT32_MAX;
    uint32_t continuation = UINT32_MAX;
    uint32_t hop2_only = UINT32_MAX;
    for (uint32_t r = 0; r < graph_n && result_id == UINT32_MAX; ++r) {
        const auto r_neighbors = index.test_level0_neighbors(r);
        for (uint32_t c : r_neighbors) {
            const auto c_neighbors = index.test_level0_neighbors(c);
            for (uint32_t d : c_neighbors) {
                if (d == r ||
                    std::find(r_neighbors.begin(), r_neighbors.end(), d) !=
                        r_neighbors.end())
                    continue;
                result_id = r;
                continuation = c;
                hop2_only = d;
                break;
            }
            if (result_id != UINT32_MAX) break;
        }
    }
    if (result_id == UINT32_MAX) {
        std::cerr << "conditional-hop fixture lacks a hop2-only node\n";
        return 47;
    }

    for (uint32_t id = 0; id < graph_n; ++id)
        index.test_set_node_region(id, {0});
    index.test_set_node_region(continuation, {1, 2, 3});
    index.test_set_node_region(hop2_only, {4});

    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> fresh(fresh_n * dim, 0.0f);
    std::vector<uint32_t> tags(fresh_n);
    std::vector<const float*> src(fresh_n);
    for (size_t i = 0; i < fresh_n; ++i) {
        fresh[i * dim] = static_cast<float>(i + 1);
        tags[i] = static_cast<uint32_t>(20 + i);
        src[i] = fresh.data() + i * dim;
    }

    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = fresh_n - 1;
    rg.provisional = 1;
    rg.region_id_limit = fresh_n;
    rg.region_csr_regions = {0, 1, 2, 3, 4};
    rg.region_csr_off = {0, 1, 2, 3, 4, 5};
    rg.region_csr_idx = {0, 1, 2, 3, 4};

    struct Result {
        std::vector<uint32_t> top;
        std::vector<uint32_t> admitted;
        bool was_brute{true};
    };
    auto run = [&](bool expand_continuation) {
        ANNchor<float>::TestM2SearchResultIds evidence;
        evidence.reset(1, 8);
        evidence.append_no_grow(result_id);
        evidence.append_expansion_no_grow(result_id);
        if (expand_continuation)
            evidence.append_expansion_no_grow(continuation);
        ANNchor<float>::TestMergeHeap top;
        top.emplace(100.0f, 100);
        Result out;
        out.top.assign(k, std::numeric_limits<uint32_t>::max());
        index.test_fresh_validation(
            query, top, rg, tags.data(), tags.size(), src.data(), k,
            out.top.data(), /*result_ids_hint=*/nullptr, &out.admitted,
            &out.was_brute, /*inflight_runs=*/nullptr,
            /*inflight_run_count=*/0, &evidence);
        return out;
    };

    const Result result_only = run(false);
    const std::vector<uint32_t> result_only_admitted = {20};
    const std::vector<uint32_t> result_only_top = {
        20, 100, std::numeric_limits<uint32_t>::max(),
        std::numeric_limits<uint32_t>::max(),
        std::numeric_limits<uint32_t>::max()};
    if (result_only.was_brute ||
        !equal_tags(result_only.admitted, result_only_admitted) ||
        !equal_tags(result_only.top, result_only_top)) {
        std::cerr << "result-only E evidence opened an unpaid region\n";
        return 48;
    }

    const Result expanded = run(true);
    const std::vector<uint32_t> expanded_admitted = {20, 21, 22, 23};
    const std::vector<uint32_t> expanded_top = {20, 21, 22, 23, 100};
    const std::vector<uint32_t> exact_top = {20, 21, 22, 23, 24};
    if (expanded.was_brute ||
        !equal_tags(expanded.admitted, expanded_admitted) ||
        !equal_tags(expanded.top, expanded_top)) {
        std::cerr << "paid E node did not open exactly its regions\n";
        return 49;
    }
    index.test_reset_fresh_val_evidence_fallbacks();
    ANNchor<float>::TestM2SearchResultIds incomplete;
    incomplete.reset(1, 8);
    const bool append0 = incomplete.append_no_grow(result_id);
    const bool append1 = incomplete.append_no_grow(continuation);
    if (!append0 || append1 || incomplete.complete ||
        incomplete.ids.size() != 1) {
        std::cerr << "bounded result sink did not stop exactly at N+1\n";
        return 50;
    }
    ANNchor<float>::TestMergeHeap fallback_top;
    fallback_top.emplace(100.0f, 100);
    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> admitted;
    bool was_brute = false;
    index.test_fresh_validation(
        query, fallback_top, rg, tags.data(), tags.size(), src.data(), k,
        out.data(), /*result_ids_hint=*/nullptr, &admitted, &was_brute,
        /*inflight_runs=*/nullptr, /*inflight_run_count=*/0, &incomplete);
    if (!was_brute || !admitted.empty() || !equal_tags(out, exact_top) ||
        index.test_fresh_val_evidence_fallbacks() != 1) {
        std::cerr << "incomplete result sink did not exact-fallback\n";
        return 51;
    }

    index.test_reset_fresh_val_evidence_fallbacks();
    ANNchor<float>::TestM2SearchResultIds expansion_overflow;
    expansion_overflow.reset(1, 1);
    expansion_overflow.append_no_grow(result_id);
    const bool expand0 =
        expansion_overflow.append_expansion_no_grow(result_id);
    const bool expand1 =
        expansion_overflow.append_expansion_no_grow(continuation);
    if (!expand0 || expand1 || expansion_overflow.complete ||
        !expansion_overflow.expansion_overflow ||
        expansion_overflow.expanded_ids.size() != 1) {
        std::cerr << "bounded expansion sink did not stop at N+1\n";
        return 52;
    }
    ANNchor<float>::TestMergeHeap expansion_fallback_top;
    expansion_fallback_top.emplace(100.0f, 100);
    std::fill(out.begin(), out.end(), std::numeric_limits<uint32_t>::max());
    admitted.clear();
    was_brute = false;
    index.test_fresh_validation(
        query, expansion_fallback_top, rg, tags.data(), tags.size(), src.data(),
        k, out.data(), /*result_ids_hint=*/nullptr, &admitted, &was_brute,
        /*inflight_runs=*/nullptr, /*inflight_run_count=*/0,
        &expansion_overflow);
    if (!was_brute || !admitted.empty() || !equal_tags(out, exact_top) ||
        index.test_fresh_val_evidence_fallbacks() != 1 ||
        index.test_fresh_val_expansion_overflows() != 1) {
        std::cerr << "expansion overflow did not take exact fallback\n";
        return 53;
    }

    index.test_reset_fresh_val_evidence_fallbacks();
    ANNchor<float>::TestM2SearchResultIds missing_result_expansion;
    missing_result_expansion.reset(1, 2);
    missing_result_expansion.append_no_grow(result_id);
    missing_result_expansion.append_expansion_no_grow(continuation);
    ANNchor<float>::TestMergeHeap invariant_top;
    invariant_top.emplace(100.0f, 100);
    std::fill(out.begin(), out.end(), std::numeric_limits<uint32_t>::max());
    admitted.clear();
    was_brute = false;
    index.test_fresh_validation(
        query, invariant_top, rg, tags.data(), tags.size(), src.data(), k,
        out.data(), /*result_ids_hint=*/nullptr, &admitted, &was_brute,
        /*inflight_runs=*/nullptr, /*inflight_run_count=*/0,
        &missing_result_expansion);
    if (!was_brute || !admitted.empty() || !equal_tags(out, exact_top) ||
        index.test_fresh_val_evidence_fallbacks() != 1 ||
        index.test_fresh_val_result_invariant_failures() != 1) {
        std::cerr << "missing result expansion did not exact-fallback\n";
        return 54;
    }

    index.test_reset_fresh_val_evidence_fallbacks();
    ANNchor<float>::TestM2SearchResultIds duplicate;
    duplicate.reset(2, 8);
    duplicate.append_no_grow(result_id);
    duplicate.append_no_grow(result_id);
    duplicate.append_expansion_no_grow(result_id);
    ANNchor<float>::TestMergeHeap duplicate_top;
    duplicate_top.emplace(100.0f, 100);
    duplicate_top.emplace(110.0f, 101);
    std::fill(out.begin(), out.end(), std::numeric_limits<uint32_t>::max());
    admitted.clear();
    was_brute = false;
    index.test_fresh_validation(
        query, duplicate_top, rg, tags.data(), tags.size(), src.data(), k,
        out.data(), /*result_ids_hint=*/nullptr, &admitted, &was_brute,
        /*inflight_runs=*/nullptr, /*inflight_run_count=*/0, &duplicate);
    if (!was_brute || !admitted.empty() || !equal_tags(out, exact_top) ||
        index.test_fresh_val_evidence_fallbacks() != 1) {
        std::cerr << "duplicate result ids did not exact-fallback\n";
        return 54;
    }

    index.test_reset_fresh_val_evidence_fallbacks();
    index.test_set_node_region(result_id, {});
    ANNchor<float>::TestM2SearchResultIds unpublished;
    unpublished.reset(1, 8);
    unpublished.append_no_grow(result_id);
    unpublished.append_expansion_no_grow(result_id);
    ANNchor<float>::TestMergeHeap unpublished_top;
    unpublished_top.emplace(100.0f, 100);
    std::fill(out.begin(), out.end(), std::numeric_limits<uint32_t>::max());
    admitted.clear();
    was_brute = false;
    index.test_fresh_validation(
        query, unpublished_top, rg, tags.data(), tags.size(), src.data(), k,
        out.data(), /*result_ids_hint=*/nullptr, &admitted, &was_brute,
        /*inflight_runs=*/nullptr, /*inflight_run_count=*/0, &unpublished);
    if (!was_brute || !admitted.empty() || !equal_tags(out, exact_top) ||
        index.test_fresh_val_evidence_fallbacks() != 1) {
        std::cerr << "unpublished result membership did not exact-fallback\n";
        return 55;
    }
    return 0;
}

int run_search_result_capture_case() {
    constexpr size_t dim = 4;
    constexpr size_t n = 32;
    constexpr size_t k = 5;

    ANNchorConfig cfg;
    cfg.batch_size = 1;
    cfg.enable_coop = false;
    ANNchor<float> index(64, dim, 1, 4, 40, METRIC_L2, cfg);
    std::vector<float> points(n * dim, 0.0f);
    std::vector<uint32_t> tags(n);
    for (size_t i = 0; i < n; ++i) {
        tags[i] = static_cast<uint32_t>(i);
        points[i * dim] = static_cast<float>(i);
        points[i * dim + 1] = static_cast<float>((i * 7) % 11);
    }
    index.build(points.data(), tags.data(), n);
    const float query[dim] = {7.25f, 4.5f, 0.0f, 0.0f};
    std::vector<uint32_t> external_results;
    const auto results =
        index.test_capture_m2_search_results(query, k, 0, &external_results);
    if (!results.complete || results.ids.size() != k) {
        std::cerr << "captured HNSW result-id shape/integrity mismatch\n";
        return 52;
    }
    auto sorted_internal = results.ids;
    auto sorted_external = external_results;
    std::sort(sorted_internal.begin(), sorted_internal.end());
    std::sort(sorted_external.begin(), sorted_external.end());
    if (!equal_tags(sorted_internal, sorted_external)) {
        std::cerr << "internal result sink drifted from external top-k heap\n";
        return 53;
    }
    if (std::adjacent_find(sorted_internal.begin(), sorted_internal.end()) !=
        sorted_internal.end()) {
        std::cerr << "captured HNSW result ids contain a duplicate\n";
        return 56;
    }
    for (uint32_t id : results.ids) {
        if (std::find(results.expanded_ids.begin(),
                      results.expanded_ids.end(), id) ==
            results.expanded_ids.end()) {
            std::cerr << "captured final result is absent from expanded ids\n";
            return 57;
        }
    }
    const auto overflow_results =
        index.test_capture_m2_search_results(query, k, 1);
    if (overflow_results.complete || overflow_results.ids.size() != 1) {
        std::cerr << "bounded HNSW result sink did not report overflow\n";
        return 58;
    }
    const auto overflow_expansions =
        index.test_capture_m2_search_results(query, k, 0, nullptr, 1);
    if (overflow_expansions.complete ||
        !overflow_expansions.expansion_overflow ||
        overflow_expansions.expanded_ids.size() != 1) {
        std::cerr << "actual HNSW expansion sink did not report overflow\n";
        return 59;
    }
    return 0;
}

// One query of run_row_worst_audit_case: a one-row gap with region metadata.
bool row_worst_query_was_brute(ANNchor<float>& index) {
    constexpr size_t dim = 4;
    constexpr size_t k = 3;
    const float query[dim] = {0.0f, 0.0f, 0.0f, 0.0f};
    ANNchor<float>::TestMergeHeap top;
    top.emplace(25.0f, 10);
    top.emplace(36.0f, 11);
    top.emplace(49.0f, 12);
    std::vector<float> fresh = {
        1.0f, 0.0f, 0.0f, 0.0f,
        8.0f, 0.0f, 0.0f, 0.0f,
        7.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<uint32_t> fresh_tags = {20, 21, 22};
    std::vector<const float*> fresh_src;
    for (size_t i = 0; i < fresh_tags.size(); ++i)
        fresh_src.push_back(fresh.data() + i * dim);
    ANNchor<float>::TestFreshRegionCtx rg;
    rg.region_stride = 1;
    rg.resolved = 1;
    rg.provisional = 0;
    rg.region_id_limit = 2;
    rg.region_csr_regions = {0};
    rg.region_csr_off = {0, 1};
    rg.region_csr_idx = {1};
    std::vector<uint32_t> out(k, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> result_ids = {0, 1, 2};
    bool was_brute = false;
    index.test_set_node_region(0, {1});
    index.test_set_node_region(1, {1});
    index.test_set_node_region(2, {1});
    index.test_fresh_validation(query, top, rg, fresh_tags.data(),
                                fresh_tags.size(), fresh_src.data(), k,
                                out.data(), &result_ids, nullptr, &was_brute);
    return was_brute;
}

int run_gate_setter_arm_case() {
    ANNchorConfig cfg = small_cfg();
    cfg.enable_region_filter = true;
    cfg.region_filter_min_backlog = 1;
    ANNchor<float> index(64, 4, 1, 4, 20, METRIC_L2, cfg);
    if (row_worst_query_was_brute(index)) {
        std::cerr << "gate 1 should take the filter arm\n";
        return 60;
    }
    index.set_region_filter_min_backlog(2);  // one region row < gate
    if (!row_worst_query_was_brute(index)) {
        std::cerr << "gate 2 should take the exact arm\n";
        return 61;
    }
    index.set_region_filter_min_backlog(1);
    if (row_worst_query_was_brute(index)) {
        std::cerr << "gate reset to 1 should take the filter arm again\n";
        return 62;
    }
    return 0;
}

int run_audit_every_case() {
    // Three filter queries; each audited one adds one fresh and one dropped row.
    for (const uint32_t every : {0u, 1u, 2u}) {
        ANNchorConfig cfg = small_cfg();
        cfg.enable_region_filter = true;
        cfg.region_filter_min_backlog = 1;
        cfg.fn_budget_frac = 0.08;
        cfg.audit_every = every;
        ANNchor<float> index(64, 4, 1, 4, 20, METRIC_L2, cfg);
        index.test_reset_audit();
        for (int q = 0; q < 3; ++q) {
            if (row_worst_query_was_brute(index)) {
                std::cerr << "audit_every case expected the filter arm\n";
                return 63;
            }
        }
        // 0 = adaptive (period 16 at start): only the first query.
        const uint64_t expected = every == 0 ? 1 : (every == 1 ? 3 : 2);
        if (index.test_audit_fresh() != expected ||
            index.test_audit_dropped() != expected) {
            std::cerr << "audit_every=" << every << " audited "
                      << index.test_audit_fresh() << " expected " << expected
                      << "\n";
            return 64;
        }
    }
    return 0;
}

int run_provisional_neighbor_frac_case() {
    constexpr size_t dim = 8;
    constexpr size_t n = 256;
    ANNchorConfig cfg = small_cfg();
    cfg.enable_region_filter = true;
    cfg.max_points_per_region = 1;  // every node anchors its own region
    cfg.provisional_neighbor_frac = 1.0;
    ANNchor<float> index(n + 8, dim, 1, 8, 64, METRIC_L2, cfg);
    std::vector<float> points(n * dim);
    std::vector<uint32_t> tags(n);
    uint32_t state = 12345u;
    for (size_t i = 0; i < n * dim; ++i) {
        state = state * 1664525u + 1013904223u;
        points[i] = static_cast<float>(state >> 8) / 16777216.0f;
    }
    for (size_t i = 0; i < n; ++i) tags[i] = static_cast<uint32_t>(i);
    index.build(points.data(), tags.data(), n);

    size_t land = 0;
    for (size_t id = 0; id < n; ++id)
        if (index.test_level0_neighbors(id).size() >
            index.test_level0_neighbors(land).size())
            land = id;
    const size_t degree = index.test_level0_neighbors(land).size();
    auto row_size = [&] {
        const auto row = index.test_provisional_row(
            points.data() + land * dim, static_cast<uint32_t>(land));
        return static_cast<size_t>(
            std::count_if(row.begin(), row.end(), [](uint32_t r) {
                return r != std::numeric_limits<uint32_t>::max();
            }));
    };
    const size_t full = row_size();
    index.set_provisional_neighbor_frac(0.25);
    const size_t quarter = row_size();
    // Rows hold the landing's own regions (<= 3) plus one anchor per kept neighbor.
    if (degree < 8 || full < degree || quarter > 3 + (degree + 3) / 4 ||
        quarter >= full) {
        std::cerr << "phi did not shape the provisional row: degree=" << degree
                  << " full=" << full << " quarter=" << quarter << "\n";
        return 65;
    }
    return 0;
}

}  // namespace

int main() {
    if (int rc = run_cut_default_case()) return rc;
    if (int rc = run_filter_gate_config_case()) return rc;
    if (int rc = run_brute_exact_merge_case()) return rc;
    if (int rc = run_sparse_csr_builder_case()) return rc;
    if (int rc = run_sparse_csr_sorted_builder_case()) return rc;
    if (int rc = run_brute_run_vector_case()) return rc;
    if (int rc = run_filter_run_vector_case()) return rc;
    if (int rc = run_filter_duplicate_open_region_case()) return rc;
    if (int rc = run_filter_no_open_source_case()) return rc;
    if (int rc = run_filter_repeated_open_region_cache_case()) return rc;
    if (int rc = run_filter_multi_open_dedup_case()) return rc;
    if (int rc = run_filter_small_disordered_survivor_case()) return rc;
    if (int rc = run_filter_small_sorted_survivor_direct_case()) return rc;
    if (int rc = run_row_worst_audit_case()) return rc;
    if (int rc = run_empty_candidate_filter_case()) return rc;
    if (int rc = run_expanded_evidence_case()) return rc;
    if (int rc = run_search_result_capture_case()) return rc;
    if (int rc = run_gate_setter_arm_case()) return rc;
    if (int rc = run_audit_every_case()) return rc;
    if (int rc = run_provisional_neighbor_frac_case()) return rc;

    std::cout << "m2 exact merge test ok\n";
    return 0;
}
