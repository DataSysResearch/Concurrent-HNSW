#pragma once
#include <cstddef>

// Define ANNCHOR_TYPES_PROVIDED_BY_HOST to reuse compatible host types.
#ifndef ANNCHOR_TYPES_PROVIDED_BY_HOST
// Distance metric. Fresh validation is implemented for float + L2;
// other metrics use commit-only search.
enum MetricType {
    METRIC_L2 = 0,
    METRIC_IP = 1,
    METRIC_COSINE = 2,
};

// Query-time search parameters. ANNchor reads only ef_search; the other
// fields keep the host-adapter interface shared with other indexes.
struct QParams {
    size_t ef_search = 0;
    size_t beam_width = 0;
    float alpha = 0.0f;
    size_t visit_limit = 0;

    QParams() = default;
    QParams(size_t ef_search) : ef_search(ef_search) {}
    QParams(size_t ef_search, size_t beam_width, float alpha,
            size_t visit_limit)
        : ef_search(ef_search),
          beam_width(beam_width),
          alpha(alpha),
          visit_limit(visit_limit) {}
};
#endif  // ANNCHOR_TYPES_PROVIDED_BY_HOST
