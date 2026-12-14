// Bit-identity test: batch-of-8 L2 kernels vs single-row calls (exact float-bit
// equality, not tolerance). Build with the bench lib's flags (-O3 -DNDEBUG
// -Ofast -march=native) so any fp-contract asymmetry surfaces.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "hnswlib/hnswlib.h"

#if !defined(USE_AVX512)
int main() {
    std::printf("SKIP: USE_AVX512 not defined on this build\n");
    return 0;
}
#else
static bool bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

int main() {
    if (!annchor::AVX512Capable()) {
        std::printf("SKIP: cpu not AVX512-capable\n");
        return 0;
    }
    std::mt19937 rng(20260706);
    uint64_t groups = 0, mismatches = 0;
    // dim%16==0 dispatch only; these cover SIFT(128)/GIST(960) plus a sweep.
    const size_t dims[] = {16, 32, 64, 128, 256, 400, 512, 960, 1024};
    for (size_t dim : dims) {
        std::uniform_real_distribution<float> uni(-100.f, 100.f);
        std::normal_distribution<float> gauss(0.f, 37.f);
        std::uniform_int_distribution<int> sift(0, 255);  // SIFT-like integer coords
        for (int trial = 0; trial < 3000; ++trial) {
            std::vector<float> q(dim), r(4 * dim);
            for (size_t i = 0; i < dim; ++i)
                q[i] = (trial % 3 == 0) ? (float)sift(rng)
                                        : (trial % 3 == 1 ? uni(rng) : gauss(rng));
            for (size_t i = 0; i < 4 * dim; ++i)
                r[i] = (trial % 3 == 0) ? (float)sift(rng)
                                        : (trial % 3 == 1 ? uni(rng) : gauss(rng));
            // Eight rows from four buffers (two aliases each).
            const void* rows8[8] = {r.data(), r.data() + dim, r.data() + 2 * dim,
                                    r.data() + 3 * dim, r.data() + 3 * dim,
                                    r.data() + 2 * dim, r.data() + dim, r.data()};
            float out8[8];
            annchor::L2SqrSIMD16ExtAVX512Batch8(q.data(), rows8, &dim, out8);
            for (int j = 0; j < 8; ++j) {
                float ref = annchor::L2SqrSIMD16ExtAVX512(q.data(), rows8[j], &dim);
                if (!bits_equal(ref, out8[j])) {
                    ++mismatches;
                    if (mismatches <= 5)
                        std::printf("MISMATCH8 dim=%zu trial=%d row=%d ref=%.9g batch=%.9g\n",
                                    dim, trial, j, ref, out8[j]);
                }
            }
            ++groups;
        }
    }
    // Residuals path (dim>16, dim%16!=0): bit-identical to single-row only when the 16-lane kernel is the AVX512 variant.
    annchor::L2Space warm(32);  // side effect: resolves L2SqrSIMD16Ext
    if (annchor::L2SqrSIMD16Ext == annchor::L2SqrSIMD16ExtAVX512) {
        const size_t rdims[] = {20, 100, 420, 970};
        for (size_t dim : rdims) {
            std::uniform_real_distribution<float> uni(-100.f, 100.f);
            for (int trial = 0; trial < 2000; ++trial) {
                std::vector<float> q(dim), r(8 * dim);
                for (auto& x : q) x = uni(rng);
                for (auto& x : r) x = uni(rng);
                const void* rows8[8];
                for (int j = 0; j < 8; ++j) rows8[j] = r.data() + j * dim;
                float out8[8];
                annchor::L2SqrSIMD16ExtResidualsAVX512Batch8(q.data(), rows8, &dim, out8);
                for (int j = 0; j < 8; ++j) {
                    float ref = annchor::L2SqrSIMD16ExtResiduals(q.data(), rows8[j], &dim);
                    if (!bits_equal(ref, out8[j])) {
                        ++mismatches;
                        if (mismatches <= 5)
                            std::printf("MISMATCHR dim=%zu trial=%d row=%d ref=%.9g batch=%.9g\n",
                                        dim, trial, j, ref, out8[j]);
                    }
                }
                ++groups;
            }
        }
    } else {
        std::printf("NOTE: residuals batch not exercised (16-lane kernel != AVX512)\n");
    }
    std::printf("%s: %llu groups (x8 rows), %llu bit-mismatches\n",
                mismatches ? "FAIL" : "PASS", (unsigned long long)groups,
                (unsigned long long)mismatches);
    return mismatches ? 1 : 0;
}
#endif
