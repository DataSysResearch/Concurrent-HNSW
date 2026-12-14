#ifndef ANNCHOR_MVCC_SPACE_L2_H
#define ANNCHOR_MVCC_SPACE_L2_H
#include <atomic>

#include "hnswlib.h"

namespace annchor {

// coop: an L2 distance from an insert task counts one writer load (role set in annchor.hpp).
// initial-exec TLS: header-only, never dlopen'd, so skip the per-call __tls_get_addr hop.
__attribute__((tls_model("initial-exec")))
inline thread_local bool     coop_role_writer = false;
__attribute__((tls_model("initial-exec")))
inline thread_local uint64_t coop_writer_loads = 0;
#define COOP_ACCOUNT() do { if (coop_role_writer) ++coop_writer_loads; } while (0)

// Arena task registry (shared): one bit per arena slot, set while it runs an insert;
// a read popcounts it vs arena width. Two words => up to 128 arena slots.
constexpr int ARENA_INSERT_MASK_WORDS = 2;
inline std::atomic<uint64_t> arena_insert_mask[ARENA_INSERT_MASK_WORDS]{};

// Workers running a TOP-LEVEL task (insert or own-worker read; checkpoint-served read not
// counted). occupied >= width => no free worker: a read would queue behind a long insert.
inline std::atomic<int> arena_occupied{0};

// A served read that throws publishes top-k sentinels (mechanism stays live); coop_drops
// counts them so the failure is observable, not masked as recall loss. Reported at teardown.
inline std::atomic<uint64_t> coop_drops{0};

// Reads in service: few => starved (engage coop), many => flowing. Second coopEngage condition.
inline std::atomic<int> arena_reads_in_service{0};

// Gate decision tally, reported at teardown (counts where the gate engaged).
inline std::atomic<uint64_t> coop_batches_engaged{0};
inline std::atomic<uint64_t> coop_batches_transparent{0};

static float L2Sqr(const void *pVect1v, const void *pVect2v,
                   const void *qty_ptr) {
    COOP_ACCOUNT();
    float *pVect1 = (float *)pVect1v;
    float *pVect2 = (float *)pVect2v;
    size_t qty = *((size_t *)qty_ptr);

    float res = 0;
    for (size_t i = 0; i < qty; i++) {
        float t = *pVect1 - *pVect2;
        pVect1++;
        pVect2++;
        res += t * t;
    }
    return (res);
}

#if defined(USE_AVX512)

// Favor using AVX512 if available.
static float L2SqrSIMD16ExtAVX512(const void *pVect1v, const void *pVect2v,
                                  const void *qty_ptr) {
    COOP_ACCOUNT();
    float *pVect1 = (float *)pVect1v;
    float *pVect2 = (float *)pVect2v;
    size_t qty = *((size_t *)qty_ptr);
    float PORTABLE_ALIGN64 TmpRes[16];
    size_t qty16 = qty >> 4;

    const float *pEnd1 = pVect1 + (qty16 << 4);

    __m512 diff, v1, v2;
    __m512 sum = _mm512_set1_ps(0);

    while (pVect1 < pEnd1) {
        v1 = _mm512_loadu_ps(pVect1);
        pVect1 += 16;
        v2 = _mm512_loadu_ps(pVect2);
        pVect2 += 16;
        diff = _mm512_sub_ps(v1, v2);
        sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));
    }

    _mm512_store_ps(TmpRes, sum);
    float res = TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] +
                TmpRes[5] + TmpRes[6] + TmpRes[7] + TmpRes[8] + TmpRes[9] +
                TmpRes[10] + TmpRes[11] + TmpRes[12] + TmpRes[13] + TmpRes[14] +
                TmpRes[15];

    return (res);
}

// Batch-of-8 exact L2: intrinsic/horizontal-sum order matches L2SqrSIMD16ExtAVX512, so
// each out[r] is bit-identical to a single-row call. COOP mints one load per row.
static void L2SqrSIMD16ExtAVX512Batch8(const void *pQryv,
                                       const void *const *pRows,
                                       const void *qty_ptr, float *out) {
    if (coop_role_writer) coop_writer_loads += 8;
    const float *q = (const float *)pQryv;
    const float *r[8];
    for (int j = 0; j < 8; ++j) r[j] = (const float *)pRows[j];
    size_t qty = *((size_t *)qty_ptr);
    float PORTABLE_ALIGN64 TmpRes[16];
    size_t qty16 = qty >> 4;

    const float *qEnd = q + (qty16 << 4);

    __m512 s[8];
    for (int j = 0; j < 8; ++j) s[j] = _mm512_set1_ps(0);

    while (q < qEnd) {
        const __m512 vq = _mm512_loadu_ps(q);
        q += 16;
        for (int j = 0; j < 8; ++j) {
            const __m512 v = _mm512_loadu_ps(r[j]);
            r[j] += 16;
            const __m512 d = _mm512_sub_ps(vq, v);
            s[j] = _mm512_add_ps(s[j], _mm512_mul_ps(d, d));
        }
    }

    for (int j = 0; j < 8; ++j) {
        // Horizontal sum in the exact 16-term order of the single-row kernel.
        _mm512_store_ps(TmpRes, s[j]);
        out[j] = TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] +
                 TmpRes[5] + TmpRes[6] + TmpRes[7] + TmpRes[8] + TmpRes[9] +
                 TmpRes[10] + TmpRes[11] + TmpRes[12] + TmpRes[13] +
                 TmpRes[14] + TmpRes[15];
    }
}

// Batch-of-8 residuals: 16-aligned prefix through the batch kernel, scalar tail in
// single-row order; bit-identical to L2SqrSIMD16ExtResiduals when the 16-lane is AVX512.
static void L2SqrSIMD16ExtResidualsAVX512Batch8(const void *pQryv,
                                                const void *const *pRows,
                                                const void *qty_ptr, float *out) {
    size_t qty = *((size_t *)qty_ptr);
    size_t qty16 = qty >> 4 << 4;
    L2SqrSIMD16ExtAVX512Batch8(pQryv, pRows, &qty16, out);
    const float *q_tail = (const float *)pQryv + qty16;
    size_t qty_left = qty - qty16;
    for (int j = 0; j < 8; ++j) {
        const float *r_tail = (const float *)pRows[j] + qty16;
        out[j] = out[j] + L2Sqr(q_tail, r_tail, &qty_left);
    }
}

#endif

#if defined(USE_AVX)

// Favor using AVX if available.
static float L2SqrSIMD16ExtAVX(const void *pVect1v, const void *pVect2v,
                               const void *qty_ptr) {
    COOP_ACCOUNT();
    float *pVect1 = (float *)pVect1v;
    float *pVect2 = (float *)pVect2v;
    size_t qty = *((size_t *)qty_ptr);
    float PORTABLE_ALIGN32 TmpRes[8];
    size_t qty16 = qty >> 4;

    const float *pEnd1 = pVect1 + (qty16 << 4);

    __m256 diff, v1, v2;
    __m256 sum = _mm256_set1_ps(0);

    while (pVect1 < pEnd1) {
        v1 = _mm256_loadu_ps(pVect1);
        pVect1 += 8;
        v2 = _mm256_loadu_ps(pVect2);
        pVect2 += 8;
        diff = _mm256_sub_ps(v1, v2);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));

        v1 = _mm256_loadu_ps(pVect1);
        pVect1 += 8;
        v2 = _mm256_loadu_ps(pVect2);
        pVect2 += 8;
        diff = _mm256_sub_ps(v1, v2);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));
    }

    _mm256_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3] + TmpRes[4] +
           TmpRes[5] + TmpRes[6] + TmpRes[7];
}

#endif

#if defined(USE_SSE)

static float L2SqrSIMD16ExtSSE(const void *pVect1v, const void *pVect2v,
                               const void *qty_ptr) {
    COOP_ACCOUNT();
    float *pVect1 = (float *)pVect1v;
    float *pVect2 = (float *)pVect2v;
    size_t qty = *((size_t *)qty_ptr);
    float PORTABLE_ALIGN32 TmpRes[8];
    size_t qty16 = qty >> 4;

    const float *pEnd1 = pVect1 + (qty16 << 4);

    __m128 diff, v1, v2;
    __m128 sum = _mm_set1_ps(0);

    while (pVect1 < pEnd1) {
        v1 = _mm_loadu_ps(pVect1);
        pVect1 += 4;
        v2 = _mm_loadu_ps(pVect2);
        pVect2 += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));

        v1 = _mm_loadu_ps(pVect1);
        pVect1 += 4;
        v2 = _mm_loadu_ps(pVect2);
        pVect2 += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));

        v1 = _mm_loadu_ps(pVect1);
        pVect1 += 4;
        v2 = _mm_loadu_ps(pVect2);
        pVect2 += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));

        v1 = _mm_loadu_ps(pVect1);
        pVect1 += 4;
        v2 = _mm_loadu_ps(pVect2);
        pVect2 += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
    }

    _mm_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
}
#endif

#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
static DISTFUNC<float> L2SqrSIMD16Ext = L2SqrSIMD16ExtSSE;

static float L2SqrSIMD16ExtResiduals(const void *pVect1v, const void *pVect2v,
                                     const void *qty_ptr) {
    // No COOP_ACCOUNT: delegates to L2SqrSIMD16Ext + L2Sqr, which already mint.
    size_t qty = *((size_t *)qty_ptr);
    size_t qty16 = qty >> 4 << 4;
    float res = L2SqrSIMD16Ext(pVect1v, pVect2v, &qty16);
    float *pVect1 = (float *)pVect1v + qty16;
    float *pVect2 = (float *)pVect2v + qty16;

    size_t qty_left = qty - qty16;
    float res_tail = L2Sqr(pVect1, pVect2, &qty_left);
    return (res + res_tail);
}
#endif

#if defined(USE_SSE)
static float L2SqrSIMD4Ext(const void *pVect1v, const void *pVect2v,
                           const void *qty_ptr) {
    COOP_ACCOUNT();
    float PORTABLE_ALIGN32 TmpRes[8];
    float *pVect1 = (float *)pVect1v;
    float *pVect2 = (float *)pVect2v;
    size_t qty = *((size_t *)qty_ptr);

    size_t qty4 = qty >> 2;

    const float *pEnd1 = pVect1 + (qty4 << 2);

    __m128 diff, v1, v2;
    __m128 sum = _mm_set1_ps(0);

    while (pVect1 < pEnd1) {
        v1 = _mm_loadu_ps(pVect1);
        pVect1 += 4;
        v2 = _mm_loadu_ps(pVect2);
        pVect2 += 4;
        diff = _mm_sub_ps(v1, v2);
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
    }
    _mm_store_ps(TmpRes, sum);
    return TmpRes[0] + TmpRes[1] + TmpRes[2] + TmpRes[3];
}

static float L2SqrSIMD4ExtResiduals(const void *pVect1v, const void *pVect2v,
                                    const void *qty_ptr) {
    // No COOP_ACCOUNT: delegates to L2SqrSIMD4Ext + L2Sqr, which already mint.
    size_t qty = *((size_t *)qty_ptr);
    size_t qty4 = qty >> 2 << 2;

    float res = L2SqrSIMD4Ext(pVect1v, pVect2v, &qty4);
    size_t qty_left = qty - qty4;

    float *pVect1 = (float *)pVect1v + qty4;
    float *pVect2 = (float *)pVect2v + qty4;
    float res_tail = L2Sqr(pVect1, pVect2, &qty_left);

    return (res + res_tail);
}
#endif

class L2Space : public SpaceInterface<float> {
    DISTFUNC<float> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

   public:
    L2Space(size_t dim) {
        fstdistfunc_ = L2Sqr;
#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
#if defined(USE_AVX512)
        if (AVX512Capable())
            L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX512;
        else if (AVXCapable())
            L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX;
#elif defined(USE_AVX)
        if (AVXCapable()) L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX;
#endif

        if (dim % 16 == 0)
            fstdistfunc_ = L2SqrSIMD16Ext;
        else if (dim % 4 == 0)
            fstdistfunc_ = L2SqrSIMD4Ext;
        else if (dim > 16)
            fstdistfunc_ = L2SqrSIMD16ExtResiduals;
        else if (dim > 4)
            fstdistfunc_ = L2SqrSIMD4ExtResiduals;
#endif
        dim_ = dim;
        data_size_ = dim * sizeof(float);
    }

    size_t get_data_size() { return data_size_; }

    DISTFUNC<float> get_dist_func() { return fstdistfunc_; }

    void *get_dist_func_param() { return &dim_; }

    ~L2Space() {}
};

static int L2SqrI4x(const void *__restrict pVect1,
                    const void *__restrict pVect2,
                    const void *__restrict qty_ptr) {
    size_t qty = *((size_t *)qty_ptr);
    int res = 0;
    unsigned char *a = (unsigned char *)pVect1;
    unsigned char *b = (unsigned char *)pVect2;

    qty = qty >> 2;
    for (size_t i = 0; i < qty; i++) {
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
    }
    return (res);
}

static int L2SqrI(const void *__restrict pVect1, const void *__restrict pVect2,
                  const void *__restrict qty_ptr) {
    size_t qty = *((size_t *)qty_ptr);
    int res = 0;
    unsigned char *a = (unsigned char *)pVect1;
    unsigned char *b = (unsigned char *)pVect2;

    for (size_t i = 0; i < qty; i++) {
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
    }
    return (res);
}

class L2SpaceI : public SpaceInterface<int> {
    DISTFUNC<int> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

   public:
    L2SpaceI(size_t dim) {
        if (dim % 4 == 0) {
            fstdistfunc_ = L2SqrI4x;
        } else {
            fstdistfunc_ = L2SqrI;
        }
        dim_ = dim;
        data_size_ = dim * sizeof(unsigned char);
    }

    size_t get_data_size() { return data_size_; }

    DISTFUNC<int> get_dist_func() { return fstdistfunc_; }

    void *get_dist_func_param() { return &dim_; }

    ~L2SpaceI() {}
};
}  // namespace annchor

#endif  // ANNCHOR_MVCC_SPACE_L2_H
