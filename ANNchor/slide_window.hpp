#pragma once

// Contiguous active-batch storage with reader-pinned reclamation.

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace annchor {

template <typename T>
class SlideWindow {
    static_assert(std::is_trivially_copyable<T>::value,
                  "SlideWindow stages vectors with memcpy");

   public:
    static constexpr uint64_t kInf = std::numeric_limits<uint64_t>::max();

    // acquire() handle for release(): batch reader refcount; reclaim skips held.
    using Hold = std::atomic<uint32_t>*;

    SlideWindow() = default;
    SlideWindow(const SlideWindow&) = delete;
    SlideWindow& operator=(const SlideWindow&) = delete;

    // Single-threaded setup; no holds may be live.
    void configure(size_t dim, size_t slab_capacity_vectors) {
        segs_.clear();
        slabs_.clear();
        dim_ = 0;
        slab_cap_ = 0;
        slab_elements_ = 0;
        growth_alerted_ = false;

        if (dim == 0 || slab_capacity_vectors == 0 ||
            slab_capacity_vectors > std::numeric_limits<uint32_t>::max()) {
            return;
        }
        const size_t max_size = std::numeric_limits<size_t>::max();
        if (dim > max_size / sizeof(T) ||
            slab_capacity_vectors > max_size / (dim * sizeof(T))) {
            throw std::length_error("SlideWindow capacity overflows size_t");
        }
        dim_ = dim;
        slab_cap_ = slab_capacity_vectors;
        slab_elements_ = slab_cap_ * dim_;
        slabs_.push_back(make_slab());
    }

    bool enabled() const { return slab_cap_ != 0 && dim_ != 0; }

    // Requires the producer mutex and strictly increasing epochs.
    bool append(uint64_t epoch, const T* data, uint32_t count) {
        if (data == nullptr) return false;
        T* dst = stage(epoch, count);
        if (!dst) return false;
        std::memcpy(dst, data, (size_t)count * dim_ * sizeof(T));
        return true;
    }

    // Reclaim committed front batches; stop at first >= horizon or held. Requires the mutex.
    size_t reclaim(uint64_t horizon) {
        size_t freed = 0;
        while (!segs_.empty() && segs_.front().epoch < horizon &&
               segs_.front().refs->load(std::memory_order_acquire) == 0) {
            freed += segs_.front().count;
            segs_.pop_front();
            assert(!slabs_.empty());
            Slab& f = slabs_.front();
            if (f.live > 0 && --f.live == 0) retire_front_slab();
        }
        return freed;
    }

    // Requires the producer mutex.
    const T* locate(uint64_t epoch, uint32_t& count) const {
        count = 0;
        const Seg* s = find(epoch);
        if (!s) return nullptr;
        count = s->count;
        return s->base;
    }

    // Pin epoch (and, reclaim being front-to-back, all newer) against reclaim; requires the mutex, nullptr if absent.
    Hold acquire(uint64_t epoch) {
        Seg* s = find(epoch);
        if (!s) return nullptr;
        s->refs->fetch_add(1, std::memory_order_acq_rel);
        return s->refs.get();
    }

    // Release a hold. Safe to call without the mutex.
    void release(Hold h) {
        if (h) h->fetch_sub(1, std::memory_order_acq_rel);
    }

   private:
    struct Seg {
        uint64_t epoch;
        const T* base;
        uint32_t count;
        std::unique_ptr<std::atomic<uint32_t>> refs;
    };
    struct Slab {
        std::unique_ptr<T[]> buf;
        uint32_t write_off = 0;
        uint32_t live = 0;
    };

    static constexpr size_t kGrowthAlertSlabs = 64;

    Seg* find(uint64_t epoch) {
        auto it = std::lower_bound(
            segs_.begin(), segs_.end(), epoch,
            [](const Seg& s, uint64_t e) { return s.epoch < e; });
        if (it == segs_.end() || it->epoch != epoch) return nullptr;
        return &*it;
    }
    const Seg* find(uint64_t epoch) const {
        return const_cast<SlideWindow*>(this)->find(epoch);
    }

    Slab make_slab() {
        Slab s;
        s.buf.reset(new T[slab_elements_]);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        // Huge pages cut the dTLB walk over this multi-MB hot slab; advisory, trims to whole 2MB regions.
        const size_t kHuge = size_t(2) << 20;
        const size_t bytes = slab_elements_ * sizeof(T);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(s.buf.get());
        const uintptr_t lo = (raw + kHuge - 1) & ~(kHuge - 1);
        const uintptr_t hi = (raw + bytes) & ~(kHuge - 1);
        if (hi > lo)
            madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_HUGEPAGE);
#endif
        return s;
    }

    T* stage(uint64_t epoch, uint32_t count) {
        assert(epoch != kInf && "epoch collides with the empty sentinel");
        if (!enabled() || count == 0) return nullptr;
        if ((size_t)count > slab_cap_) {
            std::fprintf(stderr,
                         "[SlideWindow] ALERT: batch count %u > slab_cap %zu "
                         "(raise ANNchorConfig::slide_window_cap_batches)\n",
                         count, slab_cap_);
            return nullptr;
        }
        assert((segs_.empty() || epoch > segs_.back().epoch) &&
               "SlideWindow epochs must be strictly increasing");
        Slab& b = back_with_room(count);
        T* dst = b.buf.get() + (size_t)b.write_off * dim_;
        segs_.push_back(Seg{epoch, dst, count,
                            std::make_unique<std::atomic<uint32_t>>(0)});
        b.write_off += count;
        b.live++;
        return dst;
    }

    Slab& back_with_room(uint32_t count) {
        if (!slabs_.empty() &&
            (size_t)slabs_.back().write_off + count <= slab_cap_)
            return slabs_.back();
        slabs_.push_back(make_slab());
        if (!growth_alerted_ && slabs_.size() > kGrowthAlertSlabs) {
            growth_alerted_ = true;
            std::fprintf(
                stderr,
                "[SlideWindow] ALERT: %zu live slabs -- fresh inserts are not "
                "being reclaimed (runaway growth, possible OOM)\n",
                slabs_.size());
        }
        return slabs_.back();
    }

    void retire_front_slab() {
        if (slabs_.size() == 1) {
            slabs_.front().write_off = 0;
            return;
        }
        slabs_.pop_front();
    }

    size_t dim_ = 0;
    size_t slab_cap_ = 0;
    size_t slab_elements_ = 0;
    std::deque<Slab> slabs_;
    std::deque<Seg> segs_;

    bool growth_alerted_ = false;
};

}  // namespace annchor
