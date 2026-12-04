#include "stem/signal.h"
#include "signal_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "fir_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace stem::signal::internal {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;
using keel::as;
using keel::c32;
using keel::c64;
using keel::f32;
using keel::f64;
using keel::usize;

// ============================================================================
// 1. Contiguous Chronological Dot-Product Kernels
// ============================================================================

template <typename T>
T DotRealImpl(const T* HWY_RESTRICT h, const T* HWY_RESTRICT x, usize len) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize u = 0;
    auto acc0 = hn::Zero(d);
    auto acc1 = hn::Zero(d);
    auto acc2 = hn::Zero(d);
    auto acc3 = hn::Zero(d);
    const usize stride4 = 4 * lanes;
    for (; u + stride4 <= len; u += stride4) {
        acc0 = hn::MulAdd(hn::LoadU(d, h + u), hn::LoadU(d, x + u), acc0);
        acc1 = hn::MulAdd(hn::LoadU(d, h + u + lanes), hn::LoadU(d, x + u + lanes), acc1);
        acc2 = hn::MulAdd(hn::LoadU(d, h + u + 2 * lanes), hn::LoadU(d, x + u + 2 * lanes), acc2);
        acc3 = hn::MulAdd(hn::LoadU(d, h + u + 3 * lanes), hn::LoadU(d, x + u + 3 * lanes), acc3);
    }
    acc0 = hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3));
    for (; u + lanes <= len; u += lanes) {
        acc0 = hn::MulAdd(hn::LoadU(d, h + u), hn::LoadU(d, x + u), acc0);
    }
    T sum = hn::ReduceSum(d, acc0);
    for (; u < len; ++u) {
        sum += h[u] * x[u];
    }
    return sum;
}

template <typename T>
keel::Complex<T> DotRealComplexImpl(const T* HWY_RESTRICT h,
                                    const keel::Complex<T>* HWY_RESTRICT x, usize len) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* xs = reinterpret_cast<const T*>(x);
    usize u = 0;
    auto re0 = hn::Zero(d);
    auto im0 = hn::Zero(d);
    auto re1 = hn::Zero(d);
    auto im1 = hn::Zero(d);
    const usize stride2 = 2 * lanes;
    for (; u + stride2 <= len; u += stride2) {
        const auto vh0 = hn::LoadU(d, h + u);
        const auto vh1 = hn::LoadU(d, h + u + lanes);
        hn::VFromD<decltype(d)> xr0;
        hn::VFromD<decltype(d)> xi0;
        hn::VFromD<decltype(d)> xr1;
        hn::VFromD<decltype(d)> xi1;
        hn::LoadInterleaved2(d, xs + 2 * u, xr0, xi0);
        hn::LoadInterleaved2(d, xs + 2 * (u + lanes), xr1, xi1);
        re0 = hn::MulAdd(vh0, xr0, re0);
        im0 = hn::MulAdd(vh0, xi0, im0);
        re1 = hn::MulAdd(vh1, xr1, re1);
        im1 = hn::MulAdd(vh1, xi1, im1);
    }
    re0 = hn::Add(re0, re1);
    im0 = hn::Add(im0, im1);
    for (; u + lanes <= len; u += lanes) {
        const auto vh = hn::LoadU(d, h + u);
        hn::VFromD<decltype(d)> xr;
        hn::VFromD<decltype(d)> xi;
        hn::LoadInterleaved2(d, xs + 2 * u, xr, xi);
        re0 = hn::MulAdd(vh, xr, re0);
        im0 = hn::MulAdd(vh, xi, im0);
    }
    T sum_re = hn::ReduceSum(d, re0);
    T sum_im = hn::ReduceSum(d, im0);
    for (; u < len; ++u) {
        const T hu = h[u];
        sum_re += hu * x[u].re;
        sum_im += hu * x[u].im;
    }
    return keel::Complex<T>(sum_re, sum_im);
}

template <typename T>
keel::Complex<T> DotComplexImpl(const keel::Complex<T>* HWY_RESTRICT h,
                                const keel::Complex<T>* HWY_RESTRICT x, usize len) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* hs = reinterpret_cast<const T*>(h);
    const T* xs = reinterpret_cast<const T*>(x);
    usize u = 0;
    auto re0 = hn::Zero(d);
    auto im0 = hn::Zero(d);
    for (; u + lanes <= len; u += lanes) {
        hn::VFromD<decltype(d)> hr;
        hn::VFromD<decltype(d)> hi;
        hn::VFromD<decltype(d)> xr;
        hn::VFromD<decltype(d)> xi;
        hn::LoadInterleaved2(d, hs + 2 * u, hr, hi);
        hn::LoadInterleaved2(d, xs + 2 * u, xr, xi);
        re0 = hn::NegMulAdd(hi, xi, hn::MulAdd(hr, xr, re0));
        im0 = hn::MulAdd(hi, xr, hn::MulAdd(hr, xi, im0));
    }
    T sum_re = hn::ReduceSum(d, re0);
    T sum_im = hn::ReduceSum(d, im0);
    for (; u < len; ++u) {
        const T hr = h[u].re;
        const T hi = h[u].im;
        const T xr = x[u].re;
        const T xi = x[u].im;
        sum_re += hr * xr - hi * xi;
        sum_im += hr * xi + hi * xr;
    }
    return keel::Complex<T>(sum_re, sum_im);
}

// ============================================================================
// 2. Register-Blocked Output-Stationary Steady-State FIR Kernels
// ============================================================================

template <typename T>
void FirSteadyRealImpl(const T* HWY_RESTRICT b_rev, usize nb, const T* HWY_RESTRICT x_hist,
                       T* HWY_RESTRICT out, usize out_count) noexcept {
    if (out_count == 0) return;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize step4 = 4 * lanes;
    usize i = 0;

    // 4x-vector register-blocked loop (16 f64 or 32 f32 outputs per iteration on AVX2):
    // Keeps 4 accumulators strictly in registers across all `nb` taps, hiding FMA latency.
    for (; i + step4 <= out_count; i += step4) {
        const T* xp0 = x_hist + i;
        const T* xp1 = xp0 + lanes;
        const T* xp2 = xp0 + 2 * lanes;
        const T* xp3 = xp0 + 3 * lanes;
        auto acc0 = hn::Zero(d);
        auto acc1 = hn::Zero(d);
        auto acc2 = hn::Zero(d);
        auto acc3 = hn::Zero(d);

        usize u = 0;
        for (; u + 4 <= nb; u += 4) {
            const auto vb0 = hn::Set(d, b_rev[u + 0]);
            const auto vb1 = hn::Set(d, b_rev[u + 1]);
            const auto vb2 = hn::Set(d, b_rev[u + 2]);
            const auto vb3 = hn::Set(d, b_rev[u + 3]);

            acc0 = hn::MulAdd(vb0, hn::LoadU(d, xp0 + u + 0), acc0);
            acc1 = hn::MulAdd(vb0, hn::LoadU(d, xp1 + u + 0), acc1);
            acc2 = hn::MulAdd(vb0, hn::LoadU(d, xp2 + u + 0), acc2);
            acc3 = hn::MulAdd(vb0, hn::LoadU(d, xp3 + u + 0), acc3);

            acc0 = hn::MulAdd(vb1, hn::LoadU(d, xp0 + u + 1), acc0);
            acc1 = hn::MulAdd(vb1, hn::LoadU(d, xp1 + u + 1), acc1);
            acc2 = hn::MulAdd(vb1, hn::LoadU(d, xp2 + u + 1), acc2);
            acc3 = hn::MulAdd(vb1, hn::LoadU(d, xp3 + u + 1), acc3);

            acc0 = hn::MulAdd(vb2, hn::LoadU(d, xp0 + u + 2), acc0);
            acc1 = hn::MulAdd(vb2, hn::LoadU(d, xp1 + u + 2), acc1);
            acc2 = hn::MulAdd(vb2, hn::LoadU(d, xp2 + u + 2), acc2);
            acc3 = hn::MulAdd(vb2, hn::LoadU(d, xp3 + u + 2), acc3);

            acc0 = hn::MulAdd(vb3, hn::LoadU(d, xp0 + u + 3), acc0);
            acc1 = hn::MulAdd(vb3, hn::LoadU(d, xp1 + u + 3), acc1);
            acc2 = hn::MulAdd(vb3, hn::LoadU(d, xp2 + u + 3), acc2);
            acc3 = hn::MulAdd(vb3, hn::LoadU(d, xp3 + u + 3), acc3);
        }
        for (; u < nb; ++u) {
            const auto vb = hn::Set(d, b_rev[u]);
            acc0 = hn::MulAdd(vb, hn::LoadU(d, xp0 + u), acc0);
            acc1 = hn::MulAdd(vb, hn::LoadU(d, xp1 + u), acc1);
            acc2 = hn::MulAdd(vb, hn::LoadU(d, xp2 + u), acc2);
            acc3 = hn::MulAdd(vb, hn::LoadU(d, xp3 + u), acc3);
        }

        hn::StoreU(acc0, d, out + i);
        hn::StoreU(acc1, d, out + i + lanes);
        hn::StoreU(acc2, d, out + i + 2 * lanes);
        hn::StoreU(acc3, d, out + i + 3 * lanes);
    }

    // 1x-vector loop
    for (; i + lanes <= out_count; i += lanes) {
        const T* xp = x_hist + i;
        auto acc = hn::Zero(d);
        usize u = 0;
        for (; u + 2 <= nb; u += 2) {
            acc = hn::MulAdd(hn::Set(d, b_rev[u + 0]), hn::LoadU(d, xp + u + 0), acc);
            acc = hn::MulAdd(hn::Set(d, b_rev[u + 1]), hn::LoadU(d, xp + u + 1), acc);
        }
        for (; u < nb; ++u) {
            acc = hn::MulAdd(hn::Set(d, b_rev[u]), hn::LoadU(d, xp + u), acc);
        }
        hn::StoreU(acc, d, out + i);
    }

    // Scalar remainder
    for (; i < out_count; ++i) {
        out[i] = DotRealImpl<T>(b_rev, x_hist + i, nb);
    }
}

// Mixed real-tap + complex-IQ FIR:
// Each complex sample is 2 contiguous scalars `(re, im)`, so shifting by 1 sample shifts by 2
// scalars and scalar broadcast `b_rev[u]` multiplies `(re, im)` directly without permutes!
template <typename T>
void FirSteadyRealComplexImpl(const T* HWY_RESTRICT b_rev, usize nb,
                              const keel::Complex<T>* HWY_RESTRICT x_hist,
                              keel::Complex<T>* HWY_RESTRICT out, usize out_count) noexcept {
    if (out_count == 0) return;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* xs = reinterpret_cast<const T*>(x_hist);
    T* ys = reinterpret_cast<T*>(out);
    const usize total_scalars = 2 * out_count;
    const usize step4 = 4 * lanes;
    usize s = 0;

    for (; s + step4 <= total_scalars; s += step4) {
        const T* xp0 = xs + s;
        const T* xp1 = xp0 + lanes;
        const T* xp2 = xp0 + 2 * lanes;
        const T* xp3 = xp0 + 3 * lanes;
        auto acc0 = hn::Zero(d);
        auto acc1 = hn::Zero(d);
        auto acc2 = hn::Zero(d);
        auto acc3 = hn::Zero(d);

        usize u = 0;
        for (; u + 2 <= nb; u += 2) {
            const auto vb0 = hn::Set(d, b_rev[u + 0]);
            const auto vb1 = hn::Set(d, b_rev[u + 1]);
            const usize off0 = 2 * u;
            const usize off1 = 2 * (u + 1);

            acc0 = hn::MulAdd(vb0, hn::LoadU(d, xp0 + off0), acc0);
            acc1 = hn::MulAdd(vb0, hn::LoadU(d, xp1 + off0), acc1);
            acc2 = hn::MulAdd(vb0, hn::LoadU(d, xp2 + off0), acc2);
            acc3 = hn::MulAdd(vb0, hn::LoadU(d, xp3 + off0), acc3);

            acc0 = hn::MulAdd(vb1, hn::LoadU(d, xp0 + off1), acc0);
            acc1 = hn::MulAdd(vb1, hn::LoadU(d, xp1 + off1), acc1);
            acc2 = hn::MulAdd(vb1, hn::LoadU(d, xp2 + off1), acc2);
            acc3 = hn::MulAdd(vb1, hn::LoadU(d, xp3 + off1), acc3);
        }
        for (; u < nb; ++u) {
            const auto vb = hn::Set(d, b_rev[u]);
            const usize off = 2 * u;
            acc0 = hn::MulAdd(vb, hn::LoadU(d, xp0 + off), acc0);
            acc1 = hn::MulAdd(vb, hn::LoadU(d, xp1 + off), acc1);
            acc2 = hn::MulAdd(vb, hn::LoadU(d, xp2 + off), acc2);
            acc3 = hn::MulAdd(vb, hn::LoadU(d, xp3 + off), acc3);
        }

        hn::StoreU(acc0, d, ys + s);
        hn::StoreU(acc1, d, ys + s + lanes);
        hn::StoreU(acc2, d, ys + s + 2 * lanes);
        hn::StoreU(acc3, d, ys + s + 3 * lanes);
    }

    for (; s + lanes <= total_scalars; s += lanes) {
        const T* xp = xs + s;
        auto acc = hn::Zero(d);
        for (usize u = 0; u < nb; ++u) {
            acc = hn::MulAdd(hn::Set(d, b_rev[u]), hn::LoadU(d, xp + 2 * u), acc);
        }
        hn::StoreU(acc, d, ys + s);
    }

    for (usize i = s / 2; i < out_count; ++i) {
        out[i] = DotRealComplexImpl<T>(b_rev, x_hist + i, nb);
    }
}

template <typename T>
void FirSteadyComplexImpl(const keel::Complex<T>* HWY_RESTRICT b_rev, usize nb,
                          const keel::Complex<T>* HWY_RESTRICT x_hist,
                          keel::Complex<T>* HWY_RESTRICT out, usize out_count) noexcept {
    if (out_count == 0) return;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* xs = reinterpret_cast<const T*>(x_hist);
    T* ys = reinterpret_cast<T*>(out);
    const usize step2 = 2 * lanes;
    usize i = 0;

    for (; i + step2 <= out_count; i += step2) {
        auto re0 = hn::Zero(d);
        auto im0 = hn::Zero(d);
        auto re1 = hn::Zero(d);
        auto im1 = hn::Zero(d);

        for (usize u = 0; u < nb; ++u) {
            const auto br = hn::Set(d, b_rev[u].re);
            const auto bi = hn::Set(d, b_rev[u].im);
            hn::VFromD<decltype(d)> xr0;
            hn::VFromD<decltype(d)> xi0;
            hn::VFromD<decltype(d)> xr1;
            hn::VFromD<decltype(d)> xi1;
            hn::LoadInterleaved2(d, xs + 2 * (i + u), xr0, xi0);
            hn::LoadInterleaved2(d, xs + 2 * (i + lanes + u), xr1, xi1);

            re0 = hn::NegMulAdd(bi, xi0, hn::MulAdd(br, xr0, re0));
            im0 = hn::MulAdd(bi, xr0, hn::MulAdd(br, xi0, im0));
            re1 = hn::NegMulAdd(bi, xi1, hn::MulAdd(br, xr1, re1));
            im1 = hn::MulAdd(bi, xr1, hn::MulAdd(br, xi1, im1));
        }

        hn::StoreInterleaved2(re0, im0, d, ys + 2 * i);
        hn::StoreInterleaved2(re1, im1, d, ys + 2 * (i + lanes));
    }

    for (; i + lanes <= out_count; i += lanes) {
        auto re0 = hn::Zero(d);
        auto im0 = hn::Zero(d);
        for (usize u = 0; u < nb; ++u) {
            const auto br = hn::Set(d, b_rev[u].re);
            const auto bi = hn::Set(d, b_rev[u].im);
            hn::VFromD<decltype(d)> xr;
            hn::VFromD<decltype(d)> xi;
            hn::LoadInterleaved2(d, xs + 2 * (i + u), xr, xi);
            re0 = hn::NegMulAdd(bi, xi, hn::MulAdd(br, xr, re0));
            im0 = hn::MulAdd(bi, xr, hn::MulAdd(br, xi, im0));
        }
        hn::StoreInterleaved2(re0, im0, d, ys + 2 * i);
    }

    for (; i < out_count; ++i) {
        out[i] = DotComplexImpl<T>(b_rev, x_hist + i, nb);
    }
}

// ============================================================================
// 3. Complex Frequency-Domain Multiply-Accumulate (`acc += a * b`)
// ============================================================================

template <typename T>
void ComplexFmaImpl(const keel::Complex<T>* HWY_RESTRICT a,
                    const keel::Complex<T>* HWY_RESTRICT b, keel::Complex<T>* HWY_RESTRICT acc,
                    usize count) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    T* sacc = reinterpret_cast<T*>(acc);
    usize i = 0;
    for (; i + lanes <= count; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::VFromD<decltype(d)> cr;
        hn::VFromD<decltype(d)> ci;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        hn::LoadInterleaved2(d, sacc + 2 * i, cr, ci);
        cr = hn::NegMulAdd(ai, bi, hn::MulAdd(ar, br, cr));
        ci = hn::MulAdd(ai, br, hn::MulAdd(ar, bi, ci));
        hn::StoreInterleaved2(cr, ci, d, sacc + 2 * i);
    }
    for (; i < count; ++i) {
        acc[i].re += a[i].re * b[i].re - a[i].im * b[i].im;
        acc[i].im += a[i].re * b[i].im + a[i].im * b[i].re;
    }
}

f64 DotF64(const f64* h, const f64* x, usize len) { return DotRealImpl<f64>(h, x, len); }
f32 DotF32(const f32* h, const f32* x, usize len) { return DotRealImpl<f32>(h, x, len); }
c64 DotC64(const c64* h, const c64* x, usize len) { return DotComplexImpl<f64>(h, x, len); }
c32 DotC32(const c32* h, const c32* x, usize len) { return DotComplexImpl<f32>(h, x, len); }
c64 DotRC64(const f64* h, const c64* x, usize len) { return DotRealComplexImpl<f64>(h, x, len); }
c32 DotRC32(const f32* h, const c32* x, usize len) { return DotRealComplexImpl<f32>(h, x, len); }

void FirSteadyF64(const f64* b_rev, usize nb, const f64* x_hist, f64* out, usize out_count) {
    FirSteadyRealImpl<f64>(b_rev, nb, x_hist, out, out_count);
}
void FirSteadyF32(const f32* b_rev, usize nb, const f32* x_hist, f32* out, usize out_count) {
    FirSteadyRealImpl<f32>(b_rev, nb, x_hist, out, out_count);
}
void FirSteadyC64(const c64* b_rev, usize nb, const c64* x_hist, c64* out, usize out_count) {
    FirSteadyComplexImpl<f64>(b_rev, nb, x_hist, out, out_count);
}
void FirSteadyC32(const c32* b_rev, usize nb, const c32* x_hist, c32* out, usize out_count) {
    FirSteadyComplexImpl<f32>(b_rev, nb, x_hist, out, out_count);
}
void FirSteadyRC64(const f64* b_rev, usize nb, const c64* x_hist, c64* out, usize out_count) {
    FirSteadyRealComplexImpl<f64>(b_rev, nb, x_hist, out, out_count);
}
void FirSteadyRC32(const f32* b_rev, usize nb, const c32* x_hist, c32* out, usize out_count) {
    FirSteadyRealComplexImpl<f32>(b_rev, nb, x_hist, out, out_count);
}

void ComplexFmaC64(const c64* a, const c64* b, c64* acc, usize count) {
    ComplexFmaImpl<f64>(a, b, acc, count);
}
void ComplexFmaC32(const c32* a, const c32* b, c32* acc, usize count) {
    ComplexFmaImpl<f32>(a, b, acc, count);
}

} // namespace HWY_NAMESPACE
} // namespace stem::signal::internal
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace stem::signal::internal {

HWY_EXPORT(DotF64);
HWY_EXPORT(DotF32);
HWY_EXPORT(DotC64);
HWY_EXPORT(DotC32);
HWY_EXPORT(DotRC64);
HWY_EXPORT(DotRC32);
HWY_EXPORT(FirSteadyF64);
HWY_EXPORT(FirSteadyF32);
HWY_EXPORT(FirSteadyC64);
HWY_EXPORT(FirSteadyC32);
HWY_EXPORT(FirSteadyRC64);
HWY_EXPORT(FirSteadyRC32);
HWY_EXPORT(ComplexFmaC64);
HWY_EXPORT(ComplexFmaC32);

f64 dot_kernel(const f64* h, const f64* x, usize len) noexcept {
    return HWY_DYNAMIC_DISPATCH(DotF64)(h, x, len);
}

f32 dot_kernel(const f32* h, const f32* x, usize len) noexcept {
    return HWY_DYNAMIC_DISPATCH(DotF32)(h, x, len);
}

c64 dot_kernel(const c64* h, const c64* x, usize len) noexcept {
    return HWY_DYNAMIC_DISPATCH(DotC64)(h, x, len);
}

c32 dot_kernel(const c32* h, const c32* x, usize len) noexcept {
    return HWY_DYNAMIC_DISPATCH(DotC32)(h, x, len);
}

c64 dot_kernel(const f64* h, const c64* x, usize len) noexcept {
    return HWY_DYNAMIC_DISPATCH(DotRC64)(h, x, len);
}

c32 dot_kernel(const f32* h, const c32* x, usize len) noexcept {
    return HWY_DYNAMIC_DISPATCH(DotRC32)(h, x, len);
}

void fir_steady_kernel(const f64* b_rev, usize nb, const f64* x_hist, f64* out,
                       usize out_count) noexcept {
    HWY_DYNAMIC_DISPATCH(FirSteadyF64)(b_rev, nb, x_hist, out, out_count);
}

void fir_steady_kernel(const f32* b_rev, usize nb, const f32* x_hist, f32* out,
                       usize out_count) noexcept {
    HWY_DYNAMIC_DISPATCH(FirSteadyF32)(b_rev, nb, x_hist, out, out_count);
}

void fir_steady_kernel(const c64* b_rev, usize nb, const c64* x_hist, c64* out,
                       usize out_count) noexcept {
    HWY_DYNAMIC_DISPATCH(FirSteadyC64)(b_rev, nb, x_hist, out, out_count);
}

void fir_steady_kernel(const c32* b_rev, usize nb, const c32* x_hist, c32* out,
                       usize out_count) noexcept {
    HWY_DYNAMIC_DISPATCH(FirSteadyC32)(b_rev, nb, x_hist, out, out_count);
}

void fir_steady_kernel(const f64* b_rev, usize nb, const c64* x_hist, c64* out,
                       usize out_count) noexcept {
    HWY_DYNAMIC_DISPATCH(FirSteadyRC64)(b_rev, nb, x_hist, out, out_count);
}

void fir_steady_kernel(const f32* b_rev, usize nb, const c32* x_hist, c32* out,
                       usize out_count) noexcept {
    HWY_DYNAMIC_DISPATCH(FirSteadyRC32)(b_rev, nb, x_hist, out, out_count);
}

void complex_fma_kernel(const c64* a, const c64* b, c64* acc, usize count) noexcept {
    HWY_DYNAMIC_DISPATCH(ComplexFmaC64)(a, b, acc, count);
}

void complex_fma_kernel(const c32* a, const c32* b, c32* acc, usize count) noexcept {
    HWY_DYNAMIC_DISPATCH(ComplexFmaC32)(a, b, acc, count);
}

} // namespace stem::signal::internal

#endif // HWY_ONCE
