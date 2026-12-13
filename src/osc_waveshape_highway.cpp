#include "stem/signal.h"
#include "signal_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "osc_waveshape_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/math/math-inl.h>

HWY_BEFORE_NAMESPACE();
namespace stem::signal::internal {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;
using keel::as;
using keel::f32;
using keel::f64;
using keel::kPi;
using keel::u32;
using keel::usize;

// ============================================================================
// 1. Phasor & Quadrature Oscillator Block Kernels
// ============================================================================

template <typename T>
void PhasorFillImpl(f64& phase_io, f64 inc, T* HWY_RESTRICT out, usize n) noexcept {
    if (n == 0) return;
    const hn::CappedTag<T, 16> d;
    const usize lanes = hn::Lanes(d);
    f64 ph = phase_io;
    usize i = 0;

    if (lanes > 1 && n >= lanes) {
        alignas(64) T lane_offs[16]{};
        for (usize k = 0; k < lanes; ++k) {
            f64 off = as<f64>(k) * inc;
            off -= keel::floor(off);
            lane_offs[k] = as<T>(off);
        }
        const auto v_offs = hn::Load(d, lane_offs);
        const auto v_one = hn::Set(d, as<T>(1));
        const f64 block_inc = as<f64>(lanes) * inc;

        for (; i + lanes <= n; i += lanes) {
            auto v = hn::Add(hn::Set(d, as<T>(ph)), v_offs);
            v = hn::Sub(v, hn::Floor(v));
            v = hn::IfThenZeroElse(hn::Ge(v, v_one), v);
            hn::StoreU(v, d, out + i);
            ph += block_inc;
            ph -= keel::floor(ph);
        }
    }

    for (; i < n; ++i) {
        T val = as<T>(ph);
        if (val >= as<T>(1)) val = as<T>(0);
        out[i] = val;
        ph += inc;
        ph -= keel::floor(ph);
    }
    phase_io = ph;
}

template <typename T>
void OscQuadImpl(f64& re_io, f64& im_io, f64 dphi, f64 step_re, f64 step_im, T* sin_out,
                 T* cos_out, usize n, u32 mode) noexcept {
    if (n == 0) return;
    keel::unused(dphi);
    const hn::CappedTag<T, 16> d;
    const usize lanes = hn::Lanes(d);
    f64 cr = re_io;
    f64 ci = im_io;
    usize i = 0;

    if (lanes > 1 && n >= lanes) {
        // Build [cos(k*dphi), sin(k*dphi)] for k = 0..lanes-1 and M-step rotation purely
        // by coupled complex multiplication (zero trig calls!).
        alignas(64) T c_tab[16]{};
        alignas(64) T s_tab[16]{};
        f64 wr = 1.0;
        f64 wi = 0.0;
        for (usize k = 0; k < lanes; ++k) {
            c_tab[k] = as<T>(wr);
            s_tab[k] = as<T>(wi);
            const f64 nwr = wr * step_re - wi * step_im;
            const f64 nwi = wr * step_im + wi * step_re;
            wr = nwr;
            wi = nwi;
        }
        // Stabilize M-step rotor to unit circle
        const f64 w_inv = 0.5 * (3.0 - (wr * wr + wi * wi));
        const f64 blk_re = wr * w_inv;
        const f64 blk_im = wi * w_inv;

        const auto vc_off = hn::Load(d, c_tab);
        const auto vs_off = hn::Load(d, s_tab);

        usize blk_cnt = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto v_cr = hn::Set(d, as<T>(cr));
            const auto v_ci = hn::Set(d, as<T>(ci));

            if (mode == 0u) {
                const auto vs = hn::MulAdd(v_ci, vc_off, hn::Mul(v_cr, vs_off));
                hn::StoreU(vs, d, sin_out + i);
            } else if (mode == 1u) {
                const auto vc = hn::NegMulAdd(v_ci, vs_off, hn::Mul(v_cr, vc_off));
                hn::StoreU(vc, d, cos_out + i);
            } else if (mode == 2u) {
                const auto vs = hn::MulAdd(v_ci, vc_off, hn::Mul(v_cr, vs_off));
                const auto vc = hn::NegMulAdd(v_ci, vs_off, hn::Mul(v_cr, vc_off));
                hn::StoreU(vs, d, sin_out + i);
                hn::StoreU(vc, d, cos_out + i);
            } else {
                const auto vc = hn::NegMulAdd(v_ci, vs_off, hn::Mul(v_cr, vc_off));
                const auto vs = hn::MulAdd(v_ci, vc_off, hn::Mul(v_cr, vs_off));
                hn::StoreInterleaved2(vc, vs, d, sin_out + 2 * i);
            }

            const f64 ncr = cr * blk_re - ci * blk_im;
            const f64 nci = cr * blk_im + ci * blk_re;
            cr = ncr;
            ci = nci;
            ++blk_cnt;
            if ((blk_cnt & usize{31}) == 0) {
                const f64 inv = 0.5 * (3.0 - (cr * cr + ci * ci));
                cr *= inv;
                ci *= inv;
            }
        }
    }

    for (; i < n; ++i) {
        if (mode == 0u) {
            sin_out[i] = as<T>(ci);
        } else if (mode == 1u) {
            cos_out[i] = as<T>(cr);
        } else if (mode == 2u) {
            sin_out[i] = as<T>(ci);
            cos_out[i] = as<T>(cr);
        } else {
            sin_out[2 * i + 0] = as<T>(cr);
            sin_out[2 * i + 1] = as<T>(ci);
        }
        const f64 ncr = cr * step_re - ci * step_im;
        const f64 nci = cr * step_im + ci * step_re;
        cr = ncr;
        ci = nci;
    }

    const f64 inv = 0.5 * (3.0 - (cr * cr + ci * ci));
    re_io = cr * inv;
    im_io = ci * inv;
}

// ============================================================================
// 2. Nonlinear Waveshaping Slice Kernels
// ============================================================================

template <typename T>
void HardClipImpl(const T* x, T limit, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_hi = hn::Set(d, limit);
    const auto v_lo = hn::Set(d, -limit);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto vc = hn::Min(hn::Max(vx, v_lo), v_hi);
        hn::StoreU(hn::IfThenElse(hn::IsNaN(vx), vx, vc), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = waveshape_hard_clip(x[i], limit);
    }
}

template <typename T>
void SoftClipImpl(const T* x, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_one = hn::Set(d, as<T>(1));
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto ax = hn::Abs(vx);
        auto vr = hn::Div(vx, hn::Add(v_one, ax));
        vr = hn::IfThenElse(hn::IsInf(vx), hn::CopySign(v_one, vx), vr);
        vr = hn::IfThenElse(hn::IsNaN(vx), vx, vr);
        hn::StoreU(vr, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = waveshape_soft_clip(x[i]);
    }
}

template <typename T>
void TanhShapeImpl(const T* x, T drive, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_drive = hn::Set(d, drive);
    const auto v_one = hn::Set(d, as<T>(1));
    constexpr T kSat = keel::IsSame<T, f32> ? as<T>(12.0f) : as<T>(20.0);
    const auto v_sat = hn::Set(d, kSat);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto u = hn::Mul(vx, v_drive);
        const auto au = hn::Abs(u);
        const auto uc = hn::Min(hn::Max(u, hn::Neg(v_sat)), v_sat);
        auto vr = hn::Tanh(d, uc);
        vr = hn::IfThenElse(hn::Ge(au, v_sat), hn::CopySign(v_one, u), vr);
        vr = hn::IfThenElse(hn::IsNaN(u), u, vr);
        hn::StoreU(vr, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = waveshape_tanh(x[i], drive);
    }
}

template <typename T>
void AtanShapeImpl(const T* x, T drive, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_drive = hn::Set(d, drive);
    const auto v_one = hn::Set(d, as<T>(1));
    const auto v_scale = hn::Set(d, as<T>(2.0 / kPi));
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto u = hn::Mul(vx, v_drive);
        auto vr = hn::Mul(v_scale, hn::Atan(d, u));
        vr = hn::IfThenElse(hn::IsInf(u), hn::CopySign(v_one, u), vr);
        vr = hn::IfThenElse(hn::IsNaN(u), u, vr);
        hn::StoreU(vr, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = waveshape_atan(x[i], drive);
    }
}

template <typename T>
void CubicShapeImpl(const T* x, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_one = hn::Set(d, as<T>(1));
    const auto v_neg_one = hn::Set(d, as<T>(-1));
    const auto v_neg_third = hn::Set(d, as<T>(-1.0 / 3.0));
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto xc = hn::Min(hn::Max(vx, v_neg_one), v_one);
        const auto xc2 = hn::Mul(xc, xc);
        const auto vr = hn::Mul(xc, hn::MulAdd(xc2, v_neg_third, v_one));
        hn::StoreU(hn::IfThenElse(hn::IsNaN(vx), vx, vr), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = waveshape_cubic(x[i]);
    }
}

void PhasorFillF64(f64& phase, f64 inc, f64* out, usize n) {
    PhasorFillImpl<f64>(phase, inc, out, n);
}
void PhasorFillF32(f64& phase, f64 inc, f32* out, usize n) {
    PhasorFillImpl<f32>(phase, inc, out, n);
}

void OscQuadF64(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f64* sin_out, f64* cos_out,
                usize n, u32 mode) {
    OscQuadImpl<f64>(re, im, dphi, step_re, step_im, sin_out, cos_out, n, mode);
}
void OscQuadF32(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f32* sin_out, f32* cos_out,
                usize n, u32 mode) {
    OscQuadImpl<f32>(re, im, dphi, step_re, step_im, sin_out, cos_out, n, mode);
}

void HardClipF64(const f64* x, f64 limit, f64* out, usize n) { HardClipImpl<f64>(x, limit, out, n); }
void HardClipF32(const f32* x, f32 limit, f32* out, usize n) { HardClipImpl<f32>(x, limit, out, n); }
void SoftClipF64(const f64* x, f64* out, usize n) { SoftClipImpl<f64>(x, out, n); }
void SoftClipF32(const f32* x, f32* out, usize n) { SoftClipImpl<f32>(x, out, n); }
void TanhShapeF64(const f64* x, f64 drive, f64* out, usize n) {
    TanhShapeImpl<f64>(x, drive, out, n);
}
void TanhShapeF32(const f32* x, f32 drive, f32* out, usize n) {
    TanhShapeImpl<f32>(x, drive, out, n);
}
void AtanShapeF64(const f64* x, f64 drive, f64* out, usize n) {
    AtanShapeImpl<f64>(x, drive, out, n);
}
void AtanShapeF32(const f32* x, f32 drive, f32* out, usize n) {
    AtanShapeImpl<f32>(x, drive, out, n);
}
void CubicShapeF64(const f64* x, f64* out, usize n) { CubicShapeImpl<f64>(x, out, n); }
void CubicShapeF32(const f32* x, f32* out, usize n) { CubicShapeImpl<f32>(x, out, n); }

} // namespace HWY_NAMESPACE
} // namespace stem::signal::internal
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace stem::signal::internal {

HWY_EXPORT(PhasorFillF64);
HWY_EXPORT(PhasorFillF32);
HWY_EXPORT(OscQuadF64);
HWY_EXPORT(OscQuadF32);
HWY_EXPORT(HardClipF64);
HWY_EXPORT(HardClipF32);
HWY_EXPORT(SoftClipF64);
HWY_EXPORT(SoftClipF32);
HWY_EXPORT(TanhShapeF64);
HWY_EXPORT(TanhShapeF32);
HWY_EXPORT(AtanShapeF64);
HWY_EXPORT(AtanShapeF32);
HWY_EXPORT(CubicShapeF64);
HWY_EXPORT(CubicShapeF32);

void phasor_fill_kernel(f64& phase, f64 inc, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(PhasorFillF64)(phase, inc, out, n);
}

void phasor_fill_kernel(f64& phase, f64 inc, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(PhasorFillF32)(phase, inc, out, n);
}

void osc_quad_kernel(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f64* sin_out,
                     f64* cos_out, usize n, u32 mode) noexcept {
    HWY_DYNAMIC_DISPATCH(OscQuadF64)(re, im, dphi, step_re, step_im, sin_out, cos_out, n, mode);
}

void osc_quad_kernel(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f32* sin_out,
                     f32* cos_out, usize n, u32 mode) noexcept {
    HWY_DYNAMIC_DISPATCH(OscQuadF32)(re, im, dphi, step_re, step_im, sin_out, cos_out, n, mode);
}

void waveshape_hard_clip_kernel(const f64* x, f64 limit, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(HardClipF64)(x, limit, out, n);
}

void waveshape_hard_clip_kernel(const f32* x, f32 limit, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(HardClipF32)(x, limit, out, n);
}

void waveshape_soft_clip_kernel(const f64* x, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(SoftClipF64)(x, out, n);
}

void waveshape_soft_clip_kernel(const f32* x, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(SoftClipF32)(x, out, n);
}

void waveshape_tanh_kernel(const f64* x, f64 drive, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(TanhShapeF64)(x, drive, out, n);
}

void waveshape_tanh_kernel(const f32* x, f32 drive, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(TanhShapeF32)(x, drive, out, n);
}

void waveshape_atan_kernel(const f64* x, f64 drive, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(AtanShapeF64)(x, drive, out, n);
}

void waveshape_atan_kernel(const f32* x, f32 drive, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(AtanShapeF32)(x, drive, out, n);
}

void waveshape_cubic_kernel(const f64* x, f64* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(CubicShapeF64)(x, out, n);
}

void waveshape_cubic_kernel(const f32* x, f32* out, usize n) noexcept {
    HWY_DYNAMIC_DISPATCH(CubicShapeF32)(x, out, n);
}

} // namespace stem::signal::internal

#endif // HWY_ONCE
