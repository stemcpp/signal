#include "stem/signal.h"
#include "signal_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "sos_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace stem::signal::internal {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;
using keel::as;
using keel::f32;
using keel::f64;
using keel::usize;

template <typename T>
usize BiquadSimdLanesImpl() noexcept {
    const hn::CappedTag<T, 16> d;
    return hn::Lanes(d);
}

template <typename T>
void BiquadSectionRunImpl(const BiquadBlockSection<T>& sec, const T* x, T* y, usize n, T& s1_io,
                          T& s2_io, T out_scale) noexcept {
    using D = hn::CappedTag<T, 16>;
    const D d;
    const usize lanes = hn::Lanes(d);
    const bool has_scale = (out_scale != as<T>(1));
    T s1 = s1_io;
    T s2 = s2_io;
    usize i = 0;

    if (sec.block_lanes == lanes) {
        if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(D()) == 4) {
            const auto vm00 = hn::LoadU(d, sec.m00);
            const auto vm01 = hn::LoadU(d, sec.m01);
            const auto vc0 = hn::LoadU(d, sec.toeplitz_cols[0]);
            const auto vc1 = hn::LoadU(d, sec.toeplitz_cols[1]);
            const auto vc2 = hn::LoadU(d, sec.toeplitz_cols[2]);
            const auto vc3 = hn::LoadU(d, sec.toeplitz_cols[3]);
            const auto vscale = hn::Set(d, out_scale);

            const T u1_0 = sec.u1[0];
            const T u1_1 = sec.u1[1];
            const T u1_2 = sec.u1[2];
            const T u1_3 = sec.u1[3];
            const T u2_0 = sec.u2[0];
            const T u2_1 = sec.u2[1];
            const T u2_2 = sec.u2[2];
            const T u2_3 = sec.u2[3];
            const T r00 = sec.r00;
            const T r01 = sec.r01;
            const T r10 = sec.r10;
            const T r11 = sec.r11;

            for (; i + 4 <= n; i += 4) {
                const T x0 = x[i + 0];
                const T x1 = x[i + 1];
                const T x2 = x[i + 2];
                const T x3 = x[i + 3];

                auto vd = hn::Mul(vc0, hn::Set(d, x0));
                vd = hn::MulAdd(vc1, hn::Set(d, x1), vd);
                vd = hn::MulAdd(vc2, hn::Set(d, x2), vd);
                vd = hn::MulAdd(vc3, hn::Set(d, x3), vd);

                const T p1 = (u1_0 * x0 + u1_1 * x1) + (u1_2 * x2 + u1_3 * x3);
                const T p2 = (u2_0 * x0 + u2_1 * x1) + (u2_2 * x2 + u2_3 * x3);

                auto vy = hn::MulAdd(vm00, hn::Set(d, s1), hn::MulAdd(vm01, hn::Set(d, s2), vd));
                if (has_scale) {
                    vy = hn::Mul(vy, vscale);
                }
                hn::StoreU(vy, d, y + i);

                const T ns1 = (r00 * s1 + r01 * s2) + p1;
                const T ns2 = (r10 * s1 + r11 * s2) + p2;
                s1 = ns1;
                s2 = ns2;
            }
        } else if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(D()) == 8) {
            const auto vm00 = hn::LoadU(d, sec.m00);
            const auto vm01 = hn::LoadU(d, sec.m01);
            const auto vc0 = hn::LoadU(d, sec.toeplitz_cols[0]);
            const auto vc1 = hn::LoadU(d, sec.toeplitz_cols[1]);
            const auto vc2 = hn::LoadU(d, sec.toeplitz_cols[2]);
            const auto vc3 = hn::LoadU(d, sec.toeplitz_cols[3]);
            const auto vc4 = hn::LoadU(d, sec.toeplitz_cols[4]);
            const auto vc5 = hn::LoadU(d, sec.toeplitz_cols[5]);
            const auto vc6 = hn::LoadU(d, sec.toeplitz_cols[6]);
            const auto vc7 = hn::LoadU(d, sec.toeplitz_cols[7]);
            const auto vu1 = hn::LoadU(d, sec.u1);
            const auto vu2 = hn::LoadU(d, sec.u2);
            const auto vscale = hn::Set(d, out_scale);
            const T r00 = sec.r00;
            const T r01 = sec.r01;
            const T r10 = sec.r10;
            const T r11 = sec.r11;

            for (; i + 8 <= n; i += 8) {
                const T x0 = x[i + 0];
                const T x1 = x[i + 1];
                const T x2 = x[i + 2];
                const T x3 = x[i + 3];
                const T x4 = x[i + 4];
                const T x5 = x[i + 5];
                const T x6 = x[i + 6];
                const T x7 = x[i + 7];
                const auto vx = hn::LoadU(d, x + i);

                auto vd0 = hn::Mul(vc0, hn::Set(d, x0));
                auto vd1 = hn::Mul(vc1, hn::Set(d, x1));
                vd0 = hn::MulAdd(vc2, hn::Set(d, x2), vd0);
                vd1 = hn::MulAdd(vc3, hn::Set(d, x3), vd1);
                vd0 = hn::MulAdd(vc4, hn::Set(d, x4), vd0);
                vd1 = hn::MulAdd(vc5, hn::Set(d, x5), vd1);
                vd0 = hn::MulAdd(vc6, hn::Set(d, x6), vd0);
                vd1 = hn::MulAdd(vc7, hn::Set(d, x7), vd1);
                const auto vd = hn::Add(vd0, vd1);

                const T p1 = hn::ReduceSum(d, hn::Mul(vu1, vx));
                const T p2 = hn::ReduceSum(d, hn::Mul(vu2, vx));

                auto vy = hn::MulAdd(vm00, hn::Set(d, s1), hn::MulAdd(vm01, hn::Set(d, s2), vd));
                if (has_scale) {
                    vy = hn::Mul(vy, vscale);
                }
                hn::StoreU(vy, d, y + i);

                const T ns1 = (r00 * s1 + r01 * s2) + p1;
                const T ns2 = (r10 * s1 + r11 * s2) + p2;
                s1 = ns1;
                s2 = ns2;
            }
        } else if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(D()) == 2) {
            const auto vm00 = hn::LoadU(d, sec.m00);
            const auto vm01 = hn::LoadU(d, sec.m01);
            const auto vc0 = hn::LoadU(d, sec.toeplitz_cols[0]);
            const auto vc1 = hn::LoadU(d, sec.toeplitz_cols[1]);
            const auto vscale = hn::Set(d, out_scale);
            const T u1_0 = sec.u1[0];
            const T u1_1 = sec.u1[1];
            const T u2_0 = sec.u2[0];
            const T u2_1 = sec.u2[1];
            const T r00 = sec.r00;
            const T r01 = sec.r01;
            const T r10 = sec.r10;
            const T r11 = sec.r11;

            for (; i + 2 <= n; i += 2) {
                const T x0 = x[i + 0];
                const T x1 = x[i + 1];
                const auto vd = hn::MulAdd(vc1, hn::Set(d, x1), hn::Mul(vc0, hn::Set(d, x0)));
                const T p1 = u1_0 * x0 + u1_1 * x1;
                const T p2 = u2_0 * x0 + u2_1 * x1;
                auto vy = hn::MulAdd(vm00, hn::Set(d, s1), hn::MulAdd(vm01, hn::Set(d, s2), vd));
                if (has_scale) {
                    vy = hn::Mul(vy, vscale);
                }
                hn::StoreU(vy, d, y + i);
                const T ns1 = (r00 * s1 + r01 * s2) + p1;
                const T ns2 = (r10 * s1 + r11 * s2) + p2;
                s1 = ns1;
                s2 = ns2;
            }
        } else if constexpr (HWY_HAVE_SCALABLE || hn::MaxLanes(D()) >= 16) {
            const auto vm00 = hn::LoadU(d, sec.m00);
            const auto vm01 = hn::LoadU(d, sec.m01);
            const auto vu1 = hn::LoadU(d, sec.u1);
            const auto vu2 = hn::LoadU(d, sec.u2);
            const auto vscale = hn::Set(d, out_scale);
            const T r00 = sec.r00;
            const T r01 = sec.r01;
            const T r10 = sec.r10;
            const T r11 = sec.r11;

            for (; i + lanes <= n; i += lanes) {
                const auto vx = hn::LoadU(d, x + i);
                auto vd = hn::Zero(d);
                for (usize j = 0; j < lanes; ++j) {
                    vd = hn::MulAdd(hn::LoadU(d, sec.toeplitz_cols[j]), hn::Set(d, x[i + j]), vd);
                }
                const T p1 = hn::ReduceSum(d, hn::Mul(vu1, vx));
                const T p2 = hn::ReduceSum(d, hn::Mul(vu2, vx));
                auto vy = hn::MulAdd(vm00, hn::Set(d, s1), hn::MulAdd(vm01, hn::Set(d, s2), vd));
                if (has_scale) {
                    vy = hn::Mul(vy, vscale);
                }
                hn::StoreU(vy, d, y + i);
                const T ns1 = (r00 * s1 + r01 * s2) + p1;
                const T ns2 = (r10 * s1 + r11 * s2) + p2;
                s1 = ns1;
                s2 = ns2;
            }
        }
    }

    // Exact scalar DF2T tail (and M == 1 fallback)
    const T b0 = sec.b0;
    const T b1 = sec.b1;
    const T b2 = sec.b2;
    const T a1 = sec.a1;
    const T a2 = sec.a2;
    for (; i < n; ++i) {
        const T xi = x[i];
        const T yi = b0 * xi + s1;
        s1 = b1 * xi - a1 * yi + s2;
        s2 = b2 * xi - a2 * yi;
        y[i] = has_scale ? (yi * out_scale) : yi;
    }

    s1_io = s1;
    s2_io = s2;
}

usize BiquadSimdLanesF64() { return BiquadSimdLanesImpl<f64>(); }
usize BiquadSimdLanesF32() { return BiquadSimdLanesImpl<f32>(); }
void BiquadSectionRunF64(const BiquadBlockSection<f64>& sec, const f64* x, f64* y, usize n,
                         f64& s1, f64& s2, f64 out_scale) {
    BiquadSectionRunImpl<f64>(sec, x, y, n, s1, s2, out_scale);
}
void BiquadSectionRunF32(const BiquadBlockSection<f32>& sec, const f32* x, f32* y, usize n,
                         f32& s1, f32& s2, f32 out_scale) {
    BiquadSectionRunImpl<f32>(sec, x, y, n, s1, s2, out_scale);
}

} // namespace HWY_NAMESPACE
} // namespace stem::signal::internal
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace stem::signal::internal {

HWY_EXPORT(BiquadSimdLanesF64);
HWY_EXPORT(BiquadSimdLanesF32);
HWY_EXPORT(BiquadSectionRunF64);
HWY_EXPORT(BiquadSectionRunF32);

usize biquad_simd_lanes_f64() noexcept { return HWY_DYNAMIC_DISPATCH(BiquadSimdLanesF64)(); }

usize biquad_simd_lanes_f32() noexcept { return HWY_DYNAMIC_DISPATCH(BiquadSimdLanesF32)(); }

void biquad_section_run(const BiquadBlockSection<f64>& sec, const f64* x, f64* y, usize n, f64& s1,
                        f64& s2, f64 out_scale) noexcept {
    HWY_DYNAMIC_DISPATCH(BiquadSectionRunF64)(sec, x, y, n, s1, s2, out_scale);
}

void biquad_section_run(const BiquadBlockSection<f32>& sec, const f32* x, f32* y, usize n, f32& s1,
                        f32& s2, f32 out_scale) noexcept {
    HWY_DYNAMIC_DISPATCH(BiquadSectionRunF32)(sec, x, y, n, s1, s2, out_scale);
}

} // namespace stem::signal::internal

#endif // HWY_ONCE
