#include "stem/signal.h"
#include "signal_internal.h"

#include "keel/math.h"

using namespace keel;

namespace stem::signal::internal {

namespace {

template <typename SampleT, typename TapT>
SampleT scalar_dot(const TapT* h, const SampleT* x, usize len) noexcept {
    SampleT acc{};
    for (usize u = 0; u < len; ++u) {
        acc += x[u] * h[u];
    }
    return acc;
}

template <typename SampleT, typename TapT>
void scalar_fir_steady(const TapT* b_rev, usize nb, const SampleT* x_hist, SampleT* out,
                       usize out_count) noexcept {
    for (usize i = 0; i < out_count; ++i) {
        out[i] = scalar_dot<SampleT, TapT>(b_rev, x_hist + i, nb);
    }
}

template <typename T>
void scalar_biquad_run(const BiquadBlockSection<T>& sec, const T* x, T* y, usize n, T& s1_io,
                       T& s2_io, T out_scale) noexcept {
    const bool has_scale = (out_scale != as<T>(1));
    T s1 = s1_io;
    T s2 = s2_io;
    const T b0 = sec.b0;
    const T b1 = sec.b1;
    const T b2 = sec.b2;
    const T a1 = sec.a1;
    const T a2 = sec.a2;
    for (usize i = 0; i < n; ++i) {
        const T xi = x[i];
        const T yi = b0 * xi + s1;
        s1 = b1 * xi - a1 * yi + s2;
        s2 = b2 * xi - a2 * yi;
        y[i] = has_scale ? (yi * out_scale) : yi;
    }
    s1_io = s1;
    s2_io = s2;
}

template <typename T>
void scalar_phasor_fill(f64& phase, f64 inc, T* out, usize n) noexcept {
    f64 ph = phase;
    for (usize i = 0; i < n; ++i) {
        T val = as<T>(ph);
        if (val >= as<T>(1)) val = as<T>(0);
        out[i] = val;
        ph += inc;
        ph -= keel::floor(ph);
    }
    phase = ph;
}

template <typename T>
void scalar_osc_quad(f64& re, f64& im, f64 step_re, f64 step_im, T* sin_out, T* cos_out, usize n,
                     u32 mode) noexcept {
    f64 cr = re;
    f64 ci = im;
    for (usize i = 0; i < n; ++i) {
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
        if (((i + 1) & usize{255}) == 0) {
            const f64 inv = 0.5 * (3.0 - (cr * cr + ci * ci));
            cr *= inv;
            ci *= inv;
        }
    }
    const f64 inv = 0.5 * (3.0 - (cr * cr + ci * ci));
    re = cr * inv;
    im = ci * inv;
}

} // namespace

usize biquad_simd_lanes_f64() noexcept { return 1; }
usize biquad_simd_lanes_f32() noexcept { return 1; }

void biquad_section_run(const BiquadBlockSection<f64>& sec, const f64* x, f64* y, usize n, f64& s1,
                        f64& s2, f64 out_scale) noexcept {
    scalar_biquad_run(sec, x, y, n, s1, s2, out_scale);
}

void biquad_section_run(const BiquadBlockSection<f32>& sec, const f32* x, f32* y, usize n, f32& s1,
                        f32& s2, f32 out_scale) noexcept {
    scalar_biquad_run(sec, x, y, n, s1, s2, out_scale);
}

f64 dot_kernel(const f64* h, const f64* x, usize len) noexcept { return scalar_dot(h, x, len); }
f32 dot_kernel(const f32* h, const f32* x, usize len) noexcept { return scalar_dot(h, x, len); }
c64 dot_kernel(const c64* h, const c64* x, usize len) noexcept { return scalar_dot(h, x, len); }
c32 dot_kernel(const c32* h, const c32* x, usize len) noexcept { return scalar_dot(h, x, len); }
c64 dot_kernel(const f64* h, const c64* x, usize len) noexcept { return scalar_dot(h, x, len); }
c32 dot_kernel(const f32* h, const c32* x, usize len) noexcept { return scalar_dot(h, x, len); }

void fir_steady_kernel(const f64* b_rev, usize nb, const f64* x_hist, f64* out,
                       usize out_count) noexcept {
    scalar_fir_steady(b_rev, nb, x_hist, out, out_count);
}
void fir_steady_kernel(const f32* b_rev, usize nb, const f32* x_hist, f32* out,
                       usize out_count) noexcept {
    scalar_fir_steady(b_rev, nb, x_hist, out, out_count);
}
void fir_steady_kernel(const c64* b_rev, usize nb, const c64* x_hist, c64* out,
                       usize out_count) noexcept {
    scalar_fir_steady(b_rev, nb, x_hist, out, out_count);
}
void fir_steady_kernel(const c32* b_rev, usize nb, const c32* x_hist, c32* out,
                       usize out_count) noexcept {
    scalar_fir_steady(b_rev, nb, x_hist, out, out_count);
}
void fir_steady_kernel(const f64* b_rev, usize nb, const c64* x_hist, c64* out,
                       usize out_count) noexcept {
    scalar_fir_steady(b_rev, nb, x_hist, out, out_count);
}
void fir_steady_kernel(const f32* b_rev, usize nb, const c32* x_hist, c32* out,
                       usize out_count) noexcept {
    scalar_fir_steady(b_rev, nb, x_hist, out, out_count);
}

void complex_fma_kernel(const c64* a, const c64* b, c64* acc, usize count) noexcept {
    for (usize i = 0; i < count; ++i) {
        acc[i] += a[i] * b[i];
    }
}

void complex_fma_kernel(const c32* a, const c32* b, c32* acc, usize count) noexcept {
    for (usize i = 0; i < count; ++i) {
        acc[i] += a[i] * b[i];
    }
}

void phasor_fill_kernel(f64& phase, f64 inc, f64* out, usize n) noexcept {
    scalar_phasor_fill(phase, inc, out, n);
}
void phasor_fill_kernel(f64& phase, f64 inc, f32* out, usize n) noexcept {
    scalar_phasor_fill(phase, inc, out, n);
}

void osc_quad_kernel(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f64* sin_out,
                     f64* cos_out, usize n, u32 mode) noexcept {
    keel::unused(dphi);
    scalar_osc_quad(re, im, step_re, step_im, sin_out, cos_out, n, mode);
}
void osc_quad_kernel(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f32* sin_out,
                     f32* cos_out, usize n, u32 mode) noexcept {
    keel::unused(dphi);
    scalar_osc_quad(re, im, step_re, step_im, sin_out, cos_out, n, mode);
}

void waveshape_hard_clip_kernel(const f64* x, f64 limit, f64* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_hard_clip(x[i], limit);
}
void waveshape_hard_clip_kernel(const f32* x, f32 limit, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_hard_clip(x[i], limit);
}
void waveshape_soft_clip_kernel(const f64* x, f64* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_soft_clip(x[i]);
}
void waveshape_soft_clip_kernel(const f32* x, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_soft_clip(x[i]);
}
void waveshape_tanh_kernel(const f64* x, f64 drive, f64* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_tanh(x[i], drive);
}
void waveshape_tanh_kernel(const f32* x, f32 drive, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_tanh(x[i], drive);
}
void waveshape_atan_kernel(const f64* x, f64 drive, f64* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_atan(x[i], drive);
}
void waveshape_atan_kernel(const f32* x, f32 drive, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_atan(x[i], drive);
}
void waveshape_cubic_kernel(const f64* x, f64* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_cubic(x[i]);
}
void waveshape_cubic_kernel(const f32* x, f32* out, usize n) noexcept {
    for (usize i = 0; i < n; ++i) out[i] = waveshape_cubic(x[i]);
}

} // namespace stem::signal::internal
