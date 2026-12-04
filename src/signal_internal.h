#pragma once

#include "stem/signal.h"

namespace stem::signal::internal {

// ============================================================================
// Internal SIMD / Portable Kernel Entrypoints
// Implemented by `fir_highway.cpp`, `sos_highway.cpp`, `osc_waveshape_highway.cpp`
// when `STEM_SIGNAL_WITH_HIGHWAY` is enabled, or `signal_portable.cpp` otherwise.
// ============================================================================

// Pre-baked 2x2 Block State-Space representation of one normalized biquad section (`a0 = 1`)
// for up to `M <= 16` SIMD lanes (`hn::CappedTag<T, 16>`).
template <typename T>
struct BiquadBlockSection {
    T toeplitz_cols[16][16]{}; // column `j` has `h[k - j]` for `k >= j`, 0 otherwise
    T m00[16]{};               // (A^k)_{00} for k = 0..M-1
    T m01[16]{};               // (A^k)_{01} for k = 0..M-1
    T u1[16]{};                // (A^{M-1-j} B)_0 for j = 0..M-1
    T u2[16]{};                // (A^{M-1-j} B)_1 for j = 0..M-1
    T r00 = keel::as<T>(1);    // (A^M)_{00}
    T r01 = keel::as<T>(0);    // (A^M)_{01}
    T r10 = keel::as<T>(0);    // (A^M)_{10}
    T r11 = keel::as<T>(1);    // (A^M)_{11}
    T b0 = keel::as<T>(1);
    T b1 = keel::as<T>(0);
    T b2 = keel::as<T>(0);
    T a1 = keel::as<T>(0);
    T a2 = keel::as<T>(0);
    usize block_lanes = 1;
};

// Queries the active runtime SIMD block lane count (`1..16`) used by `BiquadBlockSection<T>`.
usize biquad_simd_lanes_f64() noexcept;
usize biquad_simd_lanes_f32() noexcept;

template <typename T>
inline void init_biquad_block_section(BiquadBlockSection<T>& sec, T b0, T b1, T b2, T a1, T a2,
                                      usize lanes) noexcept {
    keel::mem_zero(&sec, sizeof(sec));
    const usize m_lanes = keel::clamp<usize>(lanes, usize{1}, usize{16});
    sec.b0 = b0;
    sec.b1 = b1;
    sec.b2 = b2;
    sec.a1 = a1;
    sec.a2 = a2;
    sec.block_lanes = m_lanes;

    // Compute in f64 for maximum accuracy of A^k powers, then store as T.
    const f64 fb0 = keel::as<f64>(b0);
    const f64 fb1 = keel::as<f64>(b1);
    const f64 fb2 = keel::as<f64>(b2);
    const f64 fa1 = keel::as<f64>(a1);
    const f64 fa2 = keel::as<f64>(a2);
    const f64 c1 = fb1 - fa1 * fb0;
    const f64 c2 = fb2 - fa2 * fb0;

    f64 mk00[17]{};
    f64 mk01[17]{};
    f64 mk10[17]{};
    f64 mk11[17]{};
    mk00[0] = 1.0;
    mk01[0] = 0.0;
    mk10[0] = 0.0;
    mk11[0] = 1.0;
    for (usize k = 0; k < m_lanes; ++k) {
        mk00[k + 1] = -fa1 * mk00[k] + mk10[k];
        mk01[k + 1] = -fa1 * mk01[k] + mk11[k];
        mk10[k + 1] = -fa2 * mk00[k];
        mk11[k + 1] = -fa2 * mk01[k];
    }

    f64 v0[16]{};
    f64 v1[16]{};
    for (usize m = 0; m < m_lanes; ++m) {
        v0[m] = mk00[m] * c1 + mk01[m] * c2;
        v1[m] = mk10[m] * c1 + mk11[m] * c2;
    }

    f64 h[16]{};
    h[0] = fb0;
    for (usize r = 1; r < m_lanes; ++r) {
        h[r] = v0[r - 1];
    }

    for (usize j = 0; j < m_lanes; ++j) {
        for (usize k = j; k < m_lanes; ++k) {
            sec.toeplitz_cols[j][k] = keel::as<T>(h[k - j]);
        }
        sec.m00[j] = keel::as<T>(mk00[j]);
        sec.m01[j] = keel::as<T>(mk01[j]);
        sec.u1[j] = keel::as<T>(v0[m_lanes - 1 - j]);
        sec.u2[j] = keel::as<T>(v1[m_lanes - 1 - j]);
    }

    sec.r00 = keel::as<T>(mk00[m_lanes]);
    sec.r01 = keel::as<T>(mk01[m_lanes]);
    sec.r10 = keel::as<T>(mk10[m_lanes]);
    sec.r11 = keel::as<T>(mk11[m_lanes]);
}

// --- Biquad & SOS Section Kernels (safe for `x == y` in-place or disjoint `x, y`) ---

void biquad_section_run(const BiquadBlockSection<f64>& sec, const f64* x, f64* y, usize n, f64& s1,
                        f64& s2, f64 out_scale = 1.0) noexcept;
void biquad_section_run(const BiquadBlockSection<f32>& sec, const f32* x, f32* y, usize n, f32& s1,
                        f32& s2, f32 out_scale = 1.0f) noexcept;

// --- Dot-Product Kernels (`sum_{u=0}^{len-1} h[u] * x[u]`, contiguous chronological order) ---

f64 dot_kernel(const f64* h, const f64* x, usize len) noexcept;
f32 dot_kernel(const f32* h, const f32* x, usize len) noexcept;
c64 dot_kernel(const c64* h, const c64* x, usize len) noexcept;
c32 dot_kernel(const c32* h, const c32* x, usize len) noexcept;
c64 dot_kernel(const f64* h, const c64* x, usize len) noexcept;
c32 dot_kernel(const f32* h, const c32* x, usize len) noexcept;

// --- Steady-State FIR Kernels ---
// Given reversed taps `b_rev[0..nb-1]` (`b_rev[u] = b[nb - 1 - u]`) and contiguous `x_hist` of
// length `(nb - 1) + out_count`, computes `out[i] = sum_{u=0}^{nb-1} b_rev[u] * x_hist[i + u]`
// for `i = 0 .. out_count - 1` (`x_hist` and `out` must be disjoint).

void fir_steady_kernel(const f64* b_rev, usize nb, const f64* x_hist, f64* out,
                       usize out_count) noexcept;
void fir_steady_kernel(const f32* b_rev, usize nb, const f32* x_hist, f32* out,
                       usize out_count) noexcept;
void fir_steady_kernel(const c64* b_rev, usize nb, const c64* x_hist, c64* out,
                       usize out_count) noexcept;
void fir_steady_kernel(const c32* b_rev, usize nb, const c32* x_hist, c32* out,
                       usize out_count) noexcept;
void fir_steady_kernel(const f64* b_rev, usize nb, const c64* x_hist, c64* out,
                       usize out_count) noexcept;
void fir_steady_kernel(const f32* b_rev, usize nb, const c32* x_hist, c32* out,
                       usize out_count) noexcept;

// --- Complex Frequency-Domain Multiply-Accumulate (`acc[k] += a[k] * b[k]`) for FftConvolver ---

void complex_fma_kernel(const c64* a, const c64* b, c64* acc, usize count) noexcept;
void complex_fma_kernel(const c32* a, const c32* b, c32* acc, usize count) noexcept;

// --- Oscillator & Phasor Block Kernels ---

void phasor_fill_kernel(f64& phase, f64 inc, f64* out, usize n) noexcept;
void phasor_fill_kernel(f64& phase, f64 inc, f32* out, usize n) noexcept;

// `mode`: 0 = sin only (`sin_out`), 1 = cos only (`cos_out`), 2 = both (`sin_out`, `cos_out`),
// 3 = interleaved complex `cis` (`reinterpret_cast<Complex<T>*>(sin_out)`).
void osc_quad_kernel(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f64* sin_out,
                     f64* cos_out, usize n, u32 mode) noexcept;
void osc_quad_kernel(f64& re, f64& im, f64 dphi, f64 step_re, f64 step_im, f32* sin_out,
                     f32* cos_out, usize n, u32 mode) noexcept;

// --- Nonlinear Waveshaping Slice Kernels ---

void waveshape_hard_clip_kernel(const f64* x, f64 limit, f64* out, usize n) noexcept;
void waveshape_hard_clip_kernel(const f32* x, f32 limit, f32* out, usize n) noexcept;
void waveshape_soft_clip_kernel(const f64* x, f64* out, usize n) noexcept;
void waveshape_soft_clip_kernel(const f32* x, f32* out, usize n) noexcept;
void waveshape_tanh_kernel(const f64* x, f64 drive, f64* out, usize n) noexcept;
void waveshape_tanh_kernel(const f32* x, f32 drive, f32* out, usize n) noexcept;
void waveshape_atan_kernel(const f64* x, f64 drive, f64* out, usize n) noexcept;
void waveshape_atan_kernel(const f32* x, f32 drive, f32* out, usize n) noexcept;
void waveshape_cubic_kernel(const f64* x, f64* out, usize n) noexcept;
void waveshape_cubic_kernel(const f32* x, f32* out, usize n) noexcept;

} // namespace stem::signal::internal
