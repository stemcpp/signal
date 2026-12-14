#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/optional.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/static_array.h"

namespace stem::signal {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::ByteRef;
using keel::c32;
using keel::c64;
using keel::Error;
using keel::f32;
using keel::f64;
using keel::i32;
using keel::i64;
using keel::kNullOpt;
using keel::kTau;
using keel::Limits;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::MutVolRef;
using keel::Optional;
using keel::Result;
using keel::StaticArray;
using keel::u8;
using keel::u32;
using keel::u64;
using keel::usize;
using keel::VolRef;

struct BiquadState {
    f64 s1 = 0.0;
    f64 s2 = 0.0;
};

struct BiquadStateF32 {
    f32 s1 = 0.0f;
    f32 s2 = 0.0f;
};

template <typename T>
struct BiquadCoeffs {
    T b0 = keel::as<T>(1);
    T b1 = keel::as<T>(0);
    T b2 = keel::as<T>(0);
    T a1 = keel::as<T>(0);
    T a2 = keel::as<T>(0);
};

using BiquadCoeffsF64 = BiquadCoeffs<f64>;
using BiquadCoeffsF32 = BiquadCoeffs<f32>;

enum class FwhtOrdering : u8 {
    Sequency = 0,
    Hadamard,
    Dyadic,
};

enum class DctType : u8 {
    Type1 = 1,
    Type2 = 2,
    Type3 = 3,
    Type4 = 4,
};

enum class PeakWidthRef : u8 {
    HalfProm = 0,
    HalfHeight,
};

enum class PeakSort : u8 {
    None = 0,
    Ascend,
    Descend,
};

enum class StftRange : u8 {
    TwoSided = 0,
    OneSided,
    Centered,
};

// ============================================================================
// Window Functions
// ============================================================================
// All window functions populate `out` (`out.size()` samples; no-op when empty).

void rectwin(MutArrayRef<f64> out) noexcept;
void hann(MutArrayRef<f64> out) noexcept;
void hamming(MutArrayRef<f64> out) noexcept;
void blackman(MutArrayRef<f64> out) noexcept;
void bartlett(MutArrayRef<f64> out) noexcept;
void triang(MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error kaiser(f64 beta, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error tukeywin(f64 r, MutArrayRef<f64> out) noexcept;
void flattopwin(MutArrayRef<f64> out) noexcept;
void parzenwin(MutArrayRef<f64> out) noexcept;
void nuttallwin(MutArrayRef<f64> out) noexcept;
void blackmanharris(MutArrayRef<f64> out) noexcept;
void bohmanwin(MutArrayRef<f64> out) noexcept;
void barthannwin(MutArrayRef<f64> out) noexcept;

// Gaussian window: returns InvalidArgument if alpha <= 0.
[[nodiscard]] Error gausswin(f64 alpha, MutArrayRef<f64> out) noexcept;

void rectwin(MutArrayRef<f32> out) noexcept;
void hann(MutArrayRef<f32> out) noexcept;
void hamming(MutArrayRef<f32> out) noexcept;
void blackman(MutArrayRef<f32> out) noexcept;
void bartlett(MutArrayRef<f32> out) noexcept;
void triang(MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error kaiser(f64 beta, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error tukeywin(f64 r, MutArrayRef<f32> out) noexcept;
void flattopwin(MutArrayRef<f32> out) noexcept;
void parzenwin(MutArrayRef<f32> out) noexcept;
void nuttallwin(MutArrayRef<f32> out) noexcept;
void blackmanharris(MutArrayRef<f32> out) noexcept;
void bohmanwin(MutArrayRef<f32> out) noexcept;
void barthannwin(MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error gausswin(f64 alpha, MutArrayRef<f32> out) noexcept;

// Dolph-Chebyshev window with `at_db` dB sidelobe attenuation (> 0).
[[nodiscard]] Error chebwin(f64 at_db, MutArrayRef<f64> out, Allocator* alloc = nullptr);

// Taylor window: requires nbar >= 2 and sll_db < 0 (peak sidelobe in dB).
[[nodiscard]] Error taylorwin(i32 nbar, f64 sll_db, MutArrayRef<f64> out,
                              Allocator* alloc = nullptr);

// Discrete prolate spheroidal sequences (Slepian tapers).
// Computes `k_eff = min(ratios.size(), n)` tapers of length `n`.
// Requires `tapers.rows() == n` and `tapers.cols() >= k_eff` when `n > 0 && !ratios.empty()`.
[[nodiscard]] Error dpss(usize n, f64 nw, MutMatRef<f64> tapers, MutArrayRef<f64> ratios,
                         Allocator* alloc = nullptr);

// ============================================================================
// Linear Convolution
// ============================================================================

// Direct 1D linear convolution.
// Requires `out.size() >= a.size() + b.size() - 1` when both inputs are non-empty.
[[nodiscard]] Error conv_1d(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error conv_1d(ArrayRef<f32> a, ArrayRef<f32> b, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error conv_1d(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error conv_1d(ArrayRef<c32> a, ArrayRef<c32> b, MutArrayRef<c32> out) noexcept;

// Direct 2D linear convolution (column-major `m x n` and `p x q` -> `(m+p-1) x (n+q-1)`).
[[nodiscard]] Error conv_2d(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out) noexcept;

// ============================================================================
// FIR, IIR, Biquad, RBJ Audio EQ & Second-Order Sections (SOS) Filtering
// ============================================================================

struct SosResult;
struct SosResultF32;

// Highway SIMD-accelerated causal FIR filter (`y.size() >= x.size()`).
// Optional `zi` / `zf` have length `b.size() - 1` matching `filter_df2t` (`a = [1]`) state layout.
[[nodiscard]] Error fir_filter(ArrayRef<f64> b, ArrayRef<f64> x, MutArrayRef<f64> y,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<f64> b, ArrayRef<f64> x, ArrayRef<f64> zi,
                               MutArrayRef<f64> y, MutArrayRef<f64> zf = {},
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<f32> b, ArrayRef<f32> x, MutArrayRef<f32> y,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<f32> b, ArrayRef<f32> x, ArrayRef<f32> zi,
                               MutArrayRef<f32> y, MutArrayRef<f32> zf = {},
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<c64> b, ArrayRef<c64> x, MutArrayRef<c64> y,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<c64> b, ArrayRef<c64> x, ArrayRef<c64> zi,
                               MutArrayRef<c64> y, MutArrayRef<c64> zf = {},
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<c32> b, ArrayRef<c32> x, MutArrayRef<c32> y,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<c32> b, ArrayRef<c32> x, ArrayRef<c32> zi,
                               MutArrayRef<c32> y, MutArrayRef<c32> zf = {},
                               Allocator* alloc = nullptr);
// Mixed real FIR taps over complex IQ signal.
[[nodiscard]] Error fir_filter(ArrayRef<f64> b, ArrayRef<c64> x, MutArrayRef<c64> y,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<f64> b, ArrayRef<c64> x, ArrayRef<c64> zi,
                               MutArrayRef<c64> y, MutArrayRef<c64> zf = {},
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<f32> b, ArrayRef<c32> x, MutArrayRef<c32> y,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error fir_filter(ArrayRef<f32> b, ArrayRef<c32> x, ArrayRef<c32> zi,
                               MutArrayRef<c32> y, MutArrayRef<c32> zf = {},
                               Allocator* alloc = nullptr);

// Direct-Form-II-transposed IIR filter (assumes `a` is normalized: `a[0] == 1`).
// Automatically dispatches to the SIMD FIR kernel when `a.size() == 1 && a[0] == 1`.
// Writes `x.size()` samples into `y` (`y.size() >= x.size()`).
[[nodiscard]] Error filter_df2t(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x,
                                MutArrayRef<f64> y, Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x,
                                ArrayRef<f64> zi, MutArrayRef<f64> y, MutArrayRef<f64> zf = {},
                                Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<f32> b, ArrayRef<f32> a, ArrayRef<f32> x,
                                MutArrayRef<f32> y, Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<f32> b, ArrayRef<f32> a, ArrayRef<f32> x,
                                ArrayRef<f32> zi, MutArrayRef<f32> y, MutArrayRef<f32> zf = {},
                                Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x,
                                MutArrayRef<c64> y, Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x,
                                ArrayRef<c64> zi, MutArrayRef<c64> y, MutArrayRef<c64> zf = {},
                                Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<c32> b, ArrayRef<c32> a, ArrayRef<c32> x,
                                MutArrayRef<c32> y, Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t(ArrayRef<c32> b, ArrayRef<c32> a, ArrayRef<c32> x,
                                ArrayRef<c32> zi, MutArrayRef<c32> y, MutArrayRef<c32> zf = {},
                                Allocator* alloc = nullptr);

// Multi-signal batch DF2T IIR filter: normalizes `b` and `a` by `a[0]` (`ErrorCode::Singular` if `a[0] == 0`),
// processes `n_sig` contiguous signals of length `sig_len`, broadcasting `zi` (`state_len`) or stepping per-signal
// (`state_len * n_sig`), and populates `zf` (`state_len * max(n_sig, 1)`).
[[nodiscard]] Error filter_df2t_batch(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x,
                                      usize sig_len, usize n_sig, ArrayRef<f64> zi,
                                      MutArrayRef<f64> y, MutArrayRef<f64> zf = {},
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t_batch(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x,
                                      usize sig_len, usize n_sig, ArrayRef<c64> zi,
                                      MutArrayRef<c64> y, MutArrayRef<c64> zf = {},
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t_bno(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x,
                                    usize b_inner, usize sig_len, usize o_outer,
                                    ArrayRef<f64> zi, MutArrayRef<f64> y,
                                    MutArrayRef<f64> zf = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error filter_df2t_bno(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x,
                                    usize b_inner, usize sig_len, usize o_outer,
                                    ArrayRef<c64> zi, MutArrayRef<c64> y,
                                    MutArrayRef<c64> zf = {}, Allocator* alloc = nullptr);

// Single biquad section DF2T recurrence with zero initial state (`y.size() >= x.size()`).
[[nodiscard]] Error biquad_df2t(f64 b0, f64 b1, f64 b2, f64 a1, f64 a2, ArrayRef<f64> x,
                                MutArrayRef<f64> y) noexcept;
[[nodiscard]] Error biquad_df2t(f32 b0, f32 b1, f32 b2, f32 a1, f32 a2, ArrayRef<f32> x,
                                MutArrayRef<f32> y) noexcept;
[[nodiscard]] Error biquad_df2t(const BiquadCoeffs<f64>& c, ArrayRef<f64> x,
                                MutArrayRef<f64> y) noexcept;
[[nodiscard]] Error biquad_df2t(const BiquadCoeffs<f32>& c, ArrayRef<f32> x,
                                MutArrayRef<f32> y) noexcept;

// Single biquad section DF2T recurrence with explicit initial state; returns final state.
[[nodiscard]] Result<BiquadState> biquad_df2t_state(f64 b0, f64 b1, f64 b2, f64 a1, f64 a2,
                                                    ArrayRef<f64> x, BiquadState init_state,
                                                    MutArrayRef<f64> y) noexcept;
[[nodiscard]] Result<BiquadStateF32> biquad_df2t_state(f32 b0, f32 b1, f32 b2, f32 a1, f32 a2,
                                                       ArrayRef<f32> x, BiquadStateF32 init_state,
                                                       MutArrayRef<f32> y) noexcept;
[[nodiscard]] Result<BiquadState> biquad_df2t_state(const BiquadCoeffs<f64>& c, ArrayRef<f64> x,
                                                    BiquadState init_state,
                                                    MutArrayRef<f64> y) noexcept;
[[nodiscard]] Result<BiquadStateF32> biquad_df2t_state(const BiquadCoeffs<f32>& c, ArrayRef<f32> x,
                                                       BiquadStateF32 init_state,
                                                       MutArrayRef<f32> y) noexcept;

// Steady-state unit-input initial conditions for one normalized biquad section.
[[nodiscard]] BiquadState biquad_zi(f64 b0, f64 b1, f64 b2, f64 a1, f64 a2) noexcept;
[[nodiscard]] BiquadStateF32 biquad_zi(f32 b0, f32 b1, f32 b2, f32 a1, f32 a2) noexcept;
[[nodiscard]] BiquadState biquad_zi(const BiquadCoeffs<f64>& c) noexcept;
[[nodiscard]] BiquadStateF32 biquad_zi(const BiquadCoeffs<f32>& c) noexcept;

// RBJ Audio EQ Cookbook biquad coefficient synthesis (`fs_hz > 0`, `0 < freq_hz < 0.5 * fs_hz`, `q > 0`).
template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_lowpass(T freq_hz, T fs_hz, T q) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_highpass(T freq_hz, T fs_hz, T q) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_bandpass_skirt(T freq_hz, T fs_hz, T q) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_bandpass_peak(T freq_hz, T fs_hz, T q) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_notch(T freq_hz, T fs_hz, T q) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_allpass(T freq_hz, T fs_hz, T q) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_peaking_db(T freq_hz, T fs_hz, T q,
                                                        T gain_db) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_lowshelf_db(T freq_hz, T fs_hz, T slope_or_q,
                                                         T gain_db) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_highshelf_db(T freq_hz, T fs_hz, T slope_or_q,
                                                          T gain_db) noexcept;

template <typename T = f64>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
[[nodiscard]] Result<BiquadCoeffs<T>> biquad_dc_block(T pole_r = keel::as<T>(0.995)) noexcept;

// Apply an `L x 6` column-major SOS cascade to `x`, writing `x.size()` samples to `y`.
// Optional `zi` / `zf` have length `>= 2 * L` (interleaved `(s1, s2)` per section) or empty.
[[nodiscard]] Error sosfilt(MatRef<f64> sos, ArrayRef<f64> x, MutArrayRef<f64> y,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt(MatRef<f64> sos, ArrayRef<f64> x, ArrayRef<f64> zi,
                            MutArrayRef<f64> y, MutArrayRef<f64> zf = {},
                            Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt(MatRef<f32> sos, ArrayRef<f32> x, MutArrayRef<f32> y,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt(MatRef<f32> sos, ArrayRef<f32> x, ArrayRef<f32> zi,
                            MutArrayRef<f32> y, MutArrayRef<f32> zf = {},
                            Allocator* alloc = nullptr);
// Convenience overloads applying both `sos.view()` and overall `sos.gain`.
[[nodiscard]] Error sosfilt(const SosResult& sos, ArrayRef<f64> x, MutArrayRef<f64> y,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt(const SosResult& sos, ArrayRef<f64> x, ArrayRef<f64> zi,
                            MutArrayRef<f64> y, MutArrayRef<f64> zf = {},
                            Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt(const SosResultF32& sos, ArrayRef<f32> x, MutArrayRef<f32> y,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt(const SosResultF32& sos, ArrayRef<f32> x, ArrayRef<f32> zi,
                            MutArrayRef<f32> y, MutArrayRef<f32> zf = {},
                            Allocator* alloc = nullptr);

// Zero-phase forward-backward SOS cascade on `x`, writing `x.size()` samples to `y`.
[[nodiscard]] Error sosfiltfilt(MatRef<f64> sos, ArrayRef<f64> x, MutArrayRef<f64> y,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error sosfiltfilt(MatRef<f32> sos, ArrayRef<f32> x, MutArrayRef<f32> y,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error sosfiltfilt(const SosResult& sos, ArrayRef<f64> x, MutArrayRef<f64> y,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error sosfiltfilt(const SosResultF32& sos, ArrayRef<f32> x, MutArrayRef<f32> y,
                                Allocator* alloc = nullptr);

// ============================================================================
// Transforms: Goertzel, Unwrap, DCT/IDCT, FWHT/IFWHT, Hilbert & Envelope
// ============================================================================

// Single-bin Goertzel DFT at 0-based (possibly fractional) bin index `k`.
[[nodiscard]] c64 goertzel_bin(ArrayRef<f64> x, f64 k_zero_based) noexcept;
[[nodiscard]] c64 goertzel_bin(ArrayRef<c64> x, f64 k_zero_based) noexcept;

// Phase unwrapping: removes jumps exceeding `period / 2` (default `2*pi`).
// Safe for in-place (`out.data() == phase.data()`). Requires `out.size() >= phase.size()`.
[[nodiscard]] Error unwrap_phase(ArrayRef<f64> phase, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error unwrap_phase(ArrayRef<f64> phase, f64 period, MutArrayRef<f64> out) noexcept;

// Orthonormal 1-D Discrete Cosine Transform (Types 1, 2, 3, 4; default Type 2).
[[nodiscard]] Error dct(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error dct(ArrayRef<f64> x, DctType type, MutArrayRef<f64> out,
                        Allocator* alloc = nullptr);
[[nodiscard]] Error idct(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error idct(ArrayRef<f64> x, DctType type, MutArrayRef<f64> out,
                         Allocator* alloc = nullptr);
[[nodiscard]] Error dct(ArrayRef<f32> x, MutArrayRef<f32> out, Allocator* alloc = nullptr);
[[nodiscard]] Error dct(ArrayRef<f32> x, DctType type, MutArrayRef<f32> out,
                        Allocator* alloc = nullptr);
[[nodiscard]] Error idct(ArrayRef<f32> x, MutArrayRef<f32> out, Allocator* alloc = nullptr);
[[nodiscard]] Error idct(ArrayRef<f32> x, DctType type, MutArrayRef<f32> out,
                         Allocator* alloc = nullptr);

// Fast Walsh-Hadamard Transform (`out.size()` must be a power of 2; `x` is zero-padded/truncated).
[[nodiscard]] Error fwht(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error fwht(ArrayRef<f64> x, FwhtOrdering ordering, MutArrayRef<f64> out,
                         Allocator* alloc = nullptr);
[[nodiscard]] Error ifwht(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error ifwht(ArrayRef<f64> x, FwhtOrdering ordering, MutArrayRef<f64> out,
                          Allocator* alloc = nullptr);

// Exact length-N analytic signal via FFT (supports arbitrary N).
[[nodiscard]] Error hilbert(ArrayRef<f64> x, MutArrayRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error hilbert(ArrayRef<f32> x, MutArrayRef<c32> out, Allocator* alloc = nullptr);

// Signal envelopes (upper = mean + amp, lower = mean - amp; `lower` may be empty if unused).
[[nodiscard]] Error envelope_analytic(ArrayRef<f64> x, MutArrayRef<f64> upper,
                                      MutArrayRef<f64> lower = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error envelope_fir(ArrayRef<f64> x, usize n_taps, MutArrayRef<f64> upper,
                                 MutArrayRef<f64> lower = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error envelope_rms(ArrayRef<f64> x, usize window_len, MutArrayRef<f64> upper,
                                 MutArrayRef<f64> lower = {}) noexcept;
[[nodiscard]] Error envelope_peak(ArrayRef<f64> x, usize min_dist, MutArrayRef<f64> upper,
                                  MutArrayRef<f64> lower = {}, Allocator* alloc = nullptr);

// ============================================================================
// Smoothing, Gap-Filling & Peak Detection
// ============================================================================

// Order-k 1-D sliding median filter (even k leans left; `zeropad` folds out-of-range zeros).
[[nodiscard]] Error medfilt1(ArrayRef<f64> x, usize k, bool zeropad, MutArrayRef<f64> out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error medfilt1(ArrayRef<f64> x, usize k, bool zeropad, bool omitnan,
                             MutArrayRef<f64> out, Allocator* alloc = nullptr);

// Forward-backward Burg AR gap interpolation across NaN runs (`maxlen == 0` unlimited, `order == 0` AIC).
[[nodiscard]] Error fillgaps(ArrayRef<f64> x, usize maxlen, usize order, MutArrayRef<f64> out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error fillgaps(ArrayRef<c64> x, usize maxlen, usize order, MutArrayRef<c64> out,
                             Allocator* alloc = nullptr);

// Savitzky-Golay projection matrix B (`framelen x framelen`, column-major) and optional
// differentiation matrix G (`framelen x (order + 1)`, column-major; unweighted).
[[nodiscard]] Error sgolay(i32 order, i32 framelen, MutMatRef<f64> b, MutMatRef<f64> g = {},
                           Allocator* alloc = nullptr);
[[nodiscard]] Error sgolay(i32 order, i32 framelen, ArrayRef<f64> weights, MutMatRef<f64> b,
                           MutMatRef<f64> g = {}, Allocator* alloc = nullptr);

// 1-D Savitzky-Golay filter (`x.size() >= framelen`; handles edges via asymmetric rows of B).
[[nodiscard]] Error sgolayfilt(ArrayRef<f64> x, i32 order, i32 framelen, MutArrayRef<f64> out,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error sgolayfilt(ArrayRef<f64> x, i32 order, i32 framelen, ArrayRef<f64> weights,
                               MutArrayRef<f64> out, Allocator* alloc = nullptr);

struct PeakOptions {
    f64 min_height = -Limits<f64>::infinity();
    f64 threshold = 0.0;
    bool use_min_prom = false;
    f64 min_prom = 0.0;
    bool use_width_filter = false;
    f64 min_width = 0.0;
    f64 max_width = Limits<f64>::infinity();
    bool use_min_dist = false;
    f64 min_dist = 0.0;
    i32 max_peaks = -1; // < 0 means unlimited
    PeakSort sort_mode = PeakSort::None;
    PeakWidthRef width_ref = PeakWidthRef::HalfProm;
};

struct PeakResult {
    Array<f64> values;
    Array<f64> locations;
    Array<f64> widths;
    Array<f64> prominences;

    PeakResult() noexcept = default;
    explicit PeakResult(Allocator* alloc) noexcept
        : values(alloc), locations(alloc), widths(alloc), prominences(alloc) {}
    PeakResult(Array<f64> values_in, Array<f64> locations_in, Array<f64> widths_in,
               Array<f64> prominences_in) noexcept
        : values(keel::move(values_in)), locations(keel::move(locations_in)), widths(keel::move(widths_in)),
          prominences(keel::move(prominences_in)) {}
};

// Strict local-maxima finder with prominence, width, distance, sorting, and NPeaks filtering.
// When `locations` is omitted or empty, defaults to 0-based sample indices `0..x.size() - 1`.
[[nodiscard]] Result<PeakResult> findpeaks(ArrayRef<f64> x, const PeakOptions& opts = {},
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<PeakResult> findpeaks(ArrayRef<f64> x, ArrayRef<f64> locations,
                                           const PeakOptions& opts = {},
                                           Allocator* alloc = nullptr);

// ============================================================================
// Spectral Estimation & Time-Frequency Analysis
// ============================================================================

// Spectral range & scaling modes for periodogram/Welch/cross-spectral estimation.
enum class PsdSpectrumType : u8 {
    Psd = 0,
    Power = 1,
};

enum class WelchEstMode : u8 {
    Mean = 0,
    MaxHold = 1,
    MinHold = 2,
};

enum class TfEstimator : u8 {
    H1 = 0,
    H2 = 1,
};

struct PeriodogramOptions {
    StftRange range = StftRange::OneSided;
    PsdSpectrumType spectrum_type = PsdSpectrumType::Psd;
    bool reassigned = false;
};

struct WelchOptions {
    StftRange range = StftRange::OneSided;
    PsdSpectrumType spectrum_type = PsdSpectrumType::Psd;
    WelchEstMode mode = WelchEstMode::Mean;
};

// Periodogram PSD estimate. If `window` is empty, uses rectangular window.
// Real: one-sided (`nfft / 2 + 1` bins); complex: two-sided (`nfft` bins).
[[nodiscard]] Error periodogram(ArrayRef<f64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                                MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error periodogram(ArrayRef<c64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                                MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error periodogram_ext(ArrayRef<f64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                                    const PeriodogramOptions& opts, MutArrayRef<f64> pxx_out,
                                    MutArrayRef<f64> freq_out,
                                    MutArrayRef<f64> pxx_unreassigned_out = {},
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error periodogram_ext(ArrayRef<c64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                                    const PeriodogramOptions& opts, MutArrayRef<f64> pxx_out,
                                    MutArrayRef<f64> freq_out,
                                    MutArrayRef<f64> pxx_unreassigned_out = {},
                                    Allocator* alloc = nullptr);

// Welch overlapped-segment PSD estimate (requires non-empty `window`, `noverlap < window.size()`).
[[nodiscard]] Error pwelch(ArrayRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                           f64 fs, MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                           Allocator* alloc = nullptr);
[[nodiscard]] Error pwelch(ArrayRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                           f64 fs, MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                           Allocator* alloc = nullptr);
[[nodiscard]] Error pwelch_cols(MatRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                                f64 fs, const WelchOptions& opts, MutMatRef<f64> pxx_out,
                                MutArrayRef<f64> freq_out, usize* n_segments_out = nullptr,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pwelch_cols(MatRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                                f64 fs, const WelchOptions& opts, MutMatRef<f64> pxx_out,
                                MutArrayRef<f64> freq_out, usize* n_segments_out = nullptr,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pwelch_fvec(MatRef<f64> x, ArrayRef<f64> window, usize noverlap,
                                ArrayRef<f64> fvec, f64 fs, const WelchOptions& opts,
                                MutMatRef<f64> pxx_out, usize* n_segments_out = nullptr,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pwelch_fvec(MatRef<c64> x, ArrayRef<f64> window, usize noverlap,
                                ArrayRef<f64> fvec, f64 fs, const WelchOptions& opts,
                                MutMatRef<f64> pxx_out, usize* n_segments_out = nullptr,
                                Allocator* alloc = nullptr);

// Cross-spectral Welch estimators (real inputs of equal length; one-sided `nfft / 2 + 1` bins).
[[nodiscard]] Error cpsd(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window, usize noverlap,
                         usize nfft, f64 fs, MutArrayRef<c64> pxy_out, MutArrayRef<f64> freq_out,
                         Allocator* alloc = nullptr);
[[nodiscard]] Error mscohere(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window,
                             usize noverlap, usize nfft, f64 fs, MutArrayRef<f64> cxy_out,
                             MutArrayRef<f64> freq_out, Allocator* alloc = nullptr);
[[nodiscard]] Error tfestimate(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window,
                               usize noverlap, usize nfft, f64 fs, MutArrayRef<c64> txy_out,
                               MutArrayRef<f64> freq_out, Allocator* alloc = nullptr);
[[nodiscard]] Error cpsd_ext(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> window, usize noverlap,
                             usize nfft, f64 fs, StftRange range, bool mimo,
                             MutArrayRef<c64> pxy_out, MutArrayRef<f64> freq_out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error mscohere_ext(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> window,
                                 usize noverlap, usize nfft, f64 fs, StftRange range, bool mimo,
                                 MutMatRef<f64> cxy_out, MutArrayRef<f64> freq_out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error tfestimate_ext(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> window,
                                   usize noverlap, usize nfft, f64 fs, StftRange range,
                                   TfEstimator est, MutMatRef<c64> txy_out,
                                   MutArrayRef<f64> freq_out, Allocator* alloc = nullptr);

// Parametric AR PSD estimators: Yule-Walker (`pyulear`) and Burg (`pburg`).
[[nodiscard]] Error pyulear(ArrayRef<f64> x, usize order, usize nfft, MutArrayRef<f64> pxx_out,
                            MutArrayRef<f64> freq_out, Allocator* alloc = nullptr);
[[nodiscard]] Error pburg(ArrayRef<f64> x, usize order, usize nfft, MutArrayRef<f64> pxx_out,
                          MutArrayRef<f64> freq_out, Allocator* alloc = nullptr);
[[nodiscard]] Error pyulear_ext(ArrayRef<f64> x, usize order, usize nfft, f64 fs, StftRange range,
                                MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pyulear_ext(ArrayRef<c64> x, usize order, usize nfft, f64 fs, StftRange range,
                                MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pburg_ext(ArrayRef<f64> x, usize order, usize nfft, f64 fs, StftRange range,
                              MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error pburg_ext(ArrayRef<c64> x, usize order, usize nfft, f64 fs, StftRange range,
                              MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                              Allocator* alloc = nullptr);

// One-sided STFT spectrogram (`s` is `(nfft/2+1) x n_segments`, column-major).
[[nodiscard]] Error spectrogram(ArrayRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                                MutMatRef<c64> s, MutArrayRef<f64> freq_out,
                                MutArrayRef<f64> time_out, Allocator* alloc = nullptr);

// Short-Time Fourier Transform (`s` is `out_rows x n_frames`, column-major).
[[nodiscard]] Error stft(ArrayRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                         StftRange range, MutMatRef<c64> s, Allocator* alloc = nullptr);
[[nodiscard]] Error stft(ArrayRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                         StftRange range, MutMatRef<c64> s, Allocator* alloc = nullptr);
[[nodiscard]] Error stft(ArrayRef<f32> x, ArrayRef<f32> window, usize noverlap, usize nfft,
                         StftRange range, MutMatRef<c32> s, Allocator* alloc = nullptr);
[[nodiscard]] Error stft(ArrayRef<c32> x, ArrayRef<f32> window, usize noverlap, usize nfft,
                         StftRange range, MutMatRef<c32> s, Allocator* alloc = nullptr);

// Inverse STFT via weighted/standard overlap-add (`x_out` length `(n_frames - 1) * (M - noverlap) + M`).
enum class IstftMethod : u8 {
    Wola = 0,
    Ola = 1,
};

[[nodiscard]] Error istft(MatRef<c64> s, ArrayRef<f64> window, usize noverlap, usize nfft,
                          StftRange range, MutArrayRef<f64> x_out, Allocator* alloc = nullptr);
[[nodiscard]] Error istft(MatRef<c64> s, ArrayRef<f64> window, usize noverlap, usize nfft,
                          StftRange range, IstftMethod method, bool conj_sym,
                          MutArrayRef<c64> x_out, bool* is_real_out, Allocator* alloc = nullptr);
[[nodiscard]] Error istft(MatRef<c32> s, ArrayRef<f32> window, usize noverlap, usize nfft,
                          StftRange range, MutArrayRef<f32> x_out, Allocator* alloc = nullptr);

struct ColaResult {
    bool is_cola = false;
    f64 median = 0.0;
    f64 max_dev = 0.0;
};

// Constant Overlap-Add compliance check (`wola = true` checks sum(w^2), `false` checks sum(w)).
[[nodiscard]] Result<ColaResult> iscola(ArrayRef<f64> window, usize noverlap, bool wola = false,
                                        Allocator* alloc = nullptr);

// ============================================================================
// Analog Prototypes, Frequency Transforms & IIR Filter Design
// ============================================================================

enum class FilterType : u8 {
    Lowpass = 0,
    Highpass,
    Bandpass,
    Bandstop,
};

enum class BesselNorm : u8 {
    Phase = 0,
    Delay,
    Mag,
};

enum class KaiserBandType : u8 {
    Low = 0,
    High,
    Stop,
    Dc0,
    Dc1,
};

struct ZpkResult {
    Array<c64> z;
    Array<c64> p;
    f64 k = 1.0;

    ZpkResult() noexcept = default;
    explicit ZpkResult(Allocator* alloc) noexcept : z(alloc), p(alloc) {}
    ZpkResult(Array<c64> z_in, Array<c64> p_in, f64 k_in = 1.0) noexcept
        : z(keel::move(z_in)), p(keel::move(p_in)), k(k_in) {}
};

struct TfResult {
    Array<f64> b;
    Array<f64> a;

    TfResult() noexcept = default;
    explicit TfResult(Allocator* alloc) noexcept : b(alloc), a(alloc) {}
    TfResult(Array<f64> b_in, Array<f64> a_in) noexcept : b(keel::move(b_in)), a(keel::move(a_in)) {}
};

struct OrderResult {
    i32 order = 0;
    StaticArray<f64, 2> wn{{0.0, 0.0}};
    usize wn_count = 0;
};

struct FirpmOrdResult {
    i32 order = 0;
    Array<f64> f;
    Array<f64> a;
    Array<f64> w;

    FirpmOrdResult() noexcept = default;
    explicit FirpmOrdResult(Allocator* alloc) noexcept : f(alloc), a(alloc), w(alloc) {}
    FirpmOrdResult(i32 order_in, Array<f64> f_in, Array<f64> a_in, Array<f64> w_in) noexcept
        : order(order_in), f(keel::move(f_in)), a(keel::move(a_in)), w(keel::move(w_in)) {}
};

struct KaiserOrdResult {
    i32 order = 0;
    Array<f64> wn;
    f64 beta = 0.0;
    KaiserBandType ftype = KaiserBandType::Low;

    KaiserOrdResult() noexcept = default;
    explicit KaiserOrdResult(Allocator* alloc) noexcept : wn(alloc) {}
    KaiserOrdResult(i32 order_in, Array<f64> wn_in, f64 beta_in, KaiserBandType ftype_in) noexcept
        : order(order_in), wn(keel::move(wn_in)), beta(beta_in), ftype(ftype_in) {}
};

// Analog lowpass prototypes (cutoff Omega = 1 rad/s).
[[nodiscard]] Result<ZpkResult> buttap(i32 n, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> cheb1ap(i32 n, f64 rp_db, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> cheb2ap(i32 n, f64 rs_db, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> besselap(i32 n, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> besselap(i32 n, BesselNorm norm, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> ellipap(i32 n, f64 rp_db, f64 rs_db, Allocator* alloc = nullptr);

// Analog lowpass -> LP / HP / BP / BS frequency transformations.
[[nodiscard]] Result<ZpkResult> lp2lp(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> lp2hp(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> lp2bp(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo, f64 bw,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> lp2bs(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo, f64 bw,
                                      Allocator* alloc = nullptr);

// Bilinear (Tustin) transform (`fp == 0` disables prewarping) & impulse invariance.
[[nodiscard]] Result<TfResult> bilinear(ArrayRef<f64> b, ArrayRef<f64> a, f64 fs, f64 fp = 0.0,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> bilinear_zpk(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 fs,
                                             f64 fp = 0.0, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> impinvar(ArrayRef<f64> b, ArrayRef<f64> a, f64 fs,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> impinvar(ArrayRef<f64> b, ArrayRef<f64> a, f64 fs, f64 tol,
                                        Allocator* alloc = nullptr);

// Analog frequency response H(j*w) = b(j*w) / a(j*w).
[[nodiscard]] Error freqs(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> w,
                          MutArrayRef<c64> h_out) noexcept;
[[nodiscard]] Error freqs(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<f64> w,
                          MutArrayRef<c64> h_out) noexcept;

enum class SpecFilterResp : u8 {
    Auto = 0,
    Fir = 1,
    Iir = 2,
};

struct SpecFilterOptions {
    FilterType ftype = FilterType::Lowpass;
    SpecFilterResp resp = SpecFilterResp::Auto;
    f64 fs = 2.0;
    f64 f1 = 0.25;
    f64 f2 = 0.75;
    f64 steepness1 = 0.85;
    f64 steepness2 = 0.85;
    bool scalar_steepness = false;
    f64 stopband_atten_db = 60.0;
};

[[nodiscard]] Error spec_filter_cols(MatRef<f64> x, const SpecFilterOptions& opts,
                                     MutMatRef<f64> y, Allocator* alloc = nullptr);

// Top-level IIR filter designs (`wn` has length 1 for LP/HP, length 2 for BP/BS).
[[nodiscard]] Result<TfResult> butter(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> cheby1(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype,
                                      bool analog, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> cheby2(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                                      bool analog, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> ellip(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn,
                                     FilterType ftype, bool analog, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> besself(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> besself(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                                       BesselNorm norm, Allocator* alloc = nullptr);

// Direct polynomial-free ZPK & SOS digital/analog IIR filter designs (supports high orders n <= 128).
// All `*_sos` functions return overall scalar gain in `SosResult::gain` (consistent with `zp2sos`);
// pass `SosResult` directly to `sosfilt(sos, ...)` / `SosStream::create(sos, ...)` or call
// `sos.with_embedded_gain()` to fold `gain` across the section numerators.
[[nodiscard]] Result<ZpkResult> butter_zpk(i32 n, ArrayRef<f64> wn, FilterType ftype,
                                           bool analog = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> butter_sos(i32 n, ArrayRef<f64> wn, FilterType ftype,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> cheby1_zpk(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype,
                                           bool analog = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> cheby1_sos(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> cheby2_zpk(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                                           bool analog = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> cheby2_sos(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> ellip_zpk(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn,
                                          FilterType ftype, bool analog = false,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> ellip_sos(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn,
                                          FilterType ftype, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> besself_zpk(i32 n, ArrayRef<f64> wn, FilterType ftype,
                                            bool analog = false,
                                            BesselNorm norm = BesselNorm::Phase,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> besself_sos(i32 n, ArrayRef<f64> wn, FilterType ftype,
                                            BesselNorm norm = BesselNorm::Phase,
                                            Allocator* alloc = nullptr);

// IIR & FIR order estimators.
[[nodiscard]] Result<OrderResult> buttord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db, f64 rs_db,
                                          bool analog) noexcept;
[[nodiscard]] Result<OrderResult> cheb1ord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db,
                                           f64 rs_db, bool analog) noexcept;
[[nodiscard]] Result<OrderResult> cheb2ord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db,
                                           f64 rs_db, bool analog) noexcept;
[[nodiscard]] Result<OrderResult> ellipord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db,
                                           f64 rs_db, bool analog) noexcept;
[[nodiscard]] Result<FirpmOrdResult> firpmord(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> dev,
                                              f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<KaiserOrdResult> kaiserord(ArrayRef<f64> f, ArrayRef<f64> a,
                                                ArrayRef<f64> dev, f64 fs,
                                                Allocator* alloc = nullptr);

// ============================================================================
// Multirate & Fast Overlap-Add Filtering
// ============================================================================

[[nodiscard]] constexpr usize upfirdn_length(usize lx, usize lh, usize p, usize q) noexcept {
    if (lx == 0 || lh == 0 || p == 0 || q == 0) return 0;
    const usize conv_len = (lx - 1) * p + lh;
    return (conv_len + q - 1) / q;
}

// Polyphase upsample-by-p, FIR-convolve with `h`, downsample-by-q.
[[nodiscard]] Error upfirdn(ArrayRef<f64> x, ArrayRef<f64> h, usize p, usize q,
                            MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn(ArrayRef<f32> x, ArrayRef<f32> h, usize p, usize q,
                            MutArrayRef<f32> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn(ArrayRef<c64> x, ArrayRef<f64> h, usize p, usize q,
                            MutArrayRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn(ArrayRef<c64> x, ArrayRef<c64> h, usize p, usize q,
                            MutArrayRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn(ArrayRef<c32> x, ArrayRef<f32> h, usize p, usize q,
                            MutArrayRef<c32> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn(ArrayRef<c32> x, ArrayRef<c32> h, usize p, usize q,
                            MutArrayRef<c32> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn_cols(MatRef<f64> x, MatRef<f64> h, usize p, usize q,
                                 MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn_cols(MatRef<c64> x, MatRef<f64> h, usize p, usize q,
                                 MutMatRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error upfirdn_cols(MatRef<c64> x, MatRef<c64> h, usize p, usize q,
                                 MutMatRef<c64> out, Allocator* alloc = nullptr);

// Overlap-add FFT FIR filtering (`nfft == 0` selects automatic power-of-2 block size).
[[nodiscard]] Error fftfilt(ArrayRef<f64> b, ArrayRef<f64> x, usize nfft, MutArrayRef<f64> out,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error fftfilt(ArrayRef<f32> b, ArrayRef<f32> x, usize nfft, MutArrayRef<f32> out,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error fftfilt(ArrayRef<c64> b, ArrayRef<c64> x, usize nfft, MutArrayRef<c64> out,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error fftfilt(ArrayRef<c32> b, ArrayRef<c32> x, usize nfft, MutArrayRef<c32> out,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error fftfilt_cols(MatRef<f64> b, MatRef<f64> x, usize nfft, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error fftfilt_cols(MatRef<c64> b, MatRef<c64> x, usize nfft, MutMatRef<c64> out,
                                 Allocator* alloc = nullptr);

// ============================================================================
// FIR Filter Design (fir1 / fir2 / firls / firpm Parks-McClellan)
// ============================================================================

enum class FirFtype : u8 {
    Standard = 0,
    Hilbert,
    Differentiator,
};

[[nodiscard]] constexpr usize fir1_multiband_length(i32 order, usize wn_count,
                                                    bool first_band_pass,
                                                    bool default_window = true) noexcept {
    if (order < 1 || wn_count == 0) return 0;
    const bool pass_at_nyquist = ((wn_count % 2 == 1) ? !first_band_pass : first_band_pass);
    if (pass_at_nyquist && (order % 2 == 1) && default_window) {
        order += 1;
    }
    return keel::as<usize>(order + 1);
}

[[nodiscard]] constexpr usize fir2_length(i32 order, f64 nyquist_mag) noexcept {
    if (order <= 0) return 0;
    if ((order % 2) == 1 && nyquist_mag != 0.0) {
        order += 1;
    }
    return keel::as<usize>(order + 1);
}

// Windowed-sinc single-cutoff lowpass/highpass FIR (Hamming window, length `order + 1`).
[[nodiscard]] Error fir1_single(i32 order, f64 wn, bool highpass,
                                MutArrayRef<f64> out_b) noexcept;

// General multi-band windowed-sinc FIR (`window` empty => Hamming, odd-order Nyquist bump).
[[nodiscard]] Error fir1_multiband(i32 order, ArrayRef<f64> wn, bool first_band_pass,
                                   ArrayRef<f64> window, bool scale, MutArrayRef<f64> out_b,
                                   Allocator* alloc = nullptr);

// Frequency-sampling FIR filter design (`npt <= 0` default 512, `lap <= 0` default npt/25).
[[nodiscard]] Error fir2(i32 order, ArrayRef<f64> f, ArrayRef<f64> m, i32 npt, i32 lap,
                         ArrayRef<f64> window, MutArrayRef<f64> out_b,
                         Allocator* alloc = nullptr);

// Least-squares linear-phase FIR design (Types I-IV, `w` empty => unit weights).
[[nodiscard]] Error firls(i32 order, ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w,
                          FirFtype ftype, MutArrayRef<f64> out_b, Allocator* alloc = nullptr);

// Parks-McClellan equiripple FIR design via Remez exchange (Types I-IV).
// Writes length `order + 1` impulse response into `out_b` and returns peak ripple magnitude.
[[nodiscard]] Result<f64> firpm(i32 order, ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w,
                                FirFtype ftype, MutArrayRef<f64> out_b,
                                Allocator* alloc = nullptr);

// Zero-phase forward-backward IIR filter (`y.size() >= x.size()`).
[[nodiscard]] Error filtfilt(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x,
                             MutArrayRef<f64> y, Allocator* alloc = nullptr);
[[nodiscard]] Error filtfilt_cols(ArrayRef<f64> b, ArrayRef<f64> a, MatRef<f64> x,
                                  MutMatRef<f64> y, bool strict_len, Allocator* alloc = nullptr);
[[nodiscard]] Error filtfilt_sos_cols(MatRef<f64> sos, ArrayRef<f64> g, MatRef<f64> x,
                                      MutMatRef<f64> y, Allocator* alloc = nullptr);

// Digital filter frequency response H(e^{j*w}) = B(e^{-j*w}) / A(e^{-j*w}).
[[nodiscard]] Error freqz(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> w,
                          MutArrayRef<c64> h_out) noexcept;
[[nodiscard]] Error freqz(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<f64> w,
                          MutArrayRef<c64> h_out) noexcept;

// Digital filter frequency response on `npts` equispaced grid points over [0, pi) or [0, 2*pi).
[[nodiscard]] Error freqz_grid(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, bool whole, f64 fs,
                               MutArrayRef<c64> h_out, MutArrayRef<f64> freq_out = {}) noexcept;
[[nodiscard]] Error freqz_grid(ArrayRef<c64> b, ArrayRef<c64> a, usize npts, bool whole, f64 fs,
                               MutArrayRef<c64> h_out, MutArrayRef<f64> freq_out = {}) noexcept;

// Unwrapped phase response on `npts` points over [0, pi) (Hz if `fs > 0`).
[[nodiscard]] Error phasez(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, f64 fs,
                           MutArrayRef<f64> phi_out, MutArrayRef<f64> freq_out = {}) noexcept;
[[nodiscard]] Error phasez(ArrayRef<c64> b, ArrayRef<c64> a, usize npts, f64 fs,
                           MutArrayRef<f64> phi_out, MutArrayRef<f64> freq_out = {}) noexcept;

// Exact group delay (in samples) via combined polynomial c = conv(b, reverse(a)).
[[nodiscard]] Error grpdelay(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, f64 fs,
                             MutArrayRef<f64> gd_out, MutArrayRef<f64> freq_out = {},
                             Allocator* alloc = nullptr);

// Impulse response decay length (default 5e-5 threshold, capped at 8192).
[[nodiscard]] Result<usize> impzlength(ArrayRef<f64> b, ArrayRef<f64> a,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> impzlength(ArrayRef<f64> b, ArrayRef<f64> a, f64 tol,
                                       Allocator* alloc = nullptr);

// Impulse and unit-step responses (`n` samples; writes `h_out` / `s_out` and optional `t_out`).
[[nodiscard]] Error impz(ArrayRef<f64> b, ArrayRef<f64> a, usize n, MutArrayRef<f64> h_out,
                         MutArrayRef<f64> t_out = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error stepz(ArrayRef<f64> b, ArrayRef<f64> a, usize n, MutArrayRef<f64> s_out,
                          MutArrayRef<f64> t_out = {}, Allocator* alloc = nullptr);

// Phase delay -phi(w)/w (NaN at w == 0) and zero-phase response Hr(w).
[[nodiscard]] Error phasedelay(ArrayRef<f64> b, ArrayRef<f64> a, usize npts,
                               MutArrayRef<f64> pd_out, MutArrayRef<f64> w_out) noexcept;
[[nodiscard]] Error zerophase(ArrayRef<f64> b, ArrayRef<f64> a, usize npts,
                              MutArrayRef<f64> hr_out, MutArrayRef<f64> w_out = {}) noexcept;

// Polynomial root radial scaling: b(i, k) = p(i, k) * factor(k).
[[nodiscard]] Error polyscale(MatRef<f64> p, ArrayRef<f64> scale, MutMatRef<f64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error polyscale(MatRef<c64> p, ArrayRef<c64> scale, MutMatRef<c64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error polyscale_outer(ArrayRef<f64> p_col, ArrayRef<f64> scale, MutMatRef<f64> out,
                                    Allocator* alloc = nullptr);
[[nodiscard]] Error polyscale_outer(ArrayRef<c64> p_col, ArrayRef<c64> scale, MutMatRef<c64> out,
                                    Allocator* alloc = nullptr);

// Minimum-phase polynomial stabilization: reflects roots with |r| > 1 to 1 / conj(r).
// Writes `a.size()` coefficients into `out` (`out.size() >= a.size()`).
[[nodiscard]] Error polystab(ArrayRef<f64> a, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error polystab(ArrayRef<c64> a, MutArrayRef<c64> out, Allocator* alloc = nullptr);

// ============================================================================
// Filter Representation Conversions (ZPK / TF / SOS / State-Space)
// ============================================================================

struct SosResultF32 {
    Array<f32> sos; // L x 6 column-major
    usize num_sections = 0;
    f32 gain = 1.0f;

    SosResultF32() noexcept = default;
    explicit SosResultF32(Allocator* alloc) noexcept : sos(alloc) {}
    SosResultF32(Array<f32> sos_in, usize num_sections_in, f32 gain_in = 1.0f) noexcept
        : sos(keel::move(sos_in)), num_sections(num_sections_in), gain(gain_in) {}

    [[nodiscard]] MatRef<f32> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f32>(sos.as_ref(), num_sections, 6);
    }

    // Distributes `gain` evenly across all section numerators (`|gain|^{1/L}`) and sets `gain = 1`.
    [[nodiscard]] Result<SosResultF32> with_embedded_gain(Allocator* alloc = nullptr) const;
};

struct SosResult {
    Array<f64> sos; // L x 6 column-major
    usize num_sections = 0;
    f64 gain = 1.0;

    SosResult() noexcept = default;
    explicit SosResult(Allocator* alloc) noexcept : sos(alloc) {}
    SosResult(Array<f64> sos_in, usize num_sections_in, f64 gain_in = 1.0) noexcept
        : sos(keel::move(sos_in)), num_sections(num_sections_in), gain(gain_in) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(sos.as_ref(), num_sections, 6);
    }

    // Distributes `gain` evenly across all section numerators (`|gain|^{1/L}`) and sets `gain = 1`.
    [[nodiscard]] Result<SosResult> with_embedded_gain(Allocator* alloc = nullptr) const;

    // Converts to single-precision SOS after distributing `gain` evenly across sections in `f64`
    // so high-order (`n = 32..64`) filters never overflow single-precision section accumulators.
    [[nodiscard]] Result<SosResultF32> to_f32(Allocator* alloc = nullptr) const;
};

struct StateSpaceResult {
    Array<f64> a; // N x N column-major
    Array<f64> b; // N x 1
    Array<f64> c; // 1 x N
    f64 d = 0.0;
    usize order = 0;

    StateSpaceResult() noexcept = default;
    explicit StateSpaceResult(Allocator* alloc) noexcept : a(alloc), b(alloc), c(alloc) {}
    StateSpaceResult(Array<f64> a_in, Array<f64> b_in, Array<f64> c_in, f64 d_in,
                     usize order_in) noexcept
        : a(keel::move(a_in)), b(keel::move(b_in)), c(keel::move(c_in)), d(d_in), order(order_in) {}

    [[nodiscard]] MatRef<f64> a_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(a.as_ref(), order, order);
    }
    [[nodiscard]] MatRef<f64> b_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(b.as_ref(), order, 1);
    }
    [[nodiscard]] MatRef<f64> c_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(c.as_ref(), 1, order);
    }
    [[nodiscard]] MatRef<f64> d_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(ArrayRef<f64>(&d, 1), 1, 1);
    }
};

enum class SosOrder : u8 {
    Up = 0,
    Down,
};

enum class SosScale : u8 {
    None = 0,
    Inf,
    Two,
};

struct SimoStateSpaceResult {
    Array<f64> a; // N x N column-major
    Array<f64> b; // N x 1
    Array<f64> c; // M x N column-major
    Array<f64> d; // M x 1
    usize order = 0;
    usize outputs = 0;

    SimoStateSpaceResult() noexcept = default;
    explicit SimoStateSpaceResult(Allocator* alloc) noexcept
        : a(alloc), b(alloc), c(alloc), d(alloc) {}
};

[[nodiscard]] Result<SosResult> zp2sos(ArrayRef<c64> zeros, ArrayRef<c64> poles, f64 gain,
                                       bool surplus_at_origin, Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> zp2sos(ArrayRef<c64> zeros, ArrayRef<c64> poles, f64 gain,
                                       SosOrder order, SosScale scale, bool surplus_at_origin,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> tf2sos(ArrayRef<c64> b, ArrayRef<c64> a,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> tf2sos(ArrayRef<c64> b, ArrayRef<c64> a, SosOrder order,
                                       SosScale scale, Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> tf2sos(ArrayRef<f64> b, ArrayRef<f64> a,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<SosResult> tf2sos(ArrayRef<f64> b, ArrayRef<f64> a, SosOrder order,
                                       SosScale scale, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> sos2tf(MatRef<f64> sos, f64 gain, Allocator* alloc = nullptr);
[[nodiscard]] Result<ZpkResult> sos2zp(MatRef<f64> sos, f64 gain, Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> tf2ss(ArrayRef<f64> b, ArrayRef<f64> a,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<SimoStateSpaceResult> tf2ss_simo(MatRef<f64> b, ArrayRef<f64> a,
                                                      Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> ss2tf(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d,
                                     Allocator* alloc = nullptr);

// State-space cascade realization, analog frequency transformations, bilinear, and IIR SS designs.
[[nodiscard]] Result<StateSpaceResult> zp2ss_cascade(ArrayRef<c64> z, ArrayRef<c64> p, f64 k,
                                                     Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> lp2lp_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c,
                                                f64 d, f64 wo, Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> lp2hp_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c,
                                                f64 d, f64 wo, Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> lp2bp_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c,
                                                f64 d, f64 wo, f64 bw, Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> lp2bs_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c,
                                                f64 d, f64 wo, f64 bw, Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> bilinear_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c,
                                                   f64 d, f64 fs, f64 fp = 0.0,
                                                   Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> butter_ss(i32 n, ArrayRef<f64> wn, FilterType ftype,
                                                 bool analog = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> cheby1_ss(i32 n, f64 rp_db, ArrayRef<f64> wn,
                                                 FilterType ftype, bool analog = false,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> cheby2_ss(i32 n, f64 rs_db, ArrayRef<f64> wn,
                                                 FilterType ftype, bool analog = false,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> ellip_ss(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn,
                                                FilterType ftype, bool analog = false,
                                                Allocator* alloc = nullptr);
[[nodiscard]] Result<StateSpaceResult> besself_ss(i32 n, ArrayRef<f64> wn, FilterType ftype,
                                                  bool analog = true,
                                                  BesselNorm norm = BesselNorm::Phase,
                                                  Allocator* alloc = nullptr);

// Scale cascaded transfer-function numerator rows (`K x Q` column-major) by `sv`
// (`sv.size() == 1` overall scalar or `sv.size() == K + 1` per-section + overall scale).
[[nodiscard]] Error scale_filter_sections(MatRef<f64> ctf_num, ArrayRef<f64> sv,
                                          MutMatRef<f64> out) noexcept;
[[nodiscard]] Error scale_filter_sections(MatRef<c64> ctf_num, ArrayRef<c64> sv,
                                          MutMatRef<c64> out) noexcept;

// ============================================================================
// Convolution, Deconvolution & Correlation Extensions
// ============================================================================

enum class XcorrScale : u8 {
    None = 0,
    Biased,
    Unbiased,
    Coeff,
};

struct DeconvResult {
    Array<f64> q;
    Array<f64> r;

    DeconvResult() noexcept = default;
    explicit DeconvResult(Allocator* alloc) noexcept : q(alloc), r(alloc) {}
    DeconvResult(Array<f64> q_in, Array<f64> r_in) noexcept : q(keel::move(q_in)), r(keel::move(r_in)) {}
};

struct DeconvComplexResult {
    Array<c64> q;
    Array<c64> r;

    DeconvComplexResult() noexcept = default;
    explicit DeconvComplexResult(Allocator* alloc) noexcept : q(alloc), r(alloc) {}
    DeconvComplexResult(Array<c64> q_in, Array<c64> r_in) noexcept
        : q(keel::move(q_in)), r(keel::move(r_in)) {}
};

struct TfComplexResult {
    Array<c64> b;
    Array<c64> a;

    TfComplexResult() noexcept = default;
    explicit TfComplexResult(Allocator* alloc) noexcept : b(alloc), a(alloc) {}
    TfComplexResult(Array<c64> b_in, Array<c64> a_in) noexcept
        : b(keel::move(b_in)), a(keel::move(a_in)) {}
};

[[nodiscard]] constexpr usize xcov_length(usize nx, usize ny, i32 maxlag = -1) noexcept {
    if (maxlag >= 0) {
        return 2 * keel::as<usize>(maxlag) + 1;
    }
    const usize n_max = (nx > ny) ? nx : ny;
    return (n_max > 0) ? (2 * n_max - 1) : 0;
}

enum class ConvShape : u8 {
    Full = 0,
    Same,
    Valid,
};

[[nodiscard]] constexpr usize conv_1d_shaped_len(usize na, usize nb, ConvShape shape) noexcept {
    if (na == 0u || nb == 0u) return 0u;
    if (shape == ConvShape::Same) return na;
    if (shape == ConvShape::Valid) return (na >= nb) ? (na - nb + 1u) : (nb - na + 1u);
    return na + nb - 1u;
}

constexpr void conv_2d_shaped_dims(usize m, usize n, usize p, usize q, ConvShape shape,
                                   usize& out_r, usize& out_c) noexcept {
    if (m == 0u || n == 0u || p == 0u || q == 0u) {
        out_r = 0u;
        out_c = 0u;
        return;
    }
    if (shape == ConvShape::Same) {
        out_r = m;
        out_c = n;
    } else if (shape == ConvShape::Valid) {
        out_r = (m >= p) ? (m - p + 1u) : 0u;
        out_c = (n >= q) ? (n - q + 1u) : 0u;
    } else {
        out_r = m + p - 1u;
        out_c = n + q - 1u;
    }
}

constexpr void conv_3d_shaped_dims(usize m, usize n, usize mp, usize p, usize q, usize pp,
                                   ConvShape shape, usize& out_r, usize& out_c,
                                   usize& out_p) noexcept {
    if (m == 0u || n == 0u || mp == 0u || p == 0u || q == 0u || pp == 0u) {
        out_r = out_c = out_p = 0u;
        return;
    }
    if (shape == ConvShape::Same) {
        out_r = m;
        out_c = n;
        out_p = mp;
    } else if (shape == ConvShape::Valid) {
        if (m < p || n < q || mp < pp) {
            out_r = out_c = out_p = 0u;
        } else {
            out_r = m - p + 1u;
            out_c = n - q + 1u;
            out_p = mp - pp + 1u;
        }
    } else {
        out_r = m + p - 1u;
        out_c = n + q - 1u;
        out_p = mp + pp - 1u;
    }
}

// Automatic direct/FFT 1-D linear convolution (`out.size() >= a.size() + b.size() - 1`).
[[nodiscard]] Error conv_1d_auto(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error conv_1d_auto(ArrayRef<f32> a, ArrayRef<f32> b, MutArrayRef<f32> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error conv_1d_auto(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<c64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error conv_1d_auto(ArrayRef<c32> a, ArrayRef<c32> b, MutArrayRef<c32> out,
                                 Allocator* alloc = nullptr);

// Shaped 1-D / 2-D / 3-D / N-D linear convolution & 2-D correlation (`filter2`).
[[nodiscard]] Error conv_1d_shaped(ArrayRef<f64> a, ArrayRef<f64> b, ConvShape shape,
                                   MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error conv_1d_shaped(ArrayRef<c64> a, ArrayRef<c64> b, ConvShape shape,
                                   MutArrayRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error conv_2d_shaped(MatRef<f64> a, MatRef<f64> b, ConvShape shape,
                                   MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error conv_2d_shaped(MatRef<c64> a, MatRef<c64> b, ConvShape shape,
                                   MutMatRef<c64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error conv_2d_separable(ArrayRef<f64> hcol, ArrayRef<f64> hrow, MatRef<f64> a,
                                      ConvShape shape, MutMatRef<f64> out,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error conv_2d_separable(ArrayRef<c64> hcol, ArrayRef<c64> hrow, MatRef<c64> a,
                                      ConvShape shape, MutMatRef<c64> out,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error filter_2d(MatRef<f64> h, MatRef<f64> x, ConvShape shape, MutMatRef<f64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error filter_2d(MatRef<c64> h, MatRef<c64> x, ConvShape shape, MutMatRef<c64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error conv_3d_shaped(VolRef<f64> a, VolRef<f64> b, ConvShape shape,
                                   MutVolRef<f64> out) noexcept;
[[nodiscard]] Error conv_3d_shaped(VolRef<f32> a, VolRef<f32> b, ConvShape shape,
                                   MutVolRef<f32> out) noexcept;
[[nodiscard]] Error conv_nd_output_shape(ArrayRef<usize> sa, ArrayRef<usize> sb,
                                         ConvShape shape, MutArrayRef<usize> out,
                                         bool* out_empty = nullptr) noexcept;
[[nodiscard]] Error conv_nd_shaped(ArrayRef<f64> a, ArrayRef<usize> sa, ArrayRef<f64> b,
                                   ArrayRef<usize> sb, ConvShape shape, MutArrayRef<f64> out,
                                   Allocator* alloc = nullptr);

// Modulo-n circular convolution (`n == 0` uses linear length `x.size() + y.size() - 1`).
[[nodiscard]] Error cconv(ArrayRef<f64> x, ArrayRef<f64> y, usize n, MutArrayRef<f64> out,
                          Allocator* alloc = nullptr);
[[nodiscard]] Error cconv(ArrayRef<c64> x, ArrayRef<c64> y, usize n, MutArrayRef<c64> out,
                          Allocator* alloc = nullptr);

// Polynomial deconvolution b = conv(a, q) + r.
[[nodiscard]] Result<DeconvResult> deconv(ArrayRef<f64> b, ArrayRef<f64> a,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<DeconvComplexResult> deconv(ArrayRef<c64> b, ArrayRef<c64> a,
                                                 Allocator* alloc = nullptr);

// Full cross-correlation (`len = 2 * max(nx, ny) - 1`, lags `-(max-1)..+(max-1)`).
[[nodiscard]] Error xcorr(ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> r_out,
                          MutArrayRef<f64> lags_out = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error xcorr(ArrayRef<c64> x, ArrayRef<c64> y, MutArrayRef<c64> r_out,
                          MutArrayRef<f64> lags_out = {}, Allocator* alloc = nullptr);

// Scaled and maxlag-bounded cross-correlation (`r_out.size() >= xcov_length(nx, ny, maxlag)`).
[[nodiscard]] Error xcorr(ArrayRef<f64> x, ArrayRef<f64> y, i32 maxlag, XcorrScale scale,
                          MutArrayRef<f64> r_out, MutArrayRef<f64> lags_out = {},
                          Allocator* alloc = nullptr);
[[nodiscard]] Error xcorr(ArrayRef<c64> x, ArrayRef<c64> y, i32 maxlag, XcorrScale scale,
                          MutArrayRef<c64> r_out, MutArrayRef<f64> lags_out = {},
                          Allocator* alloc = nullptr);

// Cross-covariance (mean-removed cross-correlation; `c_out.size() >= xcov_length(nx, ny, maxlag)`).
[[nodiscard]] Error xcov(ArrayRef<f64> x, ArrayRef<f64> y, i32 maxlag, XcorrScale scale,
                         MutArrayRef<f64> c_out, MutArrayRef<f64> lags_out = {},
                         Allocator* alloc = nullptr);
[[nodiscard]] Error xcov(ArrayRef<c64> x, ArrayRef<c64> y, i32 maxlag, XcorrScale scale,
                         MutArrayRef<c64> c_out, MutArrayRef<f64> lags_out = {},
                         Allocator* alloc = nullptr);

// 2-D cross-correlation (column-major `ra x ca` and `rb x cb` -> `(ra+rb-1) x (ca+cb-1)`).
[[nodiscard]] Error xcorr2(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out,
                           Allocator* alloc = nullptr);
[[nodiscard]] Error xcorr2(MatRef<c64> a, MatRef<c64> b, MutMatRef<c64> out) noexcept;

// Estimate integer sample delay between `x` and `y` (`max_lag <= 0` searches all lags).
[[nodiscard]] Result<i64> finddelay(ArrayRef<f64> x, ArrayRef<f64> y, i64 max_lag = 0,
                                    Allocator* alloc = nullptr);

// ============================================================================
// Additional Transforms: DFT Matrix, DST, Cepstrum & Chirp Z-Transform
// ============================================================================

// N x N column-major DFT matrix W(k, n) = exp(-2*pi*i * k * n / N).
[[nodiscard]] Error dftmtx(MutMatRef<c64> out) noexcept;

// Type-II Discrete Sine Transform and its inverse (`out.size() >= n_out`).
[[nodiscard]] Error dst(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error dst(ArrayRef<f64> x, usize n_out, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error idst(ArrayRef<f64> y, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error idst(ArrayRef<f64> y, usize n_out, MutArrayRef<f64> out) noexcept;

// Real cepstrum and minimum-phase reconstruction.
[[nodiscard]] Error rceps(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error rceps_minphase(ArrayRef<f64> x, MutArrayRef<f64> cep_out,
                                   MutArrayRef<f64> minphase_out, Allocator* alloc = nullptr);

// Complex cepstrum (returns circular delay `nd` removed) and inverse complex cepstrum.
[[nodiscard]] Result<f64> cceps(ArrayRef<f64> x, MutArrayRef<f64> out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> cceps(ArrayRef<f64> x, usize n_fft, MutArrayRef<f64> out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error icceps(ArrayRef<f64> c, MutArrayRef<f64> out, Allocator* alloc = nullptr);

// Chirp Z-Transform via Bluestein convolution: Y[k] = sum_{n=0}^{N-1} x[n] * a^{-n} * w^{n*k}.
[[nodiscard]] Error czt(ArrayRef<c64> x, usize m, c64 w, c64 a, MutArrayRef<c64> out,
                        Allocator* alloc = nullptr);
[[nodiscard]] Error czt(ArrayRef<f64> x, usize m, c64 w, c64 a, MutArrayRef<c64> out,
                        Allocator* alloc = nullptr);
[[nodiscard]] Error czt_batch(MatRef<c64> x, usize m, c64 w, c64 a, MutMatRef<c64> out,
                              Allocator* alloc = nullptr);
[[nodiscard]] Error czt_batch(MatRef<f64> x, usize m, c64 w, c64 a, MutMatRef<c64> out,
                              Allocator* alloc = nullptr);

// 2-D and N-D column-major Fourier-domain periodic resampling along 0-based `axis`.
[[nodiscard]] Error interpft_2d(MatRef<c64> x, usize n_out, u8 axis, MutMatRef<c64> out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error interpft_nd(ArrayRef<c64> x, ArrayRef<usize> dims_in, usize n_out,
                                usize axis, MutArrayRef<c64> out, Allocator* alloc = nullptr);

// ============================================================================
// Multirate Extensions (decimate & resample)
// ============================================================================

struct ResampleResult {
    Array<f64> y;
    Array<f64> b;

    ResampleResult() noexcept = default;
    explicit ResampleResult(Allocator* alloc) noexcept : y(alloc), b(alloc) {}
    ResampleResult(Array<f64> y_in, Array<f64> b_in) noexcept : y(keel::move(y_in)), b(keel::move(b_in)) {}
};

struct ResampleResultF32 {
    Array<f32> y;
    Array<f32> b;

    ResampleResultF32() noexcept = default;
    explicit ResampleResultF32(Allocator* alloc) noexcept : y(alloc), b(alloc) {}
    ResampleResultF32(Array<f32> y_in, Array<f32> b_in) noexcept
        : y(keel::move(y_in)), b(keel::move(b_in)) {}
};

// Anti-aliased integer decimation (order-8 Chebyshev I, Rp=0.05 dB, zero-phase filtfilt).
[[nodiscard]] Result<Array<f64>> decimate(ArrayRef<f64> x, usize factor,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> decimate_iir(ArrayRef<f64> x, usize factor, i32 order = 8,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> decimate_fir(ArrayRef<f64> x, usize factor, i32 order = 30,
                                              Allocator* alloc = nullptr);

struct InterpResult {
    Array<f64> y;
    Array<f64> b;

    InterpResult() noexcept = default;
    explicit InterpResult(Allocator* alloc) noexcept : y(alloc), b(alloc) {}
    InterpResult(Array<f64> y_in, Array<f64> b_in) noexcept
        : y(keel::move(y_in)), b(keel::move(b_in)) {}
};

[[nodiscard]] Result<InterpResult> interp_with_filter(ArrayRef<f64> x, usize r, i32 l = 4,
                                                      f64 alpha = 0.5, Allocator* alloc = nullptr);

enum class ResampleInterpMethod : u8 {
    Linear = 0,
    Pchip = 1,
    Spline = 2,
};

struct ResampleNonuniformResult {
    Array<f64> y;
    Array<f64> ty;
    Array<f64> b;

    ResampleNonuniformResult() noexcept = default;
    explicit ResampleNonuniformResult(Allocator* alloc) noexcept : y(alloc), ty(alloc), b(alloc) {}
    ResampleNonuniformResult(Array<f64> y_in, Array<f64> ty_in, Array<f64> b_in) noexcept
        : y(keel::move(y_in)), ty(keel::move(ty_in)), b(keel::move(b_in)) {}
};

[[nodiscard]] Result<ResampleNonuniformResult> resample_nonuniform(
    ArrayRef<f64> x, ArrayRef<f64> tx, f64 fs, usize p, usize q, ResampleInterpMethod method,
    Allocator* alloc = nullptr);
[[nodiscard]] Error resample_bno(ArrayRef<f64> x, usize b_ext, usize n_dim, usize o_ext,
                                 usize p, usize q, i32 n_order, f64 beta, MutArrayRef<f64> out,
                                 Array<f64>* b_out = nullptr, Allocator* alloc = nullptr);
[[nodiscard]] Error resample_nonuniform_bno(ArrayRef<f64> x, usize b_ext, usize n_dim, usize o_ext,
                                            ArrayRef<f64> tx, f64 fs, usize p, usize q,
                                            ResampleInterpMethod method, Array<f64>& out_flat,
                                            Array<f64>& ty_out, Array<f64>& b_out,
                                            usize* n_out_dim = nullptr,
                                            Allocator* alloc = nullptr);

// Rational resampling by p/q using Kaiser-windowed ideal sinc anti-alias filter + polyphase upfirdn.
[[nodiscard]] Result<Array<f64>> resample(ArrayRef<f64> x, usize p, usize q, i32 n_order = 10,
                                          f64 beta = 5.0, Allocator* alloc = nullptr);
[[nodiscard]] Result<ResampleResult> resample_with_filter(ArrayRef<f64> x, usize p, usize q,
                                                          i32 n_order = 10, f64 beta = 5.0,
                                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f32>> resample(ArrayRef<f32> x, usize p, usize q, i32 n_order = 10,
                                          f64 beta = 5.0, Allocator* alloc = nullptr);
[[nodiscard]] Result<ResampleResultF32> resample_with_filter(ArrayRef<f32> x, usize p, usize q,
                                                             i32 n_order = 10, f64 beta = 5.0,
                                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<c64>> resample(ArrayRef<c64> x, usize p, usize q, i32 n_order = 10,
                                          f64 beta = 5.0, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<c32>> resample(ArrayRef<c32> x, usize p, usize q, i32 n_order = 10,
                                          f64 beta = 5.0, Allocator* alloc = nullptr);

// ============================================================================
// Parametric Signal Modeling & Subspace Pseudospectra
// ============================================================================

struct LevinsonResult {
    Array<f64> a;
    f64 e = 0.0;
    Array<f64> k;

    LevinsonResult() noexcept = default;
    explicit LevinsonResult(Allocator* alloc) noexcept : a(alloc), k(alloc) {}
    LevinsonResult(Array<f64> a_in, f64 e_in, Array<f64> k_in) noexcept
        : a(keel::move(a_in)), e(e_in), k(keel::move(k_in)) {}
};

struct LevinsonComplexResult {
    Array<c64> a;
    f64 e = 0.0;
    Array<c64> k;

    LevinsonComplexResult() noexcept = default;
    explicit LevinsonComplexResult(Allocator* alloc) noexcept : a(alloc), k(alloc) {}
    LevinsonComplexResult(Array<c64> a_in, f64 e_in, Array<c64> k_in) noexcept
        : a(keel::move(a_in)), e(e_in), k(keel::move(k_in)) {}
};

struct RlevinsonResult {
    Array<f64> r;
    Array<f64> k;
    Array<f64> u;
    Array<f64> e;

    RlevinsonResult() noexcept = default;
    explicit RlevinsonResult(Allocator* alloc) noexcept : r(alloc), k(alloc), u(alloc), e(alloc) {}
    RlevinsonResult(Array<f64> r_in, Array<f64> k_in) noexcept
        : r(keel::move(r_in)), k(keel::move(k_in)) {}
    RlevinsonResult(Array<f64> r_in, Array<f64> k_in, Array<f64> u_in, Array<f64> e_in) noexcept
        : r(keel::move(r_in)), k(keel::move(k_in)), u(keel::move(u_in)), e(keel::move(e_in)) {}
};

struct RlevinsonComplexResult {
    Array<c64> r;
    Array<c64> k;
    Array<c64> u;
    Array<f64> e;

    RlevinsonComplexResult() noexcept = default;
    explicit RlevinsonComplexResult(Allocator* alloc) noexcept
        : r(alloc), k(alloc), u(alloc), e(alloc) {}
    RlevinsonComplexResult(Array<c64> r_in, Array<c64> k_in, Array<c64> u_in,
                           Array<f64> e_in) noexcept
        : r(keel::move(r_in)), k(keel::move(k_in)), u(keel::move(u_in)), e(keel::move(e_in)) {}
};

struct ArResult {
    Array<f64> a;
    f64 e = 0.0;

    ArResult() noexcept = default;
    explicit ArResult(Allocator* alloc) noexcept : a(alloc) {}
    ArResult(Array<f64> a_in, f64 e_in) noexcept : a(keel::move(a_in)), e(e_in) {}
};

struct ArComplexResult {
    Array<c64> a;
    f64 e = 0.0;

    ArComplexResult() noexcept = default;
    explicit ArComplexResult(Allocator* alloc) noexcept : a(alloc) {}
    ArComplexResult(Array<c64> a_in, f64 e_in) noexcept : a(keel::move(a_in)), e(e_in) {}
};

// Levinson-Durbin recursion (`order < 0` uses `r.size() - 1`).
[[nodiscard]] Result<LevinsonResult> levinson(ArrayRef<f64> r, i32 order = -1,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<LevinsonComplexResult> levinson(ArrayRef<c64> r, i32 order = -1,
                                                     Allocator* alloc = nullptr);

// Step-down reverse Levinson: recover autocorrelation R, unit upper-triangular U, k, and e.
[[nodiscard]] Result<RlevinsonResult> rlevinson(ArrayRef<f64> a, f64 efinal,
                                                Allocator* alloc = nullptr);
[[nodiscard]] Result<RlevinsonComplexResult> rlevinson(ArrayRef<c64> a, f64 efinal,
                                                       Allocator* alloc = nullptr);

// AR model estimation: Yule-Walker, Burg, Covariance, Modified Covariance.
[[nodiscard]] Result<LevinsonResult> aryule(ArrayRef<f64> x, i32 order,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Error aryule_cols(MatRef<f64> x, i32 order, MutMatRef<f64> a_out,
                                MutArrayRef<f64> e_out, MutMatRef<f64> k_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Result<LevinsonResult> arburg(ArrayRef<f64> x, i32 order,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Result<LevinsonComplexResult> arburg(ArrayRef<c64> x, i32 order,
                                                   Allocator* alloc = nullptr);
[[nodiscard]] Error arburg_cols(MatRef<f64> x, i32 order, MutMatRef<f64> a_out,
                                MutArrayRef<f64> e_out, MutMatRef<f64> k_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error arburg_cols(MatRef<c64> x, i32 order, MutMatRef<c64> a_out,
                                MutArrayRef<f64> e_out, MutMatRef<c64> k_out,
                                Allocator* alloc = nullptr);
[[nodiscard]] Result<ArResult> arcov(ArrayRef<f64> x, i32 order, Allocator* alloc = nullptr);
[[nodiscard]] Result<ArComplexResult> arcov(ArrayRef<c64> x, i32 order, Allocator* alloc = nullptr);
[[nodiscard]] Result<ArResult> armcov(ArrayRef<f64> x, i32 order, Allocator* alloc = nullptr);
[[nodiscard]] Result<ArComplexResult> armcov(ArrayRef<c64> x, i32 order,
                                             Allocator* alloc = nullptr);

// Autocorrelation / reflection / polynomial / inverse-sine / log-area-ratio conversions.
[[nodiscard]] Error schurrc(ArrayRef<f64> r, MutArrayRef<f64> k_out, Allocator* alloc = nullptr);
[[nodiscard]] Error schurrc(ArrayRef<f64> r, MutArrayRef<f64> k_out, f64* e_out,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error schurrc_cols(MatRef<f64> r, MutMatRef<f64> k_out, MutArrayRef<f64> e_out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error rc2ac(ArrayRef<f64> k, f64 r0, MutArrayRef<f64> r_out,
                          Allocator* alloc = nullptr);
[[nodiscard]] Error rc2ac(ArrayRef<c64> k, f64 r0, MutArrayRef<c64> r_out,
                          Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> poly2rc(ArrayRef<f64> a, f64 efinal, MutArrayRef<f64> k_out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> poly2rc(ArrayRef<c64> a, f64 efinal, MutArrayRef<c64> k_out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> rc2poly(ArrayRef<f64> k, f64 r0, MutArrayRef<f64> a_out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error is2rc(ArrayRef<f64> is_in, MutArrayRef<f64> k_out) noexcept;
[[nodiscard]] Error rc2is(ArrayRef<f64> k, MutArrayRef<f64> is_out) noexcept;
[[nodiscard]] Error lar2rc(ArrayRef<f64> g, MutArrayRef<f64> k_out) noexcept;
[[nodiscard]] Error rc2lar(ArrayRef<f64> k, MutArrayRef<f64> g_out) noexcept;

// Prony and Steiglitz-McBride IIR time-domain modeling.
[[nodiscard]] Result<TfResult> prony(ArrayRef<f64> h, i32 nb, i32 na, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> stmcb(ArrayRef<f64> y, ArrayRef<f64> x_opt, i32 nb, i32 na,
                                     i32 niter, ArrayRef<f64> ai_opt = {},
                                     Allocator* alloc = nullptr);

// Autocorrelation data matrix X ((N + m) x (m + 1), column-major) with X' * X = R.
enum class CorrmtxMethod : u8 {
    Autocorrelation = 0,
    Prewindowed = 1,
    Postwindowed = 2,
    Covariance = 3,
    Modified = 4,
};

[[nodiscard]] usize corrmtx_rows(usize n, i32 m, CorrmtxMethod method) noexcept;
[[nodiscard]] Error corrmtx(ArrayRef<f64> x, i32 m, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error corrmtx(ArrayRef<f64> x, i32 m, CorrmtxMethod method, MutMatRef<f64> x_out,
                            MutMatRef<f64> r_out = {}) noexcept;
[[nodiscard]] Error corrmtx(ArrayRef<c64> x, i32 m, CorrmtxMethod method, MutMatRef<c64> x_out,
                            MutMatRef<c64> r_out = {}) noexcept;

// Line Spectral Frequencies <-> minimum-phase AR polynomial conversions.
[[nodiscard]] Error poly2lsf(ArrayRef<f64> a, MutArrayRef<f64> lsf_out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error lsf2poly(ArrayRef<f64> lsf, MutArrayRef<f64> a_out,
                             Allocator* alloc = nullptr);

// Frequency-domain Levi equation-error LSQ rational fitting (s-domain & z-domain).
[[nodiscard]] Result<TfResult> invfreqs(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> invfreqs(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na,
                                        ArrayRef<f64> wt, i32 iter, f64 tol,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> invfreqz(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<TfResult> invfreqz(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na,
                                        ArrayRef<f64> wt, i32 iter, f64 tol,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<TfComplexResult> invfreqs_complex(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb,
                                                        i32 na, ArrayRef<f64> wt = {}, i32 iter = 0,
                                                        f64 tol = 0.01, Allocator* alloc = nullptr);
[[nodiscard]] Result<TfComplexResult> invfreqz_complex(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb,
                                                        i32 na, ArrayRef<f64> wt = {}, i32 iter = 0,
                                                        f64 tol = 0.01, Allocator* alloc = nullptr);

// MUSIC & Eigenvector subspace pseudospectra (`p_out` & `f_out` length `nfft / 2 + 1` or `nfft`).
[[nodiscard]] Error pmusic(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, MutArrayRef<f64> p_out,
                           MutArrayRef<f64> f_out = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error peig(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, MutArrayRef<f64> p_out,
                         MutArrayRef<f64> f_out = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error pmusic_ext(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, StftRange range,
                               MutArrayRef<f64> p_out, MutArrayRef<f64> f_out = {},
                               Allocator* alloc = nullptr);
[[nodiscard]] Error pmusic_corr(MatRef<f64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                                MutArrayRef<f64> p_out, MutArrayRef<f64> f_out = {},
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pmusic_corr(MatRef<c64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                                MutArrayRef<f64> p_out, MutArrayRef<f64> f_out = {},
                                Allocator* alloc = nullptr);
[[nodiscard]] Error peig_ext(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, StftRange range,
                             MutArrayRef<f64> p_out, MutArrayRef<f64> f_out = {},
                             Allocator* alloc = nullptr);
[[nodiscard]] Error peig_corr(MatRef<f64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                              MutArrayRef<f64> p_out, MutArrayRef<f64> f_out = {},
                              Allocator* alloc = nullptr);
[[nodiscard]] Error peig_corr(MatRef<c64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                              MutArrayRef<f64> p_out, MutArrayRef<f64> f_out = {},
                              Allocator* alloc = nullptr);

// ============================================================================
// Spectral Metrics, pspectrum, Instantaneous Frequency & Vibration Analysis
// ============================================================================

struct FreqPowerResult {
    f64 freq = 0.0;
    f64 power = 0.0;
};

struct ObwResult {
    f64 bw = 0.0;
    f64 flo = 0.0;
    f64 fhi = 0.0;
    f64 power = 0.0;
};

struct PowerbwResult {
    f64 bw = 0.0;
    f64 flo = 0.0;
    f64 fhi = 0.0;
    f64 power = 0.0;
};

struct SnrResult {
    f64 snr_db = 0.0;
    f64 noise_pow_db = 0.0;
};

struct SinadResult {
    f64 sinad_db = 0.0;
    f64 dist_pow_db = 0.0;
};

struct ThdResult {
    f64 thd_db = 0.0;
    Array<f64> harm_pow_db;
    Array<f64> harm_freq;

    ThdResult() noexcept = default;
    explicit ThdResult(Allocator* alloc) noexcept : harm_pow_db(alloc), harm_freq(alloc) {}
    ThdResult(f64 db, Array<f64> hp, Array<f64> hf) noexcept
        : thd_db(db), harm_pow_db(keel::move(hp)), harm_freq(keel::move(hf)) {}
};

enum class PspectrumMode : u8 {
    Power = 0,
    Spectrogram,
};

struct PspectrumOptions {
    PspectrumMode mode = PspectrumMode::Power;
    f64 leakage = 0.5;
    f64 overlap_percent = -1.0;  // < 0 => auto from leakage
    f64 time_resolution = -1.0;  // <= 0 => auto
    f64 fmin = Limits<f64>::quiet_nan();
    f64 fmax = Limits<f64>::quiet_nan();
    Optional<bool> two_sided = kNullOpt;
    bool is_norm_freq = true;
    f64 fs = kTau;
    f64 t0 = 0.0;
};

struct PspectrumResult {
    Array<f64> p; // n_freq x n_cols column-major
    usize n_freq = 0;
    usize n_cols = 0;
    Array<f64> f; // n_freq
    Array<f64> t; // n_cols (empty in power mode)

    PspectrumResult() noexcept = default;
    explicit PspectrumResult(Allocator* alloc) noexcept : p(alloc), f(alloc), t(alloc) {}
    PspectrumResult(Array<f64> p_in, usize n_freq_in, usize n_cols_in, Array<f64> f_in,
                    Array<f64> t_in) noexcept
        : p(keel::move(p_in)), n_freq(n_freq_in), n_cols(n_cols_in), f(keel::move(f_in)), t(keel::move(t_in)) {}

    [[nodiscard]] MatRef<f64> p_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(p.as_ref(), n_freq, n_cols);
    }
};

struct RainflowCycle {
    f64 count = 0.0;
    f64 range = 0.0;
    f64 mean = 0.0;
    f64 start_idx = 0.0; // 0-based
    f64 end_idx = 0.0;   // 0-based
};

enum class EnvSpectrumMethod : u8 {
    Demod = 0,
    Hilbert = 1,
};

struct EnvSpectrumOptions {
    f64 fs = 0.0;
    EnvSpectrumMethod method = EnvSpectrumMethod::Demod;
    Optional<f64> band_lo = kNullOpt;
    Optional<f64> band_hi = kNullOpt;
    i32 filter_order = 50;
};

struct EnvSpectrumResult {
    Array<f64> es;
    Array<f64> f;

    EnvSpectrumResult() noexcept = default;
    explicit EnvSpectrumResult(Allocator* alloc) noexcept : es(alloc), f(alloc) {}
    EnvSpectrumResult(Array<f64> es_in, Array<f64> f_in) noexcept
        : es(keel::move(es_in)), f(keel::move(f_in)) {}
};

struct EnvSpectrumFullResult {
    Array<f64> es;
    Array<f64> f;
    Array<f64> env;
    Array<f64> t;

    EnvSpectrumFullResult() noexcept = default;
    explicit EnvSpectrumFullResult(Allocator* alloc) noexcept
        : es(alloc), f(alloc), env(alloc), t(alloc) {}
    EnvSpectrumFullResult(Array<f64> es_in, Array<f64> f_in, Array<f64> env_in,
                          Array<f64> t_in) noexcept
        : es(keel::move(es_in)), f(keel::move(f_in)), env(keel::move(env_in)), t(keel::move(t_in)) {}
};

struct TachoRpmResult {
    Array<f64> rpm;
    Array<f64> time;

    TachoRpmResult() noexcept = default;
    explicit TachoRpmResult(Allocator* alloc) noexcept : rpm(alloc), time(alloc) {}
    TachoRpmResult(Array<f64> rpm_in, Array<f64> time_in) noexcept
        : rpm(keel::move(rpm_in)), time(keel::move(time_in)) {}
};

struct TsaResult {
    Array<f64> avg;
    Array<f64> theta;

    TsaResult() noexcept = default;
    explicit TsaResult(Allocator* alloc) noexcept : avg(alloc), theta(alloc) {}
    TsaResult(Array<f64> avg_in, Array<f64> theta_in) noexcept
        : avg(keel::move(avg_in)), theta(keel::move(theta_in)) {}
};

// Bandpower from precomputed PSD (rectangular full-range or over [f_lo, f_hi]).
[[nodiscard]] Result<f64> bandpower_psd(ArrayRef<f64> pxx, ArrayRef<f64> f) noexcept;
[[nodiscard]] Result<f64> bandpower_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, f64 f_lo,
                                        f64 f_hi) noexcept;
[[nodiscard]] Error bandpower_cols(MatRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error bandpower_cols(MatRef<c64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error bandpower_time_cols(MatRef<f64> x, f64 fs, f64 f_lo, f64 f_hi,
                                        MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error bandpower_time_cols(MatRef<c64> x, f64 fs, f64 f_lo, f64 f_hi,
                                        MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error bandpower_psd_cols(MatRef<f64> pxx, ArrayRef<f64> f, Optional<f64> f_lo,
                                       Optional<f64> f_hi, MutArrayRef<f64> out) noexcept;

// Time-series & PSD spectral measurements (`fs <= 0` => normalized radian frequency [0, pi]).
[[nodiscard]] Result<f64> bandpower_time(ArrayRef<f64> x, f64 fs, f64 f_lo, f64 f_hi,
                                         Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> meanfreq_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<FreqPowerResult> meanfreq_psd(ArrayRef<f64> pxx, ArrayRef<f64> f,
                                                   Optional<f64> f_lo = kNullOpt,
                                                   Optional<f64> f_hi = kNullOpt) noexcept;
[[nodiscard]] Result<FreqPowerResult> meanfreq_time_ext(ArrayRef<f64> x, f64 fs,
                                                        Optional<f64> f_lo = kNullOpt,
                                                        Optional<f64> f_hi = kNullOpt,
                                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> medfreq_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<FreqPowerResult> medfreq_psd(ArrayRef<f64> pxx, ArrayRef<f64> f,
                                                  Optional<f64> f_lo = kNullOpt,
                                                  Optional<f64> f_hi = kNullOpt,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<FreqPowerResult> medfreq_time_ext(ArrayRef<f64> x, f64 fs,
                                                       Optional<f64> f_lo = kNullOpt,
                                                       Optional<f64> f_hi = kNullOpt,
                                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> enbw(ArrayRef<f64> window, f64 fs) noexcept;
[[nodiscard]] Result<ObwResult> obw_time(ArrayRef<f64> x, f64 fs, f64 pct = 0.99,
                                         Allocator* alloc = nullptr);
[[nodiscard]] Result<ObwResult> obw_psd(ArrayRef<f64> pxx, ArrayRef<f64> f,
                                        Optional<f64> f_lo = kNullOpt,
                                        Optional<f64> f_hi = kNullOpt, f64 pct = 0.99,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<ObwResult> obw_time_ext(ArrayRef<f64> x, f64 fs,
                                             Optional<f64> f_lo = kNullOpt,
                                             Optional<f64> f_hi = kNullOpt, f64 pct = 0.99,
                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> powerbw_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<PowerbwResult> powerbw_psd(ArrayRef<f64> pxx, ArrayRef<f64> f,
                                                Optional<f64> f_lo = kNullOpt,
                                                Optional<f64> f_hi = kNullOpt, f64 r_db = 0.0,
                                                Allocator* alloc = nullptr);
[[nodiscard]] Result<PowerbwResult> powerbw_time_ext(ArrayRef<f64> x, f64 fs,
                                                     Optional<f64> f_lo = kNullOpt,
                                                     Optional<f64> f_hi = kNullOpt, f64 r_db = 0.0,
                                                     Allocator* alloc = nullptr);

// Spectral shape descriptors.
[[nodiscard]] Result<f64> spectral_crest(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> spectral_flatness(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> spectral_entropy(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> spectral_kurtosis(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> spectral_skewness(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);

struct SfdrFullResult {
    f64 sfdr_db = 0.0;
    f64 spur_power_db = 0.0;
    f64 spur_freq = 0.0;
};

// Harmonic distortion / SNR family (Kaiser beta=38 periodogram, time & PSD/power modes).
[[nodiscard]] Result<f64> snr_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<SnrResult> snr_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                                        i32 n_harm = 6, bool aliased = false,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<SnrResult> snr_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 rbw,
                                          i32 n_harm = 6, bool aliased = false,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<SnrResult> snr_time_ext(ArrayRef<f64> x, f64 fs, i32 n_harm = 6,
                                             bool aliased = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> sinad_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<SinadResult> sinad_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Result<SinadResult> sinad_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 rbw,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<SinadResult> sinad_time_ext(ArrayRef<f64> x, f64 fs,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> thd_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<ThdResult> thd_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                                        i32 n_harm = 6, bool aliased = false,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<ThdResult> thd_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 rbw,
                                          i32 n_harm = 6, bool aliased = false,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<ThdResult> thd_time_ext(ArrayRef<f64> x, f64 fs, i32 n_harm = 6,
                                             bool aliased = false, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> sfdr_time(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<SfdrFullResult> sfdr_full_time(ArrayRef<f64> x, f64 fs,
                                                    Allocator* alloc = nullptr);
[[nodiscard]] Result<SfdrFullResult> sfdr_full_time_msd(ArrayRef<f64> x, f64 fs,
                                                        f64 min_spur_dist,
                                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<SfdrFullResult> sfdr_power(ArrayRef<f64> sxx, ArrayRef<f64> f,
                                                f64 min_spur_dist = 0.0,
                                                Allocator* alloc = nullptr);

// Zoom-CZT power spectrum & spectrogram (`x` is `n_samples x n_channels` column-major).
[[nodiscard]] Result<PspectrumResult> pspectrum(MatRef<f64> x, const PspectrumOptions& opts = {},
                                                Allocator* alloc = nullptr);
[[nodiscard]] Result<PspectrumResult> pspectrum(MatRef<c64> x, const PspectrumOptions& opts = {},
                                                Allocator* alloc = nullptr);

// Instantaneous frequency (Hilbert & spectrogram first moment) and instantaneous bandwidth.
[[nodiscard]] Error instfreq_hilbert(ArrayRef<f64> x, f64 fs, f64 t0, MutArrayRef<f64> f_out,
                                     MutArrayRef<f64> t_out = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error instfreq_from_spec(MatRef<f64> p, ArrayRef<f64> f,
                                       MutArrayRef<f64> out_if) noexcept;
[[nodiscard]] Error instbw_from_spec(MatRef<f64> p, ArrayRef<f64> f,
                                     MutArrayRef<f64> out_ibw) noexcept;

// Vibration analysis: envelope spectrum, tachometer RPM, ASTM E1049-85 rainflow, TSA.
[[nodiscard]] Result<EnvSpectrumResult> envspectrum(ArrayRef<f64> x, f64 fs,
                                                    Allocator* alloc = nullptr);
[[nodiscard]] Result<EnvSpectrumFullResult> envspectrum_full(ArrayRef<f64> x,
                                                             const EnvSpectrumOptions& opts,
                                                             Allocator* alloc = nullptr);
[[nodiscard]] Result<TachoRpmResult> tachorpm(ArrayRef<f64> x, f64 fs,
                                              Optional<f64> threshold = kNullOpt, i32 ppr = 1,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<RainflowCycle>> rainflow(ArrayRef<f64> x, Allocator* alloc = nullptr);
[[nodiscard]] Result<TsaResult> tsa(ArrayRef<f64> x, f64 fs, ArrayRef<f64> rpm, f64 fs_rpm,
                                    i32 n_per_rev, Allocator* alloc = nullptr);

enum class TachoFitType : u8 { Smooth = 0, Linear = 1 };

struct TachoRpmOptions {
    f64 ppr = 1.0;
    bool has_state_levels = false;
    f64 low = 0.0;
    f64 high = 0.0;
    f64 output_fs = 0.0;
    TachoFitType fit_type = TachoFitType::Smooth;
    i32 fit_points = 10;
};

struct TachoRpmFullResult {
    Array<f64> rpm;
    Array<f64> time;
    Array<f64> tp;

    TachoRpmFullResult() noexcept = default;
    explicit TachoRpmFullResult(Allocator* alloc) noexcept : rpm(alloc), time(alloc), tp(alloc) {}
    TachoRpmFullResult(Array<f64> r, Array<f64> t_in, Array<f64> tp_in) noexcept
        : rpm(keel::move(r)), time(keel::move(t_in)), tp(keel::move(tp_in)) {}
};

struct RainflowFullResult {
    Array<f64> cycles; // M x 5 column-major
    usize num_cycles = 0;
    Array<f64> rm;     // nr x nm column-major
    usize rm_rows = 0;
    usize rm_cols = 0;
    Array<f64> rmr;
    Array<f64> rmm;
    Array<f64> idx;    // 1-based reversal indices

    RainflowFullResult() noexcept = default;
    explicit RainflowFullResult(Allocator* alloc) noexcept
        : cycles(alloc), rm(alloc), rmr(alloc), rmm(alloc), idx(alloc) {}
};

enum class TsaMethod : u8 { Linear = 0, Pchip = 1, Spline = 2, Cubic = 3, Fft = 4 };

struct TsaOptions {
    TsaMethod method = TsaMethod::Linear;
    i32 num_rotations = 1;
    f64 pulses_per_rot = 1.0;
    i32 resample_factor = 1;
};

struct TsaFullResult {
    Array<f64> avg;
    Array<f64> time;
    Array<f64> phase;
    f64 rpm = 0.0;

    TsaFullResult() noexcept = default;
    explicit TsaFullResult(Allocator* alloc) noexcept : avg(alloc), time(alloc), phase(alloc) {}
    TsaFullResult(Array<f64> a, Array<f64> t_in, Array<f64> p_in, f64 r_in) noexcept
        : avg(keel::move(a)), time(keel::move(t_in)), phase(keel::move(p_in)), rpm(r_in) {}
};

[[nodiscard]] Result<TachoRpmFullResult> tachorpm_full(ArrayRef<f64> x, f64 fs,
                                                       const TachoRpmOptions& opts,
                                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<RainflowFullResult> rainflow_full(ArrayRef<f64> x, f64 fs, ArrayRef<f64> t,
                                                       bool is_ext, bool want_hist,
                                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<TsaFullResult> tsa_full(ArrayRef<f64> x, ArrayRef<f64> t_in, f64 fs,
                                             ArrayRef<f64> tp, const TsaOptions& opts,
                                             Allocator* alloc = nullptr);

// ============================================================================
// Waveform Generation & Analog Modulation
// ============================================================================

enum class PulstranKind : u8 {
    Rectpuls = 0,
    Tripuls,
    Gauspuls,
};

enum class ChirpMethod : u8 {
    Linear = 0,
    Quadratic,
    Logarithmic,
};

enum class ChirpQuadShape : u8 {
    Default = 0,
    Convex,
    Concave,
};

enum class ModulationMethod : u8 {
    Am = 0,
    AmdsbTc,
    Amssb,
    Fm,
    Pm,
    Qam,
};

[[nodiscard]] Error rectpuls(ArrayRef<f64> t, f64 w, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error tripuls(ArrayRef<f64> t, f64 w, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error tripuls(ArrayRef<f64> t, f64 w, f64 skew, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error gauspuls(ArrayRef<f64> t, f64 fc, f64 bw, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error gauspuls(ArrayRef<f64> t, f64 fc, f64 bw, f64 bwr, MutArrayRef<f64> yi,
                             MutArrayRef<f64> yq = {}, MutArrayRef<f64> ye = {}) noexcept;
[[nodiscard]] Result<f64> gauspuls_cutoff(f64 fc, f64 bw, f64 bwr = -6.0,
                                          f64 tpe = -60.0) noexcept;
[[nodiscard]] Error pulstran_builtin(ArrayRef<f64> t, ArrayRef<f64> d, PulstranKind kind,
                                     f64 fc_or_w, f64 bw, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error pulstran_builtin_ext(ArrayRef<f64> t, ArrayRef<f64> delays,
                                         ArrayRef<f64> gains, PulstranKind kind, f64 p1, f64 p2,
                                         f64 p3, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error square(ArrayRef<f64> t, f64 duty, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error sawtooth(ArrayRef<f64> t, f64 width, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error sinc(ArrayRef<f64> t, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error sinc(ArrayRef<f32> t, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error sinc(ArrayRef<c64> t, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error sinc(ArrayRef<c32> t, MutArrayRef<c32> out) noexcept;
[[nodiscard]] Error gmonopuls(ArrayRef<f64> t, f64 fc, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Result<f64> gmonopuls_cutoff(f64 fc) noexcept;
[[nodiscard]] Error diric(ArrayRef<f64> x, i32 n, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error chirp(ArrayRef<f64> t, f64 f0, f64 t1, f64 f1, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error chirp(ArrayRef<f64> t, f64 f0, f64 t1, f64 f1, ChirpMethod method, f64 phi_deg,
                          ChirpQuadShape quad_shape, MutArrayRef<f64> out) noexcept;

// Multi-channel column-major (`len x cols`) analog modulation / demodulation / VCO.
[[nodiscard]] Error modulate(MatRef<f64> x, f64 fc, f64 fs, ModulationMethod method,
                             MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error modulate(MatRef<f64> x, f64 fc, f64 fs, ModulationMethod method,
                             Optional<f64> opt, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error modulate_qam(MatRef<f64> x1, MatRef<f64> x2, f64 fc, f64 fs,
                                 MutMatRef<f64> out) noexcept;
[[nodiscard]] Error demod(MatRef<f64> y, f64 fc, f64 fs, ModulationMethod method,
                          MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error demod(MatRef<f64> y, f64 fc, f64 fs, ModulationMethod method,
                          Optional<f64> opt, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error demod_qam(MatRef<f64> y, f64 fc, f64 fs, MutMatRef<f64> out1,
                              MutMatRef<f64> out2 = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error vco(MatRef<f64> x, f64 fc, f64 range1, f64 fs, MutMatRef<f64> out) noexcept;

// ============================================================================
// Pulse Transition Metrics & Signal Regions of Interest (ROI)
// ============================================================================

struct StateLevels {
    f64 low = 0.0;
    f64 high = 0.0;
};

enum class StateLevelMethod : u8 { Mode = 0, Mean = 1 };
enum class PulseRegion : u8 { Postshoot = 0, Preshoot = 1 };
enum class PulsePolarity : u8 { Positive = 0, Negative = 1 };
enum class PulseTimingKind : u8 { Width = 0, Period = 1, Sep = 2, DutyCycle = 3 };

struct StateLevelsResult {
    StateLevels levels;
    Array<f64> hist;
    Array<f64> binlevels;

    StateLevelsResult() noexcept = default;
    explicit StateLevelsResult(Allocator* alloc) noexcept : hist(alloc), binlevels(alloc) {}
    StateLevelsResult(StateLevels lv, Array<f64> h, Array<f64> b) noexcept
        : levels(lv), hist(keel::move(h)), binlevels(keel::move(b)) {}
};

struct PulseOptions {
    bool has_state_levels = false;
    f64 low = 0.0;
    f64 high = 0.0;
    f64 tolerance = 2.0;
    f64 pct_low = 10.0;
    f64 pct_high = 90.0;
    f64 mid_pct = 50.0;
    PulseRegion region = PulseRegion::Postshoot;
    f64 seek_factor = 3.0;
    PulsePolarity polarity = PulsePolarity::Positive;
};

struct MidCrossResult {
    Array<f64> crossings;
    f64 midlev = 0.0;

    MidCrossResult() noexcept = default;
    explicit MidCrossResult(Allocator* alloc) noexcept : crossings(alloc) {}
    MidCrossResult(Array<f64> c, f64 m) noexcept : crossings(keel::move(c)), midlev(m) {}
};

struct ShootResult {
    Array<f64> pct;
    Array<f64> lev;
    Array<f64> inst;

    ShootResult() noexcept = default;
    explicit ShootResult(Allocator* alloc) noexcept : pct(alloc), lev(alloc), inst(alloc) {}
    ShootResult(Array<f64> p, Array<f64> l, Array<f64> i) noexcept
        : pct(keel::move(p)), lev(keel::move(l)), inst(keel::move(i)) {}
};

struct SettlingResult {
    Array<f64> s;
    Array<f64> slev;
    Array<f64> sinst;

    SettlingResult() noexcept = default;
    explicit SettlingResult(Allocator* alloc) noexcept : s(alloc), slev(alloc), sinst(alloc) {}
    SettlingResult(Array<f64> s_in, Array<f64> l_in, Array<f64> i_in) noexcept
        : s(keel::move(s_in)), slev(keel::move(l_in)), sinst(keel::move(i_in)) {}
};

struct PulseTimingResult {
    Array<f64> val;
    Array<f64> initcross;
    Array<f64> finalcross;
    Array<f64> nextcross;
    f64 midlev = 0.0;

    PulseTimingResult() noexcept = default;
    explicit PulseTimingResult(Allocator* alloc) noexcept
        : val(alloc), initcross(alloc), finalcross(alloc), nextcross(alloc) {}
    PulseTimingResult(Array<f64> v, Array<f64> ic, Array<f64> fc, Array<f64> nc, f64 m) noexcept
        : val(keel::move(v)),
          initcross(keel::move(ic)),
          finalcross(keel::move(fc)),
          nextcross(keel::move(nc)),
          midlev(m) {}
};

struct RiseFallResult {
    Array<f64> dur;
    Array<f64> lt;
    Array<f64> ut;
    f64 ll = 0.0;
    f64 ul = 0.0;

    RiseFallResult() noexcept = default;
    explicit RiseFallResult(Allocator* alloc) noexcept : dur(alloc), lt(alloc), ut(alloc) {}
    RiseFallResult(Array<f64> dur_in, Array<f64> lt_in, Array<f64> ut_in, f64 ll_in,
                   f64 ul_in) noexcept
        : dur(keel::move(dur_in)), lt(keel::move(lt_in)), ut(keel::move(ut_in)), ll(ll_in), ul(ul_in) {}
};

struct SigRoi {
    i64 start = 0; // 0-based inclusive
    i64 end = 0;   // 0-based inclusive
};

[[nodiscard]] Result<StateLevels> statelevels(ArrayRef<f64> x) noexcept;
[[nodiscard]] Result<Array<f64>> midcross(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<RiseFallResult> risetime_full(ArrayRef<f64> x, f64 fs, bool rising,
                                                   Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> slewrate(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> overshoot(ArrayRef<f64> x, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> undershoot(ArrayRef<f64> x, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> settlingtime(ArrayRef<f64> x, f64 fs, f64 tol,
                                              Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> pulsewidth(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> pulseperiod(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> pulsesep(ArrayRef<f64> x, f64 fs, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> dutycycle(ArrayRef<f64> x, Allocator* alloc = nullptr);

// IEEE-181 extended pulse & transition metrics (supporting 1-based default t, Fs, explicit t, and NV options).
[[nodiscard]] Result<StateLevelsResult> statelevels_ext(ArrayRef<f64> x, i32 nbins = 100,
                                                        StateLevelMethod method = StateLevelMethod::Mode,
                                                        bool has_bounds = false, f64 bound_lo = 0.0,
                                                        f64 bound_hi = 0.0, Allocator* alloc = nullptr);
[[nodiscard]] Result<MidCrossResult> midcross_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs,
                                                  const PulseOptions& opts, Allocator* alloc = nullptr);
[[nodiscard]] Result<RiseFallResult> risetime_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, bool rising,
                                                  const PulseOptions& opts, Allocator* alloc = nullptr);
[[nodiscard]] Result<RiseFallResult> slewrate_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs,
                                                  const PulseOptions& opts, Allocator* alloc = nullptr);
[[nodiscard]] Result<ShootResult> overshoot_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs,
                                                const PulseOptions& opts, Allocator* alloc = nullptr);
[[nodiscard]] Result<ShootResult> undershoot_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs,
                                                 const PulseOptions& opts, Allocator* alloc = nullptr);
[[nodiscard]] Result<SettlingResult> settlingtime_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, f64 d,
                                                      const PulseOptions& opts, Allocator* alloc = nullptr);
[[nodiscard]] Result<PulseTimingResult> pulse_timing_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs,
                                                         PulseTimingKind kind, const PulseOptions& opts,
                                                         Allocator* alloc = nullptr);

// Signal ROI utilities (0-based inclusive [start, end] pairs).
[[nodiscard]] Result<Array<SigRoi>> binmask2sigroi(ByteRef mask, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<u8>> sigroi2binmask(ArrayRef<SigRoi> rois, i64 len_user = -1,
                                               Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<SigRoi>> extendsigroi(ArrayRef<SigRoi> rois, i64 l_pre, i64 l_post,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<SigRoi>> shortensigroi(ArrayRef<SigRoi> rois, i64 l_pre, i64 l_post,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<SigRoi>> mergesigroi(ArrayRef<SigRoi> rois, i64 sep,
                                                Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<SigRoi>> removesigroi(ArrayRef<SigRoi> rois, i64 max_len,
                                                 Allocator* alloc = nullptr);

void sigrangebinmask_gt(ArrayRef<f64> x, f64 threshold, MutArrayRef<u8> out) noexcept;
void sigrangebinmask_range(ArrayRef<f64> x, f64 lo, f64 hi, MutArrayRef<u8> out) noexcept;

template <typename T>
[[nodiscard]] inline Result<Array<T>> extractsigroi_concat(ArrayRef<T> x, ArrayRef<SigRoi> rois,
                                                           Allocator* alloc = nullptr) {
    const i64 len = keel::as<i64>(x.size());
    usize total_len = 0u;
    for (usize i = 0u; i < rois.size(); ++i) {
        const i64 s = keel::max<i64>(0, rois[i].start);
        const i64 e = keel::min<i64>(len - 1, rois[i].end);
        if (e >= s) {
            total_len += keel::as<usize>(e - s + 1);
        }
    }
    Array<T> out(total_len, T{}, alloc);
    usize pos = 0u;
    for (usize i = 0u; i < rois.size(); ++i) {
        const i64 s = keel::max<i64>(0, rois[i].start);
        const i64 e = keel::min<i64>(len - 1, rois[i].end);
        for (i64 k = s; k <= e; ++k) {
            out[pos] = x[keel::as<usize>(k)];
            ++pos;
        }
    }
    return out;
}

struct BufferFramesResult {
    Array<f64> frames; // frame_len x num_frames column-major
    usize frame_len = 0;
    usize num_frames = 0;
    usize partial_start = 0;
    usize partial_end = 0;

    BufferFramesResult() noexcept = default;
    explicit BufferFramesResult(Allocator* alloc) noexcept : frames(alloc) {}
    BufferFramesResult(Array<f64> frames_in, usize fl_in, usize nf_in, usize ps_in,
                       usize pe_in) noexcept
        : frames(keel::move(frames_in)),
          frame_len(fl_in),
          num_frames(nf_in),
          partial_start(ps_in),
          partial_end(pe_in) {}
};

// Frame partitioning with overlap (`p > 0`), zero-overlap (`p == 0`), or underlap (`p < 0`).
[[nodiscard]] Result<BufferFramesResult> buffer_frames(ArrayRef<f64> x, i32 frame_len, i32 overlap,
                                                       bool no_delay, usize underlap_offset,
                                                       ArrayRef<f64> init_cond,
                                                       bool force_complete_only,
                                                       Allocator* alloc = nullptr);

// ── Stage 4B Batch & Utility Kernels ────────────────────────────────────────

[[nodiscard]] Error convmtx(ArrayRef<u8> h, usize n, bool h_is_col, MutMatRef<u8> out) noexcept;
[[nodiscard]] Error convmtx(ArrayRef<keel::u16> h, usize n, bool h_is_col, MutMatRef<keel::u16> out) noexcept;
[[nodiscard]] Error convmtx(ArrayRef<u32> h, usize n, bool h_is_col, MutMatRef<u32> out) noexcept;
[[nodiscard]] Error convmtx(ArrayRef<f64> h, usize n, bool h_is_col, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error convmtx(ArrayRef<c64> h, usize n, bool h_is_col, MutMatRef<c64> out) noexcept;
[[nodiscard]] Error convmtx(ArrayRef<i64> h, usize n, bool h_is_col, MutMatRef<i64> out) noexcept;
[[nodiscard]] Error convmtx(ArrayRef<u64> h, usize n, bool h_is_col, MutMatRef<u64> out) noexcept;

[[nodiscard]] Error bitrevorder_elems(ArrayRef<u8> in, MutArrayRef<u8> out) noexcept;
[[nodiscard]] Error bitrevorder_elems(ArrayRef<keel::u16> in, MutArrayRef<keel::u16> out) noexcept;
[[nodiscard]] Error bitrevorder_elems(ArrayRef<u32> in, MutArrayRef<u32> out) noexcept;
[[nodiscard]] Error bitrevorder_elems(ArrayRef<u64> in, MutArrayRef<u64> out) noexcept;
[[nodiscard]] Error bitrevorder_elems(ArrayRef<c64> in, MutArrayRef<c64> out) noexcept;

[[nodiscard]] Error bitrevorder_slices(ArrayRef<u8> in, usize slice_len, MutArrayRef<u8> out) noexcept;
[[nodiscard]] Error bitrevorder_slices(ArrayRef<keel::u16> in, usize slice_len, MutArrayRef<keel::u16> out) noexcept;
[[nodiscard]] Error bitrevorder_slices(ArrayRef<u32> in, usize slice_len, MutArrayRef<u32> out) noexcept;
[[nodiscard]] Error bitrevorder_slices(ArrayRef<u64> in, usize slice_len, MutArrayRef<u64> out) noexcept;
[[nodiscard]] Error bitrevorder_slices(ArrayRef<c64> in, usize slice_len, MutArrayRef<c64> out) noexcept;

[[nodiscard]] Error downsample_cols(MatRef<u8> x, usize n, usize phase, MutMatRef<u8> out) noexcept;
[[nodiscard]] Error downsample_cols(MatRef<keel::u16> x, usize n, usize phase, MutMatRef<keel::u16> out) noexcept;
[[nodiscard]] Error downsample_cols(MatRef<u32> x, usize n, usize phase, MutMatRef<u32> out) noexcept;
[[nodiscard]] Error downsample_cols(MatRef<f64> x, usize n, usize phase, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error downsample_cols(MatRef<c64> x, usize n, usize phase, MutMatRef<c64> out) noexcept;
[[nodiscard]] Error downsample_cols(MatRef<i64> x, usize n, usize phase, MutMatRef<i64> out) noexcept;
[[nodiscard]] Error downsample_cols(MatRef<u64> x, usize n, usize phase, MutMatRef<u64> out) noexcept;

[[nodiscard]] Error upsample_cols(MatRef<u8> x, usize n, usize phase, MutMatRef<u8> out) noexcept;
[[nodiscard]] Error upsample_cols(MatRef<keel::u16> x, usize n, usize phase, MutMatRef<keel::u16> out) noexcept;
[[nodiscard]] Error upsample_cols(MatRef<u32> x, usize n, usize phase, MutMatRef<u32> out) noexcept;
[[nodiscard]] Error upsample_cols(MatRef<f64> x, usize n, usize phase, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error upsample_cols(MatRef<c64> x, usize n, usize phase, MutMatRef<c64> out) noexcept;
[[nodiscard]] Error upsample_cols(MatRef<i64> x, usize n, usize phase, MutMatRef<i64> out) noexcept;
[[nodiscard]] Error upsample_cols(MatRef<u64> x, usize n, usize phase, MutMatRef<u64> out) noexcept;

void interleave_complex(ArrayRef<f64> re, ArrayRef<f64> im, MutArrayRef<c64> out) noexcept;
void deinterleave_complex(ArrayRef<c64> z, MutArrayRef<f64> re, MutArrayRef<f64> im) noexcept;

[[nodiscard]] Error intfilt_band_spec(usize r, usize n, f64 alpha, Array<f64>& out_f2,
                                      Array<f64>& out_m, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> intfilt_lagrange(usize r, usize n, Allocator* alloc = nullptr);

[[nodiscard]] bool sos_has_zero_a0(MatRef<f64> sos) noexcept;
[[nodiscard]] Error sosfilt_cols(MatRef<f64> sos, MatRef<f64> x, MutMatRef<f64> y,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error sosfilt_bno(MatRef<f64> sos, ArrayRef<f64> x, usize b_inner, usize sig_len,
                                usize o_outer, MutArrayRef<f64> y, Allocator* alloc = nullptr);
[[nodiscard]] Error sosfiltfilt_cols(MatRef<f64> sos, MatRef<f64> x, MutMatRef<f64> y,
                                     Allocator* alloc = nullptr);

[[nodiscard]] Error shiftdata_perm(usize dim, usize ndims, Array<i32>& out_perm,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error validate_perm_vector(ArrayRef<f64> perm, Array<i32>& out_perm,
                                         Allocator* alloc = nullptr);

void uencode_quantize(ArrayRef<f64> u, f64 v, i32 n_bits, bool signed_out,
                      MutArrayRef<f64> out) noexcept;
void udecode_values(ArrayRef<f64> u, i32 n_bits, f64 v, bool is_signed, bool wrap,
                    MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error validate_fir_bands(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w,
                                       bool check_total_width = false) noexcept;
[[nodiscard]] bool check_freq_edges_nyquist(ArrayRef<f64> f, f64 fs, bool strict_lt) noexcept;
[[nodiscard]] Error check_wn_strict_increasing(ArrayRef<f64> wn) noexcept;
[[nodiscard]] bool is_nondecreasing(ArrayRef<f64> f) noexcept;
[[nodiscard]] bool is_strictly_increasing_finite(ArrayRef<f64> x) noexcept;
[[nodiscard]] bool all_positive_finite(ArrayRef<f64> x) noexcept;
[[nodiscard]] bool all_in_closed_range(ArrayRef<f64> x, f64 lo, f64 hi) noexcept;

[[nodiscard]] Error polystab_trim(ArrayRef<f64> a, Array<f64>& out, Allocator* alloc = nullptr);
[[nodiscard]] Error polystab_trim(ArrayRef<c64> a, Array<c64>& out, Allocator* alloc = nullptr);

[[nodiscard]] bool is_trivial_den(ArrayRef<f64> a, f64 tol = 1e-12) noexcept;
[[nodiscard]] f64 max_abs_f64(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 max_abs_c64(ArrayRef<c64> x) noexcept;
[[nodiscard]] Result<bool> is_stable_den(ArrayRef<f64> a, Allocator* alloc = nullptr);
[[nodiscard]] Result<bool> is_stable_sos(MatRef<f64> sos, Allocator* alloc = nullptr);
[[nodiscard]] Result<bool> is_stable_ctf(MatRef<f64> den, Allocator* alloc = nullptr);
[[nodiscard]] Result<bool> is_minphase_tf(ArrayRef<f64> b, ArrayRef<f64> a,
                                          Allocator* alloc = nullptr);
[[nodiscard]] Result<bool> is_maxphase_tf(ArrayRef<f64> b, ArrayRef<f64> a,
                                          Allocator* alloc = nullptr);
[[nodiscard]] bool is_linphase_coeffs(ArrayRef<f64> b, f64 tol = 1e-12) noexcept;
[[nodiscard]] bool is_allpass_coeffs(ArrayRef<f64> b, ArrayRef<f64> a, f64 tol = 1e-9) noexcept;
[[nodiscard]] bool is_allpass_coeffs(ArrayRef<c64> b, ArrayRef<c64> a, f64 tol = 1e-9) noexcept;
[[nodiscard]] usize filtord_sos(MatRef<f64> sos, f64 tol = 1e-12) noexcept;
[[nodiscard]] usize filtord_ctf(MatRef<f64> num, MatRef<f64> den, f64 tol = 1e-12) noexcept;

[[nodiscard]] Result<ZpkResult> ctf2zp(MatRef<f64> num, MatRef<f64> den, ArrayRef<f64> sv,
                                       Allocator* alloc = nullptr);
[[nodiscard]] f64 product_f64(ArrayRef<f64> x) noexcept;
void pack_sos_row(ArrayRef<f64> b, ArrayRef<f64> a, usize row_idx, MutMatRef<f64> sos) noexcept;

[[nodiscard]] Error medfilt1_cols(MatRef<f64> x, usize k, bool zeropad, MutMatRef<f64> out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error medfilt1_bno(ArrayRef<f64> x, usize b_inner, usize sig_len, usize o_outer,
                                 usize k, bool zeropad, bool omitnan, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error fillgaps_cols(MatRef<f64> x, usize maxlen, usize order, MutMatRef<f64> out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error fillgaps_cols(MatRef<c64> x, usize maxlen, usize order, MutMatRef<c64> out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Error sgolayfilt_batch(MatRef<f64> x, i32 order, i32 framelen, ArrayRef<f64> weights,
                                     i32 dim, MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error dct_batch(MatRef<f64> x, usize n_out, i32 dim, DctType type, bool inverse,
                              MutMatRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error goertzel(ArrayRef<f64> x, ArrayRef<f64> ind_1based, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error goertzel(ArrayRef<c64> x, ArrayRef<f64> ind_1based, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error goertzel_bno(ArrayRef<f64> x, usize b_inner, usize sig_len, usize o_outer,
                                 ArrayRef<f64> ind_1based, MutArrayRef<c64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error goertzel_bno(ArrayRef<c64> x, usize b_inner, usize sig_len, usize o_outer,
                                 ArrayRef<f64> ind_1based, MutArrayRef<c64> out,
                                 Allocator* alloc = nullptr);
void copy_row0(MatRef<f64> x, MutArrayRef<f64> out) noexcept;
void copy_row0(MatRef<c64> x, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error hilbert_slices(ArrayRef<f64> real_all, usize slice_len, usize fft_len,
                                   usize n_slices, MutArrayRef<c64> out, Allocator* alloc = nullptr);

void db_voltage(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
void db_voltage(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;
void db_power(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
void db_power(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;
void db2mag(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
void db2mag(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;
void mag2db(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
void mag2db(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;
void db2pow(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
void db2pow(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;
void pow2db(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
void pow2db(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;

[[nodiscard]] f64 slice_rms(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 slice_rssq(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 slice_peak2peak(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 slice_peak2rms(ArrayRef<f64> x) noexcept;

[[nodiscard]] Error sigrangebinmask_bounds(ArrayRef<f64> x, MatRef<f64> bounds_m2,
                                             MutArrayRef<u8> out) noexcept;
[[nodiscard]] Result<Array<SigRoi>> parse_validate_rois_1based(MatRef<f64> roi_m2,
                                                               bool require_positive,
                                                               Allocator* alloc = nullptr);

[[nodiscard]] bool has_negative(ArrayRef<f64> x) noexcept;
void complex_abs(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error seqperiod_cols(MatRef<f64> x, f64 tol, MutArrayRef<f64> p_out,
                                   MutArrayRef<f64> num_out) noexcept;

enum class ZeroCrossMethod : u8 { Difference = 0, Comparison = 1 };
enum class ZeroCrossEdge : u8 { Both = 0, Rising = 1, Falling = 2 };

struct ZeroCrossRateOptions {
    ZeroCrossMethod method = ZeroCrossMethod::Difference;
    ZeroCrossEdge edge = ZeroCrossEdge::Both;
    f64 level = 0.0;
    f64 threshold = 0.0;
    ArrayRef<f64> initial_state;
    usize window_length = 0;
    usize overlap_length = 0;
};

[[nodiscard]] Error zerocrossrate_cols(MatRef<f64> x, const ZeroCrossRateOptions& opts,
                                       MutMatRef<f64> rate_out, MutMatRef<f64> count_out,
                                       Allocator* alloc = nullptr);

struct CusumAllResult {
    Array<f64> iupper;
    Array<f64> ilower;
    Array<f64> uppersum;
    Array<f64> lowersum;

    CusumAllResult() noexcept = default;
    explicit CusumAllResult(Allocator* alloc) noexcept
        : iupper(alloc), ilower(alloc), uppersum(alloc), lowersum(alloc) {}
};

[[nodiscard]] Result<CusumAllResult> cusum_ext(ArrayRef<f64> x, f64 climit, f64 mshift,
                                               Optional<f64> tmean, Optional<f64> tdev,
                                               bool report_all, Allocator* alloc = nullptr);

[[nodiscard]] usize seqperiod(ArrayRef<f64> x, f64 tol) noexcept;
void zerocrossrate(ArrayRef<f64> x, f64 level, f64* rate_out, f64* count_out) noexcept;
void cusum(ArrayRef<f64> x, f64 climit, f64 mshift, Optional<f64> tmean, Optional<f64> tdev,
           MutArrayRef<f64> uppersum, MutArrayRef<f64> lowersum,
           i64* iupper_first, i64* ilower_first) noexcept;

void sigroi_to_col_pairs(ArrayRef<SigRoi> rois, MutMatRef<f64> out) noexcept;
void col_pairs_to_sigroi(MatRef<f64> mat, MutArrayRef<SigRoi> out) noexcept;
void rainflow_to_matrix(ArrayRef<RainflowCycle> cycles, MutMatRef<f64> out) noexcept;
void add_scalar(ArrayRef<f64> in, f64 offset, MutArrayRef<f64> out) noexcept;
[[nodiscard]] f64 sum_squares(ArrayRef<f64> x) noexcept;
[[nodiscard]] f64 sum_norm_squares(ArrayRef<c64> x) noexcept;

void psd_conf_interval_scale(ArrayRef<f64> pxx, f64 r1_lo, f64 r1_hi, f64 r2_lo, f64 r2_hi,
                             bool real_input, bool nfft_even, MutMatRef<f64> out) noexcept;
void psd_conf_interval_scale_cols(MatRef<f64> pxx, f64 r1_lo, f64 r1_hi, f64 r2_lo, f64 r2_hi,
                                  bool real_input, bool nfft_even, StftRange range,
                                  MutMatRef<f64> out) noexcept;
void psd_conf_interval_uniform(ArrayRef<f64> pxx, f64 lo_mult, f64 hi_mult,
                               MutMatRef<f64> out) noexcept;
void hann_periodic(MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error stft_batch(MatRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                               StftRange range, MutArrayRef<c64> out_3d,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error stft_batch(MatRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                               StftRange range, MutArrayRef<c64> out_3d,
                               Allocator* alloc = nullptr);
[[nodiscard]] Error instfreq_batch(MatRef<f64> x, const PspectrumOptions& opts,
                                   Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error instfreq_batch(MatRef<c64> x, const PspectrumOptions& opts,
                                   Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error instbw_batch(MatRef<f64> x, const PspectrumOptions& opts,
                                 Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error instbw_batch(MatRef<c64> x, const PspectrumOptions& opts,
                                 Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                                 Allocator* alloc = nullptr);

[[nodiscard]] Error pulstran_eval(ArrayRef<f64> t, ArrayRef<f64> d,
                                  Error (*cb)(ArrayRef<f64> shifted, MutArrayRef<f64> pulse, void* ctx),
                                  void* ctx, MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error pulstran_eval_ext(ArrayRef<f64> t, ArrayRef<f64> delays, ArrayRef<f64> gains,
                                      Error (*cb)(ArrayRef<f64> shifted, MutArrayRef<f64> pulse, void* ctx),
                                      void* ctx, MutArrayRef<f64> out, Allocator* alloc = nullptr);

[[nodiscard]] Error grpdelay_fvec(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> fvec, f64 fs,
                                  MutArrayRef<f64> gd_out, Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> filternorm_eval(ArrayRef<c64> h_freqz, f64 pnorm) noexcept;
[[nodiscard]] Result<Array<f64>> freqs_auto_grid(ArrayRef<f64> b, ArrayRef<f64> a, i32 npts,
                                                 Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<f64>> freqs_auto_grid(ArrayRef<c64> b, ArrayRef<c64> a, i32 npts,
                                                 Allocator* alloc = nullptr);

void make_freq_grid(usize npts, bool whole, f64 fs, MutArrayRef<f64> w_rad,
                    MutArrayRef<f64> w_axis) noexcept;
void hz_to_rad(ArrayRef<f64> f_hz, f64 fs, MutArrayRef<f64> w_rad) noexcept;
[[nodiscard]] Error freqz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, ArrayRef<f64> w_rad,
                              MutArrayRef<c64> h_out) noexcept;
void phasez_from_h(ArrayRef<c64> h, MutArrayRef<f64> phi_out) noexcept;
void phasedelay_from_phi(ArrayRef<f64> phi, ArrayRef<f64> freq_axis,
                         MutArrayRef<f64> pd_out) noexcept;
[[nodiscard]] Error grpdelay_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, ArrayRef<f64> w_rad,
                                 MutArrayRef<f64> gd_out, Allocator* alloc = nullptr);
[[nodiscard]] Error zerophase_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, ArrayRef<f64> w_rad,
                                  MutArrayRef<f64> hr_out, MutArrayRef<f64> phi_out,
                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> impzlength_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, f64 tol = 5e-5,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Error impz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, usize n, f64 fs,
                             MutArrayRef<f64> h_out, MutArrayRef<f64> t_out,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error stepz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, usize n, f64 fs,
                              MutArrayRef<f64> s_out, MutArrayRef<f64> t_out,
                              Allocator* alloc = nullptr);

[[nodiscard]] Error spectrogram_fvec(ArrayRef<f64> x, ArrayRef<f64> win, usize noverlap,
                                     ArrayRef<f64> fvec, f64 fs, MutMatRef<c64> s_out,
                                     MutArrayRef<f64> t_out) noexcept;
[[nodiscard]] Error spectrogram_fvec(ArrayRef<c64> x, ArrayRef<f64> win, usize noverlap,
                                     ArrayRef<f64> fvec, f64 fs, MutMatRef<c64> s_out,
                                     MutArrayRef<f64> t_out) noexcept;
void spectrogram_spectrum(MatRef<c64> s, ArrayRef<f64> win, f64 fs, StftRange range,
                          bool nfft_even, bool power_mode, f64 min_thresh_db, bool is_fvec,
                          ArrayRef<f64> fvec, bool is_real_in, MutMatRef<f64> ps_out) noexcept;
void transpose_mat(MatRef<f64> in, MutMatRef<f64> out) noexcept;
void transpose_mat(MatRef<c64> in, MutMatRef<c64> out) noexcept;
void transpose_pages_3d(ArrayRef<c64> in, usize rows, usize cols, usize pages,
                        MutArrayRef<c64> out) noexcept;
void filter_tfd_freq_limits(MatRef<f64> p, ArrayRef<f64> f, f64 fmin, f64 fmax,
                            Array<f64>& p_sub, Array<f64>& f_sub, Allocator* alloc);
void scale_inplace(MutArrayRef<f64> a, f64 factor) noexcept;
[[nodiscard]] Error xcorr_matrix_auto(MatRef<f64> x, i32 maxlag, XcorrScale scale, bool is_xcov,
                                      MutMatRef<f64> r_out, MutArrayRef<f64> lags_out,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error xcorr_matrix_auto(MatRef<c64> x, i32 maxlag, XcorrScale scale, bool is_xcov,
                                      MutMatRef<c64> r_out, MutArrayRef<f64> lags_out,
                                      Allocator* alloc = nullptr);
[[nodiscard]] Error finddelay_cols(MatRef<f64> x, MatRef<f64> y, i64 maxlag, bool has_maxlag,
                                   MutArrayRef<f64> out, Allocator* alloc = nullptr);
[[nodiscard]] Error tsa_pulse_times(ArrayRef<f64> x, f64 fs, ArrayRef<f64> t_pulse,
                                    Array<f64>& avg_out, Array<f64>& time_out,
                                    Allocator* alloc = nullptr);
void psd_onesided_to_twosided(ArrayRef<f64> p_one, f64 fs, usize full_n,
                              MutArrayRef<f64> p_two, MutArrayRef<f64> f_two) noexcept;
void hamming_sym(MutArrayRef<f64> out) noexcept;
void scale_freq_time_axes(MutArrayRef<f64> f, MutArrayRef<f64> t, f64 fs) noexcept;
void spectrogram_psd(MatRef<c64> s, ArrayRef<f64> win, f64 fs, MutMatRef<f64> ps_out) noexcept;
void spectrogram_psd_db(MatRef<f64> ps, MutMatRef<f64> pdb_out) noexcept;
[[nodiscard]] Error spectrogram_reassigned(ArrayRef<f64> x, ArrayRef<f64> win, usize noverlap,
                                           usize nfft_eff, f64 fs, MatRef<c64> s,
                                           ArrayRef<f64> f, ArrayRef<f64> t,
                                           MutMatRef<f64> fc_out, MutMatRef<f64> tc_out,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Error bitrev_indices_1based(MutArrayRef<f64> out) noexcept;
void iota_1based(MutArrayRef<f64> out) noexcept;
void lin_grid(f64 start, f64 step, MutArrayRef<f64> out) noexcept;
void for_each_roi_slice(ArrayRef<SigRoi> rois, i64 sig_len,
                        void (*cb)(usize idx, usize start, usize len, void* ctx),
                        void* ctx) noexcept;
[[nodiscard]] Error trim_trailing_zeros(ArrayRef<f64> x, f64 tol, Array<f64>& out,
                                        Allocator* alloc = nullptr);
[[nodiscard]] Result<i32> firtype(ArrayRef<f64> b, f64 tol = 1e-10) noexcept;

// Analog impulse response on time grid `t` from partial-fraction residues/poles or transfer function B(s)/A(s).
[[nodiscard]] Error analog_impulse_from_poles(ArrayRef<c64> residues, ArrayRef<c64> poles,
                                              ArrayRef<f64> t, bool real_outputs,
                                              MutArrayRef<c64> h_out,
                                              MutArrayRef<f64> h_real_out,
                                              Allocator* scratch_alloc = nullptr) noexcept;
[[nodiscard]] Error analog_impulse_response(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<f64> t,
                                            bool real_inputs, MutArrayRef<c64> h_out,
                                            Allocator* alloc = nullptr);
[[nodiscard]] Error analog_impulse_response(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> t,
                                            MutArrayRef<f64> h_out,
                                            Allocator* alloc = nullptr);

} // namespace stem::signal

#include "stem/signal_stream.h"
