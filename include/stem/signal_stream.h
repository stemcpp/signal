#pragma once

#include "stem/signal.h"

namespace stem::signal {

namespace detail {

template <typename T>
struct StreamRealOf {
    using Type = T;
};
template <typename T>
struct StreamRealOf<keel::Complex<T>> {
    using Type = T;
};

template <typename T>
using StreamReal = typename StreamRealOf<T>::Type;

} // namespace detail

// ============================================================================
// Phase 2: Stateful Zero-Allocation Real-Time Streaming DSP
// ============================================================================

// Streaming FIR filter backed by a mirrored 2*M ring delay line (zero memmove per chunk)
// and Highway SIMD dot-product / register-blocked convolution kernels.
template <typename T, typename TapT = T>
class FirStream {
public:
    FirStream() noexcept = default;
    FirStream(const FirStream&) = delete;
    FirStream& operator=(const FirStream&) = delete;
    FirStream(FirStream&&) noexcept = default;
    FirStream& operator=(FirStream&&) noexcept = default;
    ~FirStream() noexcept = default;

    [[nodiscard]] static Result<FirStream> create(ArrayRef<TapT> b, Allocator* alloc = nullptr);

    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;
    [[nodiscard]] T process_sample(T x) noexcept;
    void reset() noexcept;

    [[nodiscard]] usize num_taps() const noexcept { return m_num_taps; }
    [[nodiscard]] bool empty() const noexcept { return m_num_taps == 0; }

private:
    Array<TapT> m_taps_rev;
    Array<T> m_delay;
    usize m_num_taps = 0;
    usize m_pos = 0;
};

extern template class FirStream<f32, f32>;
extern template class FirStream<f64, f64>;
extern template class FirStream<c32, c32>;
extern template class FirStream<c64, c64>;
extern template class FirStream<c32, f32>;
extern template class FirStream<c64, f64>;

// Multi-channel L1-tiled Block State-Space SIMD Second-Order-Sections cascade.
template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class SosStream {
public:
    SosStream() noexcept = default;
    SosStream(const SosStream&) = delete;
    SosStream& operator=(const SosStream&) = delete;

    SosStream(SosStream&& other) noexcept : m_impl(other.m_impl), m_alloc(other.m_alloc) {
        other.m_impl = nullptr;
        other.m_alloc = nullptr;
    }

    SosStream& operator=(SosStream&& other) noexcept {
        if (this != &other) {
            destroy();
            m_impl = other.m_impl;
            m_alloc = other.m_alloc;
            other.m_impl = nullptr;
            other.m_alloc = nullptr;
        }
        return *this;
    }

    ~SosStream() noexcept { destroy(); }

    [[nodiscard]] static Result<SosStream> create(MatRef<T> sos, usize channels = 1,
                                                  T gain = keel::as<T>(1),
                                                  Allocator* alloc = nullptr);
    [[nodiscard]] static Result<SosStream> create(ArrayRef<BiquadCoeffs<T>> sections,
                                                  usize channels = 1, T gain = keel::as<T>(1),
                                                  Allocator* alloc = nullptr);
    [[nodiscard]] static Result<SosStream> create(const SosResult& sos, usize channels = 1,
                                                  Allocator* alloc = nullptr);
    [[nodiscard]] static Result<SosStream> create(const SosResultF32& sos, usize channels = 1,
                                                  Allocator* alloc = nullptr)
        requires keel::IsSame<T, f32>;

    // Single-channel processing (`channels() == 1`, `out.size() >= in.size()`).
    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;

    // Multi-channel planar processing (`in_ch.size() == channels()`, `out_ch.size() == channels()`).
    [[nodiscard]] Error process_planar(ArrayRef<ArrayRef<T>> in_ch,
                                       ArrayRef<MutArrayRef<T>> out_ch) noexcept;

    // Multi-channel interleaved processing (`in.size() % channels() == 0`, `out.size() >= in.size()`).
    [[nodiscard]] Error process_interleaved(ArrayRef<T> in, MutArrayRef<T> out) noexcept;

    void reset() noexcept;

    [[nodiscard]] usize num_sections() const noexcept;
    [[nodiscard]] usize channels() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return m_impl == nullptr; }

private:
    struct Impl;
    SosStream(Impl* impl, Allocator* alloc) noexcept : m_impl(impl), m_alloc(alloc) {}
    void destroy() noexcept;

    Impl* m_impl = nullptr;
    Allocator* m_alloc = nullptr;
};

extern template class SosStream<f32>;
extern template class SosStream<f64>;

enum class ResampleQuality : u8 {
    Draft = 4,
    Low = 6,
    Normal = 8,
    High = 10,
    Ultra = 12,
};

// Rational p/q polyphase Kaiser-sinc streaming resampler with push & pull audio callback modes.
template <typename T>
class ResamplerStream {
public:
    using Real = detail::StreamReal<T>;

    ResamplerStream() noexcept = default;
    ResamplerStream(const ResamplerStream&) = delete;
    ResamplerStream& operator=(const ResamplerStream&) = delete;
    ResamplerStream(ResamplerStream&&) noexcept = default;
    ResamplerStream& operator=(ResamplerStream&&) noexcept = default;
    ~ResamplerStream() noexcept = default;

    [[nodiscard]] static Result<ResamplerStream> create(ResampleQuality quality, usize interp_p,
                                                        usize decim_q, f64 scale = 1.0,
                                                        f64 cutoff = 0.5,
                                                        Allocator* alloc = nullptr);

    [[nodiscard]] static Result<ResamplerStream> create_custom(usize taps_per_phase, usize interp_p,
                                                               usize decim_q, f64 beta = 8.0,
                                                               f64 scale = 1.0, f64 cutoff = 0.5,
                                                               Allocator* alloc = nullptr);

    // Exact number of output samples produced if `in_len` input samples are fed to `process_push`.
    [[nodiscard]] usize output_size_for_input(usize in_len) const noexcept;

    // Exact minimum number of input samples required for `process_pull` to emit `out_len` outputs.
    [[nodiscard]] usize input_size_for_output(usize out_len) const noexcept;

    // Consumes all `in.size()` input samples and writes outputs into `out`; returns outputs written.
    [[nodiscard]] Result<usize> process_push(ArrayRef<T> in, MutArrayRef<T> out) noexcept;

    // Fills all `out.size()` output samples using `in`; returns exact number of inputs consumed.
    [[nodiscard]] Result<usize> process_pull(ArrayRef<T> in, MutArrayRef<T> out) noexcept;

    // Advances the resampler discarding up to `out_samples` outputs from `in` (or zeros when `in`
    // is empty); returns the number of input samples consumed from `in`.
    usize skip_output(usize out_samples, ArrayRef<T> in = {}) noexcept;

    [[nodiscard]] f64 fractional_delay() const noexcept;
    [[nodiscard]] usize delay_samples() const noexcept;
    [[nodiscard]] usize interp_factor() const noexcept { return m_p; }
    [[nodiscard]] usize decim_factor() const noexcept { return m_q; }
    [[nodiscard]] usize taps_per_phase() const noexcept { return m_depth; }
    void reset() noexcept;

private:
    Array<Real> m_poly_taps;
    Array<T> m_delay;
    usize m_p = 1;
    usize m_q = 1;
    usize m_depth = 0;
    usize m_phase = 0;
    usize m_in_needed = 1;
    usize m_pos = 0;
};

extern template class ResamplerStream<f32>;
extern template class ResamplerStream<f64>;
extern template class ResamplerStream<c32>;
extern template class ResamplerStream<c64>;

// Zero-latency uniformly partitioned overlap-add streaming FFT convolver.
// Combines a direct Highway SIMD head partition (`P_0`) with a Frequency-Domain Delay Line (FDL)
// over `keel::fft::FftPlan1DT<T>` so `out[n] == (ir * x)[n]` causally for any chunk size >= 1.
template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class FftConvolver {
public:
    FftConvolver() noexcept = default;
    FftConvolver(const FftConvolver&) = delete;
    FftConvolver& operator=(const FftConvolver&) = delete;

    FftConvolver(FftConvolver&& other) noexcept : m_impl(other.m_impl), m_alloc(other.m_alloc) {
        other.m_impl = nullptr;
        other.m_alloc = nullptr;
    }

    FftConvolver& operator=(FftConvolver&& other) noexcept {
        if (this != &other) {
            destroy();
            m_impl = other.m_impl;
            m_alloc = other.m_alloc;
            other.m_impl = nullptr;
            other.m_alloc = nullptr;
        }
        return *this;
    }

    ~FftConvolver() noexcept { destroy(); }

    [[nodiscard]] static Result<FftConvolver> create(ArrayRef<T> ir, usize block_size = 0,
                                                     Allocator* alloc = nullptr);

    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;
    void reset() noexcept;

    [[nodiscard]] usize ir_length() const noexcept;
    [[nodiscard]] usize block_size() const noexcept;
    [[nodiscard]] usize num_partitions() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return m_impl == nullptr; }

private:
    struct Impl;
    FftConvolver(Impl* impl, Allocator* alloc) noexcept : m_impl(impl), m_alloc(alloc) {}
    void destroy() noexcept;

    Impl* m_impl = nullptr;
    Allocator* m_alloc = nullptr;
};

extern template class FftConvolver<f32>;
extern template class FftConvolver<f64>;

// ============================================================================
// Delay Lines & O(1) Sliding Window Statistics
// ============================================================================

template <typename T>
class DelayLine {
public:
    DelayLine() noexcept = default;
    DelayLine(const DelayLine&) = delete;
    DelayLine& operator=(const DelayLine&) = delete;
    DelayLine(DelayLine&&) noexcept = default;
    DelayLine& operator=(DelayLine&&) noexcept = default;
    ~DelayLine() noexcept = default;

    [[nodiscard]] static Result<DelayLine> create(usize max_delay, usize initial_delay = 0,
                                                  Allocator* alloc = nullptr);

    [[nodiscard]] Error set_delay(usize delay) noexcept;
    [[nodiscard]] usize delay() const noexcept { return m_delay; }
    [[nodiscard]] usize max_delay() const noexcept { return m_max_delay; }

    [[nodiscard]] T process_sample(T x) noexcept;
    [[nodiscard]] T tap(usize delay_samples) const noexcept;
    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;
    void reset() noexcept;

private:
    Array<T> m_buf;
    usize m_mask = 0;
    usize m_max_delay = 0;
    usize m_delay = 0;
    usize m_write = 0;
};

extern template class DelayLine<f32>;
extern template class DelayLine<f64>;
extern template class DelayLine<c32>;
extern template class DelayLine<c64>;

enum class FracDelayInterp : u8 {
    Linear = 0,
    CubicLagrange = 1,
};

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class FracDelayLine {
public:
    FracDelayLine() noexcept = default;
    FracDelayLine(const FracDelayLine&) = delete;
    FracDelayLine& operator=(const FracDelayLine&) = delete;
    FracDelayLine(FracDelayLine&&) noexcept = default;
    FracDelayLine& operator=(FracDelayLine&&) noexcept = default;
    ~FracDelayLine() noexcept = default;

    [[nodiscard]] static Result<FracDelayLine> create(
        usize max_delay, T initial_delay = keel::as<T>(0),
        FracDelayInterp mode = FracDelayInterp::CubicLagrange, Allocator* alloc = nullptr);

    [[nodiscard]] Error set_delay(T delay) noexcept;
    [[nodiscard]] T delay() const noexcept { return m_delay; }
    [[nodiscard]] usize max_delay() const noexcept { return m_max_delay; }
    [[nodiscard]] FracDelayInterp mode() const noexcept { return m_mode; }
    void set_mode(FracDelayInterp mode) noexcept { m_mode = mode; }

    [[nodiscard]] T process_sample(T x) noexcept;
    [[nodiscard]] T process_sample(T x, T delay_samples) noexcept;
    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;
    [[nodiscard]] Error process_modulated(ArrayRef<T> in, ArrayRef<T> delay_mod,
                                          MutArrayRef<T> out) noexcept;
    void reset() noexcept;

private:
    Array<T> m_buf;
    usize m_mask = 0;
    usize m_max_delay = 0;
    usize m_write = 0;
    T m_delay = keel::as<T>(0);
    FracDelayInterp m_mode = FracDelayInterp::CubicLagrange;
};

extern template class FracDelayLine<f32>;
extern template class FracDelayLine<f64>;

// Drift-free strict worst-case O(1) sliding window sum (`y[n] = sum_{k=0}^{W-1} x[n - k]`).
template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class MovingSum {
public:
    MovingSum() noexcept = default;
    MovingSum(const MovingSum&) = delete;
    MovingSum& operator=(const MovingSum&) = delete;
    MovingSum(MovingSum&&) noexcept = default;
    MovingSum& operator=(MovingSum&&) noexcept = default;
    ~MovingSum() noexcept = default;

    [[nodiscard]] static Result<MovingSum> create(usize window_len, Allocator* alloc = nullptr);

    [[nodiscard]] T process_sample(T x) noexcept;
    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;
    [[nodiscard]] T value() const noexcept { return keel::as<T>(m_sum_hi + m_sum_lo); }
    [[nodiscard]] T mean() const noexcept {
        return keel::as<T>((m_sum_hi + m_sum_lo) * m_inv_win);
    }
    [[nodiscard]] usize window_length() const noexcept { return m_win_len; }
    void reset() noexcept;

private:
    Array<T> m_buf;
    usize m_win_len = 0;
    usize m_pos = 0;
    f64 m_sum_hi = 0.0;
    f64 m_sum_lo = 0.0;
    f64 m_shadow_hi = 0.0;
    f64 m_shadow_lo = 0.0;
    f64 m_inv_win = 0.0;
};

extern template class MovingSum<f32>;
extern template class MovingSum<f64>;

// Drift-free strict worst-case O(1) sliding window RMS (`y[n] = sqrt(mean_{k=0}^{W-1} x[n - k]^2)`).
template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class MovingRms {
public:
    MovingRms() noexcept = default;
    MovingRms(const MovingRms&) = delete;
    MovingRms& operator=(const MovingRms&) = delete;
    MovingRms(MovingRms&&) noexcept = default;
    MovingRms& operator=(MovingRms&&) noexcept = default;
    ~MovingRms() noexcept = default;

    [[nodiscard]] static Result<MovingRms> create(usize window_len, Allocator* alloc = nullptr);

    [[nodiscard]] T process_sample(T x) noexcept;
    [[nodiscard]] Error process(ArrayRef<T> in, MutArrayRef<T> out) noexcept;
    [[nodiscard]] T value() const noexcept;
    [[nodiscard]] T mean_square() const noexcept {
        const f64 tot = m_sum_sq_hi + m_sum_sq_lo;
        const f64 ms = (tot > 0.0) ? (tot * m_inv_win) : 0.0;
        return keel::as<T>(ms);
    }
    [[nodiscard]] usize window_length() const noexcept { return m_win_len; }
    void reset() noexcept;

private:
    Array<T> m_buf;
    usize m_win_len = 0;
    usize m_pos = 0;
    f64 m_sum_sq_hi = 0.0;
    f64 m_sum_sq_lo = 0.0;
    f64 m_shadow_sq_hi = 0.0;
    f64 m_shadow_sq_lo = 0.0;
    f64 m_inv_win = 0.0;
};

extern template class MovingRms<f32>;
extern template class MovingRms<f64>;

// ============================================================================
// Real-Time Phase Accumulator, Quadrature Oscillator & Nonlinear Waveshapers
// ============================================================================

// Normalized [0, 1) phase accumulator with zero heap allocation.
template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class Phasor {
public:
    Phasor() noexcept = default;
    Phasor(const Phasor&) = delete;
    Phasor& operator=(const Phasor&) = delete;
    Phasor(Phasor&&) noexcept = default;
    Phasor& operator=(Phasor&&) noexcept = default;
    ~Phasor() noexcept = default;

    [[nodiscard]] static Result<Phasor> create(T freq_hz, T fs_hz, T initial_phase = keel::as<T>(0),
                                               Allocator* alloc = nullptr) noexcept;

    [[nodiscard]] Error set_frequency(T freq_hz, T fs_hz) noexcept;
    void set_phase(T phase_01) noexcept;
    [[nodiscard]] T phase() const noexcept { return keel::as<T>(m_phase); }
    [[nodiscard]] T phase_inc() const noexcept { return keel::as<T>(m_inc); }

    [[nodiscard]] T next() noexcept;
    void process(MutArrayRef<T> out) noexcept;
    void reset(T initial_phase = keel::as<T>(0)) noexcept;

private:
    f64 m_phase = 0.0;
    f64 m_inc = 0.0;
};

extern template class Phasor<f32>;
extern template class Phasor<f64>;

// Trig-free SIMD quadrature oscillator using coupled complex rotation + Newton amplitude stabilization.
template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
class SinCosOscillator {
public:
    using ComplexType = keel::Complex<T>;

    SinCosOscillator() noexcept = default;
    SinCosOscillator(const SinCosOscillator&) = delete;
    SinCosOscillator& operator=(const SinCosOscillator&) = delete;
    SinCosOscillator(SinCosOscillator&&) noexcept = default;
    SinCosOscillator& operator=(SinCosOscillator&&) noexcept = default;
    ~SinCosOscillator() noexcept = default;

    [[nodiscard]] static Result<SinCosOscillator> create(T freq_hz, T fs_hz,
                                                         T initial_phase_rad = keel::as<T>(0),
                                                         Allocator* alloc = nullptr) noexcept;

    [[nodiscard]] Error set_frequency(T freq_hz, T fs_hz) noexcept;
    void set_phase(T phase_rad) noexcept;
    void reset(T initial_phase_rad = keel::as<T>(0)) noexcept;

    [[nodiscard]] T next_sin() noexcept;
    [[nodiscard]] T next_cos() noexcept;
    [[nodiscard]] ComplexType next_cis() noexcept;

    void process_sin(MutArrayRef<T> out) noexcept;
    void process_cos(MutArrayRef<T> out) noexcept;
    [[nodiscard]] Error process_sincos(MutArrayRef<T> sin_out, MutArrayRef<T> cos_out) noexcept;
    void process_cis(MutArrayRef<ComplexType> out) noexcept;

private:
    f64 m_re = 1.0;
    f64 m_im = 0.0;
    f64 m_step_re = 1.0;
    f64 m_step_im = 0.0;
    f64 m_dphi = 0.0;
    u32 m_renorm_counter = 0;
};

extern template class SinCosOscillator<f32>;
extern template class SinCosOscillator<f64>;

// Hard clipper clamping `x` to `[-limit, +limit]` (`limit >= 0`).
[[nodiscard]] constexpr f64 waveshape_hard_clip(f64 x, f64 limit = 1.0) noexcept {
    if (keel::is_nan(x)) return x;
    return (x < -limit) ? -limit : ((x > limit) ? limit : x);
}
[[nodiscard]] constexpr f32 waveshape_hard_clip(f32 x, f32 limit = 1.0f) noexcept {
    if (keel::is_nan(x)) return x;
    return (x < -limit) ? -limit : ((x > limit) ? limit : x);
}
[[nodiscard]] Error waveshape_hard_clip(ArrayRef<f64> x, f64 limit, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error waveshape_hard_clip(ArrayRef<f32> x, f32 limit, MutArrayRef<f32> out) noexcept;

// Algebraic soft clipper `x / (1 + |x|)` mapping `(-inf, +inf) -> (-1, +1)`.
[[nodiscard]] f64 waveshape_soft_clip(f64 x) noexcept;
[[nodiscard]] f32 waveshape_soft_clip(f32 x) noexcept;
[[nodiscard]] Error waveshape_soft_clip(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error waveshape_soft_clip(ArrayRef<f32> x, MutArrayRef<f32> out) noexcept;

// Hyperbolic tangent saturator `tanh(drive * x)` mapping `(-inf, +inf) -> (-1, +1)`.
[[nodiscard]] f64 waveshape_tanh(f64 x, f64 drive = 1.0) noexcept;
[[nodiscard]] f32 waveshape_tanh(f32 x, f32 drive = 1.0f) noexcept;
[[nodiscard]] Error waveshape_tanh(ArrayRef<f64> x, f64 drive, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error waveshape_tanh(ArrayRef<f32> x, f32 drive, MutArrayRef<f32> out) noexcept;

// Normalized arctangent saturator `(2 / pi) * atan(drive * x)` mapping `(-inf, +inf) -> (-1, +1)`.
[[nodiscard]] f64 waveshape_atan(f64 x, f64 drive = 1.0) noexcept;
[[nodiscard]] f32 waveshape_atan(f32 x, f32 drive = 1.0f) noexcept;
[[nodiscard]] Error waveshape_atan(ArrayRef<f64> x, f64 drive, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error waveshape_atan(ArrayRef<f32> x, f32 drive, MutArrayRef<f32> out) noexcept;

// Smooth cubic soft clipper `x - x^3 / 3` for `|x| < 1`, clamped to `+-2/3` for `|x| >= 1`.
[[nodiscard]] constexpr f64 waveshape_cubic(f64 x) noexcept {
    if (keel::is_nan(x)) return x;
    const f64 xc = (x < -1.0) ? -1.0 : ((x > 1.0) ? 1.0 : x);
    return xc * (1.0 - (xc * xc) * (1.0 / 3.0));
}
[[nodiscard]] constexpr f32 waveshape_cubic(f32 x) noexcept {
    if (keel::is_nan(x)) return x;
    const f32 xc = (x < -1.0f) ? -1.0f : ((x > 1.0f) ? 1.0f : x);
    return xc * (1.0f - (xc * xc) * (1.0f / 3.0f));
}
[[nodiscard]] Error waveshape_cubic(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error waveshape_cubic(ArrayRef<f32> x, MutArrayRef<f32> out) noexcept;

// ============================================================================
// Multi-Channel Stateful DSP System Object Kernels
// ============================================================================

struct IirFilterBank {
    Array<Array<c64>> states;
    bool is_complex = false;

    IirFilterBank() noexcept = default;
    explicit IirFilterBank(Allocator* alloc) noexcept : states(alloc) {}

    void reset() noexcept;
    [[nodiscard]] Error clone_into(IirFilterBank& dst, Allocator* alloc) const;
    [[nodiscard]] Error step_real(ArrayRef<f64> num, ArrayRef<f64> den, MatRef<f64> x,
                                  MutMatRef<f64> y, Allocator* alloc);
    [[nodiscard]] Error step_complex(ArrayRef<f64> num, ArrayRef<f64> den, MatRef<c64> x,
                                     MutMatRef<c64> y, Allocator* alloc);
};

struct FirInterpolatorBank {
    i32 factor = 2;
    Array<f64> num;
    Array<Array<c64>> delay;
    bool is_complex = false;

    FirInterpolatorBank() noexcept = default;
    explicit FirInterpolatorBank(Allocator* alloc) noexcept : num(alloc), delay(alloc) {}

    void reset() noexcept;
    void ensure_default_filter(Allocator* alloc);
    [[nodiscard]] Error clone_into(FirInterpolatorBank& dst, Allocator* alloc) const;
    [[nodiscard]] Error step_real(MatRef<f64> x, MutMatRef<f64> y, Allocator* alloc);
    [[nodiscard]] Error step_complex(MatRef<c64> x, MutMatRef<c64> y, Allocator* alloc);
};

struct VarFracDelayBank {
    i32 max_delay = 65536;
    f64 init_cond = 0.0;
    Array<Array<c64>> rings;
    usize ring_cap = 0u;
    usize head = 0u;
    usize filled = 0u;
    bool is_complex = false;

    VarFracDelayBank() noexcept = default;
    explicit VarFracDelayBank(Allocator* alloc) noexcept : rings(alloc) {}

    void reset() noexcept;
    [[nodiscard]] Error clone_into(VarFracDelayBank& dst, Allocator* alloc) const;
    [[nodiscard]] Error step_real(MatRef<f64> x, ArrayRef<f64> delay, MutMatRef<f64> y,
                                  Allocator* alloc);
    [[nodiscard]] Error step_complex(MatRef<c64> x, ArrayRef<f64> delay, MutMatRef<c64> y,
                                     Allocator* alloc);
};

} // namespace stem::signal
