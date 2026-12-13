#include "stem/signal.h"
#include "signal_internal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"
#include "keel/memory.h"

using namespace keel;

namespace stem::signal {

namespace {

constexpr usize next_pow2_stream(usize n) noexcept {
    if (n <= 1) return 1;
    usize p = 1;
    while (p < n) p <<= 1;
    return p;
}

constexpr usize gcd_stream(usize a, usize b) noexcept {
    while (b != 0) {
        const usize t = a % b;
        a = b;
        b = t;
    }
    return a;
}

template <typename T>
usize query_stream_biquad_lanes() noexcept {
    if constexpr (IsSame<T, f64>) {
        return internal::biquad_simd_lanes_f64();
    } else {
        return internal::biquad_simd_lanes_f32();
    }
}

struct QualitySpec {
    usize depth = 32;
    f64 beta = 8.6;
};

constexpr Result<QualitySpec> quality_to_spec(ResampleQuality q) noexcept {
    switch (q) {
    case ResampleQuality::Draft:
        return QualitySpec{8, 4.5};
    case ResampleQuality::Low:
        return QualitySpec{16, 6.0};
    case ResampleQuality::Normal:
        return QualitySpec{32, 8.6};
    case ResampleQuality::High:
        return QualitySpec{64, 10.6};
    case ResampleQuality::Ultra:
        return QualitySpec{128, 12.8};
    default:
        return ErrorCode::InvalidArgument;
    }
}

} // namespace

// ============================================================================
// 1. FirStream<T, TapT>
// ============================================================================

template <typename T, typename TapT>
Result<FirStream<T, TapT>> FirStream<T, TapT>::create(ArrayRef<TapT> b, Allocator* alloc) {
    if (b.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = b.size();
    if (m > Limits<usize>::kMax / 2) {
        return ErrorCode::InvalidArgument;
    }
    FirStream out;
    out.m_taps_rev = Array<TapT>(m, TapT{}, alloc);
    for (usize u = 0; u < m; ++u) {
        out.m_taps_rev[u] = b[m - 1 - u];
    }
    out.m_delay = Array<T>(2 * m, T{}, alloc);
    out.m_num_taps = m;
    out.m_pos = 0;
    return out;
}

template <typename T, typename TapT>
T FirStream<T, TapT>::process_sample(T x) noexcept {
    if (m_num_taps == 0) {
        return T{};
    }
    m_delay[m_pos] = x;
    m_delay[m_pos + m_num_taps] = x;
    const T y = internal::dot_kernel(m_taps_rev.data(), m_delay.data() + m_pos + 1, m_num_taps);
    ++m_pos;
    if (m_pos == m_num_taps) {
        m_pos = 0;
    }
    return y;
}

template <typename T, typename TapT>
Error FirStream<T, TapT>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    const usize n = in.size();
    if (m_num_taps == 0 || out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }
    if (m_num_taps == 1) {
        const TapT b0 = m_taps_rev[0];
        const T last_x = in[n - 1];
        for (usize i = 0; i < n; ++i) {
            out[i] = in[i] * b0;
        }
        m_delay[0] = last_x;
        m_delay[1] = last_x;
        m_pos = 0;
        return Error::ok();
    }

    const bool overlaps = (out.data() < in.data() + n) && (in.data() < out.data() + n);
    if (!overlaps && n >= m_num_taps + 8) {
        const usize prefix = m_num_taps - 1;
        for (usize i = 0; i < prefix; ++i) {
            out[i] = process_sample(in[i]);
        }
        internal::fir_steady_kernel(m_taps_rev.data(), m_num_taps, in.data(), out.data() + prefix,
                                    n - prefix);
        const T* tail = in.data() + (n - m_num_taps);
        for (usize k = 0; k < m_num_taps; ++k) {
            const T v = tail[k];
            m_delay[k] = v;
            m_delay[k + m_num_taps] = v;
        }
        m_pos = 0;
        return Error::ok();
    }

    for (usize i = 0; i < n; ++i) {
        out[i] = process_sample(in[i]);
    }
    return Error::ok();
}

template <typename T, typename TapT>
void FirStream<T, TapT>::reset() noexcept {
    for (usize i = 0; i < m_delay.size(); ++i) {
        m_delay[i] = T{};
    }
    m_pos = 0;
}

template class FirStream<f32, f32>;
template class FirStream<f64, f64>;
template class FirStream<c32, c32>;
template class FirStream<c64, c64>;
template class FirStream<c32, f32>;
template class FirStream<c64, f64>;

// ============================================================================
// 2. SosStream<T>
// ============================================================================

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
struct SosStream<T>::Impl {
    Array<internal::BiquadBlockSection<T>> secs;
    Array<T> states;
    usize num_sections = 0;
    usize channels = 1;
    T passthrough_gain = as<T>(1);
};

namespace {

template <typename T, typename ImplT>
void run_sos_stream_channel(ImplT& impl, usize ch, const T* in_ptr, T* out_ptr, usize n) noexcept {
    if (n == 0) return;
    if (impl.num_sections == 0) {
        if (impl.passthrough_gain == as<T>(1)) {
            if (out_ptr != in_ptr) {
                keel::mem_copy(out_ptr, in_ptr, n * sizeof(T));
            }
        } else {
            const T g = impl.passthrough_gain;
            for (usize i = 0; i < n; ++i) {
                out_ptr[i] = in_ptr[i] * g;
            }
        }
        return;
    }

    T* st = impl.states.data() + ch * 2 * impl.num_sections;
    if (impl.num_sections == 1) {
        internal::biquad_section_run(impl.secs[0], in_ptr, out_ptr, n, st[0], st[1], as<T>(1));
        return;
    }

    constexpr usize kTile = 1024;
    alignas(64) T tile_buf[kTile]{};
    const usize L = impl.num_sections;
    for (usize pos = 0; pos < n; pos += kTile) {
        const usize tn = keel::min(kTile, n - pos);
        internal::biquad_section_run(impl.secs[0], in_ptr + pos, tile_buf, tn, st[0], st[1],
                                     as<T>(1));
        for (usize s = 1; s + 1 < L; ++s) {
            internal::biquad_section_run(impl.secs[s], tile_buf, tile_buf, tn, st[2 * s + 0],
                                         st[2 * s + 1], as<T>(1));
        }
        const usize last = L - 1;
        internal::biquad_section_run(impl.secs[last], tile_buf, out_ptr + pos, tn,
                                     st[2 * last + 0], st[2 * last + 1], as<T>(1));
    }
}

} // namespace

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SosStream<T>::destroy() noexcept {
    if (m_impl != nullptr && m_alloc != nullptr) {
        m_alloc->destroy(m_impl);
    }
    m_impl = nullptr;
    m_alloc = nullptr;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<SosStream<T>> SosStream<T>::create(MatRef<T> sos, usize channels, T gain,
                                          Allocator* alloc) {
    if (channels == 0 || !keel::is_finite(gain)) {
        return ErrorCode::InvalidArgument;
    }
    if (!sos.empty() && sos.cols() != 6) {
        return ErrorCode::InvalidArgument;
    }
    const usize L = sos.rows();
    const T* sp = sos.data();
    for (usize s = 0; s < L; ++s) {
        const T a0 = sp[3 * L + s];
        if (!keel::is_finite(a0) || a0 == as<T>(0)) {
            return ErrorCode::InvalidArgument;
        }
        for (usize c = 0; c < 6; ++c) {
            if (!keel::is_finite(sp[c * L + s])) {
                return ErrorCode::InvalidArgument;
            }
        }
    }

    Allocator* actual_alloc = alloc ? alloc : keel::default_allocator();
    Impl* impl = actual_alloc->create<Impl>();
    impl->num_sections = L;
    impl->channels = channels;
    impl->passthrough_gain = gain;

    if (L > 0) {
        impl->secs = Array<internal::BiquadBlockSection<T>>(
            L, internal::BiquadBlockSection<T>{}, actual_alloc);
        impl->states = Array<T>(channels * L * 2, as<T>(0), actual_alloc);
        const usize lanes = query_stream_biquad_lanes<T>();
        const f64 g64 = as<f64>(gain);
        const bool zero_gain = (g64 == 0.0);
        const f64 g_sec = zero_gain ? 0.0 : keel::pow(keel::abs(g64), 1.0 / as<f64>(L));
        const f64 g_sign = (g64 < 0.0) ? -1.0 : 1.0;

        for (usize s = 0; s < L; ++s) {
            const f64 inv_a0 = 1.0 / as<f64>(sp[3 * L + s]);
            const f64 sc = zero_gain ? ((s == 0) ? 0.0 : 1.0) : ((s == 0) ? (g_sign * g_sec) : g_sec);
            const T b0 = as<T>(as<f64>(sp[0 * L + s]) * inv_a0 * sc);
            const T b1 = as<T>(as<f64>(sp[1 * L + s]) * inv_a0 * sc);
            const T b2 = as<T>(as<f64>(sp[2 * L + s]) * inv_a0 * sc);
            const T a1 = as<T>(as<f64>(sp[4 * L + s]) * inv_a0);
            const T a2 = as<T>(as<f64>(sp[5 * L + s]) * inv_a0);
            internal::init_biquad_block_section(impl->secs[s], b0, b1, b2, a1, a2, lanes);
        }
    }
    return SosStream<T>(impl, actual_alloc);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<SosStream<T>> SosStream<T>::create(ArrayRef<BiquadCoeffs<T>> sections, usize channels,
                                          T gain, Allocator* alloc) {
    if (channels == 0 || !keel::is_finite(gain)) {
        return ErrorCode::InvalidArgument;
    }
    const usize L = sections.size();
    for (usize s = 0; s < L; ++s) {
        const auto& c = sections[s];
        if (!keel::is_finite(c.b0) || !keel::is_finite(c.b1) || !keel::is_finite(c.b2) ||
            !keel::is_finite(c.a1) || !keel::is_finite(c.a2)) {
            return ErrorCode::InvalidArgument;
        }
    }

    Allocator* actual_alloc = alloc ? alloc : keel::default_allocator();
    Impl* impl = actual_alloc->create<Impl>();
    impl->num_sections = L;
    impl->channels = channels;
    impl->passthrough_gain = gain;

    if (L > 0) {
        impl->secs = Array<internal::BiquadBlockSection<T>>(
            L, internal::BiquadBlockSection<T>{}, actual_alloc);
        impl->states = Array<T>(channels * L * 2, as<T>(0), actual_alloc);
        const usize lanes = query_stream_biquad_lanes<T>();
        const f64 g64 = as<f64>(gain);
        const bool zero_gain = (g64 == 0.0);
        const f64 g_sec = zero_gain ? 0.0 : keel::pow(keel::abs(g64), 1.0 / as<f64>(L));
        const f64 g_sign = (g64 < 0.0) ? -1.0 : 1.0;

        for (usize s = 0; s < L; ++s) {
            const auto& c = sections[s];
            const f64 sc = zero_gain ? ((s == 0) ? 0.0 : 1.0) : ((s == 0) ? (g_sign * g_sec) : g_sec);
            internal::init_biquad_block_section(impl->secs[s], as<T>(as<f64>(c.b0) * sc),
                                                as<T>(as<f64>(c.b1) * sc),
                                                as<T>(as<f64>(c.b2) * sc), c.a1, c.a2, lanes);
        }
    }
    return SosStream<T>(impl, actual_alloc);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<SosStream<T>> SosStream<T>::create(const SosResult& sos, usize channels, Allocator* alloc) {
    if constexpr (IsSame<T, f64>) {
        if (!sos.sos.empty() && sos.sos.size() != sos.num_sections * 6) {
            return ErrorCode::InvalidArgument;
        }
        return create(sos.view(), channels, sos.gain, alloc);
    } else {
        ArenaTemp scratch = keel::get_scratch(alloc);
        KEEL_TRY_ASSIGN(const SosResultF32 s32, sos.to_f32(scratch.allocator()));
        return create(s32.view(), channels, s32.gain, alloc);
    }
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<SosStream<T>> SosStream<T>::create(const SosResultF32& sos, usize channels, Allocator* alloc)
    requires keel::IsSame<T, f32>
{
    if (!sos.sos.empty() && sos.sos.size() != sos.num_sections * 6) {
        return ErrorCode::InvalidArgument;
    }
    return create(sos.view(), channels, sos.gain, alloc);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error SosStream<T>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_impl == nullptr || m_impl->channels != 1 || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    run_sos_stream_channel(*m_impl, 0, in.data(), out.data(), in.size());
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error SosStream<T>::process_planar(ArrayRef<ArrayRef<T>> in_ch,
                                   ArrayRef<MutArrayRef<T>> out_ch) noexcept {
    if (m_impl == nullptr) {
        return ErrorCode::InvalidArgument;
    }
    const usize chs = m_impl->channels;
    if (in_ch.size() != chs || out_ch.size() != chs) {
        return ErrorCode::InvalidArgument;
    }
    const usize frames = in_ch[0].size();
    for (usize c = 0; c < chs; ++c) {
        if (in_ch[c].size() != frames || out_ch[c].size() < frames) {
            return ErrorCode::InvalidArgument;
        }
    }
    for (usize c = 0; c < chs; ++c) {
        run_sos_stream_channel(*m_impl, c, in_ch[c].data(), out_ch[c].data(), frames);
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error SosStream<T>::process_interleaved(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_impl == nullptr || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize chs = m_impl->channels;
    if ((in.size() % chs) != 0) {
        return ErrorCode::InvalidArgument;
    }
    if (chs == 1) {
        return process(in, out);
    }
    const usize frames = in.size() / chs;
    constexpr usize kFrameTile = 256;

    if (chs <= 8) {
        alignas(64) T ch_tile[8][kFrameTile]{};
        for (usize f0 = 0; f0 < frames; f0 += kFrameTile) {
            const usize fn = keel::min(kFrameTile, frames - f0);
            const T* ip = in.data() + f0 * chs;
            for (usize f = 0; f < fn; ++f) {
                for (usize c = 0; c < chs; ++c) {
                    ch_tile[c][f] = ip[f * chs + c];
                }
            }
            for (usize c = 0; c < chs; ++c) {
                run_sos_stream_channel(*m_impl, c, ch_tile[c], ch_tile[c], fn);
            }
            T* op = out.data() + f0 * chs;
            for (usize f = 0; f < fn; ++f) {
                for (usize c = 0; c < chs; ++c) {
                    op[f * chs + c] = ch_tile[c][f];
                }
            }
        }
        return Error::ok();
    }

    alignas(64) T ch_buf[kFrameTile]{};
    for (usize f0 = 0; f0 < frames; f0 += kFrameTile) {
        const usize fn = keel::min(kFrameTile, frames - f0);
        for (usize c = 0; c < chs; ++c) {
            const T* ip = in.data() + f0 * chs + c;
            for (usize f = 0; f < fn; ++f) {
                ch_buf[f] = ip[f * chs];
            }
            run_sos_stream_channel(*m_impl, c, ch_buf, ch_buf, fn);
            T* op = out.data() + f0 * chs + c;
            for (usize f = 0; f < fn; ++f) {
                op[f * chs] = ch_buf[f];
            }
        }
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SosStream<T>::reset() noexcept {
    if (m_impl != nullptr) {
        for (usize i = 0; i < m_impl->states.size(); ++i) {
            m_impl->states[i] = as<T>(0);
        }
    }
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
usize SosStream<T>::num_sections() const noexcept {
    return (m_impl != nullptr) ? m_impl->num_sections : 0;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
usize SosStream<T>::channels() const noexcept {
    return (m_impl != nullptr) ? m_impl->channels : 0;
}

template class SosStream<f32>;
template class SosStream<f64>;

// ============================================================================
// 3. ResamplerStream<T>
// ============================================================================

template <typename T>
Result<ResamplerStream<T>> ResamplerStream<T>::create(ResampleQuality quality, usize interp_p,
                                                      usize decim_q, f64 scale, f64 cutoff,
                                                      Allocator* alloc) {
    KEEL_TRY_ASSIGN(const QualitySpec spec, quality_to_spec(quality));
    return create_custom(spec.depth, interp_p, decim_q, spec.beta, scale, cutoff, alloc);
}

template <typename T>
Result<ResamplerStream<T>> ResamplerStream<T>::create_custom(usize taps_per_phase, usize interp_p,
                                                             usize decim_q, f64 beta, f64 scale,
                                                             f64 cutoff, Allocator* alloc) {
    if (taps_per_phase < 2 || interp_p == 0 || decim_q == 0 || !keel::is_finite(beta) ||
        beta < 0.0 || !keel::is_finite(scale) || !keel::is_finite(cutoff) || !(cutoff > 0.0) ||
        !(cutoff <= 0.5)) {
        return ErrorCode::InvalidArgument;
    }

    const usize g = gcd_stream(interp_p, decim_q);
    const usize p = interp_p / g;
    const usize q = decim_q / g;
    if (p > Limits<usize>::kMax / taps_per_phase || taps_per_phase > Limits<usize>::kMax / 2) {
        return ErrorCode::InvalidArgument;
    }
    const usize total_taps = p * taps_per_phase;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> kw(total_taps, 0.0, scratch.allocator());
    KEEL_TRY(kaiser(beta, kw.as_mut_ref()));

    const usize pq_max = keel::max(p, q);
    const f64 w_cut = (2.0 * cutoff) / as<f64>(pq_max);
    const f64 center = 0.5 * as<f64>(total_taps - 1);

    Array<f64> proto(total_taps, 0.0, scratch.allocator());
    f64 total_sum = 0.0;
    for (usize i = 0; i < total_taps; ++i) {
        const f64 t = as<f64>(i) - center;
        const f64 sv =
            (keel::abs(t) < 1e-15) ? w_cut : (keel::sin(kPi * w_cut * t) / (kPi * t));
        proto[i] = sv * kw[i];
        total_sum += proto[i];
    }
    const f64 overall_norm =
        (keel::abs(total_sum) > 1e-300) ? ((as<f64>(p) * scale) / total_sum) : 0.0;

    ResamplerStream<T> out;
    out.m_poly_taps = Array<Real>(total_taps, as<Real>(0), alloc);
    out.m_delay = Array<T>(2 * taps_per_phase, T{}, alloc);
    out.m_p = p;
    out.m_q = q;
    out.m_depth = taps_per_phase;
    out.m_phase = 0;
    out.m_in_needed = 1;
    out.m_pos = 0;

    for (usize ph = 0; ph < p; ++ph) {
        Real* dst = out.m_poly_taps.data() + ph * taps_per_phase;
        f64 ph_sum = 0.0;
        for (usize u = 0; u < taps_per_phase; ++u) {
            const usize src_idx = ph + (taps_per_phase - 1 - u) * p;
            ph_sum += proto[src_idx];
        }
        // Per-phase unity DC normalization eliminates polyphase ripple on DC signals.
        const f64 ph_norm = (keel::abs(ph_sum) > 1e-12) ? (scale / ph_sum) : overall_norm;
        for (usize u = 0; u < taps_per_phase; ++u) {
            const usize src_idx = ph + (taps_per_phase - 1 - u) * p;
            dst[u] = as<Real>(proto[src_idx] * ph_norm);
        }
    }
    return out;
}

template <typename T>
usize ResamplerStream<T>::output_size_for_input(usize in_len) const noexcept {
    if (m_depth == 0 || in_len < m_in_needed) {
        return 0;
    }
    const usize rem_in = in_len - m_in_needed;
    return usize{1} + (rem_in * m_p + (m_p - usize{1} - m_phase)) / m_q;
}

template <typename T>
usize ResamplerStream<T>::input_size_for_output(usize out_len) const noexcept {
    if (m_depth == 0 || out_len == 0) {
        return 0;
    }
    return m_in_needed + (m_phase + (out_len - usize{1}) * m_q) / m_p;
}

template <typename T>
Result<usize> ResamplerStream<T>::process_push(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_depth == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize in_len = in.size();
    const usize expected_out = output_size_for_input(in_len);
    if (out.size() < expected_out) {
        return ErrorCode::InvalidArgument;
    }
    if (in_len == 0 && expected_out == 0) {
        return usize{0};
    }

    const bool overlaps =
        (expected_out > 0) && (out.data() < in.data() + in_len) && (in.data() < out.data() + expected_out);
    if (overlaps) {
        return ErrorCode::InvalidArgument;
    }

    usize in_idx = 0;
    usize out_idx = 0;
    const Real* poly_base = m_poly_taps.data();
    T* delay_ptr = m_delay.data();
    const usize depth = m_depth;
    const usize p = m_p;
    const usize q = m_q;

    while (true) {
        if (m_in_needed > 0) {
            const usize avail = in_len - in_idx;
            if (avail < m_in_needed) {
                for (usize k = 0; k < avail; ++k) {
                    const T x = in[in_idx++];
                    delay_ptr[m_pos] = x;
                    delay_ptr[m_pos + depth] = x;
                    ++m_pos;
                    if (m_pos == depth) m_pos = 0;
                }
                m_in_needed -= avail;
                break;
            }
            for (usize k = 0; k < m_in_needed; ++k) {
                const T x = in[in_idx++];
                delay_ptr[m_pos] = x;
                delay_ptr[m_pos + depth] = x;
                ++m_pos;
                if (m_pos == depth) m_pos = 0;
            }
            m_in_needed = 0;
        }

        const T* hist = delay_ptr + m_pos;
        while (m_in_needed == 0) {
            out[out_idx++] = internal::dot_kernel(poly_base + m_phase * depth, hist, depth);
            const usize next_u = m_phase + q;
            m_in_needed = next_u / p;
            m_phase = next_u % p;
        }
    }
    return out_idx;
}

template <typename T>
Result<usize> ResamplerStream<T>::process_pull(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_depth == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize out_len = out.size();
    if (out_len == 0) {
        return usize{0};
    }
    const usize req_in = input_size_for_output(out_len);
    if (in.size() < req_in) {
        return ErrorCode::InvalidArgument;
    }
    if ((req_in > 0) && (out.data() < in.data() + req_in) && (in.data() < out.data() + out_len)) {
        return ErrorCode::InvalidArgument;
    }

    usize in_idx = 0;
    usize out_idx = 0;
    const Real* poly_base = m_poly_taps.data();
    T* delay_ptr = m_delay.data();
    const usize depth = m_depth;
    const usize p = m_p;
    const usize q = m_q;

    while (out_idx < out_len) {
        for (usize k = 0; k < m_in_needed; ++k) {
            const T x = in[in_idx++];
            delay_ptr[m_pos] = x;
            delay_ptr[m_pos + depth] = x;
            ++m_pos;
            if (m_pos == depth) m_pos = 0;
        }
        m_in_needed = 0;

        const T* hist = delay_ptr + m_pos;
        while (m_in_needed == 0 && out_idx < out_len) {
            out[out_idx++] = internal::dot_kernel(poly_base + m_phase * depth, hist, depth);
            const usize next_u = m_phase + q;
            m_in_needed = next_u / p;
            m_phase = next_u % p;
        }
    }
    return in_idx;
}

template <typename T>
usize ResamplerStream<T>::skip_output(usize out_samples, ArrayRef<T> in) noexcept {
    if (m_depth == 0 || out_samples == 0) {
        return 0;
    }
    const bool feed_zeros = in.empty();
    const usize in_len = in.size();
    usize in_idx = 0;
    usize skipped = 0;
    T* delay_ptr = m_delay.data();
    const usize depth = m_depth;

    while (skipped < out_samples) {
        if (!feed_zeros) {
            const usize avail = in_len - in_idx;
            if (avail < m_in_needed) {
                for (usize k = 0; k < avail; ++k) {
                    const T x = in[in_idx++];
                    delay_ptr[m_pos] = x;
                    delay_ptr[m_pos + depth] = x;
                    ++m_pos;
                    if (m_pos == depth) m_pos = 0;
                }
                m_in_needed -= avail;
                break;
            }
        }
        for (usize k = 0; k < m_in_needed; ++k) {
            const T x = feed_zeros ? T{} : in[in_idx++];
            delay_ptr[m_pos] = x;
            delay_ptr[m_pos + depth] = x;
            ++m_pos;
            if (m_pos == depth) m_pos = 0;
        }
        m_in_needed = 0;
        while (m_in_needed == 0 && skipped < out_samples) {
            ++skipped;
            const usize next_u = m_phase + m_q;
            m_in_needed = next_u / m_p;
            m_phase = next_u % m_p;
        }
    }
    return in_idx;
}

template <typename T>
f64 ResamplerStream<T>::fractional_delay() const noexcept {
    if (m_depth == 0) return 0.0;
    return 0.5 * as<f64>(m_p * m_depth - 1) / as<f64>(m_q);
}

template <typename T>
usize ResamplerStream<T>::delay_samples() const noexcept {
    if (m_depth == 0) return 0;
    return (m_p * m_depth - 1) / (2 * m_q);
}

template <typename T>
void ResamplerStream<T>::reset() noexcept {
    for (usize i = 0; i < m_delay.size(); ++i) {
        m_delay[i] = T{};
    }
    m_phase = 0;
    m_in_needed = 1;
    m_pos = 0;
}

template class ResamplerStream<f32>;
template class ResamplerStream<f64>;
template class ResamplerStream<c32>;
template class ResamplerStream<c64>;

// ============================================================================
// 4. FftConvolver<T> (Zero-Latency Uniformly Partitioned FDL Overlap-Add)
// ============================================================================

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
struct FftConvolver<T>::Impl {
    using C = keel::Complex<T>;

    FirStream<T, T> head_fir;
    keel::fft::FftPlan1DT<T> plan;
    Arena scratch;
    Array<C> ir_spectra;
    Array<C> fdl;
    Array<C> freq_acc;
    Array<T> fft_time_buf;
    Array<T> in_block;
    Array<T> tail_ready;
    Array<T> tail_overlap;
    usize ir_len = 0;
    usize block_sz = 0;
    usize n_bins = 0;
    usize num_parts = 0;
    usize tail_parts = 0;
    usize block_pos = 0;
    usize fdl_head = 0;

    Impl(usize scratch_cap, Allocator* alloc) noexcept
        : scratch(scratch_cap, alloc),
          ir_spectra(alloc),
          fdl(alloc),
          freq_acc(alloc),
          fft_time_buf(alloc),
          in_block(alloc),
          tail_ready(alloc),
          tail_overlap(alloc) {}
};

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void FftConvolver<T>::destroy() noexcept {
    if (m_impl != nullptr && m_alloc != nullptr) {
        m_alloc->destroy(m_impl);
    }
    m_impl = nullptr;
    m_alloc = nullptr;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<FftConvolver<T>> FftConvolver<T>::create(ArrayRef<T> ir, usize block_size,
                                                Allocator* alloc) {
    if (ir.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize ir_len = ir.size();
    usize B = 0;
    if (block_size > 0) {
        B = keel::max<usize>(usize{16}, next_pow2_stream(block_size));
    } else if (ir_len <= 512) {
        B = 64;
    } else if (ir_len <= 4096) {
        B = 128;
    } else if (ir_len <= 32768) {
        B = 256;
    } else {
        B = 512;
    }

    const usize head_len = keel::min(ir_len, B);
    const usize num_parts = (ir_len + B - 1) / B;
    const usize tail_parts = num_parts - 1;
    const usize nfft = 2 * B;
    const usize n_bins = B + 1;

    Allocator* actual_alloc = alloc ? alloc : keel::default_allocator();
    KEEL_TRY_ASSIGN(auto head, (FirStream<T, T>::create(ir.slice(0, head_len), actual_alloc)));

    keel::fft::FftPlan1DT<T> plan;
    usize scratch_cap = usize{4096};
    if (tail_parts > 0) {
        KEEL_TRY_ASSIGN(plan, keel::fft::FftPlan1DT<T>::create(nfft, actual_alloc));
        scratch_cap = keel::max<usize>(usize{16384}, plan.scratch_bytes() * 2 + usize{4096});
    }

    Impl* impl = actual_alloc->create<Impl>(scratch_cap, actual_alloc);
    impl->head_fir = keel::move(head);
    impl->ir_len = ir_len;
    impl->block_sz = B;
    impl->n_bins = n_bins;
    impl->num_parts = num_parts;
    impl->tail_parts = tail_parts;
    impl->block_pos = 0;
    impl->fdl_head = 0;

    if (tail_parts > 0) {
        using C = keel::Complex<T>;
        const C cz(as<T>(0), as<T>(0));
        impl->plan = keel::move(plan);
        impl->ir_spectra = Array<C>(tail_parts * n_bins, cz, actual_alloc);
        impl->fdl = Array<C>(tail_parts * n_bins, cz, actual_alloc);
        impl->freq_acc = Array<C>(n_bins, cz, actual_alloc);
        impl->fft_time_buf = Array<T>(nfft, as<T>(0), actual_alloc);
        impl->in_block = Array<T>(B, as<T>(0), actual_alloc);
        impl->tail_ready = Array<T>(B, as<T>(0), actual_alloc);
        impl->tail_overlap = Array<T>(B, as<T>(0), actual_alloc);

        for (usize p = 1; p < num_parts; ++p) {
            const usize start = p * B;
            const usize plen = keel::min(B, ir_len - start);
            for (usize i = 0; i < plen; ++i) {
                impl->fft_time_buf[i] = ir[start + i];
            }
            for (usize i = plen; i < nfft; ++i) {
                impl->fft_time_buf[i] = as<T>(0);
            }
            impl->scratch.reset();
            const Error err = impl->plan.exec_rfft(
                impl->fft_time_buf.as_ref(), keel::fft::FftNormalization::Backward,
                impl->ir_spectra.as_mut_ref().slice((p - 1) * n_bins, n_bins), impl->scratch);
            if (!err.is_ok()) {
                actual_alloc->destroy(impl);
                return err;
            }
        }
        // Pre-warm irfft path on `impl->scratch` so `process()` never commits pages on first block
        impl->scratch.reset();
        const Error warm_err = impl->plan.exec_irfft(
            impl->freq_acc.as_ref(), keel::fft::FftNormalization::Backward,
            impl->fft_time_buf.as_mut_ref(), impl->scratch);
        if (!warm_err.is_ok()) {
            actual_alloc->destroy(impl);
            return warm_err;
        }
        for (usize i = 0; i < nfft; ++i) {
            impl->fft_time_buf[i] = as<T>(0);
        }
    }

    return FftConvolver<T>(impl, actual_alloc);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error FftConvolver<T>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_impl == nullptr || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = in.size();
    if (n == 0) {
        return Error::ok();
    }
    if (m_impl->tail_parts == 0) {
        return m_impl->head_fir.process(in, out);
    }

    using C = keel::Complex<T>;
    const usize B = m_impl->block_sz;
    const usize nfft = 2 * B;
    const usize n_bins = m_impl->n_bins;
    const usize tail_parts = m_impl->tail_parts;
    usize pos = 0;

    while (pos < n) {
        const usize bpos = m_impl->block_pos;
        const usize step = keel::min(n - pos, B - bpos);

        // Stage input into `in_block` first so in-place (`in == out`) is completely safe.
        T* blk_dst = m_impl->in_block.data() + bpos;
        const T* src_ptr = in.data() + pos;
        for (usize i = 0; i < step; ++i) {
            blk_dst[i] = src_ptr[i];
        }

        KEEL_TRY(m_impl->head_fir.process(ArrayRef<T>(blk_dst, step), out.slice(pos, step)));

        const T* tr_ptr = m_impl->tail_ready.data() + bpos;
        T* dst_ptr = out.data() + pos;
        for (usize i = 0; i < step; ++i) {
            dst_ptr[i] += tr_ptr[i];
        }

        m_impl->block_pos = bpos + step;
        pos += step;

        if (m_impl->block_pos == B) {
            m_impl->fdl_head = (m_impl->fdl_head == 0) ? (tail_parts - 1) : (m_impl->fdl_head - 1);

            for (usize i = 0; i < B; ++i) {
                m_impl->fft_time_buf[i] = m_impl->in_block[i];
            }
            for (usize i = B; i < nfft; ++i) {
                m_impl->fft_time_buf[i] = as<T>(0);
            }

            MutArrayRef<C> fdl_slot =
                m_impl->fdl.as_mut_ref().slice(m_impl->fdl_head * n_bins, n_bins);
            m_impl->scratch.reset();
            KEEL_TRY(m_impl->plan.exec_rfft(m_impl->fft_time_buf.as_ref(),
                                            keel::fft::FftNormalization::Backward, fdl_slot,
                                            m_impl->scratch));

            const C cz(as<T>(0), as<T>(0));
            C* acc_ptr = m_impl->freq_acc.data();
            for (usize k = 0; k < n_bins; ++k) {
                acc_ptr[k] = cz;
            }

            for (usize t = 0; t < tail_parts; ++t) {
                const usize slot = (m_impl->fdl_head + t) % tail_parts;
                const C* x_spec = m_impl->fdl.data() + slot * n_bins;
                const C* h_spec = m_impl->ir_spectra.data() + t * n_bins;
                internal::complex_fma_kernel(x_spec, h_spec, acc_ptr, n_bins);
            }

            m_impl->scratch.reset();
            KEEL_TRY(m_impl->plan.exec_irfft(m_impl->freq_acc.as_ref(),
                                             keel::fft::FftNormalization::Backward,
                                             m_impl->fft_time_buf.as_mut_ref(), m_impl->scratch));

            for (usize m = 0; m < B; ++m) {
                m_impl->tail_ready[m] = m_impl->tail_overlap[m] + m_impl->fft_time_buf[m];
                m_impl->tail_overlap[m] = m_impl->fft_time_buf[B + m];
            }
            m_impl->block_pos = 0;
        }
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void FftConvolver<T>::reset() noexcept {
    if (m_impl == nullptr) return;
    m_impl->head_fir.reset();
    using C = keel::Complex<T>;
    const C cz(as<T>(0), as<T>(0));
    for (usize i = 0; i < m_impl->fdl.size(); ++i) m_impl->fdl[i] = cz;
    for (usize i = 0; i < m_impl->in_block.size(); ++i) m_impl->in_block[i] = as<T>(0);
    for (usize i = 0; i < m_impl->tail_ready.size(); ++i) m_impl->tail_ready[i] = as<T>(0);
    for (usize i = 0; i < m_impl->tail_overlap.size(); ++i) m_impl->tail_overlap[i] = as<T>(0);
    m_impl->block_pos = 0;
    m_impl->fdl_head = 0;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
usize FftConvolver<T>::ir_length() const noexcept {
    return (m_impl != nullptr) ? m_impl->ir_len : 0;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
usize FftConvolver<T>::block_size() const noexcept {
    return (m_impl != nullptr) ? m_impl->block_sz : 0;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
usize FftConvolver<T>::num_partitions() const noexcept {
    return (m_impl != nullptr) ? m_impl->num_parts : 0;
}

template class FftConvolver<f32>;
template class FftConvolver<f64>;

// ============================================================================
// 5. DelayLine<T>, FracDelayLine<T>, MovingSum<T>, MovingRms<T>
// ============================================================================

template <typename T>
Result<DelayLine<T>> DelayLine<T>::create(usize max_delay, usize initial_delay, Allocator* alloc) {
    if (initial_delay > max_delay || max_delay >= (Limits<usize>::kMax / 2)) {
        return ErrorCode::InvalidArgument;
    }
    const usize cap = next_pow2_stream(max_delay + 1);
    DelayLine<T> out;
    out.m_buf = Array<T>(cap, T{}, alloc);
    out.m_mask = cap - 1;
    out.m_max_delay = max_delay;
    out.m_delay = initial_delay;
    out.m_write = 0;
    return out;
}

template <typename T>
Error DelayLine<T>::set_delay(usize delay) noexcept {
    if (m_buf.empty() || delay > m_max_delay) {
        return ErrorCode::InvalidArgument;
    }
    m_delay = delay;
    return Error::ok();
}

template <typename T>
T DelayLine<T>::process_sample(T x) noexcept {
    if (m_buf.empty()) return T{};
    m_buf[m_write] = x;
    const T y = m_buf[(m_write - m_delay) & m_mask];
    m_write = (m_write + 1) & m_mask;
    return y;
}

template <typename T>
T DelayLine<T>::tap(usize delay_samples) const noexcept {
    if (m_buf.empty()) return T{};
    const usize d = keel::min(delay_samples, m_max_delay);
    const usize last_w = (m_write - 1) & m_mask;
    return m_buf[(last_w - d) & m_mask];
}

template <typename T>
Error DelayLine<T>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_buf.empty() || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = in.size();
    for (usize i = 0; i < n; ++i) {
        out[i] = process_sample(in[i]);
    }
    return Error::ok();
}

template <typename T>
void DelayLine<T>::reset() noexcept {
    for (usize i = 0; i < m_buf.size(); ++i) {
        m_buf[i] = T{};
    }
    m_write = 0;
}

template class DelayLine<f32>;
template class DelayLine<f64>;
template class DelayLine<c32>;
template class DelayLine<c64>;

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<FracDelayLine<T>> FracDelayLine<T>::create(usize max_delay, T initial_delay,
                                                  FracDelayInterp mode, Allocator* alloc) {
    if (!keel::is_finite(initial_delay) || initial_delay < as<T>(0) ||
        initial_delay > as<T>(max_delay) || max_delay >= (Limits<usize>::kMax / 2 - 4)) {
        return ErrorCode::InvalidArgument;
    }
    switch (mode) {
    case FracDelayInterp::Linear:
    case FracDelayInterp::CubicLagrange:
        break;
    default:
        return ErrorCode::InvalidArgument;
    }
    const usize cap = next_pow2_stream(max_delay + 4);
    FracDelayLine<T> out;
    out.m_buf = Array<T>(cap, as<T>(0), alloc);
    out.m_mask = cap - 1;
    out.m_max_delay = max_delay;
    out.m_write = 0;
    out.m_delay = initial_delay;
    out.m_mode = mode;
    return out;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error FracDelayLine<T>::set_delay(T delay) noexcept {
    if (m_buf.empty() || !keel::is_finite(delay) || delay < as<T>(0) ||
        delay > as<T>(m_max_delay)) {
        return ErrorCode::InvalidArgument;
    }
    m_delay = delay;
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T FracDelayLine<T>::process_sample(T x, T delay_samples) noexcept {
    if (m_buf.empty()) return as<T>(0);
    const usize w = m_write;
    m_buf[w] = x;
    m_write = (w + 1) & m_mask;

    const T d_clamped = keel::clamp(delay_samples, as<T>(0), as<T>(m_max_delay));
    if (m_mode == FracDelayInterp::Linear) {
        const usize d0 = as<usize>(d_clamped);
        const T mu = d_clamped - as<T>(d0);
        const T s0 = m_buf[(w - d0) & m_mask];
        const T s1 = m_buf[(w - d0 - 1) & m_mask];
        return s0 + mu * (s1 - s0);
    }

    // 4-point Cubic Lagrange interpolation (strictly causal for d < 1, centered for d >= 1)
    usize d_base = 0;
    f64 u = as<f64>(d_clamped);
    if (u >= 1.0) {
        const usize di = as<usize>(u);
        d_base = di - 1;
        u -= as<f64>(d_base);
    }

    const f64 y0 = as<f64>(m_buf[(w - d_base) & m_mask]);
    const f64 y1 = as<f64>(m_buf[(w - d_base - 1) & m_mask]);
    const f64 y2 = as<f64>(m_buf[(w - d_base - 2) & m_mask]);
    const f64 y3 = as<f64>(m_buf[(w - d_base - 3) & m_mask]);

    const f64 um1 = u - 1.0;
    const f64 um2 = u - 2.0;
    const f64 um3 = u - 3.0;
    constexpr f64 kOneSixth = 1.0 / 6.0;
    const f64 l0 = -kOneSixth * um1 * um2 * um3;
    const f64 l1 = 0.5 * u * um2 * um3;
    const f64 l2 = -0.5 * u * um1 * um3;
    const f64 l3 = kOneSixth * u * um1 * um2;
    return as<T>((l0 * y0 + l1 * y1) + (l2 * y2 + l3 * y3));
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T FracDelayLine<T>::process_sample(T x) noexcept {
    return process_sample(x, m_delay);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error FracDelayLine<T>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_buf.empty() || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = in.size();
    const T d = m_delay;
    for (usize i = 0; i < n; ++i) {
        out[i] = process_sample(in[i], d);
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error FracDelayLine<T>::process_modulated(ArrayRef<T> in, ArrayRef<T> delay_mod,
                                          MutArrayRef<T> out) noexcept {
    const usize n = in.size();
    if (m_buf.empty() || delay_mod.size() < n || out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < n; ++i) {
        const T di = delay_mod[i];
        out[i] = process_sample(in[i], di);
    }
    if (n > 0) {
        m_delay = keel::clamp(delay_mod[n - 1], as<T>(0), as<T>(m_max_delay));
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void FracDelayLine<T>::reset() noexcept {
    for (usize i = 0; i < m_buf.size(); ++i) {
        m_buf[i] = as<T>(0);
    }
    m_write = 0;
}

template class FracDelayLine<f32>;
template class FracDelayLine<f64>;

inline void two_sum_acc(f64& hi, f64& lo, f64 x) noexcept {
    const f64 s = hi + x;
    const f64 v = s - hi;
    const f64 err = (hi - (s - v)) + (x - v);
    lo += err;
    const f64 nh = s + lo;
    lo -= (nh - s);
    hi = nh;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<MovingSum<T>> MovingSum<T>::create(usize window_len, Allocator* alloc) {
    if (window_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    MovingSum<T> out;
    out.m_buf = Array<T>(window_len, as<T>(0), alloc);
    out.m_win_len = window_len;
    out.m_pos = 0;
    out.m_sum_hi = 0.0;
    out.m_sum_lo = 0.0;
    out.m_shadow_hi = 0.0;
    out.m_shadow_lo = 0.0;
    out.m_inv_win = 1.0 / as<f64>(window_len);
    return out;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T MovingSum<T>::process_sample(T x) noexcept {
    if (m_win_len == 0) return as<T>(0);
    const f64 xf = as<f64>(x);
    const f64 old = as<f64>(m_buf[m_pos]);
    m_buf[m_pos] = x;
    two_sum_acc(m_shadow_hi, m_shadow_lo, xf);
    ++m_pos;
    if (m_pos == m_win_len) {
        m_sum_hi = m_shadow_hi;
        m_sum_lo = m_shadow_lo;
        m_shadow_hi = 0.0;
        m_shadow_lo = 0.0;
        m_pos = 0;
    } else {
        two_sum_acc(m_sum_hi, m_sum_lo, xf);
        two_sum_acc(m_sum_hi, m_sum_lo, -old);
    }
    return as<T>(m_sum_hi + m_sum_lo);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error MovingSum<T>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_win_len == 0 || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = in.size();
    for (usize i = 0; i < n; ++i) {
        out[i] = process_sample(in[i]);
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void MovingSum<T>::reset() noexcept {
    for (usize i = 0; i < m_buf.size(); ++i) {
        m_buf[i] = as<T>(0);
    }
    m_pos = 0;
    m_sum_hi = 0.0;
    m_sum_lo = 0.0;
    m_shadow_hi = 0.0;
    m_shadow_lo = 0.0;
}

template class MovingSum<f32>;
template class MovingSum<f64>;

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<MovingRms<T>> MovingRms<T>::create(usize window_len, Allocator* alloc) {
    if (window_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    MovingRms<T> out;
    out.m_buf = Array<T>(window_len, as<T>(0), alloc);
    out.m_win_len = window_len;
    out.m_pos = 0;
    out.m_sum_sq_hi = 0.0;
    out.m_sum_sq_lo = 0.0;
    out.m_shadow_sq_hi = 0.0;
    out.m_shadow_sq_lo = 0.0;
    out.m_inv_win = 1.0 / as<f64>(window_len);
    return out;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T MovingRms<T>::value() const noexcept {
    const f64 tot = m_sum_sq_hi + m_sum_sq_lo;
    const f64 ms = (tot > 0.0) ? (tot * m_inv_win) : 0.0;
    return as<T>(keel::sqrt(ms));
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T MovingRms<T>::process_sample(T x) noexcept {
    if (m_win_len == 0) return as<T>(0);
    const f64 xf = as<f64>(x);
    const f64 x2 = xf * xf;
    const f64 old = as<f64>(m_buf[m_pos]);
    const f64 old2 = old * old;
    m_buf[m_pos] = x;
    two_sum_acc(m_shadow_sq_hi, m_shadow_sq_lo, x2);
    ++m_pos;
    if (m_pos == m_win_len) {
        m_sum_sq_hi = m_shadow_sq_hi;
        m_sum_sq_lo = m_shadow_sq_lo;
        m_shadow_sq_hi = 0.0;
        m_shadow_sq_lo = 0.0;
        m_pos = 0;
    } else {
        two_sum_acc(m_sum_sq_hi, m_sum_sq_lo, x2);
        two_sum_acc(m_sum_sq_hi, m_sum_sq_lo, -old2);
        if (m_sum_sq_hi + m_sum_sq_lo < 0.0) {
            m_sum_sq_hi = 0.0;
            m_sum_sq_lo = 0.0;
        }
    }
    const f64 tot = m_sum_sq_hi + m_sum_sq_lo;
    return as<T>((tot > 0.0) ? keel::sqrt(tot * m_inv_win) : 0.0);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error MovingRms<T>::process(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    if (m_win_len == 0 || out.size() < in.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = in.size();
    for (usize i = 0; i < n; ++i) {
        out[i] = process_sample(in[i]);
    }
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void MovingRms<T>::reset() noexcept {
    for (usize i = 0; i < m_buf.size(); ++i) {
        m_buf[i] = as<T>(0);
    }
    m_pos = 0;
    m_sum_sq_hi = 0.0;
    m_sum_sq_lo = 0.0;
    m_shadow_sq_hi = 0.0;
    m_shadow_sq_lo = 0.0;
}

template class MovingRms<f32>;
template class MovingRms<f64>;

// ============================================================================
// 6. Phasor<T> & SinCosOscillator<T>
// ============================================================================

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<Phasor<T>> Phasor<T>::create(T freq_hz, T fs_hz, T initial_phase,
                                    Allocator* alloc) noexcept {
    keel::unused(alloc);
    if (!keel::is_finite(initial_phase)) {
        return ErrorCode::InvalidArgument;
    }
    Phasor<T> out;
    KEEL_TRY(out.set_frequency(freq_hz, fs_hz));
    out.set_phase(initial_phase);
    return out;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error Phasor<T>::set_frequency(T freq_hz, T fs_hz) noexcept {
    if (!keel::is_finite(freq_hz) || !keel::is_finite(fs_hz) || !(fs_hz > as<T>(0))) {
        return ErrorCode::InvalidArgument;
    }
    f64 inc = as<f64>(freq_hz) / as<f64>(fs_hz);
    inc -= keel::floor(inc);
    m_inc = inc;
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void Phasor<T>::set_phase(T phase_01) noexcept {
    if (!keel::is_finite(phase_01)) return;
    f64 ph = as<f64>(phase_01);
    ph -= keel::floor(ph);
    m_phase = ph;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T Phasor<T>::next() noexcept {
    T val = as<T>(m_phase);
    if (val >= as<T>(1)) val = as<T>(0);
    m_phase += m_inc;
    m_phase -= keel::floor(m_phase);
    return val;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void Phasor<T>::process(MutArrayRef<T> out) noexcept {
    internal::phasor_fill_kernel(m_phase, m_inc, out.data(), out.size());
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void Phasor<T>::reset(T initial_phase) noexcept {
    set_phase(initial_phase);
}

template class Phasor<f32>;
template class Phasor<f64>;

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<SinCosOscillator<T>> SinCosOscillator<T>::create(T freq_hz, T fs_hz, T initial_phase_rad,
                                                        Allocator* alloc) noexcept {
    keel::unused(alloc);
    if (!keel::is_finite(initial_phase_rad)) {
        return ErrorCode::InvalidArgument;
    }
    SinCosOscillator<T> out;
    KEEL_TRY(out.set_frequency(freq_hz, fs_hz));
    out.set_phase(initial_phase_rad);
    return out;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error SinCosOscillator<T>::set_frequency(T freq_hz, T fs_hz) noexcept {
    if (!keel::is_finite(freq_hz) || !keel::is_finite(fs_hz) || !(fs_hz > as<T>(0))) {
        return ErrorCode::InvalidArgument;
    }
    const f64 ratio = as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 wrapped = ratio - keel::floor(ratio + 0.5);
    m_dphi = kTau * wrapped;
    m_step_re = keel::cos(m_dphi);
    m_step_im = keel::sin(m_dphi);
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SinCosOscillator<T>::set_phase(T phase_rad) noexcept {
    if (!keel::is_finite(phase_rad)) return;
    const f64 ph = as<f64>(phase_rad);
    m_re = keel::cos(ph);
    m_im = keel::sin(ph);
    m_renorm_counter = 0;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SinCosOscillator<T>::reset(T initial_phase_rad) noexcept {
    set_phase(initial_phase_rad);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
typename SinCosOscillator<T>::ComplexType SinCosOscillator<T>::next_cis() noexcept {
    const ComplexType out(as<T>(m_re), as<T>(m_im));
    const f64 nre = m_re * m_step_re - m_im * m_step_im;
    const f64 nim = m_re * m_step_im + m_im * m_step_re;
    m_re = nre;
    m_im = nim;
    ++m_renorm_counter;
    if ((m_renorm_counter & u32{255}) == 0u) {
        const f64 inv = 0.5 * (3.0 - (m_re * m_re + m_im * m_im));
        m_re *= inv;
        m_im *= inv;
    }
    return out;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T SinCosOscillator<T>::next_sin() noexcept {
    return next_cis().im;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
T SinCosOscillator<T>::next_cos() noexcept {
    return next_cis().re;
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SinCosOscillator<T>::process_sin(MutArrayRef<T> out) noexcept {
    internal::osc_quad_kernel(m_re, m_im, m_dphi, m_step_re, m_step_im, out.data(), nullptr,
                              out.size(), 0u);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SinCosOscillator<T>::process_cos(MutArrayRef<T> out) noexcept {
    internal::osc_quad_kernel(m_re, m_im, m_dphi, m_step_re, m_step_im, nullptr, out.data(),
                              out.size(), 1u);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Error SinCosOscillator<T>::process_sincos(MutArrayRef<T> sin_out,
                                          MutArrayRef<T> cos_out) noexcept {
    const usize n = sin_out.size();
    if (cos_out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    internal::osc_quad_kernel(m_re, m_im, m_dphi, m_step_re, m_step_im, sin_out.data(),
                              cos_out.data(), n, 2u);
    return Error::ok();
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
void SinCosOscillator<T>::process_cis(MutArrayRef<ComplexType> out) noexcept {
    internal::osc_quad_kernel(m_re, m_im, m_dphi, m_step_re, m_step_im,
                              reinterpret_cast<T*>(out.data()), nullptr, out.size(), 3u);
}

template class SinCosOscillator<f32>;
template class SinCosOscillator<f64>;

// ============================================================================
// 7. Nonlinear Waveshapers (Scalar & Highway SIMD Slice Wrappers)
// ============================================================================

f64 waveshape_soft_clip(f64 x) noexcept {
    if (keel::is_nan(x)) return x;
    if (keel::is_inf(x)) return (x < 0.0) ? -1.0 : 1.0;
    return x / (1.0 + keel::abs(x));
}

f32 waveshape_soft_clip(f32 x) noexcept {
    if (keel::is_nan(x)) return x;
    if (keel::is_inf(x)) return (x < 0.0f) ? -1.0f : 1.0f;
    return x / (1.0f + keel::abs(x));
}

f64 waveshape_tanh(f64 x, f64 drive) noexcept {
    return keel::tanh(drive * x);
}

f32 waveshape_tanh(f32 x, f32 drive) noexcept {
    return keel::tanh(drive * x);
}

f64 waveshape_atan(f64 x, f64 drive) noexcept {
    constexpr f64 kTwoOverPi = 2.0 / kPi;
    return kTwoOverPi * keel::atan(drive * x);
}

f32 waveshape_atan(f32 x, f32 drive) noexcept {
    constexpr f64 kTwoOverPi = 2.0 / kPi;
    return as<f32>(kTwoOverPi * keel::atan(as<f64>(drive) * as<f64>(x)));
}

Error waveshape_hard_clip(ArrayRef<f64> x, f64 limit, MutArrayRef<f64> out) noexcept {
    if (out.size() < x.size() || !keel::is_finite(limit) || limit < 0.0) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_hard_clip_kernel(x.data(), limit, out.data(), x.size());
    return Error::ok();
}

Error waveshape_hard_clip(ArrayRef<f32> x, f32 limit, MutArrayRef<f32> out) noexcept {
    if (out.size() < x.size() || !keel::is_finite(limit) || limit < 0.0f) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_hard_clip_kernel(x.data(), limit, out.data(), x.size());
    return Error::ok();
}

Error waveshape_soft_clip(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    if (out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_soft_clip_kernel(x.data(), out.data(), x.size());
    return Error::ok();
}

Error waveshape_soft_clip(ArrayRef<f32> x, MutArrayRef<f32> out) noexcept {
    if (out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_soft_clip_kernel(x.data(), out.data(), x.size());
    return Error::ok();
}

Error waveshape_tanh(ArrayRef<f64> x, f64 drive, MutArrayRef<f64> out) noexcept {
    if (out.size() < x.size() || !keel::is_finite(drive)) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_tanh_kernel(x.data(), drive, out.data(), x.size());
    return Error::ok();
}

Error waveshape_tanh(ArrayRef<f32> x, f32 drive, MutArrayRef<f32> out) noexcept {
    if (out.size() < x.size() || !keel::is_finite(drive)) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_tanh_kernel(x.data(), drive, out.data(), x.size());
    return Error::ok();
}

Error waveshape_atan(ArrayRef<f64> x, f64 drive, MutArrayRef<f64> out) noexcept {
    if (out.size() < x.size() || !keel::is_finite(drive)) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_atan_kernel(x.data(), drive, out.data(), x.size());
    return Error::ok();
}

Error waveshape_atan(ArrayRef<f32> x, f32 drive, MutArrayRef<f32> out) noexcept {
    if (out.size() < x.size() || !keel::is_finite(drive)) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_atan_kernel(x.data(), drive, out.data(), x.size());
    return Error::ok();
}

Error waveshape_cubic(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    if (out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_cubic_kernel(x.data(), out.data(), x.size());
    return Error::ok();
}

Error waveshape_cubic(ArrayRef<f32> x, MutArrayRef<f32> out) noexcept {
    if (out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    internal::waveshape_cubic_kernel(x.data(), out.data(), x.size());
    return Error::ok();
}

} // namespace stem::signal
