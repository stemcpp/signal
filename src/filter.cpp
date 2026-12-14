#include "stem/signal.h"
#include "signal_internal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::signal {

namespace {

template <typename T>
void copy_slice_elems(MutArrayRef<T> dst, ArrayRef<T> src) noexcept {
    const usize n = src.size();
    for (usize i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

template <typename T>
void reverse_slice_elems(MutArrayRef<T> data) noexcept {
    usize lo = 0;
    usize hi = data.size();
    while (lo + 1 < hi) {
        --hi;
        keel::swap(data[lo], data[hi]);
        ++lo;
    }
}

template <typename T>
constexpr T zero_val() noexcept {
    if constexpr (IsSame<T, c64>) {
        return c64(0.0, 0.0);
    } else if constexpr (IsSame<T, c32>) {
        return c32(0.0f, 0.0f);
    } else {
        return as<T>(0);
    }
}

template <typename T>
constexpr T one_val() noexcept {
    if constexpr (IsSame<T, c64>) {
        return c64(1.0, 0.0);
    } else if constexpr (IsSame<T, c32>) {
        return c32(1.0f, 0.0f);
    } else {
        return as<T>(1);
    }
}

template <typename T>
usize query_biquad_lanes() noexcept {
    if constexpr (IsSame<T, f64>) {
        return internal::biquad_simd_lanes_f64();
    } else {
        return internal::biquad_simd_lanes_f32();
    }
}

template <typename SampleT, typename TapT>
Error fir_filter_impl(ArrayRef<TapT> b, ArrayRef<SampleT> x, ArrayRef<SampleT> zi,
                      MutArrayRef<SampleT> y, MutArrayRef<SampleT> zf, Allocator* alloc) {
    const usize len = x.size();
    if (y.size() < len) {
        return ErrorCode::InvalidArgument;
    }
    const usize nb = b.size();
    if (nb == 0) {
        return ErrorCode::InvalidArgument;
    }
    const SampleT z0 = zero_val<SampleT>();

    const usize state_len = nb - 1;
    const usize zi_eff = keel::min(zi.size(), state_len);

    if (len == 0) {
        if (!zf.empty() && state_len > 0) {
            const usize zf_cnt = keel::min(zf.size(), state_len);
            for (usize k = 0; k < zf_cnt; ++k) {
                zf[k] = (k < zi_eff) ? zi[k] : z0;
            }
        }
        return Error::ok();
    }

    // Fast path for 1-tap FIR without state (overlap-safe in both directions)
    if (nb == 1 && zi_eff == 0) {
        const TapT b0 = b[0];
        if (y.data() > x.data() && y.data() < x.data() + len) {
            for (usize i = len; i > 0; --i) {
                y[i - 1] = x[i - 1] * b0;
            }
        } else {
            for (usize i = 0; i < len; ++i) {
                y[i] = x[i] * b0;
            }
        }
        return Error::ok();
    }

    const bool overlaps = (y.data() < x.data() + len) && (x.data() < y.data() + len);
    const bool zf_overlaps_y =
        !zf.empty() && (y.data() < zf.data() + zf.size()) && (zf.data() < y.data() + len);

    TapT b_rev_stack[64]{};
    const TapT* b_rev_ptr = nullptr;
    const SampleT* x_ptr = x.data();

    // Avoid touching thread-local scratch arena completely for short non-overlapping FIRs!
    if (!overlaps && !zf_overlaps_y && nb <= 64) {
        for (usize u = 0; u < nb; ++u) {
            b_rev_stack[u] = b[nb - 1 - u];
        }
        b_rev_ptr = b_rev_stack;

        const usize prefix = keel::min(len, state_len);
        for (usize n = 0; n < prefix; ++n) {
            const SampleT init_term = (n < zi_eff) ? zi[n] : z0;
            y[n] = internal::dot_kernel(b_rev_ptr + (state_len - n), x_ptr, n + 1) + init_term;
        }
        if (len > state_len) {
            internal::fir_steady_kernel(b_rev_ptr, nb, x_ptr, y.data() + state_len,
                                        len - state_len);
        }
        if (!zf.empty() && state_len > 0) {
            const usize zf_cnt = keel::min(zf.size(), state_len);
            for (usize k = 0; k < zf_cnt; ++k) {
                SampleT acc = (k + len < zi_eff) ? zi[k + len] : z0;
                const usize max_j = keel::min(len, state_len - k);
                for (usize j = 1; j <= max_j; ++j) {
                    acc += x_ptr[len - j] * b[k + j];
                }
                zf[k] = acc;
            }
        }
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<SampleT> x_copy(scratch.allocator());
    if (overlaps) {
        x_copy = Array<SampleT>::from(x, scratch.allocator());
        x_ptr = x_copy.data();
    }
    Array<SampleT> zi_copy(scratch.allocator());
    const SampleT* zi_ptr = zi.data();
    if (zi_eff > 0 && (y.data() < zi.data() + zi_eff) && (zi.data() < y.data() + len)) {
        zi_copy = Array<SampleT>::from(zi.slice(0, zi_eff), scratch.allocator());
        zi_ptr = zi_copy.data();
    }

    Array<TapT> b_rev_heap(scratch.allocator());
    if (nb <= 64) {
        for (usize u = 0; u < nb; ++u) {
            b_rev_stack[u] = b[nb - 1 - u];
        }
        b_rev_ptr = b_rev_stack;
    } else {
        b_rev_heap = Array<TapT>(nb, zero_val<TapT>(), scratch.allocator());
        for (usize u = 0; u < nb; ++u) {
            b_rev_heap[u] = b[nb - 1 - u];
        }
        b_rev_ptr = b_rev_heap.data();
    }

    const usize prefix = keel::min(len, state_len);
    for (usize n = 0; n < prefix; ++n) {
        const SampleT init_term = (n < zi_eff) ? zi_ptr[n] : z0;
        y[n] = internal::dot_kernel(b_rev_ptr + (state_len - n), x_ptr, n + 1) + init_term;
    }
    if (len > state_len) {
        internal::fir_steady_kernel(b_rev_ptr, nb, x_ptr, y.data() + state_len, len - state_len);
    }

    if (!zf.empty() && state_len > 0) {
        const usize zf_cnt = keel::min(zf.size(), state_len);
        for (usize k = 0; k < zf_cnt; ++k) {
            SampleT acc = (k + len < zi_eff) ? zi_ptr[k + len] : z0;
            const usize max_j = keel::min(len, state_len - k);
            for (usize j = 1; j <= max_j; ++j) {
                acc += x_ptr[len - j] * b[k + j];
            }
            zf[k] = acc;
        }
    }
    return Error::ok();
}

template <typename T>
Error filter_df2t_impl(ArrayRef<T> b, ArrayRef<T> a, ArrayRef<T> x, ArrayRef<T> zi,
                       MutArrayRef<T> y, MutArrayRef<T> zf, Allocator* alloc) {
    const usize len = x.size();
    if (y.size() < len) {
        return ErrorCode::InvalidArgument;
    }
    const usize nb = b.size();
    const usize na = a.size();
    if (na == 1 && a[0] == one_val<T>() && (nb >= 2 || (nb == 1 && zi.empty()))) {
        return fir_filter_impl<T, T>(b, x, zi, y, zf, alloc);
    }

    const usize nfilt = keel::max(nb, na);
    const T zero = zero_val<T>();
    if (nfilt == 0) {
        for (usize n = 0; n < len; ++n) {
            y[n] = zero;
        }
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> x_copy(scratch.allocator());
    const T* x_ptr = x.data();
    if ((y.data() < x.data() + len) && (x.data() < y.data() + len) && (y.data() != x.data())) {
        x_copy = Array<T>::from(x, scratch.allocator());
        x_ptr = x_copy.data();
    }

    Array<T> z(nfilt, zero, scratch.allocator());
    const usize zi_len = zi.size();
    for (usize i = 0; i < nfilt; ++i) {
        z[i] = (i < zi_len) ? zi[i] : zero;
    }
    for (usize n = 0; n < len; ++n) {
        const T xn = x_ptr[n];
        const T yn = (nb > 0 ? b[0] : zero) * xn + z[0];
        y[n] = yn;
        for (usize i = 1; i < nfilt; ++i) {
            z[i - 1] = (i < nb ? b[i] : zero) * xn - (i < na ? a[i] : zero) * yn +
                       (i < nfilt - 1 ? z[i] : zero);
        }
    }
    if (!zf.empty() && nfilt > 1) {
        const usize count = keel::min(zf.size(), nfilt - 1);
        for (usize i = 0; i < count; ++i) {
            zf[i] = z[i];
        }
    }
    return Error::ok();
}

template <typename T>
Error apply_sos_cascade_tiled(const T* sos_ptr, usize num_sections, T overall_gain, ArrayRef<T> x,
                              ArrayRef<T> zi, MutArrayRef<T> y, MutArrayRef<T> zf,
                              Allocator* alloc) {
    const usize n = x.size();
    if (y.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (!zi.empty() && zi.size() / 2 < num_sections) {
        return ErrorCode::InvalidArgument;
    }
    if (!zf.empty() && zf.size() / 2 < num_sections) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        if (!zf.empty()) {
            for (usize i = 0; i < 2 * num_sections; ++i) {
                zf[i] = (!zi.empty()) ? zi[i] : as<T>(0);
            }
        }
        return Error::ok();
    }
    if (num_sections == 0) {
        if (overall_gain == as<T>(1)) {
            if (y.data() != x.data()) {
                copy_slice_elems(y.slice(0, n), x);
            }
        } else {
            for (usize i = 0; i < n; ++i) {
                y[i] = x[i] * overall_gain;
            }
        }
        return Error::ok();
    }

    for (usize s = 0; s < num_sections; ++s) {
        if (sos_ptr[3 * num_sections + s] == as<T>(0)) {
            return ErrorCode::InvalidArgument;
        }
    }

    const usize lanes = query_biquad_lanes<T>();
    constexpr usize kStackSecMax = 16;
    internal::BiquadBlockSection<T> stack_secs[kStackSecMax]{};
    T stack_s1[kStackSecMax]{};
    T stack_s2[kStackSecMax]{};

    const bool partial_overlap =
        (y.data() != x.data()) && (y.data() < x.data() + n) && (x.data() < y.data() + n);

    ArenaTemp scratch;
    internal::BiquadBlockSection<T>* secs = stack_secs;
    T* s1_arr = stack_s1;
    T* s2_arr = stack_s2;
    const T* x_ptr = x.data();
    Array<T> x_copy;

    if (num_sections > kStackSecMax || partial_overlap) {
        scratch = keel::get_scratch(alloc);
        if (num_sections > kStackSecMax) {
            secs = scratch.alloc_array<internal::BiquadBlockSection<T>>(num_sections);
            s1_arr = scratch.alloc_array<T>(num_sections);
            s2_arr = scratch.alloc_array<T>(num_sections);
        }
        if (partial_overlap) {
            x_copy = Array<T>::from(x, scratch.allocator());
            x_ptr = x_copy.data();
        }
    }

    const bool has_zi = !zi.empty();
    const f64 g64 = as<f64>(overall_gain);
    const bool unit_gain = (g64 == 1.0);
    const bool zero_gain = (g64 == 0.0);
    const f64 g_sec =
        unit_gain ? 1.0 : (zero_gain ? 0.0 : keel::pow(keel::abs(g64), 1.0 / as<f64>(num_sections)));
    const f64 g_sign = (g64 < 0.0) ? -1.0 : 1.0;

    for (usize s = 0; s < num_sections; ++s) {
        const f64 inv_a0 = 1.0 / as<f64>(sos_ptr[3 * num_sections + s]);
        const f64 sc = unit_gain ? 1.0
                                 : (zero_gain ? ((s == 0) ? 0.0 : 1.0)
                                              : ((s == 0) ? (g_sign * g_sec) : g_sec));
        const T b0 = as<T>(as<f64>(sos_ptr[0 * num_sections + s]) * inv_a0 * sc);
        const T b1 = as<T>(as<f64>(sos_ptr[1 * num_sections + s]) * inv_a0 * sc);
        const T b2 = as<T>(as<f64>(sos_ptr[2 * num_sections + s]) * inv_a0 * sc);
        const T a1 = as<T>(as<f64>(sos_ptr[4 * num_sections + s]) * inv_a0);
        const T a2 = as<T>(as<f64>(sos_ptr[5 * num_sections + s]) * inv_a0);
        internal::init_biquad_block_section(secs[s], b0, b1, b2, a1, a2, lanes);
        s1_arr[s] = has_zi ? zi[2 * s + 0] : as<T>(0);
        s2_arr[s] = has_zi ? zi[2 * s + 1] : as<T>(0);
    }

    // L1-resident tiling: 1024 samples (4 KB f32 / 8 KB f64) stay hot in L1D across all sections!
    constexpr usize kTileSamples = 1024;
    alignas(64) T tile_buf[kTileSamples]{};
    T* y_ptr = y.data();

    if (num_sections == 1) {
        internal::biquad_section_run(secs[0], x_ptr, y_ptr, n, s1_arr[0], s2_arr[0], as<T>(1));
    } else {
        for (usize pos = 0; pos < n; pos += kTileSamples) {
            const usize tile_n = keel::min(kTileSamples, n - pos);
            internal::biquad_section_run(secs[0], x_ptr + pos, tile_buf, tile_n, s1_arr[0],
                                         s2_arr[0], as<T>(1));
            for (usize s = 1; s + 1 < num_sections; ++s) {
                internal::biquad_section_run(secs[s], tile_buf, tile_buf, tile_n, s1_arr[s],
                                             s2_arr[s], as<T>(1));
            }
            const usize last = num_sections - 1;
            internal::biquad_section_run(secs[last], tile_buf, y_ptr + pos, tile_n, s1_arr[last],
                                         s2_arr[last], as<T>(1));
        }
    }

    if (!zf.empty()) {
        for (usize s = 0; s < num_sections; ++s) {
            zf[2 * s + 0] = s1_arr[s];
            zf[2 * s + 1] = s2_arr[s];
        }
    }
    return Error::ok();
}

template <typename T>
Error sosfiltfilt_impl(MatRef<T> sos, ArrayRef<T> x, MutArrayRef<T> y, Allocator* alloc) {
    const usize n = x.size();
    if (y.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }
    if (sos.empty()) {
        if (y.data() != x.data()) {
            copy_slice_elems(y.slice(0, n), x);
        }
        return Error::ok();
    }
    if (sos.cols() != 6) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_sections = sos.rows();
    const T* sos_ptr = sos.data();

    ArenaTemp local = keel::get_scratch(alloc);
    Array<T> zi_vec(2 * num_sections, local.allocator());
    Array<T> dc_gain(num_sections, local.allocator());

    for (usize s = 0; s < num_sections; ++s) {
        const T a0 = sos_ptr[3 * num_sections + s];
        if (a0 == as<T>(0)) {
            return ErrorCode::InvalidArgument;
        }
        const f64 inv_a0 = 1.0 / as<f64>(a0);
        const f64 b0 = as<f64>(sos_ptr[0 * num_sections + s]) * inv_a0;
        const f64 b1 = as<f64>(sos_ptr[1 * num_sections + s]) * inv_a0;
        const f64 b2 = as<f64>(sos_ptr[2 * num_sections + s]) * inv_a0;
        const f64 a1 = as<f64>(sos_ptr[4 * num_sections + s]) * inv_a0;
        const f64 a2 = as<f64>(sos_ptr[5 * num_sections + s]) * inv_a0;

        const BiquadState z = biquad_zi(b0, b1, b2, a1, a2);
        zi_vec[2 * s + 0] = as<T>(z.s1);
        zi_vec[2 * s + 1] = as<T>(z.s2);

        const f64 num = b0 + b1 + b2;
        const f64 den = 1.0 + a1 + a2;
        dc_gain[s] = as<T>((keel::abs(den) > 1e-300) ? (num / den) : 1.0);
    }

    usize edge = 6 * num_sections;
    if (edge >= n) {
        edge = n - 1;
    }
    const usize ext_len = n + 2 * edge;

    Array<T> ext(ext_len, local.allocator());
    for (usize i = 0; i < edge; ++i) {
        ext[i] = as<T>(2) * x[0] - x[edge - i];
    }
    copy_slice_elems(MutArrayRef<T>(ext).slice(edge, n), x);
    for (usize i = 0; i < edge; ++i) {
        ext[edge + n + i] = as<T>(2) * x[n - 1] - x[n - 2 - i];
    }

    Array<T> fwd(ext_len, local.allocator());
    Array<T> bwd(ext_len, local.allocator());
    Array<T> zi_scaled(2 * num_sections, local.allocator());

    auto scale_zi = [&](T cascade_input) noexcept {
        T scale = cascade_input;
        for (usize s = 0; s < num_sections; ++s) {
            zi_scaled[2 * s + 0] = zi_vec[2 * s + 0] * scale;
            zi_scaled[2 * s + 1] = zi_vec[2 * s + 1] * scale;
            scale *= dc_gain[s];
        }
    };

    scale_zi(ext[0]);
    KEEL_TRY(apply_sos_cascade_tiled<T>(sos_ptr, num_sections, as<T>(1), ext.as_ref(),
                                        zi_scaled.as_ref(), fwd.as_mut_ref(), {},
                                        local.allocator()));

    reverse_slice_elems(fwd.as_mut_ref());
    scale_zi(fwd[0]);
    KEEL_TRY(apply_sos_cascade_tiled<T>(sos_ptr, num_sections, as<T>(1), fwd.as_ref(),
                                        zi_scaled.as_ref(), bwd.as_mut_ref(), {},
                                        local.allocator()));

    reverse_slice_elems(bwd.as_mut_ref());
    copy_slice_elems(y.slice(0, n), ArrayRef<T>(bwd).slice(edge, n));
    return Error::ok();
}

} // namespace

// --- FIR Filter Overloads ---

Error fir_filter(ArrayRef<f64> b, ArrayRef<f64> x, MutArrayRef<f64> y, Allocator* alloc) {
    return fir_filter_impl<f64, f64>(b, x, {}, y, {}, alloc);
}
Error fir_filter(ArrayRef<f64> b, ArrayRef<f64> x, ArrayRef<f64> zi, MutArrayRef<f64> y,
                 MutArrayRef<f64> zf, Allocator* alloc) {
    return fir_filter_impl<f64, f64>(b, x, zi, y, zf, alloc);
}

Error fir_filter(ArrayRef<f32> b, ArrayRef<f32> x, MutArrayRef<f32> y, Allocator* alloc) {
    return fir_filter_impl<f32, f32>(b, x, {}, y, {}, alloc);
}
Error fir_filter(ArrayRef<f32> b, ArrayRef<f32> x, ArrayRef<f32> zi, MutArrayRef<f32> y,
                 MutArrayRef<f32> zf, Allocator* alloc) {
    return fir_filter_impl<f32, f32>(b, x, zi, y, zf, alloc);
}

Error fir_filter(ArrayRef<c64> b, ArrayRef<c64> x, MutArrayRef<c64> y, Allocator* alloc) {
    return fir_filter_impl<c64, c64>(b, x, {}, y, {}, alloc);
}
Error fir_filter(ArrayRef<c64> b, ArrayRef<c64> x, ArrayRef<c64> zi, MutArrayRef<c64> y,
                 MutArrayRef<c64> zf, Allocator* alloc) {
    return fir_filter_impl<c64, c64>(b, x, zi, y, zf, alloc);
}

Error fir_filter(ArrayRef<c32> b, ArrayRef<c32> x, MutArrayRef<c32> y, Allocator* alloc) {
    return fir_filter_impl<c32, c32>(b, x, {}, y, {}, alloc);
}
Error fir_filter(ArrayRef<c32> b, ArrayRef<c32> x, ArrayRef<c32> zi, MutArrayRef<c32> y,
                 MutArrayRef<c32> zf, Allocator* alloc) {
    return fir_filter_impl<c32, c32>(b, x, zi, y, zf, alloc);
}

Error fir_filter(ArrayRef<f64> b, ArrayRef<c64> x, MutArrayRef<c64> y, Allocator* alloc) {
    return fir_filter_impl<c64, f64>(b, x, {}, y, {}, alloc);
}
Error fir_filter(ArrayRef<f64> b, ArrayRef<c64> x, ArrayRef<c64> zi, MutArrayRef<c64> y,
                 MutArrayRef<c64> zf, Allocator* alloc) {
    return fir_filter_impl<c64, f64>(b, x, zi, y, zf, alloc);
}

Error fir_filter(ArrayRef<f32> b, ArrayRef<c32> x, MutArrayRef<c32> y, Allocator* alloc) {
    return fir_filter_impl<c32, f32>(b, x, {}, y, {}, alloc);
}
Error fir_filter(ArrayRef<f32> b, ArrayRef<c32> x, ArrayRef<c32> zi, MutArrayRef<c32> y,
                 MutArrayRef<c32> zf, Allocator* alloc) {
    return fir_filter_impl<c32, f32>(b, x, zi, y, zf, alloc);
}

// --- Direct-Form-II-Transposed IIR / FIR Dispatch ---

Error filter_df2t(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x, MutArrayRef<f64> y,
                  Allocator* alloc) {
    return filter_df2t_impl<f64>(b, a, x, {}, y, {}, alloc);
}
Error filter_df2t(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x, ArrayRef<f64> zi,
                  MutArrayRef<f64> y, MutArrayRef<f64> zf, Allocator* alloc) {
    return filter_df2t_impl<f64>(b, a, x, zi, y, zf, alloc);
}

Error filter_df2t(ArrayRef<f32> b, ArrayRef<f32> a, ArrayRef<f32> x, MutArrayRef<f32> y,
                  Allocator* alloc) {
    return filter_df2t_impl<f32>(b, a, x, {}, y, {}, alloc);
}
Error filter_df2t(ArrayRef<f32> b, ArrayRef<f32> a, ArrayRef<f32> x, ArrayRef<f32> zi,
                  MutArrayRef<f32> y, MutArrayRef<f32> zf, Allocator* alloc) {
    return filter_df2t_impl<f32>(b, a, x, zi, y, zf, alloc);
}

Error filter_df2t(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x, MutArrayRef<c64> y,
                  Allocator* alloc) {
    return filter_df2t_impl<c64>(b, a, x, {}, y, {}, alloc);
}
Error filter_df2t(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x, ArrayRef<c64> zi,
                  MutArrayRef<c64> y, MutArrayRef<c64> zf, Allocator* alloc) {
    return filter_df2t_impl<c64>(b, a, x, zi, y, zf, alloc);
}

Error filter_df2t(ArrayRef<c32> b, ArrayRef<c32> a, ArrayRef<c32> x, MutArrayRef<c32> y,
                  Allocator* alloc) {
    return filter_df2t_impl<c32>(b, a, x, {}, y, {}, alloc);
}
Error filter_df2t(ArrayRef<c32> b, ArrayRef<c32> a, ArrayRef<c32> x, ArrayRef<c32> zi,
                  MutArrayRef<c32> y, MutArrayRef<c32> zf, Allocator* alloc) {
    return filter_df2t_impl<c32>(b, a, x, zi, y, zf, alloc);
}

// --- Single Biquad Section ---

Error biquad_df2t(f64 b0, f64 b1, f64 b2, f64 a1, f64 a2, ArrayRef<f64> x,
                  MutArrayRef<f64> y) noexcept {
    KEEL_TRY_ASSIGN(const BiquadState st,
                    biquad_df2t_state(b0, b1, b2, a1, a2, x, BiquadState{0.0, 0.0}, y));
    keel::unused(st);
    return Error::ok();
}

Error biquad_df2t(f32 b0, f32 b1, f32 b2, f32 a1, f32 a2, ArrayRef<f32> x,
                  MutArrayRef<f32> y) noexcept {
    KEEL_TRY_ASSIGN(const BiquadStateF32 st,
                    biquad_df2t_state(b0, b1, b2, a1, a2, x, BiquadStateF32{0.0f, 0.0f}, y));
    keel::unused(st);
    return Error::ok();
}

Result<BiquadState> biquad_df2t_state(f64 b0, f64 b1, f64 b2, f64 a1, f64 a2, ArrayRef<f64> x,
                                      BiquadState init_state, MutArrayRef<f64> y) noexcept {
    const usize n = x.size();
    if (y.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    f64 s1 = init_state.s1;
    f64 s2 = init_state.s2;
    if (n < 16) {
        for (usize i = 0; i < n; ++i) {
            const f64 xi = x[i];
            const f64 yi = b0 * xi + s1;
            s1 = b1 * xi - a1 * yi + s2;
            s2 = b2 * xi - a2 * yi;
            y[i] = yi;
        }
        return BiquadState{s1, s2};
    }
    internal::BiquadBlockSection<f64> sec;
    internal::init_biquad_block_section(sec, b0, b1, b2, a1, a2, internal::biquad_simd_lanes_f64());
    internal::biquad_section_run(sec, x.data(), y.data(), n, s1, s2, 1.0);
    return BiquadState{s1, s2};
}

Result<BiquadStateF32> biquad_df2t_state(f32 b0, f32 b1, f32 b2, f32 a1, f32 a2, ArrayRef<f32> x,
                                         BiquadStateF32 init_state, MutArrayRef<f32> y) noexcept {
    const usize n = x.size();
    if (y.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    f32 s1 = init_state.s1;
    f32 s2 = init_state.s2;
    if (n < 16) {
        for (usize i = 0; i < n; ++i) {
            const f32 xi = x[i];
            const f32 yi = b0 * xi + s1;
            s1 = b1 * xi - a1 * yi + s2;
            s2 = b2 * xi - a2 * yi;
            y[i] = yi;
        }
        return BiquadStateF32{s1, s2};
    }
    internal::BiquadBlockSection<f32> sec;
    internal::init_biquad_block_section(sec, b0, b1, b2, a1, a2, internal::biquad_simd_lanes_f32());
    internal::biquad_section_run(sec, x.data(), y.data(), n, s1, s2, 1.0f);
    return BiquadStateF32{s1, s2};
}

BiquadState biquad_zi(f64 b0, f64 b1, f64 b2, f64 a1, f64 a2) noexcept {
    const f64 denom = 1.0 + a1 + a2;
    if (keel::abs(denom) < 1e-300) {
        return BiquadState{0.0, 0.0};
    }
    const f64 s1 = (b1 + b2 - b0 * (a1 + a2)) / denom;
    const f64 s2 = (b2 + a1 * b2 - a2 * b0 - a2 * b1) / denom;
    return BiquadState{s1, s2};
}

BiquadStateF32 biquad_zi(f32 b0, f32 b1, f32 b2, f32 a1, f32 a2) noexcept {
    const BiquadState st =
        biquad_zi(as<f64>(b0), as<f64>(b1), as<f64>(b2), as<f64>(a1), as<f64>(a2));
    return BiquadStateF32{as<f32>(st.s1), as<f32>(st.s2)};
}

// --- L1-Tiled SOS Cascade & Zero-Phase SOS ---

Error sosfilt(MatRef<f64> sos, ArrayRef<f64> x, MutArrayRef<f64> y, Allocator* alloc) {
    return sosfilt(sos, x, {}, y, {}, alloc);
}

Error sosfilt(MatRef<f64> sos, ArrayRef<f64> x, ArrayRef<f64> zi, MutArrayRef<f64> y,
              MutArrayRef<f64> zf, Allocator* alloc) {
    if (!sos.empty() && sos.cols() != 6) {
        return ErrorCode::InvalidArgument;
    }
    return apply_sos_cascade_tiled<f64>(sos.data(), sos.rows(), 1.0, x, zi, y, zf, alloc);
}

Error sosfilt(MatRef<f32> sos, ArrayRef<f32> x, MutArrayRef<f32> y, Allocator* alloc) {
    return sosfilt(sos, x, {}, y, {}, alloc);
}

Error sosfilt(MatRef<f32> sos, ArrayRef<f32> x, ArrayRef<f32> zi, MutArrayRef<f32> y,
              MutArrayRef<f32> zf, Allocator* alloc) {
    if (!sos.empty() && sos.cols() != 6) {
        return ErrorCode::InvalidArgument;
    }
    return apply_sos_cascade_tiled<f32>(sos.data(), sos.rows(), 1.0f, x, zi, y, zf, alloc);
}

Error sosfilt(const SosResult& sos, ArrayRef<f64> x, MutArrayRef<f64> y, Allocator* alloc) {
    return sosfilt(sos, x, {}, y, {}, alloc);
}

Error sosfilt(const SosResult& sos, ArrayRef<f64> x, ArrayRef<f64> zi, MutArrayRef<f64> y,
              MutArrayRef<f64> zf, Allocator* alloc) {
    if (!sos.sos.empty() && sos.sos.size() != sos.num_sections * 6) {
        return ErrorCode::InvalidArgument;
    }
    return apply_sos_cascade_tiled<f64>(sos.sos.data(), sos.num_sections, sos.gain, x, zi, y, zf,
                                        alloc);
}

Error sosfilt(const SosResultF32& sos, ArrayRef<f32> x, MutArrayRef<f32> y, Allocator* alloc) {
    return sosfilt(sos, x, {}, y, {}, alloc);
}

Error sosfilt(const SosResultF32& sos, ArrayRef<f32> x, ArrayRef<f32> zi, MutArrayRef<f32> y,
              MutArrayRef<f32> zf, Allocator* alloc) {
    if (!sos.sos.empty() && sos.sos.size() != sos.num_sections * 6) {
        return ErrorCode::InvalidArgument;
    }
    return apply_sos_cascade_tiled<f32>(sos.sos.data(), sos.num_sections, sos.gain, x, zi, y, zf,
                                        alloc);
}

Error sosfiltfilt(MatRef<f64> sos, ArrayRef<f64> x, MutArrayRef<f64> y, Allocator* alloc) {
    return sosfiltfilt_impl<f64>(sos, x, y, alloc);
}

Error sosfiltfilt(MatRef<f32> sos, ArrayRef<f32> x, MutArrayRef<f32> y, Allocator* alloc) {
    return sosfiltfilt_impl<f32>(sos, x, y, alloc);
}

Error sosfiltfilt(const SosResult& sos, ArrayRef<f64> x, MutArrayRef<f64> y, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const SosResult emb, sos.with_embedded_gain(scratch.allocator()));
    if (emb.num_sections == 0) {
        if (y.size() < x.size()) return ErrorCode::InvalidArgument;
        const f64 g2 = emb.gain * emb.gain;
        for (usize i = 0; i < x.size(); ++i) y[i] = x[i] * g2;
        return Error::ok();
    }
    return sosfiltfilt_impl<f64>(emb.view(), x, y, scratch.allocator());
}

Error sosfiltfilt(const SosResultF32& sos, ArrayRef<f32> x, MutArrayRef<f32> y, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const SosResultF32 emb, sos.with_embedded_gain(scratch.allocator()));
    if (emb.num_sections == 0) {
        if (y.size() < x.size()) return ErrorCode::InvalidArgument;
        const f32 g2 = emb.gain * emb.gain;
        for (usize i = 0; i < x.size(); ++i) y[i] = x[i] * g2;
        return Error::ok();
    }
    return sosfiltfilt_impl<f32>(emb.view(), x, y, scratch.allocator());
}

Error filtfilt(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x, MutArrayRef<f64> y,
               Allocator* alloc) {
    const usize nb = b.size();
    const usize na = a.size();
    const usize nx = x.size();
    if (y.size() < nx || na == 0 || a[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    if (nx == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 a0 = a[0];
    Array<f64> bn(nb, scratch.allocator());
    Array<f64> an(na, scratch.allocator());
    for (usize i = 0; i < nb; ++i) bn[i] = b[i] / a0;
    for (usize i = 0; i < na; ++i) an[i] = a[i] / a0;

    const usize nfilt = keel::max(nb, na);
    const usize state_len = (nfilt > 0) ? (nfilt - 1) : 0;

    Array<f64> zi(state_len, 0.0, scratch.allocator());
    if (state_len > 0) {
        Array<f64> rhs(state_len, 0.0, scratch.allocator());
        f64 sum_rhs = 0.0;
        f64 sum_a = 1.0;
        const f64 b0 = (nb > 0) ? bn[0] : 0.0;
        for (usize k = 0; k < state_len; ++k) {
            const f64 bk1 = (k + 1 < nb) ? bn[k + 1] : 0.0;
            const f64 ak1 = (k + 1 < na) ? an[k + 1] : 0.0;
            rhs[k] = bk1 - b0 * ak1;
            sum_rhs += rhs[k];
            sum_a += ak1;
        }
        if (keel::abs(sum_a) > 1e-14) {
            zi[0] = sum_rhs / sum_a;
            for (usize k = 0; k + 1 < state_len; ++k) {
                const f64 ak1 = (k + 1 < na) ? an[k + 1] : 0.0;
                zi[k + 1] = zi[k] + ak1 * zi[0] - rhs[k];
            }
        }
    }

    usize n_edge = 3 * state_len;
    if (n_edge >= nx) {
        n_edge = nx - 1;
    }
    const usize ext_len = nx + 2 * n_edge;
    Array<f64> ext(ext_len, scratch.allocator());
    for (usize i = 0; i < n_edge; ++i) {
        ext[i] = 2.0 * x[0] - x[n_edge - i];
    }
    for (usize i = 0; i < nx; ++i) {
        ext[n_edge + i] = x[i];
    }
    for (usize i = 0; i < n_edge; ++i) {
        ext[n_edge + nx + i] = 2.0 * x[nx - 1] - x[nx - 2 - i];
    }

    Array<f64> zi_scaled(state_len, 0.0, scratch.allocator());
    for (usize k = 0; k < state_len; ++k) {
        zi_scaled[k] = zi[k] * ext[0];
    }
    Array<f64> fwd(ext_len, scratch.allocator());
    KEEL_TRY(filter_df2t(bn.as_ref(), an.as_ref(), ext.as_ref(), zi_scaled.as_ref(),
                         fwd.as_mut_ref(), {}, scratch.allocator()));

    reverse_slice_elems(fwd.as_mut_ref());
    for (usize k = 0; k < state_len; ++k) {
        zi_scaled[k] = zi[k] * fwd[0];
    }
    Array<f64> bwd(ext_len, scratch.allocator());
    KEEL_TRY(filter_df2t(bn.as_ref(), an.as_ref(), fwd.as_ref(), zi_scaled.as_ref(),
                         bwd.as_mut_ref(), {}, scratch.allocator()));

    reverse_slice_elems(bwd.as_mut_ref());
    copy_slice_elems(y.slice(0, nx), ArrayRef<f64>(bwd).slice(n_edge, nx));
    return Error::ok();
}

Error filtfilt_cols(ArrayRef<f64> b, ArrayRef<f64> a, MatRef<f64> x, MutMatRef<f64> y,
                    bool strict_len, Allocator* alloc) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (y.rows() != rows || y.cols() != cols || a.empty() || a[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    if (rows == 0 || cols == 0) {
        return Error::ok();
    }
    const usize nfilt = keel::max(b.size(), a.size());
    const usize state_len = (nfilt > 0) ? (nfilt - 1) : 0;
    const usize nfact = keel::max<usize>(1u, 3u * state_len);
    if (strict_len && rows <= nfact) {
        return ErrorCode::InvalidArgument;
    }
    const f64* src = x.data();
    f64* dst = y.data();
    for (usize c = 0; c < cols; ++c) {
        KEEL_TRY(filtfilt(b, a, ArrayRef<f64>(src + c * rows, rows),
                          MutArrayRef<f64>(dst + c * rows, rows), alloc));
    }
    return Error::ok();
}

Error filtfilt_sos_cols(MatRef<f64> sos, ArrayRef<f64> g, MatRef<f64> x, MutMatRef<f64> y,
                        Allocator* alloc) {
    const usize l_sec = sos.rows();
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (l_sec == 0 || sos.cols() != 6 || y.rows() != rows || y.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    if (!g.empty() && g.size() != 1u && g.size() != l_sec && g.size() != l_sec + 1u) {
        return ErrorCode::InvalidArgument;
    }
    for (usize s = 0; s < l_sec; ++s) {
        if (sos.at(s, 3u) == 0.0) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (rows == 0 || cols == 0) {
        return Error::ok();
    }
    const usize ord = filtord_sos(sos);
    const usize n_edge = keel::max<usize>(1u, 3u * ord);
    if (rows <= n_edge) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> b_sec(l_sec * 3u, 0.0, salloc);
    Array<f64> a_sec(l_sec * 3u, 0.0, salloc);
    Array<f64> zi_sec(l_sec * 2u, 0.0, salloc);
    for (usize s = 0; s < l_sec; ++s) {
        const f64 a0 = sos.at(s, 3u);
        f64 g_s = 1.0;
        if (g.size() == 1u) {
            g_s = (s == 0u) ? g[0] : 1.0;
        } else if (g.size() == l_sec) {
            g_s = g[s];
        } else if (g.size() == l_sec + 1u) {
            g_s = (s + 1u == l_sec) ? (g[s] * g[l_sec]) : g[s];
        }
        const f64 b0 = (sos.at(s, 0u) / a0) * g_s;
        const f64 b1 = (sos.at(s, 1u) / a0) * g_s;
        const f64 b2 = (sos.at(s, 2u) / a0) * g_s;
        const f64 a1 = sos.at(s, 4u) / a0;
        const f64 a2 = sos.at(s, 5u) / a0;
        b_sec[s * 3u + 0u] = b0;
        b_sec[s * 3u + 1u] = b1;
        b_sec[s * 3u + 2u] = b2;
        a_sec[s * 3u + 0u] = 1.0;
        a_sec[s * 3u + 1u] = a1;
        a_sec[s * 3u + 2u] = a2;

        const f64 r0 = b1 - b0 * a1;
        const f64 r1 = b2 - b0 * a2;
        const f64 sum_a = 1.0 + a1 + a2;
        if (keel::abs(sum_a) > 1e-14) {
            const f64 z0 = (r0 + r1) / sum_a;
            const f64 z1 = r1 - a2 * z0;
            zi_sec[s * 2u + 0u] = z0;
            zi_sec[s * 2u + 1u] = z1;
        }
    }

    const usize ext_len = rows + 2u * n_edge;
    Array<f64> cur(rows, 0.0, salloc);
    Array<f64> ext(ext_len, 0.0, salloc);
    Array<f64> fwd(ext_len, 0.0, salloc);
    Array<f64> bwd(ext_len, 0.0, salloc);
    const f64* src = x.data();
    f64* dst = y.data();

    for (usize c = 0; c < cols; ++c) {
        copy_slice_elems(cur.as_mut_ref(), ArrayRef<f64>(src + c * rows, rows));
        for (usize s = 0; s < l_sec; ++s) {
            const ArrayRef<f64> bs(b_sec.data() + s * 3u, 3u);
            const ArrayRef<f64> as_r(a_sec.data() + s * 3u, 3u);
            const f64 z0 = zi_sec[s * 2u + 0u];
            const f64 z1 = zi_sec[s * 2u + 1u];

            for (usize i = 0; i < n_edge; ++i) {
                ext[i] = 2.0 * cur[0] - cur[n_edge - i];
            }
            for (usize i = 0; i < rows; ++i) {
                ext[n_edge + i] = cur[i];
            }
            for (usize i = 0; i < n_edge; ++i) {
                ext[n_edge + rows + i] = 2.0 * cur[rows - 1u] - cur[rows - 2u - i];
            }
            const f64 zi_f[2] = {z0 * ext[0], z1 * ext[0]};
            KEEL_TRY(filter_df2t(bs, as_r, ext.as_ref(), ArrayRef<f64>(zi_f, 2u),
                                 fwd.as_mut_ref(), {}, salloc));
            reverse_slice_elems(fwd.as_mut_ref());
            const f64 zi_b[2] = {z0 * fwd[0], z1 * fwd[0]};
            KEEL_TRY(filter_df2t(bs, as_r, fwd.as_ref(), ArrayRef<f64>(zi_b, 2u),
                                 bwd.as_mut_ref(), {}, salloc));
            reverse_slice_elems(bwd.as_mut_ref());
            copy_slice_elems(cur.as_mut_ref(), ArrayRef<f64>(bwd).slice(n_edge, rows));
        }
        copy_slice_elems(MutArrayRef<f64>(dst + c * rows, rows), cur.as_ref());
    }
    return Error::ok();
}

namespace {

inline c64 eval_freqz_real_at(ArrayRef<f64> b, ArrayRef<f64> a, f64 w) noexcept {
    const c64 ejw(keel::cos(w), -keel::sin(w));
    c64 num(0.0, 0.0);
    c64 den(0.0, 0.0);
    c64 ejwk(1.0, 0.0);
    for (usize i = 0; i < b.size(); ++i) {
        num += c64(b[i], 0.0) * ejwk;
        ejwk *= ejw;
    }
    ejwk = c64(1.0, 0.0);
    for (usize i = 0; i < a.size(); ++i) {
        den += c64(a[i], 0.0) * ejwk;
        ejwk *= ejw;
    }
    return num / den;
}

inline c64 eval_freqz_c64_at(ArrayRef<c64> b, ArrayRef<c64> a, f64 w) noexcept {
    const c64 ejw(keel::cos(w), -keel::sin(w));
    c64 num(0.0, 0.0);
    c64 den(0.0, 0.0);
    c64 ejwk(1.0, 0.0);
    for (usize i = 0; i < b.size(); ++i) {
        num += b[i] * ejwk;
        ejwk *= ejw;
    }
    ejwk = c64(1.0, 0.0);
    for (usize i = 0; i < a.size(); ++i) {
        den += a[i] * ejwk;
        ejwk *= ejw;
    }
    return num / den;
}

void unwrap_phase_pi(MutArrayRef<f64> p) noexcept {
    KEEL_ASSERT(unwrap_phase(p, kTau, p).is_ok());
}

bool is_trivial_denom(ArrayRef<f64> a) noexcept {
    if (a.empty()) return true;
    if (keel::abs(a[0] - 1.0) > 1e-12) return false;
    for (usize i = 1; i < a.size(); ++i) {
        if (keel::abs(a[i]) > 1e-12) return false;
    }
    return true;
}

} // namespace

Error freqz(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> w, MutArrayRef<c64> h_out) noexcept {
    const usize n = w.size();
    if (a.empty() || h_out.size() < n) return ErrorCode::InvalidArgument;
    for (usize k = 0; k < n; ++k) {
        h_out[k] = eval_freqz_real_at(b, a, w[k]);
    }
    return Error::ok();
}

Error freqz(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<f64> w, MutArrayRef<c64> h_out) noexcept {
    const usize n = w.size();
    if (a.empty() || h_out.size() < n) return ErrorCode::InvalidArgument;
    for (usize k = 0; k < n; ++k) {
        h_out[k] = eval_freqz_c64_at(b, a, w[k]);
    }
    return Error::ok();
}

Error freqz_grid(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, bool whole, f64 fs,
                 MutArrayRef<c64> h_out, MutArrayRef<f64> freq_out) noexcept {
    if (a.empty() || !keel::is_finite(fs) || h_out.size() < npts ||
        (!freq_out.empty() && freq_out.size() < npts)) {
        return ErrorCode::InvalidArgument;
    }
    if (npts == 0) return Error::ok();
    const f64 span = whole ? kTau : kPi;
    const f64 hz_span = whole ? fs : (0.5 * fs);
    const f64 inv_n = 1.0 / as<f64>(npts);
    for (usize k = 0; k < npts; ++k) {
        const f64 fk = as<f64>(k);
        const f64 w = span * fk * inv_n;
        if (!freq_out.empty()) {
            freq_out[k] = (fs > 0.0) ? (hz_span * fk * inv_n) : w;
        }
        h_out[k] = eval_freqz_real_at(b, a, w);
    }
    return Error::ok();
}

Error freqz_grid(ArrayRef<c64> b, ArrayRef<c64> a, usize npts, bool whole, f64 fs,
                 MutArrayRef<c64> h_out, MutArrayRef<f64> freq_out) noexcept {
    if (a.empty() || !keel::is_finite(fs) || h_out.size() < npts ||
        (!freq_out.empty() && freq_out.size() < npts)) {
        return ErrorCode::InvalidArgument;
    }
    if (npts == 0) return Error::ok();
    const f64 span = whole ? kTau : kPi;
    const f64 hz_span = whole ? fs : (0.5 * fs);
    const f64 inv_n = 1.0 / as<f64>(npts);
    for (usize k = 0; k < npts; ++k) {
        const f64 fk = as<f64>(k);
        const f64 w = span * fk * inv_n;
        if (!freq_out.empty()) {
            freq_out[k] = (fs > 0.0) ? (hz_span * fk * inv_n) : w;
        }
        h_out[k] = eval_freqz_c64_at(b, a, w);
    }
    return Error::ok();
}

Error phasez(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, f64 fs, MutArrayRef<f64> phi_out,
             MutArrayRef<f64> freq_out) noexcept {
    if (a.empty() || !keel::is_finite(fs) || phi_out.size() < npts ||
        (!freq_out.empty() && freq_out.size() < npts)) {
        return ErrorCode::InvalidArgument;
    }
    if (npts == 0) return Error::ok();
    const f64 hz_span = 0.5 * fs;
    const f64 inv_n = 1.0 / as<f64>(npts);
    f64 max_mag = 0.0;
    for (usize k = 0; k < npts; ++k) {
        const f64 fk = as<f64>(k);
        const f64 w = kPi * fk * inv_n;
        if (!freq_out.empty()) {
            freq_out[k] = (fs > 0.0) ? (hz_span * fk * inv_n) : w;
        }
        max_mag = keel::max(max_mag, keel::abs(eval_freqz_real_at(b, a, w)));
    }
    const f64 zero_thresh = 1e-14 * keel::max(1.0, max_mag);
    for (usize k = 0; k < npts; ++k) {
        const f64 w = kPi * as<f64>(k) * inv_n;
        const c64 h = eval_freqz_real_at(b, a, w);
        phi_out[k] = (keel::abs(h) <= zero_thresh) ? Limits<f64>::quiet_nan()
                                                   : keel::atan2(h.imag(), h.real());
    }
    unwrap_phase_pi(phi_out.slice(0, npts));
    return Error::ok();
}

Error phasez(ArrayRef<c64> b, ArrayRef<c64> a, usize npts, f64 fs, MutArrayRef<f64> phi_out,
             MutArrayRef<f64> freq_out) noexcept {
    if (a.empty() || !keel::is_finite(fs) || phi_out.size() < npts ||
        (!freq_out.empty() && freq_out.size() < npts)) {
        return ErrorCode::InvalidArgument;
    }
    if (npts == 0) return Error::ok();
    const f64 hz_span = 0.5 * fs;
    const f64 inv_n = 1.0 / as<f64>(npts);
    f64 max_mag = 0.0;
    for (usize k = 0; k < npts; ++k) {
        const f64 fk = as<f64>(k);
        const f64 w = kPi * fk * inv_n;
        if (!freq_out.empty()) {
            freq_out[k] = (fs > 0.0) ? (hz_span * fk * inv_n) : w;
        }
        max_mag = keel::max(max_mag, keel::abs(eval_freqz_c64_at(b, a, w)));
    }
    const f64 zero_thresh = 1e-14 * keel::max(1.0, max_mag);
    for (usize k = 0; k < npts; ++k) {
        const f64 w = kPi * as<f64>(k) * inv_n;
        const c64 h = eval_freqz_c64_at(b, a, w);
        phi_out[k] = (keel::abs(h) <= zero_thresh) ? Limits<f64>::quiet_nan()
                                                   : keel::atan2(h.imag(), h.real());
    }
    unwrap_phase_pi(phi_out.slice(0, npts));
    return Error::ok();
}

Error grpdelay(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, f64 fs, MutArrayRef<f64> gd_out,
               MutArrayRef<f64> freq_out, Allocator* alloc) {
    if (gd_out.size() < npts || (!freq_out.empty() && freq_out.size() < npts)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nb = b.size();
    const usize na = a.size();
    if (npts == 0 || nb == 0 || na == 0) {
        for (usize k = 0; k < npts; ++k) {
            gd_out[k] = 0.0;
            if (!freq_out.empty()) freq_out[k] = 0.0;
        }
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize nc = nb + na - 1;
    Array<f64> c(nc, 0.0, scratch.allocator());
    for (usize i = 0; i < nb; ++i) {
        for (usize j = 0; j < na; ++j) {
            c[i + j] += b[i] * a[na - 1 - j];
        }
    }

    const f64 offset = as<f64>(na) - 1.0;
    const f64 hz_span = 0.5 * fs;
    const f64 inv_n = 1.0 / as<f64>(npts);
    for (usize k = 0; k < npts; ++k) {
        const f64 fk = as<f64>(k);
        const f64 w = kPi * fk * inv_n;
        if (!freq_out.empty()) {
            freq_out[k] = (fs > 0.0) ? (hz_span * fk * inv_n) : w;
        }
        const c64 ejw(keel::cos(w), -keel::sin(w));
        c64 C(0.0, 0.0);
        c64 CR(0.0, 0.0);
        c64 ejwk(1.0, 0.0);
        for (usize n = 0; n < nc; ++n) {
            C += c[n] * ejwk;
            CR += (as<f64>(n) * c[n]) * ejwk;
            ejwk *= ejw;
        }
        const f64 cmag2 = C.real() * C.real() + C.imag() * C.imag();
        gd_out[k] = (cmag2 < 1e-300) ? 0.0 : ((CR / C).real() - offset);
    }
    return Error::ok();
}

Result<usize> impzlength(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    return impzlength(b, a, 5e-5, alloc);
}

Result<usize> impzlength(ArrayRef<f64> b, ArrayRef<f64> a, f64 tol, Allocator* alloc) {
    if (a.empty() || !keel::is_finite(tol) || !(tol > 0.0 && tol < 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (is_trivial_denom(a)) {
        return keel::max<usize>(b.size(), 1);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    f64 rho = 0.0;
    if (a.size() >= 2) {
        KEEL_TRY_ASSIGN(const Array<c64> r, stem::poly::roots(a, scratch.allocator()));
        for (usize i = 0; i < r.size(); ++i) {
            rho = keel::max(rho, keel::abs(r[i]));
        }
    }
    if (!(rho > 0.0)) {
        return keel::max<usize>(b.size(), 1);
    }
    if (rho >= 1.0) {
        return usize{8192};
    }
    const f64 n_est = keel::log(tol) / keel::log(rho);
    i64 n_int = as<i64>(keel::floor(n_est));
    if (n_int < 1) n_int = 1;
    if (n_int > 8192) n_int = 8192;
    return as<usize>(n_int);
}

Error impz(ArrayRef<f64> b, ArrayRef<f64> a, usize n, MutArrayRef<f64> h_out,
           MutArrayRef<f64> t_out, Allocator* alloc) {
    if (h_out.size() < n || (!t_out.empty() && t_out.size() < n) || a.empty() || a[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> bn(b.size(), scratch.allocator());
    Array<f64> an(a.size(), scratch.allocator());
    const f64 a0 = a[0];
    for (usize i = 0; i < b.size(); ++i) bn[i] = b[i] / a0;
    for (usize i = 0; i < a.size(); ++i) an[i] = a[i] / a0;

    Array<f64> x(n, 0.0, scratch.allocator());
    x[0] = 1.0;
    KEEL_TRY(filter_df2t(bn.as_ref(), an.as_ref(), x.as_ref(), h_out.slice(0, n),
                         scratch.allocator()));
    if (!t_out.empty()) {
        for (usize i = 0; i < n; ++i) t_out[i] = as<f64>(i);
    }
    return Error::ok();
}

Error stepz(ArrayRef<f64> b, ArrayRef<f64> a, usize n, MutArrayRef<f64> s_out,
            MutArrayRef<f64> t_out, Allocator* alloc) {
    if (s_out.size() < n || (!t_out.empty() && t_out.size() < n) || a.empty() || a[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> bn(b.size(), scratch.allocator());
    Array<f64> an(a.size(), scratch.allocator());
    const f64 a0 = a[0];
    for (usize i = 0; i < b.size(); ++i) bn[i] = b[i] / a0;
    for (usize i = 0; i < a.size(); ++i) an[i] = a[i] / a0;

    Array<f64> x(n, 1.0, scratch.allocator());
    KEEL_TRY(filter_df2t(bn.as_ref(), an.as_ref(), x.as_ref(), s_out.slice(0, n),
                         scratch.allocator()));
    if (!t_out.empty()) {
        for (usize i = 0; i < n; ++i) t_out[i] = as<f64>(i);
    }
    return Error::ok();
}

Error phasedelay(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, MutArrayRef<f64> pd_out,
                 MutArrayRef<f64> w_out) noexcept {
    if (pd_out.size() < npts || w_out.size() < npts) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY(phasez(b, a, npts, 0.0, pd_out, w_out));
    const f64 nan_val = Limits<f64>::quiet_nan();
    for (usize i = 0; i < npts; ++i) {
        pd_out[i] = (w_out[i] == 0.0) ? nan_val : (-pd_out[i] / w_out[i]);
    }
    return Error::ok();
}

Error zerophase(ArrayRef<f64> b, ArrayRef<f64> a, usize npts, MutArrayRef<f64> hr_out,
                MutArrayRef<f64> w_out) noexcept {
    if (a.empty() || hr_out.size() < npts || (!w_out.empty() && w_out.size() < npts)) {
        return ErrorCode::InvalidArgument;
    }
    if (npts == 0) return Error::ok();
    const f64 tau = (b.size() > 0) ? (as<f64>(b.size()) - 1.0) * 0.5 : 0.0;
    const f64 inv_n = 1.0 / as<f64>(npts);
    for (usize k = 0; k < npts; ++k) {
        const f64 w = kPi * as<f64>(k) * inv_n;
        if (!w_out.empty()) w_out[k] = w;
        const c64 h = eval_freqz_real_at(b, a, w);
        const c64 twist = keel::polar(1.0, w * tau);
        hr_out[k] = (h * twist).real();
    }
    return Error::ok();
}

Error polyscale(MatRef<f64> p, ArrayRef<f64> scale, MutMatRef<f64> out, Allocator* alloc) {
    if (p.empty()) return Error::ok();
    const usize rows = p.rows();
    const usize cols = p.cols();
    if (out.rows() != rows || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const bool scalar_s = (scale.size() == 1);
    if (!scalar_s && scale.size() != cols) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> factor(cols, 1.0, scratch.allocator());
    if (scalar_s) {
        const f64 a = scale[0];
        for (usize k = 1; k < cols; ++k) {
            factor[k] = factor[k - 1] * a;
        }
    } else {
        for (usize k = 1; k < cols; ++k) {
            const f64 base = scale[k];
            f64 acc = 1.0;
            for (usize e = 0; e < k; ++e) acc *= base;
            factor[k] = acc;
        }
    }
    const f64* p_ptr = p.data();
    f64* out_ptr = out.data();
    for (usize k = 0; k < cols; ++k) {
        const f64 fk = factor[k];
        for (usize i = 0; i < rows; ++i) {
            const usize lin = k * rows + i;
            out_ptr[lin] = p_ptr[lin] * fk;
        }
    }
    return Error::ok();
}

Error polyscale(MatRef<c64> p, ArrayRef<c64> scale, MutMatRef<c64> out, Allocator* alloc) {
    if (p.empty()) return Error::ok();
    const usize rows = p.rows();
    const usize cols = p.cols();
    if (out.rows() != rows || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const bool scalar_s = (scale.size() == 1);
    if (!scalar_s && scale.size() != cols) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> factor(cols, c64(1.0, 0.0), scratch.allocator());
    if (scalar_s) {
        const c64 a = scale[0];
        for (usize k = 1; k < cols; ++k) {
            factor[k] = factor[k - 1] * a;
        }
    } else {
        for (usize k = 1; k < cols; ++k) {
            const c64 base = scale[k];
            c64 acc(1.0, 0.0);
            for (usize e = 0; e < k; ++e) acc *= base;
            factor[k] = acc;
        }
    }
    const c64* p_ptr = p.data();
    c64* out_ptr = out.data();
    for (usize k = 0; k < cols; ++k) {
        const c64 fk = factor[k];
        for (usize i = 0; i < rows; ++i) {
            const usize lin = k * rows + i;
            out_ptr[lin] = p_ptr[lin] * fk;
        }
    }
    return Error::ok();
}

Error polyscale_outer(ArrayRef<f64> p_col, ArrayRef<f64> scale, MutMatRef<f64> out,
                      Allocator* alloc) {
    const usize m = p_col.size();
    if (m == 0) return Error::ok();
    if (out.rows() != m || out.cols() != m) {
        return ErrorCode::InvalidArgument;
    }
    const bool scalar_s = (scale.size() == 1);
    if (!scalar_s && scale.size() != m) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> factor(m, 1.0, scratch.allocator());
    if (scalar_s) {
        const f64 a = scale[0];
        for (usize k = 1; k < m; ++k) factor[k] = factor[k - 1] * a;
    } else {
        for (usize k = 1; k < m; ++k) {
            const f64 base = scale[k];
            f64 acc = 1.0;
            for (usize e = 0; e < k; ++e) acc *= base;
            factor[k] = acc;
        }
    }
    f64* out_ptr = out.data();
    for (usize k = 0; k < m; ++k) {
        const f64 fk = factor[k];
        for (usize i = 0; i < m; ++i) {
            out_ptr[k * m + i] = p_col[i] * fk;
        }
    }
    return Error::ok();
}

Error polyscale_outer(ArrayRef<c64> p_col, ArrayRef<c64> scale, MutMatRef<c64> out,
                      Allocator* alloc) {
    const usize m = p_col.size();
    if (m == 0) return Error::ok();
    if (out.rows() != m || out.cols() != m) {
        return ErrorCode::InvalidArgument;
    }
    const bool scalar_s = (scale.size() == 1);
    if (!scalar_s && scale.size() != m) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> factor(m, c64(1.0, 0.0), scratch.allocator());
    if (scalar_s) {
        const c64 a = scale[0];
        for (usize k = 1; k < m; ++k) factor[k] = factor[k - 1] * a;
    } else {
        for (usize k = 1; k < m; ++k) {
            const c64 base = scale[k];
            c64 acc(1.0, 0.0);
            for (usize e = 0; e < k; ++e) acc *= base;
            factor[k] = acc;
        }
    }
    c64* out_ptr = out.data();
    for (usize k = 0; k < m; ++k) {
        const c64 fk = factor[k];
        for (usize i = 0; i < m; ++i) {
            out_ptr[k * m + i] = p_col[i] * fk;
        }
    }
    return Error::ok();
}

Error polystab(ArrayRef<f64> a, MutArrayRef<f64> out, Allocator* alloc) {
    const usize n = a.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();
    if (n == 1) {
        out[0] = a[0];
        return Error::ok();
    }
    usize k_lead = n;
    for (usize k = 0; k < n; ++k) {
        if (a[k] != 0.0) {
            k_lead = k;
            break;
        }
    }
    if (k_lead == n) {
        for (usize k = 0; k < n; ++k) out[k] = 0.0;
        return Error::ok();
    }
    const f64 gain = a[k_lead];
    for (usize k = 0; k < k_lead; ++k) {
        out[k] = 0.0;
    }
    if (k_lead + 1 == n) {
        out[k_lead] = gain;
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<c64> r,
                    stem::poly::roots(a.slice(k_lead, n - k_lead), scratch.allocator()));
    for (usize k = 0; k < r.size(); ++k) {
        const f64 mag = keel::abs(r[k]);
        if (mag > 1.0) {
            r[k] = r[k] / (mag * mag);
        }
    }
    const Array<f64> monic = stem::poly::from_roots(r.as_ref(), scratch.allocator());
    for (usize k = 0; k < monic.size(); ++k) {
        out[k_lead + k] = monic[k] * gain;
    }
    return Error::ok();
}

Error polystab(ArrayRef<c64> a, MutArrayRef<c64> out, Allocator* alloc) {
    const usize n = a.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();
    if (n == 1) {
        out[0] = a[0];
        return Error::ok();
    }
    usize k_lead = n;
    for (usize k = 0; k < n; ++k) {
        if (a[k] != c64(0.0, 0.0)) {
            k_lead = k;
            break;
        }
    }
    if (k_lead == n) {
        for (usize k = 0; k < n; ++k) out[k] = c64(0.0, 0.0);
        return Error::ok();
    }
    const c64 gain = a[k_lead];
    for (usize k = 0; k < k_lead; ++k) {
        out[k] = c64(0.0, 0.0);
    }
    if (k_lead + 1 == n) {
        out[k_lead] = gain;
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<c64> r,
                    stem::poly::roots(a.slice(k_lead, n - k_lead), scratch.allocator()));
    for (usize k = 0; k < r.size(); ++k) {
        const f64 mag = keel::abs(r[k]);
        if (mag > 1.0) {
            r[k] = r[k] / (mag * mag);
        }
    }
    const Array<c64> monic = stem::poly::from_roots_c64(r.as_ref(), scratch.allocator());
    for (usize k = 0; k < monic.size(); ++k) {
        out[k_lead + k] = monic[k] * gain;
    }
    return Error::ok();
}

namespace {

template <typename T>
Error filter_df2t_batch_impl(ArrayRef<T> b, ArrayRef<T> a, ArrayRef<T> x, usize sig_len,
                             usize n_sig, ArrayRef<T> zi, MutArrayRef<T> y, MutArrayRef<T> zf,
                             Allocator* alloc) {
    if (b.empty() || a.empty()) return ErrorCode::InvalidArgument;
    if (a[0] == zero_val<T>()) return ErrorCode::Singular;
    const usize nb = b.size();
    const usize na = a.size();
    const usize state_len = keel::max(nb, na) - 1u;
    const usize zf_cols = (n_sig > 0u) ? n_sig : 1u;
    if (!zf.empty()) {
        keel::fill_n(zf.data(), keel::min(zf.size(), state_len * zf_cols), zero_val<T>());
    }
    if (n_sig == 0u || sig_len == 0u) {
        if (!zi.empty() && !zf.empty() && state_len > 0u) {
            const usize cnt = keel::min(state_len, keel::min(zi.size(), zf.size()));
            keel::copy_n(zi.data(), cnt, zf.data());
        }
        return Error::ok();
    }
    if (x.size() < sig_len * n_sig || y.size() < sig_len * n_sig) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> bn(nb, scratch.allocator());
    Array<T> an(na, scratch.allocator());
    const T inv_a0 = one_val<T>() / a[0];
    for (usize i = 0u; i < nb; ++i) bn[i] = b[i] * inv_a0;
    for (usize i = 0u; i < na; ++i) an[i] = a[i] * inv_a0;
    an[0] = one_val<T>();

    const bool has_zi = !zi.empty();
    const bool zi_per_sig = has_zi && state_len > 0u && n_sig > 1u && zi.size() == state_len * n_sig;
    for (usize s = 0u; s < n_sig; ++s) {
        ArrayRef<T> zi_run{};
        if (has_zi) {
            zi_run = zi_per_sig ? zi.slice(s * state_len, state_len) : zi;
        }
        MutArrayRef<T> zf_run{};
        if (!zf.empty() && state_len > 0u && (s + 1u) * state_len <= zf.size()) {
            zf_run = zf.slice(s * state_len, state_len);
        }
        KEEL_TRY(filter_df2t(bn.as_ref(), an.as_ref(), x.slice(s * sig_len, sig_len), zi_run,
                             y.slice(s * sig_len, sig_len), zf_run, scratch.allocator()));
    }
    return Error::ok();
}

template <typename T>
Error filter_df2t_bno_impl(ArrayRef<T> b, ArrayRef<T> a, ArrayRef<T> x,
                           usize b_inner, usize sig_len, usize o_outer,
                           ArrayRef<T> zi, MutArrayRef<T> y, MutArrayRef<T> zf,
                           Allocator* alloc) {
    const usize n_sig = b_inner * o_outer;
    if (x.empty() || b_inner <= 1u) {
        return filter_df2t_batch_impl(b, a, x, sig_len, n_sig, zi, y, zf, alloc);
    }
    if (b.empty() || a.empty()) return ErrorCode::InvalidArgument;
    if (a[0] == zero_val<T>()) return ErrorCode::Singular;
    const usize state_len = keel::max(b.size(), a.size()) - 1u;
    if (x.size() < n_sig * sig_len || y.size() < n_sig * sig_len) return ErrorCode::InvalidArgument;
    if (!zf.empty() && state_len > 0u) {
        keel::fill_n(zf.data(), keel::min(zf.size(), state_len * n_sig), zero_val<T>());
    }
    if (sig_len == 0u || o_outer == 0u) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> in_fib(sig_len, scratch.allocator());
    Array<T> out_fib(sig_len, scratch.allocator());
    const bool has_zi = !zi.empty();
    const bool per_sig_zi = has_zi && state_len > 0u && n_sig > 1u && zi.size() == state_len * n_sig;
    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * sig_len * b_inner;
        for (usize b_idx = 0u; b_idx < b_inner; ++b_idx) {
            const usize s = b_idx + o * b_inner;
            for (usize k = 0u; k < sig_len; ++k) {
                in_fib[k] = x[o_base + k * b_inner + b_idx];
            }
            const ArrayRef<T> zi_sub = has_zi
                ? (per_sig_zi ? zi.slice(s * state_len, state_len) : zi)
                : ArrayRef<T>{};
            const MutArrayRef<T> zf_sub = (!zf.empty() && state_len > 0u)
                ? zf.slice(s * state_len, state_len)
                : MutArrayRef<T>{};
            KEEL_TRY(filter_df2t_batch_impl(b, a, in_fib.as_ref(), sig_len, 1u, zi_sub,
                                            out_fib.as_mut_ref(), zf_sub, scratch.allocator()));
            for (usize k = 0u; k < sig_len; ++k) {
                y[o_base + k * b_inner + b_idx] = out_fib[k];
            }
        }
    }
    return Error::ok();
}

} // namespace

Error filter_df2t_batch(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x, usize sig_len,
                        usize n_sig, ArrayRef<f64> zi, MutArrayRef<f64> y, MutArrayRef<f64> zf,
                        Allocator* alloc) {
    return filter_df2t_batch_impl(b, a, x, sig_len, n_sig, zi, y, zf, alloc);
}

Error filter_df2t_batch(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x, usize sig_len,
                        usize n_sig, ArrayRef<c64> zi, MutArrayRef<c64> y, MutArrayRef<c64> zf,
                        Allocator* alloc) {
    return filter_df2t_batch_impl(b, a, x, sig_len, n_sig, zi, y, zf, alloc);
}

Error filter_df2t_bno(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> x, usize b_inner,
                      usize sig_len, usize o_outer, ArrayRef<f64> zi, MutArrayRef<f64> y,
                      MutArrayRef<f64> zf, Allocator* alloc) {
    return filter_df2t_bno_impl(b, a, x, b_inner, sig_len, o_outer, zi, y, zf, alloc);
}

Error filter_df2t_bno(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<c64> x, usize b_inner,
                      usize sig_len, usize o_outer, ArrayRef<c64> zi, MutArrayRef<c64> y,
                      MutArrayRef<c64> zf, Allocator* alloc) {
    return filter_df2t_bno_impl(b, a, x, b_inner, sig_len, o_outer, zi, y, zf, alloc);
}

} // namespace stem::signal
