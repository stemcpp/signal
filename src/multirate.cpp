#include "stem/signal.h"
#include "signal_internal.h"
#include "stem/interp.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

constexpr usize next_pow2(usize n) noexcept {
    if (n <= 1) return 1;
    usize p = 1;
    while (p < n) p <<= 1;
    return p;
}

constexpr usize gcd_usize(usize a, usize b) noexcept {
    while (b != 0) {
        const usize t = a % b;
        a = b;
        b = t;
    }
    return a;
}

template <typename SampleT, typename TapT>
Error upfirdn_impl(ArrayRef<SampleT> x, ArrayRef<TapT> h, usize p, usize q,
                   MutArrayRef<SampleT> out, Allocator* alloc) {
    if (p == 0 || q == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize lx = x.size();
    const usize lh = h.size();
    if (lx == 0 || lh == 0) {
        return Error::ok();
    }
    const usize out_len = upfirdn_length(lx, lh, p, q);
    if (out.size() < out_len) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<SampleT> x_copy(scratch.allocator());
    const SampleT* x_base = x.data();
    if (out.data() < x_base + lx && x_base < out.data() + out_len) {
        x_copy = Array<SampleT>::from(x, scratch.allocator());
        x_base = x_copy.data();
    }

    Array<usize> sub_off(p, scratch.allocator());
    Array<usize> sub_len(p, scratch.allocator());
    usize total_packed = 0;
    for (usize ph = 0; ph < p; ++ph) {
        sub_off[ph] = total_packed;
        const usize len = (ph < lh) ? ((lh - 1 - ph) / p + 1) : 0;
        sub_len[ph] = len;
        total_packed += len;
    }
    Array<TapT> h_poly(total_packed, scratch.allocator());
    for (usize ph = 0; ph < p; ++ph) {
        const usize len = sub_len[ph];
        TapT* hp = h_poly.data() + sub_off[ph];
        for (usize u = 0; u < len; ++u) {
            hp[u] = h[ph + (len - 1 - u) * p];
        }
    }

    const SampleT z0{};
    const i64 ilx = as<i64>(lx);
    for (usize m = 0; m < out_len; ++m) {
        const usize n = m * q;
        const usize ph = n % p;
        const usize len = sub_len[ph];
        if (len == 0) {
            out[m] = z0;
            continue;
        }
        const i64 k_hi = as<i64>(n / p);
        const i64 k_start = k_hi - as<i64>(len - 1);
        const i64 u_lo = (k_start < 0) ? -k_start : 0;
        const i64 u_hi = keel::min(as<i64>(len), ilx - k_start);
        if (u_lo >= u_hi) {
            out[m] = z0;
            continue;
        }
        const SampleT* xp = x_base + as<usize>(k_start + u_lo);
        const TapT* hp = h_poly.data() + sub_off[ph] + as<usize>(u_lo);
        const usize cnt = as<usize>(u_hi - u_lo);
        out[m] = internal::dot_kernel(hp, xp, cnt);
    }
    return Error::ok();
}

template <typename SampleT, typename TapT>
Error resample_poly_impl(ArrayRef<SampleT> x, usize p, usize q, i32 n_order, f64 beta,
                         Array<SampleT>& y_out, Array<TapT>* b_out, Allocator* alloc) {
    if (p == 0 || q == 0 || !keel::is_finite(beta) || beta < 0.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize g = gcd_usize(p, q);
    p /= g;
    q /= g;

    const usize nx = x.size();
    const i32 n_eff = (n_order > 0) ? n_order : 10;
    const usize pqmax = keel::max(p, q);
    const f64 fc = 1.0 / (2.0 * as<f64>(pqmax));
    const f64 w_cut = 2.0 * fc;
    const usize l_len_u = 2 * as<usize>(n_eff) * pqmax + 1;
    if (l_len_u > as<usize>(Limits<i32>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 l_len = as<i32>(l_len_u);
    const i32 m_half = (l_len - 1) / 2;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> kw(as<usize>(l_len), 0.0, scratch.allocator());
    KEEL_TRY(kaiser(beta, kw.as_mut_ref()));

    Array<f64> fk(as<usize>(l_len), 0.0, scratch.allocator());
    f64 sum_fk = 0.0;
    for (i32 i = 0; i < l_len; ++i) {
        const i32 k = i - m_half;
        const f64 fbv =
            (k == 0) ? w_cut : (keel::sin(kPi * w_cut * as<f64>(k)) / (kPi * as<f64>(k)));
        fk[as<usize>(i)] = fbv * kw[as<usize>(i)];
        sum_fk += fk[as<usize>(i)];
    }

    const f64 scale = (keel::abs(sum_fk) > 0.0) ? (as<f64>(p) / sum_fk) : 0.0;
    if (b_out != nullptr) {
        *b_out = Array<TapT>(as<usize>(l_len), as<TapT>(0), alloc);
        for (i32 i = 0; i < l_len; ++i) {
            (*b_out)[as<usize>(i)] = as<TapT>(scale * fk[as<usize>(i)]);
        }
    }

    const i64 l_half = (l_len - 1) / 2;
    const i64 nz = as<i64>(q) - (l_half % as<i64>(q));
    const i64 l_half2 = l_half + nz;

    const usize hh_len = as<usize>(nz) + as<usize>(l_len);
    Array<TapT> hh(hh_len, as<TapT>(0), scratch.allocator());
    for (i32 i = 0; i < l_len; ++i) {
        hh[as<usize>(nz) + as<usize>(i)] = as<TapT>(scale * fk[as<usize>(i)]);
    }

    const usize yfn = upfirdn_length(nx, hh_len, p, q);
    const SampleT z0{};
    Array<SampleT> yfull(yfn, z0, scratch.allocator());
    KEEL_TRY(upfirdn_impl<SampleT, TapT>(x, hh.as_ref(), p, q, yfull.as_mut_ref(),
                                         scratch.allocator()));

    const i64 delay = l_half2 / as<i64>(q);
    const i64 ly = as<i64>((nx * p + q - 1) / q);
    const usize out_len = (ly > 0) ? as<usize>(ly) : 0;
    y_out = Array<SampleT>(out_len, z0, alloc);
    for (usize i = 0; i < out_len; ++i) {
        const i64 idx = delay + as<i64>(i);
        y_out[i] = (idx >= 0 && as<usize>(idx) < yfn) ? yfull[as<usize>(idx)] : z0;
    }
    return Error::ok();
}

template <typename T>
Error fftfilt_real_impl(ArrayRef<T> b, ArrayRef<T> x, usize nfft, MutArrayRef<T> out,
                        Allocator* alloc) {
    using C = keel::Complex<T>;
    const usize nb = b.size();
    const usize nx = x.size();
    if (out.size() < nx) {
        return ErrorCode::InvalidArgument;
    }
    if (nb == 0 || nx == 0) {
        for (usize i = 0; i < nx; ++i) out[i] = as<T>(0);
        return Error::ok();
    }

    usize block_l = 0;
    if (nfft >= nb) {
        block_l = nfft - nb + 1;
    } else {
        block_l = keel::max(nb, usize{32});
        nfft = next_pow2(block_l + nb - 1);
        block_l = nfft - nb + 1;
    }
    if (block_l < 1) block_l = 1;
    if (nfft < block_l + nb - 1) {
        nfft = next_pow2(block_l + nb - 1);
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> x_copy(scratch.allocator());
    ArrayRef<T> x_src = x;
    if (out.data() < x.data() + nx && x.data() < out.data() + nx) {
        x_copy = Array<T>::from(x, scratch.allocator());
        x_src = x_copy.as_ref();
    }

    const usize n_half = nfft / 2 + 1;
    Array<T> b_pad(nfft, as<T>(0), scratch.allocator());
    for (usize i = 0; i < nb; ++i) b_pad[i] = b[i];
    Array<C> bf(n_half, C(as<T>(0), as<T>(0)), scratch.allocator());
    KEEL_TRY(keel::fft::rfft_1d(b_pad.as_ref(), bf.as_mut_ref(), scratch.allocator()));

    Array<T> x_pad(nfft, as<T>(0), scratch.allocator());
    Array<C> xf(n_half, C(as<T>(0), as<T>(0)), scratch.allocator());
    Array<T> y_blk(nfft, as<T>(0), scratch.allocator());

    for (usize i = 0; i < nx; ++i) out[i] = as<T>(0);

    for (usize pos = 0; pos < nx; pos += block_l) {
        const usize l = keel::min(block_l, nx - pos);
        for (usize i = 0; i < l; ++i) x_pad[i] = x_src[pos + i];
        for (usize i = l; i < nfft; ++i) x_pad[i] = as<T>(0);
        KEEL_TRY(keel::fft::rfft_1d(x_pad.as_ref(), xf.as_mut_ref(), scratch.allocator()));
        for (usize i = 0; i < n_half; ++i) xf[i] *= bf[i];
        KEEL_TRY(keel::fft::irfft_1d(xf.as_ref(), nfft, y_blk.as_mut_ref(), scratch.allocator()));
        const usize blk_out = l + nb - 1;
        for (usize i = 0; i < blk_out && pos + i < nx; ++i) {
            out[pos + i] += y_blk[i];
        }
    }
    return Error::ok();
}

template <typename T>
Error fftfilt_complex_impl(ArrayRef<keel::Complex<T>> b, ArrayRef<keel::Complex<T>> x, usize nfft,
                           MutArrayRef<keel::Complex<T>> out, Allocator* alloc) {
    using C = keel::Complex<T>;
    const usize nb = b.size();
    const usize nx = x.size();
    if (out.size() < nx) {
        return ErrorCode::InvalidArgument;
    }
    const C z0(as<T>(0), as<T>(0));
    if (nb == 0 || nx == 0) {
        for (usize i = 0; i < nx; ++i) out[i] = z0;
        return Error::ok();
    }

    usize block_l = 0;
    if (nfft >= nb) {
        block_l = nfft - nb + 1;
    } else {
        block_l = keel::max(nb, usize{32});
        nfft = next_pow2(block_l + nb - 1);
        block_l = nfft - nb + 1;
    }
    if (block_l < 1) block_l = 1;
    if (nfft < block_l + nb - 1) {
        nfft = next_pow2(block_l + nb - 1);
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<C> x_copy(scratch.allocator());
    ArrayRef<C> x_src = x;
    if (out.data() < x.data() + nx && x.data() < out.data() + nx) {
        x_copy = Array<C>::from(x, scratch.allocator());
        x_src = x_copy.as_ref();
    }

    Array<C> bf(nfft, z0, scratch.allocator());
    for (usize i = 0; i < nb; ++i) bf[i] = b[i];
    KEEL_TRY(keel::fft::fft_1d_inplace(bf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));

    Array<C> xf(nfft, z0, scratch.allocator());
    for (usize i = 0; i < nx; ++i) out[i] = z0;

    for (usize pos = 0; pos < nx; pos += block_l) {
        const usize l = keel::min(block_l, nx - pos);
        for (usize i = 0; i < l; ++i) xf[i] = x_src[pos + i];
        for (usize i = l; i < nfft; ++i) xf[i] = z0;
        KEEL_TRY(keel::fft::fft_1d_inplace(xf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        for (usize i = 0; i < nfft; ++i) xf[i] *= bf[i];
        KEEL_TRY(keel::fft::ifft_1d_inplace(xf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                            scratch.allocator()));
        const usize blk_out = l + nb - 1;
        for (usize i = 0; i < blk_out && pos + i < nx; ++i) {
            out[pos + i] += xf[i];
        }
    }
    return Error::ok();
}

} // namespace

Error upfirdn(ArrayRef<f64> x, ArrayRef<f64> h, usize p, usize q, MutArrayRef<f64> out,
              Allocator* alloc) {
    return upfirdn_impl<f64, f64>(x, h, p, q, out, alloc);
}

Error upfirdn(ArrayRef<f32> x, ArrayRef<f32> h, usize p, usize q, MutArrayRef<f32> out,
              Allocator* alloc) {
    return upfirdn_impl<f32, f32>(x, h, p, q, out, alloc);
}

Error upfirdn(ArrayRef<c64> x, ArrayRef<f64> h, usize p, usize q, MutArrayRef<c64> out,
              Allocator* alloc) {
    return upfirdn_impl<c64, f64>(x, h, p, q, out, alloc);
}

Error upfirdn(ArrayRef<c64> x, ArrayRef<c64> h, usize p, usize q, MutArrayRef<c64> out,
              Allocator* alloc) {
    return upfirdn_impl<c64, c64>(x, h, p, q, out, alloc);
}

Error upfirdn(ArrayRef<c32> x, ArrayRef<f32> h, usize p, usize q, MutArrayRef<c32> out,
              Allocator* alloc) {
    return upfirdn_impl<c32, f32>(x, h, p, q, out, alloc);
}

Error upfirdn(ArrayRef<c32> x, ArrayRef<c32> h, usize p, usize q, MutArrayRef<c32> out,
              Allocator* alloc) {
    return upfirdn_impl<c32, c32>(x, h, p, q, out, alloc);
}

namespace {

template <typename SampleT, typename TapT>
Error upfirdn_cols_impl(MatRef<SampleT> x, MatRef<TapT> h, usize p, usize q,
                        MutMatRef<SampleT> out, Allocator* alloc) {
    const usize lx = x.rows();
    const usize cx = x.cols();
    const usize lh = h.rows();
    const usize ch = h.cols();
    const usize out_rows = upfirdn_length(lx, lh, p, q);
    const usize out_cols = keel::max(cx, ch);
    if ((cx != 1u && ch != 1u && cx != ch) || out.rows() != out_rows || out.cols() != out_cols) {
        return ErrorCode::InvalidArgument;
    }
    const SampleT* xd = x.data();
    const TapT* hd = h.data();
    SampleT* od = out.data();
    for (usize c = 0u; c < out_cols; ++c) {
        const usize xc = (cx == 1u) ? 0u : c;
        const usize hc = (ch == 1u) ? 0u : c;
        KEEL_TRY(upfirdn_impl<SampleT, TapT>(
            ArrayRef<SampleT>(xd + xc * lx, lx), ArrayRef<TapT>(hd + hc * lh, lh), p, q,
            MutArrayRef<SampleT>(od + c * out_rows, out_rows), alloc));
    }
    return Error::ok();
}

template <typename T>
Error fftfilt_cols_impl(MatRef<T> b, MatRef<T> x, usize nfft, MutMatRef<T> out, Allocator* alloc) {
    const usize nb = b.rows();
    const usize cb = b.cols();
    const usize nx = x.rows();
    const usize cx = x.cols();
    const usize out_cols = keel::max(cb, cx);
    if ((cb != 1u && cx != 1u && cb != cx) || out.rows() != nx || out.cols() != out_cols) {
        return ErrorCode::InvalidArgument;
    }
    const T* bd = b.data();
    const T* xd = x.data();
    T* od = out.data();
    for (usize c = 0u; c < out_cols; ++c) {
        const usize bc = (cb == 1u) ? 0u : c;
        const usize xc = (cx == 1u) ? 0u : c;
        KEEL_TRY(fftfilt(ArrayRef<T>(bd + bc * nb, nb), ArrayRef<T>(xd + xc * nx, nx), nfft,
                         MutArrayRef<T>(od + c * nx, nx), alloc));
    }
    return Error::ok();
}

} // namespace

Error upfirdn_cols(MatRef<f64> x, MatRef<f64> h, usize p, usize q, MutMatRef<f64> out,
                   Allocator* alloc) {
    return upfirdn_cols_impl<f64, f64>(x, h, p, q, out, alloc);
}

Error upfirdn_cols(MatRef<c64> x, MatRef<f64> h, usize p, usize q, MutMatRef<c64> out,
                   Allocator* alloc) {
    return upfirdn_cols_impl<c64, f64>(x, h, p, q, out, alloc);
}

Error upfirdn_cols(MatRef<c64> x, MatRef<c64> h, usize p, usize q, MutMatRef<c64> out,
                   Allocator* alloc) {
    return upfirdn_cols_impl<c64, c64>(x, h, p, q, out, alloc);
}

Error fftfilt(ArrayRef<f64> b, ArrayRef<f64> x, usize nfft, MutArrayRef<f64> out,
              Allocator* alloc) {
    return fftfilt_real_impl<f64>(b, x, nfft, out, alloc);
}

Error fftfilt(ArrayRef<f32> b, ArrayRef<f32> x, usize nfft, MutArrayRef<f32> out,
              Allocator* alloc) {
    return fftfilt_real_impl<f32>(b, x, nfft, out, alloc);
}

Error fftfilt(ArrayRef<c64> b, ArrayRef<c64> x, usize nfft, MutArrayRef<c64> out,
              Allocator* alloc) {
    return fftfilt_complex_impl<f64>(b, x, nfft, out, alloc);
}

Error fftfilt(ArrayRef<c32> b, ArrayRef<c32> x, usize nfft, MutArrayRef<c32> out,
              Allocator* alloc) {
    return fftfilt_complex_impl<f32>(b, x, nfft, out, alloc);
}

Error fftfilt_cols(MatRef<f64> b, MatRef<f64> x, usize nfft, MutMatRef<f64> out,
                   Allocator* alloc) {
    return fftfilt_cols_impl<f64>(b, x, nfft, out, alloc);
}

Error fftfilt_cols(MatRef<c64> b, MatRef<c64> x, usize nfft, MutMatRef<c64> out,
                   Allocator* alloc) {
    return fftfilt_cols_impl<c64>(b, x, nfft, out, alloc);
}

Result<Array<f64>> decimate(ArrayRef<f64> x, usize factor, Allocator* alloc) {
    if (factor == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize nx = x.size();
    if (factor == 1 || nx == 0) {
        return Array<f64>(x, alloc);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 wn_val = 0.8 / as<f64>(factor);
    KEEL_TRY_ASSIGN(const TfResult tf, cheby1(8, 0.05, ArrayRef<f64>(&wn_val, 1),
                                              FilterType::Lowpass, false, scratch.allocator()));

    Array<f64> filtered(nx, 0.0, scratch.allocator());
    KEEL_TRY(filtfilt(tf.b.as_ref(), tf.a.as_ref(), x, filtered.as_mut_ref(), scratch.allocator()));

    const usize out_len = (nx + factor - 1) / factor;
    const usize nbeg = (nx - 1) % factor;
    Array<f64> out(out_len, 0.0, alloc);
    for (usize i = 0; i < out_len; ++i) {
        out[i] = filtered[nbeg + i * factor];
    }
    return out;
}

Result<Array<f64>> decimate_iir(ArrayRef<f64> x, usize factor, i32 order, Allocator* alloc) {
    if (factor == 0u || order < 1) {
        return ErrorCode::InvalidArgument;
    }
    const usize nx = x.size();
    if (factor == 1u || nx == 0u) {
        return Array<f64>(x, alloc);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 wn_val = 0.8 / as<f64>(factor);
    KEEL_TRY_ASSIGN(const TfResult tf, cheby1(order, 0.05, ArrayRef<f64>(&wn_val, 1u),
                                              FilterType::Lowpass, false, scratch.allocator()));
    Array<f64> filtered(nx, 0.0, scratch.allocator());
    KEEL_TRY(filtfilt(tf.b.as_ref(), tf.a.as_ref(), x, filtered.as_mut_ref(), scratch.allocator()));
    const usize out_len = (nx + factor - 1u) / factor;
    const usize nbeg = (nx - 1u) % factor;
    Array<f64> out(out_len, 0.0, alloc);
    for (usize i = 0u; i < out_len; ++i) {
        out[i] = filtered[nbeg + i * factor];
    }
    return out;
}

Result<Array<f64>> decimate_fir(ArrayRef<f64> x, usize factor, i32 order, Allocator* alloc) {
    if (factor == 0u || order < 1) {
        return ErrorCode::InvalidArgument;
    }
    const usize nx = x.size();
    if (factor == 1u || nx == 0u) {
        return Array<f64>(x, alloc);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize uord = as<usize>(order);
    const usize blen = uord + 1u;
    Array<f64> b(blen, 0.0, scratch.allocator());
    const f64 wn_val = 1.0 / as<f64>(factor);
    KEEL_TRY(fir1_multiband(order, ArrayRef<f64>(&wn_val, 1u), true, {}, true, b.as_mut_ref(),
                            scratch.allocator()));

    const usize m_left = uord / 2u;
    const usize m_right = uord - m_left;
    Array<f64> x_pad(nx + uord, 0.0, scratch.allocator());
    for (usize i = 0u; i < m_left; ++i) {
        const usize src = keel::min(m_left - i, nx - 1u);
        x_pad[i] = 2.0 * x[0] - x[src];
    }
    for (usize i = 0u; i < nx; ++i) {
        x_pad[m_left + i] = x[i];
    }
    for (usize i = 0u; i < m_right; ++i) {
        const usize off = keel::min(i + 1u, nx - 1u);
        x_pad[m_left + nx + i] = 2.0 * x[nx - 1u] - x[nx - 1u - off];
    }

    const usize out_len = (nx + factor - 1u) / factor;
    Array<f64> out(out_len, 0.0, alloc);
    for (usize j = 0u; j < out_len; ++j) {
        const usize idx = j * factor;
        f64 acc = 0.0;
        for (usize k = 0u; k <= uord; ++k) {
            acc += b[k] * x_pad[idx + uord - k];
        }
        out[j] = acc;
    }
    return out;
}

Result<InterpResult> interp_with_filter(ArrayRef<f64> x, usize r, i32 l, f64 alpha, Allocator* alloc) {
    if (r == 0u || l < 1 || !keel::is_finite(alpha) || !(alpha > 0.0 && alpha <= 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize ul = as<usize>(l);
    const usize nx = x.size();
    if (nx < 2u * ul + 1u) {
        return ErrorCode::InvalidArgument;
    }
    const usize blen = 2u * ul * r + 1u;
    Array<f64> b(blen, 0.0, alloc);
    const usize center = ul * r;
    b[center] = 1.0;

    if (r == 1u) {
        return InterpResult{Array<f64>(x, alloc), keel::move(b)};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    auto sinc_val = [](f64 u) noexcept {
        if (keel::abs(u) < 1e-15) return 1.0;
        const f64 pu = kPi * u;
        return keel::sin(pu) / pu;
    };
    const usize dim = 2u * ul;
    Array<f64> a_mat(dim * dim, 0.0, scratch.allocator());
    for (usize i = 0u; i < dim; ++i) {
        for (usize j = 0u; j < dim; ++j) {
            a_mat[i * dim + j] = sinc_val(alpha * as<f64>(as<i64>(i) - as<i64>(j)));
        }
    }
    Array<f64> a_work(dim * dim, 0.0, scratch.allocator());
    Array<f64> rhs(dim, 0.0, scratch.allocator());

    for (usize p = 1u; p < r; ++p) {
        for (usize i = 0u; i < dim * dim; ++i) a_work[i] = a_mat[i];
        const f64 frac = as<f64>(p) / as<f64>(r);
        for (usize k = 0u; k < dim; ++k) {
            rhs[k] = sinc_val(alpha * (as<f64>(as<i64>(k) - as<i64>(ul)) + frac));
        }
        for (usize k = 0u; k < dim; ++k) {
            usize piv = k;
            f64 best = keel::abs(a_work[k * dim + k]);
            for (usize i = k + 1u; i < dim; ++i) {
                const f64 v = keel::abs(a_work[i * dim + k]);
                if (v > best) {
                    best = v;
                    piv = i;
                }
            }
            if (piv != k) {
                for (usize j = k; j < dim; ++j) keel::swap(a_work[k * dim + j], a_work[piv * dim + j]);
                keel::swap(rhs[k], rhs[piv]);
            }
            const f64 diag = a_work[k * dim + k];
            if (keel::abs(diag) < 1e-300) return ErrorCode::Singular;
            for (usize i = k + 1u; i < dim; ++i) {
                const f64 fac = a_work[i * dim + k] / diag;
                for (usize j = k + 1u; j < dim; ++j) a_work[i * dim + j] -= fac * a_work[k * dim + j];
                rhs[i] -= fac * rhs[k];
            }
        }
        for (usize i = dim; i-- > 0u;) {
            f64 s = rhs[i];
            for (usize j = i + 1u; j < dim; ++j) s -= a_work[i * dim + j] * rhs[j];
            rhs[i] = s / a_work[i * dim + i];
        }
        for (usize k = 0u; k < dim; ++k) {
            const i64 idx = as<i64>(center) + (as<i64>(k) - as<i64>(ul)) * as<i64>(r) + as<i64>(p);
            if (idx >= 0 && as<usize>(idx) < blen) {
                b[as<usize>(idx)] = rhs[k];
            }
        }
    }

    Array<f64> xp(nx + 2u * ul, 0.0, scratch.allocator());
    for (usize i = 0u; i < ul; ++i) xp[i] = 2.0 * x[0] - x[ul - i];
    for (usize i = 0u; i < nx; ++i) xp[ul + i] = x[i];
    for (usize i = 0u; i < ul; ++i) xp[ul + nx + i] = 2.0 * x[nx - 1u] - x[nx - 2u - i];

    const usize yp_len = upfirdn_length(xp.size(), blen, r, 1u);
    Array<f64> yp(yp_len, 0.0, scratch.allocator());
    KEEL_TRY(upfirdn(xp.as_ref(), b.as_ref(), r, 1u, yp.as_mut_ref(), scratch.allocator()));
    const usize out_len = nx * r;
    Array<f64> y(out_len, 0.0, alloc);
    const usize start_off = 2u * ul * r;
    for (usize i = 0u; i < out_len; ++i) y[i] = yp[start_off + i];
    return InterpResult{keel::move(y), keel::move(b)};
}

Result<ResampleNonuniformResult> resample_nonuniform(
    ArrayRef<f64> x, ArrayRef<f64> tx, f64 fs, usize p, usize q, ResampleInterpMethod method,
    Allocator* alloc) {
    const usize nx = x.size();
    if (nx < 2u || tx.size() != nx) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < nx; ++i) {
        if (!keel::is_finite(tx[i]) || (i > 0u && !(tx[i] > tx[i - 1u]))) {
            return ErrorCode::InvalidArgument;
        }
    }
    const f64 ts_avg = (tx[nx - 1u] - tx[0]) / as<f64>(nx - 1u);
    const f64 fs_eff = (fs > 0.0) ? fs : (1.0 / ts_avg);
    if (!keel::is_finite(fs_eff) || !(fs_eff > 0.0)) return ErrorCode::InvalidArgument;

    if (p == 0u || q == 0u) {
        const f64 target = fs_eff * ts_avg;
        const f64 tol = 1e-6 * keel::max(1.0, keel::abs(target));
        f64 r = target;
        usize h0 = 0u, h1 = 1u, k0 = 1u, k1 = 0u;
        for (i32 it = 0; it < 30; ++it) {
            const f64 fl = keel::floor(r);
            const usize a = as<usize>(fl);
            const usize h2 = a * h1 + h0;
            const usize k2 = a * k1 + k0;
            h0 = h1; h1 = h2;
            k0 = k1; k1 = k2;
            if (k1 > 0u && keel::abs(as<f64>(h1) / as<f64>(k1) - target) <= tol) break;
            const f64 rem = r - fl;
            if (rem < 1e-15) break;
            r = 1.0 / rem;
        }
        p = keel::max<usize>(h1, 1u);
        q = keel::max<usize>(k1, 1u);
    }
    const usize g = gcd_usize(p, q);
    p /= g;
    q /= g;

    const f64 ts_grid = (as<f64>(p) / as<f64>(q)) / fs_eff;
    const f64 span = tx[nx - 1u] - tx[0];
    const usize n_grid = as<usize>(keel::floor(span / ts_grid + 1e-12)) + 1u;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> t_grid(n_grid, 0.0, scratch.allocator());
    for (usize k = 0u; k < n_grid; ++k) {
        t_grid[k] = tx[0] + as<f64>(k) * ts_grid;
    }
    if (n_grid > 0u && keel::abs(t_grid[n_grid - 1u] - tx[nx - 1u]) <= 1e-12 * ts_grid) {
        t_grid[n_grid - 1u] = tx[nx - 1u];
    }

    stem::interp::Interp1Options iopts;
    iopts.method = (method == ResampleInterpMethod::Pchip)
                       ? stem::interp::Interp1Method::Pchip
                       : ((method == ResampleInterpMethod::Spline)
                              ? stem::interp::Interp1Method::Spline
                              : stem::interp::Interp1Method::Linear);
    iopts.extrap = stem::interp::ExtrapMode::Method;
    Array<f64> x_grid(n_grid, 0.0, scratch.allocator());
    KEEL_TRY(stem::interp::interp1(tx, x, t_grid.as_ref(), iopts, x_grid.as_mut_ref(),
                                   scratch.allocator()));

    KEEL_TRY_ASSIGN(auto res, resample_with_filter(x_grid.as_ref(), p, q, 10, 5.0, alloc));
    Array<f64> ty(res.y.size(), 0.0, alloc);
    for (usize k = 0u; k < res.y.size(); ++k) {
        ty[k] = tx[0] + as<f64>(k) / fs_eff;
    }
    return ResampleNonuniformResult{keel::move(res.y), keel::move(ty), keel::move(res.b)};
}

Error resample_bno(ArrayRef<f64> x, usize b_ext, usize n_dim, usize o_ext, usize p, usize q,
                   i32 n_order, f64 beta, MutArrayRef<f64> out, Array<f64>* b_out,
                   Allocator* alloc) {
    if (b_ext == 0u || o_ext == 0u || n_dim == 0u || p == 0u || q == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize g = gcd_usize(p, q);
    const usize pu = p / g, qu = q / g;
    const usize n_out = (n_dim * pu + qu - 1u) / qu;
    if (x.size() < b_ext * n_dim * o_ext || out.size() < b_ext * n_out * o_ext) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> fiber(n_dim, 0.0, scratch.allocator());
    for (usize o = 0u; o < o_ext; ++o) {
        for (usize b = 0u; b < b_ext; ++b) {
            for (usize i = 0u; i < n_dim; ++i) fiber[i] = x[o * n_dim * b_ext + i * b_ext + b];
            KEEL_TRY_ASSIGN(auto res,
                            resample_with_filter(fiber.as_ref(), p, q, n_order, beta,
                                                 scratch.allocator()));
            if (b_out && o == 0u && b == 0u) {
                *b_out = Array<f64>(res.b.as_ref(), alloc);
            }
            for (usize j = 0u; j < n_out; ++j) {
                out[o * n_out * b_ext + j * b_ext + b] = res.y[j];
            }
        }
    }
    return Error::ok();
}

Error resample_nonuniform_bno(ArrayRef<f64> x, usize b_ext, usize n_dim, usize o_ext,
                              ArrayRef<f64> tx, f64 fs, usize p, usize q,
                              ResampleInterpMethod method, Array<f64>& out_flat, Array<f64>& ty_out,
                              Array<f64>& b_out, usize* n_out_dim, Allocator* alloc) {
    if (b_ext == 0u || o_ext == 0u || n_dim < 2u || x.size() < b_ext * n_dim * o_ext) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> fiber(n_dim, 0.0, scratch.allocator());
    usize n_out = 0u;
    for (usize o = 0u; o < o_ext; ++o) {
        for (usize b = 0u; b < b_ext; ++b) {
            for (usize i = 0u; i < n_dim; ++i) fiber[i] = x[o * n_dim * b_ext + i * b_ext + b];
            KEEL_TRY_ASSIGN(auto res,
                            resample_nonuniform(fiber.as_ref(), tx, fs, p, q, method,
                                                scratch.allocator()));
            if (o == 0u && b == 0u) {
                n_out = res.y.size();
                out_flat = Array<f64>(b_ext * n_out * o_ext, 0.0, alloc);
                ty_out = Array<f64>(res.ty.as_ref(), alloc);
                b_out = Array<f64>(res.b.as_ref(), alloc);
                if (n_out_dim) *n_out_dim = n_out;
            }
            for (usize j = 0u; j < n_out; ++j) {
                out_flat[o * n_out * b_ext + j * b_ext + b] = res.y[j];
            }
        }
    }
    return Error::ok();
}

Result<Array<f64>> resample(ArrayRef<f64> x, usize p, usize q, i32 n_order, f64 beta,
                            Allocator* alloc) {
    Array<f64> y(alloc);
    KEEL_TRY((resample_poly_impl<f64, f64>(x, p, q, n_order, beta, y, nullptr, alloc)));
    return y;
}

Result<ResampleResult> resample_with_filter(ArrayRef<f64> x, usize p, usize q, i32 n_order,
                                            f64 beta, Allocator* alloc) {
    ResampleResult res{Array<f64>(alloc), Array<f64>(alloc)};
    KEEL_TRY((resample_poly_impl<f64, f64>(x, p, q, n_order, beta, res.y, &res.b, alloc)));
    return res;
}

Result<Array<f32>> resample(ArrayRef<f32> x, usize p, usize q, i32 n_order, f64 beta,
                            Allocator* alloc) {
    Array<f32> y(alloc);
    KEEL_TRY((resample_poly_impl<f32, f32>(x, p, q, n_order, beta, y, nullptr, alloc)));
    return y;
}

Result<ResampleResultF32> resample_with_filter(ArrayRef<f32> x, usize p, usize q, i32 n_order,
                                               f64 beta, Allocator* alloc) {
    ResampleResultF32 res{Array<f32>(alloc), Array<f32>(alloc)};
    KEEL_TRY((resample_poly_impl<f32, f32>(x, p, q, n_order, beta, res.y, &res.b, alloc)));
    return res;
}

Result<Array<c64>> resample(ArrayRef<c64> x, usize p, usize q, i32 n_order, f64 beta,
                            Allocator* alloc) {
    Array<c64> y(alloc);
    KEEL_TRY((resample_poly_impl<c64, f64>(x, p, q, n_order, beta, y, nullptr, alloc)));
    return y;
}

Result<Array<c32>> resample(ArrayRef<c32> x, usize p, usize q, i32 n_order, f64 beta,
                            Allocator* alloc) {
    Array<c32> y(alloc);
    KEEL_TRY((resample_poly_impl<c32, f32>(x, p, q, n_order, beta, y, nullptr, alloc)));
    return y;
}

Result<Array<f64>> intfilt_lagrange(usize r, usize n, Allocator* alloc) {
    if (r < 1 || n < 1) {
        return ErrorCode::InvalidArgument;
    }
    const bool is_odd = (n % 2 == 1);
    const usize len = is_odd ? ((n + 1) * r - 1) : ((n + 1) * r);
    Array<f64> h(len, 0.0, alloc);
    if (is_odd) {
        const i64 m_half = as<i64>((n + 1) / 2);
        const i64 lo = -(m_half - 1);
        const i64 hi = m_half;
        const i64 mid = as<i64>(((n + 1) * r) / 2) - 1;
        h[as<usize>(mid)] = 1.0;
        for (usize p = 1; p < r; ++p) {
            const f64 t = as<f64>(p) / as<f64>(r);
            for (i64 k = lo; k <= hi; ++k) {
                f64 lk = 1.0;
                for (i64 m = lo; m <= hi; ++m) {
                    if (m != k) {
                        lk *= (t - as<f64>(m)) / as<f64>(k - m);
                    }
                }
                const i64 idx = mid + as<i64>(p) - k * as<i64>(r);
                if (idx >= 0 && as<usize>(idx) < len) {
                    h[as<usize>(idx)] = lk;
                }
            }
        }
    } else {
        const i64 m_c = as<i64>(n / 2);
        const i64 n_i = as<i64>(n);
        h[as<usize>(m_c * as<i64>(r))] = 1.0;
        for (usize p = 1; p < r; ++p) {
            const f64 t = as<f64>(m_c) + as<f64>(p) / as<f64>(r);
            for (i64 k = 0; k <= n_i; ++k) {
                f64 lk = 1.0;
                for (i64 m = 0; m <= n_i; ++m) {
                    if (m != k) {
                        lk *= (t - as<f64>(m)) / as<f64>(k - m);
                    }
                }
                const i64 idx = (n_i - k) * as<i64>(r) + as<i64>(p);
                if (idx >= 0 && as<usize>(idx) < len) {
                    h[as<usize>(idx)] = lk;
                }
            }
        }
    }
    return h;
}

} // namespace stem::signal
