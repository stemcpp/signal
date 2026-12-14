#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

void build_psd_freq_axis(usize nfft, f64 fs, StftRange range, MutArrayRef<f64> freq_out) noexcept {
    if (freq_out.empty() || nfft == 0u) return;
    const f64 df = fs / as<f64>(nfft);
    if (range == StftRange::Centered) {
        const usize neg_cnt = ((nfft % 2u) == 0u) ? (nfft / 2u - 1u) : (nfft / 2u);
        for (usize r = 0u; r < nfft; ++r) {
            freq_out[r] = as<f64>(as<i64>(r) - as<i64>(neg_cnt)) * df;
        }
    } else {
        const usize n_out = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
        for (usize k = 0u; k < n_out; ++k) {
            freq_out[k] = as<f64>(k) * df;
        }
    }
}

template <typename T>
void fold_psd_grid(ArrayRef<T> p_two, usize nfft, StftRange range, bool double_onesided,
                   MutArrayRef<T> out) noexcept {
    if (nfft == 0u) return;
    if (range == StftRange::OneSided) {
        const usize n_out = nfft / 2u + 1u;
        const bool is_odd = (nfft & usize{1}) != 0u;
        for (usize k = 0u; k < n_out; ++k) {
            T v = p_two[k];
            if (double_onesided && k > 0u && (is_odd || k < nfft / 2u)) {
                v *= 2.0;
            }
            out[k] = v;
        }
    } else if (range == StftRange::Centered) {
        const usize neg_cnt = ((nfft % 2u) == 0u) ? (nfft / 2u - 1u) : (nfft / 2u);
        const usize c_shift = nfft - neg_cnt;
        for (usize r = 0u; r < nfft; ++r) {
            out[r] = p_two[(r + c_shift) % nfft];
        }
    } else {
        for (usize k = 0u; k < nfft; ++k) {
            out[k] = p_two[k];
        }
    }
}

void window_spline_deriv(ArrayRef<f64> win, MutArrayRef<f64> dw, Allocator* alloc) {
    const usize l_win = win.size();
    if (l_win == 0u) return;
    if (l_win == 1u) {
        dw[0] = 0.0;
        return;
    }
    if (l_win == 2u) {
        dw[0] = dw[1] = win[1] - win[0];
        return;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> sub(l_win, 1.0, scratch.allocator());
    Array<f64> diag(l_win, 4.0, scratch.allocator());
    Array<f64> sup(l_win, 1.0, scratch.allocator());
    Array<f64> rhs(l_win, 0.0, scratch.allocator());
    diag[0] = 1.0;
    sup[0] = 2.0;
    rhs[0] = -2.5 * win[0] + 2.0 * win[1] + 0.5 * win[2];
    for (usize i = 1u; i + 1u < l_win; ++i) {
        rhs[i] = 3.0 * (win[i + 1u] - win[i - 1u]);
    }
    sub[l_win - 1u] = 2.0;
    diag[l_win - 1u] = 1.0;
    rhs[l_win - 1u] = 2.5 * win[l_win - 1u] - 2.0 * win[l_win - 2u] - 0.5 * win[l_win - 3u];
    for (usize i = 1u; i < l_win; ++i) {
        const f64 factor = sub[i] / diag[i - 1u];
        diag[i] -= factor * sup[i - 1u];
        rhs[i] -= factor * rhs[i - 1u];
    }
    dw[l_win - 1u] = rhs[l_win - 1u] / diag[l_win - 1u];
    for (usize i = l_win - 1u; i-- > 0u;) {
        dw[i] = (rhs[i] - sup[i] * dw[i + 1u]) / diag[i];
    }
}

void solve_herm_linear(Array<c64>& a, Array<c64>& b, usize m) noexcept {
    for (usize k = 0u; k < m; ++k) {
        usize piv = k;
        f64 best = keel::abs(a[k * m + k]);
        for (usize i = k + 1u; i < m; ++i) {
            const f64 v = keel::abs(a[i * m + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (piv != k) {
            for (usize j = k; j < m; ++j) keel::swap(a[k * m + j], a[piv * m + j]);
            keel::swap(b[k], b[piv]);
        }
        const c64 diag = a[k * m + k];
        if (keel::abs(diag) < 1e-300) {
            b[k] = c64(0.0, 0.0);
            continue;
        }
        for (usize i = k + 1u; i < m; ++i) {
            const c64 factor = a[i * m + k] / diag;
            a[i * m + k] = c64(0.0, 0.0);
            for (usize j = k + 1u; j < m; ++j) a[i * m + j] -= factor * a[k * m + j];
            b[i] -= factor * b[k];
        }
    }
    for (usize i = m; i-- > 0u;) {
        c64 s = b[i];
        for (usize j = i + 1u; j < m; ++j) s -= a[i * m + j] * b[j];
        const c64 diag = a[i * m + i];
        b[i] = (keel::abs(diag) >= 1e-300) ? (s / diag) : c64(0.0, 0.0);
    }
}

Error ar_spectrum_ext_impl(ArrayRef<c64> a_full, f64 sigma2, usize nfft, f64 fs, StftRange range,
                           MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                           Allocator* alloc) {
    if (nfft < 2u || !keel::is_finite(fs) || !(fs > 0.0) || a_full.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    if (pxx_out.size() < n_out || (!freq_out.empty() && freq_out.size() < n_out)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> p_two(nfft, 0.0, scratch.allocator());
    const f64 inv_nfft = 1.0 / as<f64>(nfft);
    for (usize k = 0u; k < nfft; ++k) {
        const f64 w = kTau * as<f64>(k) * inv_nfft;
        c64 poly_a(0.0, 0.0);
        for (usize m = 0u; m < a_full.size(); ++m) {
            poly_a += a_full[m] * keel::polar(1.0, -w * as<f64>(m));
        }
        const f64 mag2 = keel::norm(poly_a);
        p_two[k] = (mag2 > 0.0) ? (sigma2 / (fs * mag2)) : 0.0;
    }
    fold_psd_grid(p_two.as_ref(), nfft, range, /*double_onesided=*/true, pxx_out);
    build_psd_freq_axis(nfft, fs, range, freq_out);
    return Error::ok();
}

Error ar_spectrum(ArrayRef<f64> a, f64 sigma2, usize nfft, MutArrayRef<f64> pxx_out,
                  MutArrayRef<f64> freq_out) noexcept {
    if (nfft < 2) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = nfft / 2 + 1;
    if (pxx_out.size() < n_out || freq_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }
    const bool is_odd = (nfft & usize{1}) != 0;
    const f64 inv_nfft = 1.0 / as<f64>(nfft);
    for (usize k = 0; k < n_out; ++k) {
        const f64 w = kTau * as<f64>(k) * inv_nfft;
        c64 poly_a(1.0, 0.0);
        for (usize i = 0; i < a.size(); ++i) {
            poly_a += a[i] * keel::polar(1.0, -w * as<f64>(i + 1));
        }
        const f64 mag2 = keel::norm(poly_a);
        f64 psd = (mag2 > 0.0) ? (sigma2 / (kTau * mag2)) : 0.0;
        if (k > 0 && (is_odd || k < nfft / 2)) {
            psd *= 2.0;
        }
        pxx_out[k] = psd;
        freq_out[k] = w;
    }
    return Error::ok();
}

struct CrossWelchAccum {
    Array<c64> sxy;
    Array<f64> sxx;
    Array<f64> syy;
    f64 win_power = 0.0;
    usize n_segments = 0;
};

Error cross_welch_impl(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window, usize noverlap,
                       usize nfft, CrossWelchAccum& out, Allocator* scratch_alloc) {
    const usize nx = x.size();
    const usize win_len = window.size();
    if (nx != y.size() || win_len == 0 || noverlap >= win_len || nfft < win_len) {
        return ErrorCode::InvalidArgument;
    }

    f64 win_power = 0.0;
    for (usize i = 0; i < win_len; ++i) {
        win_power += window[i] * window[i];
    }
    if (!keel::is_finite(win_power) || !(win_power > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    const usize n_out = nfft / 2 + 1;
    out.sxx = Array<f64>(n_out, 0.0, scratch_alloc);
    out.syy = Array<f64>(n_out, 0.0, scratch_alloc);
    out.sxy = Array<c64>(n_out, c64(0.0, 0.0), scratch_alloc);
    out.win_power = win_power;
    out.n_segments = 0;

    Array<f64> seg_x(nfft, 0.0, scratch_alloc);
    Array<f64> seg_y(nfft, 0.0, scratch_alloc);
    Array<c64> spec_x(n_out, c64(0.0, 0.0), scratch_alloc);
    Array<c64> spec_y(n_out, c64(0.0, 0.0), scratch_alloc);

    const usize step = win_len - noverlap;
    for (usize start = 0; start + win_len <= nx; start += step) {
        for (usize i = 0; i < win_len; ++i) {
            seg_x[i] = x[start + i] * window[i];
            seg_y[i] = y[start + i] * window[i];
        }
        for (usize i = win_len; i < nfft; ++i) {
            seg_x[i] = 0.0;
            seg_y[i] = 0.0;
        }
        KEEL_TRY(keel::fft::rfft_1d(seg_x.as_ref(), spec_x.as_mut_ref(), scratch_alloc));
        KEEL_TRY(keel::fft::rfft_1d(seg_y.as_ref(), spec_y.as_mut_ref(), scratch_alloc));
        for (usize i = 0; i < n_out; ++i) {
            out.sxx[i] += keel::norm(spec_x[i]);
            out.syy[i] += keel::norm(spec_y[i]);
            out.sxy[i] += spec_x[i] * keel::conj(spec_y[i]);
        }
        ++out.n_segments;
    }
    return Error::ok();
}

template <typename SampleT, typename RealT>
Error stft_impl(ArrayRef<SampleT> x, ArrayRef<RealT> window, usize noverlap, usize nfft,
                StftRange range, MutMatRef<keel::Complex<RealT>> s, Allocator* alloc) {
    using C = keel::Complex<RealT>;
    const usize n = x.size();
    const usize m = window.size();
    if (m == 0 || m > n || noverlap >= m || nfft < m) {
        return ErrorCode::InvalidArgument;
    }
    const usize hop = m - noverlap;
    const usize k_frames = (n - m) / hop + 1;
    const bool is_one_sided = (range == StftRange::OneSided);
    const bool is_centered = (range == StftRange::Centered);
    const usize out_rows = is_one_sided ? (nfft / 2 + 1) : nfft;
    if (s.rows() != out_rows || s.cols() < k_frames) {
        return ErrorCode::InvalidArgument;
    }

    const usize c_shift = ((nfft % 2) == 0) ? (nfft / 2 + 1) : ((nfft + 1) / 2);
    const C z0(as<RealT>(0), as<RealT>(0));

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<C> frame(nfft, z0, scratch.allocator());
    C* s_ptr = s.data();
    for (usize k = 0; k < k_frames; ++k) {
        const usize start = k * hop;
        for (usize i = 0; i < m; ++i) {
            if constexpr (IsSame<SampleT, C>) {
                frame[i] = x[start + i] * window[i];
            } else {
                frame[i] = C(x[start + i] * window[i], as<RealT>(0));
            }
        }
        for (usize i = m; i < nfft; ++i) {
            frame[i] = z0;
        }
        KEEL_TRY(keel::fft::fft_1d_inplace(frame.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        if (is_centered) {
            for (usize r = 0; r < out_rows; ++r) {
                s_ptr[k * out_rows + r] = frame[(r + c_shift) % nfft];
            }
        } else {
            for (usize r = 0; r < out_rows; ++r) {
                s_ptr[k * out_rows + r] = frame[r];
            }
        }
    }
    return Error::ok();
}

template <typename RealT, typename OutT>
Error istft_impl(MatRef<keel::Complex<RealT>> s, ArrayRef<RealT> window, usize noverlap, usize nfft,
                 StftRange range, IstftMethod method, bool conj_sym, MutArrayRef<OutT> x_out,
                 bool* is_real_out, Allocator* alloc) {
    using C = keel::Complex<RealT>;
    const usize m = window.size();
    if (m == 0 || noverlap >= m || nfft < m || s.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize in_rows = s.rows();
    const usize n_frames = s.cols();
    const bool is_one_sided = (range == StftRange::OneSided);
    const bool is_centered = (range == StftRange::Centered);
    if (!is_one_sided && in_rows != nfft) {
        return ErrorCode::InvalidArgument;
    }
    if (is_one_sided && in_rows != nfft / 2 + 1) {
        return ErrorCode::InvalidArgument;
    }
    const usize hop = m - noverlap;
    const usize n_out = (n_frames - 1) * hop + m;
    if (x_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }

    const usize inv_c_shift = nfft - (((nfft % 2) == 0) ? (nfft / 2 + 1) : ((nfft + 1) / 2));
    const bool use_ola = (method == IstftMethod::Ola);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> x_acc(n_out, c64(0.0, 0.0), scratch.allocator());
    Array<f64> wnorm(n_out, 0.0, scratch.allocator());
    Array<C> fcol(nfft, C(as<RealT>(0), as<RealT>(0)), scratch.allocator());
    const C* s_ptr = s.data();

    for (usize k = 0; k < n_frames; ++k) {
        if (is_one_sided) {
            for (usize r = 0; r < in_rows; ++r) {
                fcol[r] = s_ptr[k * in_rows + r];
            }
            for (usize r = 1; r < nfft - in_rows + 1; ++r) {
                fcol[nfft - r] = keel::conj(fcol[r]);
            }
        } else if (is_centered) {
            for (usize r = 0; r < nfft; ++r) {
                fcol[r] = s_ptr[k * in_rows + ((r + inv_c_shift) % nfft)];
            }
        } else {
            for (usize r = 0; r < nfft; ++r) {
                fcol[r] = s_ptr[k * in_rows + r];
            }
        }
        KEEL_TRY(keel::fft::ifft_1d_inplace(fcol.as_mut_ref(),
                                            keel::fft::FftNormalization::Backward,
                                            scratch.allocator()));
        const usize start = k * hop;
        for (usize i = 0; i < m; ++i) {
            const f64 wi = as<f64>(window[i]);
            const c64 fv(as<f64>(fcol[i].real()), as<f64>(fcol[i].imag()));
            if (use_ola) {
                x_acc[start + i] += fv;
                wnorm[start + i] += wi;
            } else {
                x_acc[start + i] += fv * wi;
                wnorm[start + i] += wi * wi;
            }
        }
    }

    f64 max_abs = 0.0;
    f64 max_im = 0.0;
    for (usize i = 0; i < n_out; ++i) {
        if (wnorm[i] > 0.0) {
            x_acc[i] /= wnorm[i];
        }
        max_abs = keel::max(max_abs, keel::abs(x_acc[i]));
        max_im = keel::max(max_im, keel::abs(x_acc[i].imag()));
    }
    const bool force_real = conj_sym || is_one_sided;
    const bool is_real = force_real || (max_im <= 1e-12 * keel::max(1.0, max_abs));
    if (is_real_out) *is_real_out = is_real;
    for (usize i = 0; i < n_out; ++i) {
        if constexpr (keel::IsSame<OutT, c64>) {
            x_out[i] = is_real ? c64(x_acc[i].real(), 0.0) : x_acc[i];
        } else {
            x_out[i] = as<OutT>(x_acc[i].real());
        }
    }
    return Error::ok();
}

} // namespace

Error periodogram(ArrayRef<f64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                  MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0 || nfft == 0 || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = nfft / 2 + 1;
    if (pxx_out.size() < n_out || freq_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }
    if (!window.empty() && window.size() != n) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const bool use_win = !window.empty();
    const usize copy_n = keel::min(n, nfft);
    Array<f64> buf(nfft, 0.0, scratch.allocator());
    f64 win_power = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_win ? window[i] : 1.0;
        win_power += w * w;
        if (i < copy_n) {
            buf[i] = x[i] * w;
        }
    }
    if (!keel::is_finite(win_power) || !(win_power > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    Array<c64> spec(n_out, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::rfft_1d(buf.as_ref(), spec.as_mut_ref(), scratch.allocator()));

    const bool is_odd = (nfft & usize{1}) != 0;
    const f64 scale = 1.0 / (win_power * fs);
    const f64 df = fs / as<f64>(nfft);
    for (usize i = 0; i < n_out; ++i) {
        f64 mag2 = keel::norm(spec[i]);
        if (i > 0 && (is_odd || i < nfft / 2)) {
            mag2 *= 2.0;
        }
        pxx_out[i] = mag2 * scale;
        freq_out[i] = df * as<f64>(i);
    }
    return Error::ok();
}

template <typename SampleT>
Error periodogram_ext_tpl(ArrayRef<SampleT> x, ArrayRef<f64> window, usize nfft, f64 fs,
                          const PeriodogramOptions& opts, MutArrayRef<f64> pxx_out,
                          MutArrayRef<f64> freq_out, MutArrayRef<f64> pxx_unreassigned_out,
                          Allocator* alloc) {
    const usize n = x.size();
    if (n == 0u || nfft == 0u || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (!window.empty() && window.size() != n) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = (opts.range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    if (pxx_out.size() < n_out || (!freq_out.empty() && freq_out.size() < n_out) ||
        (!pxx_unreassigned_out.empty() && pxx_unreassigned_out.size() < n_out)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const bool use_win = !window.empty();
    f64 win_power = 0.0;
    f64 win_sum = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 w = use_win ? window[i] : 1.0;
        win_sum += w;
        win_power += w * w;
    }
    const f64 denom = (opts.spectrum_type == PsdSpectrumType::Power)
                          ? (win_sum * win_sum)
                          : (win_power * fs);
    if (!keel::is_finite(denom) || !(denom > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    Array<f64> p_two(nfft, 0.0, scratch.allocator());
    const usize copy_n = keel::min(n, nfft);

    if (opts.reassigned) {
        Array<f64> w_eff(n, 1.0, scratch.allocator());
        if (use_win) keel::copy_n(window.data(), n, w_eff.data());
        Array<f64> dw(n, 0.0, scratch.allocator());
        if (use_win) window_spline_deriv(w_eff.as_ref(), dw.as_mut_ref(), scratch.allocator());

        Array<c64> xf(nfft, c64(0.0, 0.0), scratch.allocator());
        Array<c64> xdf(nfft, c64(0.0, 0.0), scratch.allocator());
        for (usize i = 0u; i < copy_n; ++i) {
            if constexpr (IsSame<SampleT, c64>) {
                xf[i] = x[i] * w_eff[i];
                xdf[i] = x[i] * dw[i];
            } else {
                xf[i] = c64(x[i] * w_eff[i], 0.0);
                xdf[i] = c64(x[i] * dw[i], 0.0);
            }
        }
        KEEL_TRY(keel::fft::fft_1d_inplace(xf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        KEEL_TRY(keel::fft::fft_1d_inplace(xdf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));

        Array<f64> p_re(nfft, 0.0, scratch.allocator());
        const f64 df = fs / as<f64>(nfft);
        for (usize k = 0u; k < nfft; ++k) {
            const f64 mag2 = keel::norm(xf[k]);
            p_two[k] = mag2 / denom;
            f64 f_hat = as<f64>(k) * df;
            if (mag2 > 0.0) {
                const c64 ratio = xdf[k] * keel::conj(xf[k]);
                f_hat -= (ratio.imag() / mag2) * (fs / kTau);
            }
            const i64 j = as<i64>(keel::round(f_hat / df));
            if (j >= 0 && j < as<i64>(nfft)) {
                p_re[as<usize>(j)] += p_two[k];
            }
        }
        fold_psd_grid(p_re.as_ref(), nfft, opts.range, /*double_onesided=*/true, pxx_out);
        if (!pxx_unreassigned_out.empty()) {
            fold_psd_grid(p_two.as_ref(), nfft, opts.range, /*double_onesided=*/true,
                          pxx_unreassigned_out);
        }
        build_psd_freq_axis(nfft, fs, opts.range, freq_out);
        return Error::ok();
    }

    if constexpr (IsSame<SampleT, f64>) {
        Array<f64> buf(nfft, 0.0, scratch.allocator());
        for (usize i = 0u; i < copy_n; ++i) {
            buf[i] = x[i] * (use_win ? window[i] : 1.0);
        }
        const usize n_half = nfft / 2u + 1u;
        Array<c64> spec(n_half, c64(0.0, 0.0), scratch.allocator());
        KEEL_TRY(keel::fft::rfft_1d(buf.as_ref(), spec.as_mut_ref(), scratch.allocator()));
        for (usize k = 0u; k < n_half; ++k) p_two[k] = keel::norm(spec[k]) / denom;
        for (usize k = n_half; k < nfft; ++k) p_two[k] = p_two[nfft - k];
    } else {
        Array<c64> buf(nfft, c64(0.0, 0.0), scratch.allocator());
        for (usize i = 0u; i < copy_n; ++i) {
            buf[i] = x[i] * (use_win ? window[i] : 1.0);
        }
        KEEL_TRY(keel::fft::fft_1d_inplace(buf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        for (usize k = 0u; k < nfft; ++k) p_two[k] = keel::norm(buf[k]) / denom;
    }
    fold_psd_grid(p_two.as_ref(), nfft, opts.range, /*double_onesided=*/true, pxx_out);
    if (!pxx_unreassigned_out.empty()) {
        fold_psd_grid(p_two.as_ref(), nfft, opts.range, /*double_onesided=*/true,
                      pxx_unreassigned_out);
    }
    build_psd_freq_axis(nfft, fs, opts.range, freq_out);
    return Error::ok();
}

Error periodogram_ext(ArrayRef<f64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                      const PeriodogramOptions& opts, MutArrayRef<f64> pxx_out,
                      MutArrayRef<f64> freq_out, MutArrayRef<f64> pxx_unreassigned_out,
                      Allocator* alloc) {
    return periodogram_ext_tpl(x, window, nfft, fs, opts, pxx_out, freq_out, pxx_unreassigned_out,
                               alloc);
}

Error periodogram_ext(ArrayRef<c64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                      const PeriodogramOptions& opts, MutArrayRef<f64> pxx_out,
                      MutArrayRef<f64> freq_out, MutArrayRef<f64> pxx_unreassigned_out,
                      Allocator* alloc) {
    return periodogram_ext_tpl(x, window, nfft, fs, opts, pxx_out, freq_out, pxx_unreassigned_out,
                               alloc);
}

Error periodogram(ArrayRef<c64> x, ArrayRef<f64> window, usize nfft, f64 fs,
                  MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0 || nfft == 0 || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (pxx_out.size() < nfft || freq_out.size() < nfft) {
        return ErrorCode::InvalidArgument;
    }
    if (!window.empty() && window.size() != n) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const bool use_win = !window.empty();
    const usize copy_n = keel::min(n, nfft);
    Array<c64> buf(nfft, c64(0.0, 0.0), scratch.allocator());
    f64 win_power = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 w = use_win ? window[i] : 1.0;
        win_power += w * w;
        if (i < copy_n) {
            buf[i] = x[i] * w;
        }
    }
    if (!keel::is_finite(win_power) || !(win_power > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY(keel::fft::fft_1d_inplace(buf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));

    const f64 scale = 1.0 / (win_power * fs);
    for (usize i = 0; i < nfft; ++i) {
        pxx_out[i] = keel::norm(buf[i]) * scale;
        freq_out[i] = fs * as<f64>(i) / as<f64>(nfft);
    }
    return Error::ok();
}

Error pwelch(ArrayRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft, f64 fs,
             MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize nx = x.size();
    const usize win_len = window.size();
    if (nx == 0 || win_len == 0 || noverlap >= win_len || nfft < win_len ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = nfft / 2 + 1;
    if (pxx_out.size() < n_out || freq_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }

    f64 win_power = 0.0;
    for (usize i = 0; i < win_len; ++i) {
        win_power += window[i] * window[i];
    }
    if (!keel::is_finite(win_power) || !(win_power > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    for (usize i = 0; i < n_out; ++i) {
        pxx_out[i] = 0.0;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> seg(nfft, 0.0, scratch.allocator());
    Array<c64> spec(n_out, c64(0.0, 0.0), scratch.allocator());

    const bool is_odd = (nfft & usize{1}) != 0;
    const usize step = win_len - noverlap;
    usize n_segments = 0;
    for (usize start = 0; start + win_len <= nx; start += step) {
        for (usize i = 0; i < win_len; ++i) {
            seg[i] = x[start + i] * window[i];
        }
        for (usize i = win_len; i < nfft; ++i) {
            seg[i] = 0.0;
        }
        KEEL_TRY(keel::fft::rfft_1d(seg.as_ref(), spec.as_mut_ref(), scratch.allocator()));
        for (usize i = 0; i < n_out; ++i) {
            f64 mag2 = keel::norm(spec[i]);
            if (i > 0 && (is_odd || i < nfft / 2)) {
                mag2 *= 2.0;
            }
            pxx_out[i] += mag2;
        }
        ++n_segments;
    }

    const f64 scale = (n_segments > 0) ? (1.0 / (win_power * fs * as<f64>(n_segments))) : 0.0;
    const f64 df = fs / as<f64>(nfft);
    for (usize i = 0; i < n_out; ++i) {
        pxx_out[i] *= scale;
        freq_out[i] = df * as<f64>(i);
    }
    return Error::ok();
}

Error pwelch(ArrayRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft, f64 fs,
             MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize nx = x.size();
    const usize win_len = window.size();
    if (nx == 0 || win_len == 0 || noverlap >= win_len || nfft < win_len ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (pxx_out.size() < nfft || freq_out.size() < nfft) {
        return ErrorCode::InvalidArgument;
    }

    f64 win_power = 0.0;
    for (usize i = 0; i < win_len; ++i) {
        win_power += window[i] * window[i];
    }
    if (!keel::is_finite(win_power) || !(win_power > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    for (usize i = 0; i < nfft; ++i) {
        pxx_out[i] = 0.0;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> buf(nfft, c64(0.0, 0.0), scratch.allocator());

    const usize step = win_len - noverlap;
    usize n_segments = 0;
    for (usize start = 0; start + win_len <= nx; start += step) {
        for (usize i = 0; i < win_len; ++i) {
            buf[i] = x[start + i] * window[i];
        }
        for (usize i = win_len; i < nfft; ++i) {
            buf[i] = c64(0.0, 0.0);
        }
        KEEL_TRY(keel::fft::fft_1d_inplace(buf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        for (usize i = 0; i < nfft; ++i) {
            pxx_out[i] += keel::norm(buf[i]);
        }
        ++n_segments;
    }

    const f64 scale = (n_segments > 0) ? (1.0 / (win_power * fs * as<f64>(n_segments))) : 0.0;
    for (usize i = 0; i < nfft; ++i) {
        pxx_out[i] *= scale;
        freq_out[i] = fs * as<f64>(i) / as<f64>(nfft);
    }
    return Error::ok();
}

template <typename SampleT>
Error pwelch_cols_tpl(MatRef<SampleT> x, ArrayRef<f64> window, usize noverlap, usize nfft, f64 fs,
                      const WelchOptions& opts, MutMatRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                      usize* n_segments_out, Allocator* alloc) {
    const usize nx = x.rows();
    const usize n_ch = x.cols();
    const usize win_len = window.size();
    if (nx == 0u || n_ch == 0u || win_len == 0u || win_len > nx || noverlap >= win_len ||
        nfft < win_len || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = (opts.range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    if (pxx_out.rows() < n_out || pxx_out.cols() < n_ch ||
        (!freq_out.empty() && freq_out.size() < n_out)) {
        return ErrorCode::InvalidArgument;
    }

    f64 win_power = 0.0;
    f64 win_sum = 0.0;
    for (usize i = 0u; i < win_len; ++i) {
        win_sum += window[i];
        win_power += window[i] * window[i];
    }
    const f64 base_denom = (opts.spectrum_type == PsdSpectrumType::Power)
                               ? (win_sum * win_sum)
                               : (win_power * fs);
    if (!keel::is_finite(base_denom) || !(base_denom > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    const usize step = win_len - noverlap;
    const usize n_seg = (nx - win_len) / step + 1u;
    if (n_segments_out) *n_segments_out = n_seg;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> p_two(nfft, 0.0, scratch.allocator());
    Array<f64> acc(nfft, 0.0, scratch.allocator());
    Array<f64> buf_r(IsSame<SampleT, f64> ? nfft : usize{0}, 0.0, scratch.allocator());
    Array<c64> spec_r(IsSame<SampleT, f64> ? (nfft / 2u + 1u) : usize{0}, c64(0.0, 0.0),
                      scratch.allocator());
    Array<c64> buf_c(IsSame<SampleT, c64> ? nfft : usize{0}, c64(0.0, 0.0), scratch.allocator());

    const f64 final_denom = (opts.mode == WelchEstMode::Mean)
                                ? (base_denom * as<f64>(n_seg))
                                : base_denom;
    for (usize ch = 0u; ch < n_ch; ++ch) {
        const SampleT* x_col = x.data() + ch * nx;
        keel::zero_n(acc.data(), nfft);
        for (usize s = 0u; s < n_seg; ++s) {
            const usize start = s * step;
            if constexpr (IsSame<SampleT, f64>) {
                for (usize i = 0u; i < win_len; ++i) buf_r[i] = x_col[start + i] * window[i];
                for (usize i = win_len; i < nfft; ++i) buf_r[i] = 0.0;
                KEEL_TRY(keel::fft::rfft_1d(buf_r.as_ref(), spec_r.as_mut_ref(),
                                            scratch.allocator()));
                const usize n_half = nfft / 2u + 1u;
                for (usize k = 0u; k < n_half; ++k) p_two[k] = keel::norm(spec_r[k]);
                for (usize k = n_half; k < nfft; ++k) p_two[k] = p_two[nfft - k];
            } else {
                for (usize i = 0u; i < win_len; ++i) buf_c[i] = x_col[start + i] * window[i];
                for (usize i = win_len; i < nfft; ++i) buf_c[i] = c64(0.0, 0.0);
                KEEL_TRY(keel::fft::fft_1d_inplace(buf_c.as_mut_ref(),
                                                   keel::fft::FftNormalization::Backward,
                                                   scratch.allocator()));
                for (usize k = 0u; k < nfft; ++k) p_two[k] = keel::norm(buf_c[k]);
            }
            for (usize k = 0u; k < nfft; ++k) {
                if (opts.mode == WelchEstMode::Mean) {
                    acc[k] += p_two[k];
                } else if (opts.mode == WelchEstMode::MaxHold) {
                    acc[k] = (s == 0u) ? p_two[k] : keel::max(acc[k], p_two[k]);
                } else {
                    acc[k] = (s == 0u) ? p_two[k] : keel::min(acc[k], p_two[k]);
                }
            }
        }
        for (usize k = 0u; k < nfft; ++k) acc[k] /= final_denom;
        MutArrayRef<f64> out_col(pxx_out.data() + ch * pxx_out.rows(), n_out);
        fold_psd_grid(acc.as_ref(), nfft, opts.range, /*double_onesided=*/true, out_col);
    }
    build_psd_freq_axis(nfft, fs, opts.range, freq_out);
    return Error::ok();
}

template <typename SampleT>
Error pwelch_fvec_tpl(MatRef<SampleT> x, ArrayRef<f64> window, usize noverlap, ArrayRef<f64> fvec,
                      f64 fs, const WelchOptions& opts, MutMatRef<f64> pxx_out,
                      usize* n_segments_out, Allocator* alloc) {
    keel::unused(alloc);
    const usize nx = x.rows();
    const usize n_ch = x.cols();
    const usize win_len = window.size();
    const usize nf = fvec.size();
    if (nx == 0u || n_ch == 0u || win_len == 0u || win_len > nx || noverlap >= win_len ||
        nf == 0u || !keel::is_finite(fs) || !(fs > 0.0) || pxx_out.rows() < nf ||
        pxx_out.cols() < n_ch) {
        return ErrorCode::InvalidArgument;
    }

    f64 win_power = 0.0;
    f64 win_sum = 0.0;
    for (usize i = 0u; i < win_len; ++i) {
        win_sum += window[i];
        win_power += window[i] * window[i];
    }
    const f64 base_denom = (opts.spectrum_type == PsdSpectrumType::Power)
                               ? (win_sum * win_sum)
                               : (win_power * fs);
    if (!keel::is_finite(base_denom) || !(base_denom > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    const usize step = win_len - noverlap;
    const usize n_seg = (nx - win_len) / step + 1u;
    if (n_segments_out) *n_segments_out = n_seg;

    const f64 final_denom = (opts.mode == WelchEstMode::Mean)
                                ? (base_denom * as<f64>(n_seg))
                                : base_denom;
    for (usize ch = 0u; ch < n_ch; ++ch) {
        const SampleT* x_col = x.data() + ch * nx;
        f64* out_col = pxx_out.data() + ch * pxx_out.rows();
        for (usize fi = 0u; fi < nf; ++fi) {
            const f64 freq = fvec[fi];
            const c64 rot = keel::polar(1.0, -kTau * freq / fs);
            f64 acc = 0.0;
            for (usize s = 0u; s < n_seg; ++s) {
                const usize start = s * step;
                c64 xf(0.0, 0.0);
                c64 ph(1.0, 0.0);
                for (usize n = 0u; n < win_len; ++n) {
                    xf += x_col[start + n] * (window[n] * ph);
                    ph *= rot;
                }
                const f64 mag2 = keel::norm(xf);
                if (opts.mode == WelchEstMode::Mean) {
                    acc += mag2;
                } else if (opts.mode == WelchEstMode::MaxHold) {
                    acc = (s == 0u) ? mag2 : keel::max(acc, mag2);
                } else {
                    acc = (s == 0u) ? mag2 : keel::min(acc, mag2);
                }
            }
            f64 v = acc / final_denom;
            if (opts.range == StftRange::OneSided && freq > 0.0 && freq < 0.5 * fs) {
                v *= 2.0;
            }
            out_col[fi] = v;
        }
    }
    return Error::ok();
}

Error pwelch_cols(MatRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft, f64 fs,
                  const WelchOptions& opts, MutMatRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                  usize* n_segments_out, Allocator* alloc) {
    return pwelch_cols_tpl(x, window, noverlap, nfft, fs, opts, pxx_out, freq_out, n_segments_out,
                           alloc);
}

Error pwelch_cols(MatRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft, f64 fs,
                  const WelchOptions& opts, MutMatRef<f64> pxx_out, MutArrayRef<f64> freq_out,
                  usize* n_segments_out, Allocator* alloc) {
    return pwelch_cols_tpl(x, window, noverlap, nfft, fs, opts, pxx_out, freq_out, n_segments_out,
                           alloc);
}

Error pwelch_fvec(MatRef<f64> x, ArrayRef<f64> window, usize noverlap, ArrayRef<f64> fvec, f64 fs,
                  const WelchOptions& opts, MutMatRef<f64> pxx_out, usize* n_segments_out,
                  Allocator* alloc) {
    return pwelch_fvec_tpl(x, window, noverlap, fvec, fs, opts, pxx_out, n_segments_out, alloc);
}

Error pwelch_fvec(MatRef<c64> x, ArrayRef<f64> window, usize noverlap, ArrayRef<f64> fvec, f64 fs,
                  const WelchOptions& opts, MutMatRef<f64> pxx_out, usize* n_segments_out,
                  Allocator* alloc) {
    return pwelch_fvec_tpl(x, window, noverlap, fvec, fs, opts, pxx_out, n_segments_out, alloc);
}

Error cpsd(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window, usize noverlap, usize nfft,
           f64 fs, MutArrayRef<c64> pxy_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = nfft / 2 + 1;
    if (pxy_out.size() < n_out || freq_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    CrossWelchAccum acc;
    KEEL_TRY(cross_welch_impl(x, y, window, noverlap, nfft, acc, scratch.allocator()));
    const bool is_odd = (nfft & usize{1}) != 0;
    const f64 scale =
        (acc.n_segments > 0) ? (1.0 / (acc.win_power * fs * as<f64>(acc.n_segments))) : 0.0;
    const f64 df = fs / as<f64>(nfft);
    for (usize i = 0; i < n_out; ++i) {
        c64 s = acc.sxy[i] * scale;
        if (i > 0 && (is_odd || i < nfft / 2)) {
            s *= 2.0;
        }
        pxy_out[i] = s;
        freq_out[i] = df * as<f64>(i);
    }
    return Error::ok();
}

Error mscohere(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window, usize noverlap, usize nfft,
               f64 fs, MutArrayRef<f64> cxy_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = nfft / 2 + 1;
    if (cxy_out.size() < n_out || freq_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    CrossWelchAccum acc;
    KEEL_TRY(cross_welch_impl(x, y, window, noverlap, nfft, acc, scratch.allocator()));
    const f64 df = fs / as<f64>(nfft);
    for (usize i = 0; i < n_out; ++i) {
        const f64 denom = acc.sxx[i] * acc.syy[i];
        cxy_out[i] = (denom > 0.0) ? (keel::norm(acc.sxy[i]) / denom) : 0.0;
        freq_out[i] = df * as<f64>(i);
    }
    return Error::ok();
}

Error tfestimate(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> window, usize noverlap,
                 usize nfft, f64 fs, MutArrayRef<c64> txy_out, MutArrayRef<f64> freq_out,
                 Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = nfft / 2 + 1;
    if (txy_out.size() < n_out || freq_out.size() < n_out) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    CrossWelchAccum acc;
    KEEL_TRY(cross_welch_impl(x, y, window, noverlap, nfft, acc, scratch.allocator()));
    const f64 df = fs / as<f64>(nfft);
    for (usize i = 0; i < n_out; ++i) {
        const c64 syx = keel::conj(acc.sxy[i]);
        txy_out[i] = (acc.sxx[i] > 0.0) ? (syx / acc.sxx[i]) : c64(0.0, 0.0);
        freq_out[i] = df * as<f64>(i);
    }
    return Error::ok();
}

Error cpsd_ext(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> window, usize noverlap, usize nfft,
               f64 fs, StftRange range, bool mimo, MutArrayRef<c64> pxy_out,
               MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize nx = x.rows();
    const usize win_len = window.size();
    const usize mx = x.cols();
    const usize py = y.cols();
    if (nx == 0u || y.rows() != nx || mx == 0u || py == 0u || win_len == 0u || win_len > nx ||
        noverlap >= win_len || nfft < win_len || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (!mimo && mx != py && mx != 1u && py != 1u) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    const usize n_pairs = mimo ? (mx * py) : keel::max(mx, py);
    if (pxy_out.size() < n_out * n_pairs || (!freq_out.empty() && freq_out.size() < n_out)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize n_half = nfft / 2u + 1u;
    Array<c64> s_two(nfft, c64(0.0, 0.0), scratch.allocator());

    auto compute_pair = [&](usize cx_idx, usize cy_idx, usize out_slot) -> Error {
        CrossWelchAccum acc;
        KEEL_TRY(cross_welch_impl(ArrayRef<f64>(x.data() + cx_idx * nx, nx),
                                  ArrayRef<f64>(y.data() + cy_idx * nx, nx), window, noverlap, nfft,
                                  acc, scratch.allocator()));
        const f64 scale =
            (acc.n_segments > 0u) ? (1.0 / (acc.win_power * fs * as<f64>(acc.n_segments))) : 0.0;
        for (usize k = 0u; k < n_half; ++k) s_two[k] = acc.sxy[k] * scale;
        for (usize k = n_half; k < nfft; ++k) s_two[k] = keel::conj(s_two[nfft - k]);
        MutArrayRef<c64> dst(pxy_out.data() + out_slot * n_out, n_out);
        fold_psd_grid(s_two.as_ref(), nfft, range, /*double_onesided=*/true, dst);
        return Error::ok();
    };

    if (mimo) {
        for (usize j = 0u; j < py; ++j) {
            for (usize i = 0u; i < mx; ++i) {
                KEEL_TRY(compute_pair(i, j, j * mx + i));
            }
        }
    } else {
        for (usize c = 0u; c < n_pairs; ++c) {
            KEEL_TRY(compute_pair((mx == 1u) ? 0u : c, (py == 1u) ? 0u : c, c));
        }
    }
    build_psd_freq_axis(nfft, fs, range, freq_out);
    return Error::ok();
}

Error mscohere_ext(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> window, usize noverlap, usize nfft,
                   f64 fs, StftRange range, bool mimo, MutMatRef<f64> cxy_out,
                   MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize nx = x.rows();
    const usize win_len = window.size();
    const usize mx = x.cols();
    const usize py = y.cols();
    if (nx == 0u || y.rows() != nx || mx == 0u || py == 0u || win_len == 0u || win_len > nx ||
        noverlap >= win_len || nfft < win_len || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    const usize n_cols_out = mimo ? py : keel::max(mx, py);
    if (!mimo && mx != py && mx != 1u && py != 1u) {
        return ErrorCode::InvalidArgument;
    }
    if (cxy_out.rows() < n_out || cxy_out.cols() < n_cols_out ||
        (!freq_out.empty() && freq_out.size() < n_out)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize n_half = nfft / 2u + 1u;
    Array<f64> c_two(nfft, 0.0, scratch.allocator());

    if (!mimo) {
        for (usize c = 0u; c < n_cols_out; ++c) {
            CrossWelchAccum acc;
            KEEL_TRY(cross_welch_impl(
                ArrayRef<f64>(x.data() + ((mx == 1u) ? 0u : c) * nx, nx),
                ArrayRef<f64>(y.data() + ((py == 1u) ? 0u : c) * nx, nx),
                window, noverlap, nfft, acc, scratch.allocator()));
            for (usize k = 0u; k < n_half; ++k) {
                const f64 denom = acc.sxx[k] * acc.syy[k];
                c_two[k] = (denom > 0.0) ? (keel::norm(acc.sxy[k]) / denom) : 0.0;
            }
            for (usize k = n_half; k < nfft; ++k) c_two[k] = c_two[nfft - k];
            MutArrayRef<f64> dst(cxy_out.data() + c * cxy_out.rows(), n_out);
            fold_psd_grid(c_two.as_ref(), nfft, range, /*double_onesided=*/false, dst);
        }
        build_psd_freq_axis(nfft, fs, range, freq_out);
        return Error::ok();
    }

    f64 win_power = 0.0;
    for (usize i = 0u; i < win_len; ++i) win_power += window[i] * window[i];
    if (!keel::is_finite(win_power) || !(win_power > 0.0)) return ErrorCode::InvalidArgument;

    const usize step = win_len - noverlap;
    const usize n_seg = (nx - win_len) / step + 1u;
    Array<c64> spec_x(n_seg * mx * n_half, c64(0.0, 0.0), scratch.allocator());
    Array<c64> spec_y(n_seg * py * n_half, c64(0.0, 0.0), scratch.allocator());
    Array<f64> seg(nfft, 0.0, scratch.allocator());

    auto fill_spectra = [&](MatRef<f64> m_in, usize n_ch, Array<c64>& out_spec) -> Error {
        for (usize ch = 0u; ch < n_ch; ++ch) {
            const f64* col = m_in.data() + ch * nx;
            for (usize s = 0u; s < n_seg; ++s) {
                const usize start = s * step;
                for (usize i = 0u; i < win_len; ++i) seg[i] = col[start + i] * window[i];
                for (usize i = win_len; i < nfft; ++i) seg[i] = 0.0;
                MutArrayRef<c64> dst(out_spec.data() + (ch * n_seg + s) * n_half, n_half);
                KEEL_TRY(keel::fft::rfft_1d(seg.as_ref(), dst, scratch.allocator()));
            }
        }
        return Error::ok();
    };
    KEEL_TRY(fill_spectra(x, mx, spec_x));
    KEEL_TRY(fill_spectra(y, py, spec_y));

    Array<f64> c_half(n_half * py, 0.0, scratch.allocator());
    Array<c64> p_xx(mx * mx, c64(0.0, 0.0), scratch.allocator());
    Array<c64> p_xx_cp(mx * mx, c64(0.0, 0.0), scratch.allocator());
    Array<c64> p_xj(mx, c64(0.0, 0.0), scratch.allocator());
    Array<c64> rhs(mx, c64(0.0, 0.0), scratch.allocator());

    for (usize k = 0u; k < n_half; ++k) {
        for (usize a = 0u; a < mx; ++a) {
            for (usize b = a; b < mx; ++b) {
                c64 acc(0.0, 0.0);
                for (usize s = 0u; s < n_seg; ++s) {
                    acc += spec_x[(a * n_seg + s) * n_half + k] *
                           keel::conj(spec_x[(b * n_seg + s) * n_half + k]);
                }
                p_xx[a * mx + b] = acc;
                p_xx[b * mx + a] = keel::conj(acc);
            }
        }
        for (usize j = 0u; j < py; ++j) {
            f64 p_jj = 0.0;
            for (usize s = 0u; s < n_seg; ++s) {
                p_jj += keel::norm(spec_y[(j * n_seg + s) * n_half + k]);
            }
            if (!(p_jj > 0.0)) {
                c_half[j * n_half + k] = 0.0;
                continue;
            }
            for (usize a = 0u; a < mx; ++a) {
                c64 acc(0.0, 0.0);
                for (usize s = 0u; s < n_seg; ++s) {
                    acc += spec_x[(a * n_seg + s) * n_half + k] *
                           keel::conj(spec_y[(j * n_seg + s) * n_half + k]);
                }
                p_xj[a] = acc;
                rhs[a] = acc;
            }
            keel::copy_n(p_xx.data(), mx * mx, p_xx_cp.data());
            solve_herm_linear(p_xx_cp, rhs, mx);
            c64 num(0.0, 0.0);
            for (usize a = 0u; a < mx; ++a) num += keel::conj(p_xj[a]) * rhs[a];
            c_half[j * n_half + k] = num.real() / p_jj;
        }
    }
    for (usize j = 0u; j < py; ++j) {
        for (usize k = 0u; k < n_half; ++k) c_two[k] = c_half[j * n_half + k];
        for (usize k = n_half; k < nfft; ++k) c_two[k] = c_two[nfft - k];
        MutArrayRef<f64> dst(cxy_out.data() + j * cxy_out.rows(), n_out);
        fold_psd_grid(c_two.as_ref(), nfft, range, /*double_onesided=*/false, dst);
    }
    build_psd_freq_axis(nfft, fs, range, freq_out);
    return Error::ok();
}

Error tfestimate_ext(MatRef<f64> x, MatRef<f64> y, ArrayRef<f64> window, usize noverlap,
                     usize nfft, f64 fs, StftRange range, TfEstimator est,
                     MutMatRef<c64> txy_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize nx = x.rows();
    const usize win_len = window.size();
    const usize mx = x.cols();
    const usize py = y.cols();
    if (nx == 0u || y.rows() != nx || mx == 0u || py == 0u || (mx != py && mx != 1u && py != 1u) ||
        win_len == 0u || win_len > nx || noverlap >= win_len || nfft < win_len ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_out = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    const usize n_ch = keel::max(mx, py);
    if (txy_out.rows() < n_out || txy_out.cols() < n_ch ||
        (!freq_out.empty() && freq_out.size() < n_out)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize n_half = nfft / 2u + 1u;
    Array<c64> t_two(nfft, c64(0.0, 0.0), scratch.allocator());
    for (usize c = 0u; c < n_ch; ++c) {
        CrossWelchAccum acc;
        KEEL_TRY(cross_welch_impl(
            ArrayRef<f64>(x.data() + ((mx == 1u) ? 0u : c) * nx, nx),
            ArrayRef<f64>(y.data() + ((py == 1u) ? 0u : c) * nx, nx),
            window, noverlap, nfft, acc, scratch.allocator()));
        for (usize k = 0u; k < n_half; ++k) {
            if (est == TfEstimator::H1) {
                t_two[k] = (acc.sxx[k] > 0.0) ? (keel::conj(acc.sxy[k]) / acc.sxx[k])
                                              : c64(0.0, 0.0);
            } else {
                t_two[k] = (keel::norm(acc.sxy[k]) > 0.0) ? (c64(acc.syy[k], 0.0) / acc.sxy[k])
                                                          : c64(0.0, 0.0);
            }
        }
        for (usize k = n_half; k < nfft; ++k) t_two[k] = keel::conj(t_two[nfft - k]);
        MutArrayRef<c64> dst(txy_out.data() + c * txy_out.rows(), n_out);
        fold_psd_grid(t_two.as_ref(), nfft, range, /*double_onesided=*/false, dst);
    }
    build_psd_freq_axis(nfft, fs, range, freq_out);
    return Error::ok();
}

Error pyulear(ArrayRef<f64> x, usize order, usize nfft, MutArrayRef<f64> pxx_out,
              MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (order < 1 || order >= n) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r(order + 1, 0.0, scratch.allocator());
    for (usize k = 0; k <= order; ++k) {
        f64 s = 0.0;
        for (usize i = 0; i + k < n; ++i) {
            s += x[i] * x[i + k];
        }
        r[k] = s / as<f64>(n);
    }

    Array<f64> a(order, 0.0, scratch.allocator());
    Array<f64> a_prev(order, 0.0, scratch.allocator());
    f64 sigma2 = r[0];
    const f64 k1 = (r[0] != 0.0) ? (-r[1] / r[0]) : 0.0;
    a[0] = k1;
    sigma2 = r[0] * (1.0 - k1 * k1);
    for (usize m = 1; m < order; ++m) {
        f64 num = r[m + 1];
        for (usize k = 0; k < m; ++k) {
            num += a[k] * r[m - k];
        }
        const f64 kappa = (sigma2 != 0.0) ? (-num / sigma2) : 0.0;
        for (usize k = 0; k < m; ++k) {
            a_prev[k] = a[k];
        }
        for (usize k = 0; k < m; ++k) {
            a[k] = a_prev[k] + kappa * a_prev[m - 1 - k];
        }
        a[m] = kappa;
        sigma2 *= (1.0 - kappa * kappa);
    }
    return ar_spectrum(a.as_ref(), sigma2, nfft, pxx_out, freq_out);
}

Error pyulear_ext(ArrayRef<f64> x, usize order, usize nfft, f64 fs, StftRange range,
                  MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (order < 1u || order >= n) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r(order + 1u, 0.0, scratch.allocator());
    for (usize k = 0u; k <= order; ++k) {
        f64 s = 0.0;
        for (usize i = 0u; i + k < n; ++i) s += x[i] * x[i + k];
        r[k] = s / as<f64>(n);
    }
    KEEL_TRY_ASSIGN(auto res, levinson(r.as_ref(), as<i32>(order), scratch.allocator()));
    Array<c64> a_c(res.a.size(), c64(0.0, 0.0), scratch.allocator());
    for (usize i = 0u; i < res.a.size(); ++i) a_c[i] = c64(res.a[i], 0.0);
    return ar_spectrum_ext_impl(a_c.as_ref(), res.e, nfft, fs, range, pxx_out, freq_out,
                                scratch.allocator());
}

Error pyulear_ext(ArrayRef<c64> x, usize order, usize nfft, f64 fs, StftRange range,
                  MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (order < 1u || order >= n) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> r(order + 1u, c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0u; k <= order; ++k) {
        c64 s(0.0, 0.0);
        for (usize i = 0u; i + k < n; ++i) s += x[i + k] * keel::conj(x[i]);
        r[k] = s / as<f64>(n);
    }
    KEEL_TRY_ASSIGN(auto res, levinson(r.as_ref(), as<i32>(order), scratch.allocator()));
    return ar_spectrum_ext_impl(res.a.as_ref(), res.e, nfft, fs, range, pxx_out, freq_out,
                                scratch.allocator());
}

Error pburg_ext(ArrayRef<f64> x, usize order, usize nfft, f64 fs, StftRange range,
                MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (order < 1u || order >= n) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(auto res, arburg(x, as<i32>(order), scratch.allocator()));
    Array<c64> a_c(res.a.size(), c64(0.0, 0.0), scratch.allocator());
    for (usize i = 0u; i < res.a.size(); ++i) a_c[i] = c64(res.a[i], 0.0);
    return ar_spectrum_ext_impl(a_c.as_ref(), res.e, nfft, fs, range, pxx_out, freq_out,
                                scratch.allocator());
}

Error pburg_ext(ArrayRef<c64> x, usize order, usize nfft, f64 fs, StftRange range,
                MutArrayRef<f64> pxx_out, MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (order < 1u || order >= n) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(auto res, arburg(x, as<i32>(order), scratch.allocator()));
    return ar_spectrum_ext_impl(res.a.as_ref(), res.e, nfft, fs, range, pxx_out, freq_out,
                                scratch.allocator());
}

Error pburg(ArrayRef<f64> x, usize order, usize nfft, MutArrayRef<f64> pxx_out,
            MutArrayRef<f64> freq_out, Allocator* alloc) {
    const usize n = x.size();
    if (order < 1 || order >= n) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> f = Array<f64>::from(x, scratch.allocator());
    Array<f64> b = Array<f64>::from(x, scratch.allocator());
    Array<f64> a(order, 0.0, scratch.allocator());
    Array<f64> a_prev(order, 0.0, scratch.allocator());

    f64 sigma2 = 0.0;
    for (usize i = 0; i < n; ++i) {
        sigma2 += x[i] * x[i];
    }
    sigma2 /= as<f64>(n);

    for (usize m = 0; m < order; ++m) {
        f64 num = 0.0;
        f64 den = 0.0;
        for (usize i = 0; i + 1 < n - m; ++i) {
            num += f[i + 1] * b[i];
            den += f[i + 1] * f[i + 1] + b[i] * b[i];
        }
        const f64 kappa = (den > 0.0) ? (-2.0 * num / den) : 0.0;
        for (usize k = 0; k < m; ++k) {
            a_prev[k] = a[k];
        }
        for (usize k = 0; k < m; ++k) {
            a[k] = a_prev[k] + kappa * a_prev[m - 1 - k];
        }
        a[m] = kappa;
        sigma2 *= (1.0 - kappa * kappa);

        const usize active = n - m - 1;
        for (usize i = 0; i < active; ++i) {
            const f64 fn = f[i + 1] + kappa * b[i];
            const f64 bn = b[i] + kappa * f[i + 1];
            f[i] = fn;
            b[i] = bn;
        }
    }
    return ar_spectrum(a.as_ref(), sigma2, nfft, pxx_out, freq_out);
}

Error spectrogram(ArrayRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                  MutMatRef<c64> s, MutArrayRef<f64> freq_out, MutArrayRef<f64> time_out,
                  Allocator* alloc) {
    const usize nx = x.size();
    const usize win_len = window.size();
    if (win_len == 0 || win_len > nx || noverlap >= win_len || nfft < win_len) {
        return ErrorCode::InvalidArgument;
    }
    const usize step = win_len - noverlap;
    const usize n_seg = (nx - win_len) / step + 1;
    const usize n_freqs = nfft / 2 + 1;
    if (s.rows() != n_freqs || s.cols() < n_seg || freq_out.size() < n_freqs ||
        time_out.size() < n_seg) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> seg_buf(nfft, 0.0, scratch.allocator());
    Array<c64> spec(n_freqs, c64(0.0, 0.0), scratch.allocator());
    c64* s_ptr = s.data();
    for (usize seg = 0; seg < n_seg; ++seg) {
        const usize start = seg * step;
        for (usize i = 0; i < win_len; ++i) {
            seg_buf[i] = x[start + i] * window[i];
        }
        for (usize i = win_len; i < nfft; ++i) {
            seg_buf[i] = 0.0;
        }
        KEEL_TRY(keel::fft::rfft_1d(seg_buf.as_ref(), spec.as_mut_ref(), scratch.allocator()));
        for (usize i = 0; i < n_freqs; ++i) {
            s_ptr[seg * n_freqs + i] = spec[i];
        }
        time_out[seg] = as<f64>(start + win_len / 2);
    }
    const f64 dw = kTau / as<f64>(nfft);
    for (usize i = 0; i < n_freqs; ++i) {
        freq_out[i] = dw * as<f64>(i);
    }
    return Error::ok();
}

Error stft(ArrayRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft, StftRange range,
           MutMatRef<c64> s, Allocator* alloc) {
    return stft_impl<f64, f64>(x, window, noverlap, nfft, range, s, alloc);
}

Error stft(ArrayRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft, StftRange range,
           MutMatRef<c64> s, Allocator* alloc) {
    return stft_impl<c64, f64>(x, window, noverlap, nfft, range, s, alloc);
}

Error stft(ArrayRef<f32> x, ArrayRef<f32> window, usize noverlap, usize nfft, StftRange range,
           MutMatRef<c32> s, Allocator* alloc) {
    return stft_impl<f32, f32>(x, window, noverlap, nfft, range, s, alloc);
}

Error stft(ArrayRef<c32> x, ArrayRef<f32> window, usize noverlap, usize nfft, StftRange range,
           MutMatRef<c32> s, Allocator* alloc) {
    return stft_impl<c32, f32>(x, window, noverlap, nfft, range, s, alloc);
}

Error istft(MatRef<c64> s, ArrayRef<f64> window, usize noverlap, usize nfft, StftRange range,
            MutArrayRef<f64> x_out, Allocator* alloc) {
    return istft_impl<f64, f64>(s, window, noverlap, nfft, range, IstftMethod::Wola, true,
                                x_out, nullptr, alloc);
}

Error istft(MatRef<c64> s, ArrayRef<f64> window, usize noverlap, usize nfft, StftRange range,
            IstftMethod method, bool conj_sym, MutArrayRef<c64> x_out, bool* is_real_out,
            Allocator* alloc) {
    return istft_impl<f64, c64>(s, window, noverlap, nfft, range, method, conj_sym, x_out,
                                is_real_out, alloc);
}

Error istft(MatRef<c32> s, ArrayRef<f32> window, usize noverlap, usize nfft, StftRange range,
            MutArrayRef<f32> x_out, Allocator* alloc) {
    return istft_impl<f32, f32>(s, window, noverlap, nfft, range, IstftMethod::Wola, true,
                                x_out, nullptr, alloc);
}

Result<ColaResult> iscola(ArrayRef<f64> window, usize noverlap, bool wola, Allocator* alloc) {
    const usize m = window.size();
    if (m == 0 || noverlap >= m) {
        return ErrorCode::InvalidArgument;
    }
    const usize hop = m - noverlap;
    const usize n_ovw = (m + hop - 1) / hop;
    const usize k_frames = n_ovw + 2;
    const usize l_tot = (k_frames - 1) * hop + m;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> s(l_tot, 0.0, scratch.allocator());
    for (usize k = 0; k < k_frames; ++k) {
        for (usize i = 0; i < m; ++i) {
            const f64 wi = window[i];
            s[k * hop + i] += wola ? (wi * wi) : wi;
        }
    }

    const usize stable_start = (n_ovw - 1) * hop;
    Array<f64> sorted(hop, 0.0, scratch.allocator());
    for (usize i = 0; i < hop; ++i) {
        sorted[i] = s[stable_start + i];
    }
    keel::sort(sorted);

    const f64 median =
        ((hop % 2) == 0) ? (0.5 * (sorted[hop / 2 - 1] + sorted[hop / 2])) : sorted[hop / 2];

    f64 max_dev = 0.0;
    for (usize i = 0; i < hop; ++i) {
        max_dev = keel::max(max_dev, keel::abs(s[stable_start + i] - median));
    }

    const f64 eps = Limits<f64>::kEpsilon;
    const f64 tol = 100.0 * as<f64>(n_ovw) * eps * keel::max(1.0, keel::abs(median));
    return ColaResult{keel::abs(median) > 0.0 && max_dev <= tol, median, max_dev};
}

} // namespace stem::signal
