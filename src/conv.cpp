#include "stem/signal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

constexpr usize conv_next_pow2(usize n) noexcept {
    if (n <= 1) return 1;
    usize p = 1;
    while (p < n) p <<= 1;
    return p;
}

bool should_use_fft_conv(usize na, usize nb) noexcept {
    if (na == 0 || nb == 0) return false;
    const f64 direct = as<f64>(na) * as<f64>(nb);
    const usize nfft = conv_next_pow2(na + nb - 1);
    const f64 fn = as<f64>(nfft < 2 ? 2 : nfft);
    const f64 fft_cost = 6.0 * as<f64>(nfft) * keel::log2(fn);
    return direct > fft_cost;
}

template <typename T>
Error conv_1d_direct_impl(ArrayRef<T> a, ArrayRef<T> b, MutArrayRef<T> out) noexcept {
    const usize na = a.size();
    const usize nb = b.size();
    if (na == 0 || nb == 0) {
        return Error::ok();
    }
    const usize nc = na + nb - 1;
    if (out.size() < nc) {
        return ErrorCode::InvalidArgument;
    }
    const T z{};
    for (usize k = 0; k < nc; ++k) {
        out[k] = z;
    }
    for (usize i = 0; i < na; ++i) {
        const T ai = a[i];
        for (usize j = 0; j < nb; ++j) {
            out[i + j] += ai * b[j];
        }
    }
    return Error::ok();
}

} // namespace

Error conv_1d(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out) noexcept {
    return conv_1d_direct_impl(a, b, out);
}

Error conv_1d(ArrayRef<f32> a, ArrayRef<f32> b, MutArrayRef<f32> out) noexcept {
    return conv_1d_direct_impl(a, b, out);
}

Error conv_1d(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<c64> out) noexcept {
    return conv_1d_direct_impl(a, b, out);
}

Error conv_1d(ArrayRef<c32> a, ArrayRef<c32> b, MutArrayRef<c32> out) noexcept {
    return conv_1d_direct_impl(a, b, out);
}

Error conv_2d(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out) noexcept {
    if (a.empty() || b.empty()) {
        return Error::ok();
    }
    const usize m = a.rows();
    const usize n = a.cols();
    const usize p = b.rows();
    const usize q = b.cols();
    const usize out_r = m + p - 1;
    const usize out_c = n + q - 1;
    if (out.rows() != out_r || out.cols() != out_c) {
        return ErrorCode::InvalidArgument;
    }
    const usize total = out_r * out_c;
    f64* out_ptr = out.data();
    const f64* a_ptr = a.data();
    const f64* b_ptr = b.data();
    for (usize idx = 0; idx < total; ++idx) {
        out_ptr[idx] = 0.0;
    }
    for (usize j = 0; j < q; ++j) {
        for (usize i = 0; i < p; ++i) {
            const f64 bij = b_ptr[j * p + i];
            if (bij == 0.0) continue;
            for (usize cc = 0; cc < n; ++cc) {
                const usize out_col = j + cc;
                for (usize rr = 0; rr < m; ++rr) {
                    out_ptr[out_col * out_r + (i + rr)] += a_ptr[cc * m + rr] * bij;
                }
            }
        }
    }
    return Error::ok();
}

Error conv_1d_auto(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out, Allocator* alloc) {
    const usize na = a.size();
    const usize nb = b.size();
    if (na == 0 || nb == 0) return Error::ok();
    const usize nc = na + nb - 1;
    if (out.size() < nc) return ErrorCode::InvalidArgument;
    if (!should_use_fft_conv(na, nb)) {
        return conv_1d(a, b, out);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize nfft = conv_next_pow2(nc);
    const usize nhalf = nfft / 2 + 1;
    Array<f64> ap(nfft, 0.0, scratch.allocator());
    Array<f64> bp(nfft, 0.0, scratch.allocator());
    for (usize i = 0; i < na; ++i) ap[i] = a[i];
    for (usize i = 0; i < nb; ++i) bp[i] = b[i];
    Array<c64> af(nhalf, c64(0.0, 0.0), scratch.allocator());
    Array<c64> bf(nhalf, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::rfft_1d(ap.as_ref(), af.as_mut_ref(), scratch.allocator()));
    KEEL_TRY(keel::fft::rfft_1d(bp.as_ref(), bf.as_mut_ref(), scratch.allocator()));
    for (usize k = 0; k < nhalf; ++k) af[k] *= bf[k];
    KEEL_TRY(keel::fft::irfft_1d(af.as_ref(), nfft, ap.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < nc; ++i) out[i] = ap[i];
    return Error::ok();
}

Error conv_1d_auto(ArrayRef<f32> a, ArrayRef<f32> b, MutArrayRef<f32> out, Allocator* alloc) {
    const usize na = a.size();
    const usize nb = b.size();
    if (na == 0 || nb == 0) return Error::ok();
    const usize nc = na + nb - 1;
    if (out.size() < nc) return ErrorCode::InvalidArgument;
    if (!should_use_fft_conv(na, nb)) {
        return conv_1d(a, b, out);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize nfft = conv_next_pow2(nc);
    const usize nhalf = nfft / 2 + 1;
    Array<f32> ap(nfft, 0.0f, scratch.allocator());
    Array<f32> bp(nfft, 0.0f, scratch.allocator());
    for (usize i = 0; i < na; ++i) ap[i] = a[i];
    for (usize i = 0; i < nb; ++i) bp[i] = b[i];
    Array<c32> af(nhalf, c32(0.0f, 0.0f), scratch.allocator());
    Array<c32> bf(nhalf, c32(0.0f, 0.0f), scratch.allocator());
    KEEL_TRY(keel::fft::rfft_1d(ap.as_ref(), af.as_mut_ref(), scratch.allocator()));
    KEEL_TRY(keel::fft::rfft_1d(bp.as_ref(), bf.as_mut_ref(), scratch.allocator()));
    for (usize k = 0; k < nhalf; ++k) af[k] *= bf[k];
    KEEL_TRY(keel::fft::irfft_1d(af.as_ref(), nfft, ap.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < nc; ++i) out[i] = ap[i];
    return Error::ok();
}

Error conv_1d_auto(ArrayRef<c64> a, ArrayRef<c64> b, MutArrayRef<c64> out, Allocator* alloc) {
    const usize na = a.size();
    const usize nb = b.size();
    if (na == 0 || nb == 0) return Error::ok();
    const usize nc = na + nb - 1;
    if (out.size() < nc) return ErrorCode::InvalidArgument;
    if (!should_use_fft_conv(na, nb)) {
        return conv_1d(a, b, out);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize nfft = conv_next_pow2(nc);
    Array<c64> af(nfft, c64(0.0, 0.0), scratch.allocator());
    Array<c64> bf(nfft, c64(0.0, 0.0), scratch.allocator());
    for (usize i = 0; i < na; ++i) af[i] = a[i];
    for (usize i = 0; i < nb; ++i) bf[i] = b[i];
    KEEL_TRY(keel::fft::fft_1d_inplace(af.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));
    KEEL_TRY(keel::fft::fft_1d_inplace(bf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));
    for (usize k = 0; k < nfft; ++k) af[k] *= bf[k];
    KEEL_TRY(keel::fft::ifft_1d_inplace(af.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                        scratch.allocator()));
    for (usize i = 0; i < nc; ++i) out[i] = af[i];
    return Error::ok();
}

Error conv_1d_auto(ArrayRef<c32> a, ArrayRef<c32> b, MutArrayRef<c32> out, Allocator* alloc) {
    const usize na = a.size();
    const usize nb = b.size();
    if (na == 0 || nb == 0) return Error::ok();
    const usize nc = na + nb - 1;
    if (out.size() < nc) return ErrorCode::InvalidArgument;
    if (!should_use_fft_conv(na, nb)) {
        return conv_1d(a, b, out);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize nfft = conv_next_pow2(nc);
    Array<c32> af(nfft, c32(0.0f, 0.0f), scratch.allocator());
    Array<c32> bf(nfft, c32(0.0f, 0.0f), scratch.allocator());
    for (usize i = 0; i < na; ++i) af[i] = a[i];
    for (usize i = 0; i < nb; ++i) bf[i] = b[i];
    KEEL_TRY(keel::fft::fft_1d_inplace(af.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));
    KEEL_TRY(keel::fft::fft_1d_inplace(bf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));
    for (usize k = 0; k < nfft; ++k) af[k] *= bf[k];
    KEEL_TRY(keel::fft::ifft_1d_inplace(af.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                        scratch.allocator()));
    for (usize i = 0; i < nc; ++i) out[i] = af[i];
    return Error::ok();
}

Error cconv(ArrayRef<f64> x, ArrayRef<f64> y, usize n, MutArrayRef<f64> out, Allocator* alloc) {
    const usize nx = x.size();
    const usize ny = y.size();
    if (n == 0) {
        n = (nx == 0 || ny == 0) ? 0 : (nx + ny - 1);
    }
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    for (usize k = 0; k < n; ++k) out[k] = 0.0;

    if (nx == 0 || ny == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    if (n >= nx + ny - 1) {
        const usize nfft = conv_next_pow2(n);
        const usize nhalf = nfft / 2 + 1;
        Array<f64> xp(nfft, 0.0, scratch.allocator());
        Array<f64> yp(nfft, 0.0, scratch.allocator());
        for (usize i = 0; i < nx; ++i) xp[i] = x[i];
        for (usize i = 0; i < ny; ++i) yp[i] = y[i];
        Array<c64> xf(nhalf, c64(0.0, 0.0), scratch.allocator());
        Array<c64> yf(nhalf, c64(0.0, 0.0), scratch.allocator());
        KEEL_TRY(keel::fft::rfft_1d(xp.as_ref(), xf.as_mut_ref(), scratch.allocator()));
        KEEL_TRY(keel::fft::rfft_1d(yp.as_ref(), yf.as_mut_ref(), scratch.allocator()));
        for (usize k = 0; k < nhalf; ++k) xf[k] *= yf[k];
        KEEL_TRY(keel::fft::irfft_1d(xf.as_ref(), nfft, xp.as_mut_ref(), scratch.allocator()));
        for (usize k = 0; k < n; ++k) out[k] = xp[k];
        return Error::ok();
    }

    Array<f64> xw(n, 0.0, scratch.allocator());
    Array<f64> yw(n, 0.0, scratch.allocator());
    for (usize i = 0; i < nx; ++i) xw[i % n] += x[i];
    for (usize j = 0; j < ny; ++j) yw[j % n] += y[j];

    if (n >= 64) {
        Array<c64> xf(n, c64(0.0, 0.0), scratch.allocator());
        Array<c64> yf(n, c64(0.0, 0.0), scratch.allocator());
        KEEL_TRY(keel::fft::fft_1d_real(xw.as_ref(), xf.as_mut_ref(), scratch.allocator()));
        KEEL_TRY(keel::fft::fft_1d_real(yw.as_ref(), yf.as_mut_ref(), scratch.allocator()));
        for (usize k = 0; k < n; ++k) xf[k] *= yf[k];
        KEEL_TRY(keel::fft::ifft_1d_inplace(xf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                            scratch.allocator()));
        for (usize k = 0; k < n; ++k) out[k] = xf[k].real();
        return Error::ok();
    }

    for (usize k = 0; k < n; ++k) {
        f64 s = 0.0;
        for (usize i = 0; i < n; ++i) {
            const usize j = (k + n - i) % n;
            s += xw[i] * yw[j];
        }
        out[k] = s;
    }
    return Error::ok();
}

Error cconv(ArrayRef<c64> x, ArrayRef<c64> y, usize n, MutArrayRef<c64> out, Allocator* alloc) {
    const usize nx = x.size();
    const usize ny = y.size();
    if (n == 0) {
        n = (nx == 0 || ny == 0) ? 0 : (nx + ny - 1);
    }
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    for (usize k = 0; k < n; ++k) out[k] = c64(0.0, 0.0);

    if (nx == 0 || ny == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    if (n >= nx + ny - 1) {
        const usize nfft = conv_next_pow2(n);
        Array<c64> xp(nfft, c64(0.0, 0.0), scratch.allocator());
        Array<c64> yp(nfft, c64(0.0, 0.0), scratch.allocator());
        for (usize i = 0; i < nx; ++i) xp[i] = x[i];
        for (usize i = 0; i < ny; ++i) yp[i] = y[i];
        KEEL_TRY(keel::fft::fft_1d_inplace(xp.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        KEEL_TRY(keel::fft::fft_1d_inplace(yp.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        for (usize k = 0; k < nfft; ++k) xp[k] *= yp[k];
        KEEL_TRY(keel::fft::ifft_1d_inplace(xp.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                            scratch.allocator()));
        for (usize k = 0; k < n; ++k) out[k] = xp[k];
        return Error::ok();
    }

    Array<c64> xw(n, c64(0.0, 0.0), scratch.allocator());
    Array<c64> yw(n, c64(0.0, 0.0), scratch.allocator());
    for (usize i = 0; i < nx; ++i) xw[i % n] += x[i];
    for (usize j = 0; j < ny; ++j) yw[j % n] += y[j];

    if (n >= 64) {
        KEEL_TRY(keel::fft::fft_1d_inplace(xw.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        KEEL_TRY(keel::fft::fft_1d_inplace(yw.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        for (usize k = 0; k < n; ++k) xw[k] *= yw[k];
        KEEL_TRY(keel::fft::ifft_1d_inplace(xw.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                            scratch.allocator()));
        for (usize k = 0; k < n; ++k) out[k] = xw[k];
        return Error::ok();
    }

    for (usize k = 0; k < n; ++k) {
        c64 s(0.0, 0.0);
        for (usize i = 0; i < n; ++i) {
            const usize j = (k + n - i) % n;
            s += xw[i] * yw[j];
        }
        out[k] = s;
    }
    return Error::ok();
}

Result<DeconvResult> deconv(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    const usize nb = b.size();
    const usize na = a.size();
    if (na == 0 || a[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    DeconvResult res{Array<f64>(alloc), Array<f64>(alloc)};
    if (na > nb) {
        res.q = Array<f64>(1, 0.0, alloc);
        res.r = Array<f64>(b, alloc);
        return res;
    }
    const usize nq = nb - na + 1;
    res.q = Array<f64>(nq, 0.0, alloc);
    res.r = Array<f64>(b, alloc);
    const f64 a0 = a[0];
    for (usize i = 0; i < nq; ++i) {
        const f64 qi = res.r[i] / a0;
        res.q[i] = qi;
        for (usize j = 0; j < na; ++j) {
            res.r[i + j] -= qi * a[j];
        }
    }
    return res;
}

Result<DeconvComplexResult> deconv(ArrayRef<c64> b, ArrayRef<c64> a, Allocator* alloc) {
    const usize nb = b.size();
    const usize na = a.size();
    if (na == 0 || a[0] == c64(0.0, 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    DeconvComplexResult res{Array<c64>(alloc), Array<c64>(alloc)};
    if (na > nb) {
        res.q = Array<c64>(1, c64(0.0, 0.0), alloc);
        res.r = Array<c64>(b, alloc);
        return res;
    }
    const usize nq = nb - na + 1;
    res.q = Array<c64>(nq, c64(0.0, 0.0), alloc);
    res.r = Array<c64>(b, alloc);
    const c64 a0 = a[0];
    for (usize i = 0; i < nq; ++i) {
        const c64 qi = res.r[i] / a0;
        res.q[i] = qi;
        for (usize j = 0; j < na; ++j) {
            res.r[i + j] -= qi * a[j];
        }
    }
    return res;
}

Error xcorr(ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> r_out, MutArrayRef<f64> lags_out,
            Allocator* alloc) {
    const usize nx = x.size();
    const usize ny = y.size();
    const usize max_len = keel::max(nx, ny);
    const usize nc = (max_len > 0) ? (2 * max_len - 1) : 0;
    if (r_out.size() < nc || (!lags_out.empty() && lags_out.size() < nc)) {
        return ErrorCode::InvalidArgument;
    }
    if (nc == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    if (should_use_fft_conv(nx, ny)) {
        const usize nfft = conv_next_pow2(nc);
        const usize nhalf = nfft / 2 + 1;
        Array<f64> xp(nfft, 0.0, scratch.allocator());
        Array<f64> yp(nfft, 0.0, scratch.allocator());
        for (usize i = 0; i < nx; ++i) xp[i] = x[i];
        for (usize i = 0; i < ny; ++i) yp[i] = y[i];
        Array<c64> xf(nhalf, c64(0.0, 0.0), scratch.allocator());
        Array<c64> yf(nhalf, c64(0.0, 0.0), scratch.allocator());
        KEEL_TRY(keel::fft::rfft_1d(xp.as_ref(), xf.as_mut_ref(), scratch.allocator()));
        KEEL_TRY(keel::fft::rfft_1d(yp.as_ref(), yf.as_mut_ref(), scratch.allocator()));
        for (usize k = 0; k < nhalf; ++k) xf[k] *= keel::conj(yf[k]);
        KEEL_TRY(keel::fft::irfft_1d(xf.as_ref(), nfft, xp.as_mut_ref(), scratch.allocator()));
        const usize neg_lags = max_len - 1;
        for (usize i = 0; i < neg_lags; ++i) r_out[i] = xp[nfft - neg_lags + i];
        for (usize i = 0; i <= neg_lags; ++i) r_out[neg_lags + i] = xp[i];
    } else {
        Array<f64> x_pad(max_len, 0.0, scratch.allocator());
        Array<f64> y_rev(max_len, 0.0, scratch.allocator());
        for (usize i = 0; i < nx; ++i) x_pad[i] = x[i];
        for (usize i = 0; i < max_len; ++i) {
            const usize y_idx = max_len - 1 - i;
            y_rev[i] = (y_idx < ny) ? y[y_idx] : 0.0;
        }
        KEEL_TRY(conv_1d(x_pad.as_ref(), y_rev.as_ref(), r_out.slice(0, nc)));
    }

    if (!lags_out.empty()) {
        const i64 lag_span = as<i64>(max_len) - 1;
        for (usize i = 0; i < nc; ++i) {
            lags_out[i] = as<f64>(as<i64>(i) - lag_span);
        }
    }
    return Error::ok();
}

Error xcorr(ArrayRef<c64> x, ArrayRef<c64> y, MutArrayRef<c64> r_out, MutArrayRef<f64> lags_out,
            Allocator* alloc) {
    const usize nx = x.size();
    const usize ny = y.size();
    const usize max_len = keel::max(nx, ny);
    const usize nc = (max_len > 0) ? (2 * max_len - 1) : 0;
    if (r_out.size() < nc || (!lags_out.empty() && lags_out.size() < nc)) {
        return ErrorCode::InvalidArgument;
    }
    if (nc == 0) return Error::ok();

    if (should_use_fft_conv(nx, ny)) {
        ArenaTemp scratch = keel::get_scratch(alloc);
        const usize nfft = conv_next_pow2(nc);
        Array<c64> fx(nfft, c64(0.0, 0.0), scratch.allocator());
        Array<c64> fy(nfft, c64(0.0, 0.0), scratch.allocator());
        for (usize i = 0; i < nx; ++i) fx[i] = x[i];
        for (usize i = 0; i < ny; ++i) fy[i] = y[i];
        KEEL_TRY(keel::fft::fft_1d_inplace(fx.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        KEEL_TRY(keel::fft::fft_1d_inplace(fy.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                           scratch.allocator()));
        for (usize k = 0; k < nfft; ++k) fx[k] *= keel::conj(fy[k]);
        KEEL_TRY(keel::fft::ifft_1d_inplace(fx.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                            scratch.allocator()));
        const usize neg_lags = max_len - 1;
        for (usize i = 0; i < neg_lags; ++i) r_out[i] = fx[nfft - neg_lags + i];
        for (usize i = 0; i <= neg_lags; ++i) r_out[neg_lags + i] = fx[i];
    } else {
        const i64 max_lag = as<i64>(max_len) - 1;
        for (i64 m = -max_lag; m <= max_lag; ++m) {
            c64 acc(0.0, 0.0);
            for (usize n = 0; n < max_len; ++n) {
                const i64 idx_x = as<i64>(n) + m;
                if (idx_x >= 0 && as<usize>(idx_x) < nx && n < ny) {
                    acc += x[as<usize>(idx_x)] * keel::conj(y[n]);
                }
            }
            r_out[as<usize>(m + max_lag)] = acc;
        }
    }
    if (!lags_out.empty()) {
        const i64 lag_span = as<i64>(max_len) - 1;
        for (usize i = 0; i < nc; ++i) {
            lags_out[i] = as<f64>(as<i64>(i) - lag_span);
        }
    }
    return Error::ok();
}

namespace {

[[nodiscard]] inline f64 sq_mag(f64 v) noexcept { return v * v; }
[[nodiscard]] inline f64 sq_mag(c64 v) noexcept { return keel::norm(v); }

template <typename T>
[[nodiscard]] Error xcorr_scaled_impl(ArrayRef<T> x, ArrayRef<T> y, i32 maxlag, XcorrScale scale,
                                      MutArrayRef<T> r_out, MutArrayRef<f64> lags_out,
                                      Allocator* alloc) {
    const usize nx = x.size();
    const usize ny = y.size();
    const usize out_len = xcov_length(nx, ny, maxlag);
    if (r_out.size() < out_len || (!lags_out.empty() && lags_out.size() < out_len)) {
        return ErrorCode::InvalidArgument;
    }
    if (out_len == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize n_max = keel::max(nx, ny);
    const usize nc = (n_max > 0) ? (2 * n_max - 1) : 0;
    Array<T> rfull(nc, T{}, scratch.allocator());
    KEEL_TRY(xcorr(x, y, rfull.as_mut_ref(), {}, scratch.allocator()));

    if (scale == XcorrScale::Biased) {
        const f64 inv = (n_max > 0) ? (1.0 / as<f64>(n_max)) : 0.0;
        for (usize i = 0; i < nc; ++i) {
            rfull[i] *= inv;
        }
    } else if (scale == XcorrScale::Unbiased) {
        const i64 full_lag = as<i64>(n_max) - 1;
        for (usize i = 0; i < nc; ++i) {
            const i64 lag = as<i64>(i) - full_lag;
            const i64 abs_lag = (lag < 0) ? -lag : lag;
            const f64 div = as<f64>(as<i64>(n_max) - abs_lag);
            rfull[i] = (div > 0.0) ? (rfull[i] * (1.0 / div)) : T{};
        }
    } else if (scale == XcorrScale::Coeff) {
        f64 c0x = 0.0;
        f64 c0y = 0.0;
        for (usize i = 0; i < nx; ++i) c0x += sq_mag(x[i]);
        for (usize i = 0; i < ny; ++i) c0y += sq_mag(y[i]);
        const f64 denom = keel::sqrt(c0x * c0y);
        if (denom > 0.0) {
            const f64 inv = 1.0 / denom;
            for (usize i = 0; i < nc; ++i) {
                rfull[i] *= inv;
            }
        } else {
            for (usize i = 0; i < nc; ++i) {
                rfull[i] = T{};
            }
        }
    }

    const i32 full_max_lag = (n_max > 0) ? (as<i32>(n_max) - 1) : 0;
    const i32 use_maxlag = (maxlag < 0) ? full_max_lag : maxlag;
    for (i32 m = -use_maxlag; m <= use_maxlag; ++m) {
        const i32 src = full_max_lag + m;
        const usize dst = as<usize>(m + use_maxlag);
        if (!lags_out.empty()) {
            lags_out[dst] = as<f64>(m);
        }
        r_out[dst] = (src >= 0 && as<usize>(src) < nc) ? rfull[as<usize>(src)] : T{};
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error xcov_impl(ArrayRef<T> x, ArrayRef<T> y, i32 maxlag, XcorrScale scale,
                              MutArrayRef<T> c_out, MutArrayRef<f64> lags_out,
                              Allocator* alloc) {
    const usize nx = x.size();
    const usize ny = y.size();
    const usize out_len = xcov_length(nx, ny, maxlag);
    if (c_out.size() < out_len || (!lags_out.empty() && lags_out.size() < out_len)) {
        return ErrorCode::InvalidArgument;
    }
    if (out_len == 0) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> xc(nx, T{}, scratch.allocator());
    Array<T> yc(ny, T{}, scratch.allocator());
    if (nx > 0) {
        T s{};
        for (usize i = 0; i < nx; ++i) s += x[i];
        const T m = s / as<f64>(nx);
        for (usize i = 0; i < nx; ++i) xc[i] = x[i] - m;
    }
    if (ny > 0) {
        T s{};
        for (usize i = 0; i < ny; ++i) s += y[i];
        const T m = s / as<f64>(ny);
        for (usize i = 0; i < ny; ++i) yc[i] = y[i] - m;
    }
    return xcorr_scaled_impl<T>(xc.as_ref(), yc.as_ref(), maxlag, scale, c_out, lags_out,
                                scratch.allocator());
}

} // namespace

Error xcorr(ArrayRef<f64> x, ArrayRef<f64> y, i32 maxlag, XcorrScale scale, MutArrayRef<f64> r_out,
            MutArrayRef<f64> lags_out, Allocator* alloc) {
    return xcorr_scaled_impl<f64>(x, y, maxlag, scale, r_out, lags_out, alloc);
}

Error xcorr(ArrayRef<c64> x, ArrayRef<c64> y, i32 maxlag, XcorrScale scale, MutArrayRef<c64> r_out,
            MutArrayRef<f64> lags_out, Allocator* alloc) {
    return xcorr_scaled_impl<c64>(x, y, maxlag, scale, r_out, lags_out, alloc);
}

Error xcov(ArrayRef<f64> x, ArrayRef<f64> y, i32 maxlag, XcorrScale scale, MutArrayRef<f64> c_out,
           MutArrayRef<f64> lags_out, Allocator* alloc) {
    return xcov_impl<f64>(x, y, maxlag, scale, c_out, lags_out, alloc);
}

Error xcov(ArrayRef<c64> x, ArrayRef<c64> y, i32 maxlag, XcorrScale scale, MutArrayRef<c64> c_out,
           MutArrayRef<f64> lags_out, Allocator* alloc) {
    return xcov_impl<c64>(x, y, maxlag, scale, c_out, lags_out, alloc);
}

Error xcorr2(MatRef<f64> a, MatRef<f64> b, MutMatRef<f64> out, Allocator* alloc) {
    if (a.empty() || b.empty()) return Error::ok();
    const usize ra = a.rows();
    const usize ca = a.cols();
    const usize rb = b.rows();
    const usize cb = b.cols();
    const usize r_out = ra + rb - 1;
    const usize c_out = ca + cb - 1;
    if (out.rows() != r_out || out.cols() != c_out) {
        return ErrorCode::InvalidArgument;
    }
    const usize cells_out = r_out * c_out;
    const f64* a_ptr = a.data();
    const f64* b_ptr = b.data();
    f64* out_ptr = out.data();

    const f64 cells_direct = as<f64>(ra) * as<f64>(ca) * as<f64>(rb) * as<f64>(cb);
    if (cells_direct > 8192.0 && cells_out >= 64) {
        ArenaTemp scratch = keel::get_scratch(alloc);
        Array<f64> pa(cells_out, 0.0, scratch.allocator());
        Array<f64> pb(cells_out, 0.0, scratch.allocator());
        for (usize j = 0; j < ca; ++j) {
            for (usize i = 0; i < ra; ++i) {
                pa[j * r_out + i] = a_ptr[j * ra + i];
            }
        }
        for (usize j = 0; j < cb; ++j) {
            for (usize i = 0; i < rb; ++i) {
                pb[j * r_out + i] = b_ptr[(cb - 1 - j) * rb + (rb - 1 - i)];
            }
        }
        const usize half_rows = r_out / 2 + 1;
        const usize half_cells = half_rows * c_out;
        Array<c64> fa(half_cells, c64(0.0, 0.0), scratch.allocator());
        Array<c64> fb(half_cells, c64(0.0, 0.0), scratch.allocator());
        KEEL_TRY(keel::fft::rfft_2d(MatRef<f64>(pa.as_ref(), r_out, c_out),
                                    MutMatRef<c64>(fa.as_mut_ref(), half_rows, c_out),
                                    scratch.allocator()));
        KEEL_TRY(keel::fft::rfft_2d(MatRef<f64>(pb.as_ref(), r_out, c_out),
                                    MutMatRef<c64>(fb.as_mut_ref(), half_rows, c_out),
                                    scratch.allocator()));
        for (usize k = 0; k < half_cells; ++k) fa[k] *= fb[k];
        KEEL_TRY(keel::fft::irfft_2d(MatRef<c64>(fa.as_ref(), half_rows, c_out), out,
                                     scratch.allocator()));
        return Error::ok();
    }

    for (usize k = 0; k < cells_out; ++k) out_ptr[k] = 0.0;
    for (usize i = 0; i < ra; ++i) {
        for (usize j = 0; j < ca; ++j) {
            const f64 av = a_ptr[j * ra + i];
            if (av == 0.0) continue;
            for (usize p = 0; p < rb; ++p) {
                const i64 kr = as<i64>(i) - as<i64>(p) + as<i64>(rb) - 1;
                if (kr < 0 || kr >= as<i64>(r_out)) continue;
                for (usize q = 0; q < cb; ++q) {
                    const i64 kc = as<i64>(j) - as<i64>(q) + as<i64>(cb) - 1;
                    if (kc < 0 || kc >= as<i64>(c_out)) continue;
                    out_ptr[as<usize>(kc) * r_out + as<usize>(kr)] += av * b_ptr[q * rb + p];
                }
            }
        }
    }
    return Error::ok();
}

Error xcorr2(MatRef<c64> a, MatRef<c64> b, MutMatRef<c64> out) noexcept {
    if (a.empty() || b.empty()) return Error::ok();
    const usize ra = a.rows();
    const usize ca = a.cols();
    const usize rb = b.rows();
    const usize cb = b.cols();
    const usize r_out = ra + rb - 1;
    const usize c_out = ca + cb - 1;
    if (out.rows() != r_out || out.cols() != c_out) {
        return ErrorCode::InvalidArgument;
    }
    const usize cells_out = r_out * c_out;
    const c64* a_ptr = a.data();
    const c64* b_ptr = b.data();
    c64* out_ptr = out.data();
    for (usize k = 0; k < cells_out; ++k) out_ptr[k] = c64(0.0, 0.0);
    for (usize i = 0; i < ra; ++i) {
        for (usize j = 0; j < ca; ++j) {
            const c64 av = a_ptr[j * ra + i];
            if (av == c64(0.0, 0.0)) continue;
            for (usize p = 0; p < rb; ++p) {
                const i64 kr = as<i64>(i) - as<i64>(p) + as<i64>(rb) - 1;
                if (kr < 0 || kr >= as<i64>(r_out)) continue;
                for (usize q = 0; q < cb; ++q) {
                    const i64 kc = as<i64>(j) - as<i64>(q) + as<i64>(cb) - 1;
                    if (kc < 0 || kc >= as<i64>(c_out)) continue;
                    out_ptr[as<usize>(kc) * r_out + as<usize>(kr)] +=
                        av * keel::conj(b_ptr[q * rb + p]);
                }
            }
        }
    }
    return Error::ok();
}

Result<i64> finddelay(ArrayRef<f64> x, ArrayRef<f64> y, i64 max_lag, Allocator* alloc) {
    const usize max_len = keel::max(x.size(), y.size());
    if (max_len == 0) {
        return i64{0};
    }
    const usize nc = 2 * max_len - 1;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> c(nc, 0.0, scratch.allocator());
    Array<f64> lags(nc, 0.0, scratch.allocator());
    KEEL_TRY(xcorr(x, y, c.as_mut_ref(), lags.as_mut_ref(), scratch.allocator()));

    i64 best_lag = 0;
    f64 best_mag = -1.0;
    for (usize i = 0; i < nc; ++i) {
        const i64 lag = as<i64>(lags[i]);
        if (max_lag > 0 && keel::abs(lag) > max_lag) continue;
        const f64 mag = keel::abs(c[i]);
        if (keel::is_finite(mag) && mag > best_mag) {
            best_mag = mag;
            best_lag = lag;
        }
    }
    return -best_lag;
}

namespace {

template <typename T>
Error conv_1d_shaped_impl(ArrayRef<T> a, ArrayRef<T> b, ConvShape shape, MutArrayRef<T> out,
                          Allocator* alloc) {
    const usize na = a.size();
    const usize nb = b.size();
    const usize out_len = conv_1d_shaped_len(na, nb, shape);
    if (out.size() < out_len) return ErrorCode::InvalidArgument;
    if (out_len == 0u) return Error::ok();
    const usize nfull = na + nb - 1u;
    if (shape == ConvShape::Full) {
        return conv_1d_auto(a, b, out, alloc);
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> full(nfull, T{}, scratch.allocator());
    KEEL_TRY(conv_1d_auto(a, b, full.as_mut_ref(), scratch.allocator()));
    usize start = 0u;
    if (shape == ConvShape::Same) {
        start = nb / 2u;
    } else if (shape == ConvShape::Valid) {
        start = keel::min(na, nb) - 1u;
    }
    keel::copy_n(full.data() + start, out_len, out.data());
    return Error::ok();
}

template <typename T>
Error conv_2d_shaped_impl(MatRef<T> a, MatRef<T> b, ConvShape shape, MutMatRef<T> out,
                          Allocator* alloc) {
    const usize m = a.rows(), n = a.cols();
    const usize p = b.rows(), q = b.cols();
    usize out_r = 0u, out_c = 0u;
    conv_2d_shaped_dims(m, n, p, q, shape, out_r, out_c);
    if (out.rows() != out_r || out.cols() != out_c) return ErrorCode::InvalidArgument;
    if (out_r == 0u || out_c == 0u) return Error::ok();

    const usize full_r = m + p - 1u;
    const usize full_c = n + q - 1u;
    const T* a_ptr = a.data();
    const T* b_ptr = b.data();

    auto run_full = [&](T* full_ptr) {
        keel::fill_n(full_ptr, full_r * full_c, T{});
        for (usize j = 0u; j < q; ++j) {
            for (usize i = 0u; i < p; ++i) {
                const T bij = b_ptr[j * p + i];
                if (bij == T{}) continue;
                for (usize cc = 0u; cc < n; ++cc) {
                    T* dcol = full_ptr + (j + cc) * full_r + i;
                    const T* scol = a_ptr + cc * m;
                    for (usize rr = 0u; rr < m; ++rr) {
                        dcol[rr] += scol[rr] * bij;
                    }
                }
            }
        }
    };

    if (shape == ConvShape::Full) {
        run_full(out.data());
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> full(full_r * full_c, T{}, scratch.allocator());
    run_full(full.data());
    const usize r0 = (shape == ConvShape::Same) ? (p / 2u) : (p - 1u);
    const usize c0 = (shape == ConvShape::Same) ? (q / 2u) : (q - 1u);
    T* od = out.data();
    for (usize cc = 0u; cc < out_c; ++cc) {
        const T* scol = full.data() + (cc + c0) * full_r + r0;
        T* dcol = od + cc * out_r;
        keel::copy_n(scol, out_r, dcol);
    }
    return Error::ok();
}

template <typename T>
Error conv_2d_separable_impl(ArrayRef<T> hcol, ArrayRef<T> hrow, MatRef<T> a,
                             ConvShape shape, MutMatRef<T> out, Allocator* alloc) {
    const usize m = a.rows(), n = a.cols();
    const usize p = hcol.size(), q = hrow.size();
    usize out_r = 0u, out_c = 0u;
    conv_2d_shaped_dims(m, n, p, q, shape, out_r, out_c);
    if (out.rows() != out_r || out.cols() != out_c) return ErrorCode::InvalidArgument;
    if (out_r == 0u || out_c == 0u) return Error::ok();

    const usize r0 = (shape == ConvShape::Same) ? (p / 2u) : ((shape == ConvShape::Valid) ? (p - 1u) : 0u);
    const usize c0 = (shape == ConvShape::Same) ? (q / 2u) : ((shape == ConvShape::Valid) ? (q - 1u) : 0u);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> tmp = Array<T>::uninit(out_r * n, scratch.allocator());
    const T* a_ptr = a.data();
    const T* hc = hcol.data();
    const T* hr = hrow.data();
    T* t_ptr = tmp.data();

    for (usize cc = 0u; cc < n; ++cc) {
        T* tcol = t_ptr + cc * out_r;
        keel::fill_n(tcol, out_r, T{});
        const T* acol = a_ptr + cc * m;
        for (usize i = 0u; i < p; ++i) {
            const T hi = hc[i];
            if (hi == T{} || i >= out_r + r0) continue;
            const usize rr_lo = (r0 > i) ? (r0 - i) : 0u;
            const usize rr_hi = keel::min(m, out_r + r0 - i);
            if (rr_lo >= rr_hi) continue;
            const usize dst_off = rr_lo + i - r0;
            const T* scol = acol + rr_lo;
            const usize span = rr_hi - rr_lo;
            for (usize k = 0u; k < span; ++k) {
                tcol[dst_off + k] += scol[k] * hi;
            }
        }
    }

    T* od = out.data();
    for (usize oc = 0u; oc < out_c; ++oc) {
        T* dcol = od + oc * out_r;
        keel::fill_n(dcol, out_r, T{});
        for (usize j = 0u; j < q; ++j) {
            const T hj = hr[j];
            if (hj == T{} || oc + c0 < j) continue;
            const usize cc = oc + c0 - j;
            if (cc >= n) continue;
            const T* tcol = t_ptr + cc * out_r;
            for (usize r = 0u; r < out_r; ++r) {
                dcol[r] += tcol[r] * hj;
            }
        }
    }
    return Error::ok();
}

template <typename T>
Error filter_2d_impl(MatRef<T> h, MatRef<T> x, ConvShape shape, MutMatRef<T> out,
                     Allocator* alloc) {
    const usize p = h.rows(), q = h.cols();
    if (p == 0u || q == 0u || x.empty()) return conv_2d_shaped_impl(x, h, shape, out, alloc);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> hf(p * q, T{}, scratch.allocator());
    const T* src = h.data();
    for (usize j = 0u; j < q; ++j) {
        for (usize i = 0u; i < p; ++i) {
            hf[j * p + i] = src[(q - 1u - j) * p + (p - 1u - i)];
        }
    }
    return conv_2d_shaped_impl(x, MatRef<T>(hf.as_ref(), p, q), shape, out, scratch.allocator());
}

template <typename Elem>
Error conv_3d_shaped_impl(VolRef<Elem> a, VolRef<Elem> b, ConvShape shape,
                          MutVolRef<Elem> out) noexcept {
    const usize M = a.extent(0), N = a.extent(1), Mp = a.extent(2);
    const usize P = b.extent(0), Q = b.extent(1), Pp = b.extent(2);
    usize dstR = 0u, dstC = 0u, dstP = 0u;
    conv_3d_shaped_dims(M, N, Mp, P, Q, Pp, shape, dstR, dstC, dstP);
    if (out.extent(0) != dstR || out.extent(1) != dstC || out.extent(2) != dstP) {
        return ErrorCode::InvalidArgument;
    }
    if (dstR == 0u || dstC == 0u || dstP == 0u) return Error::ok();

    usize offR = 0u, offC = 0u, offP = 0u;
    if (shape == ConvShape::Same) {
        offR = P / 2u; offC = Q / 2u; offP = Pp / 2u;
    } else if (shape == ConvShape::Valid) {
        offR = P - 1u; offC = Q - 1u; offP = Pp - 1u;
    }

    Elem* out_ptr = out.data();
    const Elem* Ad = a.data();
    const Elem* Bd = b.data();
    const usize pageStrideOut = dstR * dstC;
    const usize pageStrideA = M * N;
    const usize pageStrideB = P * Q;

    for (usize op = 0u; op < dstP; ++op) {
        Elem* dstPage = out_ptr + op * pageStrideOut;
        const usize fp = op + offP;
        const usize bpMin = (fp >= Mp) ? (fp - Mp + 1u) : 0u;
        const usize bpMax = keel::min(fp + 1u, Pp);
        for (usize oc = 0u; oc < dstC; ++oc) {
            Elem* dstCol = dstPage + oc * dstR;
            keel::fill_n(dstCol, dstR, Elem{0});
            const usize fc = oc + offC;
            const usize bjMin = (fc >= N) ? (fc - N + 1u) : 0u;
            const usize bjMax = keel::min(fc + 1u, Q);
            for (usize bp = bpMin; bp < bpMax; ++bp) {
                const Elem* aPage = Ad + (fp - bp) * pageStrideA;
                const Elem* bPage = Bd + bp * pageStrideB;
                for (usize bj = bjMin; bj < bjMax; ++bj) {
                    const Elem* aCol = aPage + (fc - bj) * M;
                    const Elem* bCol = bPage + bj * P;
                    for (usize bi = 0u; bi < P; ++bi) {
                        const Elem bv = bCol[bi];
                        if (bv == Elem{0}) continue;
                        const usize orMin = (bi > offR) ? (bi - offR) : 0u;
                        const usize orMax = (M + bi > offR) ? keel::min(dstR, M + bi - offR) : 0u;
                        if (orMin >= orMax) continue;
                        const usize lenR = orMax - orMin;
                        const Elem* srcPtr = aCol + (orMin + offR - bi);
                        Elem* dstPtr = dstCol + orMin;
                        for (usize k = 0u; k < lenR; ++k) {
                            dstPtr[k] += srcPtr[k] * bv;
                        }
                    }
                }
            }
        }
    }
    return Error::ok();
}

} // namespace

Error conv_1d_shaped(ArrayRef<f64> a, ArrayRef<f64> b, ConvShape shape, MutArrayRef<f64> out,
                     Allocator* alloc) {
    return conv_1d_shaped_impl(a, b, shape, out, alloc);
}

Error conv_1d_shaped(ArrayRef<c64> a, ArrayRef<c64> b, ConvShape shape, MutArrayRef<c64> out,
                     Allocator* alloc) {
    return conv_1d_shaped_impl(a, b, shape, out, alloc);
}

Error conv_2d_shaped(MatRef<f64> a, MatRef<f64> b, ConvShape shape, MutMatRef<f64> out,
                     Allocator* alloc) {
    return conv_2d_shaped_impl(a, b, shape, out, alloc);
}

Error conv_2d_shaped(MatRef<c64> a, MatRef<c64> b, ConvShape shape, MutMatRef<c64> out,
                     Allocator* alloc) {
    return conv_2d_shaped_impl(a, b, shape, out, alloc);
}

Error conv_2d_separable(ArrayRef<f64> hcol, ArrayRef<f64> hrow, MatRef<f64> a, ConvShape shape,
                        MutMatRef<f64> out, Allocator* alloc) {
    return conv_2d_separable_impl(hcol, hrow, a, shape, out, alloc);
}

Error conv_2d_separable(ArrayRef<c64> hcol, ArrayRef<c64> hrow, MatRef<c64> a, ConvShape shape,
                        MutMatRef<c64> out, Allocator* alloc) {
    return conv_2d_separable_impl(hcol, hrow, a, shape, out, alloc);
}

Error filter_2d(MatRef<f64> h, MatRef<f64> x, ConvShape shape, MutMatRef<f64> out,
                Allocator* alloc) {
    return filter_2d_impl(h, x, shape, out, alloc);
}

Error filter_2d(MatRef<c64> h, MatRef<c64> x, ConvShape shape, MutMatRef<c64> out,
                Allocator* alloc) {
    return filter_2d_impl(h, x, shape, out, alloc);
}

Error conv_3d_shaped(VolRef<f64> a, VolRef<f64> b, ConvShape shape, MutVolRef<f64> out) noexcept {
    return conv_3d_shaped_impl(a, b, shape, out);
}

Error conv_3d_shaped(VolRef<f32> a, VolRef<f32> b, ConvShape shape, MutVolRef<f32> out) noexcept {
    return conv_3d_shaped_impl(a, b, shape, out);
}

Error conv_nd_output_shape(ArrayRef<usize> sa, ArrayRef<usize> sb, ConvShape shape,
                           MutArrayRef<usize> out, bool* out_empty) noexcept {
    const usize ndu = sa.size();
    if (ndu == 0u || sb.size() != ndu || out.size() != ndu) return ErrorCode::InvalidArgument;
    bool empty = false;
    for (usize d = 0u; d < ndu; ++d) {
        if (sa[d] == 0u || sb[d] == 0u) {
            out[d] = 0u;
            empty = true;
            continue;
        }
        if (shape == ConvShape::Full) {
            out[d] = sa[d] + sb[d] - 1u;
        } else if (shape == ConvShape::Same) {
            out[d] = sa[d];
        } else {
            if (sa[d] < sb[d]) {
                out[d] = 0u;
                empty = true;
            } else {
                out[d] = sa[d] - sb[d] + 1u;
            }
        }
    }
    if (out_empty) *out_empty = empty;
    return Error::ok();
}

Error conv_nd_shaped(ArrayRef<f64> a, ArrayRef<usize> sa, ArrayRef<f64> b, ArrayRef<usize> sb,
                     ConvShape shape, MutArrayRef<f64> out, Allocator* alloc) {
    const usize ndu = sa.size();
    if (ndu == 0u || sb.size() != ndu) return ErrorCode::InvalidArgument;
    if (ndu == 1u) return conv_1d_shaped(a, b, shape, out, alloc);
    if (ndu == 2u) {
        usize outR = 0u, outC = 0u;
        conv_2d_shaped_dims(sa[0], sa[1], sb[0], sb[1], shape, outR, outC);
        return conv_2d_shaped(MatRef<f64>(a, sa[0], sa[1]), MatRef<f64>(b, sb[0], sb[1]), shape,
                              MutMatRef<f64>(out, outR, outC), alloc);
    }
    if (ndu == 3u) {
        usize outR = 0u, outC = 0u, outP = 0u;
        conv_3d_shaped_dims(sa[0], sa[1], sa[2], sb[0], sb[1], sb[2], shape, outR, outC, outP);
        return conv_3d_shaped(VolRef<f64>(a, sa[0], sa[1], sa[2]),
                              VolRef<f64>(b, sb[0], sb[1], sb[2]), shape,
                              MutVolRef<f64>(out, outR, outC, outP));
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> sout(ndu, 1u, scratch.allocator());
    bool is_empty = false;
    KEEL_TRY(conv_nd_output_shape(sa, sb, shape, sout.as_mut_ref(), &is_empty));
    if (is_empty) return Error::ok();

    Array<usize> off(ndu, 0u, scratch.allocator());
    usize totalOut = 1u;
    for (usize d = 0u; d < ndu; ++d) {
        if (shape == ConvShape::Same) {
            off[d] = sb[d] / 2u;
        } else if (shape == ConvShape::Valid) {
            off[d] = sb[d] - 1u;
        }
        totalOut *= sout[d];
    }
    if (out.size() < totalOut) return ErrorCode::InvalidArgument;

    Array<usize> strideA(ndu, 1u, scratch.allocator());
    for (usize d = 1u; d < ndu; ++d) strideA[d] = strideA[d - 1u] * sa[d - 1u];

    struct KernelTap {
        usize bi;
        f64 bv;
        usize coordOffset;
    };
    const usize nb = b.size();
    Array<KernelTap> taps(scratch.allocator());
    taps.reserve(nb);
    Array<usize> tapCoords(nb * (ndu - 1u), 0u, scratch.allocator());
    usize tapIdx = 0u;
    for (usize ib = 0u; ib < nb; ++ib) {
        const f64 bv = b[ib];
        if (bv == 0.0) continue;
        usize tmpB = ib;
        const usize bi = tmpB % sb[0];
        tmpB /= sb[0];
        const usize cBase = tapIdx * (ndu - 1u);
        for (usize d = 1u; d < ndu; ++d) {
            tapCoords[cBase + (d - 1u)] = tmpB % sb[d];
            tmpB /= sb[d];
        }
        taps.push_back(KernelTap{bi, bv, cBase});
        ++tapIdx;
    }

    f64* dst = out.data();
    const f64* Ad = a.data();
    const usize dstR = sout[0];
    const usize M0 = sa[0];
    const usize offR = off[0];
    const usize nCols = totalOut / dstR;
    const usize nTaps = taps.size();
    Array<usize> fullOuter(ndu, 0u, scratch.allocator());

    for (usize col = 0u; col < nCols; ++col) {
        f64* dstCol = dst + col * dstR;
        keel::fill_n(dstCol, dstR, 0.0);
        usize tmp = col;
        for (usize d = 1u; d < ndu; ++d) {
            const usize oc = tmp % sout[d];
            tmp /= sout[d];
            fullOuter[d] = oc + off[d];
        }
        for (usize t = 0u; t < nTaps; ++t) {
            const KernelTap& tap = taps[t];
            const usize* bc = tapCoords.data() + tap.coordOffset;
            bool inBounds = true;
            usize aBase = 0u;
            for (usize d = 1u; d < ndu; ++d) {
                const usize fd = fullOuter[d];
                const usize bd = bc[d - 1u];
                if (fd < bd || fd - bd >= sa[d]) {
                    inBounds = false;
                    break;
                }
                aBase += (fd - bd) * strideA[d];
            }
            if (!inBounds) continue;
            const usize bi = tap.bi;
            const usize orMin = (bi > offR) ? (bi - offR) : 0u;
            const usize orMax = (M0 + bi > offR) ? keel::min(dstR, M0 + bi - offR) : 0u;
            if (orMin >= orMax) continue;
            const usize lenR = orMax - orMin;
            const f64* srcCol = Ad + aBase + (orMin + offR - bi);
            f64* dstSlice = dstCol + orMin;
            const f64 bv = tap.bv;
            for (usize k = 0u; k < lenR; ++k) {
                dstSlice[k] += srcCol[k] * bv;
            }
        }
    }
    return Error::ok();
}

} // namespace stem::signal
