#include "stem/signal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

Error hilbert(ArrayRef<f64> x, MutArrayRef<c64> out, Allocator* alloc) {
    const usize n = x.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }
    MutArrayRef<c64> buf = out.slice(0, n);
    KEEL_TRY(keel::fft::fft_1d_real(x, buf, alloc));

    for (usize i = 1; i < (n + 1) / 2; ++i) {
        buf[i] *= 2.0;
    }
    for (usize i = n / 2 + 1; i < n; ++i) {
        buf[i] = c64(0.0, 0.0);
    }

    KEEL_TRY(keel::fft::ifft_1d_inplace(buf, keel::fft::FftNormalization::Backward, alloc));
    return Error::ok();
}

Error hilbert(ArrayRef<f32> x, MutArrayRef<c32> out, Allocator* alloc) {
    const usize n = x.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }
    MutArrayRef<c32> buf = out.slice(0, n);
    KEEL_TRY(keel::fft::fft_1d_real(x, buf, alloc));

    for (usize i = 1; i < (n + 1) / 2; ++i) {
        buf[i] *= 2.0f;
    }
    for (usize i = n / 2 + 1; i < n; ++i) {
        buf[i] = c32(0.0f, 0.0f);
    }

    KEEL_TRY(keel::fft::ifft_1d_inplace(buf, keel::fft::FftNormalization::Backward, alloc));
    return Error::ok();
}

Error envelope_analytic(ArrayRef<f64> x, MutArrayRef<f64> upper, MutArrayRef<f64> lower,
                        Allocator* alloc) {
    const usize n = x.size();
    if (upper.size() < n || (!lower.empty() && lower.size() < n)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }

    f64 mean = 0.0;
    for (usize i = 0; i < n; ++i) {
        mean += x[i];
    }
    mean /= as<f64>(n);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> xc(n, 0.0, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        xc[i] = x[i] - mean;
    }
    Array<c64> h(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(hilbert(xc.as_ref(), h.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        const f64 a = keel::abs(h[i]);
        upper[i] = mean + a;
        if (!lower.empty()) {
            lower[i] = mean - a;
        }
    }
    return Error::ok();
}

Error envelope_fir(ArrayRef<f64> x, usize n_taps, MutArrayRef<f64> upper, MutArrayRef<f64> lower,
                   Allocator* alloc) {
    const usize n = x.size();
    if (n_taps == 0 || upper.size() < n || (!lower.empty() && lower.size() < n)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }

    f64 mean = 0.0;
    for (usize i = 0; i < n; ++i) {
        mean += x[i];
    }
    mean /= as<f64>(n);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> xc(n, 0.0, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        xc[i] = x[i] - mean;
    }

    Array<f64> kw(n_taps, 0.0, scratch.allocator());
    KEEL_TRY(kaiser(8.0, kw.as_mut_ref()));

    Array<c64> filt(n_taps, c64(0.0, 0.0), scratch.allocator());
    f64 norm_re = 0.0;
    for (usize k = 0; k < n_taps; ++k) {
        const f64 t = 0.5 * (as<f64>(k) - 0.5 * (as<f64>(n_taps) - 1.0));
        const f64 s = (keel::abs(t) < 1e-15) ? 1.0 : (keel::sin(kPi * t) / (kPi * t));
        const f64 w = kw[k];
        const c64 h(s * w * keel::cos(kPi * t), s * w * keel::sin(kPi * t));
        filt[k] = h;
        norm_re += h.real();
    }
    const f64 inv_norm = 1.0 / norm_re;
    for (usize k = 0; k < n_taps; ++k) {
        filt[k] *= inv_norm;
    }

    const usize pad = n_taps / 2;
    for (usize i = 0; i < n; ++i) {
        c64 acc(0.0, 0.0);
        for (usize k = 0; k < n_taps; ++k) {
            const i64 src = as<i64>(i) + as<i64>(pad) - as<i64>(k);
            if (src >= 0 && as<usize>(src) < n) {
                acc += filt[k] * xc[as<usize>(src)];
            }
        }
        const f64 a = keel::abs(acc);
        upper[i] = mean + a;
        if (!lower.empty()) {
            lower[i] = mean - a;
        }
    }
    return Error::ok();
}

Error envelope_rms(ArrayRef<f64> x, usize window_len, MutArrayRef<f64> upper,
                   MutArrayRef<f64> lower) noexcept {
    const usize n = x.size();
    if (window_len == 0 || upper.size() < n || (!lower.empty() && lower.size() < n)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }

    f64 mean = 0.0;
    for (usize i = 0; i < n; ++i) {
        mean += x[i];
    }
    mean /= as<f64>(n);

    const i64 left = as<i64>(window_len / 2);
    const i64 right = as<i64>(window_len - 1) - left;
    for (usize i = 0; i < n; ++i) {
        const i64 lo = keel::max(i64{0}, as<i64>(i) - left);
        const i64 hi = keel::min(as<i64>(n) - 1, as<i64>(i) + right);
        f64 s = 0.0;
        i64 cnt = 0;
        for (i64 j = lo; j <= hi; ++j) {
            const f64 d = x[as<usize>(j)] - mean;
            s += d * d;
            ++cnt;
        }
        const f64 a = keel::sqrt(s / as<f64>(cnt));
        upper[i] = mean + a;
        if (!lower.empty()) {
            lower[i] = mean - a;
        }
    }
    return Error::ok();
}

} // namespace stem::signal
