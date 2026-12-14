#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"
#include "stem/interp.h"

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

    const i64 left = as<i64>((window_len - 1u) / 2u);
    const i64 right = as<i64>(window_len / 2u);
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

namespace {

Array<usize> findpeaks_mindist_idx(ArrayRef<f64> x, usize min_dist, Allocator* alloc) {
    const usize n = x.size();
    Array<usize> peaks(alloc);
    if (n < 3u) return peaks;
    Array<usize> cand(alloc);
    for (usize i = 1u; i + 1u < n; ++i) {
        if (x[i] > x[i - 1u] && x[i] > x[i + 1u]) cand.push_back(i);
    }
    if (cand.empty()) return peaks;
    if (min_dist <= 1u) {
        peaks.assign(cand);
        return peaks;
    }
    Array<usize> order = cand.clone(alloc);
    keel::sort(order, [&](usize a, usize b) noexcept { return x[a] > x[b]; });
    Array<u8> accepted(n, u8{0}, alloc);
    for (usize idx : order) {
        bool ok = true;
        const i64 lo = as<i64>(idx) - as<i64>(min_dist);
        const i64 hi = as<i64>(idx) + as<i64>(min_dist);
        const i64 j_start = keel::max(i64{0}, lo);
        const i64 j_end = keel::min(as<i64>(n) - 1, hi);
        for (i64 j = j_start; j <= j_end; ++j) {
            if (accepted[as<usize>(j)] != 0u) {
                ok = false;
                break;
            }
        }
        if (ok) accepted[idx] = 1u;
    }
    for (usize i = 0u; i < n; ++i) {
        if (accepted[i] != 0u) peaks.push_back(i);
    }
    return peaks;
}

Error build_peak_envelope_one(ArrayRef<f64> sig, usize min_dist, MutArrayRef<f64> out,
                              Allocator* scratch_alloc) {
    const usize n = sig.size();
    if (n == 0u) return Error::ok();
    if (n == 1u) {
        out[0] = sig[0];
        return Error::ok();
    }
    Array<usize> peaks(scratch_alloc);
    if (n > min_dist + 1u) {
        peaks = findpeaks_mindist_idx(sig, min_dist, scratch_alloc);
    }
    Array<usize> locs(scratch_alloc);
    if (peaks.size() < 2u) {
        Array<usize> draft(scratch_alloc);
        draft.push_back(0u);
        for (usize p : peaks) draft.push_back(p);
        draft.push_back(n - 1u);
        for (usize l : draft) {
            if (locs.empty() || locs[locs.size() - 1u] != l) locs.push_back(l);
        }
    } else {
        locs.assign(peaks);
    }
    if (locs.size() == 3u) {
        const f64 x1 = as<f64>(locs[0] + 1u);
        const f64 x2 = as<f64>(locs[1] + 1u);
        const f64 x3 = as<f64>(locs[2] + 1u);
        const f64 y1 = sig[locs[0]];
        const f64 y2 = sig[locs[1]];
        const f64 y3 = sig[locs[2]];
        const f64 det = (x1 - x2) * (x1 - x3) * (x2 - x3);
        const f64 a = (y1 * (x2 - x3) - y2 * (x1 - x3) + y3 * (x1 - x2)) / det;
        const f64 b = (y1 * (x3 * x3 - x2 * x2) - y2 * (x3 * x3 - x1 * x1) +
                       y3 * (x2 * x2 - x1 * x1)) / det;
        const f64 c = (y1 * (x2 * x2 * x3 - x2 * x3 * x3) - y2 * (x1 * x1 * x3 - x1 * x3 * x3) +
                       y3 * (x1 * x1 * x2 - x1 * x2 * x2)) / det;
        for (usize i = 0u; i < n; ++i) {
            const f64 xi = as<f64>(i + 1u);
            out[i] = a * xi * xi + b * xi + c;
        }
        return Error::ok();
    }
    Array<f64> x_loc(locs.size(), 0.0, scratch_alloc);
    Array<f64> y_loc(locs.size(), 0.0, scratch_alloc);
    Array<f64> xq(n, 0.0, scratch_alloc);
    for (usize i = 0u; i < locs.size(); ++i) {
        x_loc[i] = as<f64>(locs[i] + 1u);
        y_loc[i] = sig[locs[i]];
    }
    for (usize i = 0u; i < n; ++i) {
        xq[i] = as<f64>(i + 1u);
    }
    stem::interp::Interp1Options iopts;
    iopts.method = stem::interp::Interp1Method::Spline;
    return stem::interp::interp1(x_loc.as_ref(), y_loc.as_ref(), xq.as_ref(), iopts,
                                 out.slice(0u, n), scratch_alloc);
}

} // namespace

Error envelope_peak(ArrayRef<f64> x, usize min_dist, MutArrayRef<f64> upper, MutArrayRef<f64> lower,
                    Allocator* alloc) {
    const usize n = x.size();
    if (upper.size() < n || (!lower.empty() && lower.size() < n)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0u) return Error::ok();
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY(build_peak_envelope_one(x, min_dist, upper, scratch.allocator()));
    if (!lower.empty()) {
        Array<f64> neg(n, 0.0, scratch.allocator());
        for (usize i = 0u; i < n; ++i) neg[i] = -x[i];
        KEEL_TRY(build_peak_envelope_one(neg.as_ref(), min_dist, lower, scratch.allocator()));
        for (usize i = 0u; i < n; ++i) lower[i] = -lower[i];
    }
    return Error::ok();
}

} // namespace stem::signal
