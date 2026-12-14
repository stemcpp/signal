#include "stem/signal.h"
#include "stem/interp.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

struct PsdPair {
    Array<f64> pxx;
    Array<f64> f;
};

Error compute_psd_rect(ArrayRef<f64> x, f64 fs, PsdPair& out, Allocator* alloc) {
    const usize n = x.size();
    const f64 eff_fs = (fs > 0.0) ? fs : kTau;
    const usize nbins = (n > 0) ? (n / 2 + 1) : 0;
    out.pxx = Array<f64>(nbins, 0.0, alloc);
    out.f = Array<f64>(nbins, 0.0, alloc);
    if (n == 0) return Error::ok();
    return periodogram(x, {}, n, eff_fs, out.pxx.as_mut_ref(), out.f.as_mut_ref(), alloc);
}

f64 rect_width(ArrayRef<f64> f, usize i) noexcept {
    const usize n = f.size();
    if (n < 2u) return 0.0;
    if (i == 0u) return f[1] - f[0];
    if (i + 1u == n) return f[n - 1u] - f[n - 2u];
    return 0.5 * (f[i + 1u] - f[i - 1u]);
}

bool validate_freq_vec(ArrayRef<f64> f) noexcept {
    const usize n = f.size();
    if (n < 2u) return false;
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_finite(f[i])) return false;
        if (i > 0u && !(f[i] > f[i - 1u])) return false;
    }
    return true;
}

bool validate_freq_band(ArrayRef<f64> f, Optional<f64> f_lo, Optional<f64> f_hi) noexcept {
    if (f_lo.has_value() != f_hi.has_value()) return false;
    if (!f_lo.has_value()) return true;
    const f64 lo = *f_lo;
    const f64 hi = *f_hi;
    return keel::is_finite(lo) && keel::is_finite(hi) && lo < hi &&
           lo >= f[0] && hi <= f[f.size() - 1u];
}

struct CumPower {
    Array<f64> edges;
    Array<f64> cum;

    CumPower(ArrayRef<f64> pxx, ArrayRef<f64> f, Allocator* alloc)
        : edges(pxx.size() + 1u, 0.0, alloc), cum(pxx.size() + 1u, 0.0, alloc) {
        const usize n = pxx.size();
        edges[0] = f[0] - 0.5 * (f[1] - f[0]);
        for (usize i = 1u; i < n; ++i) edges[i] = 0.5 * (f[i - 1u] + f[i]);
        edges[n] = f[n - 1u] + 0.5 * (f[n - 1u] - f[n - 2u]);
        cum[0] = 0.0;
        for (usize i = 0u; i < n; ++i) {
            cum[i + 1u] = cum[i] + pxx[i] * (edges[i + 1u] - edges[i]);
        }
    }

    f64 total() const noexcept { return cum.empty() ? 0.0 : cum[cum.size() - 1u]; }

    f64 interp_cum(f64 fq) const noexcept {
        const usize n1 = edges.size();
        if (n1 < 2u) return 0.0;
        if (fq <= edges[0]) return cum[0];
        if (fq >= edges[n1 - 1u]) return cum[n1 - 1u];
        usize lo = 0u;
        usize hi = n1 - 1u;
        while (lo + 1u < hi) {
            const usize mid = lo + (hi - lo) / 2u;
            if (edges[mid] <= fq) lo = mid;
            else hi = mid;
        }
        const f64 de = edges[lo + 1u] - edges[lo];
        const f64 t = (de > 0.0) ? ((fq - edges[lo]) / de) : 0.0;
        return cum[lo] + t * (cum[lo + 1u] - cum[lo]);
    }

    f64 inv_cum(f64 target) const noexcept {
        const usize n1 = edges.size();
        if (n1 < 2u) return 0.0;
        if (target <= cum[0]) return edges[0];
        if (target >= cum[n1 - 1u]) return edges[n1 - 1u];
        for (usize i = 1u; i < n1; ++i) {
            if (cum[i] >= target) {
                const f64 dc = cum[i] - cum[i - 1u];
                const f64 t = (dc > 0.0) ? ((target - cum[i - 1u]) / dc) : 0.0;
                return edges[i - 1u] + t * (edges[i] - edges[i - 1u]);
            }
        }
        return edges[n1 - 1u];
    }
};

f64 integrate_rect_full(ArrayRef<f64> p, ArrayRef<f64> f) noexcept {
    const usize n = p.size();
    if (n < 2) return 0.0;
    f64 total = 0.0;
    for (usize i = 0; i < n; ++i) total += p[i] * rect_width(f, i);
    return total;
}

f64 integrate_rect_band(ArrayRef<f64> p, ArrayRef<f64> f, f64 f_lo, f64 f_hi) noexcept {
    const usize n = p.size();
    if (n < 2) return 0.0;
    if (f_lo > f_hi) keel::swap(f_lo, f_hi);
    usize idx1 = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (f[i] <= f_lo) idx1 = i;
        else break;
    }
    usize idx2 = n - 1u;
    for (usize i = 0u; i < n; ++i) {
        if (f[i] >= f_hi) {
            idx2 = i;
            break;
        }
    }
    if (idx2 < idx1) idx2 = idx1;
    f64 total = 0.0;
    for (usize i = idx1; i <= idx2; ++i) total += p[i] * rect_width(f, i);
    return total;
}

struct PsdMoments {
    f64 sum_p = 0.0;
    f64 mean = 0.0;
    f64 var = 0.0;
    f64 m3 = 0.0;
    f64 m4 = 0.0;
};

PsdMoments compute_psd_moments(ArrayRef<f64> p, ArrayRef<f64> f) noexcept {
    f64 sum_p = 0.0;
    for (usize i = 0; i < p.size(); ++i) sum_p += p[i];
    if (sum_p <= 0.0) return {};
    f64 mean = 0.0;
    for (usize i = 0; i < p.size(); ++i) mean += f[i] * p[i];
    mean /= sum_p;
    f64 var = 0.0;
    f64 m3 = 0.0;
    f64 m4 = 0.0;
    for (usize i = 0; i < p.size(); ++i) {
        const f64 d = f[i] - mean;
        const f64 d2 = d * d;
        var += d2 * p[i];
        m3 += d2 * d * p[i];
        m4 += d2 * d2 * p[i];
    }
    return {sum_p, mean, var / sum_p, m3 / sum_p, m4 / sum_p};
}

struct ToneInfo {
    f64 power = 0.0;
    f64 freq = 0.0;
    isize i_l = -1;
    isize i_r = -1;
};

ToneInfo get_tone_from_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                           isize fixed_idx, Optional<f64> f_target) noexcept {
    const f64 qnan = Limits<f64>::quiet_nan();
    const usize n = pxx.size();
    if (n < 2u) return {qnan, qnan, -1, -1};

    usize idx_tone = 0u;
    if (f_target.has_value()) {
        usize nearest = 0u;
        f64 best_d = keel::abs(f[0] - *f_target);
        for (usize i = 1u; i < n; ++i) {
            const f64 d = keel::abs(f[i] - *f_target);
            if (d < best_d) {
                best_d = d;
                nearest = i;
            }
        }
        const usize lo = (nearest > 0u) ? (nearest - 1u) : 0u;
        const usize hi = keel::min(n - 1u, nearest + 1u);
        bool found = false;
        f64 best_p = -Limits<f64>::infinity();
        for (usize k = lo; k <= hi; ++k) {
            if (!keel::is_nan(pxx[k]) && (!found || pxx[k] > best_p)) {
                best_p = pxx[k];
                idx_tone = k;
                found = true;
            }
        }
        if (!found) return {qnan, qnan, -1, -1};
    } else {
        if (fixed_idx < 0 || as<usize>(fixed_idx) >= n) return {qnan, qnan, -1, -1};
        idx_tone = as<usize>(fixed_idx);
        if (keel::is_nan(pxx[idx_tone])) return {qnan, qnan, -1, -1};
    }

    isize i_l = as<isize>(idx_tone) - 1;
    while (i_l >= 0 && !keel::is_nan(pxx[as<usize>(i_l)]) &&
           pxx[as<usize>(i_l)] <= pxx[as<usize>(i_l + 1)]) {
        --i_l;
    }
    ++i_l;

    isize i_r = as<isize>(idx_tone) + 1;
    while (i_r < as<isize>(n) && !keel::is_nan(pxx[as<usize>(i_r)]) &&
           pxx[as<usize>(i_r - 1)] >= pxx[as<usize>(i_r)]) {
        ++i_r;
    }
    --i_r;

    f64 power = 0.0;
    f64 f_num = 0.0;
    if (i_l < i_r) {
        const usize len = as<usize>(i_r - i_l + 1);
        const ArrayRef<f64> f_sub(f.data() + as<usize>(i_l), len);
        for (usize k = 0u; k < len; ++k) {
            const usize idx = as<usize>(i_l) + k;
            const f64 dp = pxx[idx] * rect_width(f_sub, k);
            power += dp;
            f_num += f[idx] * dp;
        }
    } else {
        const f64 df = (f[n - 1u] - f[0]) / as<f64>(n - 1u);
        power = pxx[as<usize>(i_r)] * df;
        f_num = f[as<usize>(i_r)] * power;
    }
    f64 f_est = (power > 0.0) ? (f_num / power) : f[idx_tone];
    if (rbw.has_value() && power < (*rbw) * pxx[idx_tone]) {
        power = (*rbw) * pxx[idx_tone];
        f_est = f[idx_tone];
    }
    return {power, f_est, i_l, i_r};
}

f64 compute_noise_power(ArrayRef<f64> p_rem, ArrayRef<f64> pxx_in, ArrayRef<f64> f,
                        Allocator* scratch_alloc) {
    const usize n = p_rem.size();
    Array<f64> vals(scratch_alloc);
    vals.reserve(n);
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_nan(p_rem[i])) vals.push_back(p_rem[i]);
    }
    f64 med = 0.0;
    if (!vals.empty()) {
        keel::sort(vals);
        const usize m = vals.size();
        med = ((m & 1u) != 0u) ? vals[m / 2u] : (0.5 * (vals[m / 2u - 1u] + vals[m / 2u]));
    }
    f64 total = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = keel::is_nan(p_rem[i]) ? keel::min(pxx_in[i], med) : p_rem[i];
        total += v * rect_width(f, i);
    }
    return total;
}

Error compute_distortion_psd(ArrayRef<f64> x, f64 fs, PsdPair& out, f64& rbw_out,
                             Allocator* alloc) {
    const usize n = x.size();
    if (n < 2u) return ErrorCode::InvalidArgument;
    const f64 fs_eff = (fs > 0.0) ? fs : 1.0;
    ArenaTemp scratch = keel::get_scratch(alloc);
    f64 mean_x = 0.0;
    for (usize i = 0u; i < n; ++i) mean_x += x[i];
    mean_x /= as<f64>(n);
    Array<f64> x0(n, 0.0, scratch.allocator());
    for (usize i = 0u; i < n; ++i) x0[i] = x[i] - mean_x;
    Array<f64> win(n, 0.0, scratch.allocator());
    KEEL_TRY(kaiser(38.0, win.as_mut_ref()));
    KEEL_TRY_ASSIGN(rbw_out, enbw(win.as_ref(), fs_eff));
    const usize nbins = n / 2u + 1u;
    out.pxx = Array<f64>(nbins, 0.0, alloc);
    out.f = Array<f64>(nbins, 0.0, alloc);
    return periodogram(x0.as_ref(), win.as_ref(), n, fs_eff,
                       out.pxx.as_mut_ref(), out.f.as_mut_ref(), scratch.allocator());
}

struct DistortionSetup {
    Array<f64> p_work;
    Array<f64> p_rem;
    ToneInfo fund;
};

Result<DistortionSetup> prepare_distortion(ArrayRef<f64> pxx_in, ArrayRef<f64> f,
                                           Optional<f64> rbw, Allocator* alloc) {
    const usize n = pxx_in.size();
    if (pxx_in.size() != f.size() || !validate_freq_vec(f)) return ErrorCode::InvalidArgument;
    if (rbw.has_value() && (!keel::is_finite(*rbw) || !(*rbw > 0.0))) {
        return ErrorCode::InvalidArgument;
    }
    const f64 qnan = Limits<f64>::quiet_nan();
    Array<f64> p_work(pxx_in, alloc);
    if (f[0] == 0.0) {
        ArenaTemp scratch = keel::get_scratch(alloc);
        Array<f64> p_dc(pxx_in, scratch.allocator());
        p_dc[0] *= 2.0;
        const ToneInfo dc = get_tone_from_psd(p_dc.as_ref(), f, rbw, -1, 0.0);
        if (dc.i_l >= 0) {
            for (isize k = dc.i_l; k <= dc.i_r; ++k) p_work[as<usize>(k)] = qnan;
        }
    }

    bool found = false;
    usize i_fund = 0u;
    f64 best_p = -Limits<f64>::infinity();
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_nan(p_work[i]) && (!found || p_work[i] > best_p)) {
            best_p = p_work[i];
            i_fund = i;
            found = true;
        }
    }
    if (!found) return ErrorCode::InvalidArgument;

    const ToneInfo fund = get_tone_from_psd(p_work.as_ref(), f, rbw, as<isize>(i_fund), kNullOpt);
    Array<f64> p_rem(p_work.as_ref(), alloc);
    if (fund.i_l >= 0) {
        for (isize k = fund.i_l; k <= fund.i_r; ++k) p_rem[as<usize>(k)] = qnan;
    }
    return DistortionSetup{keel::move(p_work), keel::move(p_rem), fund};
}

inline f64 safe_db(f64 num, f64 den) noexcept {
    if (num <= 0.0 || den <= 0.0) return Limits<f64>::quiet_nan();
    return 10.0 * keel::log10(num / den);
}

f64 leakage_to_overlap_ratio(f64 leakage) noexcept {
    static constexpr f64 kTable[21] = {
        0.83872, 0.83390,  0.82868, 0.82290, 0.81662, 0.80962, 0.80178,
        0.79290, 0.78298,  0.77140, 0.758072, 0.74220, 0.72306, 0.69930,
        0.66912, 0.62876,  0.57164, 0.48362, 0.33120, 0.08660, 0.0,
    };
    const f64 clamped = keel::max(0.0, keel::min(1.0, leakage));
    const f64 pos = clamped * 20.0;
    const usize idx = keel::min<usize>(19, as<usize>(keel::floor(pos)));
    const f64 frac = pos - as<f64>(idx);
    return kTable[idx] * (1.0 - frac) + kTable[idx + 1] * frac;
}

f64 kaiser_enbw_factor(f64 beta, Allocator* scratch_alloc) {
    if (beta <= 0.0) return 1.0;
    constexpr usize kRefLen = 1000;
    Array<f64> w(kRefLen, 0.0, scratch_alloc);
    KEEL_ASSERT(kaiser(beta, w.as_mut_ref()).is_ok());
    f64 sum_w = 0.0;
    f64 sum_w2 = 0.0;
    for (usize i = 0; i < kRefLen; ++i) {
        sum_w += w[i];
        sum_w2 += w[i] * w[i];
    }
    return (sum_w > 0.0) ? (as<f64>(kRefLen) * sum_w2 / (sum_w * sum_w)) : 1.0;
}

Array<f64> normalized_kaiser(usize len, f64 beta, Allocator* alloc) {
    Array<f64> out(len, 0.0, alloc);
    if (len == 0) return out;
    if (len == 1) {
        out[0] = 1.0;
        return out;
    }
    KEEL_ASSERT(kaiser(beta, out.as_mut_ref()).is_ok());
    f64 sum_w = 0.0;
    for (usize i = 0; i < len; ++i) sum_w += out[i];
    const f64 inv = (sum_w > 0.0) ? (1.0 / sum_w) : (1.0 / as<f64>(len));
    for (usize i = 0; i < len; ++i) out[i] *= inv;
    return out;
}

template <typename T>
Error eval_segments_czt_power(ArrayRef<T> segs, usize len, usize n_segs, usize n_f, c64 w, c64 a,
                              f64 scale, f64* power_out, Allocator* scratch_alloc) {
    if (n_segs == 0 || len == 0) return Error::ok();
    if (len == 1) {
        for (usize s = 0; s < n_segs; ++s) {
            f64 p0 = 0.0;
            if constexpr (IsSame<T, c64>) {
                p0 = scale * keel::norm(segs[s]);
            } else {
                p0 = scale * segs[s] * segs[s];
            }
            for (usize k = 0; k < n_f; ++k) power_out[s * n_f + k] = p0;
        }
        return Error::ok();
    }
    Array<c64> x_out(n_f * n_segs, c64(0.0, 0.0), scratch_alloc);
    KEEL_TRY(czt_batch(MatRef<T>(segs, len, n_segs), n_f, w, a,
                       MutMatRef<c64>(x_out.as_mut_ref(), n_f, n_segs), scratch_alloc));
    for (usize s = 0; s < n_segs; ++s) {
        for (usize k = 0; k < n_f; ++k) {
            power_out[s * n_f + k] = scale * keel::norm(x_out[s * n_f + k]);
        }
    }
    return Error::ok();
}

template <typename T>
Result<PspectrumResult> pspectrum_impl(MatRef<T> x, bool is_complex, const PspectrumOptions& opts,
                                       Allocator* alloc) {
    if (x.empty() || x.rows() < 2) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_samples = x.rows();
    const usize n_channels = x.cols();
    const T* x_ptr = x.data();

    if (!keel::is_finite(opts.leakage) || opts.leakage < 0.0 || opts.leakage > 1.0) {
        return ErrorCode::InvalidArgument;
    }
    if (!keel::is_finite(opts.overlap_percent) || opts.overlap_percent >= 100.0 ||
        (opts.overlap_percent < 0.0 && opts.overlap_percent != -1.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (!keel::is_finite(opts.time_resolution) && opts.time_resolution != 0.0) {
        return ErrorCode::InvalidArgument;
    }
    if (!keel::is_finite(opts.fs) || opts.fs <= 0.0) {
        return ErrorCode::InvalidArgument;
    }

    const f64 fs = opts.fs;
    const f64 beta = 40.0 * (1.0 - opts.leakage);
    const f64 r = (opts.overlap_percent >= 0.0) ? (opts.overlap_percent / 100.0)
                                                : leakage_to_overlap_ratio(opts.leakage);

    bool two_sided = opts.two_sided.has_value() ? opts.two_sided.value() : is_complex;
    f64 fmin = two_sided ? (-0.5 * fs) : 0.0;
    f64 fmax = 0.5 * fs;
    if (!keel::is_nan(opts.fmin) && !keel::is_nan(opts.fmax)) {
        if (opts.fmin >= opts.fmax || opts.fmin < -0.5 * fs - 1e-12 ||
            opts.fmax > 0.5 * fs + 1e-12) {
            return ErrorCode::InvalidArgument;
        }
        fmin = opts.fmin;
        fmax = opts.fmax;
        if (fmin < 0.0) two_sided = true;
    }

    const bool is_spec = (opts.mode == PspectrumMode::Spectrogram);
    const usize n_f = is_spec ? 1024 : 4096;
    const f64 scale = two_sided ? 1.0 : 2.0;

    PspectrumResult out{Array<f64>(alloc), n_f, 0, Array<f64>(n_f, 0.0, alloc), Array<f64>(alloc)};
    for (usize k = 0; k < n_f; ++k) {
        out.f[k] = fmin + (fmax - fmin) * as<f64>(k) / as<f64>(n_f - 1);
    }

    const c64 a_pt = keel::polar(1.0, kTau * fmin / fs);
    const c64 w_step = keel::polar(1.0, -kTau * (fmax - fmin) / (as<f64>(n_f - 1) * fs));

    ArenaTemp scratch = keel::get_scratch(alloc);

    if (is_spec) {
        if (n_channels > 1) return ErrorCode::InvalidArgument;
        usize wlen = 0;
        if (opts.time_resolution > 0.0) {
            wlen = keel::min(n_samples,
                             as<usize>(keel::max(1.0, keel::round(opts.time_resolution * fs))));
        } else {
            usize d_div = 2;
            if (n_samples >= 64) {
                const i32 exp2 = as<i32>(keel::floor(keel::log2(as<f64>(n_samples)))) - 7;
                if (exp2 <= 3) {
                    d_div = 8;
                } else if (exp2 >= 7) {
                    d_div = 128;
                } else {
                    d_div = usize{1} << as<usize>(exp2);
                }
            }
            wlen = (n_samples + d_div - 1) / d_div;
        }
        wlen = keel::max<usize>(1, keel::min(n_samples, wlen));
        usize nov = as<usize>(keel::floor(r * as<f64>(wlen)));
        if (nov >= wlen) nov = wlen - 1;
        const usize hop = keel::max<usize>(1, wlen - nov);
        const usize n_t = (n_samples > wlen) ? ((n_samples - wlen + hop - 1) / hop + 1) : 1;

        out.n_cols = n_t;
        out.p = Array<f64>(n_f * n_t, 0.0, alloc);
        out.t = Array<f64>(n_t, 0.0, alloc);
        const f64 time_step_scale = opts.is_norm_freq ? 1.0 : (1.0 / fs);
        for (usize m = 0; m < n_t; ++m) {
            out.t[m] = opts.t0 + (0.5 * as<f64>(wlen) + as<f64>(m * hop)) * time_step_scale;
        }

        const usize last_start = (n_t - 1) * hop;
        const usize last_len = n_samples - last_start;
        const usize n_full = (last_len == wlen) ? n_t : (n_t - 1);

        if (n_full > 0) {
            const Array<f64> w_full = normalized_kaiser(wlen, beta, scratch.allocator());
            Array<T> seg_mat(wlen * n_full, T{}, scratch.allocator());
            for (usize m = 0; m < n_full; ++m) {
                const usize s = m * hop;
                for (usize i = 0; i < wlen; ++i) {
                    seg_mat[m * wlen + i] = x_ptr[s + i] * w_full[i];
                }
            }
            KEEL_TRY(eval_segments_czt_power<T>(seg_mat.as_ref(), wlen, n_full, n_f, w_step, a_pt,
                                                scale, out.p.data(), scratch.allocator()));
        }

        if (n_full < n_t) {
            const Array<f64> w_last = normalized_kaiser(last_len, beta, scratch.allocator());
            Array<T> seg_last(last_len, T{}, scratch.allocator());
            for (usize i = 0; i < last_len; ++i) {
                seg_last[i] = x_ptr[last_start + i] * w_last[i];
            }
            KEEL_TRY(eval_segments_czt_power<T>(seg_last.as_ref(), last_len, 1, n_f, w_step, a_pt,
                                                scale, out.p.data() + n_full * n_f,
                                                scratch.allocator()));
        }
        return out;
    }

    // Power mode
    usize wlen = 0;
    if (opts.time_resolution > 0.0) {
        wlen = keel::min(n_samples,
                         as<usize>(keel::max(1.0, keel::round(opts.time_resolution * fs))));
    } else {
        const usize target =
            as<usize>(keel::ceil(1024.0 * kaiser_enbw_factor(beta, scratch.allocator())));
        wlen = keel::min(n_samples, keel::max<usize>(2, target));
    }
    wlen = keel::max<usize>(1, keel::min(n_samples, wlen));
    usize nov = as<usize>(keel::floor(r * as<f64>(wlen)));
    if (nov >= wlen) nov = wlen - 1;
    const usize hop = keel::max<usize>(1, wlen - nov);
    const usize n_t = (n_samples > wlen) ? ((n_samples - wlen + hop - 1) / hop + 1) : 1;

    const Array<f64> w_full = normalized_kaiser(wlen, beta, scratch.allocator());
    Array<usize> starts(n_t, usize{0}, scratch.allocator());
    if (n_t > 1) {
        for (usize m = 0; m < n_t; ++m) {
            starts[m] = as<usize>(
                keel::round_i64(as<f64>(m) * as<f64>(n_samples - wlen) / as<f64>(n_t - 1)));
        }
    }

    out.n_cols = n_channels;
    out.p = Array<f64>(n_f * n_channels, 0.0, alloc);
    Array<f64> seg_pow(n_f * n_t, 0.0, scratch.allocator());
    Array<T> seg_mat(wlen * n_t, T{}, scratch.allocator());

    for (usize ch = 0; ch < n_channels; ++ch) {
        const T* col = x_ptr + ch * n_samples;
        for (usize m = 0; m < n_t; ++m) {
            const usize s = starts[m];
            for (usize i = 0; i < wlen; ++i) {
                seg_mat[m * wlen + i] = col[s + i] * w_full[i];
            }
        }
        KEEL_TRY(eval_segments_czt_power<T>(seg_mat.as_ref(), wlen, n_t, n_f, w_step, a_pt, scale,
                                            seg_pow.data(), scratch.allocator()));
        const f64 inv_nt = 1.0 / as<f64>(n_t);
        for (usize k = 0; k < n_f; ++k) {
            f64 acc = 0.0;
            for (usize m = 0; m < n_t; ++m) acc += seg_pow[m * n_f + k];
            out.p[ch * n_f + k] = acc * inv_nt;
        }
    }
    return out;
}

} // namespace

Result<f64> bandpower_psd(ArrayRef<f64> pxx, ArrayRef<f64> f) noexcept {
    const usize n = pxx.size();
    if (f.size() != n || n < 2) return ErrorCode::InvalidArgument;
    return integrate_rect_full(pxx, f);
}

Result<f64> bandpower_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, f64 f_lo, f64 f_hi) noexcept {
    const usize n = pxx.size();
    if (f.size() != n || n < 2 || !keel::is_finite(f_lo) || !keel::is_finite(f_hi)) {
        return ErrorCode::InvalidArgument;
    }
    if (f_lo <= f[0] && f_hi >= f[n - 1]) {
        return integrate_rect_full(pxx, f);
    }
    return integrate_rect_band(pxx, f, f_lo, f_hi);
}

Error bandpower_cols(MatRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize r = x.rows();
    const usize c = x.cols();
    if (out.size() != c) return ErrorCode::InvalidArgument;
    for (usize j = 0u; j < c; ++j) {
        const f64* col = x.data() + j * r;
        f64 s = 0.0;
        for (usize i = 0u; i < r; ++i) s += col[i] * col[i];
        out[j] = (r > 0u) ? (s / as<f64>(r)) : 0.0;
    }
    return Error::ok();
}

Error bandpower_cols(MatRef<c64> x, MutArrayRef<f64> out) noexcept {
    const usize r = x.rows();
    const usize c = x.cols();
    if (out.size() != c) return ErrorCode::InvalidArgument;
    for (usize j = 0u; j < c; ++j) {
        const c64* col = x.data() + j * r;
        f64 s = 0.0;
        for (usize i = 0u; i < r; ++i) s += keel::norm(col[i]);
        out[j] = (r > 0u) ? (s / as<f64>(r)) : 0.0;
    }
    return Error::ok();
}

Error bandpower_time_cols(MatRef<f64> x, f64 fs, f64 f_lo, f64 f_hi, MutArrayRef<f64> out,
                          Allocator* alloc) {
    const usize n = x.rows();
    const usize c = x.cols();
    if (n < 2u || out.size() != c) return ErrorCode::InvalidArgument;
    const f64 eff_fs = (fs > 0.0) ? fs : kTau;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> win(n, 0.0, scratch.allocator());
    hamming(win.as_mut_ref());
    const usize nbins = n / 2u + 1u;
    Array<f64> pxx(nbins, 0.0, scratch.allocator());
    Array<f64> f(nbins, 0.0, scratch.allocator());
    for (usize j = 0u; j < c; ++j) {
        ArrayRef<f64> col(x.data() + j * n, n);
        KEEL_TRY(periodogram(col, win.as_ref(), n, eff_fs, pxx.as_mut_ref(), f.as_mut_ref(),
                             scratch.allocator()));
        out[j] = integrate_rect_band(pxx.as_ref(), f.as_ref(), f_lo, f_hi);
    }
    return Error::ok();
}

Error bandpower_time_cols(MatRef<c64> x, f64 fs, f64 f_lo, f64 f_hi, MutArrayRef<f64> out,
                          Allocator* alloc) {
    const usize n = x.rows();
    const usize c = x.cols();
    if (n < 2u || out.size() != c) return ErrorCode::InvalidArgument;
    const f64 eff_fs = (fs > 0.0) ? fs : kTau;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> win(n, 0.0, scratch.allocator());
    hamming(win.as_mut_ref());
    Array<f64> pxx(n, 0.0, scratch.allocator());
    Array<f64> f(n, 0.0, scratch.allocator());
    for (usize j = 0u; j < c; ++j) {
        ArrayRef<c64> col(x.data() + j * n, n);
        KEEL_TRY(periodogram(col, win.as_ref(), n, eff_fs, pxx.as_mut_ref(), f.as_mut_ref(),
                             scratch.allocator()));
        out[j] = integrate_rect_band(pxx.as_ref(), f.as_ref(), f_lo, f_hi);
    }
    return Error::ok();
}

Error bandpower_psd_cols(MatRef<f64> pxx, ArrayRef<f64> f, Optional<f64> f_lo, Optional<f64> f_hi,
                         MutArrayRef<f64> out) noexcept {
    const usize nf = pxx.rows();
    const usize c = pxx.cols();
    if (nf != f.size() || !validate_freq_vec(f) || out.size() != c ||
        !validate_freq_band(f, f_lo, f_hi)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize j = 0u; j < c; ++j) {
        ArrayRef<f64> col(pxx.data() + j * nf, nf);
        out[j] = f_lo.has_value() ? integrate_rect_band(col, f, *f_lo, *f_hi)
                                  : integrate_rect_full(col, f);
    }
    return Error::ok();
}

Result<f64> bandpower_time(ArrayRef<f64> x, f64 fs, f64 f_lo, f64 f_hi, Allocator* alloc) {
    f64 out = 0.0;
    KEEL_TRY(bandpower_time_cols(MatRef<f64>(x, x.size(), 1u), fs, f_lo, f_hi,
                                 MutArrayRef<f64>(&out, 1u), alloc));
    return out;
}

Result<FreqPowerResult> meanfreq_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> f_lo,
                                     Optional<f64> f_hi) noexcept {
    const usize n = pxx.size();
    if (f.size() != n || !validate_freq_vec(f) || !validate_freq_band(f, f_lo, f_hi)) {
        return ErrorCode::InvalidArgument;
    }
    const bool has_range = f_lo.has_value();
    f64 power = 0.0;
    f64 f_num = 0.0;
    for (usize i = 0u; i < n; ++i) {
        if (has_range && (f[i] < *f_lo || f[i] > *f_hi)) continue;
        const f64 dp = pxx[i] * rect_width(f, i);
        power += dp;
        f_num += f[i] * dp;
    }
    const f64 qnan = Limits<f64>::quiet_nan();
    return FreqPowerResult{(power > 0.0) ? (f_num / power) : qnan, power};
}

Result<FreqPowerResult> meanfreq_time_ext(ArrayRef<f64> x, f64 fs, Optional<f64> f_lo,
                                          Optional<f64> f_hi, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    return meanfreq_psd(p.pxx.as_ref(), p.f.as_ref(), f_lo, f_hi);
}

Result<f64> meanfreq_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const FreqPowerResult r,
                    meanfreq_time_ext(x, fs, kNullOpt, kNullOpt, alloc));
    return r.freq;
}

Result<FreqPowerResult> medfreq_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> f_lo,
                                    Optional<f64> f_hi, Allocator* alloc) {
    const usize n = pxx.size();
    if (f.size() != n || !validate_freq_vec(f) || !validate_freq_band(f, f_lo, f_hi)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    CumPower cp(pxx, f, scratch.allocator());
    const f64 c_lo = f_lo.has_value() ? cp.interp_cum(*f_lo) : 0.0;
    const f64 c_hi = f_hi.has_value() ? cp.interp_cum(*f_hi) : cp.total();
    const f64 power = c_hi - c_lo;
    const f64 qnan = Limits<f64>::quiet_nan();
    return FreqPowerResult{(power > 0.0) ? cp.inv_cum(c_lo + 0.5 * power) : qnan, power};
}

Result<FreqPowerResult> medfreq_time_ext(ArrayRef<f64> x, f64 fs, Optional<f64> f_lo,
                                         Optional<f64> f_hi, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    return medfreq_psd(p.pxx.as_ref(), p.f.as_ref(), f_lo, f_hi, scratch.allocator());
}

Result<f64> medfreq_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const FreqPowerResult r,
                    medfreq_time_ext(x, fs, kNullOpt, kNullOpt, alloc));
    return r.freq;
}

Result<f64> enbw(ArrayRef<f64> window, f64 fs) noexcept {
    if (!keel::is_finite(fs) || fs < 0.0) return ErrorCode::InvalidArgument;
    const usize n = window.size();
    if (n == 0) {
        return 0.0;
    }
    f64 sum_sq = 0.0;
    f64 sum_w = 0.0;
    for (usize i = 0; i < n; ++i) {
        sum_sq += window[i] * window[i];
        sum_w += window[i];
    }
    const f64 bin = (sum_w * sum_w > 0.0) ? (as<f64>(n) * sum_sq / (sum_w * sum_w)) : 0.0;
    const f64 eff_fs = (fs > 0.0) ? fs : as<f64>(n);
    return bin * eff_fs / as<f64>(n);
}

Result<ObwResult> obw_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> f_lo,
                          Optional<f64> f_hi, f64 pct, Allocator* alloc) {
    if (!keel::is_finite(pct) || !(pct > 0.0 && pct < 1.0) || pxx.size() != f.size() ||
        !validate_freq_vec(f) || !validate_freq_band(f, f_lo, f_hi)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    CumPower cp(pxx, f, scratch.allocator());
    const f64 c_lo = f_lo.has_value() ? cp.interp_cum(*f_lo) : 0.0;
    const f64 c_hi = f_hi.has_value() ? cp.interp_cum(*f_hi) : cp.total();
    const f64 tot = c_hi - c_lo;
    if (!(tot > 0.0)) return ObwResult{};
    const f64 flo = cp.inv_cum(c_lo + 0.5 * (1.0 - pct) * tot);
    const f64 fhi = cp.inv_cum(c_lo + 0.5 * (1.0 + pct) * tot);
    return ObwResult{fhi - flo, flo, fhi, pct * tot};
}

Result<ObwResult> obw_time_ext(ArrayRef<f64> x, f64 fs, Optional<f64> f_lo, Optional<f64> f_hi,
                               f64 pct, Allocator* alloc) {
    if (!keel::is_finite(pct) || !(pct > 0.0 && pct < 1.0)) return ErrorCode::InvalidArgument;
    if (x.size() < 2u) return ObwResult{};
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    return obw_psd(p.pxx.as_ref(), p.f.as_ref(), f_lo, f_hi, pct, scratch.allocator());
}

Result<ObwResult> obw_time(ArrayRef<f64> x, f64 fs, f64 pct, Allocator* alloc) {
    return obw_time_ext(x, fs, kNullOpt, kNullOpt, pct, alloc);
}

Result<PowerbwResult> powerbw_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> f_lo,
                                  Optional<f64> f_hi, f64 r_db, Allocator* alloc) {
    const f64 r_use = (r_db > 0.0) ? r_db : (10.0 * keel::log10(2.0));
    if (!keel::is_finite(r_use) || !(r_use > 0.0) || pxx.size() != f.size() ||
        !validate_freq_vec(f) || !validate_freq_band(f, f_lo, f_hi)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = pxx.size();
    const f64 qnan = Limits<f64>::quiet_nan();
    const f64 inf = Limits<f64>::infinity();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> y(n, -inf, scratch.allocator());
    for (usize i = 0u; i < n; ++i) {
        if (pxx[i] > 0.0) y[i] = 10.0 * keel::log10(pxx[i]);
    }

    usize pk = 0u;
    f64 ref_db = -inf;
    if (f_lo.has_value()) {
        bool found = false;
        f64 best_p = -inf;
        f64 p_sum = 0.0;
        f64 w_sum = 0.0;
        for (usize i = 0u; i < n; ++i) {
            if (f[i] < *f_lo || f[i] > *f_hi) continue;
            const f64 w = rect_width(f, i);
            p_sum += pxx[i] * w;
            w_sum += w;
            if (!found || pxx[i] > best_p) {
                best_p = pxx[i];
                pk = i;
                found = true;
            }
        }
        if (!found || !(w_sum > 0.0)) return PowerbwResult{qnan, qnan, qnan, qnan};
        const f64 mean_psd = p_sum / w_sum;
        ref_db = (mean_psd > 0.0) ? (10.0 * keel::log10(mean_psd)) : -inf;
    } else {
        for (usize i = 1u; i < n; ++i) {
            if (pxx[i] > pxx[pk]) pk = i;
        }
        ref_db = y[pk];
    }

    const f64 lvl = ref_db - r_use;
    f64 flo = qnan;
    for (usize i = pk; i > 0u; --i) {
        if (y[i - 1u] <= lvl) {
            const f64 dy = y[i] - y[i - 1u];
            flo = (dy == 0.0 || !keel::is_finite(y[i - 1u]))
                      ? f[i - 1u]
                      : (f[i - 1u] + (lvl - y[i - 1u]) / dy * (f[i] - f[i - 1u]));
            break;
        }
    }
    f64 fhi = qnan;
    for (usize i = pk; i + 1u < n; ++i) {
        if (y[i + 1u] <= lvl) {
            const f64 dy = y[i + 1u] - y[i];
            fhi = (dy == 0.0 || !keel::is_finite(y[i + 1u]))
                      ? f[i + 1u]
                      : (f[i] + (lvl - y[i]) / dy * (f[i + 1u] - f[i]));
            break;
        }
    }
    const f64 bw = fhi - flo;
    f64 power = qnan;
    if (keel::is_finite(flo) && keel::is_finite(fhi)) {
        CumPower cp(pxx, f, scratch.allocator());
        power = cp.interp_cum(fhi) - cp.interp_cum(flo);
    }
    return PowerbwResult{bw, flo, fhi, power};
}

Result<PowerbwResult> powerbw_time_ext(ArrayRef<f64> x, f64 fs, Optional<f64> f_lo,
                                       Optional<f64> f_hi, f64 r_db, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    return powerbw_psd(p.pxx.as_ref(), p.f.as_ref(), f_lo, f_hi, r_db, scratch.allocator());
}

Result<f64> powerbw_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const PowerbwResult r,
                    powerbw_time_ext(x, fs, kNullOpt, kNullOpt, 0.0, alloc));
    return r.bw;
}

Result<f64> spectral_crest(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    if (p.pxx.empty()) {
        return 0.0;
    }
    f64 mx = p.pxx[0];
    f64 sm = 0.0;
    for (usize i = 0; i < p.pxx.size(); ++i) {
        if (p.pxx[i] > mx) mx = p.pxx[i];
        sm += p.pxx[i];
    }
    const f64 mean = sm / as<f64>(p.pxx.size());
    return (mean > 0.0) ? (mx / mean) : 0.0;
}

Result<f64> spectral_flatness(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    if (p.pxx.empty()) {
        return 0.0;
    }
    f64 log_sum = 0.0;
    f64 sm = 0.0;
    usize valid = 0;
    for (usize i = 0; i < p.pxx.size(); ++i) {
        sm += p.pxx[i];
        if (p.pxx[i] > 0.0) {
            log_sum += keel::log(p.pxx[i]);
            ++valid;
        }
    }
    if (valid == 0 || sm <= 0.0) {
        return 0.0;
    }
    const f64 geom = keel::exp(log_sum / as<f64>(valid));
    const f64 arith = sm / as<f64>(p.pxx.size());
    return geom / arith;
}

Result<f64> spectral_entropy(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    if (p.pxx.size() < 2) {
        return 0.0;
    }
    f64 sm = 0.0;
    for (usize i = 0; i < p.pxx.size(); ++i) sm += p.pxx[i];
    if (sm <= 0.0) {
        return 0.0;
    }
    f64 h = 0.0;
    for (usize i = 0; i < p.pxx.size(); ++i) {
        const f64 q = p.pxx[i] / sm;
        if (q > 0.0) h -= q * keel::log(q);
    }
    return h / keel::log(as<f64>(p.pxx.size()));
}

Result<f64> spectral_kurtosis(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    const PsdMoments m = compute_psd_moments(p.pxx.as_ref(), p.f.as_ref());
    return (m.var > 0.0) ? (m.m4 / (m.var * m.var)) : 0.0;
}

Result<f64> spectral_skewness(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    KEEL_TRY(compute_psd_rect(x, fs, p, scratch.allocator()));
    const PsdMoments m = compute_psd_moments(p.pxx.as_ref(), p.f.as_ref());
    return (m.var > 0.0) ? (m.m3 / keel::pow(m.var, 1.5)) : 0.0;
}

Result<SnrResult> snr_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                          i32 n_harm, bool aliased, Allocator* alloc) {
    if (n_harm < 1) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(DistortionSetup st, prepare_distortion(pxx, f, rbw, scratch.allocator()));
    const f64 qnan = Limits<f64>::quiet_nan();
    const usize n = f.size();
    const f64 f_nyq = f[n - 1u];
    const f64 fs_eff = 2.0 * f_nyq;
    for (i32 h = 2; h <= n_harm; ++h) {
        f64 fh = as<f64>(h) * st.fund.freq;
        if (fh > f_nyq) {
            if (!aliased) continue;
            fh = keel::fmod(fh, fs_eff);
            if (fh < 0.0) fh += fs_eff;
            if (fh > f_nyq) fh = fs_eff - fh;
        }
        const ToneInfo hm = get_tone_from_psd(st.p_work.as_ref(), f, rbw, -1, fh);
        if (hm.i_l >= 0) {
            for (isize k = hm.i_l; k <= hm.i_r; ++k) st.p_rem[as<usize>(k)] = qnan;
        }
    }
    const f64 p_noise = compute_noise_power(st.p_rem.as_ref(), pxx, f, scratch.allocator());
    const f64 inf = Limits<f64>::infinity();
    const f64 np_db = (p_noise > 0.0) ? (10.0 * keel::log10(p_noise)) : -inf;
    return SnrResult{safe_db(st.fund.power, p_noise), np_db};
}

Result<SnrResult> snr_time_ext(ArrayRef<f64> x, f64 fs, i32 n_harm, bool aliased,
                               Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    f64 rbw = 0.0;
    KEEL_TRY(compute_distortion_psd(x, fs, p, rbw, scratch.allocator()));
    return snr_psd(p.pxx.as_ref(), p.f.as_ref(), rbw, n_harm, aliased, scratch.allocator());
}

Result<f64> snr_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const SnrResult r, snr_time_ext(x, fs, 6, false, alloc));
    return r.snr_db;
}

Result<SinadResult> sinad_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                              Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const DistortionSetup st,
                    prepare_distortion(pxx, f, rbw, scratch.allocator()));
    const f64 p_dist = compute_noise_power(st.p_rem.as_ref(), pxx, f, scratch.allocator());
    const f64 inf = Limits<f64>::infinity();
    const f64 dp_db = (p_dist > 0.0) ? (10.0 * keel::log10(p_dist)) : -inf;
    return SinadResult{safe_db(st.fund.power, p_dist), dp_db};
}

Result<SinadResult> sinad_time_ext(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    f64 rbw = 0.0;
    KEEL_TRY(compute_distortion_psd(x, fs, p, rbw, scratch.allocator()));
    return sinad_psd(p.pxx.as_ref(), p.f.as_ref(), rbw, scratch.allocator());
}

Result<f64> sinad_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const SinadResult r, sinad_time_ext(x, fs, alloc));
    return r.sinad_db;
}

Result<ThdResult> thd_psd(ArrayRef<f64> pxx, ArrayRef<f64> f, Optional<f64> rbw,
                          i32 n_harm, bool aliased, Allocator* alloc) {
    if (n_harm < 1) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const DistortionSetup st,
                    prepare_distortion(pxx, f, rbw, scratch.allocator()));
    const f64 qnan = Limits<f64>::quiet_nan();
    const f64 inf = Limits<f64>::infinity();
    const usize nh = as<usize>(n_harm);
    Array<f64> hp_db(nh, qnan, alloc);
    Array<f64> hf(nh, qnan, alloc);
    hp_db[0] = (st.fund.power > 0.0) ? (10.0 * keel::log10(st.fund.power)) : -inf;
    hf[0] = st.fund.freq;

    const usize n = f.size();
    const f64 f_nyq = f[n - 1u];
    const f64 fs_eff = 2.0 * f_nyq;
    f64 sum_h = 0.0;
    for (i32 h = 2; h <= n_harm; ++h) {
        f64 fh = as<f64>(h) * st.fund.freq;
        if (fh > f_nyq) {
            if (!aliased) continue;
            fh = keel::fmod(fh, fs_eff);
            if (fh < 0.0) fh += fs_eff;
            if (fh > f_nyq) fh = fs_eff - fh;
        }
        const ToneInfo hm = get_tone_from_psd(st.p_work.as_ref(), f, rbw, -1, fh);
        const usize idx = as<usize>(h - 1);
        hf[idx] = hm.freq;
        if (!keel::is_nan(hm.power)) {
            hp_db[idx] = (hm.power > 0.0) ? (10.0 * keel::log10(hm.power)) : -inf;
            sum_h += hm.power;
        }
    }
    const f64 thd_db = (st.fund.power > 0.0)
                           ? ((sum_h > 0.0) ? (10.0 * keel::log10(sum_h / st.fund.power)) : -inf)
                           : qnan;
    return ThdResult{thd_db, keel::move(hp_db), keel::move(hf)};
}

namespace {

Error scale_power_to_psd(ArrayRef<f64> sxx, f64 rbw, Array<f64>& pxx_out) {
    if (!keel::is_finite(rbw) || !(rbw > 0.0)) return ErrorCode::InvalidArgument;
    const f64 inv = 1.0 / rbw;
    for (usize i = 0u; i < sxx.size(); ++i) pxx_out[i] = sxx[i] * inv;
    return Error::ok();
}

} // namespace

Result<SnrResult> snr_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 rbw, i32 n_harm, bool aliased,
                            Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> pxx(sxx.size(), 0.0, scratch.allocator());
    KEEL_TRY(scale_power_to_psd(sxx, rbw, pxx));
    return snr_psd(pxx.as_ref(), f, rbw, n_harm, aliased, scratch.allocator());
}

Result<SinadResult> sinad_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 rbw, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> pxx(sxx.size(), 0.0, scratch.allocator());
    KEEL_TRY(scale_power_to_psd(sxx, rbw, pxx));
    return sinad_psd(pxx.as_ref(), f, rbw, scratch.allocator());
}

Result<ThdResult> thd_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 rbw, i32 n_harm, bool aliased,
                            Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> pxx(sxx.size(), 0.0, scratch.allocator());
    KEEL_TRY(scale_power_to_psd(sxx, rbw, pxx));
    return thd_psd(pxx.as_ref(), f, rbw, n_harm, aliased, alloc);
}

Result<ThdResult> thd_time_ext(ArrayRef<f64> x, f64 fs, i32 n_harm, bool aliased,
                               Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    PsdPair p;
    f64 rbw = 0.0;
    KEEL_TRY(compute_distortion_psd(x, fs, p, rbw, scratch.allocator()));
    return thd_psd(p.pxx.as_ref(), p.f.as_ref(), rbw, n_harm, aliased, alloc);
}

Result<f64> thd_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const ThdResult r, thd_time_ext(x, fs, 6, false, alloc));
    return r.thd_db;
}

namespace {

struct SfdrTones {
    f64 p_fund = 0.0;
    f64 p_spur = 0.0;
    f64 f_spur = 0.0;
};

Result<SfdrTones> compute_sfdr_tones(ArrayRef<f64> x, f64 fs, f64 min_spur_dist, Allocator* alloc) {
    if (!keel::is_finite(min_spur_dist) || min_spur_dist < 0.0) return ErrorCode::InvalidArgument;
    const usize n = x.size();
    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64 fs_eff = (fs > 0.0) ? fs : 1.0;
    Array<f64> w(n, 0.0, scratch.allocator());
    KEEL_TRY(kaiser(38.0, w.as_mut_ref()));
    f64 sum_w = 0.0;
    f64 sum_w2 = 0.0;
    Array<f64> xw(n, 0.0, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        sum_w += w[i];
        sum_w2 += w[i] * w[i];
        xw[i] = x[i] * w[i];
    }
    const f64 rbw = (sum_w > 0.0) ? (fs_eff * sum_w2 / (sum_w * sum_w)) : 0.0;
    Array<c64> xf(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_1d_real(xw.as_ref(), xf.as_mut_ref(), scratch.allocator()));
    const usize n_bins = n / 2 + 1;
    const f64 df = fs_eff / as<f64>(n);
    Array<f64> pxx(n_bins, 0.0, scratch.allocator());
    Array<f64> f(n_bins, 0.0, scratch.allocator());
    for (usize k = 0; k < n_bins; ++k) {
        f64 mag2 = keel::norm(xf[k]);
        if (k > 0 && 2 * k != n) mag2 *= 2.0;
        pxx[k] = mag2 / (fs_eff * sum_w2);
        f[k] = as<f64>(k) * df;
    }

    auto argmax_pxx = [&]() noexcept -> i32 {
        i32 best = 0;
        for (usize i = 1; i < n_bins; ++i) {
            if (pxx[i] > pxx[as<usize>(best)]) best = as<i32>(i);
        }
        return best;
    };

    pxx[0] *= 2.0;
    const ToneInfo dc = get_tone_from_psd(pxx.as_ref(), f.as_ref(), rbw, 0, kNullOpt);
    for (isize k = dc.i_l; k <= dc.i_r; ++k) pxx[as<usize>(k)] = 0.0;

    const i32 i_fund = argmax_pxx();
    const ToneInfo fund = get_tone_from_psd(pxx.as_ref(), f.as_ref(), rbw, i_fund, kNullOpt);
    for (isize k = fund.i_l; k <= fund.i_r; ++k) pxx[as<usize>(k)] = 0.0;
    if (min_spur_dist > 0.0) {
        for (usize k = 0u; k < n_bins; ++k) {
            if (keel::abs(f[k] - fund.freq) < min_spur_dist) pxx[k] = 0.0;
        }
    }

    const i32 spur_bin = argmax_pxx();
    const i32 i_left_bin = keel::max(i32{0}, spur_bin - 1);
    const i32 i_right_bin = keel::min(as<i32>(n_bins) - 1, spur_bin + 1);
    i32 i_spur = i_left_bin;
    for (i32 k = i_left_bin + 1; k <= i_right_bin; ++k) {
        if (pxx[as<usize>(k)] > pxx[as<usize>(i_spur)]) i_spur = k;
    }
    const ToneInfo spur = get_tone_from_psd(pxx.as_ref(), f.as_ref(), rbw, i_spur, kNullOpt);
    return SfdrTones{fund.power, spur.power, spur.freq};
}

SfdrFullResult to_sfdr_result(const SfdrTones& t) noexcept {
    const f64 inf = Limits<f64>::infinity();
    const f64 r_db = (t.p_fund <= 0.0)   ? -inf
                   : (t.p_spur <= 0.0)   ? inf
                                         : (10.0 * keel::log10(t.p_fund / t.p_spur));
    const f64 sp_db = (t.p_spur <= 0.0) ? -inf : (10.0 * keel::log10(t.p_spur));
    return SfdrFullResult{r_db, sp_db, t.f_spur};
}

} // namespace

Result<f64> sfdr_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    if (x.size() < 2) {
        return Limits<f64>::quiet_nan();
    }
    KEEL_TRY_ASSIGN(const SfdrTones t, compute_sfdr_tones(x, fs, 0.0, alloc));
    return safe_db(t.p_fund, t.p_spur);
}

Result<SfdrFullResult> sfdr_full_time_msd(ArrayRef<f64> x, f64 fs, f64 min_spur_dist,
                                          Allocator* alloc) {
    if (x.size() < 2) {
        const f64 qnan = Limits<f64>::quiet_nan();
        return SfdrFullResult{qnan, qnan, qnan};
    }
    KEEL_TRY_ASSIGN(const SfdrTones t, compute_sfdr_tones(x, fs, min_spur_dist, alloc));
    return to_sfdr_result(t);
}

Result<SfdrFullResult> sfdr_full_time(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    return sfdr_full_time_msd(x, fs, 0.0, alloc);
}

Result<SfdrFullResult> sfdr_power(ArrayRef<f64> sxx, ArrayRef<f64> f, f64 min_spur_dist,
                                  Allocator* alloc) {
    if (sxx.size() != f.size() || !validate_freq_vec(f) ||
        !keel::is_finite(min_spur_dist) || min_spur_dist < 0.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = sxx.size();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> s(sxx, scratch.allocator());
    if (f[0] == 0.0) {
        usize r = 1u;
        while (r < n && s[r] <= s[r - 1u]) ++r;
        for (usize k = 0u; k < r; ++k) s[k] = 0.0;
    }
    auto argmax_s = [&]() noexcept -> usize {
        usize best = 0u;
        for (usize i = 1u; i < n; ++i) {
            if (s[i] > s[best]) best = i;
        }
        return best;
    };
    const usize i_f = argmax_s();
    const f64 p_fund = s[i_f];
    const f64 f_fund = f[i_f];
    isize fl = as<isize>(i_f) - 1;
    while (fl >= 0 && s[as<usize>(fl)] <= s[as<usize>(fl + 1)]) --fl;
    ++fl;
    isize fr = as<isize>(i_f) + 1;
    while (fr < as<isize>(n) && s[as<usize>(fr - 1)] >= s[as<usize>(fr)]) ++fr;
    --fr;
    for (isize k = fl; k <= fr; ++k) s[as<usize>(k)] = 0.0;
    if (min_spur_dist > 0.0) {
        for (usize k = 0u; k < n; ++k) {
            if (keel::abs(f[k] - f_fund) < min_spur_dist) s[k] = 0.0;
        }
    }
    const usize i_s = argmax_s();
    return to_sfdr_result(SfdrTones{p_fund, s[i_s], f[i_s]});
}

Result<PspectrumResult> pspectrum(MatRef<f64> x, const PspectrumOptions& opts, Allocator* alloc) {
    return pspectrum_impl<f64>(x, /*is_complex=*/false, opts, alloc);
}

Result<PspectrumResult> pspectrum(MatRef<c64> x, const PspectrumOptions& opts, Allocator* alloc) {
    return pspectrum_impl<c64>(x, /*is_complex=*/true, opts, alloc);
}

Error instfreq_hilbert(ArrayRef<f64> x, f64 fs, f64 t0, MutArrayRef<f64> f_out,
                       MutArrayRef<f64> t_out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    if (n < 2) return Error::ok();
    if (f_out.size() < n - 1 || (!t_out.empty() && t_out.size() < n - 1)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> z(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(hilbert(x, z.as_mut_ref(), scratch.allocator()));

    for (usize i = 0; i + 1 < n; ++i) {
        const f64 p1 = keel::atan2(z[i + 1].imag(), z[i + 1].real());
        const f64 p0 = keel::atan2(z[i].imag(), z[i].real());
        f64 dp = p1 - p0;
        if (keel::is_finite(dp)) {
            dp -= kTau * keel::round(dp / kTau);
        }
        f_out[i] = dp * fs / kTau;
        if (!t_out.empty()) {
            t_out[i] = t0 + (as<f64>(i) + 0.5) / fs;
        }
    }
    return Error::ok();
}

Error instfreq_from_spec(MatRef<f64> p, ArrayRef<f64> f, MutArrayRef<f64> out_if) noexcept {
    if (p.empty()) return Error::ok();
    const usize n_freq = p.rows();
    const usize n_time = p.cols();
    if (f.size() < n_freq || out_if.size() < n_time) {
        return ErrorCode::InvalidArgument;
    }
    const f64* p_ptr = p.data();
    for (usize m = 0; m < n_time; ++m) {
        const f64* col = p_ptr + m * n_freq;
        f64 num = 0.0;
        f64 den = 0.0;
        for (usize k = 0; k < n_freq; ++k) {
            num += f[k] * col[k];
            den += col[k];
        }
        out_if[m] = (den > 0.0) ? (num / den) : 0.0;
    }
    return Error::ok();
}

Error instbw_from_spec(MatRef<f64> p, ArrayRef<f64> f, MutArrayRef<f64> out_ibw) noexcept {
    if (p.empty()) return Error::ok();
    const usize n_freq = p.rows();
    const usize n_time = p.cols();
    if (f.size() < n_freq || out_ibw.size() < n_time) {
        return ErrorCode::InvalidArgument;
    }
    const f64 scale = 2.0 * keel::sqrt(kPi);
    const f64* p_ptr = p.data();
    for (usize m = 0; m < n_time; ++m) {
        const f64* col = p_ptr + m * n_freq;
        f64 num = 0.0;
        f64 den = 0.0;
        for (usize k = 0; k < n_freq; ++k) {
            num += f[k] * col[k];
            den += col[k];
        }
        if (!(den > 0.0)) {
            out_ibw[m] = 0.0;
            continue;
        }
        const f64 mu = num / den;
        f64 var_num = 0.0;
        for (usize k = 0; k < n_freq; ++k) {
            const f64 df = f[k] - mu;
            var_num += col[k] * df * df;
        }
        out_ibw[m] = scale * keel::sqrt(keel::max(0.0, var_num / den));
    }
    return Error::ok();
}

Result<EnvSpectrumResult> envspectrum(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    const usize n = x.size();
    if (n == 0) {
        return EnvSpectrumResult{Array<f64>(alloc), Array<f64>(alloc)};
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> env(n, 0.0, scratch.allocator());
    KEEL_TRY(envelope_analytic(x, env.as_mut_ref(), {}, scratch.allocator()));

    f64 mean = 0.0;
    for (usize i = 0; i < n; ++i) mean += env[i];
    mean /= as<f64>(n);
    for (usize i = 0; i < n; ++i) env[i] -= mean;

    Array<c64> z(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_1d_real(env.as_ref(), z.as_mut_ref(), scratch.allocator()));
    const usize n_one = n / 2 + 1;

    EnvSpectrumResult out{Array<f64>(n_one, 0.0, alloc), Array<f64>(n_one, 0.0, alloc)};
    const f64 df = ((fs > 0.0) ? fs : kTau) / as<f64>(n);
    const f64 scale = 2.0 / as<f64>(n);
    for (usize i = 0; i < n_one; ++i) {
        const f64 a = keel::abs(z[i]) * scale;
        out.es[i] = (i == 0 || 2 * i == n) ? (0.5 * a) : a;
        out.f[i] = df * as<f64>(i);
    }
    return out;
}

Result<EnvSpectrumFullResult> envspectrum_full(ArrayRef<f64> x, const EnvSpectrumOptions& opts,
                                               Allocator* alloc) {
    const f64 fs_eff = (opts.fs > 0.0) ? opts.fs : 1.0;
    if (!keel::is_finite(fs_eff) || !(fs_eff > 0.0) || opts.filter_order < 1) {
        return ErrorCode::InvalidArgument;
    }
    const f64 f1 = opts.band_lo.value_or(0.25 * fs_eff);
    const f64 f2 = opts.band_hi.value_or(0.375 * fs_eff);
    if (!keel::is_finite(f1) || !keel::is_finite(f2) || f1 < 0.0 || !(f1 < f2) ||
        f2 > 0.5 * fs_eff) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    if (n == 0) {
        return EnvSpectrumFullResult{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc),
                                     Array<f64>(alloc)};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> x0(n, 0.0, scratch.allocator());
    f64 mean_x = 0.0;
    for (usize i = 0; i < n; ++i) mean_x += x[i];
    mean_x /= as<f64>(n);
    for (usize i = 0; i < n; ++i) x0[i] = x[i] - mean_x;

    Array<f64> env(n, 0.0, alloc);
    const f64 nyq = 0.5 * fs_eff;
    if (opts.method == EnvSpectrumMethod::Demod) {
        const f64 fc = 0.5 * (f1 + f2);
        const f64 bw = 0.5 * (f2 - f1);
        const f64 wn_buf[1] = {bw / nyq};
        const usize blen = fir1_multiband_length(opts.filter_order, 1u, true, true);
        if (blen == 0) return ErrorCode::InvalidArgument;
        Array<f64> b(blen, 0.0, scratch.allocator());
        KEEL_TRY(fir1_multiband(opts.filter_order, ArrayRef<f64>(wn_buf, 1u), true, {}, true,
                                b.as_mut_ref(), scratch.allocator()));
        Array<c64> x_bb(n, c64(0.0, 0.0), scratch.allocator());
        for (usize i = 0; i < n; ++i) {
            x_bb[i] = x0[i] * keel::polar(1.0, -kTau * fc * as<f64>(i) / fs_eff);
        }
        const usize offset = blen / 2u;
        for (usize i = 0; i < n; ++i) {
            c64 acc(0.0, 0.0);
            for (usize k = 0; k < blen; ++k) {
                if (i + offset >= k && (i + offset - k) < n) {
                    acc += x_bb[i + offset - k] * b[k];
                }
            }
            env[i] = 2.0 * keel::abs(acc);
        }
    } else {
        Array<f64> xf(n, 0.0, scratch.allocator());
        if (f1 == 0.0 && f2 >= nyq - 1e-12 * fs_eff) {
            for (usize i = 0; i < n; ++i) xf[i] = x0[i];
        } else {
            f64 wn_buf[2] = {0.0, 0.0};
            usize wn_cnt = 1u;
            bool first_pass = false;
            if (f1 == 0.0) {
                wn_buf[0] = f2 / nyq;
                wn_cnt = 1u;
                first_pass = true;
            } else if (f2 >= nyq - 1e-12 * fs_eff) {
                wn_buf[0] = f1 / nyq;
                wn_cnt = 1u;
                first_pass = false;
            } else {
                wn_buf[0] = f1 / nyq;
                wn_buf[1] = f2 / nyq;
                wn_cnt = 2u;
                first_pass = false;
            }
            const usize blen = fir1_multiband_length(opts.filter_order, wn_cnt, first_pass, true);
            if (blen == 0) return ErrorCode::InvalidArgument;
            Array<f64> b(blen, 0.0, scratch.allocator());
            KEEL_TRY(fir1_multiband(opts.filter_order, ArrayRef<f64>(wn_buf, wn_cnt), first_pass,
                                    {}, true, b.as_mut_ref(), scratch.allocator()));
            const usize offset = blen / 2u;
            for (usize i = 0; i < n; ++i) {
                f64 acc = 0.0;
                for (usize k = 0; k < blen; ++k) {
                    if (i + offset >= k && (i + offset - k) < n) {
                        acc += x0[i + offset - k] * b[k];
                    }
                }
                xf[i] = acc;
            }
        }
        Array<c64> z_ana(n, c64(0.0, 0.0), scratch.allocator());
        KEEL_TRY(hilbert(xf.as_ref(), z_ana.as_mut_ref(), scratch.allocator()));
        for (usize i = 0; i < n; ++i) env[i] = keel::abs(z_ana[i]);
    }

    f64 mean_env = 0.0;
    for (usize i = 0; i < n; ++i) mean_env += env[i];
    mean_env /= as<f64>(n);
    for (usize i = 0; i < n; ++i) env[i] -= mean_env;

    Array<c64> z(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_1d_real(env.as_ref(), z.as_mut_ref(), scratch.allocator()));
    const usize n_one = n / 2u + 1u;
    Array<f64> es(n_one, 0.0, alloc);
    Array<f64> f(n_one, 0.0, alloc);
    Array<f64> t(n, 0.0, alloc);
    const f64 df = fs_eff / as<f64>(n);
    const f64 scale = 2.0 / as<f64>(n);
    for (usize i = 0; i < n_one; ++i) {
        const f64 a = keel::abs(z[i]) * scale;
        es[i] = (i == 0u || 2u * i == n) ? (0.5 * a) : a;
        f[i] = df * as<f64>(i);
    }
    for (usize i = 0; i < n; ++i) t[i] = as<f64>(i) / fs_eff;
    return EnvSpectrumFullResult{keel::move(es), keel::move(f), keel::move(env), keel::move(t)};
}

Result<TachoRpmResult> tachorpm(ArrayRef<f64> x, f64 fs, Optional<f64> threshold, i32 ppr,
                                Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || ppr <= 0) {
        return ErrorCode::InvalidArgument;
    }
    if (threshold.has_value() && !keel::is_finite(threshold.value())) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    if (n == 0) {
        return TachoRpmResult{Array<f64>(alloc), Array<f64>(alloc)};
    }

    f64 thr = 0.0;
    if (threshold.has_value()) {
        thr = threshold.value();
    } else {
        f64 lo = x[0];
        f64 hi = x[0];
        for (usize i = 1; i < n; ++i) {
            if (x[i] < lo) lo = x[i];
            if (x[i] > hi) hi = x[i];
        }
        thr = 0.5 * (lo + hi);
    }

    Array<f64> time_out(alloc);
    for (usize i = 0; i + 1 < n; ++i) {
        if (x[i] < thr && x[i + 1] >= thr) {
            const f64 a = x[i];
            const f64 b = x[i + 1];
            const f64 frac = (b == a) ? 0.0 : ((thr - a) / (b - a));
            time_out.push_back((as<f64>(i) + frac) / fs);
        }
    }

    Array<f64> rpm_out(time_out.size(), 0.0, alloc);
    for (usize i = 0; i + 1 < time_out.size(); ++i) {
        const f64 dt = time_out[i + 1] - time_out[i];
        if (dt > 0.0) rpm_out[i] = 60.0 / (dt * as<f64>(ppr));
    }
    if (rpm_out.size() >= 2) {
        rpm_out[rpm_out.size() - 1] = rpm_out[rpm_out.size() - 2];
    }
    return TachoRpmResult{keel::move(rpm_out), keel::move(time_out)};
}

Result<Array<RainflowCycle>> rainflow(ArrayRef<f64> x, Allocator* alloc) {
    Array<RainflowCycle> cycles_out(alloc);
    const usize n = x.size();
    if (n == 0) return cycles_out;

    struct Turn {
        f64 v = 0.0;
        f64 idx = 0.0;
    };
    ArenaTemp scratch = keel::get_scratch(alloc);
    // Compress consecutive equal samples (preserving first 0-based index of each plateau)
    // so flat-top peaks/valleys are recognized as turning points per ASTM E1049-85.
    Array<Turn> uniq(scratch.allocator());
    uniq.reserve(n);
    uniq.push_back(Turn{x[0], 0.0});
    for (usize i = 1; i < n; ++i) {
        if (x[i] != uniq[uniq.size() - 1].v) {
            uniq.push_back(Turn{x[i], as<f64>(i)});
        }
    }
    Array<Turn> tp(scratch.allocator());
    tp.push_back(uniq[0]);
    for (usize i = 1; i + 1 < uniq.size(); ++i) {
        const f64 a = uniq[i - 1].v;
        const f64 b = uniq[i].v;
        const f64 c = uniq[i + 1].v;
        if ((b > a && b > c) || (b < a && b < c)) {
            tp.push_back(uniq[i]);
        }
    }
    if (uniq.size() > 1) {
        tp.push_back(uniq[uniq.size() - 1]);
    } else if (n > 1) {
        tp.push_back(Turn{x[n - 1], as<f64>(n - 1)});
    } else {
        tp.push_back(Turn{x[0], 0.0});
    }

    Array<Turn> st(scratch.allocator());
    for (usize ti = 0; ti < tp.size(); ++ti) {
        st.push_back(tp[ti]);
        while (st.size() >= 3) {
            const usize m = st.size();
            const f64 rx = keel::abs(st[m - 1].v - st[m - 2].v);
            const f64 ry = keel::abs(st[m - 2].v - st[m - 3].v);
            if (rx < ry) break;
            if (m == 3) {
                const f64 rng = keel::abs(st[0].v - st[1].v);
                const f64 mn = 0.5 * (st[0].v + st[1].v);
                cycles_out.push_back(RainflowCycle{0.5, rng, mn, st[0].idx, st[1].idx});
                st.erase(0);
                break;
            }
            const f64 mn = 0.5 * (st[m - 2].v + st[m - 3].v);
            cycles_out.push_back(RainflowCycle{1.0, ry, mn, st[m - 3].idx, st[m - 2].idx});
            st[m - 3] = st[m - 1];
            st.resize(m - 2);
        }
    }
    for (usize i = 0; i + 1 < st.size(); ++i) {
        cycles_out.push_back(RainflowCycle{0.5, keel::abs(st[i].v - st[i + 1].v),
                                           0.5 * (st[i].v + st[i + 1].v), st[i].idx,
                                           st[i + 1].idx});
    }
    return cycles_out;
}

Result<TsaResult> tsa(ArrayRef<f64> x, f64 fs, ArrayRef<f64> rpm, f64 fs_rpm, i32 n_per_rev,
                      Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(fs_rpm) || !(fs_rpm > 0.0) ||
        n_per_rev <= 0) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty() || rpm.empty()) {
        return TsaResult{Array<f64>(alloc), Array<f64>(alloc)};
    }

    const usize n = x.size();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> theta(n, 0.0, scratch.allocator());
    f64 acc = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 t = as<f64>(i) / fs;
        const f64 idx_r = t * fs_rpm;
        const usize i0 = (idx_r > 0.0) ? as<usize>(keel::floor(idx_r)) : usize{0};
        const usize i1 = keel::min(i0 + 1, rpm.size() - 1);
        const f64 frac = keel::min(keel::max(idx_r - as<f64>(i0), 0.0), 1.0);
        const f64 rpm_i =
            (i0 < rpm.size()) ? (rpm[i0] + frac * (rpm[i1] - rpm[i0])) : rpm[rpm.size() - 1];
        const f64 omega = kTau * rpm_i / 60.0;
        theta[i] = acc;
        acc += omega / fs;
    }

    const usize bins = as<usize>(n_per_rev);
    Array<f64> sum_bin(bins, 0.0, scratch.allocator());
    Array<i32> cnt_bin(bins, i32{0}, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        f64 ang = keel::fmod(theta[i], kTau);
        if (ang < 0.0) ang += kTau;
        i32 b = as<i32>(ang / kTau * as<f64>(n_per_rev));
        if (b >= n_per_rev) b = n_per_rev - 1;
        if (b < 0) b = 0;
        sum_bin[as<usize>(b)] += x[i];
        cnt_bin[as<usize>(b)] += 1;
    }

    TsaResult out{Array<f64>(bins, 0.0, alloc), Array<f64>(bins, 0.0, alloc)};
    for (usize b = 0; b < bins; ++b) {
        out.avg[b] = (cnt_bin[b] > 0) ? (sum_bin[b] / as<f64>(cnt_bin[b])) : 0.0;
        out.theta[b] = kTau * as<f64>(b) / as<f64>(n_per_rev);
    }
    return out;
}

namespace {

Array<f64> compute_auto_bin_edges(ArrayRef<f64> v, Allocator* alloc) {
    const usize n = v.size();
    if (n == 0u) {
        Array<f64> e(2u, 0.0, alloc);
        e[0] = 0.0;
        e[1] = 1.0;
        return e;
    }
    f64 vmin = v[0], vmax = v[0];
    bool all_int = true;
    for (usize i = 0u; i < n; ++i) {
        const f64 x = v[i];
        vmin = keel::min(vmin, x);
        vmax = keel::max(vmax, x);
        const f64 rx = keel::floor(x + (x >= 0.0 ? 0.5 : -0.5));
        if (x != rx || keel::abs(x) > 4.5e15) all_int = false;
    }
    if (all_int && (vmax - vmin) <= 50.0) {
        const f64 lo = keel::floor(vmin) - 0.5;
        const f64 hi = keel::ceil(vmax) + 0.5;
        const usize nb = keel::max<usize>(1u, as<usize>(hi - lo + 0.5));
        Array<f64> edges(nb + 1u, 0.0, alloc);
        for (usize i = 0u; i <= nb; ++i) edges[i] = lo + as<f64>(i);
        return edges;
    }
    f64 mean = 0.0;
    for (usize i = 0u; i < n; ++i) mean += v[i];
    mean /= as<f64>(n);
    f64 var_acc = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 d = v[i] - mean;
        var_acc += d * d;
    }
    const f64 sd = (n > 1u) ? keel::sqrt(var_acc / as<f64>(n - 1u)) : 0.0;
    f64 bw_raw = (sd > 0.0) ? (3.5 * sd / keel::pow(as<f64>(n), 1.0 / 3.0))
                            : ((vmax > vmin) ? (vmax - vmin) : 1.0);
    if (!(bw_raw > 0.0) || !keel::is_finite(bw_raw)) bw_raw = 1.0;
    const f64 p10 = keel::pow(10.0, keel::floor(keel::log10(bw_raw)));
    const f64 rel = bw_raw / p10;
    const f64 mult = (rel < 1.5) ? 1.0 : (rel < 2.5 ? 2.0 : (rel < 4.0 ? 3.0 : (rel < 7.5 ? 5.0 : 10.0)));
    const f64 bw = mult * p10;
    const f64 left = keel::min(bw * keel::floor(vmin / bw), vmin);
    usize nb = keel::max<usize>(1u, as<usize>(keel::ceil((vmax - left) / bw)));
    if (nb > 65536u) nb = 65536u;
    Array<f64> edges(nb + 1u, 0.0, alloc);
    for (usize i = 0u; i < nb; ++i) edges[i] = left + as<f64>(i) * bw;
    edges[nb] = keel::max(left + as<f64>(nb) * bw, vmax);
    return edges;
}

i64 find_hist_bin(f64 val, ArrayRef<f64> edges) noexcept {
    const usize nb = (edges.size() >= 2u) ? (edges.size() - 1u) : 0u;
    if (nb == 0u || val < edges[0] || val > edges[nb]) return -1;
    if (val == edges[nb]) return as<i64>(nb - 1u);
    usize lo = 0u, hi = nb;
    while (lo + 1u < hi) {
        const usize mid = lo + (hi - lo) / 2u;
        if (edges[mid] <= val) lo = mid;
        else hi = mid;
    }
    return as<i64>(lo);
}

void solve_pivoted_qr_basic(usize m, usize k_cols, Array<f64>& a_cm, Array<f64>& rhs,
                            MutArrayRef<f64> x_out, Allocator* alloc) {
    keel::zero_n(x_out.data(), k_cols);
    if (m == 0u || k_cols == 0u) return;
    Array<usize> perm(k_cols, usize{0}, alloc);
    Array<f64> col_n2(k_cols, 0.0, alloc);
    for (usize j = 0u; j < k_cols; ++j) {
        perm[j] = j;
        f64 s = 0.0;
        for (usize i = 0u; i < m; ++i) {
            const f64 v = a_cm[j * m + i];
            s += v * v;
        }
        col_n2[j] = s;
    }

    const usize k_lim = keel::min(m, k_cols);
    for (usize k = 0u; k < k_lim; ++k) {
        usize piv = k;
        f64 best = col_n2[k];
        for (usize j = k + 1u; j < k_cols; ++j) {
            if (col_n2[j] > best) {
                best = col_n2[j];
                piv = j;
            }
        }
        if (piv != k) {
            for (usize i = 0u; i < m; ++i) {
                keel::swap(a_cm[k * m + i], a_cm[piv * m + i]);
            }
            keel::swap(perm[k], perm[piv]);
            keel::swap(col_n2[k], col_n2[piv]);
        }

        f64 norm2 = 0.0;
        for (usize i = k; i < m; ++i) {
            const f64 v = a_cm[k * m + i];
            norm2 += v * v;
        }
        const f64 norm = keel::sqrt(norm2);
        if (norm > 0.0) {
            const f64 akk = a_cm[k * m + k];
            const f64 alpha = (akk >= 0.0) ? -norm : norm;
            const f64 v0 = akk - alpha;
            if (v0 != 0.0) {
                a_cm[k * m + k] = 1.0;
                for (usize i = k + 1u; i < m; ++i) a_cm[k * m + i] /= v0;
                f64 vtv = 1.0;
                for (usize i = k + 1u; i < m; ++i) vtv += a_cm[k * m + i] * a_cm[k * m + i];
                const f64 beta = 2.0 / vtv;

                for (usize j = k + 1u; j < k_cols; ++j) {
                    f64 dot = a_cm[j * m + k];
                    for (usize i = k + 1u; i < m; ++i) dot += a_cm[k * m + i] * a_cm[j * m + i];
                    const f64 s = beta * dot;
                    a_cm[j * m + k] -= s;
                    for (usize i = k + 1u; i < m; ++i) a_cm[j * m + i] -= s * a_cm[k * m + i];
                }
                {
                    f64 dot = rhs[k];
                    for (usize i = k + 1u; i < m; ++i) dot += a_cm[k * m + i] * rhs[i];
                    const f64 s = beta * dot;
                    rhs[k] -= s;
                    for (usize i = k + 1u; i < m; ++i) rhs[i] -= s * a_cm[k * m + i];
                }
                a_cm[k * m + k] = alpha;
            }
        }
        for (usize j = k + 1u; j < k_cols; ++j) {
            f64 s = 0.0;
            for (usize i = k + 1u; i < m; ++i) {
                const f64 v = a_cm[j * m + i];
                s += v * v;
            }
            col_n2[j] = s;
        }
    }

    const f64 r00 = keel::abs(a_cm[0]);
    const f64 tol = as<f64>(keel::max(m, k_cols)) * 2.220446049250313e-16 * r00;
    usize rank = 0u;
    if (r00 > 0.0) {
        while (rank < k_lim && keel::abs(a_cm[rank * m + rank]) > tol) ++rank;
    }
    Array<f64> z(rank, 0.0, alloc);
    for (usize ii = rank; ii-- > 0u;) {
        f64 s = rhs[ii];
        for (usize jj = ii + 1u; jj < rank; ++jj) s -= a_cm[jj * m + ii] * z[jj];
        z[ii] = s / a_cm[ii * m + ii];
    }
    for (usize ii = 0u; ii < rank; ++ii) x_out[perm[ii]] = z[ii];
}

} // namespace

Result<RainflowFullResult> rainflow_full(ArrayRef<f64> x, f64 fs, ArrayRef<f64> t,
                                         bool is_ext, bool want_hist, Allocator* alloc) {
    const usize n = x.size();
    if (n < 3u) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_finite(x[i])) return ErrorCode::InvalidArgument;
    }
    if (!t.empty()) {
        if (t.size() != n) return ErrorCode::InvalidArgument;
        for (usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(t[i])) return ErrorCode::InvalidArgument;
            if (i > 0u && !(t[i] > t[i - 1u])) return ErrorCode::InvalidArgument;
        }
    } else if (!keel::is_finite(fs) || fs < 0.0) {
        return ErrorCode::InvalidArgument;
    }

    struct Turn { f64 v = 0.0; usize idx = 0u; };
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<Turn> tp(scratch.allocator());
    if (is_ext) {
        tp.reserve(n);
        for (usize i = 0u; i < n; ++i) tp.push_back(Turn{x[i], i});
    } else {
        Array<Turn> uniq(scratch.allocator());
        uniq.reserve(n);
        uniq.push_back(Turn{x[0], 0u});
        for (usize i = 1u; i < n; ++i) {
            if (x[i] != uniq[uniq.size() - 1u].v) uniq.push_back(Turn{x[i], i});
        }
        tp.push_back(uniq[0]);
        for (usize i = 1u; i + 1u < uniq.size(); ++i) {
            const f64 a = uniq[i - 1u].v, b = uniq[i].v, c = uniq[i + 1u].v;
            if ((b > a && b > c) || (b < a && b < c)) tp.push_back(uniq[i]);
        }
        if (uniq.size() > 1u) tp.push_back(uniq[uniq.size() - 1u]);
        else tp.push_back(Turn{x[n - 1u], n - 1u});
    }

    auto to_time = [&](usize idx) noexcept -> f64 {
        if (!t.empty()) return t[idx];
        if (fs > 0.0) return as<f64>(idx) / fs;
        return as<f64>(idx + 1u);
    };

    Array<RainflowCycle> cyc(scratch.allocator());
    Array<Turn> st(scratch.allocator());
    for (usize ti = 0u; ti < tp.size(); ++ti) {
        st.push_back(tp[ti]);
        while (st.size() >= 3u) {
            const usize m = st.size();
            const f64 rx = keel::abs(st[m - 1u].v - st[m - 2u].v);
            const f64 ry = keel::abs(st[m - 2u].v - st[m - 3u].v);
            if (rx < ry) break;
            if (m == 3u) {
                cyc.push_back(RainflowCycle{0.5, keel::abs(st[0].v - st[1].v),
                                            0.5 * (st[0].v + st[1].v),
                                            to_time(st[0].idx), to_time(st[1].idx)});
                st.erase(0);
                break;
            }
            cyc.push_back(RainflowCycle{1.0, ry, 0.5 * (st[m - 2u].v + st[m - 3u].v),
                                        to_time(st[m - 3u].idx), to_time(st[m - 2u].idx)});
            st[m - 3u] = st[m - 1u];
            st.resize(m - 2u);
        }
    }
    for (usize i = 0u; i + 1u < st.size(); ++i) {
        cyc.push_back(RainflowCycle{0.5, keel::abs(st[i].v - st[i + 1u].v),
                                    0.5 * (st[i].v + st[i + 1u].v),
                                    to_time(st[i].idx), to_time(st[i + 1u].idx)});
    }

    RainflowFullResult out(alloc);
    const usize mc = cyc.size();
    out.num_cycles = mc;
    out.cycles = Array<f64>(mc * 5u, 0.0, alloc);
    for (usize r = 0u; r < mc; ++r) {
        out.cycles[0u * mc + r] = cyc[r].count;
        out.cycles[1u * mc + r] = cyc[r].range;
        out.cycles[2u * mc + r] = cyc[r].mean;
        out.cycles[3u * mc + r] = cyc[r].start_idx;
        out.cycles[4u * mc + r] = cyc[r].end_idx;
    }
    out.idx = Array<f64>(tp.size(), 0.0, alloc);
    for (usize i = 0u; i < tp.size(); ++i) out.idx[i] = as<f64>(tp[i].idx + 1u);

    if (want_hist) {
        Array<f64> ranges(mc, 0.0, scratch.allocator());
        Array<f64> means(mc, 0.0, scratch.allocator());
        for (usize r = 0u; r < mc; ++r) {
            ranges[r] = cyc[r].range;
            means[r] = cyc[r].mean;
        }
        out.rmr = compute_auto_bin_edges(ranges.as_ref(), alloc);
        out.rmm = compute_auto_bin_edges(means.as_ref(), alloc);
        const usize nr = (out.rmr.size() >= 2u) ? (out.rmr.size() - 1u) : 0u;
        const usize nm = (out.rmm.size() >= 2u) ? (out.rmm.size() - 1u) : 0u;
        out.rm_rows = nr;
        out.rm_cols = nm;
        out.rm = Array<f64>(nr * nm, 0.0, alloc);
        for (usize k = 0u; k < mc; ++k) {
            const i64 br = find_hist_bin(ranges[k], out.rmr.as_ref());
            const i64 bm = find_hist_bin(means[k], out.rmm.as_ref());
            if (br >= 0 && bm >= 0) {
                out.rm[as<usize>(bm) * nr + as<usize>(br)] += cyc[k].count;
            }
        }
    }
    return out;
}

Result<TachoRpmFullResult> tachorpm_full(ArrayRef<f64> x, f64 fs, const TachoRpmOptions& opts,
                                         Allocator* alloc) {
    const usize n = x.size();
    if (n < 2u || !keel::is_finite(fs) || !(fs > 0.0) ||
        !keel::is_finite(opts.ppr) || !(opts.ppr > 0.0) ||
        !keel::is_finite(opts.output_fs) || opts.output_fs < 0.0 ||
        opts.fit_points < 2) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_finite(x[i])) return ErrorCode::InvalidArgument;
    }

    PulseOptions popts;
    popts.has_state_levels = opts.has_state_levels;
    popts.low = opts.low;
    popts.high = opts.high;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const MidCrossResult mc,
                    midcross_ext(x, {}, fs, popts, scratch.allocator()));
    const usize p_cnt = mc.crossings.size() / 2u;
    if (p_cnt < 2u) return ErrorCode::InvalidArgument;

    TachoRpmFullResult out(alloc);
    out.tp = Array<f64>(p_cnt, 0.0, alloc);
    for (usize k = 0u; k < p_cnt; ++k) {
        out.tp[k] = 0.5 * (mc.crossings[2u * k] + mc.crossings[2u * k + 1u]);
    }

    const usize m = p_cnt - 1u;
    Array<f64> tm(m, 0.0, scratch.allocator());
    Array<f64> rpm_raw(m, 0.0, scratch.allocator());
    for (usize k = 0u; k < m; ++k) {
        const f64 dt = out.tp[k + 1u] - out.tp[k];
        if (!(dt > 0.0)) return ErrorCode::InvalidArgument;
        tm[k] = 0.5 * (out.tp[k] + out.tp[k + 1u]);
        rpm_raw[k] = 60.0 / (dt * opts.ppr);
    }

    const f64 out_fs = (opts.output_fs > 0.0) ? opts.output_fs : fs;
    const f64 t_end = as<f64>(n - 1u) / fs;
    const usize n_out = as<usize>(keel::floor(t_end * out_fs + 1e-12)) + 1u;
    out.time = Array<f64>(n_out, 0.0, alloc);
    for (usize i = 0u; i < n_out; ++i) out.time[i] = as<f64>(i) / out_fs;
    out.rpm = Array<f64>(n_out, 0.0, alloc);

    if (m == 1u) {
        for (usize i = 0u; i < n_out; ++i) out.rpm[i] = rpm_raw[0];
        return out;
    }

    if (opts.fit_type == TachoFitType::Linear) {
        stem::interp::Interp1Options iopts;
        iopts.method = stem::interp::Interp1Method::Linear;
        iopts.extrap = stem::interp::ExtrapMode::Method;
        KEEL_TRY(stem::interp::interp1(tm.as_ref(), rpm_raw.as_ref(), out.time.as_ref(),
                                       iopts, out.rpm.as_mut_ref(), scratch.allocator()));
        return out;
    }

    const usize k_pts = as<usize>(opts.fit_points);
    Array<f64> breaks(k_pts, 0.0, scratch.allocator());
    const f64 t0 = tm[0], t1 = tm[m - 1u];
    for (usize j = 0u; j < k_pts; ++j) {
        breaks[j] = t0 + (t1 - t0) * (as<f64>(j) / as<f64>(k_pts - 1u));
    }

    const usize pieces = k_pts - 1u;
    Array<f64> a_mat(m * k_pts, 0.0, scratch.allocator());
    Array<f64> ej(k_pts, 0.0, scratch.allocator());
    Array<f64> coefs(pieces * 4u, 0.0, scratch.allocator());
    Array<f64> col_eval(m, 0.0, scratch.allocator());
    for (usize j = 0u; j < k_pts; ++j) {
        keel::zero_n(ej.data(), k_pts);
        ej[j] = 1.0;
        KEEL_TRY(stem::interp::spline_pp_coefs(
            breaks.as_ref(), ej.as_ref(), MutMatRef<f64>(coefs.as_mut_ref(), pieces, 4u),
            scratch.allocator()));
        KEEL_TRY(stem::interp::ppval(
            breaks.as_ref(), MatRef<f64>(coefs.as_ref(), pieces, 4u), tm.as_ref(),
            col_eval.as_mut_ref()));
        for (usize i = 0u; i < m; ++i) a_mat[j * m + i] = col_eval[i];
    }

    Array<f64> rhs(rpm_raw.as_ref(), scratch.allocator());
    Array<f64> coeff(k_pts, 0.0, scratch.allocator());
    solve_pivoted_qr_basic(m, k_pts, a_mat, rhs, coeff.as_mut_ref(), scratch.allocator());

    KEEL_TRY(stem::interp::spline_pp_coefs(
        breaks.as_ref(), coeff.as_ref(), MutMatRef<f64>(coefs.as_mut_ref(), pieces, 4u),
        scratch.allocator()));
    KEEL_TRY(stem::interp::ppval(
        breaks.as_ref(), MatRef<f64>(coefs.as_ref(), pieces, 4u), out.time.as_ref(),
        out.rpm.as_mut_ref()));
    return out;
}

Result<TsaFullResult> tsa_full(ArrayRef<f64> x, ArrayRef<f64> t_in, f64 fs, ArrayRef<f64> tp,
                               const TsaOptions& opts, Allocator* alloc) {
    const usize nx = x.size();
    const usize np = tp.size();
    if (nx < 2u || np < 2u || opts.num_rotations < 1 || opts.resample_factor < 1 ||
        !keel::is_finite(opts.pulses_per_rot) || !(opts.pulses_per_rot > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < nx; ++i) {
        if (!keel::is_finite(x[i])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < np; ++i) {
        if (!keel::is_finite(tp[i])) return ErrorCode::InvalidArgument;
        if (i > 0u && !(tp[i] > tp[i - 1u])) return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(nx, 0.0, scratch.allocator());
    f64 fs_eff = fs;
    if (!t_in.empty()) {
        if (t_in.size() != nx) return ErrorCode::InvalidArgument;
        for (usize i = 0u; i < nx; ++i) {
            if (!keel::is_finite(t_in[i])) return ErrorCode::InvalidArgument;
            if (i > 0u && !(t_in[i] > t_in[i - 1u])) return ErrorCode::InvalidArgument;
            tv[i] = t_in[i];
        }
        fs_eff = as<f64>(nx - 1u) / (tv[nx - 1u] - tv[0]);
    } else {
        if (!keel::is_finite(fs) || !(fs > 0.0)) return ErrorCode::InvalidArgument;
        for (usize i = 0u; i < nx; ++i) tv[i] = as<f64>(i) / fs;
        fs_eff = fs;
    }

    Array<f64> phi_p(np, 0.0, scratch.allocator());
    for (usize k = 0u; k < np; ++k) phi_p[k] = as<f64>(k) / opts.pulses_per_rot;
    const f64 max_phi = phi_p[np - 1u];
    if (!(max_phi > 0.0)) return ErrorCode::InvalidArgument;
    const f64 t_rot = (tp[np - 1u] - tp[0]) / max_phi;
    if (!(t_rot > 0.0)) return ErrorCode::InvalidArgument;
    const f64 rpm = 60.0 / t_rot;

    const usize n_per_rot =
        keel::max<usize>(1u, as<usize>(keel::floor(t_rot * fs_eff + 1e-12))) * as<usize>(opts.resample_factor);
    const usize n_seg = n_per_rot * as<usize>(opts.num_rotations);
    const usize total_rots = as<usize>(keel::floor(max_phi));
    const usize n_avgs = total_rots / as<usize>(opts.num_rotations);

    TsaFullResult out(alloc);
    out.rpm = rpm;
    out.phase = Array<f64>(n_seg, 0.0, alloc);
    out.time = Array<f64>(n_seg, 0.0, alloc);
    out.avg = Array<f64>(n_seg, 0.0, alloc);
    for (usize k = 0u; k < n_seg; ++k) {
        out.phase[k] = as<f64>(k) / as<f64>(n_per_rot);
        out.time[k] = out.phase[k] * t_rot;
    }
    if (n_avgs == 0u) return out;

    stem::interp::Interp1Options iopts;
    switch (opts.method) {
    case TsaMethod::Pchip:  iopts.method = stem::interp::Interp1Method::Pchip; break;
    case TsaMethod::Spline: iopts.method = stem::interp::Interp1Method::Spline; break;
    case TsaMethod::Cubic:  iopts.method = stem::interp::Interp1Method::Cubic; break;
    default:                iopts.method = stem::interp::Interp1Method::Linear; break;
    }
    iopts.extrap = stem::interp::ExtrapMode::Method;

    Array<f64> phi_q(n_seg, 0.0, scratch.allocator());
    Array<f64> t_q(n_seg, 0.0, scratch.allocator());
    Array<f64> seg(n_seg, 0.0, scratch.allocator());
    usize valid_segs = 0u;
    for (usize s = 0u; s < n_avgs; ++s) {
        const f64 p0 = as<f64>(s * as<usize>(opts.num_rotations));
        for (usize k = 0u; k < n_seg; ++k) phi_q[k] = p0 + out.phase[k];
        KEEL_TRY(stem::interp::interp1(phi_p.as_ref(), tp, phi_q.as_ref(), t_q.as_mut_ref(),
                                       scratch.allocator()));
        if (t_q[0] < tv[0] || t_q[n_seg - 1u] > tv[nx - 1u]) continue;
        KEEL_TRY(stem::interp::interp1(tv.as_ref(), x, t_q.as_ref(), iopts, seg.as_mut_ref(),
                                       scratch.allocator()));
        for (usize k = 0u; k < n_seg; ++k) out.avg[k] += seg[k];
        ++valid_segs;
    }
    if (valid_segs > 0u) {
        const f64 inv = 1.0 / as<f64>(valid_segs);
        for (usize k = 0u; k < n_seg; ++k) out.avg[k] *= inv;
    }
    return out;
}

} // namespace stem::signal
