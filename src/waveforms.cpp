#include "stem/signal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

inline f64 gauspuls_alpha(f64 fc, f64 bw) noexcept {
    const f64 pifb = kPi * fc * bw;
    return -(pifb * pifb) / (4.0 * keel::log(0.5));
}

inline f64 rectpuls_scalar(f64 tv, f64 w) noexcept {
    const f64 half = 0.5 * w;
    return (tv >= -half && tv < half) ? 1.0 : 0.0;
}

inline f64 tripuls_scalar(f64 tv, f64 w) noexcept {
    const f64 half = 0.5 * w;
    const f64 a = keel::abs(tv);
    return (a >= half) ? 0.0 : (1.0 - a / half);
}

inline f64 gauspuls_scalar(f64 tv, f64 fc, f64 alpha) noexcept {
    return keel::exp(-alpha * tv * tv) * keel::cos(kTau * fc * tv);
}

} // namespace

Error rectpuls(ArrayRef<f64> t, f64 w, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(w) || !(w > 0.0) || out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < t.size(); ++i) out[i] = rectpuls_scalar(t[i], w);
    return Error::ok();
}

Error tripuls(ArrayRef<f64> t, f64 w, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(w) || !(w > 0.0) || out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < t.size(); ++i) out[i] = tripuls_scalar(t[i], w);
    return Error::ok();
}

Error gauspuls(ArrayRef<f64> t, f64 fc, f64 bw, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(fc) || !keel::is_finite(bw) || !(fc > 0.0) || !(bw > 0.0) ||
        out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 alpha = gauspuls_alpha(fc, bw);
    for (usize i = 0; i < t.size(); ++i) out[i] = gauspuls_scalar(t[i], fc, alpha);
    return Error::ok();
}

Error pulstran_builtin(ArrayRef<f64> t, ArrayRef<f64> d, PulstranKind kind, f64 fc_or_w, f64 bw,
                       MutArrayRef<f64> out) noexcept {
    const usize n = t.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < n; ++i) out[i] = 0.0;

    if (kind == PulstranKind::Rectpuls) {
        if (!keel::is_finite(fc_or_w) || !(fc_or_w > 0.0)) return ErrorCode::InvalidArgument;
        for (usize k = 0; k < d.size(); ++k) {
            const f64 dk = d[k];
            for (usize i = 0; i < n; ++i) out[i] += rectpuls_scalar(t[i] - dk, fc_or_w);
        }
    } else if (kind == PulstranKind::Tripuls) {
        if (!keel::is_finite(fc_or_w) || !(fc_or_w > 0.0)) return ErrorCode::InvalidArgument;
        for (usize k = 0; k < d.size(); ++k) {
            const f64 dk = d[k];
            for (usize i = 0; i < n; ++i) out[i] += tripuls_scalar(t[i] - dk, fc_or_w);
        }
    } else {
        if (!keel::is_finite(fc_or_w) || !keel::is_finite(bw) || !(fc_or_w > 0.0) || !(bw > 0.0)) {
            return ErrorCode::InvalidArgument;
        }
        const f64 alpha = gauspuls_alpha(fc_or_w, bw);
        for (usize k = 0; k < d.size(); ++k) {
            const f64 dk = d[k];
            for (usize i = 0; i < n; ++i) out[i] += gauspuls_scalar(t[i] - dk, fc_or_w, alpha);
        }
    }
    return Error::ok();
}

Error square(ArrayRef<f64> t, f64 duty, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(duty) || !(duty >= 0.0 && duty <= 100.0) || out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 threshold = duty / 100.0;
    for (usize i = 0; i < t.size(); ++i) {
        f64 frac = t[i] / kTau;
        frac -= keel::floor(frac);
        out[i] = (frac < threshold) ? 1.0 : -1.0;
    }
    return Error::ok();
}

Error sawtooth(ArrayRef<f64> t, f64 width, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(width) || !(width >= 0.0 && width <= 1.0) || out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < t.size(); ++i) {
        f64 frac = t[i] / kTau;
        frac -= keel::floor(frac);
        if (width == 0.0) {
            out[i] = -2.0 * frac + 1.0;
        } else if (width == 1.0) {
            out[i] = 2.0 * frac - 1.0;
        } else if (frac < width) {
            out[i] = 2.0 * frac / width - 1.0;
        } else {
            out[i] = 2.0 * (1.0 - frac) / (1.0 - width) - 1.0;
        }
    }
    return Error::ok();
}

Error sinc(ArrayRef<f64> t, MutArrayRef<f64> out) noexcept {
    if (out.size() < t.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < t.size(); ++i) {
        const f64 tv = t[i];
        if (tv == 0.0) {
            out[i] = 1.0;
        } else {
            const f64 pt = kPi * tv;
            out[i] = keel::sin(pt) / pt;
        }
    }
    return Error::ok();
}

Error gmonopuls(ArrayRef<f64> t, f64 fc, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(fc) || !(fc > 0.0) || out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    const f64 sqrt_e = keel::sqrt(keel::exp(1.0));
    const f64 k = 2.0 * sqrt_e * kPi * fc;
    for (usize i = 0; i < t.size(); ++i) {
        const f64 tv = t[i];
        const f64 pft = kPi * fc * tv;
        out[i] = k * tv * keel::exp(-2.0 * pft * pft);
    }
    return Error::ok();
}

Error diric(ArrayRef<f64> x, i32 n, MutArrayRef<f64> out) noexcept {
    if (n < 1 || out.size() < x.size()) return ErrorCode::InvalidArgument;
    const bool odd_nm1 = ((n - 1) & 1) != 0;
    for (usize i = 0; i < x.size(); ++i) {
        const f64 xv = x[i];
        const f64 s = keel::sin(xv * 0.5);
        if (keel::abs(s) < 1e-12) {
            if (!odd_nm1) {
                out[i] = 1.0;
            } else {
                const f64 k_mod2 = keel::abs(keel::fmod(keel::round(xv / kTau), 2.0));
                out[i] = (k_mod2 > 0.5) ? -1.0 : 1.0;
            }
        } else {
            out[i] = keel::sin(as<f64>(n) * xv * 0.5) / (as<f64>(n) * s);
        }
    }
    return Error::ok();
}

Error chirp(ArrayRef<f64> t, f64 f0, f64 t1, f64 f1, MutArrayRef<f64> out) noexcept {
    return chirp(t, f0, t1, f1, ChirpMethod::Linear, 0.0, ChirpQuadShape::Default, out);
}

Error chirp(ArrayRef<f64> t, f64 f0, f64 t1, f64 f1, ChirpMethod method, f64 phi_deg,
            ChirpQuadShape quad_shape, MutArrayRef<f64> out) noexcept {
    if (!keel::is_finite(t1) || !(t1 > 0.0) || !keel::is_finite(f0) || !keel::is_finite(f1) ||
        !keel::is_finite(phi_deg) || out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = t.size();
    const f64 phi_rad = phi_deg * (kPi / 180.0);

    if (method == ChirpMethod::Linear) {
        const f64 k = (f1 - f0) / t1;
        for (usize i = 0; i < n; ++i) {
            const f64 tv = t[i];
            out[i] = keel::cos(kTau * (f0 * tv + 0.5 * k * tv * tv) + phi_rad);
        }
        return Error::ok();
    }

    if (method == ChirpMethod::Quadratic) {
        const bool want_convex = (quad_shape == ChirpQuadShape::Convex);
        const bool want_concave = (quad_shape == ChirpQuadShape::Concave);
        const bool reverse_vertex = (f1 > f0 && want_convex) || (f1 < f0 && want_concave);
        const f64 k = (f1 - f0) / (t1 * t1);
        if (reverse_vertex && n > 0) {
            const usize half = (n + 1) / 2;
            for (usize i = 0; i < half; ++i) {
                const usize j = n - 1 - i;
                const f64 ti = t[i];
                const f64 tj = t[j];
                const f64 phase_i = kTau * (f1 * tj - (k / 3.0) * tj * tj * tj) - phi_rad;
                const f64 phase_j = kTau * (f1 * ti - (k / 3.0) * ti * ti * ti) - phi_rad;
                out[i] = keel::cos(phase_i);
                out[j] = keel::cos(phase_j);
            }
        } else {
            for (usize i = 0; i < n; ++i) {
                const f64 tv = t[i];
                const f64 phase = kTau * (f0 * tv + (k / 3.0) * tv * tv * tv) + phi_rad;
                out[i] = keel::cos(phase);
            }
        }
        return Error::ok();
    }

    if (!(f0 > 0.0) || !(f1 > 0.0) || f0 == f1) return ErrorCode::InvalidArgument;
    const f64 beta = keel::pow(f1 / f0, 1.0 / t1);
    const f64 log_beta = keel::log(beta);
    for (usize i = 0; i < n; ++i) {
        const f64 phase = kTau * f0 * (keel::pow(beta, t[i]) - 1.0) / log_beta + phi_rad;
        out[i] = keel::cos(phase);
    }
    return Error::ok();
}

Error modulate(MatRef<f64> x, f64 fc, f64 fs, ModulationMethod method, MutMatRef<f64> out,
               Allocator* alloc) {
    return modulate(x, fc, fs, method, kNullOpt, out, alloc);
}

Error modulate(MatRef<f64> x, f64 fc, f64 fs, ModulationMethod method, Optional<f64> opt,
               MutMatRef<f64> out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(fc)) {
        return ErrorCode::InvalidArgument;
    }
    if (opt.has_value() && !keel::is_finite(opt.value())) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) return Error::ok();
    const usize len = x.rows();
    const usize cols = x.cols();
    if (out.rows() != len || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const usize total = len * cols;
    const f64* x_ptr = x.data();
    f64* out_ptr = out.data();

    if (method == ModulationMethod::Am) {
        for (usize c = 0; c < cols; ++c) {
            for (usize r = 0; r < len; ++r) {
                const f64 t = as<f64>(r) / fs;
                out_ptr[c * len + r] = x_ptr[c * len + r] * keel::cos(kTau * fc * t);
            }
        }
        return Error::ok();
    }

    if (method == ModulationMethod::Amssb) {
        ArenaTemp scratch = keel::get_scratch(alloc);
        Array<c64> h(len, c64(0.0, 0.0), scratch.allocator());
        for (usize c = 0; c < cols; ++c) {
            const ArrayRef<f64> col(x_ptr + c * len, len);
            KEEL_TRY(hilbert(col, h.as_mut_ref(), scratch.allocator()));
            for (usize r = 0; r < len; ++r) {
                const f64 t = as<f64>(r) / fs;
                const f64 ang = kTau * fc * t;
                out_ptr[c * len + r] = col[r] * keel::cos(ang) + h[r].imag() * keel::sin(ang);
            }
        }
        return Error::ok();
    }

    if (method == ModulationMethod::AmdsbTc) {
        f64 offset = 0.0;
        if (opt.has_value()) {
            offset = opt.value();
        } else {
            offset = x_ptr[0];
            for (usize i = 1; i < total; ++i) {
                if (x_ptr[i] < offset) offset = x_ptr[i];
            }
        }
        for (usize c = 0; c < cols; ++c) {
            for (usize r = 0; r < len; ++r) {
                const f64 t = as<f64>(r) / fs;
                out_ptr[c * len + r] = (x_ptr[c * len + r] - offset) * keel::cos(kTau * fc * t);
            }
        }
        return Error::ok();
    }

    if (method == ModulationMethod::Fm) {
        f64 kf = 0.0;
        if (opt.has_value()) {
            kf = opt.value();
        } else {
            f64 x_max = 0.0;
            for (usize i = 0; i < total; ++i) {
                const f64 v = keel::abs(x_ptr[i]);
                if (v > x_max) x_max = v;
            }
            kf = (x_max > 0.0) ? ((fc / fs) * kTau / x_max) : 0.0;
        }
        for (usize c = 0; c < cols; ++c) {
            f64 cum = 0.0;
            for (usize r = 0; r < len; ++r) {
                cum += x_ptr[c * len + r];
                const f64 t = as<f64>(r) / fs;
                out_ptr[c * len + r] = keel::cos(kTau * fc * t + kf * cum);
            }
        }
        return Error::ok();
    }

    // PM
    f64 kp = 0.0;
    if (opt.has_value()) {
        kp = opt.value();
    } else {
        f64 x_max = 0.0;
        for (usize i = 0; i < total; ++i) {
            const f64 v = keel::abs(x_ptr[i]);
            if (v > x_max) x_max = v;
        }
        kp = (x_max > 0.0) ? (kPi / x_max) : 0.0;
    }
    for (usize c = 0; c < cols; ++c) {
        for (usize r = 0; r < len; ++r) {
            const f64 t = as<f64>(r) / fs;
            out_ptr[c * len + r] = keel::cos(kTau * fc * t + kp * x_ptr[c * len + r]);
        }
    }
    return Error::ok();
}

Error demod(MatRef<f64> y, f64 fc, f64 fs, ModulationMethod method, MutMatRef<f64> out,
            Allocator* alloc) {
    return demod(y, fc, fs, method, kNullOpt, out, alloc);
}

Error demod(MatRef<f64> y, f64 fc, f64 fs, ModulationMethod method, Optional<f64> opt,
            MutMatRef<f64> out, Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(fc) ||
        method == ModulationMethod::Amssb) {
        return ErrorCode::InvalidArgument;
    }
    if (opt.has_value() && !keel::is_finite(opt.value())) {
        return ErrorCode::InvalidArgument;
    }
    if (y.empty()) return Error::ok();
    const usize len = y.rows();
    const usize cols = y.cols();
    if (out.rows() != len || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const f64* y_ptr = y.data();
    f64* out_ptr = out.data();

    ArenaTemp scratch = keel::get_scratch(alloc);

    if (method == ModulationMethod::Fm || method == ModulationMethod::Pm) {
        const f64 p1 = opt.value_or(1.0);
        if (!keel::is_finite(p1) || p1 == 0.0) return ErrorCode::InvalidArgument;
        Array<c64> h(len, c64(0.0, 0.0), scratch.allocator());
        Array<f64> ang(len, 0.0, scratch.allocator());
        for (usize c = 0; c < cols; ++c) {
            const ArrayRef<f64> col(y_ptr + c * len, len);
            KEEL_TRY(hilbert(col, h.as_mut_ref(), scratch.allocator()));
            for (usize r = 0; r < len; ++r) {
                const f64 t = as<f64>(r) / fs;
                const c64 yq = h[r] * keel::polar(1.0, -kTau * fc * t);
                ang[r] = keel::arg(yq);
            }
            if (method == ModulationMethod::Fm) {
                KEEL_TRY(unwrap_phase(ang.as_ref(), kTau, ang.as_mut_ref()));
                out_ptr[c * len + 0] = 0.0;
                for (usize r = 1; r < len; ++r) {
                    out_ptr[c * len + r] = (1.0 / p1) * (ang[r] - ang[r - 1]);
                }
            } else {
                for (usize r = 0; r < len; ++r) {
                    out_ptr[c * len + r] = (1.0 / p1) * ang[r];
                }
            }
        }
        return Error::ok();
    }

    // AM / AMDSB-TC
    Array<f64> mixed(len, 0.0, scratch.allocator());
    const f64 wn = fc * 2.0 / fs;
    const bool use_lpf = (wn > 0.0 && wn < 1.0);
    TfResult tf;
    if (use_lpf) {
        KEEL_TRY_ASSIGN(tf, butter(5, ArrayRef<f64>(&wn, 1), FilterType::Lowpass, false,
                                   scratch.allocator()));
    }
    const f64 offset = (method == ModulationMethod::AmdsbTc) ? opt.value_or(0.0) : 0.0;

    for (usize c = 0; c < cols; ++c) {
        const f64* ycol = y_ptr + c * len;
        f64* ocol = out_ptr + c * len;
        for (usize r = 0; r < len; ++r) {
            const f64 t = as<f64>(r) / fs;
            mixed[r] = ycol[r] * keel::cos(kTau * fc * t);
        }
        if (use_lpf) {
            KEEL_TRY(filtfilt(tf.b.as_ref(), tf.a.as_ref(), mixed.as_ref(),
                              MutArrayRef<f64>(ocol, len), scratch.allocator()));
        } else {
            for (usize r = 0; r < len; ++r) ocol[r] = mixed[r];
        }
        if (offset != 0.0) {
            for (usize r = 0; r < len; ++r) ocol[r] -= offset;
        }
    }
    return Error::ok();
}

Error vco(MatRef<f64> x, f64 fc, f64 range1, f64 fs, MutMatRef<f64> out) noexcept {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(fc) || !keel::is_finite(range1)) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) return Error::ok();
    const usize len = x.rows();
    const usize cols = x.cols();
    if (out.rows() != len || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const usize total = len * cols;
    const f64* x_ptr = x.data();
    f64* out_ptr = out.data();
    for (usize i = 0; i < total; ++i) {
        if (!(x_ptr[i] >= -1.0 && x_ptr[i] <= 1.0)) {
            return ErrorCode::InvalidArgument;
        }
    }
    for (usize c = 0; c < cols; ++c) {
        f64 cum = 0.0;
        for (usize n = 0; n < len; ++n) {
            const usize idx = c * len + n;
            cum += x_ptr[idx];
            const f64 t = as<f64>(n) / fs;
            out_ptr[idx] = keel::cos(kTau * fc * t + range1 * cum);
        }
    }
    return Error::ok();
}

} // namespace stem::signal
