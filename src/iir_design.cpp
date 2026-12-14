#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::signal {

namespace {

struct KeyedRoot {
    f64 key = 0.0;
    usize orig_idx = 0;
    c64 up;
};

Array<c64> order_roots_canonical(ArrayRef<c64> v, bool by_abs_real, bool key_desc, bool neg_first,
                                 Allocator* out_alloc, Allocator* scratch_alloc,
                                 bool reals_first = false) {
    auto is_near_real = [](c64 r) noexcept {
        return keel::abs(r.imag()) <= 1e-14 * (1.0 + keel::abs(r.real()));
    };
    Array<KeyedRoot> uppers(scratch_alloc);
    Array<c64> reals(scratch_alloc);
    Array<u8> used(v.size(), u8{0}, scratch_alloc);
    for (usize i = 0; i < v.size(); ++i) {
        if (used[i] != 0 || is_near_real(v[i])) {
            continue;
        }
        for (usize j = i + 1; j < v.size(); ++j) {
            if (used[j] != 0 || is_near_real(v[j])) {
                continue;
            }
            if (keel::abs(v[j] - keel::conj(v[i])) <= 1e-10 * (1.0 + keel::abs(v[i]))) {
                used[i] = 1;
                used[j] = 1;
                const c64 up = (v[i].imag() > 0.0) ? v[i] : v[j];
                const f64 key = by_abs_real ? keel::abs(up.real()) : up.imag();
                uppers.push_back(KeyedRoot{key, i, up});
                break;
            }
        }
    }
    for (usize i = 0; i < v.size(); ++i) {
        if (used[i] == 0) {
            reals.push_back(is_near_real(v[i]) ? c64(v[i].real(), 0.0) : v[i]);
        }
    }
    keel::sort(uppers, [key_desc](const KeyedRoot& a, const KeyedRoot& b) noexcept {
        if (a.key != b.key) {
            return key_desc ? (a.key > b.key) : (a.key < b.key);
        }
        return a.orig_idx < b.orig_idx;
    });
    Array<c64> out(out_alloc);
    out.reserve(v.size());
    if (reals_first) {
        for (usize i = 0; i < reals.size(); ++i) {
            out.push_back(reals[i]);
        }
    }
    for (usize i = 0; i < uppers.size(); ++i) {
        const c64 up = uppers[i].up;
        const c64 lo = keel::conj(up);
        out.push_back(neg_first ? lo : up);
        out.push_back(neg_first ? up : lo);
    }
    if (!reals_first) {
        for (usize i = 0; i < reals.size(); ++i) {
            out.push_back(reals[i]);
        }
    }
    return out;
}

f64 ellip_km(f64 m) noexcept {
    if (m >= 1.0) return Limits<f64>::infinity();
    if (m <= 0.0) return 0.5 * kPi;
    f64 a = 1.0;
    f64 b = keel::sqrt(1.0 - m);
    for (i32 i = 0; i < 64; ++i) {
        const f64 an = 0.5 * (a + b);
        const f64 bn = keel::sqrt(a * b);
        if (keel::abs(an - bn) < 1e-17 * an) {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    return kPi / (2.0 * a);
}

struct SnCnDn {
    f64 sn = 0.0;
    f64 cn = 1.0;
    f64 dn = 1.0;
};

SnCnDn ellipj_real(f64 u, f64 k) noexcept {
    const f64 m = k * k;
    if (m == 0.0) {
        return {keel::sin(u), keel::cos(u), 1.0};
    }
    if (m == 1.0) {
        const f64 t = keel::tanh(u);
        const f64 s = 1.0 / keel::cosh(u);
        return {t, s, s};
    }
    constexpr i32 kMax = 16;
    f64 a[kMax + 1]{};
    f64 c[kMax + 1]{};
    a[0] = 1.0;
    f64 b = keel::sqrt(1.0 - m);
    c[0] = keel::sqrt(m);
    i32 n = 0;
    for (i32 i = 1; i <= kMax; ++i) {
        const f64 an = 0.5 * (a[i - 1] + b);
        const f64 bn = keel::sqrt(a[i - 1] * b);
        const f64 cn = 0.5 * (a[i - 1] - b);
        a[i] = an;
        c[i] = cn;
        b = bn;
        n = i;
        if (keel::abs(cn) < 1e-15 * keel::abs(an)) {
            break;
        }
    }
    f64 phi = keel::ldexp(a[n] * u, n);
    for (i32 i = n; i >= 1; --i) {
        phi = 0.5 * (phi + keel::asin((c[i] / a[i]) * keel::sin(phi)));
    }
    const f64 sn = keel::sin(phi);
    return {sn, keel::cos(phi), keel::sqrt(1.0 - m * sn * sn)};
}

f64 asn_real(f64 z, f64 k) noexcept {
    if (z == 0.0) return 0.0;
    const f64 sign = (z < 0.0) ? -1.0 : 1.0;
    z = keel::abs(z);
    if (z >= 1.0) {
        return sign * ellip_km(k * k);
    }
    if (k >= 1.0 - 1e-12) {
        return sign * keel::atanh(z);
    }
    const f64 k_val = ellip_km(k * k);
    f64 lo = 0.0;
    f64 hi = k_val;
    for (i32 it = 0; it < 200; ++it) {
        const f64 mid = 0.5 * (lo + hi);
        const SnCnDn j = ellipj_real(mid, k);
        if (j.sn < z) lo = mid;
        else hi = mid;
        if ((hi - lo) < 1e-15 * (1.0 + k_val)) break;
    }
    return sign * 0.5 * (lo + hi);
}

f64 ellipdeg(i32 n, f64 k1) noexcept {
    const f64 k1_val = ellip_km(k1 * k1);
    const f64 k1p_val = ellip_km(1.0 - k1 * k1);
    const f64 target = k1p_val / k1_val / as<f64>(n);
    f64 lo = 1e-15;
    f64 hi = 1.0 - 1e-15;
    for (i32 it = 0; it < 200; ++it) {
        const f64 mid = 0.5 * (lo + hi);
        const f64 kmid = ellip_km(mid * mid);
        const f64 kpmid = ellip_km(1.0 - mid * mid);
        if (kpmid / kmid > target) lo = mid;
        else hi = mid;
        if (hi - lo < 1e-15 * (1.0 + keel::abs(mid))) break;
    }
    return 0.5 * (lo + hi);
}

c64 cd_complex(c64 uc, f64 k) noexcept {
    const f64 x = uc.real();
    const f64 y = uc.imag();
    const f64 kp = keel::sqrt(1.0 - k * k);
    const SnCnDn xv = ellipj_real(x, k);
    const SnCnDn yv = ellipj_real(y, kp);
    const f64 d = yv.cn * yv.cn + k * k * xv.sn * xv.sn * yv.sn * yv.sn;
    if (keel::abs(d) < 1e-300) {
        return c64(0.0, 0.0);
    }
    const c64 cn(xv.cn * yv.cn / d, -xv.sn * xv.dn * yv.sn * yv.dn / d);
    const c64 dn(xv.dn * yv.cn * yv.dn / d, -k * k * xv.sn * xv.cn * yv.sn / d);
    return cn / dn;
}

Array<c64> poly_mul_c64(ArrayRef<c64> a1, ArrayRef<c64> b1, Allocator* alloc) {
    Array<c64> r(a1.size() + b1.size() - 1, c64(0.0, 0.0), alloc);
    for (usize i = 0; i < a1.size(); ++i) {
        for (usize j = 0; j < b1.size(); ++j) {
            r[i + j] += a1[i] * b1[j];
        }
    }
    return r;
}

Array<c64> poly_mul_lin_c64(ArrayRef<c64> a1, c64 alpha_term, Allocator* alloc) {
    const c64 lin[2] = {c64(1.0, 0.0), -alpha_term};
    return poly_mul_c64(a1, ArrayRef<c64>(lin, 2), alloc);
}

Array<c64> taylor_about(ArrayRef<f64> c_hl, c64 p, Allocator* alloc) {
    Array<c64> c(c_hl.size(), c64(0.0, 0.0), alloc);
    for (usize i = 0; i < c_hl.size(); ++i) {
        c[i] = c64(c_hl[i], 0.0);
    }
    Array<c64> t(alloc);
    t.reserve(c_hl.size());
    while (!c.empty()) {
        if (c.size() == 1) {
            t.push_back(c[0]);
            break;
        }
        Array<c64> q(c.size() - 1, c64(0.0, 0.0), alloc);
        q[0] = c[0];
        for (usize i = 1; i + 1 < c.size(); ++i) {
            q[i] = c[i] + p * q[i - 1];
        }
        t.push_back(c[c.size() - 1] + p * q[q.size() - 1]);
        c = keel::move(q);
    }
    return t;
}

inline f64 prewarp_digital(f64 wn_norm) noexcept {
    return 2.0 * keel::tan(0.5 * kPi * wn_norm);
}

// Computes unit-delay analog Bessel poles (exact roots of theta_n(s) = 0) for 1 <= n <= 128
// without evaluating theta_n(s) (zero overflow & zero LHP recurrence cancellation).
// From Krall-Frink ODE s*theta_n''(s) - 2*(s + n)*theta_n'(s) + 2*n*theta_n(s) = 0,
// the root set {s_1..s_n} is uniquely determined by the Stieltjes algebraic system:
//   F_i(s) = sum_{j != i} 1 / (s_i - s_j) - 1 - n / s_i = 0   (i = 1..n).
Array<c64> compute_bessel_delay_poles(i32 n, Allocator* scratch_alloc) {
    const usize un = as<usize>(n);
    Array<c64> s(un, c64(0.0, 0.0), scratch_alloc);
    if (n == 1) {
        s[0] = c64(-1.0, 0.0);
        return s;
    }

    // Conjugate-paired LHP Olver arc initialization.
    const f64 fn = as<f64>(n);
    const f64 semi_re = 0.6627434193491816 * (fn + 0.5);
    const f64 semi_im = keel::max(0.8660254037844386, fn * 0.88);
    for (i32 k = 0; k < n; ++k) {
        const f64 phi = kPi * (2.0 * as<f64>(k) + 1.0) / (2.0 * fn);
        s[as<usize>(k)] =
            c64(-semi_re * keel::pow(keel::sin(phi), 0.75), semi_im * keel::cos(phi));
    }
    const usize half = un / 2;
    if ((un & usize{1}) != 0) {
        s[half] = c64(-semi_re, 0.0);
    }
    for (usize i = 0; i < half; ++i) {
        s[un - 1 - i] = keel::conj(s[i]);
    }

    Array<c64> jac(un * un, c64(0.0, 0.0), scratch_alloc);
    Array<c64> rhs(un, c64(0.0, 0.0), scratch_alloc);
    Array<c64> step(un, c64(0.0, 0.0), scratch_alloc);
    const f64 tol = 1e-14 * fn;

    for (i32 iter = 0; iter < 32; ++iter) {
        f64 max_res = 0.0;
        for (usize i = 0; i < un; ++i) {
            c64 sum1(0.0, 0.0);
            c64 sum2(0.0, 0.0);
            for (usize j = 0; j < un; ++j) {
                if (j == i) continue;
                const c64 inv = c64(1.0, 0.0) / (s[i] - s[j]);
                const c64 inv2 = inv * inv;
                sum1 += inv;
                sum2 += inv2;
                jac[i * un + j] = inv2;
            }
            const c64 inv_si = c64(1.0, 0.0) / s[i];
            const c64 fi = sum1 - c64(1.0, 0.0) - fn * inv_si;
            rhs[i] = fi;
            jac[i * un + i] = -sum2 + fn * (inv_si * inv_si);
            max_res = keel::max(max_res, keel::abs(fi));
        }
        if (max_res <= tol) {
            break;
        }

        // Gaussian elimination with partial pivoting (row-major un x un).
        for (usize col = 0; col < un; ++col) {
            usize piv = col;
            f64 best = keel::abs(jac[col * un + col]);
            for (usize r = col + 1; r < un; ++r) {
                const f64 m = keel::abs(jac[r * un + col]);
                if (m > best) {
                    best = m;
                    piv = r;
                }
            }
            if (piv != col) {
                for (usize c = col; c < un; ++c) {
                    keel::swap(jac[col * un + c], jac[piv * un + c]);
                }
                keel::swap(rhs[col], rhs[piv]);
            }
            const c64 diag = jac[col * un + col];
            if (keel::abs(diag) <= 1e-300) {
                continue;
            }
            const c64 inv_diag = c64(1.0, 0.0) / diag;
            for (usize r = col + 1; r < un; ++r) {
                const c64 factor = jac[r * un + col] * inv_diag;
                for (usize c = col + 1; c < un; ++c) {
                    jac[r * un + c] -= factor * jac[col * un + c];
                }
                rhs[r] -= factor * rhs[col];
            }
        }

        f64 max_step = 0.0;
        for (usize ri = un; ri > 0; --ri) {
            const usize r = ri - 1;
            c64 acc = rhs[r];
            for (usize c = r + 1; c < un; ++c) {
                acc -= jac[r * un + c] * step[c];
            }
            const c64 diag = jac[r * un + r];
            step[r] = (keel::abs(diag) > 1e-300) ? (acc / diag) : c64(0.0, 0.0);
            max_step = keel::max(max_step, keel::abs(step[r]));
        }

        f64 alpha = 1.0;
        while (alpha > 1e-4) {
            bool lhp_ok = true;
            for (usize i = 0; i < un; ++i) {
                if ((s[i] - alpha * step[i]).real() >= -1e-6) {
                    lhp_ok = false;
                    break;
                }
            }
            if (lhp_ok) break;
            alpha *= 0.5;
        }

        for (usize i = 0; i < un; ++i) {
            s[i] -= alpha * step[i];
        }
        // Lock exact complex-conjugate pairing at every Newton step.
        for (usize i = 0; i < half; ++i) {
            const usize j = un - 1 - i;
            const f64 re = 0.5 * (s[i].real() + s[j].real());
            const f64 im = 0.5 * (keel::abs(s[i].imag()) + keel::abs(s[j].imag()));
            s[i] = c64(re, im);
            s[j] = c64(re, -im);
        }
        if ((un & usize{1}) != 0) {
            s[half] = c64(s[half].real(), 0.0);
        }
        if (alpha * max_step <= 1e-15 * fn) {
            break;
        }
    }
    return s;
}

// Solves for omega_3dB > 0 where |H_phase(j * w)|^2 = 1/2 (given Phase-normalized poles).
f64 bessel_phase_3db_freq(ArrayRef<c64> phase_poles) noexcept {
    const f64 target = keel::log(2.0);
    auto eval_f = [&](f64 w) noexcept -> f64 {
        f64 sum_log = 0.0;
        for (usize i = 0; i < phase_poles.size(); ++i) {
            const f64 re = -phase_poles[i].real();
            const f64 im = w - phase_poles[i].imag();
            sum_log += keel::log(re * re + im * im);
        }
        return sum_log - target;
    };

    f64 lo = 0.0;
    f64 hi = 2.0;
    while (eval_f(hi) < 0.0 && hi < 1e6) {
        hi *= 2.0;
    }
    f64 w = 0.5 * (lo + hi);
    for (i32 it = 0; it < 64; ++it) {
        const f64 f = eval_f(w);
        if (keel::abs(f) <= 1e-15) break;
        if (f < 0.0) {
            lo = w;
        } else {
            hi = w;
        }
        // Derivative d/dw sum log(re^2 + (w - im)^2) = sum 2*(w - im) / (re^2 + (w - im)^2)
        f64 df = 0.0;
        for (usize i = 0; i < phase_poles.size(); ++i) {
            const f64 re = -phase_poles[i].real();
            const f64 im = w - phase_poles[i].imag();
            df += (2.0 * im) / (re * re + im * im);
        }
        const f64 nw = (df > 1e-14) ? (w - f / df) : (0.5 * (lo + hi));
        w = (nw > lo && nw < hi) ? nw : (0.5 * (lo + hi));
        if ((hi - lo) <= 1e-15 * (1.0 + w)) break;
    }
    return w;
}

// Overflow-safe real part of k * prod(-num_i) / prod(-den_j) (or general complex linear factors).
f64 safe_scaled_ratio_gain(f64 k, ArrayRef<c64> num_factors, ArrayRef<c64> den_factors) noexcept {
    if (k == 0.0) return 0.0;
    f64 log_mag = keel::log(keel::abs(k));
    c64 unit_phase((k < 0.0) ? -1.0 : 1.0, 0.0);
    for (usize i = 0; i < num_factors.size(); ++i) {
        const f64 m = keel::abs(num_factors[i]);
        if (m == 0.0) return 0.0;
        log_mag += keel::log(m);
        unit_phase *= (num_factors[i] / m);
    }
    for (usize j = 0; j < den_factors.size(); ++j) {
        const f64 m = keel::abs(den_factors[j]);
        if (m == 0.0) return Limits<f64>::quiet_nan();
        log_mag -= keel::log(m);
        unit_phase /= (den_factors[j] / m);
    }
    return keel::exp(log_mag) * unit_phase.real();
}

f64 safe_neg_roots_gain(f64 k, ArrayRef<c64> num_roots, ArrayRef<c64> den_roots) noexcept {
    if (k == 0.0) return 0.0;
    f64 log_mag = keel::log(keel::abs(k));
    c64 unit_phase((k < 0.0) ? -1.0 : 1.0, 0.0);
    for (usize i = 0; i < num_roots.size(); ++i) {
        const c64 nr = -num_roots[i];
        const f64 m = keel::abs(nr);
        if (m == 0.0) return 0.0;
        log_mag += keel::log(m);
        unit_phase *= (nr / m);
    }
    for (usize j = 0; j < den_roots.size(); ++j) {
        const c64 dr = -den_roots[j];
        const f64 m = keel::abs(dr);
        if (m == 0.0) return Limits<f64>::quiet_nan();
        log_mag -= keel::log(m);
        unit_phase /= (dr / m);
    }
    return keel::exp(log_mag) * unit_phase.real();
}

Result<ZpkResult> transform_proto_zpk(const ZpkResult& proto, ArrayRef<f64> wn, FilterType ftype,
                                      bool analog, Allocator* alloc) {
    const bool is_band = (ftype == FilterType::Bandpass || ftype == FilterType::Bandstop);
    if (is_band ? (wn.size() != 2) : (wn.size() != 1)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < wn.size(); ++i) {
        if (!keel::is_finite(wn[i]) || !(wn[i] > 0.0) || (!analog && !(wn[i] < 1.0))) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (is_band && !(wn[0] < wn[1])) {
        return ErrorCode::InvalidArgument;
    }

    f64 wo_analog[2] = {0.0, 0.0};
    for (usize i = 0; i < wn.size(); ++i) {
        wo_analog[i] = analog ? wn[i] : prewarp_digital(wn[i]);
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* xalloc = analog ? alloc : scratch.allocator();
    Result<ZpkResult> xform_res = ErrorCode::InvalidArgument;
    if (ftype == FilterType::Lowpass) {
        xform_res = lp2lp(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo_analog[0], xalloc);
    } else if (ftype == FilterType::Highpass) {
        xform_res = lp2hp(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo_analog[0], xalloc);
    } else {
        const f64 wo = keel::sqrt(wo_analog[0] * wo_analog[1]);
        const f64 bw = wo_analog[1] - wo_analog[0];
        if (ftype == FilterType::Bandpass) {
            xform_res = lp2bp(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo, bw, xalloc);
        } else {
            xform_res = lp2bs(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo, bw, xalloc);
        }
    }
    if (!xform_res.is_ok()) {
        return xform_res.error();
    }
    if (analog) {
        ZpkResult out = keel::move(xform_res).value();
        out.p = order_roots_canonical(out.p.as_ref(), false, true, false, alloc,
                                      scratch.allocator(), false);
        return out;
    }
    const ZpkResult& xform = xform_res.value();
    KEEL_TRY_ASSIGN(ZpkResult dig,
                    bilinear_zpk(xform.z.as_ref(), xform.p.as_ref(), xform.k, 1.0, 0.0, alloc));
    dig.p = order_roots_canonical(dig.p.as_ref(), false, true, false, alloc,
                                  scratch.allocator(), false);
    return dig;
}

Result<TfResult> finish_iir_design(const ZpkResult& proto, ArrayRef<f64> wn, FilterType ftype,
                                   bool analog, Allocator* alloc) {
    const bool is_band = (ftype == FilterType::Bandpass || ftype == FilterType::Bandstop);
    if (is_band ? (wn.size() != 2) : (wn.size() != 1)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < wn.size(); ++i) {
        if (!keel::is_finite(wn[i]) || !(wn[i] > 0.0) || (!analog && !(wn[i] < 1.0))) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (is_band && !(wn[0] < wn[1])) {
        return ErrorCode::InvalidArgument;
    }

    f64 wo_analog[2] = {0.0, 0.0};
    for (usize i = 0; i < wn.size(); ++i) {
        wo_analog[i] = analog ? wn[i] : prewarp_digital(wn[i]);
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Result<ZpkResult> xform_res = ErrorCode::InvalidArgument;
    if (ftype == FilterType::Lowpass) {
        xform_res = lp2lp(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo_analog[0],
                          scratch.allocator());
    } else if (ftype == FilterType::Highpass) {
        xform_res = lp2hp(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo_analog[0],
                          scratch.allocator());
    } else {
        const f64 wo = keel::sqrt(wo_analog[0] * wo_analog[1]);
        const f64 bw = wo_analog[1] - wo_analog[0];
        if (ftype == FilterType::Bandpass) {
            xform_res = lp2bp(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo, bw,
                              scratch.allocator());
        } else {
            xform_res = lp2bs(proto.z.as_ref(), proto.p.as_ref(), proto.k, wo, bw,
                              scratch.allocator());
        }
    }
    if (!xform_res.is_ok()) {
        return xform_res.error();
    }
    const ZpkResult& xform = xform_res.value();

    Allocator* salloc = scratch.allocator();
    Array<f64> b_raw = stem::poly::from_roots(xform.z.as_ref(), salloc);
    for (usize i = 0; i < b_raw.size(); ++i) {
        b_raw[i] *= xform.k;
    }

    if (analog) {
        Array<f64> a = stem::poly::from_roots(xform.p.as_ref(), alloc);
        const usize out_b_len = keel::max(b_raw.size(), a.size());
        Array<f64> b(out_b_len, 0.0, alloc);
        const usize off = out_b_len - b_raw.size();
        for (usize i = 0; i < b_raw.size(); ++i) {
            b[off + i] = b_raw[i];
        }
        return TfResult{keel::move(b), keel::move(a)};
    }

    Array<f64> a = stem::poly::from_roots(xform.p.as_ref(), salloc);
    if (b_raw.size() < a.size()) {
        Array<f64> b_pad(a.size(), 0.0, salloc);
        const usize off = a.size() - b_raw.size();
        for (usize i = 0; i < b_raw.size(); ++i) {
            b_pad[off + i] = b_raw[i];
        }
        b_raw = keel::move(b_pad);
    }
    return bilinear(b_raw.as_ref(), a.as_ref(), 1.0, 0.0, alloc);
}

inline f64 prewarp_wp(f64 w, bool analog) noexcept {
    return analog ? w : keel::tan(0.5 * kPi * w);
}

inline f64 dewarp_wp(f64 omega, bool analog) noexcept {
    return analog ? omega : ((2.0 / kPi) * keel::atan(omega));
}

struct OrdNorm {
    f64 ratio = 0.0;
    f64 wo_passband = 0.0;
    f64 wo_stopband = 0.0;
    f64 wo_low = 0.0;
    f64 wo_high = 0.0;
    FilterType ftype = FilterType::Lowpass;
};

Error normalise_ord(ArrayRef<f64> wp, ArrayRef<f64> ws, bool analog, OrdNorm& n,
                    bool tighten_bs = true) noexcept {
    if (wp.size() != ws.size() || (wp.size() != 1 && wp.size() != 2)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < wp.size(); ++i) {
        if (!keel::is_finite(wp[i]) || !keel::is_finite(ws[i]) || !(wp[i] > 0.0) || !(ws[i] > 0.0) ||
            (!analog && (!(wp[i] < 1.0) || !(ws[i] < 1.0)))) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (wp.size() == 1) {
        const f64 op = prewarp_wp(wp[0], analog);
        const f64 os = prewarp_wp(ws[0], analog);
        if (op == os) {
            return ErrorCode::InvalidArgument;
        }
        if (op < os) {
            n.ftype = FilterType::Lowpass;
            n.ratio = os / op;
        } else {
            n.ftype = FilterType::Highpass;
            n.ratio = op / os;
        }
        n.wo_passband = op;
        n.wo_stopband = os;
        return Error::ok();
    }
    if (!(wp[0] < wp[1]) || !(ws[0] < ws[1])) {
        return ErrorCode::InvalidArgument;
    }
    f64 op1 = prewarp_wp(wp[0], analog);
    f64 op2 = prewarp_wp(wp[1], analog);
    const f64 os1 = prewarp_wp(ws[0], analog);
    const f64 os2 = prewarp_wp(ws[1], analog);
    const bool bp = (os1 < op1 && op2 < os2);
    const bool bs = (op1 < os1 && os2 < op2);
    if (!bp && !bs) {
        return ErrorCode::InvalidArgument;
    }
    n.ftype = bp ? FilterType::Bandpass : FilterType::Bandstop;
    if (bp) {
        const f64 wo = keel::sqrt(op1 * op2);
        const f64 bw = op2 - op1;
        n.wo_low = op1;
        n.wo_high = op2;
        const f64 m1 = keel::abs((os1 * os1 - wo * wo) / (bw * os1));
        const f64 m2 = keel::abs((os2 * os2 - wo * wo) / (bw * os2));
        n.ratio = keel::min(m1, m2);
    } else {
        if (tighten_bs) {
            const f64 os_prod = os1 * os2;
            if (op1 * op2 < os_prod) {
                op1 = os_prod / op2;
            } else {
                op2 = os_prod / op1;
            }
        }
        const f64 wo = keel::sqrt(op1 * op2);
        const f64 bw = op2 - op1;
        n.wo_low = op1;
        n.wo_high = op2;
        const f64 m1 = keel::abs((bw * os1) / (os1 * os1 - wo * wo));
        const f64 m2 = keel::abs((bw * os2) / (os2 * os2 - wo * wo));
        n.ratio = keel::min(m1, m2);
    }
    if (!(n.ratio > 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    return Error::ok();
}

f64 remlpord(f64 f1, f64 f2, f64 d1, f64 d2) noexcept {
    static constexpr f64 kAA[3][3] = {
        {-4.278e-01, -4.761e-01, 0.0},
        {-5.941e-01,  7.114e-02, 0.0},
        {-2.660e-03,  5.309e-03, 0.0},
    };
    const f64 ld1 = keel::log10(d1);
    const f64 ld2 = keel::log10(d2);
    const f64 v[3] = {1.0, ld1, ld1 * ld1};
    const f64 w[3] = {1.0, ld2, ld2 * ld2};
    f64 d = 0.0;
    for (i32 i = 0; i < 3; ++i) {
        for (i32 j = 0; j < 3; ++j) {
            d += v[i] * kAA[i][j] * w[j];
        }
    }
    const f64 fk = 11.01217 + 0.51244 * (ld1 - ld2);
    const f64 df = keel::abs(f2 - f1);
    return d / df - fk * df + 1.0;
}

f64 kaiser_beta(f64 atten) noexcept {
    if (atten > 50.0) return 0.1102 * (atten - 8.7);
    if (atten >= 21.0) return 0.5842 * keel::pow(atten - 21.0, 0.4) + 0.07886 * (atten - 21.0);
    return 0.0;
}

struct KaisLpRes {
    f64 l = 0.0;
    f64 beta = 0.0;
};

KaisLpRes kaislpord(f64 f1, f64 f2, f64 d1, f64 d2) noexcept {
    const f64 delta = keel::min(d1, d2);
    const f64 atten = -20.0 * keel::log10(delta);
    const f64 d = (atten - 7.95) / (kTau * 2.285);
    const f64 l = d / keel::abs(f2 - f1) + 1.0;
    return {l, kaiser_beta(atten)};
}

} // namespace

// ============================================================================
// Analog Prototypes
// ============================================================================

Result<ZpkResult> buttap(i32 n, Allocator* alloc) {
    if (n < 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    ZpkResult out{Array<c64>(alloc), Array<c64>(alloc), 1.0};
    Array<c64> p(as<usize>(n), c64(0.0, 0.0), scratch.allocator());
    for (i32 k = 1; k <= n; ++k) {
        const f64 theta = kPi * (2.0 * as<f64>(k) - 1.0) / (2.0 * as<f64>(n)) + 0.5 * kPi;
        p[as<usize>(k - 1)] = keel::polar(1.0, theta);
    }
    out.p = order_roots_canonical(p.as_ref(), false, true, false, alloc, scratch.allocator());
    return out;
}

Result<ZpkResult> cheb1ap(i32 n, f64 rp_db, Allocator* alloc) {
    if (n <= 0 || !keel::is_finite(rp_db) || !(rp_db > 0.0)) return ErrorCode::InvalidArgument;
    const f64 eps = keel::sqrt(keel::pow(10.0, rp_db / 10.0) - 1.0);
    const f64 mu = keel::asinh(1.0 / eps) / as<f64>(n);
    ZpkResult out{Array<c64>(alloc), Array<c64>(as<usize>(n), c64(0.0, 0.0), alloc), 1.0};
    for (i32 k = 1; k <= n; ++k) {
        const f64 theta = kPi * (2.0 * as<f64>(k) - 1.0) / (2.0 * as<f64>(n));
        out.p[as<usize>(k - 1)] =
            c64(-keel::sinh(mu) * keel::sin(theta), keel::cosh(mu) * keel::cos(theta));
    }
    c64 kc(1.0, 0.0);
    for (usize i = 0; i < out.p.size(); ++i) {
        kc *= -out.p[i];
    }
    f64 k = kc.real();
    if ((n % 2) == 0) {
        k /= keel::sqrt(1.0 + eps * eps);
    }
    out.k = k;
    return out;
}

Result<ZpkResult> cheb2ap(i32 n, f64 rs_db, Allocator* alloc) {
    if (n <= 0 || !keel::is_finite(rs_db) || !(rs_db > 0.0)) return ErrorCode::InvalidArgument;
    const f64 delta = 1.0 / keel::sqrt(keel::pow(10.0, rs_db / 10.0) - 1.0);
    const f64 mu = keel::asinh(1.0 / delta) / as<f64>(n);

    ArenaTemp scratch = keel::get_scratch(alloc);
    ZpkResult out{Array<c64>(alloc), Array<c64>(as<usize>(n), c64(0.0, 0.0), alloc), 1.0};
    Array<c64> z(scratch.allocator());
    for (i32 k = 1; k <= n; ++k) {
        const f64 theta = kPi * (2.0 * as<f64>(k) - 1.0) / (2.0 * as<f64>(n));
        const c64 p1(-keel::sinh(mu) * keel::sin(theta), keel::cosh(mu) * keel::cos(theta));
        out.p[as<usize>(k - 1)] = c64(1.0, 0.0) / p1;
    }
    for (i32 k = 1; k <= n; ++k) {
        const f64 theta = kPi * (2.0 * as<f64>(k) - 1.0) / (2.0 * as<f64>(n));
        const f64 c = keel::cos(theta);
        if (keel::abs(c) < 1e-12) continue;
        z.push_back(c64(0.0, 1.0 / c));
    }
    out.z = order_roots_canonical(z.as_ref(), false, false, false, alloc, scratch.allocator());

    c64 num(1.0, 0.0);
    c64 den(1.0, 0.0);
    for (usize i = 0; i < out.p.size(); ++i) num *= -out.p[i];
    for (usize i = 0; i < out.z.size(); ++i) den *= -out.z[i];
    out.k = (keel::abs(den) > 0.0) ? (num / den).real() : num.real();
    return out;
}

Result<ZpkResult> besselap(i32 n, Allocator* alloc) {
    return besselap(n, BesselNorm::Phase, alloc);
}

Result<ZpkResult> besselap(i32 n, BesselNorm norm, Allocator* alloc) {
    if (n < 0 || n > 128) {
        return ErrorCode::InvalidArgument;
    }
    switch (norm) {
    case BesselNorm::Phase:
    case BesselNorm::Delay:
    case BesselNorm::Mag:
        break;
    default:
        return ErrorCode::InvalidArgument;
    }

    ZpkResult out{Array<c64>(alloc), Array<c64>(alloc), 1.0};
    if (n == 0) {
        return out;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> poles = compute_bessel_delay_poles(n, scratch.allocator());

    // Log of (2n - 1)!! = sum_{k=1..n} ln(2k - 1)
    f64 log_b0 = 0.0;
    for (i32 k = 1; k <= n; ++k) {
        log_b0 += keel::log(as<f64>(2 * k - 1));
    }

    if (norm == BesselNorm::Delay) {
        out.p = order_roots_canonical(poles.as_ref(), false, true, true, alloc,
                                      scratch.allocator(), true);
        out.k = keel::exp(log_b0);
        return out;
    }

    const f64 phase_scale = keel::exp(-log_b0 / as<f64>(n));
    for (usize i = 0; i < poles.size(); ++i) {
        poles[i] *= phase_scale;
    }

    if (norm == BesselNorm::Phase) {
        out.p = order_roots_canonical(poles.as_ref(), false, true, true, alloc,
                                      scratch.allocator(), true);
        out.k = 1.0;
        return out;
    }

    // BesselNorm::Mag: normalize poles so |H(j * 1)| = 1 / sqrt(2) (-3 dB at omega = 1).
    const f64 w_3db = bessel_phase_3db_freq(poles.as_ref());
    const f64 inv_w = 1.0 / w_3db;
    for (usize i = 0; i < poles.size(); ++i) {
        poles[i] *= inv_w;
    }
    out.p = order_roots_canonical(poles.as_ref(), false, true, true, alloc,
                                  scratch.allocator(), true);
    out.k = keel::exp(-as<f64>(n) * keel::log(w_3db));
    return out;
}

Result<ZpkResult> ellipap(i32 n, f64 rp_db, f64 rs_db, Allocator* alloc) {
    if (n < 0 || !keel::is_finite(rp_db) || !keel::is_finite(rs_db) || !(rp_db > 0.0) ||
        !(rs_db > 0.0) || !(rs_db > rp_db)) {
        return ErrorCode::InvalidArgument;
    }
    ZpkResult out{Array<c64>(alloc), Array<c64>(alloc), 1.0};
    if (n == 0) {
        out.k = keel::pow(10.0, -rp_db / 20.0);
        return out;
    }

    const f64 eps2 = keel::pow(10.0, rp_db / 10.0) - 1.0;
    const f64 eps = keel::sqrt(eps2);
    const f64 astop = keel::pow(10.0, rs_db / 10.0) - 1.0;
    const f64 k1 = eps / keel::sqrt(astop);
    const f64 k = ellipdeg(n, k1);
    const f64 cap_k = ellip_km(k * k);
    const f64 k1p = keel::sqrt(1.0 - k1 * k1);
    const f64 cap_k1 = ellip_km(k1 * k1);
    const f64 v0 = asn_real(1.0 / keel::sqrt(1.0 + eps2), k1p) * cap_k / (as<f64>(n) * cap_k1);

    ArenaTemp scratch = keel::get_scratch(alloc);
    const i32 l = n / 2;
    Array<c64> zeros(scratch.allocator());
    Array<c64> poles(scratch.allocator());
    zeros.reserve(as<usize>(2 * l));
    poles.reserve(as<usize>(n));

    for (i32 i = 1; i <= l; ++i) {
        const f64 ui_abs = (2.0 * as<f64>(i) - 1.0) / as<f64>(n) * cap_k;
        const SnCnDn zv = ellipj_real(ui_abs, k);
        const f64 zeta = zv.cn / zv.dn;
        const f64 zim = 1.0 / (k * zeta);
        zeros.push_back(c64(0.0, zim));
        zeros.push_back(c64(0.0, -zim));

        const c64 cd_p = cd_complex(c64(ui_abs, -v0), k);
        const c64 pole = c64(0.0, 1.0) * cd_p;
        poles.push_back(pole);
        poles.push_back(keel::conj(pole));
    }
    if ((n % 2) == 1) {
        const f64 kp = keel::sqrt(1.0 - k * k);
        const SnCnDn vv = ellipj_real(v0, kp);
        poles.push_back(c64(-vv.sn / vv.cn, 0.0));
    }

    out.z = order_roots_canonical(zeros.as_ref(), false, true, true, alloc, scratch.allocator());
    out.p = order_roots_canonical(poles.as_ref(), true, true, true, alloc, scratch.allocator());

    f64 gain = safe_neg_roots_gain(1.0, out.p.as_ref(), out.z.as_ref());
    if ((n % 2) == 0) {
        gain /= keel::sqrt(1.0 + eps2);
    }
    out.k = gain;
    return out;
}

// ============================================================================
// Frequency Transformations
// ============================================================================

Result<ZpkResult> lp2lp(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo, Allocator* alloc) {
    if (!keel::is_finite(wo) || !(wo > 0.0)) return ErrorCode::InvalidArgument;
    ZpkResult out{
        Array<c64>(z.size(), c64(0.0, 0.0), alloc),
        Array<c64>(p.size(), c64(0.0, 0.0), alloc),
        1.0,
    };
    for (usize i = 0; i < z.size(); ++i) out.z[i] = z[i] * wo;
    for (usize i = 0; i < p.size(); ++i) out.p[i] = p[i] * wo;
    const i32 deg_diff = as<i32>(p.size()) - as<i32>(z.size());
    out.k = k * keel::pow(wo, as<f64>(deg_diff));
    return out;
}

Result<ZpkResult> lp2hp(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo, Allocator* alloc) {
    if (!keel::is_finite(wo) || !(wo > 0.0)) return ErrorCode::InvalidArgument;
    const i32 m = as<i32>(z.size());
    const i32 n = as<i32>(p.size());
    ZpkResult out{Array<c64>(alloc), Array<c64>(p.size(), c64(0.0, 0.0), alloc), 1.0};
    out.z.reserve(keel::max(z.size(), p.size()));

    for (usize i = 0; i < z.size(); ++i) {
        out.z.push_back(c64(wo, 0.0) / z[i]);
    }
    for (usize i = 0; i < p.size(); ++i) {
        out.p[i] = c64(wo, 0.0) / p[i];
    }
    for (i32 i = 0; i < n - m; ++i) {
        out.z.push_back(c64(0.0, 0.0));
    }
    out.k = safe_neg_roots_gain(k, z, p);
    return out;
}

Result<ZpkResult> lp2bp(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo, f64 bw, Allocator* alloc) {
    if (!keel::is_finite(wo) || !(wo > 0.0) || !keel::is_finite(bw) || !(bw > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 m = as<i32>(z.size());
    const i32 n = as<i32>(p.size());
    ZpkResult out{Array<c64>(alloc), Array<c64>(alloc), 1.0};
    out.z.reserve(2 * z.size() + as<usize>(keel::max(0, n - m)));
    out.p.reserve(2 * p.size());

    auto push_pair = [&](c64 x, Array<c64>& dst) {
        const c64 b = bw * x;
        const c64 disc = keel::sqrt(b * b - 4.0 * wo * wo);
        dst.push_back((b + disc) * 0.5);
        dst.push_back((b - disc) * 0.5);
    };
    for (usize i = 0; i < z.size(); ++i) push_pair(z[i], out.z);
    for (usize i = 0; i < p.size(); ++i) push_pair(p[i], out.p);
    for (i32 i = 0; i < n - m; ++i) out.z.push_back(c64(0.0, 0.0));
    out.k = k * keel::pow(bw, as<f64>(n - m));
    return out;
}

Result<ZpkResult> lp2bs(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 wo, f64 bw, Allocator* alloc) {
    if (!keel::is_finite(wo) || !(wo > 0.0) || !keel::is_finite(bw) || !(bw > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const i32 m = as<i32>(z.size());
    const i32 n = as<i32>(p.size());
    ZpkResult out{Array<c64>(alloc), Array<c64>(alloc), 1.0};
    out.z.reserve(2 * z.size() + 2 * as<usize>(keel::max(0, n - m)));
    out.p.reserve(2 * p.size());

    auto push_pair = [&](c64 x, Array<c64>& dst) {
        const c64 a = x;
        const c64 b(-bw, 0.0);
        const c64 c = x * (wo * wo);
        const c64 disc = keel::sqrt(b * b - 4.0 * a * c);
        dst.push_back((-b + disc) / (2.0 * a));
        dst.push_back((-b - disc) / (2.0 * a));
    };
    for (usize i = 0; i < z.size(); ++i) {
        push_pair(z[i], out.z);
    }
    for (usize i = 0; i < p.size(); ++i) {
        push_pair(p[i], out.p);
    }
    for (i32 i = 0; i < n - m; ++i) {
        out.z.push_back(c64(0.0, wo));
        out.z.push_back(c64(0.0, -wo));
    }
    out.k = safe_neg_roots_gain(k, z, p);
    return out;
}

// ============================================================================
// Bilinear, Impinvar & Freqs
// ============================================================================

Result<TfResult> bilinear(ArrayRef<f64> b, ArrayRef<f64> a, f64 fs, f64 fp, Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(fp) || fp < 0.0 ||
        fp >= 0.5 * fs) {
        return ErrorCode::InvalidArgument;
    }
    if (b.empty() || a.empty()) {
        return TfResult{Array<f64>(alloc), Array<f64>(alloc)};
    }
    const i32 nb = as<i32>(b.size()) - 1;
    const i32 na = as<i32>(a.size()) - 1;

    f64 fs_eff = fs;
    if (fp > 0.0) {
        const f64 wp = kTau * fp;
        fs_eff = wp / (2.0 * keel::tan(wp / (2.0 * fs)));
    }
    const f64 k_scale = 2.0 * fs_eff;
    const i32 m = keel::max(na, nb);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* s_alloc = scratch.allocator();
    auto poly_pow = [s_alloc](f64 alpha, i32 p) {
        Array<f64> r(1, 1.0, s_alloc);
        for (i32 i = 0; i < p; ++i) {
            Array<f64> nr(r.size() + 1, 0.0, s_alloc);
            for (usize j = 0; j < r.size(); ++j) {
                nr[j] += r[j];
                nr[j + 1] += alpha * r[j];
            }
            r = keel::move(nr);
        }
        return r;
    };

    auto subst = [&](ArrayRef<f64> c, i32 deg, i32 order) {
        Array<f64> r(as<usize>(order + 1), 0.0, alloc);
        Array<f64> kpow(as<usize>(deg + 1), 1.0, s_alloc);
        for (i32 i = 1; i <= deg; ++i) {
            kpow[as<usize>(i)] = kpow[as<usize>(i - 1)] * k_scale;
        }
        for (i32 i = 0; i <= deg; ++i) {
            const Array<f64> pa = poly_pow(-1.0, i);
            const Array<f64> pb = poly_pow(1.0, order - i);
            Array<f64> cv(pa.size() + pb.size() - 1, 0.0, s_alloc);
            for (usize j = 0; j < pa.size(); ++j) {
                for (usize k = 0; k < pb.size(); ++k) {
                    cv[j + k] += pa[j] * pb[k];
                }
            }
            const f64 sc = c[as<usize>(deg - i)] * kpow[as<usize>(i)];
            for (usize j = 0; j < cv.size(); ++j) {
                r[j] += sc * cv[j];
            }
        }
        return r;
    };

    TfResult out{subst(b, nb, m), subst(a, na, m)};
    const f64 a0 = out.a.empty() ? 1.0 : out.a[0];
    if (keel::abs(a0) > 1e-300) {
        for (usize i = 0; i < out.b.size(); ++i) out.b[i] /= a0;
        for (usize i = 0; i < out.a.size(); ++i) out.a[i] /= a0;
    }
    return out;
}

Result<ZpkResult> bilinear_zpk(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 fs, f64 fp,
                               Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(fp) || fp < 0.0 ||
        fp >= 0.5 * fs || !keel::is_finite(k) || z.size() > p.size()) {
        return ErrorCode::InvalidArgument;
    }
    f64 fs_eff = fs;
    if (fp > 0.0) {
        const f64 wp = kTau * fp;
        fs_eff = wp / (2.0 * keel::tan(wp / (2.0 * fs)));
    }
    const f64 fs2 = 2.0 * fs_eff;
    const c64 cfs2(fs2, 0.0);

    const usize nz = z.size();
    const usize np = p.size();
    const usize n_inf = np - nz;
    ZpkResult out{
        Array<c64>(np, c64(-1.0, 0.0), alloc),
        Array<c64>(np, c64(0.0, 0.0), alloc),
        0.0,
    };

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> num_terms(nz, c64(0.0, 0.0), scratch.allocator());
    Array<c64> den_terms(np, c64(0.0, 0.0), scratch.allocator());

    for (usize i = 0; i < nz; ++i) {
        const c64 den = cfs2 - z[i];
        if (!(keel::abs(den) > 0.0)) {
            return ErrorCode::InvalidArgument;
        }
        out.z[n_inf + i] = (cfs2 + z[i]) / den;
        num_terms[i] = den;
    }
    for (usize j = 0; j < np; ++j) {
        const c64 den = cfs2 - p[j];
        if (!(keel::abs(den) > 0.0)) {
            return ErrorCode::InvalidArgument;
        }
        out.p[j] = (cfs2 + p[j]) / den;
        den_terms[j] = den;
    }
    auto flip_neg_conj_pairs = [](MutArrayRef<c64> arr) noexcept {
        for (usize i = 0; i + 1 < arr.size(); ++i) {
            if (arr[i].imag() < -1e-12 &&
                keel::abs(arr[i + 1] - keel::conj(arr[i])) <= 1e-10 * (1.0 + keel::abs(arr[i]))) {
                const c64 tmp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = tmp;
                ++i;
            }
        }
    };
    if (nz > 1) {
        flip_neg_conj_pairs(out.z.as_mut_ref().slice(n_inf, nz));
    }
    flip_neg_conj_pairs(out.p.as_mut_ref());

    out.k = safe_scaled_ratio_gain(k, num_terms.as_ref(), den_terms.as_ref());
    if (!keel::is_finite(out.k)) {
        return ErrorCode::InvalidArgument;
    }
    return out;
}

Result<TfResult> impinvar(ArrayRef<f64> b, ArrayRef<f64> a, f64 fs, Allocator* alloc) {
    return impinvar(b, a, fs, 1e-3, alloc);
}

Result<TfResult> impinvar(ArrayRef<f64> b_in, ArrayRef<f64> a_in, f64 fs, f64 tol,
                          Allocator* alloc) {
    if (!keel::is_finite(fs) || !(fs > 0.0) || !keel::is_finite(tol) || !(tol > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    auto strip_lead = [](ArrayRef<f64> v) noexcept -> ArrayRef<f64> {
        usize start = 0;
        while (start + 1 < v.size() && v[start] == 0.0) {
            ++start;
        }
        return v.slice(start, v.size() - start);
    };
    const ArrayRef<f64> b = strip_lead(b_in);
    const ArrayRef<f64> a = strip_lead(a_in);
    if (a.size() < 2 || b.empty() || b.size() >= a.size()) {
        return ErrorCode::InvalidArgument;
    }
    const i32 n = as<i32>(a.size()) - 1;
    const f64 t_step = 1.0 / fs;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* s_alloc = scratch.allocator();

    KEEL_TRY_ASSIGN(const Array<c64> pv, stem::poly::roots(a, s_alloc));
    if (as<i32>(pv.size()) != n) {
        return ErrorCode::InvalidArgument;
    }

    auto same_pole = [&](c64 q, c64 p) noexcept {
        return keel::abs(q - p) <= tol * keel::max(1.0, keel::abs(p));
    };
    Array<c64> distinct(s_alloc);
    Array<i32> mult(s_alloc);
    {
        Array<u8> used(as<usize>(n), u8{0}, s_alloc);
        for (i32 k = 0; k < n; ++k) {
            if (used[as<usize>(k)] != 0) continue;
            c64 sum = pv[as<usize>(k)];
            i32 m = 1;
            used[as<usize>(k)] = 1;
            for (i32 j = k + 1; j < n; ++j) {
                if (used[as<usize>(j)] == 0 && same_pole(pv[as<usize>(j)], pv[as<usize>(k)])) {
                    used[as<usize>(j)] = 1;
                    sum += pv[as<usize>(j)];
                    ++m;
                }
            }
            c64 p = sum / as<f64>(m);
            if (m >= 2) {
                for (i32 it = 0; it < 12; ++it) {
                    const Array<c64> tv = taylor_about(a, p, s_alloc);
                    if (as<usize>(m) >= tv.size()) break;
                    const c64 den = as<f64>(m) * tv[as<usize>(m)];
                    if (keel::abs(den) < 1e-300) break;
                    const c64 step = tv[as<usize>(m - 1)] / den;
                    p -= step;
                    if (keel::abs(step) <= 1e-15 * keel::max(1.0, keel::abs(p))) break;
                }
            }
            distinct.push_back(p);
            mult.push_back(m);
        }
    }

    i32 max_m = 1;
    for (usize i = 0; i < mult.size(); ++i) {
        if (mult[i] > max_m) max_m = mult[i];
    }

    Array<c64> alpha(s_alloc);
    alpha.reserve(as<usize>(n));
    for (usize di = 0; di < distinct.size(); ++di) {
        const c64 a_alpha = keel::exp(distinct[di] * t_step);
        for (i32 t = 0; t < mult[di]; ++t) {
            alpha.push_back(a_alpha);
        }
    }
    Array<c64> ad(1, c64(1.0, 0.0), s_alloc);
    for (usize i = 0; i < alpha.size(); ++i) {
        ad = poly_mul_lin_c64(ad.as_ref(), alpha[i], s_alloc);
    }

    Array<Array<c64>> npoly(s_alloc);
    npoly.reserve(as<usize>(max_m + 1));
    for (i32 m = 0; m <= max_m; ++m) {
        npoly.push_back(Array<c64>(s_alloc));
    }
    npoly[1].push_back(c64(1.0, 0.0));
    for (i32 m = 1; m < max_m; ++m) {
        const Array<c64>& nm = npoly[as<usize>(m)];
        Array<c64> s(nm.size() + 1, c64(0.0, 0.0), s_alloc);
        for (usize i = 1; i < nm.size(); ++i) {
            const c64 d = as<f64>(i) * nm[i];
            s[i - 1] += d;
            s[i] -= d;
        }
        for (usize i = 0; i < nm.size(); ++i) {
            s[i] += as<f64>(m) * nm[i];
        }
        Array<c64> nm1(s.size() + 1, c64(0.0, 0.0), s_alloc);
        for (usize i = 0; i < s.size(); ++i) {
            nm1[i + 1] = s[i];
        }
        npoly[as<usize>(m + 1)] = keel::move(nm1);
    }

    Array<c64> bd(as<usize>(n), c64(0.0, 0.0), s_alloc);
    for (usize di = 0; di < distinct.size(); ++di) {
        const c64 p = distinct[di];
        const i32 m_ord = mult[di];
        const c64 a_alpha = keel::exp(p * t_step);

        const Array<c64> ta = taylor_about(a, p, s_alloc);
        const Array<c64> tb = taylor_about(b, p, s_alloc);
        auto atil = [&](i32 idx) noexcept -> c64 {
            const usize k = as<usize>(m_ord + idx);
            return (k < ta.size()) ? ta[k] : c64(0.0, 0.0);
        };
        Array<c64> cc(as<usize>(m_ord), c64(0.0, 0.0), s_alloc);
        for (i32 j = 0; j < m_ord; ++j) {
            c64 acc = (as<usize>(j) < tb.size()) ? tb[as<usize>(j)] : c64(0.0, 0.0);
            for (i32 i = 1; i <= j; ++i) {
                acc -= atil(i) * cc[as<usize>(j - i)];
            }
            cc[as<usize>(j)] = acc / atil(0);
        }

        Array<c64> cp(1, c64(1.0, 0.0), s_alloc);
        for (usize dj = 0; dj < distinct.size(); ++dj) {
            if (dj == di) continue;
            const c64 aj = keel::exp(distinct[dj] * t_step);
            for (i32 t = 0; t < mult[dj]; ++t) {
                cp = poly_mul_lin_c64(cp.as_ref(), aj, s_alloc);
            }
        }

        for (i32 m = 1; m <= m_ord; ++m) {
            const c64 rm = cc[as<usize>(m_ord - m)];
            f64 fact = 1.0;
            for (i32 q = 2; q < m; ++q) fact *= as<f64>(q);
            const c64 sc = rm * keel::pow(t_step, as<f64>(m)) / fact;

            const Array<c64>& nm = npoly[as<usize>(m)];
            Array<c64> nz(nm.size(), c64(0.0, 0.0), s_alloc);
            c64 apw(1.0, 0.0);
            for (usize i = 0; i < nm.size(); ++i) {
                nz[i] = nm[i] * apw;
                apw *= a_alpha;
            }
            Array<c64> pw(1, c64(1.0, 0.0), s_alloc);
            for (i32 t = 0; t < m_ord - m; ++t) {
                pw = poly_mul_lin_c64(pw.as_ref(), a_alpha, s_alloc);
            }
            const Array<c64> nz_pw = poly_mul_c64(nz.as_ref(), pw.as_ref(), s_alloc);
            const Array<c64> contrib = poly_mul_c64(nz_pw.as_ref(), cp.as_ref(), s_alloc);
            for (usize i = 0; i < contrib.size() && i < bd.size(); ++i) {
                bd[i] += sc * contrib[i];
            }
        }
    }

    const usize out_b_len = keel::max(as<usize>(n), keel::min(b_in.size(), as<usize>(n + 1)));
    TfResult out{Array<f64>(out_b_len, 0.0, alloc), Array<f64>(as<usize>(n + 1), 0.0, alloc)};
    for (usize i = 0; i <= as<usize>(n); ++i) out.a[i] = ad[i].real();
    for (usize i = 0; i < as<usize>(n); ++i) out.b[i] = bd[i].real();
    return out;
}

Error freqs(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> w, MutArrayRef<c64> h_out) noexcept {
    if (h_out.size() < w.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < w.size(); ++i) {
        const c64 s(0.0, w[i]);
        c64 num(0.0, 0.0);
        c64 den(0.0, 0.0);
        for (usize k = 0; k < b.size(); ++k) num = num * s + b[k];
        for (usize k = 0; k < a.size(); ++k) den = den * s + a[k];
        h_out[i] = (keel::abs(den) > 0.0) ? (num / den) : c64(0.0, 0.0);
    }
    return Error::ok();
}

Error freqs(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<f64> w, MutArrayRef<c64> h_out) noexcept {
    if (h_out.size() < w.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < w.size(); ++i) {
        const c64 s(0.0, w[i]);
        c64 num(0.0, 0.0);
        c64 den(0.0, 0.0);
        for (usize k = 0; k < b.size(); ++k) num = num * s + b[k];
        for (usize k = 0; k < a.size(); ++k) den = den * s + a[k];
        h_out[i] = (keel::abs(den) > 0.0) ? (num / den) : c64(0.0, 0.0);
    }
    return Error::ok();
}

// ============================================================================
// Top-Level IIR Designs
// ============================================================================

Result<TfResult> butter(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, buttap(n, scratch.allocator()));
    return finish_iir_design(proto, wn, ftype, analog, alloc);
}

Result<TfResult> cheby1(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype, bool analog,
                        Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, cheb1ap(n, rp_db, scratch.allocator()));
    return finish_iir_design(proto, wn, ftype, analog, alloc);
}

Result<TfResult> cheby2(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype, bool analog,
                        Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, cheb2ap(n, rs_db, scratch.allocator()));
    return finish_iir_design(proto, wn, ftype, analog, alloc);
}

Result<TfResult> ellip(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn, FilterType ftype, bool analog,
                       Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, ellipap(n, rp_db, rs_db, scratch.allocator()));
    return finish_iir_design(proto, wn, ftype, analog, alloc);
}

Result<TfResult> besself(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog, Allocator* alloc) {
    return besself(n, wn, ftype, analog, BesselNorm::Phase, alloc);
}

Result<TfResult> besself(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog, BesselNorm norm,
                         Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, besselap(n, norm, scratch.allocator()));
    return finish_iir_design(proto, wn, ftype, analog, alloc);
}

Result<ZpkResult> butter_zpk(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                             Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, buttap(n, scratch.allocator()));
    return transform_proto_zpk(proto, wn, ftype, analog, alloc);
}

Result<SosResult> butter_sos(i32 n, ArrayRef<f64> wn, FilterType ftype, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult zpk, butter_zpk(n, wn, ftype, false, scratch.allocator()));
    return zp2sos(zpk.z.as_ref(), zpk.p.as_ref(), zpk.k, false, alloc);
}

Result<ZpkResult> cheby1_zpk(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype, bool analog,
                             Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, cheb1ap(n, rp_db, scratch.allocator()));
    return transform_proto_zpk(proto, wn, ftype, analog, alloc);
}

Result<SosResult> cheby1_sos(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype,
                             Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult zpk,
                    cheby1_zpk(n, rp_db, wn, ftype, false, scratch.allocator()));
    return zp2sos(zpk.z.as_ref(), zpk.p.as_ref(), zpk.k, false, alloc);
}

Result<ZpkResult> cheby2_zpk(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype, bool analog,
                             Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, cheb2ap(n, rs_db, scratch.allocator()));
    return transform_proto_zpk(proto, wn, ftype, analog, alloc);
}

Result<SosResult> cheby2_sos(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                             Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult zpk,
                    cheby2_zpk(n, rs_db, wn, ftype, false, scratch.allocator()));
    return zp2sos(zpk.z.as_ref(), zpk.p.as_ref(), zpk.k, false, alloc);
}

Result<ZpkResult> ellip_zpk(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                            bool analog, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, ellipap(n, rp_db, rs_db, scratch.allocator()));
    return transform_proto_zpk(proto, wn, ftype, analog, alloc);
}

Result<SosResult> ellip_sos(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                            Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult zpk,
                    ellip_zpk(n, rp_db, rs_db, wn, ftype, false, scratch.allocator()));
    return zp2sos(zpk.z.as_ref(), zpk.p.as_ref(), zpk.k, false, alloc);
}

Result<ZpkResult> besself_zpk(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                              BesselNorm norm, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, besselap(n, norm, scratch.allocator()));
    return transform_proto_zpk(proto, wn, ftype, analog, alloc);
}

Result<SosResult> besself_sos(i32 n, ArrayRef<f64> wn, FilterType ftype, BesselNorm norm,
                              Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult zpk,
                    besself_zpk(n, wn, ftype, false, norm, scratch.allocator()));
    return zp2sos(zpk.z.as_ref(), zpk.p.as_ref(), zpk.k, false, alloc);
}

// ============================================================================
// Order Estimators
// ============================================================================

Result<OrderResult> buttord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db, f64 rs_db,
                            bool analog) noexcept {
    if (!keel::is_finite(rp_db) || !keel::is_finite(rs_db) || !(rp_db > 0.0) || !(rs_db > rp_db)) {
        return ErrorCode::InvalidArgument;
    }
    OrdNorm norm;
    KEEL_TRY(normalise_ord(wp, ws, analog, norm));
    const f64 gs_lin = keel::pow(10.0, rs_db / 10.0) - 1.0;
    const f64 gp_lin = keel::pow(10.0, rp_db / 10.0) - 1.0;
    if (!(gp_lin > 0.0) || !(gs_lin > gp_lin)) return ErrorCode::InvalidArgument;

    const i32 ord = keel::max<i32>(
        1, as<i32>(keel::ceil(0.5 * keel::log10(gs_lin / gp_lin) / keel::log10(norm.ratio))));
    const f64 r = keel::pow(gs_lin, 1.0 / (2.0 * as<f64>(ord)));
    OrderResult out{};
    out.order = ord;
    if (norm.ftype == FilterType::Lowpass || norm.ftype == FilterType::Highpass) {
        const f64 wn_a =
            (norm.ftype == FilterType::Lowpass) ? (norm.wo_stopband / r) : (norm.wo_stopband * r);
        out.wn[0] = dewarp_wp(wn_a, analog);
        out.wn_count = 1;
    } else {
        const f64 w0_norm = norm.ratio / r;
        const f64 wo2 = norm.wo_low * norm.wo_high;
        const f64 bw = norm.wo_high - norm.wo_low;
        const f64 bw_eff = (norm.ftype == FilterType::Bandpass) ? (w0_norm * bw) : (bw / w0_norm);
        const f64 w2 = 0.5 * (bw_eff + keel::sqrt(bw_eff * bw_eff + 4.0 * wo2));
        const f64 w1 = wo2 / w2;
        out.wn[0] = dewarp_wp(w1, analog);
        out.wn[1] = dewarp_wp(w2, analog);
        out.wn_count = 2;
    }
    return out;
}

Result<OrderResult> cheb1ord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db, f64 rs_db,
                             bool analog) noexcept {
    if (!keel::is_finite(rp_db) || !keel::is_finite(rs_db) || !(rp_db > 0.0) || !(rs_db > rp_db)) {
        return ErrorCode::InvalidArgument;
    }
    OrdNorm norm;
    KEEL_TRY(normalise_ord(wp, ws, analog, norm));
    const f64 gs_lin = keel::pow(10.0, rs_db / 10.0) - 1.0;
    const f64 gp_lin = keel::pow(10.0, rp_db / 10.0) - 1.0;
    if (!(gp_lin > 0.0) || !(gs_lin > gp_lin)) return ErrorCode::InvalidArgument;

    OrderResult out{};
    out.order = keel::max<i32>(
        1, as<i32>(keel::ceil(keel::acosh(keel::sqrt(gs_lin / gp_lin)) / keel::acosh(norm.ratio))));
    out.wn_count = wp.size();
    for (usize i = 0; i < wp.size(); ++i) out.wn[i] = wp[i];
    return out;
}

Result<OrderResult> cheb2ord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db, f64 rs_db,
                             bool analog) noexcept {
    if (!keel::is_finite(rp_db) || !keel::is_finite(rs_db) || !(rp_db > 0.0) || !(rs_db > rp_db)) {
        return ErrorCode::InvalidArgument;
    }
    OrdNorm norm;
    KEEL_TRY(normalise_ord(wp, ws, analog, norm));
    const f64 gs_lin = keel::pow(10.0, rs_db / 10.0) - 1.0;
    const f64 gp_lin = keel::pow(10.0, rp_db / 10.0) - 1.0;
    if (!(gp_lin > 0.0) || !(gs_lin > gp_lin)) return ErrorCode::InvalidArgument;

    OrderResult out{};
    out.order = keel::max<i32>(
        1, as<i32>(keel::ceil(keel::acosh(keel::sqrt(gs_lin / gp_lin)) / keel::acosh(norm.ratio))));
    out.wn_count = ws.size();
    if (!analog) {
        for (usize i = 0; i < ws.size(); ++i) out.wn[i] = ws[i];
        return out;
    }

    const f64 new_freq =
        keel::cosh(keel::acosh(keel::sqrt(gs_lin / gp_lin)) / as<f64>(out.order));
    if (norm.ftype == FilterType::Lowpass) {
        out.wn[0] = norm.wo_passband * new_freq;
    } else if (norm.ftype == FilterType::Highpass) {
        out.wn[0] = norm.wo_passband / new_freq;
    } else {
        const f64 wo2 = norm.wo_low * norm.wo_high;
        const f64 bw = norm.wo_high - norm.wo_low;
        const f64 bw_eff =
            (norm.ftype == FilterType::Bandpass) ? (new_freq * bw) : (bw / new_freq);
        const f64 w2 = 0.5 * (bw_eff + keel::sqrt(bw_eff * bw_eff + 4.0 * wo2));
        out.wn[0] = wo2 / w2;
        out.wn[1] = w2;
    }
    return out;
}

Result<OrderResult> ellipord(ArrayRef<f64> wp, ArrayRef<f64> ws, f64 rp_db, f64 rs_db,
                             bool analog) noexcept {
    if (!keel::is_finite(rp_db) || !keel::is_finite(rs_db) || !(rp_db > 0.0) || !(rs_db > rp_db) ||
        wp.size() != ws.size() || (wp.size() != 1 && wp.size() != 2)) {
        return ErrorCode::InvalidArgument;
    }
    OrdNorm norm;
    KEEL_TRY(normalise_ord(wp, ws, analog, norm, /*tighten_bs=*/false));
    const usize num_w = wp.size();
    const f64 wa_min = norm.ratio;

    const f64 eps = keel::sqrt(keel::pow(10.0, 0.1 * rp_db) - 1.0);
    const f64 k1 = eps / keel::sqrt(keel::pow(10.0, 0.1 * rs_db) - 1.0);
    const f64 k = 1.0 / wa_min;

    const f64 k0 = ellip_km(k * k);
    const f64 k1c = ellip_km(1.0 - k * k);
    const f64 k1k1 = ellip_km(k1 * k1);
    const f64 k1k1c = ellip_km(1.0 - k1 * k1);

    OrderResult out{};
    out.order = keel::max<i32>(1, as<i32>(keel::ceil(k0 * k1k1c / (k1c * k1k1))));
    out.wn_count = num_w;
    for (usize i = 0; i < num_w; ++i) {
        out.wn[i] = wp[i];
    }
    return out;
}

Result<FirpmOrdResult> firpmord(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> dev, f64 fs,
                                Allocator* alloc) {
    const usize mf = f.size();
    const usize nbands = a.size();
    if (nbands < 2 || nbands != dev.size() || mf != 2 * (nbands - 1) || !keel::is_finite(fs) ||
        !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> fcuts(mf, 0.0, scratch.allocator());
    Array<f64> devs(nbands, 0.0, scratch.allocator());
    for (usize i = 0; i < mf; ++i) {
        if (!keel::is_finite(f[i]) || f[i] < 0.0) return ErrorCode::InvalidArgument;
        fcuts[i] = f[i] / fs;
        if (fcuts[i] > 0.5) return ErrorCode::InvalidArgument;
        if (i > 0 && !(fcuts[i] > fcuts[i - 1])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < nbands; ++i) {
        if (!keel::is_finite(a[i]) || !keel::is_finite(dev[i]) || !(dev[i] > 0.0)) {
            return ErrorCode::InvalidArgument;
        }
        const f64 base = ((a[i] == 0.0) ? 1.0 : 0.0) + a[i];
        devs[i] = (base != 0.0) ? (dev[i] / base) : dev[i];
    }

    const usize n_trans = mf / 2;
    usize n_min = 0;
    f64 min_w = keel::abs(fcuts[1] - fcuts[0]);
    for (usize i = 1; i < n_trans; ++i) {
        const f64 w = keel::abs(fcuts[2 * i + 1] - fcuts[2 * i]);
        if (w < min_w) {
            min_w = w;
            n_min = i;
        }
    }

    f64 l = 0.0;
    if (nbands == 2) {
        l = remlpord(fcuts[2 * n_min], fcuts[2 * n_min + 1], devs[0], devs[1]);
    } else {
        for (usize i = 1; i + 1 < nbands; ++i) {
            const f64 l1 =
                remlpord(fcuts[2 * (i - 1)], fcuts[2 * (i - 1) + 1], devs[i], devs[i - 1]);
            const f64 l2 = remlpord(fcuts[2 * i], fcuts[2 * i + 1], devs[i], devs[i + 1]);
            if (l1 > l) l = l1;
            if (l2 > l) l = l2;
        }
    }

    i32 ord = as<i32>(keel::ceil(l)) - 1;
    if (a[nbands - 1] != 0.0 && (ord % 2) != 0) {
        ++ord;
    }

    FirpmOrdResult out{
        ord,
        Array<f64>(mf + 2, 0.0, alloc),
        Array<f64>(2 * nbands, 0.0, alloc),
        Array<f64>(nbands, 0.0, alloc),
    };
    out.f[0] = 0.0;
    for (usize i = 0; i < mf; ++i) out.f[i + 1] = 2.0 * fcuts[i];
    out.f[mf + 1] = 1.0;

    for (usize k = 0; k < nbands; ++k) {
        out.a[2 * k] = a[k];
        out.a[2 * k + 1] = a[k];
    }

    f64 max_dev = devs[0];
    for (usize i = 1; i < nbands; ++i) {
        if (devs[i] > max_dev) max_dev = devs[i];
    }
    for (usize i = 0; i < nbands; ++i) {
        out.w[i] = (devs[i] != 0.0) ? (max_dev / devs[i]) : 0.0;
    }
    return out;
}

Result<KaiserOrdResult> kaiserord(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> dev, f64 fs,
                                  Allocator* alloc) {
    const usize mf = f.size();
    const usize nbands = a.size();
    if (nbands < 2 || nbands != dev.size() || mf != 2 * (nbands - 1) || !keel::is_finite(fs) ||
        !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> fcuts(mf, 0.0, scratch.allocator());
    Array<f64> devs(nbands, 0.0, scratch.allocator());
    for (usize i = 0; i < mf; ++i) {
        if (!keel::is_finite(f[i]) || f[i] < 0.0) return ErrorCode::InvalidArgument;
        fcuts[i] = f[i] / fs;
        if (fcuts[i] >= 0.5) return ErrorCode::InvalidArgument;
        if (i > 0 && !(fcuts[i] > fcuts[i - 1])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < nbands; ++i) {
        if (!keel::is_finite(a[i]) || !keel::is_finite(dev[i]) || !(dev[i] > 0.0)) {
            return ErrorCode::InvalidArgument;
        }
        const f64 base = ((a[i] == 0.0) ? 1.0 : 0.0) + a[i];
        devs[i] = (base != 0.0) ? (dev[i] / base) : dev[i];
    }

    const usize n_trans = mf / 2;
    usize n_min = 0;
    f64 min_w = keel::abs(fcuts[1] - fcuts[0]);
    for (usize i = 1; i < n_trans; ++i) {
        const f64 w = keel::abs(fcuts[2 * i + 1] - fcuts[2 * i]);
        if (w < min_w) {
            min_w = w;
            n_min = i;
        }
    }

    f64 l = 0.0;
    f64 beta = 0.0;
    if (nbands == 2) {
        const KaisLpRes r = kaislpord(fcuts[2 * n_min], fcuts[2 * n_min + 1], devs[0], devs[1]);
        l = r.l;
        beta = r.beta;
    } else {
        for (usize i = 1; i + 1 < nbands; ++i) {
            const KaisLpRes r1 =
                kaislpord(fcuts[2 * (i - 1)], fcuts[2 * (i - 1) + 1], devs[i], devs[i - 1]);
            const KaisLpRes r2 =
                kaislpord(fcuts[2 * i], fcuts[2 * i + 1], devs[i], devs[i + 1]);
            if (r1.l > l) {
                l = r1.l;
                beta = r1.beta;
            }
            if (r2.l > l) {
                l = r2.l;
                beta = r2.beta;
            }
        }
    }

    i32 ord = as<i32>(keel::ceil(l)) - 1;
    if ((ord % 2) != 0 && a[nbands - 1] != 0.0) {
        ++ord;
    }

    KaiserBandType ftype = KaiserBandType::Low;
    if (nbands == 2 && a[0] == 0.0) ftype = KaiserBandType::High;
    else if (nbands == 3 && a[1] == 0.0) ftype = KaiserBandType::Stop;
    else if (nbands >= 3 && a[0] == 0.0) ftype = KaiserBandType::Dc0;
    else if (nbands >= 3 && a[0] == 1.0) ftype = KaiserBandType::Dc1;

    KaiserOrdResult out{ord, Array<f64>(n_trans, 0.0, alloc), beta, ftype};
    for (usize i = 0; i < n_trans; ++i) {
        out.wn[i] = fcuts[2 * i] + fcuts[2 * i + 1];
    }
    return out;
}

// ============================================================================
// State-Space Realization, Frequency Transforms & Bilinear Transform
// ============================================================================

namespace {

bool solve_linear_cm(usize n, usize rhs_cols, MutArrayRef<f64> a_cm,
                     MutArrayRef<f64> b_cm) noexcept {
    if (n == 0) return true;
    for (usize k = 0; k < n; ++k) {
        usize piv = k;
        f64 best = keel::abs(a_cm[k + k * n]);
        for (usize r = k + 1; r < n; ++r) {
            const f64 v = keel::abs(a_cm[r + k * n]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-300)) return false;
        if (piv != k) {
            for (usize c = k; c < n; ++c) {
                keel::swap(a_cm[k + c * n], a_cm[piv + c * n]);
            }
            for (usize c = 0; c < rhs_cols; ++c) {
                keel::swap(b_cm[k + c * n], b_cm[piv + c * n]);
            }
        }
        const f64 diag = a_cm[k + k * n];
        for (usize r = k + 1; r < n; ++r) {
            const f64 f = a_cm[r + k * n] / diag;
            a_cm[r + k * n] = 0.0;
            for (usize c = k + 1; c < n; ++c) {
                a_cm[r + c * n] -= f * a_cm[k + c * n];
            }
            for (usize c = 0; c < rhs_cols; ++c) {
                b_cm[r + c * n] -= f * b_cm[k + c * n];
            }
        }
    }
    for (usize c = 0; c < rhs_cols; ++c) {
        for (usize i = n; i-- > 0;) {
            f64 s = b_cm[i + c * n];
            for (usize k = i + 1; k < n; ++k) {
                s -= a_cm[i + k * n] * b_cm[k + c * n];
            }
            b_cm[i + c * n] = s / a_cm[i + i * n];
        }
    }
    return true;
}

bool invert_matrix_cm(MatRef<f64> a, MutArrayRef<f64> a_inv_cm, Allocator* salloc) {
    const usize n = a.rows();
    if (a.cols() != n || a_inv_cm.size() != n * n) return false;
    Array<f64> work(n * n, 0.0, salloc);
    for (usize c = 0; c < n; ++c) {
        for (usize r = 0; r < n; ++r) {
            work[r + c * n] = a(r, c);
            a_inv_cm[r + c * n] = (r == c) ? 1.0 : 0.0;
        }
    }
    return solve_linear_cm(n, n, work.as_mut_ref(), a_inv_cm);
}

void cascade_append(Array<f64>& a1, Array<f64>& b1, Array<f64>& c1, f64& d1, usize& ord1,
                    const f64* a2, const f64* b2, const f64* c2, f64 d2, usize ord2,
                    Allocator* salloc) {
    if (ord1 == 0) {
        a1.resize(ord2 * ord2);
        b1.resize(ord2);
        c1.resize(ord2);
        for (usize i = 0; i < ord2 * ord2; ++i) a1[i] = a2[i];
        for (usize i = 0; i < ord2; ++i) {
            b1[i] = b2[i];
            c1[i] = c2[i];
        }
        d1 = d2;
        ord1 = ord2;
        return;
    }
    const usize new_ord = ord1 + ord2;
    Array<f64> na(new_ord * new_ord, 0.0, salloc);
    Array<f64> nb(new_ord, 0.0, salloc);
    Array<f64> nc(new_ord, 0.0, salloc);

    for (usize c = 0; c < ord1; ++c) {
        for (usize r = 0; r < ord1; ++r) {
            na[r + c * new_ord] = a1[r + c * ord1];
        }
        for (usize r = 0; r < ord2; ++r) {
            na[(ord1 + r) + c * new_ord] = b2[r] * c1[c];
        }
    }
    for (usize c = 0; c < ord2; ++c) {
        for (usize r = 0; r < ord2; ++r) {
            na[(ord1 + r) + (ord1 + c) * new_ord] = a2[r + c * ord2];
        }
    }
    for (usize r = 0; r < ord1; ++r) {
        nb[r] = b1[r];
        nc[r] = d2 * c1[r];
    }
    for (usize r = 0; r < ord2; ++r) {
        nb[ord1 + r] = b2[r] * d1;
        nc[ord1 + r] = c2[r];
    }
    d1 *= d2;
    ord1 = new_ord;
    a1 = keel::move(na);
    b1 = keel::move(nb);
    c1 = keel::move(nc);
}

void split_roots(ArrayRef<c64> v, Array<f64>& reals, Array<c64>& pair_ups, Allocator* salloc) {
    Array<u8> used(v.size(), u8{0}, salloc);
    for (usize i = 0; i < v.size(); ++i) {
        if (used[i] != 0) continue;
        if (keel::abs(v[i].imag()) <= 1e-12) {
            used[i] = 1;
            reals.push_back(v[i].real());
            continue;
        }
        bool paired = false;
        for (usize j = i + 1; j < v.size(); ++j) {
            if (used[j] == 0 &&
                keel::abs(v[j] - keel::conj(v[i])) <= 1e-10 * (1.0 + keel::abs(v[i]))) {
                used[i] = 1;
                used[j] = 1;
                const c64 up = (v[i].imag() >= 0.0) ? v[i] : v[j];
                pair_ups.push_back(up);
                paired = true;
                break;
            }
        }
        if (!paired) {
            used[i] = 1;
            reals.push_back(v[i].real());
        }
    }
    keel::sort(pair_ups, [](const c64& a, const c64& b) noexcept {
        const f64 tol = 1e-12 * (1.0 + keel::max(keel::abs(a), keel::abs(b)));
        if (keel::abs(a.real() - b.real()) > tol) {
            return a.real() < b.real();
        }
        return keel::abs(a.imag()) < keel::abs(b.imag());
    });
    keel::sort(reals);
}

} // namespace

Result<StateSpaceResult> zp2ss_cascade(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, Allocator* alloc) {
    if (!keel::is_finite(k) || z.size() > p.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize np = p.size();
    if (np == 0) {
        return StateSpaceResult{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc), k, 0};
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> p_reals(salloc);
    Array<c64> p_pairs(salloc);
    Array<f64> z_reals(salloc);
    Array<c64> z_pairs(salloc);
    split_roots(p, p_reals, p_pairs, salloc);
    split_roots(z, z_reals, z_pairs, salloc);

    Array<f64> a_sys(salloc);
    Array<f64> b_sys(salloc);
    Array<f64> c_sys(salloc);
    f64 d_sys = 1.0;
    usize ord_sys = 0;

    if ((p_reals.size() & 1u) != 0) {
        const f64 pr = p_reals.back();
        p_reals.pop_back();
        const f64 a1[1] = {pr};
        const f64 b1[1] = {1.0};
        if ((z_reals.size() & 1u) != 0) {
            const f64 zr = z_reals.back();
            z_reals.pop_back();
            const f64 c1[1] = {pr - zr};
            cascade_append(a_sys, b_sys, c_sys, d_sys, ord_sys, a1, b1, c1, 1.0, 1, salloc);
        } else {
            const f64 c1[1] = {1.0};
            cascade_append(a_sys, b_sys, c_sys, d_sys, ord_sys, a1, b1, c1, 0.0, 1, salloc);
        }
    }

    usize p_pair_idx = 0;
    usize z_pair_idx = 0;
    while (p_pair_idx < p_pairs.size() || p_reals.size() >= 2) {
        c64 p1, p2;
        if (p_pair_idx < p_pairs.size()) {
            p1 = p_pairs[p_pair_idx++];
            p2 = keel::conj(p1);
        } else {
            p2 = c64(p_reals.back(), 0.0);
            p_reals.pop_back();
            p1 = c64(p_reals.back(), 0.0);
            p_reals.pop_back();
        }
        const f64 a1 = -(p1 + p2).real();
        const f64 a2 = (p1 * p2).real();

        f64 b0 = 0.0, b1 = 0.0, b2 = 1.0;
        if (z_pair_idx < z_pairs.size()) {
            const c64 z1 = z_pairs[z_pair_idx++];
            const c64 z2 = keel::conj(z1);
            b0 = 1.0;
            b1 = -(z1 + z2).real();
            b2 = (z1 * z2).real();
        } else if (z_reals.size() >= 2) {
            const f64 z2 = z_reals.back();
            z_reals.pop_back();
            const f64 z1 = z_reals.back();
            z_reals.pop_back();
            b0 = 1.0;
            b1 = -(z1 + z2);
            b2 = z1 * z2;
        } else if (z_reals.size() == 1) {
            const f64 z1 = z_reals.back();
            z_reals.pop_back();
            b0 = 0.0;
            b1 = 1.0;
            b2 = -z1;
        }

        const f64 wn_blk = (a2 > 0.0) ? keel::sqrt(a2) : 1.0;
        const f64 a2_blk[4] = {-a1, wn_blk, -a2 / wn_blk, 0.0};
        const f64 b2_blk[2] = {1.0, 0.0};
        const f64 c2_blk[2] = {b1 - b0 * a1, (b2 - b0 * a2) / wn_blk};
        cascade_append(a_sys, b_sys, c_sys, d_sys, ord_sys, a2_blk, b2_blk, c2_blk, b0, 2, salloc);
    }

    Array<f64> a_out(ord_sys * ord_sys, 0.0, alloc);
    Array<f64> b_out(ord_sys, 0.0, alloc);
    Array<f64> c_out(ord_sys, 0.0, alloc);
    for (usize i = 0; i < ord_sys * ord_sys; ++i) a_out[i] = a_sys[i];
    for (usize i = 0; i < ord_sys; ++i) {
        b_out[i] = b_sys[i];
        c_out[i] = c_sys[i] * k;
    }
    return StateSpaceResult{keel::move(a_out), keel::move(b_out), keel::move(c_out), d_sys * k, ord_sys};
}

Result<StateSpaceResult> lp2lp_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d,
                                  f64 wo, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n || c.size() != n || !keel::is_finite(wo) || !(wo > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> ao(n * n, 0.0, alloc);
    Array<f64> bo(n, 0.0, alloc);
    Array<f64> co(n, 0.0, alloc);
    for (usize col = 0; col < n; ++col) {
        for (usize row = 0; row < n; ++row) {
            ao[row + col * n] = wo * a(row, col);
        }
    }
    for (usize i = 0; i < n; ++i) {
        bo[i] = wo * b[i];
        co[i] = c[i];
    }
    return StateSpaceResult{keel::move(ao), keel::move(bo), keel::move(co), d, n};
}

Result<StateSpaceResult> lp2hp_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d,
                                  f64 wo, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n || c.size() != n || !keel::is_finite(wo) || !(wo > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> a_inv(n * n, 0.0, salloc);
    if (!invert_matrix_cm(a, a_inv.as_mut_ref(), salloc)) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> ao(n * n, 0.0, alloc);
    Array<f64> bo(n, 0.0, alloc);
    Array<f64> co(n, 0.0, alloc);
    for (usize i = 0; i < n * n; ++i) ao[i] = wo * a_inv[i];

    f64 c_ainv_b = 0.0;
    for (usize r = 0; r < n; ++r) {
        f64 ainv_b = 0.0;
        f64 c_ainv = 0.0;
        for (usize col = 0; col < n; ++col) {
            ainv_b += a_inv[r + col * n] * b[col];
            c_ainv += c[col] * a_inv[col + r * n];
        }
        bo[r] = -wo * ainv_b;
        co[r] = c_ainv;
        c_ainv_b += c[r] * ainv_b;
    }
    return StateSpaceResult{keel::move(ao), keel::move(bo), keel::move(co), d - c_ainv_b, n};
}

Result<StateSpaceResult> lp2bp_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d,
                                  f64 wo, f64 bw, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n || c.size() != n || !keel::is_finite(wo) || !(wo > 0.0) ||
        !keel::is_finite(bw) || !(bw > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = 2 * n;
    Array<f64> ao(m * m, 0.0, alloc);
    Array<f64> bo(m, 0.0, alloc);
    Array<f64> co(m, 0.0, alloc);
    for (usize col = 0; col < n; ++col) {
        for (usize row = 0; row < n; ++row) {
            ao[row + col * m] = bw * a(row, col);
        }
        ao[(n + col) + col * m] = -wo;
        ao[col + (n + col) * m] = wo;
        bo[col] = bw * b[col];
        co[col] = c[col];
    }
    return StateSpaceResult{keel::move(ao), keel::move(bo), keel::move(co), d, m};
}

Result<StateSpaceResult> lp2bs_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d,
                                  f64 wo, f64 bw, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n || c.size() != n || !keel::is_finite(wo) || !(wo > 0.0) ||
        !keel::is_finite(bw) || !(bw > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> a_inv(n * n, 0.0, salloc);
    if (!invert_matrix_cm(a, a_inv.as_mut_ref(), salloc)) {
        return ErrorCode::InvalidArgument;
    }

    const usize m = 2 * n;
    Array<f64> ao(m * m, 0.0, alloc);
    Array<f64> bo(m, 0.0, alloc);
    Array<f64> co(m, 0.0, alloc);
    f64 c_ainv_b = 0.0;
    for (usize col = 0; col < n; ++col) {
        for (usize row = 0; row < n; ++row) {
            ao[row + col * m] = bw * a_inv[row + col * n];
        }
        ao[(n + col) + col * m] = -wo;
        ao[col + (n + col) * m] = wo;
    }
    for (usize r = 0; r < n; ++r) {
        f64 ainv_b = 0.0;
        f64 c_ainv = 0.0;
        for (usize col = 0; col < n; ++col) {
            ainv_b += a_inv[r + col * n] * b[col];
            c_ainv += c[col] * a_inv[col + r * n];
        }
        bo[r] = -bw * ainv_b;
        co[r] = c_ainv;
        c_ainv_b += c[r] * ainv_b;
    }
    return StateSpaceResult{keel::move(ao), keel::move(bo), keel::move(co), d - c_ainv_b, m};
}

Result<StateSpaceResult> bilinear_ss(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d,
                                     f64 fs, f64 fp, Allocator* alloc) {
    const usize n = a.rows();
    if (a.cols() != n || b.size() != n || c.size() != n || !keel::is_finite(fs) || !(fs > 0.0) ||
        !keel::is_finite(fp) || fp < 0.0 || fp >= 0.5 * fs) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return StateSpaceResult{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc), d, 0};
    }

    f64 t = 1.0 / fs;
    if (fp > 0.0) {
        const f64 wp = kTau * fp;
        t = 2.0 * keel::tan(0.5 * wp / fs) / wp;
    }
    const f64 r = keel::sqrt(t);
    const f64 ht = 0.5 * t;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> t2(n * n, 0.0, salloc);
    Array<f64> t2t(n * n, 0.0, salloc);
    Array<f64> rhs1(n * (n + 1), 0.0, salloc);
    for (usize col = 0; col < n; ++col) {
        for (usize row = 0; row < n; ++row) {
            const f64 a_rc = a(row, col);
            const f64 eye = (row == col) ? 1.0 : 0.0;
            const f64 v2 = eye - ht * a_rc;
            t2[row + col * n] = v2;
            t2t[col + row * n] = v2;
            rhs1[row + col * n] = eye + ht * a_rc;
        }
        rhs1[col + n * n] = b[col];
    }
    if (!solve_linear_cm(n, n + 1, t2.as_mut_ref(), rhs1.as_mut_ref())) {
        return ErrorCode::InvalidArgument;
    }

    Array<f64> rhs2(n, 0.0, salloc);
    for (usize i = 0; i < n; ++i) rhs2[i] = c[i];
    if (!solve_linear_cm(n, 1, t2t.as_mut_ref(), rhs2.as_mut_ref())) {
        return ErrorCode::InvalidArgument;
    }

    Array<f64> ad(n * n, 0.0, alloc);
    Array<f64> bd(n, 0.0, alloc);
    Array<f64> cd(n, 0.0, alloc);
    f64 dd = d;
    for (usize i = 0; i < n * n; ++i) ad[i] = rhs1[i];
    f64 c_t2inv_b = 0.0;
    for (usize i = 0; i < n; ++i) {
        bd[i] = r * rhs1[i + n * n];
        cd[i] = r * rhs2[i];
        c_t2inv_b += rhs2[i] * b[i];
    }
    dd += ht * c_t2inv_b;
    return StateSpaceResult{keel::move(ad), keel::move(bd), keel::move(cd), dd, n};
}

namespace {

Result<StateSpaceResult> finish_iir_ss(const ZpkResult& proto, ArrayRef<f64> wn, FilterType ftype,
                                       bool analog, Allocator* alloc) {
    const bool is_band = (ftype == FilterType::Bandpass || ftype == FilterType::Bandstop);
    if (is_band ? (wn.size() != 2) : (wn.size() != 1)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < wn.size(); ++i) {
        if (!keel::is_finite(wn[i]) || !(wn[i] > 0.0) || (!analog && !(wn[i] < 1.0))) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (is_band && !(wn[0] < wn[1])) {
        return ErrorCode::InvalidArgument;
    }

    constexpr f64 kFs = 2.0;
    f64 u[2] = {0.0, 0.0};
    for (usize i = 0; i < wn.size(); ++i) {
        u[i] = analog ? wn[i] : (2.0 * kFs * keel::tan(0.5 * kPi * wn[i]));
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    KEEL_TRY_ASSIGN(const StateSpaceResult base,
                    zp2ss_cascade(proto.z.as_ref(), proto.p.as_ref(), proto.k, salloc));

    Allocator* xalloc = analog ? alloc : salloc;
    Result<StateSpaceResult> xform = ErrorCode::InvalidArgument;
    if (ftype == FilterType::Lowpass) {
        xform = lp2lp_ss(base.a_view(), base.b.as_ref(), base.c.as_ref(), base.d, u[0], xalloc);
    } else if (ftype == FilterType::Highpass) {
        xform = lp2hp_ss(base.a_view(), base.b.as_ref(), base.c.as_ref(), base.d, u[0], xalloc);
    } else {
        const f64 wo = keel::sqrt(u[0] * u[1]);
        const f64 bw = u[1] - u[0];
        if (ftype == FilterType::Bandpass) {
            xform = lp2bp_ss(base.a_view(), base.b.as_ref(), base.c.as_ref(), base.d, wo, bw, xalloc);
        } else {
            xform = lp2bs_ss(base.a_view(), base.b.as_ref(), base.c.as_ref(), base.d, wo, bw, xalloc);
        }
    }
    if (!xform.is_ok()) return xform.error();
    if (analog) return xform;
    const StateSpaceResult& xs = xform.value();
    return bilinear_ss(xs.a_view(), xs.b.as_ref(), xs.c.as_ref(), xs.d, kFs, 0.0, alloc);
}

} // namespace

Result<StateSpaceResult> butter_ss(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                                   Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, buttap(n, scratch.allocator()));
    return finish_iir_ss(proto, wn, ftype, analog, alloc);
}

Result<StateSpaceResult> cheby1_ss(i32 n, f64 rp_db, ArrayRef<f64> wn, FilterType ftype,
                                   bool analog, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, cheb1ap(n, rp_db, scratch.allocator()));
    return finish_iir_ss(proto, wn, ftype, analog, alloc);
}

Result<StateSpaceResult> cheby2_ss(i32 n, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                                   bool analog, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, cheb2ap(n, rs_db, scratch.allocator()));
    return finish_iir_ss(proto, wn, ftype, analog, alloc);
}

Result<StateSpaceResult> ellip_ss(i32 n, f64 rp_db, f64 rs_db, ArrayRef<f64> wn, FilterType ftype,
                                  bool analog, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, ellipap(n, rp_db, rs_db, scratch.allocator()));
    return finish_iir_ss(proto, wn, ftype, analog, alloc);
}

Result<StateSpaceResult> besself_ss(i32 n, ArrayRef<f64> wn, FilterType ftype, bool analog,
                                    BesselNorm norm, Allocator* alloc) {
    if (n <= 0) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const ZpkResult proto, besselap(n, norm, scratch.allocator()));
    return finish_iir_ss(proto, wn, ftype, analog, alloc);
}

namespace {

void francis_schur_4x4_angles(const f64 a4[5], f64& ang0_out, f64& ang1_out) noexcept {
    f64 h[4][4]{};
    const f64 a0 = (a4[0] != 0.0) ? a4[0] : 1.0;
    h[0][0] = -a4[1] / a0; h[0][1] = -a4[2] / a0; h[0][2] = -a4[3] / a0; h[0][3] = -a4[4] / a0;
    h[1][0] = 1.0;
    h[2][1] = 1.0;
    h[3][2] = 1.0;

    constexpr f64 eps = 2.220446049250313e-16;
    constexpr i32 n = 4;
    i32 i = n - 1;
    while (i >= 0) {
        if (i == 0) {
            i -= 1;
            continue;
        }
        bool converged = false;
        for (i32 its = 0; its <= 30; ++its) {
            i32 k_def = i;
            while (k_def > 0) {
                f64 tst = keel::abs(h[k_def - 1][k_def - 1]) + keel::abs(h[k_def][k_def]);
                if (tst == 0.0) {
                    for (i32 r = 0; r <= i; ++r) {
                        for (i32 c = 0; c <= i; ++c) tst += keel::abs(h[r][c]);
                    }
                }
                if (keel::abs(h[k_def][k_def - 1]) <= eps * tst) break;
                --k_def;
            }
            const i32 l_act = k_def;
            if (l_act > 0) h[l_act][l_act - 1] = 0.0;
            if (l_act >= i - 1) {
                i = l_act - 1;
                converged = true;
                break;
            }
            f64 h11 = 0.0, h12 = 0.0, h21 = 0.0, h22 = 0.0;
            if (its == 10) {
                const f64 s = keel::abs(h[l_act + 1][l_act]) + keel::abs(h[l_act + 2][l_act + 1]);
                h11 = 0.75 * s + h[l_act][l_act]; h22 = h11;
                h12 = -0.4375 * s; h21 = s;
            } else if (its == 20) {
                const f64 s = keel::abs(h[i][i - 1]) + keel::abs(h[i - 1][i - 2]);
                h11 = 0.75 * s + h[i][i]; h22 = h11;
                h12 = -0.4375 * s; h21 = s;
            } else {
                h11 = h[i - 1][i - 1]; h21 = h[i][i - 1]; h12 = h[i - 1][i]; h22 = h[i][i];
            }
            f64 rt1r = 0.0, rt1i = 0.0, rt2r = 0.0, rt2i = 0.0;
            const f64 s = keel::abs(h11) + keel::abs(h12) + keel::abs(h21) + keel::abs(h22);
            if (s != 0.0) {
                h11 /= s; h12 /= s; h21 /= s; h22 /= s;
                const f64 tr = (h11 + h22) * 0.5;
                const f64 det = (h11 - tr) * (h22 - tr) - h12 * h21;
                const f64 rtdisc = keel::sqrt(keel::abs(det));
                if (det >= 0.0) {
                    rt1r = tr * s; rt2r = rt1r;
                    rt1i = rtdisc * s; rt2i = -rt1i;
                } else {
                    const f64 r1 = tr + rtdisc;
                    const f64 r2 = tr - rtdisc;
                    rt1r = (keel::abs(r1 - h22) <= keel::abs(r2 - h22)) ? (r1 * s) : (r2 * s);
                    rt2r = rt1r;
                }
            }
            i32 m = i - 2;
            f64 v0 = 0.0, v1 = 0.0, v2 = 0.0;
            while (m >= l_act) {
                const f64 h22s = h[m + 1][m + 1], h11s = h[m][m], h21s = h[m + 1][m];
                const f64 s2 = keel::abs(h11s - rt2r) + keel::abs(rt2i) + keel::abs(h21s);
                if (s2 == 0.0) {
                    v0 = 0.0; v1 = 0.0; v2 = 0.0; break;
                }
                const f64 h21s_sc = h21s / s2;
                v0 = h21s_sc * h[m][m + 1] + (h11s - rt1r) * ((h11s - rt2r) / s2) - rt1i * (rt2i / s2);
                v1 = h21s_sc * (h11s + h22s - rt1r - rt2r);
                v2 = h21s_sc * h[m + 2][m + 1];
                const f64 sv = keel::abs(v0) + keel::abs(v1) + keel::abs(v2);
                if (sv == 0.0) break;
                v0 /= sv; v1 /= sv; v2 /= sv;
                if (m == l_act) break;
                const f64 tstsum = keel::abs(v0) * (keel::abs(h[m - 1][m - 1]) + keel::abs(h11s) + keel::abs(h22s));
                if (keel::abs(h[m][m - 1]) * (keel::abs(v1) + keel::abs(v2)) <= eps * tstsum) break;
                --m;
            }
            for (i32 k = m; k < i; ++k) {
                const i32 nr = keel::min(3, i - k + 1);
                f64 v[3] = {(k > m) ? h[k][k - 1] : v0,
                            (k > m) ? ((nr >= 2) ? h[k + 1][k - 1] : 0.0) : ((nr >= 2) ? v1 : 0.0),
                            (k > m) ? ((nr >= 3) ? h[k + 2][k - 1] : 0.0) : ((nr >= 3) ? v2 : 0.0)};
                f64 nrm = 0.0;
                for (i32 r = 0; r < nr; ++r) nrm += v[r] * v[r];
                nrm = keel::sqrt(nrm);
                if (nrm > 0.0) {
                    v[0] += (v[0] >= 0.0) ? nrm : -nrm;
                    f64 vn = 0.0;
                    for (i32 r = 0; r < nr; ++r) vn += v[r] * v[r];
                    vn = keel::sqrt(vn);
                    if (vn > 0.0) {
                        for (i32 r = 0; r < nr; ++r) v[r] /= vn;
                        if (k > m) {
                            f64 dot = 0.0;
                            for (i32 r = 0; r < nr; ++r) dot += v[r] * h[k + r][k - 1];
                            h[k][k - 1] -= 2.0 * v[0] * dot;
                            for (i32 r = 1; r < nr; ++r) h[k + r][k - 1] = 0.0;
                        } else if (m > l_act) {
                            h[k][k - 1] = -h[k][k - 1];
                        }
                        for (i32 j = k; j < n; ++j) {
                            f64 dot = 0.0;
                            for (i32 r = 0; r < nr; ++r) dot += v[r] * h[k + r][j];
                            for (i32 r = 0; r < nr; ++r) h[k + r][j] -= 2.0 * v[r] * dot;
                        }
                        const i32 rmax = keel::min(k + 4, i + 1);
                        for (i32 row = 0; row < rmax; ++row) {
                            f64 dot = 0.0;
                            for (i32 r = 0; r < nr; ++r) dot += h[row][k + r] * v[r];
                            for (i32 r = 0; r < nr; ++r) h[row][k + r] -= 2.0 * dot * v[r];
                        }
                    }
                }
            }
        }
        if (!converged) break;
    }

    f64 angs[4]{};
    usize acnt = 0u;
    i32 idx = 0;
    while (idx < 4) {
        if (idx < 3 && keel::abs(h[idx + 1][idx]) > eps * (keel::abs(h[idx][idx]) + keel::abs(h[idx + 1][idx + 1]))) {
            const f64 a = h[idx][idx], b = h[idx][idx + 1], c = h[idx + 1][idx], d = h[idx + 1][idx + 1];
            const f64 tr = a + d;
            const f64 disc = tr * tr - 4.0 * (a * d - b * c);
            if (disc < 0.0 && acnt < 4u) {
                angs[acnt++] = keel::atan2(0.5 * keel::sqrt(-disc), 0.5 * tr);
            }
            idx += 2;
        } else {
            ++idx;
        }
    }
    ang0_out = (acnt >= 1u) ? angs[0] : 0.0;
    ang1_out = (acnt >= 2u) ? angs[1] : 0.0;
}

f64 biquad_angle_key(const f64 c[3]) noexcept {
    return c[1] / keel::sqrt(keel::max(c[2], 1e-300));
}

void write_sos_row(f64* dst, usize l_rows, usize r_idx, const f64 b[3], const f64 a[3]) noexcept {
    dst[0u * l_rows + r_idx] = b[0];
    dst[1u * l_rows + r_idx] = b[1];
    dst[2u * l_rows + r_idx] = b[2];
    dst[3u * l_rows + r_idx] = a[0];
    dst[4u * l_rows + r_idx] = a[1];
    dst[5u * l_rows + r_idx] = a[2];
}

c64 eval_zpk_at(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, f64 w) noexcept {
    const c64 ejw = keel::polar(1.0, w);
    c64 val(k, 0.0);
    for (usize i = 0u; i < z.size(); ++i) val *= (ejw - z[i]);
    for (usize i = 0u; i < p.size(); ++i) {
        const c64 d = ejw - p[i];
        val = (keel::abs(d) > 0.0) ? (val / d) : c64(0.0, 0.0);
    }
    return val;
}

c64 eval_sos_at(MatRef<f64> sos, f64 w) noexcept {
    const usize l_rows = sos.rows();
    const f64* sd = sos.data();
    const c64 e1 = keel::polar(1.0, -w);
    const c64 e2 = keel::polar(1.0, -2.0 * w);
    c64 acc(1.0, 0.0);
    for (usize i = 0u; i < l_rows; ++i) {
        const c64 num = sd[0u * l_rows + i] + sd[1u * l_rows + i] * e1 + sd[2u * l_rows + i] * e2;
        const c64 den = sd[3u * l_rows + i] + sd[4u * l_rows + i] * e1 + sd[5u * l_rows + i] * e2;
        acc *= num / den;
    }
    return acc;
}

} // namespace

Error spec_filter_cols(MatRef<f64> x, const SpecFilterOptions& opts, MutMatRef<f64> y,
                       Allocator* alloc) {
    const usize nx = x.rows();
    const usize ncols = x.cols();
    if (y.rows() != nx || y.cols() != ncols || !keel::is_finite(opts.fs) || !(opts.fs > 0.0) ||
        !keel::is_finite(opts.stopband_atten_db) || !(opts.stopband_atten_db > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (nx == 0u || ncols == 0u) return Error::ok();

    const f64 nyq = 0.5 * opts.fs;
    auto fac = [](f64 s) noexcept { return 0.99 - 0.98 * s; };
    const f64 s1 = opts.steepness1;
    const f64 s2 = opts.steepness2;
    if (!(s1 >= 0.5 && s1 < 1.0) || !(s2 >= 0.5 && s2 < 1.0)) return ErrorCode::InvalidArgument;

    f64 wp[2]{};
    f64 ws[2]{};
    f64 edges[4]{};
    usize wp_cnt = 1u;
    usize edge_pairs = 1u;

    if (opts.ftype == FilterType::Lowpass) {
        wp[0] = opts.f1 / nyq;
        if (!(wp[0] > 0.0 && wp[0] < 1.0)) return ErrorCode::InvalidArgument;
        ws[0] = wp[0] + fac(s1) * (1.0 - wp[0]);
        edges[0] = wp[0]; edges[1] = ws[0];
    } else if (opts.ftype == FilterType::Highpass) {
        wp[0] = opts.f1 / nyq;
        if (!(wp[0] > 0.0 && wp[0] < 1.0)) return ErrorCode::InvalidArgument;
        ws[0] = wp[0] - fac(s1) * wp[0];
        edges[0] = ws[0]; edges[1] = wp[0];
    } else if (opts.ftype == FilterType::Bandpass) {
        wp_cnt = 2u; edge_pairs = 2u;
        wp[0] = opts.f1 / nyq; wp[1] = opts.f2 / nyq;
        if (!(wp[0] > 0.0 && wp[0] < wp[1] && wp[1] < 1.0)) return ErrorCode::InvalidArgument;
        f64 w1 = fac(s1) * wp[0];
        f64 w2 = fac(s2) * (1.0 - wp[1]);
        if (opts.scalar_steepness) w1 = w2 = keel::min(w1, w2);
        ws[0] = wp[0] - w1; ws[1] = wp[1] + w2;
        edges[0] = ws[0]; edges[1] = wp[0];
        edges[2] = wp[1]; edges[3] = ws[1];
    } else {
        wp_cnt = 2u; edge_pairs = 2u;
        wp[0] = opts.f1 / nyq; wp[1] = opts.f2 / nyq;
        if (!(wp[0] > 0.0 && wp[0] < wp[1] && wp[1] < 1.0)) return ErrorCode::InvalidArgument;
        const f64 fc = 0.5 * (wp[0] + wp[1]);
        const f64 w1 = fac(s1) * (fc - wp[0]);
        const f64 w2 = fac(s2) * (wp[1] - fc);
        ws[0] = wp[0] + w1; ws[1] = wp[1] - w2;
        edges[0] = wp[0]; edges[1] = ws[0];
        edges[2] = ws[1]; edges[3] = wp[1];
    }

    constexpr f64 kRpDb = 0.1;
    const f64 rs_db = opts.stopband_atten_db;
    const f64 gp_lin = keel::pow(10.0, kRpDb / 20.0);
    const f64 dev_p = (gp_lin - 1.0) / (gp_lin + 1.0);
    const f64 dev_s = keel::pow(10.0, -rs_db / 20.0);
    const f64 delta = keel::min(dev_p, dev_s);
    const f64 atten_a = -20.0 * keel::log10(delta);
    const f64 beta = (atten_a > 50.0)
                         ? (0.1102 * (atten_a - 8.7))
                         : ((atten_a >= 21.0)
                                ? (0.5842 * keel::pow(atten_a - 21.0, 0.4) + 0.07886 * (atten_a - 21.0))
                                : 0.0);
    f64 df = edges[1] - edges[0];
    if (edge_pairs == 2u) df = keel::min(df, edges[3] - edges[2]);
    i32 n_fir = keel::max<i32>(2, as<i32>(keel::ceil((atten_a - 7.95) / (2.285 * kPi * df))));
    if ((n_fir % 2) != 0) n_fir += 1;

    const bool use_fir =
        (opts.resp == SpecFilterResp::Fir) ||
        (opts.resp == SpecFilterResp::Auto && nx > as<usize>(3 * n_fir));

    ArenaTemp scratch = keel::get_scratch(alloc);
    if (use_fir) {
        f64 wn_fir[2]{edges[0] + 0.5 * (edges[1] - edges[0]),
                      (edge_pairs == 2u) ? (edges[2] + 0.5 * (edges[3] - edges[2])) : 0.0};
        const bool first_pass = (opts.ftype == FilterType::Lowpass || opts.ftype == FilterType::Bandstop);
        const usize blen = as<usize>(n_fir) + 1u;
        Array<f64> win(blen, 0.0, scratch.allocator());
        KEEL_TRY(kaiser(beta, win.as_mut_ref()));
        Array<f64> b(blen, 0.0, scratch.allocator());
        KEEL_TRY(fir1_multiband(n_fir, ArrayRef<f64>(wn_fir, edge_pairs), first_pass, win.as_ref(),
                                true, b.as_mut_ref(), scratch.allocator()));
        const usize offset = blen / 2u;
        for (usize c = 0u; c < ncols; ++c) {
            const f64* xc = x.data() + c * nx;
            f64* yc = y.data() + c * nx;
            for (usize i = 0u; i < nx; ++i) {
                f64 acc = 0.0;
                for (usize k = 0u; k < blen; ++k) {
                    if (i + offset >= k && (i + offset - k) < nx) {
                        acc += xc[i + offset - k] * b[k];
                    }
                }
                yc[i] = acc;
            }
        }
        return Error::ok();
    }

    KEEL_TRY_ASSIGN(const OrderResult ord_res,
                    ellipord(ArrayRef<f64>(wp, wp_cnt), ArrayRef<f64>(ws, wp_cnt), kRpDb, rs_db, false));
    const i32 ord = ord_res.order;
    KEEL_TRY_ASSIGN(const ZpkResult full_zpk,
                    ellip_zpk(ord, kRpDb, rs_db, ArrayRef<f64>(wp, wp_cnt), opts.ftype, false,
                              scratch.allocator()));

    KEEL_TRY_ASSIGN(const SosResult base_sos,
                    zp2sos(full_zpk.z.as_ref(), full_zpk.p.as_ref(), full_zpk.k,
                           SosOrder::Down, SosScale::None, true, scratch.allocator()));
    const usize l_rows = base_sos.num_sections;
    const f64* src = base_sos.sos.data();
    Array<f64> sos_buf(l_rows * 6u, 0.0, scratch.allocator());

    const bool is_band = (opts.ftype == FilterType::Bandpass || opts.ftype == FilterType::Bandstop);
    if (!is_band) {
        const usize shift = ((ord % 2) == 0 && l_rows > 1u) ? 1u : 0u;
        for (usize r = 0u; r < l_rows; ++r) {
            const usize sr = (r + shift) % l_rows;
            const f64 scale = (r == 0u) ? base_sos.gain : 1.0;
            const f64 b[3] = {src[0u * l_rows + sr] * scale,
                              src[1u * l_rows + sr] * scale,
                              src[2u * l_rows + sr] * scale};
            const f64 a[3] = {src[3u * l_rows + sr],
                              src[4u * l_rows + sr],
                              src[5u * l_rows + sr]};
            write_sos_row(sos_buf.data(), l_rows, r, b, a);
        }
    } else {
        const usize npairs = as<usize>(ord / 2);
        const bool has_rem = ((ord % 2) != 0);
        const usize rot = (!has_rem && npairs > 1u) ? 1u : 0u;
        usize row = 0u;
        for (usize t = 0u; t < npairs; ++t) {
            const usize pi = (t + rot) % npairs;
            const usize r0 = 2u * pi;
            const usize r1 = 2u * pi + 1u;
            const f64 b0_scale = (src[0u * l_rows + r0] != 0.0) ? src[0u * l_rows + r0] : 1.0;
            const f64 b1_scale = (src[0u * l_rows + r1] != 0.0) ? src[0u * l_rows + r1] : 1.0;
            f64 b0[3] = {src[0u * l_rows + r0] / b0_scale, src[1u * l_rows + r0] / b0_scale,
                         src[2u * l_rows + r0] / b0_scale};
            f64 b1[3] = {src[0u * l_rows + r1] / b1_scale, src[1u * l_rows + r1] / b1_scale,
                         src[2u * l_rows + r1] / b1_scale};
            f64 a0[3] = {src[3u * l_rows + r0], src[4u * l_rows + r0], src[5u * l_rows + r0]};
            f64 a1[3] = {src[3u * l_rows + r1], src[4u * l_rows + r1], src[5u * l_rows + r1]};

            f64 b_hi[3]{}, b_lo[3]{};
            if (biquad_angle_key(b0) >= biquad_angle_key(b1)) {
                keel::copy_n(b0, 3u, b_hi); keel::copy_n(b1, 3u, b_lo);
            } else {
                keel::copy_n(b1, 3u, b_hi); keel::copy_n(b0, 3u, b_lo);
            }
            f64 a_hi[3]{}, a_lo[3]{};
            if (biquad_angle_key(a0) >= biquad_angle_key(a1)) {
                keel::copy_n(a0, 3u, a_hi); keel::copy_n(a1, 3u, a_lo);
            } else {
                keel::copy_n(a1, 3u, a_hi); keel::copy_n(a0, 3u, a_lo);
            }

            const f64 a4[5] = {
                a_lo[0] * a_hi[0],
                a_lo[0] * a_hi[1] + a_lo[1] * a_hi[0],
                a_lo[0] * a_hi[2] + a_lo[1] * a_hi[1] + a_lo[2] * a_hi[0],
                a_lo[1] * a_hi[2] + a_lo[2] * a_hi[1],
                a_lo[2] * a_hi[2],
            };
            f64 ang0 = 0.0, ang1 = 0.0;
            francis_schur_4x4_angles(a4, ang0, ang1);
            if (ang0 >= ang1) {
                write_sos_row(sos_buf.data(), l_rows, row++, b_hi, a_hi);
                write_sos_row(sos_buf.data(), l_rows, row++, b_lo, a_lo);
            } else {
                write_sos_row(sos_buf.data(), l_rows, row++, b_hi, a_lo);
                write_sos_row(sos_buf.data(), l_rows, row++, b_lo, a_hi);
            }
        }
        if (has_rem) {
            const usize sr = l_rows - 1u;
            const f64 b_scale = (src[0u * l_rows + sr] != 0.0) ? src[0u * l_rows + sr] : 1.0;
            const f64 b_rem[3] = {src[0u * l_rows + sr] / b_scale, src[1u * l_rows + sr] / b_scale,
                                  src[2u * l_rows + sr] / b_scale};
            const f64 a_rem[3] = {src[3u * l_rows + sr], src[4u * l_rows + sr], src[5u * l_rows + sr]};
            write_sos_row(sos_buf.data(), l_rows, row++, b_rem, a_rem);
        }

        const f64 w_chk = (opts.ftype == FilterType::Bandstop) ? 0.0 : (0.5 * kPi * (wp[0] + wp[1]));
        const c64 hz = eval_zpk_at(full_zpk.z.as_ref(), full_zpk.p.as_ref(), full_zpk.k, w_chk);
        const MatRef<f64> sos_ref(sos_buf.as_ref(), l_rows, 6u);
        const c64 hs = eval_sos_at(sos_ref, w_chk);
        const f64 g = (keel::abs(hs) > 0.0) ? (hz / hs).real() : base_sos.gain;
        sos_buf[0u * l_rows + 0u] *= g;
        sos_buf[1u * l_rows + 0u] *= g;
        sos_buf[2u * l_rows + 0u] *= g;
    }

    Array<f64> g_ones(l_rows, 1.0, scratch.allocator());
    return filtfilt_sos_cols(MatRef<f64>(sos_buf.as_ref(), l_rows, 6u), g_ones.as_ref(), x, y,
                             scratch.allocator());
}

} // namespace stem::signal
