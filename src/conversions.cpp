#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::signal {

namespace {

constexpr f64 kImagThresh = 1e-10;
constexpr f64 kConjTol = 1e-2;

inline bool is_real_root(c64 r) noexcept {
    return keel::abs(r.imag()) <= kImagThresh;
}

bool canonicalize_roots(ArrayRef<c64> in, Array<c64>& out, Allocator* alloc) {
    const usize n = in.size();
    Array<u8> used(n, u8{0}, alloc);
    out = Array<c64>(alloc);
    out.reserve(n);

    for (usize i = 0; i < n; ++i) {
        if (is_real_root(in[i])) {
            used[i] = 1;
            out.push_back(c64(in[i].real(), 0.0));
        }
    }

    for (;;) {
        usize best_i = n;
        usize best_j = n;
        f64 best_rel = Limits<f64>::infinity();
        for (usize i = 0; i < n; ++i) {
            if (used[i] != 0) continue;
            const c64 ci = keel::conj(in[i]);
            const f64 scale_i = keel::max(1.0, keel::abs(in[i]));
            for (usize j = i + 1; j < n; ++j) {
                if (used[j] != 0) continue;
                const f64 scale = keel::max(scale_i, keel::abs(in[j]));
                const f64 rel = keel::abs(in[j] - ci) / scale;
                if (rel < best_rel) {
                    best_rel = rel;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        if (best_i >= n || best_rel > kConjTol) {
            break;
        }
        used[best_i] = 1;
        used[best_j] = 1;
        const f64 re = 0.5 * (in[best_i].real() + in[best_j].real());
        const f64 im = 0.5 * (keel::abs(in[best_i].imag()) + keel::abs(in[best_j].imag()));
        if (im <= kImagThresh) {
            out.push_back(c64(re, 0.0));
            out.push_back(c64(re, 0.0));
        } else {
            out.push_back(c64(re, im));
            out.push_back(c64(re, -im));
        }
    }

    for (usize i = 0; i < n; ++i) {
        if (used[i] != 0) continue;
        const f64 scale = keel::max(1.0, keel::abs(in[i]));
        if (keel::abs(in[i].imag()) > kConjTol * scale) {
            return false;
        }
        out.push_back(c64(in[i].real(), 0.0));
    }
    return true;
}

struct RootPair {
    c64 a;
    c64 b;
    bool is_pair = false;
};

struct QuadCoeffs {
    f64 b1 = 0.0;
    f64 b2 = 0.0;
};

bool pop_pole_pair(Array<c64>& pool, RootPair& out) noexcept {
    if (pool.empty()) return false;
    usize pick_idx = 0;
    f64 best_abs = keel::abs(pool[0]);
    f64 best_re = keel::abs(pool[0].real());
    for (usize i = 1; i < pool.size(); ++i) {
        const f64 a = keel::abs(pool[i]);
        const f64 re = keel::abs(pool[i].real());
        if (a < best_abs || (a == best_abs && re < best_re)) {
            pick_idx = i;
            best_abs = a;
            best_re = re;
        }
    }
    const c64 pick = pool[pick_idx];
    if (is_real_root(pick)) {
        usize mate_idx = pool.size();
        f64 best_dist = Limits<f64>::infinity();
        for (usize i = 0; i < pool.size(); ++i) {
            if (i == pick_idx || !is_real_root(pool[i])) continue;
            const f64 d = keel::abs(pool[i] - pick);
            if (d < best_dist) {
                best_dist = d;
                mate_idx = i;
            }
        }
        if (mate_idx < pool.size()) {
            out = {c64(pick.real(), 0.0), c64(pool[mate_idx].real(), 0.0), true};
            const usize hi = keel::max(pick_idx, mate_idx);
            const usize lo = keel::min(pick_idx, mate_idx);
            pool.erase(hi);
            pool.erase(lo);
        } else {
            out = {c64(pick.real(), 0.0), c64(0.0, 0.0), false};
            pool.erase(pick_idx);
        }
    } else {
        const c64 conj_p = keel::conj(pick);
        usize mate_idx = pool.size();
        f64 best_dist = Limits<f64>::infinity();
        for (usize i = 0; i < pool.size(); ++i) {
            if (i == pick_idx) continue;
            const f64 d = keel::abs(pool[i] - conj_p);
            if (d < best_dist) {
                best_dist = d;
                mate_idx = i;
            }
        }
        if (mate_idx >= pool.size()) {
            return false;
        }
        out = {pick, pool[mate_idx], true};
        const usize hi = keel::max(pick_idx, mate_idx);
        const usize lo = keel::min(pick_idx, mate_idx);
        pool.erase(hi);
        pool.erase(lo);
    }
    return true;
}

bool pop_closest_zero_pair(Array<c64>& zeros, c64 target, RootPair& out) noexcept {
    if (zeros.empty()) return false;
    usize pick_idx = 0;
    f64 best_dist = keel::abs(zeros[0] - target);
    for (usize i = 1; i < zeros.size(); ++i) {
        const f64 d = keel::abs(zeros[i] - target);
        if (d < best_dist) {
            best_dist = d;
            pick_idx = i;
        }
    }
    const c64 pick = zeros[pick_idx];
    if (is_real_root(pick)) {
        usize mate_idx = zeros.size();
        f64 best_mate = Limits<f64>::infinity();
        for (usize i = 0; i < zeros.size(); ++i) {
            if (i == pick_idx || !is_real_root(zeros[i])) continue;
            const f64 d = keel::abs(zeros[i] - target);
            if (d < best_mate) {
                best_mate = d;
                mate_idx = i;
            }
        }
        if (mate_idx < zeros.size()) {
            out = {c64(pick.real(), 0.0), c64(zeros[mate_idx].real(), 0.0), true};
            const usize hi = keel::max(pick_idx, mate_idx);
            const usize lo = keel::min(pick_idx, mate_idx);
            zeros.erase(hi);
            zeros.erase(lo);
        } else {
            out = {c64(pick.real(), 0.0), c64(0.0, 0.0), false};
            zeros.erase(pick_idx);
        }
    } else {
        const c64 conj_p = keel::conj(pick);
        usize mate_idx = zeros.size();
        f64 best_dist2 = Limits<f64>::infinity();
        for (usize i = 0; i < zeros.size(); ++i) {
            if (i == pick_idx) continue;
            const f64 d = keel::abs(zeros[i] - conj_p);
            if (d < best_dist2) {
                best_dist2 = d;
                mate_idx = i;
            }
        }
        if (mate_idx >= zeros.size()) {
            return false;
        }
        out = {pick, zeros[mate_idx], true};
        const usize hi = keel::max(pick_idx, mate_idx);
        const usize lo = keel::min(pick_idx, mate_idx);
        zeros.erase(hi);
        zeros.erase(lo);
    }
    return true;
}

QuadCoeffs pair_to_quad(const RootPair& p) noexcept {
    if (!p.is_pair) {
        return {-p.a.real(), 0.0};
    }
    if (!is_real_root(p.a) || !is_real_root(p.b)) {
        return {-2.0 * p.a.real(), p.a.real() * p.a.real() + p.a.imag() * p.a.imag()};
    }
    return {-(p.a.real() + p.b.real()), p.a.real() * p.b.real()};
}

inline c64 pair_centroid(const RootPair& p) noexcept {
    if (!p.is_pair) return p.a;
    return (p.a + p.b) * 0.5;
}

Error append_section_roots(const f64* coeffs, usize n, Array<c64>& out, Allocator* scratch_alloc) {
    usize trimmed_len = n;
    while (trimmed_len > 1 && keel::abs(coeffs[trimmed_len - 1]) < 1e-15) {
        --trimmed_len;
    }
    if (trimmed_len < 2) return Error::ok();
    KEEL_TRY_ASSIGN(Array<c64> r,
                    stem::poly::roots(ArrayRef<f64>(coeffs, trimmed_len), scratch_alloc));
    for (usize i = 0; i < r.size(); ++i) {
        out.push_back(r[i]);
    }
    return Error::ok();
}

} // namespace

Result<SosResult> zp2sos(ArrayRef<c64> zeros_in, ArrayRef<c64> poles_in, f64 gain,
                         bool surplus_at_origin, Allocator* alloc) {
    return zp2sos(zeros_in, poles_in, gain, SosOrder::Up, SosScale::None, surplus_at_origin, alloc);
}

namespace {

f64 eval_tf_lp_norm(ArrayRef<f64> num, ArrayRef<f64> den, SosScale scale) noexcept {
    constexpr usize kGrid = 2048u;
    const f64 d_theta = kPi / as<f64>(kGrid);
    auto mag_at = [&](f64 w) noexcept -> f64 {
        const c64 ejw(keel::cos(w), -keel::sin(w));
        c64 nv(0.0, 0.0);
        c64 dv(0.0, 0.0);
        c64 pw(1.0, 0.0);
        for (usize i = 0u; i < num.size(); ++i) {
            nv += num[i] * pw;
            pw *= ejw;
        }
        pw = c64(1.0, 0.0);
        for (usize i = 0u; i < den.size(); ++i) {
            dv += den[i] * pw;
            pw *= ejw;
        }
        const f64 dm = keel::abs(dv);
        return (dm > 1e-300) ? (keel::abs(nv) / dm) : 0.0;
    };
    if (scale == SosScale::Inf) {
        f64 mx = 0.0;
        for (usize m = 0u; m <= kGrid; ++m) {
            mx = keel::max(mx, mag_at(as<f64>(m) * d_theta));
        }
        return mx;
    }
    f64 sum2 = 0.0;
    for (usize m = 0u; m <= kGrid; ++m) {
        const f64 v = mag_at(as<f64>(m) * d_theta);
        const f64 w = (m == 0u || m == kGrid) ? 0.5 : 1.0;
        sum2 += w * v * v;
    }
    return keel::sqrt(sum2 / as<f64>(kGrid));
}

} // namespace

Result<SosResult> zp2sos(ArrayRef<c64> zeros_in, ArrayRef<c64> poles_in, f64 gain,
                         SosOrder order, SosScale scale, bool surplus_at_origin, Allocator* alloc) {
    if (poles_in.empty()) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> zeros(scratch.allocator());
    Array<c64> poles(scratch.allocator());
    if (!canonicalize_roots(zeros_in, zeros, scratch.allocator()) ||
        !canonicalize_roots(poles_in, poles, scratch.allocator())) {
        return ErrorCode::InvalidArgument;
    }

    auto split_roots = [&](ArrayRef<c64> src, Array<f64>& reals, Array<c64>& cplx) {
        for (usize i = 0u; i < src.size(); ++i) {
            if (is_real_root(src[i])) {
                reals.push_back(src[i].real());
            } else if (src[i].imag() > 0.0) {
                cplx.push_back(src[i]);
            }
        }
    };

    Array<f64> p_real(scratch.allocator());
    Array<c64> p_cplx(scratch.allocator());
    Array<f64> z_real(scratch.allocator());
    Array<c64> z_cplx(scratch.allocator());
    split_roots(poles.as_ref(), p_real, p_cplx);
    split_roots(zeros.as_ref(), z_real, z_cplx);

    struct SecItem {
        f64 b1 = 0.0;
        f64 b2 = 0.0;
        f64 a1 = 0.0;
        f64 a2 = 0.0;
        f64 mag = 0.0;
        f64 abs_re = 0.0;
        bool no_zeros = false;
    };
    Array<SecItem> secs(scratch.allocator());

    if ((p_real.size() % 2u) == 1u) {
        usize p_idx = 0u;
        for (usize i = 1u; i < p_real.size(); ++i) {
            if (keel::abs(p_real[i]) < keel::abs(p_real[p_idx])) p_idx = i;
        }
        const f64 pr = p_real[p_idx];
        p_real.erase(p_idx);
        SecItem sec{0.0, 0.0, -pr, 0.0, keel::abs(pr), keel::abs(pr), true};
        const usize rem_p_sec = p_cplx.size() + p_real.size() / 2u;
        const usize z_pair_cnt = z_cplx.size() + z_real.size() / 2u;
        if ((z_real.size() % 2u) == 1u) {
            usize z_idx = 0u;
            for (usize i = 1u; i < z_real.size(); ++i) {
                if (keel::abs(z_real[i] - pr) < keel::abs(z_real[z_idx] - pr)) z_idx = i;
            }
            sec.b1 = -z_real[z_idx];
            sec.no_zeros = false;
            z_real.erase(z_idx);
        } else if (z_pair_cnt > rem_p_sec) {
            if (z_real.size() >= 2u) {
                keel::sort(z_real);
                usize best_i = 0u;
                f64 best_d = keel::abs(z_real[0] - pr) + keel::abs(z_real[1] - pr);
                for (usize i = 1u; i + 1u < z_real.size(); ++i) {
                    const f64 d = keel::abs(z_real[i] - pr) + keel::abs(z_real[i + 1u] - pr);
                    if (d < best_d) { best_d = d; best_i = i; }
                }
                const f64 z1 = z_real[best_i], z2 = z_real[best_i + 1u];
                sec.b1 = -(z1 + z2);
                sec.b2 = z1 * z2;
                sec.no_zeros = false;
                z_real.erase(best_i + 1u);
                z_real.erase(best_i);
            } else if (!z_cplx.empty()) {
                usize zi = 0u;
                for (usize i = 1u; i < z_cplx.size(); ++i) {
                    if (keel::abs(z_cplx[i] - c64(pr, 0.0)) < keel::abs(z_cplx[zi] - c64(pr, 0.0))) zi = i;
                }
                const c64 z = z_cplx[zi];
                sec.b1 = -2.0 * z.real();
                sec.b2 = z.real() * z.real() + z.imag() * z.imag();
                sec.no_zeros = false;
                z_cplx.erase(zi);
            }
        }
        secs.push_back(sec);
    }

    keel::sort(p_real);
    keel::sort(z_real);
    struct RealPair {
        f64 a = 0.0;
        f64 b = 0.0;
        f64 mag = 0.0;
        f64 abs_re = 0.0;
    };
    Array<RealPair> z_rpairs(scratch.allocator());
    for (usize i = 0u; i + 1u < z_real.size(); i += 2u) {
        const f64 z1 = z_real[i];
        const f64 z2 = z_real[i + 1u];
        const f64 m1 = keel::abs(z1), m2 = keel::abs(z2);
        z_rpairs.push_back({z1, z2, keel::max(m1, m2), keel::max(m1, m2)});
    }
    bool has_single_z = ((z_real.size() % 2u) == 1u);
    f64 single_z = has_single_z ? z_real[z_real.size() - 1u] : 0.0;

    struct PoleEntry {
        bool is_cplx = false;
        c64 c{0.0, 0.0};
        RealPair rp{};
        f64 mag = 0.0;
        f64 abs_re = 0.0;
    };
    Array<PoleEntry> pole_entries(scratch.allocator());
    for (usize i = 0u; i < p_cplx.size(); ++i) {
        pole_entries.push_back({true, p_cplx[i], {}, keel::abs(p_cplx[i]), keel::abs(p_cplx[i].real())});
    }
    for (usize i = 0u; i + 1u < p_real.size(); i += 2u) {
        const f64 p1 = p_real[i], p2 = p_real[i + 1u];
        const f64 m = keel::max(keel::abs(p1), keel::abs(p2));
        pole_entries.push_back({false, {}, {p1, p2, m, m}, m, m});
    }
    keel::sort(pole_entries, [](const PoleEntry& lhs, const PoleEntry& rhs) {
        if (lhs.mag != rhs.mag) return lhs.mag > rhs.mag;
        return lhs.abs_re > rhs.abs_re;
    });

    auto dist_zpair_to_c = [](const RealPair& zp, c64 target) noexcept -> f64 {
        return keel::min(keel::abs(c64(zp.a, 0.0) - target), keel::abs(c64(zp.b, 0.0) - target));
    };

    for (usize s = 0u; s < pole_entries.size(); ++s) {
        const PoleEntry& pe = pole_entries[s];
        SecItem sec{};
        sec.mag = pe.mag;
        sec.abs_re = pe.abs_re;
        if (pe.is_cplx) {
            sec.a1 = -2.0 * pe.c.real();
            sec.a2 = pe.c.real() * pe.c.real() + pe.c.imag() * pe.c.imag();
            if (!z_cplx.empty()) {
                usize zi = 0u;
                f64 best = keel::abs(z_cplx[0] - pe.c);
                for (usize i = 1u; i < z_cplx.size(); ++i) {
                    const f64 d = keel::abs(z_cplx[i] - pe.c);
                    if (d < best) { best = d; zi = i; }
                }
                const c64 z = z_cplx[zi];
                z_cplx.erase(zi);
                sec.b1 = -2.0 * z.real();
                sec.b2 = z.real() * z.real() + z.imag() * z.imag();
            } else if (!z_rpairs.empty()) {
                usize zi = 0u;
                f64 best = dist_zpair_to_c(z_rpairs[0], pe.c);
                for (usize i = 1u; i < z_rpairs.size(); ++i) {
                    const f64 d = dist_zpair_to_c(z_rpairs[i], pe.c);
                    if (d < best) { best = d; zi = i; }
                }
                const RealPair zp = z_rpairs[zi];
                z_rpairs.erase(zi);
                sec.b1 = -(zp.a + zp.b);
                sec.b2 = zp.a * zp.b;
            } else if (has_single_z) {
                sec.b1 = -single_z;
                sec.b2 = 0.0;
                has_single_z = false;
            } else {
                sec.no_zeros = true;
            }
        } else {
            sec.a1 = -(pe.rp.a + pe.rp.b);
            sec.a2 = pe.rp.a * pe.rp.b;
            auto dist_rp = [&](const RealPair& zp) noexcept -> f64 {
                return keel::min(keel::min(keel::abs(zp.a - pe.rp.a), keel::abs(zp.a - pe.rp.b)),
                                 keel::min(keel::abs(zp.b - pe.rp.a), keel::abs(zp.b - pe.rp.b)));
            };
            if (!z_rpairs.empty()) {
                usize zi = 0u;
                f64 best = dist_rp(z_rpairs[0]);
                for (usize i = 1u; i < z_rpairs.size(); ++i) {
                    const f64 d = dist_rp(z_rpairs[i]);
                    if (d < best) { best = d; zi = i; }
                }
                const RealPair zp = z_rpairs[zi];
                z_rpairs.erase(zi);
                sec.b1 = -(zp.a + zp.b);
                sec.b2 = zp.a * zp.b;
            } else if (!z_cplx.empty()) {
                usize zi = 0u;
                auto dc = [&](c64 z) noexcept -> f64 {
                    return keel::min(keel::abs(z - c64(pe.rp.a, 0.0)), keel::abs(z - c64(pe.rp.b, 0.0)));
                };
                f64 best = dc(z_cplx[0]);
                for (usize i = 1u; i < z_cplx.size(); ++i) {
                    const f64 d = dc(z_cplx[i]);
                    if (d < best) { best = d; zi = i; }
                }
                const c64 z = z_cplx[zi];
                z_cplx.erase(zi);
                sec.b1 = -2.0 * z.real();
                sec.b2 = z.real() * z.real() + z.imag() * z.imag();
            } else if (has_single_z) {
                sec.b1 = -single_z;
                sec.b2 = 0.0;
                has_single_z = false;
            } else {
                sec.no_zeros = true;
            }
        }
        secs.push_back(sec);
    }

    if (!z_cplx.empty() || !z_rpairs.empty() || has_single_z) {
        return ErrorCode::InvalidArgument;
    }

    keel::sort(secs, [](const SecItem& lhs, const SecItem& rhs) {
        if (lhs.mag != rhs.mag) return lhs.mag < rhs.mag;
        return lhs.abs_re < rhs.abs_re;
    });

    const usize num_sec = secs.size();
    SosResult out{Array<f64>(num_sec * 6, 0.0, alloc), num_sec, gain};
    f64* p = out.sos.data();
    for (usize r = 0; r < num_sec; ++r) {
        const usize src = (order == SosOrder::Down) ? (num_sec - 1u - r) : r;
        const SecItem& sc = secs[src];
        if (sc.no_zeros && surplus_at_origin) {
            p[0 * num_sec + r] = 0.0;
            p[1 * num_sec + r] = 0.0;
            p[2 * num_sec + r] = 1.0;
        } else {
            p[0 * num_sec + r] = 1.0;
            p[1 * num_sec + r] = sc.b1;
            p[2 * num_sec + r] = sc.b2;
        }
        p[3 * num_sec + r] = 1.0;
        p[4 * num_sec + r] = sc.a1;
        p[5 * num_sec + r] = sc.a2;
    }

    if (scale != SosScale::None && num_sec > 0u) {
        Array<f64> num_acc(1u, 1.0, scratch.allocator());
        Array<f64> den_acc(1u, 1.0, scratch.allocator());
        Array<f64> s_norm(num_sec, 1.0, scratch.allocator());
        for (usize r = 0u; r < num_sec; ++r) {
            const f64 ar[3] = {p[3 * num_sec + r], p[4 * num_sec + r], p[5 * num_sec + r]};
            den_acc = stem::poly::mul(den_acc.as_ref(), ArrayRef<f64>(ar, 3u), scratch.allocator());
            const f64 nrm = eval_tf_lp_norm(num_acc.as_ref(), den_acc.as_ref(), scale);
            s_norm[r] = (nrm > 1e-300) ? nrm : 1.0;
            if (r + 1u < num_sec) {
                const f64 br[3] = {p[0 * num_sec + r], p[1 * num_sec + r], p[2 * num_sec + r]};
                num_acc = stem::poly::mul(num_acc.as_ref(), ArrayRef<f64>(br, 3u), scratch.allocator());
            }
        }
        out.gain = 1.0 / s_norm[0];
        for (usize r = 0u; r + 1u < num_sec; ++r) {
            const f64 sc = s_norm[r] / s_norm[r + 1u];
            p[0 * num_sec + r] *= sc;
            p[1 * num_sec + r] *= sc;
            p[2 * num_sec + r] *= sc;
        }
        const usize last = num_sec - 1u;
        const f64 sc_last = gain * s_norm[last];
        p[0 * num_sec + last] *= sc_last;
        p[1 * num_sec + last] *= sc_last;
        p[2 * num_sec + last] *= sc_last;
    }

    return out;
}

Result<SosResult> SosResult::with_embedded_gain(Allocator* alloc) const {
    if (!sos.empty() && sos.size() != num_sections * 6) {
        return ErrorCode::InvalidArgument;
    }
    SosResult out{Array<f64>::from(sos.as_ref(), alloc), num_sections, gain};
    if (num_sections == 0 || gain == 1.0) {
        return out;
    }
    f64* p = out.sos.data();
    if (gain == 0.0) {
        p[0 * num_sections + 0] = 0.0;
        p[1 * num_sections + 0] = 0.0;
        p[2 * num_sections + 0] = 0.0;
        out.gain = 1.0;
        return out;
    }
    const f64 g_abs = keel::pow(keel::abs(gain), 1.0 / as<f64>(num_sections));
    const f64 sign = (gain < 0.0) ? -1.0 : 1.0;
    for (usize r = 0; r < num_sections; ++r) {
        const f64 sc = (r == 0) ? (sign * g_abs) : g_abs;
        p[0 * num_sections + r] *= sc;
        p[1 * num_sections + r] *= sc;
        p[2 * num_sections + r] *= sc;
    }
    out.gain = 1.0;
    return out;
}

Result<SosResultF32> SosResult::to_f32(Allocator* alloc) const {
    if (!sos.empty() && sos.size() != num_sections * 6) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    KEEL_TRY_ASSIGN(const SosResult emb, with_embedded_gain(scratch.allocator()));
    Array<f32> sos32(emb.sos.size(), 0.0f, alloc);
    for (usize i = 0; i < emb.sos.size(); ++i) {
        sos32[i] = as<f32>(emb.sos[i]);
    }
    return SosResultF32{keel::move(sos32), emb.num_sections, as<f32>(emb.gain)};
}

Result<SosResultF32> SosResultF32::with_embedded_gain(Allocator* alloc) const {
    if (!sos.empty() && sos.size() != num_sections * 6) {
        return ErrorCode::InvalidArgument;
    }
    SosResultF32 out{Array<f32>::from(sos.as_ref(), alloc), num_sections, gain};
    if (num_sections == 0 || gain == 1.0f) {
        return out;
    }
    f32* p = out.sos.data();
    if (gain == 0.0f) {
        p[0 * num_sections + 0] = 0.0f;
        p[1 * num_sections + 0] = 0.0f;
        p[2 * num_sections + 0] = 0.0f;
        out.gain = 1.0f;
        return out;
    }
    const f64 g64 = as<f64>(gain);
    const f64 g_abs = keel::pow(keel::abs(g64), 1.0 / as<f64>(num_sections));
    const f64 sign = (g64 < 0.0) ? -1.0 : 1.0;
    for (usize r = 0; r < num_sections; ++r) {
        const f64 sc = (r == 0) ? (sign * g_abs) : g_abs;
        p[0 * num_sections + r] = as<f32>(as<f64>(p[0 * num_sections + r]) * sc);
        p[1 * num_sections + r] = as<f32>(as<f64>(p[1 * num_sections + r]) * sc);
        p[2 * num_sections + r] = as<f32>(as<f64>(p[2 * num_sections + r]) * sc);
    }
    out.gain = 1.0f;
    return out;
}

Result<SosResult> tf2sos(ArrayRef<c64> b, ArrayRef<c64> a, Allocator* alloc) {
    return tf2sos(b, a, SosOrder::Up, SosScale::None, alloc);
}

Result<SosResult> tf2sos(ArrayRef<c64> b, ArrayRef<c64> a, SosOrder order, SosScale scale,
                         Allocator* alloc) {
    if (a.empty() || a[0] == c64(0.0, 0.0) || b.empty()) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    c64 b_lead(0.0, 0.0);
    for (usize i = 0; i < b.size(); ++i) {
        if (b[i] != c64(0.0, 0.0)) {
            b_lead = b[i];
            break;
        }
    }
    const f64 gain = (b_lead / a[0]).real();
    KEEL_TRY_ASSIGN(const Array<c64> zeros, stem::poly::roots(b, scratch.allocator()));
    KEEL_TRY_ASSIGN(const Array<c64> poles, stem::poly::roots(a, scratch.allocator()));
    return zp2sos(zeros.as_ref(), poles.as_ref(), gain, order, scale, /*surplus_at_origin=*/false,
                  alloc);
}

Result<SosResult> tf2sos(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    return tf2sos(b, a, SosOrder::Up, SosScale::None, alloc);
}

Result<SosResult> tf2sos(ArrayRef<f64> b, ArrayRef<f64> a, SosOrder order, SosScale scale,
                         Allocator* alloc) {
    if (a.empty() || a[0] == 0.0 || b.empty()) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    f64 b_lead = 0.0;
    for (usize i = 0; i < b.size(); ++i) {
        if (b[i] != 0.0) {
            b_lead = b[i];
            break;
        }
    }
    const f64 gain = b_lead / a[0];
    KEEL_TRY_ASSIGN(const Array<c64> zeros, stem::poly::roots(b, scratch.allocator()));
    KEEL_TRY_ASSIGN(const Array<c64> poles, stem::poly::roots(a, scratch.allocator()));
    return zp2sos(zeros.as_ref(), poles.as_ref(), gain, order, scale, /*surplus_at_origin=*/false,
                  alloc);
}

Result<TfResult> sos2tf(MatRef<f64> sos, f64 gain, Allocator* alloc) {
    if (sos.empty() || sos.cols() != 6) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_sections = sos.rows();
    const f64* sos_ptr = sos.data();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> b(1, 1.0, scratch.allocator());
    Array<f64> a(1, 1.0, scratch.allocator());
    for (usize i = 0; i < num_sections; ++i) {
        const f64 bs[3] = {sos_ptr[0 * num_sections + i], sos_ptr[1 * num_sections + i],
                           sos_ptr[2 * num_sections + i]};
        const f64 as_sec[3] = {sos_ptr[3 * num_sections + i], sos_ptr[4 * num_sections + i],
                               sos_ptr[5 * num_sections + i]};
        b = stem::poly::mul(b.as_ref(), ArrayRef<f64>(bs, 3), scratch.allocator());
        a = stem::poly::mul(a.as_ref(), ArrayRef<f64>(as_sec, 3), scratch.allocator());
    }
    if (gain != 1.0) {
        for (usize i = 0; i < b.size(); ++i) b[i] *= gain;
    }
    return TfResult{Array<f64>(b.as_ref(), alloc), Array<f64>(a.as_ref(), alloc)};
}

Result<ZpkResult> sos2zp(MatRef<f64> sos, f64 gain, Allocator* alloc) {
    if (sos.empty() || sos.cols() != 6) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_sections = sos.rows();
    const f64* sos_ptr = sos.data();
    ArenaTemp scratch = keel::get_scratch(alloc);
    ZpkResult out{Array<c64>(alloc), Array<c64>(alloc), gain};
    f64 total_gain = gain;
    for (usize i = 0; i < num_sections; ++i) {
        const f64 b_arr[3] = {sos_ptr[0 * num_sections + i], sos_ptr[1 * num_sections + i],
                              sos_ptr[2 * num_sections + i]};
        const f64 a_arr[3] = {sos_ptr[3 * num_sections + i], sos_ptr[4 * num_sections + i],
                              sos_ptr[5 * num_sections + i]};
        KEEL_TRY(append_section_roots(b_arr, 3, out.z, scratch.allocator()));
        KEEL_TRY(append_section_roots(a_arr, 3, out.p, scratch.allocator()));
        if (keel::abs(a_arr[0]) > 1e-15) {
            total_gain *= b_arr[0] / a_arr[0];
        }
    }
    out.k = total_gain;
    return out;
}

Result<StateSpaceResult> tf2ss(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    for (usize i = 0; i < b.size(); ++i) {
        if (!keel::is_finite(b[i])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < a.size(); ++i) {
        if (!keel::is_finite(a[i])) return ErrorCode::InvalidArgument;
    }

    usize a_start = 0;
    while (a_start + 1 < a.size() && a[a_start] == 0.0) ++a_start;
    const ArrayRef<f64> a_s = a.slice(a_start);
    if (a_s.empty() || keel::abs(a_s[0]) < 1e-15) return ErrorCode::InvalidArgument;

    usize b_start = 0;
    while (b_start + 1 < b.size() && b[b_start] == 0.0) ++b_start;
    const ArrayRef<f64> b_s = b.slice(b_start);
    if (b_s.size() > a_s.size()) return ErrorCode::InvalidArgument;

    const usize na = a_s.size();
    const f64 a0 = a_s[0];

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> ah(na, scratch.allocator());
    for (usize i = 0; i < na; ++i) ah[i] = a_s[i] / a0;

    const usize nb = b_s.size();
    Array<f64> bh(na, 0.0, scratch.allocator());
    for (usize i = 0; i < nb; ++i) bh[na - nb + i] = b_s[i] / a0;

    const usize order = na - 1;
    const f64 d_val = bh[0];

    StateSpaceResult out{
        Array<f64>(order * order, 0.0, alloc),
        Array<f64>(order, 0.0, alloc),
        Array<f64>(order, 0.0, alloc),
        d_val,
        order,
    };
    if (order == 0) {
        return out;
    }
    for (usize j = 0; j < order; ++j) {
        out.a[0 + j * order] = -ah[j + 1];
    }
    for (usize i = 0; i + 1 < order; ++i) {
        out.a[(i + 1) + i * order] = 1.0;
    }

    out.b[0] = 1.0;
    for (usize j = 0; j < order; ++j) {
        out.c[j] = bh[j + 1] - ah[j + 1] * d_val;
    }
    return out;
}

Result<SimoStateSpaceResult> tf2ss_simo(MatRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    const usize outputs = b.rows();
    const usize nb_cols = b.cols();
    if (outputs == 0u || nb_cols == 0u) return ErrorCode::InvalidArgument;
    for (usize i = 0u; i < outputs * nb_cols; ++i) {
        if (!keel::is_finite(b.data()[i])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < a.size(); ++i) {
        if (!keel::is_finite(a[i])) return ErrorCode::InvalidArgument;
    }
    usize a_start = 0u;
    while (a_start + 1u < a.size() && a[a_start] == 0.0) ++a_start;
    const ArrayRef<f64> a_s = a.slice(a_start);
    if (a_s.empty() || keel::abs(a_s[0]) < 1e-15) return ErrorCode::InvalidArgument;

    const usize na = a_s.size();
    const f64 a0 = a_s[0];
    const usize order = na - 1u;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> ah(na, scratch.allocator());
    for (usize i = 0u; i < na; ++i) ah[i] = a_s[i] / a0;

    SimoStateSpaceResult out(alloc);
    out.a = Array<f64>(order * order, 0.0, alloc);
    out.b = Array<f64>(order, 0.0, alloc);
    out.c = Array<f64>(outputs * order, 0.0, alloc);
    out.d = Array<f64>(outputs, 0.0, alloc);
    out.order = order;
    out.outputs = outputs;

    if (order > 0u) {
        for (usize j = 0u; j < order; ++j) {
            out.a[0u + j * order] = -ah[j + 1u];
        }
        for (usize i = 0u; i + 1u < order; ++i) {
            out.a[(i + 1u) + i * order] = 1.0;
        }
        out.b[0u] = 1.0;
    }

    Array<f64> row_buf(nb_cols, 0.0, scratch.allocator());
    Array<f64> bh(na, 0.0, scratch.allocator());
    const f64* bd = b.data();
    for (usize r = 0u; r < outputs; ++r) {
        for (usize c = 0u; c < nb_cols; ++c) {
            row_buf[c] = bd[r + c * outputs];
        }
        usize b_start = 0u;
        while (b_start + 1u < nb_cols && row_buf[b_start] == 0.0) ++b_start;
        const usize nb_eff = nb_cols - b_start;
        if (nb_eff > na) {
            return ErrorCode::InvalidArgument;
        }
        for (usize i = 0u; i < na; ++i) bh[i] = 0.0;
        for (usize i = 0u; i < nb_eff; ++i) {
            bh[na - nb_eff + i] = row_buf[b_start + i] / a0;
        }
        const f64 d_r = bh[0u];
        out.d[r] = d_r;
        for (usize j = 0u; j < order; ++j) {
            out.c[r + j * outputs] = bh[j + 1u] - ah[j + 1u] * d_r;
        }
    }
    return out;
}

Result<TfResult> ss2tf(MatRef<f64> a, ArrayRef<f64> b, ArrayRef<f64> c, f64 d, Allocator* alloc) {
    if (!keel::is_finite(d)) {
        return ErrorCode::InvalidArgument;
    }
    if (a.empty()) {
        return TfResult{Array<f64>(1, d, alloc), Array<f64>(1, 1.0, alloc)};
    }
    if (a.rows() != a.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize order = a.rows();
    if (b.size() < order || c.size() < order) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < order * order; ++i) {
        if (!keel::is_finite(a.data()[i])) return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < order; ++i) {
        if (!keel::is_finite(b[i]) || !keel::is_finite(c[i])) return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const f64* a_ptr = a.data();
    auto mat_mul = [order](const f64* x, ArrayRef<f64> y, Array<f64>& res) noexcept {
        for (usize i = 0; i < order * order; ++i) res[i] = 0.0;
        for (usize i = 0; i < order; ++i) {
            for (usize j = 0; j < order; ++j) {
                f64 s = 0.0;
                for (usize k = 0; k < order; ++k) {
                    s += x[k * order + i] * y[j * order + k];
                }
                res[j * order + i] = s;
            }
        }
    };
    Array<f64> tmp_v(order, 0.0, scratch.allocator());
    auto dot_cmb = [order, &b, &c, &tmp_v](ArrayRef<f64> mat) noexcept {
        for (usize i = 0; i < order; ++i) {
            f64 s = 0.0;
            for (usize k = 0; k < order; ++k) {
                s += mat[k * order + i] * b[k];
            }
            tmp_v[i] = s;
        }
        f64 res = 0.0;
        for (usize i = 0; i < order; ++i) res += c[i] * tmp_v[i];
        return res;
    };

    Array<f64> m_mat(order * order, 0.0, scratch.allocator());
    Array<f64> am_mat(order * order, 0.0, scratch.allocator());
    for (usize i = 0; i < order; ++i) m_mat[i * order + i] = 1.0;

    Array<f64> a_coeffs(order + 1, 0.0, scratch.allocator());
    a_coeffs[order] = 1.0;
    Array<f64> cmb(order, 0.0, scratch.allocator());
    cmb[0] = dot_cmb(m_mat.as_ref());

    for (usize k = 1; k <= order; ++k) {
        mat_mul(a_ptr, m_mat.as_ref(), am_mat);
        f64 trace = 0.0;
        for (usize i = 0; i < order; ++i) trace += am_mat[i * order + i];
        const f64 ck = -trace / as<f64>(k);
        a_coeffs[order - k] = ck;
        for (usize i = 0; i < order * order; ++i) m_mat[i] = am_mat[i];
        for (usize i = 0; i < order; ++i) m_mat[i * order + i] += ck;
        if (k < order) cmb[k] = dot_cmb(m_mat.as_ref());
    }

    Array<f64> b_coeffs(order + 1, 0.0, scratch.allocator());
    b_coeffs[order] = d;
    for (usize k = 0; k < order; ++k) {
        b_coeffs[order - 1 - k] = d * a_coeffs[order - 1 - k] + cmb[k];
    }

    TfResult out{Array<f64>(order + 1, alloc), Array<f64>(order + 1, alloc)};
    for (usize i = 0; i <= order; ++i) {
        out.a[i] = a_coeffs[order - i];
        out.b[i] = b_coeffs[order - i];
    }
    return out;
}

Error scale_filter_sections(MatRef<f64> ctf_num, ArrayRef<f64> sv, MutMatRef<f64> out) noexcept {
    const usize k_rows = ctf_num.rows();
    const usize q_cols = ctf_num.cols();
    if (out.rows() != k_rows || out.cols() != q_cols) {
        return ErrorCode::InvalidArgument;
    }
    const usize nsv = sv.size();
    const bool scalar_g = (nsv == 1u);
    const bool vector_g = (nsv == k_rows + 1u);
    if (!scalar_g && !vector_g) {
        return ErrorCode::InvalidArgument;
    }
    const f64 overall = scalar_g ? sv[0] : sv[k_rows];
    const f64 root =
        (k_rows == 0u) ? 0.0 : keel::pow(keel::abs(overall), 1.0 / as<f64>(k_rows));
    const f64 sgn = (overall > 0.0) ? 1.0 : ((overall < 0.0) ? -1.0 : 0.0);
    const f64* src = ctf_num.data();
    f64* dst = out.data();
    for (usize k = 0u; k < k_rows; ++k) {
        f64 factor = vector_g ? (root * sv[k]) : root;
        if (k + 1u == k_rows) factor *= sgn;
        for (usize j = 0u; j < q_cols; ++j) {
            const usize idx = k + j * k_rows;
            dst[idx] = factor * src[idx];
        }
    }
    return Error::ok();
}

Error scale_filter_sections(MatRef<c64> ctf_num, ArrayRef<c64> sv, MutMatRef<c64> out) noexcept {
    const usize k_rows = ctf_num.rows();
    const usize q_cols = ctf_num.cols();
    if (out.rows() != k_rows || out.cols() != q_cols) {
        return ErrorCode::InvalidArgument;
    }
    const usize nsv = sv.size();
    const bool scalar_g = (nsv == 1u);
    const bool vector_g = (nsv == k_rows + 1u);
    if (!scalar_g && !vector_g) {
        return ErrorCode::InvalidArgument;
    }
    const c64 overall = scalar_g ? sv[0] : sv[k_rows];
    const f64 mag = keel::abs(overall);
    const f64 root = (k_rows == 0u) ? 0.0 : keel::pow(mag, 1.0 / as<f64>(k_rows));
    c64 sgn(0.0, 0.0);
    if (overall.imag() == 0.0) {
        const f64 r = overall.real();
        sgn = (r > 0.0) ? c64(1.0, 0.0) : ((r < 0.0) ? c64(-1.0, 0.0) : c64(0.0, 0.0));
    } else if (mag > 0.0) {
        sgn = overall / mag;
    }
    const c64* src = ctf_num.data();
    c64* dst = out.data();
    for (usize k = 0u; k < k_rows; ++k) {
        c64 factor = vector_g ? (root * sv[k]) : c64(root, 0.0);
        if (k + 1u == k_rows) factor *= sgn;
        for (usize j = 0u; j < q_cols; ++j) {
            const usize idx = k + j * k_rows;
            dst[idx] = factor * src[idx];
        }
    }
    return Error::ok();
}

} // namespace stem::signal
