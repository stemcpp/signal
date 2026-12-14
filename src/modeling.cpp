#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"
#include "stem/poly.h"

using namespace keel;

namespace stem::signal {

namespace {

inline f64 conj_val(f64 v) noexcept { return v; }
inline c64 conj_val(c64 v) noexcept { return keel::conj(v); }
inline f64 norm_sq(f64 v) noexcept { return v * v; }
inline f64 norm_sq(c64 v) noexcept { return v.real() * v.real() + v.imag() * v.imag(); }
inline f64 real_part(f64 v) noexcept { return v; }
inline f64 real_part(c64 v) noexcept { return v.real(); }
inline bool is_finite_scalar(f64 v) noexcept { return keel::is_finite(v); }
inline bool is_finite_scalar(c64 v) noexcept { return keel::is_finite(v.real()) && keel::is_finite(v.imag()); }
inline bool is_zero_scalar(f64 v) noexcept { return v == 0.0; }
inline bool is_zero_scalar(c64 v) noexcept { return v.real() == 0.0 && v.imag() == 0.0; }

Array<f64> biased_autocorr(ArrayRef<f64> x, i32 max_lag, Allocator* alloc) {
    const usize n = x.size();
    Array<f64> r(as<usize>(max_lag + 1), 0.0, alloc);
    if (n == 0) return r;
    const f64 inv_n = 1.0 / as<f64>(n);
    for (i32 k = 0; k <= max_lag; ++k) {
        const usize uk = as<usize>(k);
        f64 s = 0.0;
        for (usize i = 0; i + uk < n; ++i) s += x[i] * x[i + uk];
        r[uk] = s * inv_n;
    }
    return r;
}

template <typename T, typename ResT>
void levinson_core_tpl(ArrayRef<T> r, i32 p, ResT& res, Allocator* alloc) {
    res.a = Array<T>(as<usize>(p + 1), T{}, alloc);
    res.k = Array<T>(as<usize>(p), T{}, alloc);
    res.a[0] = T{1.0};
    if (p == 0) {
        res.e = r.empty() ? 0.0 : real_part(r[0]);
        return;
    }
    f64 e = real_part(r[0]);
    if (!keel::is_finite(e) || e <= 0.0) {
        res.e = 0.0;
        return;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> a_prev(as<usize>(p + 1), T{}, scratch.allocator());
    Array<T> a_new(as<usize>(p + 1), T{}, scratch.allocator());
    a_prev[0] = T{1.0};

    for (i32 i = 1; i <= p; ++i) {
        T num = r[as<usize>(i)];
        for (i32 j = 1; j < i; ++j) {
            num += a_prev[as<usize>(j)] * r[as<usize>(i - j)];
        }
        const T ki = (e != 0.0) ? (-num / e) : T{};
        res.k[as<usize>(i - 1)] = ki;

        a_new[0] = T{1.0};
        for (i32 j = 1; j < i; ++j) {
            a_new[as<usize>(j)] = a_prev[as<usize>(j)] + ki * conj_val(a_prev[as<usize>(i - j)]);
        }
        a_new[as<usize>(i)] = ki;
        for (i32 j = 0; j <= i; ++j) a_prev[as<usize>(j)] = a_new[as<usize>(j)];
        e *= (1.0 - norm_sq(ki));
    }
    for (i32 j = 0; j <= p; ++j) res.a[as<usize>(j)] = a_prev[as<usize>(j)];
    res.e = e;
}

Array<f64> solve_linear_system(Array<f64>& a, Array<f64>& b, i32 p, Allocator* alloc) {
    const usize up = as<usize>(p);
    for (i32 k = 0; k < p; ++k) {
        const usize uk = as<usize>(k);
        i32 piv = k;
        f64 piv_val = keel::abs(a[uk * up + uk]);
        for (i32 i = k + 1; i < p; ++i) {
            const f64 v = keel::abs(a[as<usize>(i) * up + uk]);
            if (v > piv_val) {
                piv_val = v;
                piv = i;
            }
        }
        if (piv_val < 1e-300) continue;
        if (piv != k) {
            const usize upiv = as<usize>(piv);
            for (i32 j = k; j < p; ++j) {
                keel::swap(a[uk * up + as<usize>(j)], a[upiv * up + as<usize>(j)]);
            }
            keel::swap(b[uk], b[upiv]);
        }
        const f64 diag = a[uk * up + uk];
        for (i32 i = k + 1; i < p; ++i) {
            const usize ui = as<usize>(i);
            const f64 f = a[ui * up + uk] / diag;
            for (i32 j = k; j < p; ++j) {
                a[ui * up + as<usize>(j)] -= f * a[uk * up + as<usize>(j)];
            }
            b[ui] -= f * b[uk];
        }
    }
    Array<f64> x(up, 0.0, alloc);
    for (i32 i = p - 1; i >= 0; --i) {
        const usize ui = as<usize>(i);
        f64 s = b[ui];
        for (i32 j = i + 1; j < p; ++j) {
            s -= a[ui * up + as<usize>(j)] * x[as<usize>(j)];
        }
        const f64 diag = a[ui * up + ui];
        x[ui] = (keel::abs(diag) > 1e-300) ? (s / diag) : 0.0;
    }
    return x;
}

template <typename T>
Array<T> cov_matrix_forward_tpl(ArrayRef<T> x, i32 p, Allocator* alloc) {
    const i32 n = as<i32>(x.size());
    const usize dim = as<usize>(p + 1);
    Array<T> r(dim * dim, T{}, alloc);
    for (i32 t = p; t < n; ++t) {
        for (i32 i = 0; i <= p; ++i) {
            const T xi = conj_val(x[as<usize>(t - i)]);
            for (i32 j = 0; j <= p; ++j) {
                r[as<usize>(i) * dim + as<usize>(j)] += xi * x[as<usize>(t - j)];
            }
        }
    }
    return r;
}

template <typename T>
Array<T> cov_matrix_forward_backward_tpl(ArrayRef<T> x, i32 p, Allocator* alloc) {
    const i32 n = as<i32>(x.size());
    const usize dim = as<usize>(p + 1);
    Array<T> r = cov_matrix_forward_tpl(x, p, alloc);
    for (i32 t = 0; t + p < n; ++t) {
        for (i32 i = 0; i <= p; ++i) {
            const T xi = x[as<usize>(t + i)];
            for (i32 j = 0; j <= p; ++j) {
                r[as<usize>(i) * dim + as<usize>(j)] += xi * conj_val(x[as<usize>(t + j)]);
            }
        }
    }
    return r;
}

Array<c64> solve_linear_system_c64(Array<c64>& a, Array<c64>& b, i32 p, Allocator* alloc) {
    const usize up = as<usize>(p);
    for (i32 k = 0; k < p; ++k) {
        const usize uk = as<usize>(k);
        i32 piv = k;
        f64 piv_val = keel::abs(a[uk * up + uk]);
        for (i32 i = k + 1; i < p; ++i) {
            const f64 v = keel::abs(a[as<usize>(i) * up + uk]);
            if (v > piv_val) {
                piv_val = v;
                piv = i;
            }
        }
        if (piv_val < 1e-300) continue;
        if (piv != k) {
            const usize upiv = as<usize>(piv);
            for (i32 j = k; j < p; ++j) {
                keel::swap(a[uk * up + as<usize>(j)], a[upiv * up + as<usize>(j)]);
            }
            keel::swap(b[uk], b[upiv]);
        }
        const c64 diag = a[uk * up + uk];
        for (i32 i = k + 1; i < p; ++i) {
            const usize ui = as<usize>(i);
            const c64 f = a[ui * up + uk] / diag;
            for (i32 j = k; j < p; ++j) {
                a[ui * up + as<usize>(j)] -= f * a[uk * up + as<usize>(j)];
            }
            b[ui] -= f * b[uk];
        }
    }
    Array<c64> x(up, c64(0.0, 0.0), alloc);
    for (i32 i = p - 1; i >= 0; --i) {
        const usize ui = as<usize>(i);
        c64 s = b[ui];
        for (i32 j = i + 1; j < p; ++j) {
            s -= a[ui * up + as<usize>(j)] * x[as<usize>(j)];
        }
        const c64 diag = a[ui * up + ui];
        x[ui] = (keel::abs(diag) > 1e-300) ? (s / diag) : c64(0.0, 0.0);
    }
    return x;
}

template <typename T, typename ResT>
ResT solve_ar_cov_tpl(ArrayRef<T> r, i32 p, Allocator* alloc) {
    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize up = as<usize>(p);
    const usize dim = up + 1;
    Array<T> a_mat(up * up, T{}, scratch.allocator());
    Array<T> b_vec(up, T{}, scratch.allocator());
    for (i32 i = 0; i < p; ++i) {
        const usize ui = as<usize>(i);
        for (i32 j = 0; j < p; ++j) {
            a_mat[ui * up + as<usize>(j)] = r[(ui + 1) * dim + (as<usize>(j) + 1)];
        }
        b_vec[ui] = -r[(ui + 1) * dim + 0];
    }
    const Array<T> a_tail = [&]() {
        if constexpr (keel::IsSame<T, c64>) {
            return solve_linear_system_c64(a_mat, b_vec, p, scratch.allocator());
        } else {
            return solve_linear_system(a_mat, b_vec, p, scratch.allocator());
        }
    }();
    ResT out{Array<T>(dim, T{}, alloc), 0.0};
    out.a[0] = T{1.0};
    for (i32 k = 0; k < p; ++k) out.a[as<usize>(k + 1)] = a_tail[as<usize>(k)];
    T e = r[0];
    for (i32 k = 1; k <= p; ++k) e += out.a[as<usize>(k)] * r[as<usize>(k)];
    out.e = real_part(e);
    return out;
}

Result<TfResult> invfreq_lsq(ArrayRef<c64> h, ArrayRef<c64> x, i32 nb, i32 na, bool descending,
                             ArrayRef<f64> wt, i32 iter, f64 tol, Allocator* alloc) {
    if (nb < 0 || na < 0 || h.size() != x.size() || (!wt.empty() && wt.size() != h.size())) {
        return ErrorCode::InvalidArgument;
    }
    const i32 k_cnt = as<i32>(h.size());
    const i32 nv = nb + 1 + na;
    if (k_cnt * 2 < nv) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    const usize unv = as<usize>(nv);
    const usize rows = as<usize>(2 * k_cnt);
    Array<f64> ar(rows * unv, 0.0, salloc);
    Array<f64> rhs(rows, 0.0, salloc);

    const i32 m_deg = keel::max(nb, na);
    Array<c64> xpow(as<usize>(m_deg + 1), c64(0.0, 0.0), salloc);
    Array<c64> row(unv, c64(0.0, 0.0), salloc);

    for (i32 k = 0; k < k_cnt; ++k) {
        const usize uk = as<usize>(k);
        const f64 w_sqrt = wt.empty() ? 1.0 : keel::sqrt(keel::max(0.0, wt[uk]));
        xpow[0] = c64(1.0, 0.0);
        for (i32 i = 1; i <= m_deg; ++i) {
            xpow[as<usize>(i)] = xpow[as<usize>(i - 1)] * x[uk];
        }
        c64 rhs_c = -h[uk];
        if (descending) {
            for (i32 i = 0; i <= nb; ++i) row[as<usize>(i)] = -xpow[as<usize>(nb - i)];
            for (i32 j = 1; j <= na; ++j) row[as<usize>(nb + j)] = h[uk] * xpow[as<usize>(na - j)];
            rhs_c = -h[uk] * xpow[as<usize>(na)];
        } else {
            for (i32 i = 0; i <= nb; ++i) row[as<usize>(i)] = -xpow[as<usize>(i)];
            for (i32 j = 1; j <= na; ++j) row[as<usize>(nb + j)] = h[uk] * xpow[as<usize>(j)];
        }

        for (i32 c = 0; c < nv; ++c) {
            ar[(2 * uk) * unv + as<usize>(c)] = w_sqrt * row[as<usize>(c)].real();
            ar[(2 * uk + 1) * unv + as<usize>(c)] = w_sqrt * row[as<usize>(c)].imag();
        }
        rhs[2 * uk] = w_sqrt * rhs_c.real();
        rhs[2 * uk + 1] = w_sqrt * rhs_c.imag();
    }

    Array<f64> ata(unv * unv, 0.0, salloc);
    Array<f64> atb(unv, 0.0, salloc);
    for (i32 i = 0; i < nv; ++i) {
        const usize ui = as<usize>(i);
        for (i32 j = 0; j < nv; ++j) {
            const usize uj = as<usize>(j);
            f64 s = 0.0;
            for (usize r = 0; r < rows; ++r) s += ar[r * unv + ui] * ar[r * unv + uj];
            ata[ui * unv + uj] = s;
        }
        f64 s = 0.0;
        for (usize r = 0; r < rows; ++r) s += ar[r * unv + ui] * rhs[r];
        atb[ui] = s;
    }

    Array<f64> theta = solve_linear_system(ata, atb, nv, salloc);

    if (iter > 0) {
        const f64 tol_eff = (tol > 0.0) ? tol : 0.01;
        Array<f64> jmat(rows * unv, 0.0, salloc);
        Array<f64> err_v(rows, 0.0, salloc);
        for (i32 it = 0; it < iter; ++it) {
            for (i32 k = 0; k < k_cnt; ++k) {
                const usize uk = as<usize>(k);
                const f64 w_sqrt = wt.empty() ? 1.0 : keel::sqrt(keel::max(0.0, wt[uk]));
                xpow[0] = c64(1.0, 0.0);
                for (i32 i = 1; i <= m_deg; ++i) {
                    xpow[as<usize>(i)] = xpow[as<usize>(i - 1)] * x[uk];
                }
                c64 bv(0.0, 0.0);
                c64 av = descending ? xpow[as<usize>(na)] : c64(1.0, 0.0);
                for (i32 i = 0; i <= nb; ++i) {
                    const usize p_idx = as<usize>(descending ? (nb - i) : i);
                    bv += theta[as<usize>(i)] * xpow[p_idx];
                }
                for (i32 j = 1; j <= na; ++j) {
                    const usize p_idx = as<usize>(descending ? (na - j) : j);
                    av += theta[as<usize>(nb + j)] * xpow[p_idx];
                }
                if (keel::abs(av) < 1e-15) av = c64(1e-15, 0.0);
                const c64 h_hat = bv / av;
                const c64 res = h[uk] - h_hat;
                const c64 b_over_a2 = h_hat / av;
                for (i32 i = 0; i <= nb; ++i) {
                    const usize p_idx = as<usize>(descending ? (nb - i) : i);
                    row[as<usize>(i)] = xpow[p_idx] / av;
                }
                for (i32 j = 1; j <= na; ++j) {
                    const usize p_idx = as<usize>(descending ? (na - j) : j);
                    row[as<usize>(nb + j)] = -b_over_a2 * xpow[p_idx];
                }
                for (i32 c = 0; c < nv; ++c) {
                    jmat[(2 * uk) * unv + as<usize>(c)] = w_sqrt * row[as<usize>(c)].real();
                    jmat[(2 * uk + 1) * unv + as<usize>(c)] = w_sqrt * row[as<usize>(c)].imag();
                }
                err_v[2 * uk] = w_sqrt * res.real();
                err_v[2 * uk + 1] = w_sqrt * res.imag();
            }
            for (i32 i = 0; i < nv; ++i) {
                const usize ui = as<usize>(i);
                for (i32 j = 0; j < nv; ++j) {
                    const usize uj = as<usize>(j);
                    f64 s = 0.0;
                    for (usize r = 0; r < rows; ++r) s += jmat[r * unv + ui] * jmat[r * unv + uj];
                    ata[ui * unv + uj] = s;
                }
                f64 s = 0.0;
                for (usize r = 0; r < rows; ++r) s += jmat[r * unv + ui] * err_v[r];
                atb[ui] = s;
            }
            const Array<f64> step = solve_linear_system(ata, atb, nv, salloc);
            f64 norm_step = 0.0;
            f64 norm_theta = 0.0;
            for (i32 i = 0; i < nv; ++i) {
                theta[as<usize>(i)] += step[as<usize>(i)];
                norm_step += step[as<usize>(i)] * step[as<usize>(i)];
                norm_theta += theta[as<usize>(i)] * theta[as<usize>(i)];
            }
            if (keel::sqrt(norm_step) <= tol_eff * keel::max(1.0, keel::sqrt(norm_theta))) {
                break;
            }
        }
    }

    TfResult out{Array<f64>(as<usize>(nb + 1), 0.0, alloc),
                 Array<f64>(as<usize>(na + 1), 0.0, alloc)};
    for (i32 i = 0; i <= nb; ++i) out.b[as<usize>(i)] = theta[as<usize>(i)];
    out.a[0] = 1.0;
    for (i32 j = 1; j <= na; ++j) out.a[as<usize>(j)] = theta[as<usize>(nb + j)];
    return out;
}

Result<TfComplexResult> invfreq_lsq_complex(ArrayRef<c64> h, ArrayRef<c64> x, i32 nb, i32 na,
                                            bool descending, ArrayRef<f64> wt, i32 iter, f64 tol,
                                            Allocator* alloc) {
    if (nb < 0 || na < 0 || h.size() != x.size() || (!wt.empty() && wt.size() != h.size())) {
        return ErrorCode::InvalidArgument;
    }
    const i32 k_cnt = as<i32>(h.size());
    const i32 nv = nb + 1 + na;
    if (k_cnt < nv) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    const usize unv = as<usize>(nv);
    const usize uk_cnt = as<usize>(k_cnt);
    Array<c64> ac(uk_cnt * unv, c64(0.0, 0.0), salloc);
    Array<c64> rhs(uk_cnt, c64(0.0, 0.0), salloc);

    const i32 m_deg = keel::max(nb, na);
    Array<c64> xpow(as<usize>(m_deg + 1), c64(0.0, 0.0), salloc);

    for (i32 k = 0; k < k_cnt; ++k) {
        const usize uk = as<usize>(k);
        const f64 w_sqrt = wt.empty() ? 1.0 : keel::sqrt(keel::max(0.0, wt[uk]));
        xpow[0] = c64(1.0, 0.0);
        for (i32 i = 1; i <= m_deg; ++i) {
            xpow[as<usize>(i)] = xpow[as<usize>(i - 1)] * x[uk];
        }
        c64 rhs_c = -h[uk];
        if (descending) {
            for (i32 i = 0; i <= nb; ++i) ac[uk * unv + as<usize>(i)] = -w_sqrt * xpow[as<usize>(nb - i)];
            for (i32 j = 1; j <= na; ++j) ac[uk * unv + as<usize>(nb + j)] = w_sqrt * h[uk] * xpow[as<usize>(na - j)];
            rhs_c = -h[uk] * xpow[as<usize>(na)];
        } else {
            for (i32 i = 0; i <= nb; ++i) ac[uk * unv + as<usize>(i)] = -w_sqrt * xpow[as<usize>(i)];
            for (i32 j = 1; j <= na; ++j) ac[uk * unv + as<usize>(nb + j)] = w_sqrt * h[uk] * xpow[as<usize>(j)];
        }
        rhs[uk] = w_sqrt * rhs_c;
    }

    Array<c64> aha(unv * unv, c64(0.0, 0.0), salloc);
    Array<c64> ahb(unv, c64(0.0, 0.0), salloc);
    for (i32 i = 0; i < nv; ++i) {
        const usize ui = as<usize>(i);
        for (i32 j = 0; j < nv; ++j) {
            const usize uj = as<usize>(j);
            c64 s(0.0, 0.0);
            for (usize r = 0; r < uk_cnt; ++r) s += keel::conj(ac[r * unv + ui]) * ac[r * unv + uj];
            aha[ui * unv + uj] = s;
        }
        c64 s(0.0, 0.0);
        for (usize r = 0; r < uk_cnt; ++r) s += keel::conj(ac[r * unv + ui]) * rhs[r];
        ahb[ui] = s;
    }

    Array<c64> theta = solve_linear_system_c64(aha, ahb, nv, salloc);

    if (iter > 0) {
        const f64 tol_eff = (tol > 0.0) ? tol : 0.01;
        Array<c64> jmat(uk_cnt * unv, c64(0.0, 0.0), salloc);
        Array<c64> err_v(uk_cnt, c64(0.0, 0.0), salloc);
        for (i32 it = 0; it < iter; ++it) {
            for (i32 k = 0; k < k_cnt; ++k) {
                const usize uk = as<usize>(k);
                const f64 w_sqrt = wt.empty() ? 1.0 : keel::sqrt(keel::max(0.0, wt[uk]));
                xpow[0] = c64(1.0, 0.0);
                for (i32 i = 1; i <= m_deg; ++i) {
                    xpow[as<usize>(i)] = xpow[as<usize>(i - 1)] * x[uk];
                }
                c64 bv(0.0, 0.0);
                c64 av = descending ? xpow[as<usize>(na)] : c64(1.0, 0.0);
                for (i32 i = 0; i <= nb; ++i) {
                    const usize p_idx = as<usize>(descending ? (nb - i) : i);
                    bv += theta[as<usize>(i)] * xpow[p_idx];
                }
                for (i32 j = 1; j <= na; ++j) {
                    const usize p_idx = as<usize>(descending ? (na - j) : j);
                    av += theta[as<usize>(nb + j)] * xpow[p_idx];
                }
                if (keel::abs(av) < 1e-15) av = c64(1e-15, 0.0);
                const c64 h_hat = bv / av;
                const c64 res = h[uk] - h_hat;
                const c64 b_over_a2 = h_hat / av;
                for (i32 i = 0; i <= nb; ++i) {
                    const usize p_idx = as<usize>(descending ? (nb - i) : i);
                    jmat[uk * unv + as<usize>(i)] = w_sqrt * (xpow[p_idx] / av);
                }
                for (i32 j = 1; j <= na; ++j) {
                    const usize p_idx = as<usize>(descending ? (na - j) : j);
                    jmat[uk * unv + as<usize>(nb + j)] = -w_sqrt * (b_over_a2 * xpow[p_idx]);
                }
                err_v[uk] = w_sqrt * res;
            }
            for (i32 i = 0; i < nv; ++i) {
                const usize ui = as<usize>(i);
                for (i32 j = 0; j < nv; ++j) {
                    const usize uj = as<usize>(j);
                    c64 s(0.0, 0.0);
                    for (usize r = 0; r < uk_cnt; ++r) s += keel::conj(jmat[r * unv + ui]) * jmat[r * unv + uj];
                    aha[ui * unv + uj] = s;
                }
                c64 s(0.0, 0.0);
                for (usize r = 0; r < uk_cnt; ++r) s += keel::conj(jmat[r * unv + ui]) * err_v[r];
                ahb[ui] = s;
            }
            const Array<c64> step = solve_linear_system_c64(aha, ahb, nv, salloc);
            f64 norm_step = 0.0;
            f64 norm_theta = 0.0;
            for (i32 i = 0; i < nv; ++i) {
                theta[as<usize>(i)] += step[as<usize>(i)];
                norm_step += keel::norm(step[as<usize>(i)]);
                norm_theta += keel::norm(theta[as<usize>(i)]);
            }
            if (keel::sqrt(norm_step) <= tol_eff * keel::max(1.0, keel::sqrt(norm_theta))) {
                break;
            }
        }
    }

    TfComplexResult out{Array<c64>(as<usize>(nb + 1), c64(0.0, 0.0), alloc),
                        Array<c64>(as<usize>(na + 1), c64(0.0, 0.0), alloc)};
    for (i32 i = 0; i <= nb; ++i) out.b[as<usize>(i)] = theta[as<usize>(i)];
    out.a[0] = c64(1.0, 0.0);
    for (i32 j = 1; j <= na; ++j) out.a[as<usize>(j)] = theta[as<usize>(nb + j)];
    return out;
}

void jacobi_eig_sym(Array<f64>& a, Array<f64>& v, usize d) noexcept {
    for (usize i = 0; i < d * d; ++i) v[i] = 0.0;
    for (usize i = 0; i < d; ++i) v[i * d + i] = 1.0;
    for (i32 sweep = 0; sweep < 60; ++sweep) {
        f64 off = 0.0;
        for (usize p = 0; p < d; ++p) {
            for (usize q = p + 1; q < d; ++q) {
                off += a[p * d + q] * a[p * d + q];
            }
        }
        if (off < 1e-18) break;
        for (usize p = 0; p + 1 < d; ++p) {
            for (usize q = p + 1; q < d; ++q) {
                const f64 apq = a[p * d + q];
                if (keel::abs(apq) < 1e-300) continue;
                const f64 app = a[p * d + p];
                const f64 aqq = a[q * d + q];
                const f64 theta = (aqq - app) / (2.0 * apq);
                const f64 sgn = (theta >= 0.0) ? 1.0 : -1.0;
                const f64 t = (theta == 0.0)
                                  ? 1.0
                                  : (sgn / (keel::abs(theta) + keel::sqrt(theta * theta + 1.0)));
                const f64 c = 1.0 / keel::sqrt(t * t + 1.0);
                const f64 s = t * c;
                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;
                for (usize r = 0; r < d; ++r) {
                    if (r == p || r == q) continue;
                    const f64 arp = a[r * d + p];
                    const f64 arq = a[r * d + q];
                    a[r * d + p] = c * arp - s * arq;
                    a[p * d + r] = a[r * d + p];
                    a[r * d + q] = c * arq + s * arp;
                    a[q * d + r] = a[r * d + q];
                }
                for (usize r = 0; r < d; ++r) {
                    const f64 vrp = v[r * d + p];
                    const f64 vrq = v[r * d + q];
                    v[r * d + p] = c * vrp - s * vrq;
                    v[r * d + q] = c * vrq + s * vrp;
                }
            }
        }
    }
}

void jacobi_eig_herm(Array<c64>& a, Array<c64>& v, usize d) noexcept {
    for (usize i = 0; i < d * d; ++i) v[i] = c64(0.0, 0.0);
    for (usize i = 0; i < d; ++i) v[i * d + i] = c64(1.0, 0.0);
    for (i32 sweep = 0; sweep < 80; ++sweep) {
        f64 off = 0.0;
        for (usize p = 0; p < d; ++p) {
            for (usize q = p + 1; q < d; ++q) {
                off += keel::norm(a[p * d + q]);
            }
        }
        if (off < 1e-24) break;
        for (usize p = 0; p + 1 < d; ++p) {
            for (usize q = p + 1; q < d; ++q) {
                const c64 apq = a[p * d + q];
                const f64 mag = keel::abs(apq);
                if (mag < 1e-300) continue;
                const c64 e = apq / mag;
                const c64 e_conj = keel::conj(e);
                const f64 app = a[p * d + p].real();
                const f64 aqq = a[q * d + q].real();
                const f64 theta = (aqq - app) / (2.0 * mag);
                const f64 sgn = (theta >= 0.0) ? 1.0 : -1.0;
                const f64 t = (theta == 0.0)
                                  ? 1.0
                                  : (sgn / (keel::abs(theta) + keel::sqrt(theta * theta + 1.0)));
                const f64 c = 1.0 / keel::sqrt(t * t + 1.0);
                const f64 s = t * c;
                a[p * d + p] = c64(app - t * mag, 0.0);
                a[q * d + q] = c64(aqq + t * mag, 0.0);
                a[p * d + q] = c64(0.0, 0.0);
                a[q * d + p] = c64(0.0, 0.0);
                for (usize r = 0; r < d; ++r) {
                    if (r == p || r == q) continue;
                    const c64 arp = a[r * d + p];
                    const c64 arq = a[r * d + q];
                    const c64 np = c * arp - (s * e_conj) * arq;
                    const c64 nq = (s * e) * arp + c * arq;
                    a[r * d + p] = np;
                    a[p * d + r] = keel::conj(np);
                    a[r * d + q] = nq;
                    a[q * d + r] = keel::conj(nq);
                }
                for (usize r = 0; r < d; ++r) {
                    const c64 vrp = v[r * d + p];
                    const c64 vrq = v[r * d + q];
                    v[r * d + p] = c * vrp - (s * e_conj) * vrq;
                    v[r * d + q] = (s * e) * vrp + c * vrq;
                }
            }
        }
    }
}

template <typename VecT>
Error eval_pseudospectrum_grid(usize um, const VecT& v_mat, ArrayRef<f64> lam, i32 p, i32 nfft,
                               f64 fs, bool eig_weight, StftRange range, MutArrayRef<f64> p_out,
                               MutArrayRef<f64> f_out, Allocator* alloc) {
    if (um <= as<usize>(p)) {
        return ErrorCode::InvalidArgument;
    }
    const usize un = as<usize>(nfft);
    const usize nf = (range == StftRange::OneSided) ? (un / 2u + 1u) : un;
    if (p_out.size() < nf || (!f_out.empty() && f_out.size() < nf)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> ord(um, usize{0}, scratch.allocator());
    for (usize i = 0; i < um; ++i) ord[i] = i;
    keel::sort(ord, [&lam](usize a, usize b) noexcept { return lam[a] < lam[b]; });
    const usize n_noise = um - as<usize>(p);

    Array<f64> p_two(un, 0.0, scratch.allocator());
    const f64 inv_nfft = 1.0 / as<f64>(un);
    for (usize k = 0; k < un; ++k) {
        const f64 w = kTau * as<f64>(k) * inv_nfft;
        f64 sum = 0.0;
        for (usize t = 0; t < n_noise; ++t) {
            const usize col = ord[t];
            c64 dot(0.0, 0.0);
            for (usize idx = 0; idx < um; ++idx) {
                const auto vv = v_mat[idx * um + col];
                dot += vv * keel::polar(1.0, -w * as<f64>(idx));
            }
            f64 proj = keel::norm(dot);
            if (eig_weight) {
                proj /= (lam[col] > 1e-300) ? lam[col] : 1e-300;
            }
            sum += proj;
        }
        p_two[k] = (sum > 0.0) ? (1.0 / sum) : Limits<f64>::infinity();
    }

    if (range == StftRange::Centered) {
        const usize neg_cnt = ((un % 2u) == 0u) ? (un / 2u - 1u) : (un / 2u);
        const usize c_shift = un - neg_cnt;
        for (usize r = 0; r < un; ++r) {
            p_out[r] = p_two[(r + c_shift) % un];
            if (!f_out.empty()) {
                f_out[r] = fs * as<f64>(as<i64>(r) - as<i64>(neg_cnt)) * inv_nfft;
            }
        }
    } else {
        for (usize k = 0; k < nf; ++k) {
            p_out[k] = p_two[k];
            if (!f_out.empty()) {
                f_out[k] = fs * as<f64>(k) * inv_nfft;
            }
        }
    }
    return Error::ok();
}

Error pseudospectrum_corr_real(MatRef<f64> r_in, i32 p, i32 nfft, f64 fs, bool eig_weight,
                               StftRange range, MutArrayRef<f64> p_out, MutArrayRef<f64> f_out,
                               Allocator* alloc) {
    const usize um = r_in.rows();
    if (um == 0 || r_in.cols() != um || p < 1 || um <= as<usize>(p) || nfft < 2 ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r_mat(um * um, 0.0, scratch.allocator());
    const f64* rd = r_in.data();
    for (usize i = 0; i < um; ++i) {
        for (usize j = 0; j < um; ++j) {
            r_mat[i * um + j] = 0.5 * (rd[j * um + i] + rd[i * um + j]);
        }
    }
    Array<f64> v_mat(um * um, 0.0, scratch.allocator());
    jacobi_eig_sym(r_mat, v_mat, um);
    Array<f64> lam(um, 0.0, scratch.allocator());
    for (usize i = 0; i < um; ++i) lam[i] = r_mat[i * um + i];
    return eval_pseudospectrum_grid(um, v_mat, lam.as_ref(), p, nfft, fs, eig_weight, range,
                                    p_out, f_out, scratch.allocator());
}

Error pseudospectrum_corr_cplx(MatRef<c64> r_in, i32 p, i32 nfft, f64 fs, bool eig_weight,
                               StftRange range, MutArrayRef<f64> p_out, MutArrayRef<f64> f_out,
                               Allocator* alloc) {
    const usize um = r_in.rows();
    if (um == 0 || r_in.cols() != um || p < 1 || um <= as<usize>(p) || nfft < 2 ||
        !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> r_mat(um * um, c64(0.0, 0.0), scratch.allocator());
    const c64* rd = r_in.data();
    for (usize i = 0; i < um; ++i) {
        for (usize j = 0; j < um; ++j) {
            r_mat[i * um + j] = 0.5 * (rd[j * um + i] + keel::conj(rd[i * um + j]));
        }
    }
    Array<c64> v_mat(um * um, c64(0.0, 0.0), scratch.allocator());
    jacobi_eig_herm(r_mat, v_mat, um);
    Array<f64> lam(um, 0.0, scratch.allocator());
    for (usize i = 0; i < um; ++i) lam[i] = r_mat[i * um + i].real();
    return eval_pseudospectrum_grid(um, v_mat, lam.as_ref(), p, nfft, fs, eig_weight, range,
                                    p_out, f_out, scratch.allocator());
}

Error pseudospectrum_impl(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, bool eig_weight,
                          StftRange range, MutArrayRef<f64> p_out, MutArrayRef<f64> f_out,
                          Allocator* alloc) {
    if (x.empty() || p < 1 || !keel::is_finite(fs) || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (nfft < 2) nfft = 256;
    const i32 m = 2 * p;
    const usize um = as<usize>(m);
    if (x.size() < um) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = x.size() - um + 1u;
    const f64 inv_rows = 1.0 / as<f64>(rows);
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r_mat(um * um, 0.0, scratch.allocator());
    for (usize i = 0; i < um; ++i) {
        for (usize j = i; j < um; ++j) {
            f64 s = 0.0;
            for (usize r = 0; r < rows; ++r) {
                s += x[um - 1u + r - i] * x[um - 1u + r - j];
            }
            const f64 v = s * inv_rows;
            r_mat[i * um + j] = v;
            r_mat[j * um + i] = v;
        }
    }
    Array<f64> v_mat(um * um, 0.0, scratch.allocator());
    jacobi_eig_sym(r_mat, v_mat, um);
    Array<f64> lam(um, 0.0, scratch.allocator());
    for (usize i = 0; i < um; ++i) lam[i] = r_mat[i * um + i];
    return eval_pseudospectrum_grid(um, v_mat, lam.as_ref(), p, nfft, fs, eig_weight, range,
                                    p_out, f_out, scratch.allocator());
}

template <typename T, typename ResT>
Result<ResT> levinson_tpl(ArrayRef<T> r, i32 order, Allocator* alloc) {
    i32 n = order;
    if (n < 0) n = as<i32>(r.size()) - 1;
    if (n < 0) n = 0;
    ResT out{Array<T>(alloc), 0.0, Array<T>(alloc)};
    if (as<usize>(n + 1) <= r.size()) {
        levinson_core_tpl<T, ResT>(r, n, out, alloc);
    } else {
        ArenaTemp scratch = keel::get_scratch(alloc);
        Array<T> rpad(as<usize>(n + 1), T{}, scratch.allocator());
        for (usize i = 0; i < r.size(); ++i) rpad[i] = r[i];
        levinson_core_tpl<T, ResT>(rpad.as_ref(), n, out, alloc);
    }
    return out;
}

template <typename T>
Error rc2ac_tpl(ArrayRef<T> k, f64 r0, MutArrayRef<T> r_out, Allocator* alloc) {
    const usize p = k.size();
    if (r_out.size() < p + 1) {
        return ErrorCode::InvalidArgument;
    }
    r_out[0] = T{r0};
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> a(p + 1, T{}, scratch.allocator());
    Array<T> a_new(p + 1, T{}, scratch.allocator());
    a[0] = T{1.0};
    f64 e = r0;
    for (usize i = 1; i <= p; ++i) {
        const T ki = k[i - 1];
        T s{};
        for (usize j = 1; j < i; ++j) s += a[j] * r_out[i - j];
        r_out[i] = -ki * e - s;
        a_new[0] = T{1.0};
        for (usize j = 1; j < i; ++j) {
            a_new[j] = a[j] + ki * conj_val(a[i - j]);
        }
        a_new[i] = ki;
        for (usize j = 0; j <= i; ++j) a[j] = a_new[j];
        e *= (1.0 - norm_sq(ki));
    }
    return Error::ok();
}

template <typename T, typename ResT>
Result<ResT> rlevinson_tpl(ArrayRef<T> a, f64 efinal, Allocator* alloc) {
    if (a.empty() || !is_finite_scalar(a[0]) || is_zero_scalar(a[0])) {
        return ErrorCode::InvalidArgument;
    }
    const i32 p = as<i32>(a.size()) - 1;
    const usize dim = as<usize>(p + 1);
    ResT out{Array<T>(dim, T{}, alloc), Array<T>(as<usize>(p), T{}, alloc),
             Array<T>(dim * dim, T{}, alloc), Array<f64>(as<usize>(p), 0.0, alloc)};
    out.u[0] = T{1.0};
    if (p == 0) {
        out.r[0] = T{efinal};
        return out;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> cur(a.size(), T{}, scratch.allocator());
    const T inv_a0 = T{1.0} / a[0];
    for (usize i = 0; i < a.size(); ++i) cur[i] = a[i] * inv_a0;
    f64 e = efinal;
    for (i32 i = p; i >= 1; --i) {
        const usize ui = as<usize>(i);
        for (i32 j = 0; j <= i; ++j) {
            out.u[ui * dim + as<usize>(j)] = conj_val(cur[as<usize>(i - j)]);
        }
        const T ki = cur[ui];
        out.k[ui - 1] = ki;
        out.e[ui - 1] = e;
        const f64 denom = 1.0 - norm_sq(ki);
        if (keel::abs(denom) < 1e-300) break;
        Array<T> prev(as<usize>(i + 1), T{}, scratch.allocator());
        prev[0] = T{1.0};
        for (i32 j = 1; j < i; ++j) {
            prev[as<usize>(j)] = (cur[as<usize>(j)] - ki * conj_val(cur[as<usize>(i - j)])) / denom;
        }
        cur = keel::move(prev);
        e /= denom;
    }

    KEEL_TRY(rc2ac_tpl<T>(out.k.as_ref(), e, out.r.as_mut_ref(), scratch.allocator()));
    return out;
}

template <typename T, typename ResT>
Result<ResT> arburg_tpl(ArrayRef<T> x, i32 order, Allocator* alloc) {
    if (order < 0 || (order > 0 && as<usize>(order) >= x.size())) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> ef(x, scratch.allocator());
    Array<T> eb(x, scratch.allocator());
    ResT out{
        Array<T>(as<usize>(order + 1), T{}, alloc),
        0.0,
        Array<T>(as<usize>(order), T{}, alloc),
    };
    out.a[0] = T{1.0};

    f64 e = 0.0;
    for (usize i = 0; i < n; ++i) e += norm_sq(x[i]);
    e = (n > 0) ? (e / as<f64>(n)) : 0.0;

    Array<T> a_new(as<usize>(order + 1), T{}, scratch.allocator());
    for (i32 i = 0; i < order; ++i) {
        T num{};
        f64 den = 0.0;
        for (usize t = as<usize>(i + 1); t < n; ++t) {
            num += conj_val(eb[t - 1]) * ef[t];
            den += norm_sq(ef[t]) + norm_sq(eb[t - 1]);
        }
        const T ki = (den > 0.0) ? (-2.0 * num / den) : T{};
        out.k[as<usize>(i)] = ki;

        for (usize t = n; t > as<usize>(i + 1); --t) {
            const usize idx = t - 1;
            const T f = ef[idx];
            const T b = eb[idx - 1];
            ef[idx] = f + ki * b;
            eb[idx] = b + conj_val(ki) * f;
        }

        a_new[0] = T{1.0};
        for (i32 j = 1; j <= i; ++j) {
            a_new[as<usize>(j)] = out.a[as<usize>(j)] + ki * conj_val(out.a[as<usize>(i + 1 - j)]);
        }
        a_new[as<usize>(i + 1)] = ki;
        for (i32 j = 0; j <= i + 1; ++j) out.a[as<usize>(j)] = a_new[as<usize>(j)];
        e *= (1.0 - norm_sq(ki));
    }
    out.e = e;
    return out;
}

template <typename T, typename Fn>
Error ar_cols_tpl(MatRef<T> x, i32 order, MutMatRef<T> a_out, MutArrayRef<f64> e_out,
                  MutMatRef<T> k_out, Fn&& single_fn, Allocator* alloc) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize a_cols = as<usize>(order + 1);
    if (order < 0 || a_out.rows() != cols || a_out.cols() != a_cols ||
        (!e_out.empty() && e_out.size() < cols) ||
        (!k_out.empty() && (k_out.rows() != as<usize>(order) || k_out.cols() != cols))) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY_ASSIGN(const auto res,
                        single_fn(ArrayRef<T>(x.data() + c * rows, rows), order,
                                  scratch.allocator()));
        for (usize j = 0u; j < a_cols; ++j) {
            a_out.data()[j * cols + c] = res.a[j];
        }
        if (!e_out.empty()) e_out[c] = res.e;
        if (!k_out.empty()) {
            const usize uord = as<usize>(order);
            for (usize j = 0u; j < uord; ++j) {
                k_out.data()[c * uord + j] = res.k[j];
            }
        }
    }
    return Error::ok();
}

template <typename T>
Result<f64> poly2rc_tpl(ArrayRef<T> a, f64 efinal, MutArrayRef<T> k_out, Allocator* alloc) {
    if (a.empty() || !is_finite_scalar(a[0]) || is_zero_scalar(a[0])) {
        return ErrorCode::InvalidArgument;
    }
    const usize p = a.size() - 1;
    if (k_out.size() < p) {
        return ErrorCode::InvalidArgument;
    }
    if (p == 0) {
        return efinal;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> cur(a.size(), T{}, scratch.allocator());
    const T inv_a0 = T{1.0} / a[0];
    for (usize i = 0; i < a.size(); ++i) cur[i] = a[i] * inv_a0;
    for (usize i = 0; i < p; ++i) k_out[i] = T{};
    for (i32 i = as<i32>(p); i >= 1; --i) {
        const T ki = cur[as<usize>(i)];
        k_out[as<usize>(i - 1)] = ki;
        const f64 denom = 1.0 - norm_sq(ki);
        if (keel::abs(denom) < 1e-300) break;
        Array<T> prev(as<usize>(i + 1), T{}, scratch.allocator());
        prev[0] = T{1.0};
        for (i32 j = 1; j < i; ++j) {
            prev[as<usize>(j)] = (cur[as<usize>(j)] - ki * conj_val(cur[as<usize>(i - j)])) / denom;
        }
        cur = keel::move(prev);
    }
    f64 prod = 1.0;
    for (usize i = 0; i < p; ++i) prod *= (1.0 - norm_sq(k_out[i]));
    return (prod != 0.0) ? (efinal / prod) : 0.0;
}

template <typename T>
Error corrmtx_tpl(ArrayRef<T> x, i32 m, CorrmtxMethod method, MutMatRef<T> x_out,
                  MutMatRef<T> r_out) noexcept {
    if (m < 0) return ErrorCode::InvalidArgument;
    const usize n = x.size();
    const usize um = as<usize>(m);
    const usize cols = um + 1u;
    if (method == CorrmtxMethod::Covariance || method == CorrmtxMethod::Modified) {
        if (um >= n) return ErrorCode::InvalidArgument;
    } else if (n == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = corrmtx_rows(n, m, method);
    if (x_out.rows() != rows || x_out.cols() != cols) return ErrorCode::InvalidArgument;
    if (!r_out.empty() && (r_out.rows() != cols || r_out.cols() != cols)) {
        return ErrorCode::InvalidArgument;
    }

    T* x_ptr = x_out.data();
    keel::zero_n(x_ptr, rows * cols);

    if (method == CorrmtxMethod::Modified) {
        const usize k_rows = n - um;
        const f64 scale = 1.0 / keel::sqrt(as<f64>(2u * k_rows));
        for (usize j = 0u; j < cols; ++j) {
            for (usize t = 0u; t < k_rows; ++t) {
                x_ptr[j * rows + t] = x[t + um - j] * scale;
                x_ptr[j * rows + (k_rows + t)] = conj_val(x[t + j]) * scale;
            }
        }
    } else {
        usize row_off = 0u;
        f64 denom_cnt = as<f64>(n);
        if (method == CorrmtxMethod::Postwindowed) {
            row_off = um;
        } else if (method == CorrmtxMethod::Covariance) {
            row_off = um;
            denom_cnt = as<f64>(n - um);
        }
        const f64 scale = 1.0 / keel::sqrt(denom_cnt);
        const i32 n_i32 = as<i32>(n);
        for (usize j = 0u; j < cols; ++j) {
            for (usize i = 0u; i < rows; ++i) {
                const i32 idx = as<i32>(i + row_off) - as<i32>(j);
                if (idx >= 0 && idx < n_i32) {
                    x_ptr[j * rows + i] = x[as<usize>(idx)] * scale;
                }
            }
        }
    }

    if (!r_out.empty()) {
        T* r_ptr = r_out.data();
        for (usize j = 0u; j < cols; ++j) {
            for (usize i = 0u; i < cols; ++i) {
                T s{};
                for (usize r = 0u; r < rows; ++r) {
                    s += conj_val(x_ptr[i * rows + r]) * x_ptr[j * rows + r];
                }
                r_ptr[j * cols + i] = s;
            }
        }
    }
    return Error::ok();
}

} // namespace

Result<LevinsonResult> levinson(ArrayRef<f64> r, i32 order, Allocator* alloc) {
    return levinson_tpl<f64, LevinsonResult>(r, order, alloc);
}

Result<LevinsonComplexResult> levinson(ArrayRef<c64> r, i32 order, Allocator* alloc) {
    return levinson_tpl<c64, LevinsonComplexResult>(r, order, alloc);
}

Result<RlevinsonResult> rlevinson(ArrayRef<f64> a, f64 efinal, Allocator* alloc) {
    return rlevinson_tpl<f64, RlevinsonResult>(a, efinal, alloc);
}

Result<RlevinsonComplexResult> rlevinson(ArrayRef<c64> a, f64 efinal, Allocator* alloc) {
    return rlevinson_tpl<c64, RlevinsonComplexResult>(a, efinal, alloc);
}

Result<LevinsonResult> aryule(ArrayRef<f64> x, i32 order, Allocator* alloc) {
    if (order < 0 || (order > 0 && as<usize>(order) >= x.size())) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<f64> r = biased_autocorr(x, order, scratch.allocator());
    LevinsonResult out{Array<f64>(alloc), 0.0, Array<f64>(alloc)};
    levinson_core_tpl<f64, LevinsonResult>(r.as_ref(), order, out, alloc);
    return out;
}

Error aryule_cols(MatRef<f64> x, i32 order, MutMatRef<f64> a_out, MutArrayRef<f64> e_out,
                  MutMatRef<f64> k_out, Allocator* alloc) {
    return ar_cols_tpl<f64>(
        x, order, a_out, e_out, k_out,
        [](ArrayRef<f64> xv, i32 ord, Allocator* a) { return aryule(xv, ord, a); }, alloc);
}

Result<LevinsonResult> arburg(ArrayRef<f64> x, i32 order, Allocator* alloc) {
    return arburg_tpl<f64, LevinsonResult>(x, order, alloc);
}

Result<LevinsonComplexResult> arburg(ArrayRef<c64> x, i32 order, Allocator* alloc) {
    return arburg_tpl<c64, LevinsonComplexResult>(x, order, alloc);
}

Error arburg_cols(MatRef<f64> x, i32 order, MutMatRef<f64> a_out, MutArrayRef<f64> e_out,
                  MutMatRef<f64> k_out, Allocator* alloc) {
    return ar_cols_tpl<f64>(
        x, order, a_out, e_out, k_out,
        [](ArrayRef<f64> xv, i32 ord, Allocator* a) { return arburg(xv, ord, a); }, alloc);
}

Error arburg_cols(MatRef<c64> x, i32 order, MutMatRef<c64> a_out, MutArrayRef<f64> e_out,
                  MutMatRef<c64> k_out, Allocator* alloc) {
    return ar_cols_tpl<c64>(
        x, order, a_out, e_out, k_out,
        [](ArrayRef<c64> xv, i32 ord, Allocator* a) { return arburg(xv, ord, a); }, alloc);
}

Result<ArResult> arcov(ArrayRef<f64> x, i32 order, Allocator* alloc) {
    if (order < 0 || (order > 0 && as<usize>(order) >= x.size())) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r = cov_matrix_forward_tpl(x, order, scratch.allocator());
    const i32 n = as<i32>(x.size());
    const f64 norm = as<f64>(keel::max(n - order, i32{1}));
    for (usize i = 0; i < r.size(); ++i) r[i] /= norm;
    return solve_ar_cov_tpl<f64, ArResult>(r.as_ref(), order, alloc);
}

Result<ArComplexResult> arcov(ArrayRef<c64> x, i32 order, Allocator* alloc) {
    if (order < 0 || (order > 0 && as<usize>(order) >= x.size())) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> r = cov_matrix_forward_tpl(x, order, scratch.allocator());
    const i32 n = as<i32>(x.size());
    const f64 norm = as<f64>(keel::max(n - order, i32{1}));
    for (usize i = 0; i < r.size(); ++i) r[i] /= norm;
    return solve_ar_cov_tpl<c64, ArComplexResult>(r.as_ref(), order, alloc);
}

Result<ArResult> armcov(ArrayRef<f64> x, i32 order, Allocator* alloc) {
    if (order < 0 || (order > 0 && as<usize>(order) >= x.size())) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> r = cov_matrix_forward_backward_tpl(x, order, scratch.allocator());
    const i32 n = as<i32>(x.size());
    const f64 norm = as<f64>(keel::max(2 * (n - order), i32{1}));
    for (usize i = 0; i < r.size(); ++i) r[i] /= norm;
    return solve_ar_cov_tpl<f64, ArResult>(r.as_ref(), order, alloc);
}

Result<ArComplexResult> armcov(ArrayRef<c64> x, i32 order, Allocator* alloc) {
    if (order < 0 || (order > 0 && as<usize>(order) >= x.size())) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> r = cov_matrix_forward_backward_tpl(x, order, scratch.allocator());
    const i32 n = as<i32>(x.size());
    const f64 norm = as<f64>(keel::max(2 * (n - order), i32{1}));
    for (usize i = 0; i < r.size(); ++i) r[i] /= norm;
    return solve_ar_cov_tpl<c64, ArComplexResult>(r.as_ref(), order, alloc);
}

Error schurrc(ArrayRef<f64> r, MutArrayRef<f64> k_out, Allocator* alloc) {
    return schurrc(r, k_out, nullptr, alloc);
}

Error schurrc(ArrayRef<f64> r, MutArrayRef<f64> k_out, f64* e_out, Allocator* alloc) {
    const usize p = (r.size() > 1) ? (r.size() - 1) : 0;
    if (k_out.size() < p) {
        return ErrorCode::InvalidArgument;
    }
    if (p == 0) {
        if (e_out) *e_out = r.empty() ? 0.0 : r[0];
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> a_prev(p + 1, 0.0, scratch.allocator());
    Array<f64> a_new(p + 1, 0.0, scratch.allocator());
    a_prev[0] = 1.0;
    f64 e = r[0];
    for (usize i = 1; i <= p; ++i) {
        f64 num = r[i];
        for (usize j = 1; j < i; ++j) {
            num += a_prev[j] * r[i - j];
        }
        const f64 ki = (e != 0.0) ? (-num / e) : 0.0;
        k_out[i - 1] = ki;
        a_new[0] = 1.0;
        for (usize j = 1; j < i; ++j) {
            a_new[j] = a_prev[j] + ki * a_prev[i - j];
        }
        a_new[i] = ki;
        for (usize j = 0; j <= i; ++j) a_prev[j] = a_new[j];
        e *= (1.0 - ki * ki);
    }
    if (e_out) *e_out = e;
    return Error::ok();
}

Error schurrc_cols(MatRef<f64> r, MutMatRef<f64> k_out, MutArrayRef<f64> e_out, Allocator* alloc) {
    const usize rows = r.rows();
    const usize cols = r.cols();
    const usize p = (rows > 1u) ? (rows - 1u) : 0u;
    if (k_out.rows() != p || k_out.cols() != cols || (!e_out.empty() && e_out.size() < cols)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize c = 0u; c < cols; ++c) {
        f64 e_col = 0.0;
        KEEL_TRY(schurrc(ArrayRef<f64>(r.data() + c * rows, rows),
                         MutArrayRef<f64>(k_out.data() + c * p, p), &e_col,
                         scratch.allocator()));
        if (!e_out.empty()) e_out[c] = e_col;
    }
    return Error::ok();
}

Error rc2ac(ArrayRef<f64> k, f64 r0, MutArrayRef<f64> r_out, Allocator* alloc) {
    return rc2ac_tpl<f64>(k, r0, r_out, alloc);
}

Error rc2ac(ArrayRef<c64> k, f64 r0, MutArrayRef<c64> r_out, Allocator* alloc) {
    return rc2ac_tpl<c64>(k, r0, r_out, alloc);
}

Result<f64> poly2rc(ArrayRef<f64> a, f64 efinal, MutArrayRef<f64> k_out, Allocator* alloc) {
    return poly2rc_tpl<f64>(a, efinal, k_out, alloc);
}

Result<f64> poly2rc(ArrayRef<c64> a, f64 efinal, MutArrayRef<c64> k_out, Allocator* alloc) {
    return poly2rc_tpl<c64>(a, efinal, k_out, alloc);
}

Result<f64> rc2poly(ArrayRef<f64> k, f64 r0, MutArrayRef<f64> a_out, Allocator* alloc) {
    const usize p = k.size();
    if (a_out.size() < p + 1) {
        return ErrorCode::InvalidArgument;
    }
    a_out[0] = 1.0;
    for (usize i = 1; i <= p; ++i) a_out[i] = 0.0;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> a_new(p + 1, 0.0, scratch.allocator());
    for (usize i = 1; i <= p; ++i) {
        const f64 ki = k[i - 1];
        a_new[0] = 1.0;
        for (usize j = 1; j < i; ++j) {
            a_new[j] = a_out[j] + ki * a_out[i - j];
        }
        a_new[i] = ki;
        for (usize j = 0; j <= i; ++j) a_out[j] = a_new[j];
    }
    f64 prod = 1.0;
    for (usize i = 0; i < p; ++i) prod *= (1.0 - k[i] * k[i]);
    return r0 * prod;
}

Error is2rc(ArrayRef<f64> is_in, MutArrayRef<f64> k_out) noexcept {
    if (k_out.size() < is_in.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < is_in.size(); ++i) k_out[i] = keel::sin(kHalfPi * is_in[i]);
    return Error::ok();
}

Error rc2is(ArrayRef<f64> k, MutArrayRef<f64> is_out) noexcept {
    if (is_out.size() < k.size()) return ErrorCode::InvalidArgument;
    constexpr f64 kTwoOverPi = 2.0 / kPi;
    for (usize i = 0; i < k.size(); ++i) {
        if (keel::is_nan(k[i])) {
            is_out[i] = Limits<f64>::quiet_nan();
            continue;
        }
        if (keel::abs(k[i]) >= 1.0) return ErrorCode::InvalidArgument;
        is_out[i] = kTwoOverPi * keel::asin(k[i]);
    }
    return Error::ok();
}

Error lar2rc(ArrayRef<f64> g, MutArrayRef<f64> k_out) noexcept {
    if (k_out.size() < g.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < g.size(); ++i) {
        k_out[i] = keel::tanh(0.5 * g[i]);
    }
    return Error::ok();
}

Error rc2lar(ArrayRef<f64> k, MutArrayRef<f64> g_out) noexcept {
    if (g_out.size() < k.size()) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < k.size(); ++i) {
        const f64 ki = k[i];
        if (keel::is_nan(ki)) {
            g_out[i] = Limits<f64>::quiet_nan();
        } else if (keel::abs(ki) >= 1.0) {
            return ErrorCode::InvalidArgument;
        } else {
            g_out[i] = keel::log((1.0 + ki) / (1.0 - ki));
        }
    }
    return Error::ok();
}

Result<TfResult> prony(ArrayRef<f64> h, i32 nb, i32 na, Allocator* alloc) {
    if (nb < 0 || na < 0) return ErrorCode::InvalidArgument;
    const i32 n = as<i32>(h.size());
    if (na == 0) {
        TfResult out{Array<f64>(as<usize>(nb + 1), 0.0, alloc), Array<f64>(1, 1.0, alloc)};
        for (i32 i = 0; i <= nb && i < n; ++i) out.b[as<usize>(i)] = h[as<usize>(i)];
        return out;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const i32 rows = keel::max(n - 1 - nb, i32{1});
    const usize urows = as<usize>(rows);
    const usize una = as<usize>(na);
    Array<f64> m_mat(urows * una, 0.0, scratch.allocator());
    Array<f64> rhs(urows, 0.0, scratch.allocator());
    for (i32 i = 0; i < rows; ++i) {
        for (i32 j = 0; j < na; ++j) {
            const i32 idx = nb + i - j;
            m_mat[as<usize>(i) * una + as<usize>(j)] =
                (idx >= 0 && idx < n) ? h[as<usize>(idx)] : 0.0;
        }
        const i32 rhs_idx = nb + 1 + i;
        rhs[as<usize>(i)] = (rhs_idx < n) ? -h[as<usize>(rhs_idx)] : 0.0;
    }

    Array<f64> mtm(una * una, 0.0, scratch.allocator());
    Array<f64> mtb(una, 0.0, scratch.allocator());
    for (i32 i = 0; i < na; ++i) {
        const usize ui = as<usize>(i);
        for (i32 j = 0; j < na; ++j) {
            const usize uj = as<usize>(j);
            f64 s = 0.0;
            for (i32 k = 0; k < rows; ++k) {
                s += m_mat[as<usize>(k) * una + ui] * m_mat[as<usize>(k) * una + uj];
            }
            mtm[ui * una + uj] = s;
        }
        f64 s = 0.0;
        for (i32 k = 0; k < rows; ++k) s += m_mat[as<usize>(k) * una + ui] * rhs[as<usize>(k)];
        mtb[ui] = s;
    }

    const Array<f64> a_tail = solve_linear_system(mtm, mtb, na, scratch.allocator());
    TfResult out{Array<f64>(as<usize>(nb + 1), 0.0, alloc), Array<f64>(una + 1, 0.0, alloc)};
    out.a[0] = 1.0;
    for (i32 k = 0; k < na; ++k) out.a[as<usize>(k + 1)] = a_tail[as<usize>(k)];

    for (i32 i = 0; i <= nb; ++i) {
        f64 s = 0.0;
        const i32 lim = keel::min(i, na);
        for (i32 k = 0; k <= lim; ++k) {
            if (i - k < n) s += out.a[as<usize>(k)] * h[as<usize>(i - k)];
        }
        out.b[as<usize>(i)] = s;
    }
    return out;
}

Result<TfResult> stmcb(ArrayRef<f64> y, ArrayRef<f64> x_opt, i32 nb, i32 na, i32 niter,
                       ArrayRef<f64> ai_opt, Allocator* alloc) {
    if (nb < 0 || na < 0) return ErrorCode::InvalidArgument;
    const i32 n = as<i32>(y.size());
    if (!x_opt.empty() && x_opt.size() != y.size()) return ErrorCode::InvalidArgument;
    if (!ai_opt.empty()) {
        if (ai_opt.size() != as<usize>(na + 1) && ai_opt.size() != as<usize>(na)) {
            return ErrorCode::InvalidArgument;
        }
        if (ai_opt.size() == as<usize>(na + 1) && ai_opt[0] == 0.0) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (niter < 1) niter = 5;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> xv(as<usize>(n), 0.0, scratch.allocator());
    if (!x_opt.empty()) {
        for (usize i = 0; i < as<usize>(n); ++i) xv[i] = x_opt[i];
    } else if (n > 0) {
        xv[0] = 1.0;
    }

    TfResult out{Array<f64>(as<usize>(nb + 1), 0.0, alloc),
                 Array<f64>(as<usize>(na + 1), 0.0, alloc)};
    out.a[0] = 1.0;

    if (ai_opt.empty()) {
        KEEL_TRY_ASSIGN(const TfResult init, prony(y, 0, na, scratch.allocator()));
        for (usize k = 0; k < init.b.size() && k < out.b.size(); ++k) out.b[k] = init.b[k];
        for (usize k = 0; k < init.a.size() && k < out.a.size(); ++k) out.a[k] = init.a[k];
        out.a[0] = 1.0;
    } else if (ai_opt.size() == as<usize>(na + 1)) {
        const f64 a0 = ai_opt[0];
        for (i32 k = 0; k <= na; ++k) out.a[as<usize>(k)] = ai_opt[as<usize>(k)] / a0;
        out.a[0] = 1.0;
    } else {
        for (i32 k = 0; k < na; ++k) out.a[as<usize>(k + 1)] = ai_opt[as<usize>(k)];
    }

    const i32 p_tot = nb + 1 + na;
    const usize up = as<usize>(p_tot);
    Allocator* s_alloc = scratch.allocator();
    const usize un = as<usize>(n);
    Array<f64> e_buf(un, 0.0, s_alloc);
    Array<f64> g_buf(un, 0.0, s_alloc);
    Array<f64> mtm(up * up, 0.0, s_alloc);
    Array<f64> mtg(up, 0.0, s_alloc);

    for (i32 it = 0; it < niter; ++it) {
        for (i32 t = 0; t < n; ++t) {
            f64 se = xv[as<usize>(t)];
            f64 sg = y[as<usize>(t)];
            const i32 lim = keel::min(na, t);
            for (i32 i = 1; i <= lim; ++i) {
                const f64 ai = out.a[as<usize>(i)];
                se -= ai * e_buf[as<usize>(t - i)];
                sg -= ai * g_buf[as<usize>(t - i)];
            }
            e_buf[as<usize>(t)] = se;
            g_buf[as<usize>(t)] = sg;
        }
        auto mcol = [&](i32 t, i32 col) noexcept -> f64 {
            if (col <= nb) {
                return (t - col >= 0) ? e_buf[as<usize>(t - col)] : 0.0;
            }
            const i32 s = col - nb;
            return (t - s >= 0) ? -g_buf[as<usize>(t - s)] : 0.0;
        };
        for (usize k = 0; k < up * up; ++k) mtm[k] = 0.0;
        for (usize k = 0; k < up; ++k) mtg[k] = 0.0;
        for (i32 t = 0; t < n; ++t) {
            const f64 gt = g_buf[as<usize>(t)];
            for (i32 i = 0; i < p_tot; ++i) {
                const f64 mi = mcol(t, i);
                if (mi == 0.0) continue;
                const usize ui = as<usize>(i);
                mtg[ui] += mi * gt;
                for (i32 j = 0; j < p_tot; ++j) {
                    mtm[ui * up + as<usize>(j)] += mi * mcol(t, j);
                }
            }
        }
        const Array<f64> c = solve_linear_system(mtm, mtg, p_tot, scratch.allocator());
        for (i32 k = 0; k <= nb; ++k) out.b[as<usize>(k)] = c[as<usize>(k)];
        for (i32 k = 0; k < na; ++k) out.a[as<usize>(k + 1)] = c[as<usize>(nb + 1 + k)];
    }
    return out;
}

usize corrmtx_rows(usize n, i32 m, CorrmtxMethod method) noexcept {
    if (m < 0) return 0u;
    const usize um = as<usize>(m);
    if (method == CorrmtxMethod::Autocorrelation) return n + um;
    if (method == CorrmtxMethod::Prewindowed || method == CorrmtxMethod::Postwindowed) return n;
    if (n <= um) return 0u;
    const usize diff = n - um;
    return (method == CorrmtxMethod::Modified) ? (2u * diff) : diff;
}

Error corrmtx(ArrayRef<f64> x, i32 m, MutMatRef<f64> out) noexcept {
    if (m < 0) return ErrorCode::InvalidArgument;
    const i32 n = as<i32>(x.size());
    const usize rows = as<usize>(n) + as<usize>(m);
    const usize cols = as<usize>(m) + 1;
    if (rows == 0) return Error::ok();
    if (out.rows() != rows || out.cols() != cols) return ErrorCode::InvalidArgument;
    f64* out_ptr = out.data();
    for (usize k = 0; k < rows * cols; ++k) out_ptr[k] = 0.0;
    for (usize j = 0; j < cols; ++j) {
        for (usize i = 0; i < rows; ++i) {
            const i32 idx = as<i32>(i) - as<i32>(j);
            if (idx >= 0 && idx < n) {
                out_ptr[j * rows + i] = x[as<usize>(idx)];
            }
        }
    }
    return Error::ok();
}

Error corrmtx(ArrayRef<f64> x, i32 m, CorrmtxMethod method, MutMatRef<f64> x_out,
              MutMatRef<f64> r_out) noexcept {
    return corrmtx_tpl<f64>(x, m, method, x_out, r_out);
}

Error corrmtx(ArrayRef<c64> x, i32 m, CorrmtxMethod method, MutMatRef<c64> x_out,
              MutMatRef<c64> r_out) noexcept {
    return corrmtx_tpl<c64>(x, m, method, x_out, r_out);
}

Error poly2lsf(ArrayRef<f64> a, MutArrayRef<f64> lsf_out, Allocator* alloc) {
    if (a.empty() || !keel::is_finite(a[0]) || a[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < a.size(); ++i) {
        if (!keel::is_finite(a[i])) return ErrorCode::InvalidArgument;
    }
    const usize n = a.size() - 1;
    if (lsf_out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> k_chk(n, 0.0, scratch.allocator());
    KEEL_TRY(poly2rc(a, 1.0, k_chk.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_finite(k_chk[i]) || keel::abs(k_chk[i]) >= 1.0 - 1e-12) {
            return ErrorCode::InvalidArgument;
        }
    }

    const f64 inv_a0 = 1.0 / a[0];
    Array<f64> p_poly(n + 2, 0.0, scratch.allocator());
    Array<f64> q_poly(n + 2, 0.0, scratch.allocator());
    for (usize i = 0; i <= n; ++i) {
        const f64 ai = a[i] * inv_a0;
        p_poly[i] = ai;
        q_poly[i] = ai;
    }
    for (usize i = 1; i <= n + 1; ++i) {
        const f64 rev = a[n + 1 - i] * inv_a0;
        p_poly[i] += rev;
        q_poly[i] -= rev;
    }

    Array<f64> lsf_tmp(scratch.allocator());
    lsf_tmp.reserve(n);
    const ArrayRef<f64> polys[2] = {p_poly.as_ref(), q_poly.as_ref()};
    for (usize pi = 0; pi < 2; ++pi) {
        KEEL_TRY_ASSIGN(const Array<c64> rts,
                        stem::poly::roots(polys[pi], scratch.allocator()));
        for (usize i = 0; i < rts.size(); ++i) {
            const f64 ang = keel::atan2(rts[i].imag(), rts[i].real());
            if (ang > 1e-9 && ang < kPi - 1e-9) {
                lsf_tmp.push_back(ang);
            }
        }
    }
    if (lsf_tmp.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    keel::sort(lsf_tmp);
    for (usize i = 0; i < n; ++i) {
        lsf_out[i] = lsf_tmp[i];
    }
    return Error::ok();
}

Error lsf2poly(ArrayRef<f64> lsf, MutArrayRef<f64> a_out, Allocator* alloc) {
    const usize m = lsf.size();
    if (a_out.size() < m + 1) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (!keel::is_finite(lsf[i]) || lsf[i] < 0.0 || lsf[i] > kPi) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (m == 0) {
        a_out[0] = 1.0;
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> p_poly(scratch.allocator());
    Array<f64> q_poly(scratch.allocator());
    if ((m % 2) == 1) {
        p_poly.push_back(1.0);
        q_poly.push_back(1.0);
        q_poly.push_back(0.0);
        q_poly.push_back(-1.0);
    } else {
        p_poly.push_back(1.0);
        p_poly.push_back(1.0);
        q_poly.push_back(1.0);
        q_poly.push_back(-1.0);
    }
    for (usize i = 0; i < m; ++i) {
        const f64 quad[3] = {1.0, -2.0 * keel::cos(lsf[i]), 1.0};
        if ((i % 2) == 0) {
            p_poly = stem::poly::mul(p_poly.as_ref(), ArrayRef<f64>(quad, 3), scratch.allocator());
        } else {
            q_poly = stem::poly::mul(q_poly.as_ref(), ArrayRef<f64>(quad, 3), scratch.allocator());
        }
    }
    const usize out_len = m + 1;
    for (usize i = 0; i < out_len; ++i) {
        a_out[i] = 0.5 * (p_poly[i] + q_poly[i]);
    }
    return Error::ok();
}

Result<TfResult> invfreqs(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na, Allocator* alloc) {
    return invfreqs(h, w, nb, na, {}, 0, 0.01, alloc);
}

Result<TfResult> invfreqs(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na, ArrayRef<f64> wt,
                          i32 iter, f64 tol, Allocator* alloc) {
    if (h.size() != w.size()) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> x(w.size(), c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0; k < w.size(); ++k) x[k] = c64(0.0, w[k]);
    return invfreq_lsq(h, x.as_ref(), nb, na, /*descending=*/true, wt, iter, tol, alloc);
}

Result<TfResult> invfreqz(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na, Allocator* alloc) {
    return invfreqz(h, w, nb, na, {}, 0, 0.01, alloc);
}

Result<TfResult> invfreqz(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na, ArrayRef<f64> wt,
                          i32 iter, f64 tol, Allocator* alloc) {
    if (h.size() != w.size()) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> x(w.size(), c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0; k < w.size(); ++k) x[k] = c64(keel::cos(-w[k]), keel::sin(-w[k]));
    return invfreq_lsq(h, x.as_ref(), nb, na, /*descending=*/false, wt, iter, tol, alloc);
}

Result<TfComplexResult> invfreqs_complex(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na,
                                         ArrayRef<f64> wt, i32 iter, f64 tol, Allocator* alloc) {
    if (h.size() != w.size()) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> x(w.size(), c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0; k < w.size(); ++k) x[k] = c64(0.0, w[k]);
    return invfreq_lsq_complex(h, x.as_ref(), nb, na, /*descending=*/true, wt, iter, tol, alloc);
}

Result<TfComplexResult> invfreqz_complex(ArrayRef<c64> h, ArrayRef<f64> w, i32 nb, i32 na,
                                         ArrayRef<f64> wt, i32 iter, f64 tol, Allocator* alloc) {
    if (h.size() != w.size()) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> x(w.size(), c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0; k < w.size(); ++k) x[k] = c64(keel::cos(-w[k]), keel::sin(-w[k]));
    return invfreq_lsq_complex(h, x.as_ref(), nb, na, /*descending=*/false, wt, iter, tol, alloc);
}

Error pmusic(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, MutArrayRef<f64> p_out,
             MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_impl(x, p, nfft, fs, /*eig_weight=*/false, StftRange::OneSided, p_out,
                               f_out, alloc);
}

Error peig(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, MutArrayRef<f64> p_out,
           MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_impl(x, p, nfft, fs, /*eig_weight=*/true, StftRange::OneSided, p_out,
                               f_out, alloc);
}

Error pmusic_ext(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, StftRange range, MutArrayRef<f64> p_out,
                 MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_impl(x, p, nfft, fs, /*eig_weight=*/false, range, p_out, f_out, alloc);
}

Error pmusic_corr(MatRef<f64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                  MutArrayRef<f64> p_out, MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_corr_real(r_mat, p, nfft, fs, /*eig_weight=*/false, range, p_out, f_out,
                                    alloc);
}

Error pmusic_corr(MatRef<c64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                  MutArrayRef<f64> p_out, MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_corr_cplx(r_mat, p, nfft, fs, /*eig_weight=*/false, range, p_out, f_out,
                                    alloc);
}

Error peig_ext(ArrayRef<f64> x, i32 p, i32 nfft, f64 fs, StftRange range, MutArrayRef<f64> p_out,
               MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_impl(x, p, nfft, fs, /*eig_weight=*/true, range, p_out, f_out, alloc);
}

Error peig_corr(MatRef<f64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                MutArrayRef<f64> p_out, MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_corr_real(r_mat, p, nfft, fs, /*eig_weight=*/true, range, p_out, f_out,
                                    alloc);
}

Error peig_corr(MatRef<c64> r_mat, i32 p, i32 nfft, f64 fs, StftRange range,
                MutArrayRef<f64> p_out, MutArrayRef<f64> f_out, Allocator* alloc) {
    return pseudospectrum_corr_cplx(r_mat, p, nfft, fs, /*eig_weight=*/true, range, p_out, f_out,
                                    alloc);
}

} // namespace stem::signal
