#include "stem/signal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

c64 goertzel_bin(ArrayRef<f64> x, f64 k_zero_based) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return c64(0.0, 0.0);
    }
    const f64 w = kTau * k_zero_based / as<f64>(n);
    const f64 cw = keel::cos(w);
    const f64 sw = keel::sin(w);
    const f64 coeff = 2.0 * cw;

    f64 s_prev = 0.0;
    f64 s_prev2 = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 s = x[i] + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    const f64 y_re = s_prev - cw * s_prev2;
    const f64 y_im = sw * s_prev2;
    const f64 phase = w * as<f64>(n - 1);
    const f64 pcw = keel::cos(phase);
    const f64 psw = keel::sin(phase);
    return c64(y_re * pcw + y_im * psw, y_im * pcw - y_re * psw);
}

c64 goertzel_bin(ArrayRef<c64> x, f64 k_zero_based) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return c64(0.0, 0.0);
    }
    const f64 w = kTau * k_zero_based / as<f64>(n);
    const f64 cw = keel::cos(w);
    const f64 sw = keel::sin(w);
    const f64 coeff = 2.0 * cw;

    c64 s_prev(0.0, 0.0);
    c64 s_prev2(0.0, 0.0);
    for (usize i = 0; i < n; ++i) {
        const c64 s = x[i] + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    const c64 y = s_prev - c64(cw, -sw) * s_prev2;
    const f64 phase = w * as<f64>(n - 1);
    const f64 pcw = keel::cos(phase);
    const f64 psw = keel::sin(phase);
    return y * c64(pcw, -psw);
}

Error unwrap_phase(ArrayRef<f64> phase, MutArrayRef<f64> out) noexcept {
    return unwrap_phase(phase, kTau, out);
}

Error unwrap_phase(ArrayRef<f64> phase, f64 period, MutArrayRef<f64> out) noexcept {
    const usize n = phase.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }
    if (!keel::is_finite(period) || !(period > 0.0)) {
        for (usize i = 0; i < n; ++i) {
            out[i] = phase[i];
        }
        return Error::ok();
    }
    bool have_prev = false;
    f64 prev_in = 0.0;
    f64 prev_out = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 cur_in = phase[i];
        if (!keel::is_finite(cur_in)) {
            out[i] = cur_in;
            continue;
        }
        if (!have_prev) {
            prev_in = cur_in;
            prev_out = cur_in;
            out[i] = prev_out;
            have_prev = true;
            continue;
        }
        f64 d = cur_in - prev_in;
        d -= period * keel::round(d / period);
        prev_out += d;
        out[i] = prev_out;
        prev_in = cur_in;
    }
    return Error::ok();
}

Error dftmtx(MutMatRef<c64> out) noexcept {
    if (out.empty() || out.rows() != out.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = out.rows();
    c64* out_ptr = out.data();
    const f64 base = -kTau / as<f64>(n);
    for (usize k = 0; k < n; ++k) {
        for (usize m = 0; m < n; ++m) {
            const f64 a = base * as<f64>(k) * as<f64>(m);
            out_ptr[m * n + k] = c64(keel::cos(a), keel::sin(a));
        }
    }
    return Error::ok();
}

Error dst(ArrayRef<f64> x, usize n_out, MutArrayRef<f64> out) noexcept {
    if (out.size() < n_out) return ErrorCode::InvalidArgument;
    if (n_out == 0) return Error::ok();
    const usize m_lim = keel::min(x.size(), n_out);
    const f64 scale = kPi / as<f64>(n_out + 1);
    for (usize k = 0; k < n_out; ++k) {
        f64 s = 0.0;
        for (usize m = 0; m < m_lim; ++m) {
            s += x[m] * keel::sin(scale * as<f64>(m + 1) * as<f64>(k + 1));
        }
        out[k] = s;
    }
    return Error::ok();
}

Error dst(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    return dst(x, x.size(), out);
}

Error idst(ArrayRef<f64> y, usize n_out, MutArrayRef<f64> out) noexcept {
    KEEL_TRY(dst(y, n_out, out));
    if (n_out == 0) return Error::ok();
    const f64 scale = 2.0 / as<f64>(n_out + 1);
    for (usize i = 0; i < n_out; ++i) out[i] *= scale;
    return Error::ok();
}

Error idst(ArrayRef<f64> y, MutArrayRef<f64> out) noexcept {
    return idst(y, y.size(), out);
}

Error rceps(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc) {
    const usize n = x.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> buf(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_1d_real(x, buf.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        const f64 mag = keel::abs(buf[i]);
        buf[i] = c64(keel::log(keel::max(mag, 1e-300)), 0.0);
    }
    KEEL_TRY(keel::fft::ifft_1d_inplace(buf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                        scratch.allocator()));
    for (usize i = 0; i < n; ++i) out[i] = buf[i].real();
    return Error::ok();
}

Error rceps_minphase(ArrayRef<f64> x, MutArrayRef<f64> cep_out, MutArrayRef<f64> minphase_out,
                     Allocator* alloc) {
    const usize n = x.size();
    if (cep_out.size() < n || minphase_out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY(rceps(x, cep_out, alloc));
    if (n == 0) return Error::ok();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> wbuf(n, c64(0.0, 0.0), scratch.allocator());
    const usize khalf = (n - 1) / 2;
    for (usize i = 0; i < n; ++i) {
        f64 w = 0.0;
        if (i == 0) {
            w = 1.0;
        } else if (i <= khalf) {
            w = 2.0;
        } else if (n % 2 == 0 && i == n / 2) {
            w = 1.0;
        }
        wbuf[i] = c64(w * cep_out[i], 0.0);
    }
    KEEL_TRY(keel::fft::fft_1d_inplace(wbuf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                       scratch.allocator()));
    for (usize i = 0; i < n; ++i) wbuf[i] = keel::exp(wbuf[i]);
    KEEL_TRY(keel::fft::ifft_1d_inplace(wbuf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                        scratch.allocator()));
    for (usize i = 0; i < n; ++i) minphase_out[i] = wbuf[i].real();
    return Error::ok();
}

Result<f64> cceps(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc) {
    const usize n = x.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return 0.0;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> buf(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_1d_real(x, buf.as_mut_ref(), scratch.allocator()));

    Array<f64> ph(n, 0.0, scratch.allocator());
    Array<f64> lmag(n, 0.0, scratch.allocator());
    f64 prev_phase = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 mag = keel::abs(buf[i]);
        f64 phase = keel::arg(buf[i]);
        if (keel::is_finite(phase)) {
            const f64 d = phase - prev_phase;
            phase = prev_phase + (d - kTau * keel::round(d / kTau));
            prev_phase = phase;
        }
        ph[i] = phase;
        lmag[i] = keel::log(keel::max(mag, 1e-300));
    }
    const usize nh = (n + 1) / 2;
    const usize idx = (n == 1) ? 0 : nh;
    const f64 nd = keel::round(ph[idx] / kPi);
    for (usize i = 0; i < n; ++i) {
        ph[i] -= kPi * nd * as<f64>(i) / as<f64>(nh);
    }
    for (usize i = 0; i < n; ++i) buf[i] = c64(lmag[i], ph[i]);
    KEEL_TRY(keel::fft::ifft_1d_inplace(buf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                        scratch.allocator()));
    for (usize i = 0; i < n; ++i) out[i] = buf[i].real();
    return nd;
}

Result<f64> cceps(ArrayRef<f64> x, usize n_fft, MutArrayRef<f64> out, Allocator* alloc) {
    if (out.size() < n_fft) return ErrorCode::InvalidArgument;
    if (n_fft == 0) return 0.0;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> padded(n_fft, 0.0, scratch.allocator());
    const usize copy_len = keel::min(x.size(), n_fft);
    keel::copy_n(x.data(), copy_len, padded.data());
    return cceps(padded.as_ref(), out, scratch.allocator());
}

Error icceps(ArrayRef<f64> c, MutArrayRef<f64> out, Allocator* alloc) {
    const usize n = c.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> buf(n, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_1d_real(c, buf.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < n; ++i) buf[i] = keel::exp(buf[i]);
    KEEL_TRY(keel::fft::ifft_1d_inplace(buf.as_mut_ref(), keel::fft::FftNormalization::Backward,
                                        scratch.allocator()));
    for (usize i = 0; i < n; ++i) out[i] = buf[i].real();
    return Error::ok();
}

namespace {

usize czt_next_pow2(usize n) noexcept {
    usize p = 1;
    while (p < n) p <<= 1;
    return p;
}

} // namespace

Error czt_batch(MatRef<c64> x, usize m, c64 w, c64 a, MutMatRef<c64> out, Allocator* alloc) {
    if (m == 0 || !keel::is_finite(w.real()) || !keel::is_finite(w.imag()) ||
        !keel::is_finite(a.real()) || !keel::is_finite(a.imag()) ||
        (w.real() == 0.0 && w.imag() == 0.0) || (a.real() == 0.0 && a.imag() == 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) return Error::ok();
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    if (out.rows() != m || out.cols() != n_cols) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<c64> x_copy(scratch.allocator());
    const c64* x_ptr = x.data();
    c64* out_ptr = out.data();
    const usize total_in = n_rows * n_cols;
    const usize total_out = m * n_cols;
    if (out_ptr < x_ptr + total_in && x_ptr < out_ptr + total_out) {
        x_copy = Array<c64>::from(ArrayRef<c64>(x_ptr, total_in), scratch.allocator());
        x_ptr = x_copy.data();
    }
    const usize conv_len = czt_next_pow2(n_rows + m - 1);

    Array<c64> pre(n_rows, c64(0.0, 0.0), scratch.allocator());
    for (usize n = 0; n < n_rows; ++n) {
        const f64 fn = as<f64>(n);
        const f64 n2_half = 0.5 * fn * fn;
        pre[n] = keel::pow(a, -fn) * keel::pow(w, n2_half);
    }

    Array<c64> post(m, c64(0.0, 0.0), scratch.allocator());
    Array<c64> h(conv_len, c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0; k < m; ++k) {
        const f64 fk = as<f64>(k);
        const f64 k2_half = 0.5 * fk * fk;
        post[k] = keel::pow(w, k2_half);
        h[k] = keel::pow(w, -k2_half);
    }
    for (usize n = 1; n < n_rows; ++n) {
        const f64 fn = as<f64>(n);
        const f64 n2_half = 0.5 * fn * fn;
        h[conv_len - n] = keel::pow(w, -n2_half);
    }

    auto plan_res = keel::fft::FftPlan1D::create(conv_len, scratch.allocator());
    if (!plan_res.is_ok()) return ErrorCode::InvalidArgument;
    const keel::fft::FftPlan1D& plan = plan_res.value();
    KEEL_TRY(plan.exec_inplace(h.as_mut_ref(), keel::fft::FftDirection::Forward));

    Array<c64> g(conv_len, c64(0.0, 0.0), scratch.allocator());
    for (usize col = 0; col < n_cols; ++col) {
        const c64* xcol = x_ptr + col * n_rows;
        for (usize n = 0; n < n_rows; ++n) g[n] = xcol[n] * pre[n];
        for (usize n = n_rows; n < conv_len; ++n) g[n] = c64(0.0, 0.0);
        KEEL_TRY(plan.exec_inplace(g.as_mut_ref(), keel::fft::FftDirection::Forward));
        for (usize i = 0; i < conv_len; ++i) g[i] *= h[i];
        KEEL_TRY(plan.exec_inplace(g.as_mut_ref(), keel::fft::FftDirection::Inverse));
        c64* ycol = out_ptr + col * m;
        for (usize k = 0; k < m; ++k) ycol[k] = g[k] * post[k];
    }
    return Error::ok();
}

Error czt_batch(MatRef<f64> x, usize m, c64 w, c64 a, MutMatRef<c64> out, Allocator* alloc) {
    if (m == 0 || !keel::is_finite(w.real()) || !keel::is_finite(w.imag()) ||
        !keel::is_finite(a.real()) || !keel::is_finite(a.imag()) ||
        (w.real() == 0.0 && w.imag() == 0.0) || (a.real() == 0.0 && a.imag() == 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) return Error::ok();
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    if (out.rows() != m || out.cols() != n_cols) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize conv_len = czt_next_pow2(n_rows + m - 1);

    Array<c64> pre(n_rows, c64(0.0, 0.0), scratch.allocator());
    for (usize n = 0; n < n_rows; ++n) {
        const f64 fn = as<f64>(n);
        const f64 n2_half = 0.5 * fn * fn;
        pre[n] = keel::pow(a, -fn) * keel::pow(w, n2_half);
    }

    Array<c64> post(m, c64(0.0, 0.0), scratch.allocator());
    Array<c64> h(conv_len, c64(0.0, 0.0), scratch.allocator());
    for (usize k = 0; k < m; ++k) {
        const f64 fk = as<f64>(k);
        const f64 k2_half = 0.5 * fk * fk;
        post[k] = keel::pow(w, k2_half);
        h[k] = keel::pow(w, -k2_half);
    }
    for (usize n = 1; n < n_rows; ++n) {
        const f64 fn = as<f64>(n);
        const f64 n2_half = 0.5 * fn * fn;
        h[conv_len - n] = keel::pow(w, -n2_half);
    }

    auto plan_res = keel::fft::FftPlan1D::create(conv_len, scratch.allocator());
    if (!plan_res.is_ok()) return ErrorCode::InvalidArgument;
    const keel::fft::FftPlan1D& plan = plan_res.value();
    KEEL_TRY(plan.exec_inplace(h.as_mut_ref(), keel::fft::FftDirection::Forward));

    const f64* x_ptr = x.data();
    c64* out_ptr = out.data();
    Array<c64> g(conv_len, c64(0.0, 0.0), scratch.allocator());
    for (usize col = 0; col < n_cols; ++col) {
        const f64* xcol = x_ptr + col * n_rows;
        for (usize n = 0; n < n_rows; ++n) g[n] = xcol[n] * pre[n];
        for (usize n = n_rows; n < conv_len; ++n) g[n] = c64(0.0, 0.0);
        KEEL_TRY(plan.exec_inplace(g.as_mut_ref(), keel::fft::FftDirection::Forward));
        for (usize i = 0; i < conv_len; ++i) g[i] *= h[i];
        KEEL_TRY(plan.exec_inplace(g.as_mut_ref(), keel::fft::FftDirection::Inverse));
        c64* ycol = out_ptr + col * m;
        for (usize k = 0; k < m; ++k) ycol[k] = g[k] * post[k];
    }
    return Error::ok();
}

Error czt(ArrayRef<c64> x, usize m, c64 w, c64 a, MutArrayRef<c64> out, Allocator* alloc) {
    if (m == 0 || out.size() < m) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) {
        return Error::ok();
    }
    return czt_batch(MatRef<c64>(x, x.size(), 1), m, w, a, MutMatRef<c64>(out.slice(0, m), m, 1),
                     alloc);
}

Error czt(ArrayRef<f64> x, usize m, c64 w, c64 a, MutArrayRef<c64> out, Allocator* alloc) {
    if (m == 0 || out.size() < m) {
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) {
        return Error::ok();
    }
    return czt_batch(MatRef<f64>(x, x.size(), 1), m, w, a, MutMatRef<c64>(out.slice(0, m), m, 1),
                     alloc);
}

Error interpft_nd(ArrayRef<c64> x, ArrayRef<usize> dims_in, usize n_out, usize axis,
                  MutArrayRef<c64> out, Allocator* alloc) {
    if (dims_in.empty() || axis >= dims_in.size() || n_out == 0u) {
        return ErrorCode::InvalidArgument;
    }
    usize inner = 1u;
    usize outer = 1u;
    for (usize k = 0u; k < axis; ++k) {
        if (dims_in[k] != 0u && inner > Limits<usize>::kMax / dims_in[k]) return ErrorCode::InvalidArgument;
        inner *= dims_in[k];
    }
    for (usize k = axis + 1u; k < dims_in.size(); ++k) {
        if (dims_in[k] != 0u && outer > Limits<usize>::kMax / dims_in[k]) return ErrorCode::InvalidArgument;
        outer *= dims_in[k];
    }
    const usize m_len = dims_in[axis];
    if (outer != 0u && inner > Limits<usize>::kMax / outer) return ErrorCode::InvalidArgument;
    const usize rest = inner * outer;
    if (rest != 0u && m_len > Limits<usize>::kMax / rest) return ErrorCode::InvalidArgument;
    if (rest != 0u && n_out > Limits<usize>::kMax / rest) return ErrorCode::InvalidArgument;
    const usize total_in = rest * m_len;
    const usize total_out = rest * n_out;
    if (x.size() < total_in || out.size() < total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_in == 0u || total_out == 0u) {
        return Error::ok();
    }
    if (m_len == n_out) {
        keel::copy_n(x.data(), total_in, out.data());
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> dims_out = Array<usize>::uninit(dims_in.size(), scratch.allocator());
    keel::copy_n(dims_in.data(), dims_in.size(), dims_out.data());
    dims_out[axis] = n_out;

    auto in_layout = keel::fft::FftBatchLayout::from_col_major(dims_in, axis);
    auto out_layout = keel::fft::FftBatchLayout::from_col_major(dims_out.as_ref(), axis);
    if (!in_layout.is_ok() || !out_layout.is_ok()) {
        return ErrorCode::InvalidArgument;
    }

    Array<c64> spec_in = Array<c64>::uninit(total_in, scratch.allocator());
    KEEL_TRY(keel::fft::fft_batch(x.slice(0, total_in), *in_layout,
                                  keel::fft::FftDirection::Forward,
                                  keel::fft::FftNormalization::Backward, spec_in.as_mut_ref(),
                                  scratch.allocator()));

    c64* dst = out.data();
    keel::fill_n(dst, total_out, c64(0.0, 0.0));
    const c64* src = spec_in.data();
    const usize min_len = keel::min(m_len, n_out);
    const usize half_m = m_len / 2u;
    const usize pos_end = (m_len + 1u) / 2u;

    for (usize o = 0u; o < outer; ++o) {
        const c64* s_slab = src + o * inner * m_len;
        c64* d_slab = dst + o * inner * n_out;
        if (n_out > m_len) {
            const usize nyqst = (min_len + 1u) / 2u;
            const usize neg_len = min_len - nyqst;
            if (inner == 1u) {
                keel::copy_n(s_slab, nyqst, d_slab);
                if (neg_len > 0u) {
                    keel::copy_n(s_slab + (m_len - neg_len), neg_len, d_slab + (n_out - neg_len));
                }
                if ((m_len & 1u) == 0u) {
                    const c64 h = s_slab[half_m] * 0.5;
                    d_slab[half_m] = h;
                    d_slab[n_out - half_m] = h;
                }
            } else {
                for (usize i = 0u; i < nyqst; ++i) {
                    keel::copy_n(s_slab + i * inner, inner, d_slab + i * inner);
                }
                for (usize i = 0u; i < neg_len; ++i) {
                    keel::copy_n(s_slab + (m_len - neg_len + i) * inner, inner,
                                 d_slab + (n_out - neg_len + i) * inner);
                }
                if ((m_len & 1u) == 0u) {
                    const c64* sh = s_slab + half_m * inner;
                    c64* dl = d_slab + half_m * inner;
                    c64* dr = d_slab + (n_out - half_m) * inner;
                    for (usize r = 0u; r < inner; ++r) {
                        const c64 h = sh[r] * 0.5;
                        dl[r] = h;
                        dr[r] = h;
                    }
                }
            }
        } else {
            auto accum_slice = [&](usize s_bin, usize d_bin, f64 weight) {
                const c64* sp = s_slab + s_bin * inner;
                c64* dp = d_slab + d_bin * inner;
                for (usize r = 0u; r < inner; ++r) {
                    dp[r] += sp[r] * weight;
                }
            };
            for (usize k = 0u; k < pos_end; ++k) {
                accum_slice(k, k % n_out, 1.0);
            }
            for (usize k = half_m + 1u; k < m_len; ++k) {
                const usize rem = (m_len - k) % n_out;
                const usize d_bin = (rem == 0u) ? 0u : (n_out - rem);
                accum_slice(k, d_bin, 1.0);
            }
            if ((m_len & 1u) == 0u) {
                const usize rem = half_m % n_out;
                accum_slice(half_m, rem, 0.5);
                accum_slice(half_m, (rem == 0u) ? 0u : (n_out - rem), 0.5);
            }
        }
    }

    KEEL_TRY(keel::fft::fft_batch(ArrayRef<c64>(dst, total_out), *out_layout,
                                  keel::fft::FftDirection::Inverse,
                                  keel::fft::FftNormalization::Backward,
                                  MutArrayRef<c64>(dst, total_out), scratch.allocator()));
    const f64 scale = as<f64>(n_out) / as<f64>(m_len);
    for (usize i = 0u; i < total_out; ++i) dst[i] *= scale;
    return Error::ok();
}

Error interpft_2d(MatRef<c64> x, usize n_out, u8 axis, MutMatRef<c64> out, Allocator* alloc) {
    if (axis > 1u || n_out == 0u) return ErrorCode::InvalidArgument;
    const usize r_in = x.rows(), c_in = x.cols();
    const usize r_out = (axis == 0u) ? n_out : r_in;
    const usize c_out = (axis == 0u) ? c_in : n_out;
    if (out.rows() != r_out || out.cols() != c_out) return ErrorCode::InvalidArgument;
    const usize dims_in[2] = {r_in, c_in};
    return interpft_nd(ArrayRef<c64>(x.data(), r_in * c_in), ArrayRef<usize>(dims_in, 2u),
                       n_out, axis, MutArrayRef<c64>(out.data(), r_out * c_out), alloc);
}

} // namespace stem::signal
