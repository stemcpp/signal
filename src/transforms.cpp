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

Error dst(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    const f64 scale = kPi / as<f64>(n + 1);
    for (usize k = 0; k < n; ++k) {
        f64 s = 0.0;
        for (usize m = 0; m < n; ++m) {
            s += x[m] * keel::sin(scale * as<f64>(m + 1) * as<f64>(k + 1));
        }
        out[k] = s;
    }
    return Error::ok();
}

Error idst(ArrayRef<f64> y, MutArrayRef<f64> out) noexcept {
    const usize n = y.size();
    KEEL_TRY(dst(y, out));
    if (n == 0) return Error::ok();
    const f64 scale = 2.0 / as<f64>(n + 1);
    for (usize i = 0; i < n; ++i) out[i] *= scale;
    return Error::ok();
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

Error interpft_2d(MatRef<c64> x, usize n_out, u8 axis, MutMatRef<c64> out, Allocator* alloc) {
    if (axis > 1u || n_out == 0u) return ErrorCode::InvalidArgument;
    const usize r_in = x.rows(), c_in = x.cols();
    const usize r_out = (axis == 0u) ? n_out : r_in;
    const usize c_out = (axis == 0u) ? c_in : n_out;
    if (out.rows() != r_out || out.cols() != c_out) return ErrorCode::InvalidArgument;
    if (r_in == 0u || c_in == 0u) return Error::ok();

    const usize m_len = (axis == 0u) ? r_in : c_in;
    if (m_len == n_out) {
        keel::copy_n(x.data(), r_in * c_in, out.data());
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize dims_in[2] = {r_in, c_in};
    const usize dims_out[2] = {r_out, c_out};
    auto in_layout = keel::fft::FftBatchLayout::from_col_major(ArrayRef<usize>(dims_in, 2), axis);
    auto out_layout = keel::fft::FftBatchLayout::from_col_major(ArrayRef<usize>(dims_out, 2), axis);
    if (!in_layout.is_ok() || !out_layout.is_ok()) return ErrorCode::InvalidArgument;

    Array<c64> spec_in(r_in * c_in, c64(0.0, 0.0), scratch.allocator());
    KEEL_TRY(keel::fft::fft_batch(ArrayRef<c64>(x.data(), r_in * c_in), *in_layout,
                                  keel::fft::FftDirection::Forward,
                                  keel::fft::FftNormalization::Backward, spec_in.as_mut_ref(),
                                  scratch.allocator()));

    c64* dst = out.data();
    keel::fill_n(dst, r_out * c_out, c64(0.0, 0.0));
    const c64* src = spec_in.data();
    const usize half = m_len / 2u;
    const usize back_len = m_len - half - 1u;

    if (axis == 0u) {
        for (usize c = 0u; c < c_in; ++c) {
            const usize src_col = c * m_len;
            const usize dst_col = c * n_out;
            for (usize i = 0u; i <= half && i < n_out; ++i) dst[dst_col + i] = src[src_col + i];
            for (usize i = 0u; i < back_len; ++i) {
                if (n_out - back_len + i < n_out) {
                    dst[dst_col + n_out - back_len + i] = src[src_col + half + 1u + i];
                }
            }
            if ((m_len & 1u) == 0u && n_out > m_len) {
                dst[dst_col + half] = src[src_col + half] * 0.5;
                if (n_out - half < n_out) dst[dst_col + n_out - half] = src[src_col + half] * 0.5;
            }
        }
    } else {
        for (usize r = 0u; r < r_in; ++r) {
            for (usize i = 0u; i <= half && i < n_out; ++i) dst[i * r_in + r] = src[i * r_in + r];
            for (usize i = 0u; i < back_len; ++i) {
                if (n_out - back_len + i < n_out) {
                    dst[(n_out - back_len + i) * r_in + r] = src[(half + 1u + i) * r_in + r];
                }
            }
            if ((m_len & 1u) == 0u && n_out > m_len) {
                dst[half * r_in + r] = src[half * r_in + r] * 0.5;
                if (n_out - half < n_out) {
                    dst[(n_out - half) * r_in + r] = src[half * r_in + r] * 0.5;
                }
            }
        }
    }

    KEEL_TRY(keel::fft::fft_batch(ArrayRef<c64>(dst, r_out * c_out), *out_layout,
                                  keel::fft::FftDirection::Inverse,
                                  keel::fft::FftNormalization::Backward,
                                  MutArrayRef<c64>(dst, r_out * c_out), scratch.allocator()));
    const f64 scale = as<f64>(n_out) / as<f64>(m_len);
    for (usize i = 0u; i < r_out * c_out; ++i) dst[i] *= scale;
    return Error::ok();
}

} // namespace stem::signal
