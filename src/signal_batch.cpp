#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/fft.h"
#include "stem/poly.h"

namespace stem::signal {

using keel::as;
using keel::ErrorCode;
using keel::u16;

namespace {

template <typename T>
Error convmtx_impl(ArrayRef<T> h, usize n, bool h_is_col, MutMatRef<T> out) noexcept {
    const usize nh = h.size();
    const usize out_rows = h_is_col ? (n + nh - 1u) : n;
    const usize out_cols = h_is_col ? n : (n + nh - 1u);
    if (nh == 0u || n == 0u || out.rows() != out_rows || out.cols() != out_cols) {
        return ErrorCode::InvalidArgument;
    }
    T* dst = out.data();
    keel::zero_n(dst, out_rows * out_cols);
    const T* src = h.data();
    if (h_is_col) {
        for (usize col = 0u; col < n; ++col) {
            for (usize i = 0u; i < nh; ++i) {
                dst[(col + i) + col * out_rows] = src[i];
            }
        }
    } else {
        for (usize row = 0u; row < n; ++row) {
            for (usize i = 0u; i < nh; ++i) {
                dst[row + (row + i) * out_rows] = src[i];
            }
        }
    }
    return Error::ok();
}

usize bit_reverse_index(usize v, usize bits) noexcept {
    usize r = 0u;
    for (usize i = 0u; i < bits; ++i) {
        r = (r << 1u) | (v & 1u);
        v >>= 1u;
    }
    return r;
}

template <typename T>
Error bitrevorder_impl(ArrayRef<T> in, MutArrayRef<T> out) noexcept {
    const usize n = in.size();
    if (out.size() != n || n == 0u || (n & (n - 1u)) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    usize bits = 0u;
    for (usize v = n; v > 1u; v >>= 1u) {
        ++bits;
    }
    const T* src = in.data();
    T* dst = out.data();
    for (usize i = 0u; i < n; ++i) {
        dst[bit_reverse_index(i, bits)] = src[i];
    }
    return Error::ok();
}

template <typename T>
Error bitrevorder_slices_impl(ArrayRef<T> in, usize slice_len, MutArrayRef<T> out) noexcept {
    const usize total = in.size();
    if (slice_len == 0u || (slice_len & (slice_len - 1u)) != 0u || out.size() != total ||
        (total % slice_len) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_slices = total / slice_len;
    for (usize s = 0u; s < n_slices; ++s) {
        KEEL_TRY(bitrevorder_impl(in.slice(s * slice_len, slice_len),
                                 out.slice(s * slice_len, slice_len)));
    }
    return Error::ok();
}

template <typename T>
Error goertzel_bno_impl(ArrayRef<T> x, usize b_inner, usize sig_len, usize o_outer,
                        ArrayRef<f64> ind_1based, MutArrayRef<c64> out, Allocator* alloc) {
    const usize m = ind_1based.size();
    const usize total_in = b_inner * sig_len * o_outer;
    const usize total_out = b_inner * m * o_outer;
    if (x.size() < total_in || out.size() < total_out) {
        return ErrorCode::InvalidArgument;
    }
    if (total_in == 0u || m == 0u) {
        return Error::ok();
    }
    if (b_inner <= 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            KEEL_TRY(goertzel(x.slice(o * sig_len, sig_len), ind_1based,
                              out.slice(o * m, m)));
        }
        return Error::ok();
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> in_fib(sig_len, T{}, scratch.allocator());
    Array<c64> out_fib(m, c64(0.0, 0.0), scratch.allocator());
    for (usize o = 0u; o < o_outer; ++o) {
        const usize in_base = o * sig_len * b_inner;
        const usize out_base = o * m * b_inner;
        for (usize b_idx = 0u; b_idx < b_inner; ++b_idx) {
            for (usize k = 0u; k < sig_len; ++k) {
                in_fib[k] = x[in_base + k * b_inner + b_idx];
            }
            KEEL_TRY(goertzel(in_fib.as_ref(), ind_1based, out_fib.as_mut_ref()));
            for (usize j = 0u; j < m; ++j) {
                out[out_base + j * b_inner + b_idx] = out_fib[j];
            }
        }
    }
    return Error::ok();
}

template <typename T>
Error downsample_cols_impl(MatRef<T> x, usize n, usize phase, MutMatRef<T> out) noexcept {
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize out_rows = out.rows();
    if (n == 0u || phase >= n || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const T* xd = x.data();
    T* od = out.data();
    for (usize c = 0u; c < cols; ++c) {
        for (usize i = 0u; i < out_rows; ++i) {
            od[c * out_rows + i] = xd[c * rows + phase + i * n];
        }
    }
    return Error::ok();
}

template <typename T>
Error upsample_cols_impl(MatRef<T> x, usize n, usize phase, MutMatRef<T> out) noexcept {
    const usize rows = x.rows();
    const usize cols = x.cols();
    const usize out_rows = rows * n;
    if (n == 0u || phase >= n || out.rows() != out_rows || out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const T* xd = x.data();
    T* od = out.data();
    keel::zero_n(od, out_rows * cols);
    for (usize c = 0u; c < cols; ++c) {
        for (usize i = 0u; i < rows; ++i) {
            od[c * out_rows + phase + i * n] = xd[c * rows + i];
        }
    }
    return Error::ok();
}

template <typename T>
void db_transform_mag_real(ArrayRef<T> x, MutArrayRef<f64> out, f64 (*fn)(f64)) noexcept {
    const usize n = keel::min(x.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        if constexpr (keel::IsSame<T, c64>) {
            out[i] = fn(keel::abs(x[i]));
        } else {
            out[i] = fn(x[i]);
        }
    }
}

f64 floor_clip(f64 v, f64 lo, f64 hi) noexcept {
    f64 fv = keel::floor(v);
    if (fv < lo) {
        fv = lo;
    }
    if (fv > hi) {
        fv = hi;
    }
    return fv;
}

f64 max_root_modulus(ArrayRef<f64> coeffs, Allocator* alloc) {
    if (coeffs.size() < 2u) {
        return 0.0;
    }
    auto roots_res = stem::poly::roots(coeffs, alloc);
    if (!roots_res.is_ok()) {
        return 0.0;
    }
    return max_abs_c64(roots_res->as_ref());
}

template <typename MatT, typename InstFn>
Error inst_metric_batch_impl(MatRef<MatT> x, const PspectrumOptions& opts,
                             Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                             InstFn inst_fn, Allocator* alloc) {
    const usize n = x.rows();
    const usize n_ch = x.cols();
    if (n == 0u || n_ch == 0u) {
        out_flat.clear();
        t_out.clear();
        if (n_t_out) {
            *n_t_out = 0u;
        }
        return Error::ok();
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    usize n_t = 0u;
    for (usize ch = 0u; ch < n_ch; ++ch) {
        MatRef<MatT> col(ArrayRef<MatT>(x.data() + ch * n, n), n, 1u);
        KEEL_TRY_ASSIGN(const PspectrumResult spec, pspectrum(col, opts, scratch.allocator()));
        const usize n_f = spec.n_freq;
        const usize nt_cur = spec.n_cols;
        if (ch == 0u) {
            n_t = nt_cur;
            out_flat = Array<f64>(n_t * n_ch, 0.0, alloc);
            t_out = spec.t.clone(alloc);
        }
        if (n_f > 0u && nt_cur > 0u) {
            const usize copy_nt = keel::min(n_t, nt_cur);
            KEEL_TRY(inst_fn(
                MatRef<f64>(spec.p.as_ref(), n_f, nt_cur),
                spec.f.as_ref(),
                MutArrayRef<f64>(out_flat.data() + ch * n_t, copy_nt)));
        }
    }
    if (n_t_out) {
        *n_t_out = n_t;
    }
    return Error::ok();
}

} // namespace

Error convmtx(ArrayRef<u8> h, usize n, bool h_is_col, MutMatRef<u8> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}
Error convmtx(ArrayRef<u16> h, usize n, bool h_is_col, MutMatRef<u16> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}
Error convmtx(ArrayRef<u32> h, usize n, bool h_is_col, MutMatRef<u32> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}
Error convmtx(ArrayRef<f64> h, usize n, bool h_is_col, MutMatRef<f64> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}
Error convmtx(ArrayRef<c64> h, usize n, bool h_is_col, MutMatRef<c64> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}
Error convmtx(ArrayRef<i64> h, usize n, bool h_is_col, MutMatRef<i64> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}
Error convmtx(ArrayRef<u64> h, usize n, bool h_is_col, MutMatRef<u64> out) noexcept {
    return convmtx_impl(h, n, h_is_col, out);
}

Error bitrevorder_elems(ArrayRef<u8> in, MutArrayRef<u8> out) noexcept {
    return bitrevorder_impl(in, out);
}
Error bitrevorder_elems(ArrayRef<u16> in, MutArrayRef<u16> out) noexcept {
    return bitrevorder_impl(in, out);
}
Error bitrevorder_elems(ArrayRef<u32> in, MutArrayRef<u32> out) noexcept {
    return bitrevorder_impl(in, out);
}
Error bitrevorder_elems(ArrayRef<u64> in, MutArrayRef<u64> out) noexcept {
    return bitrevorder_impl(in, out);
}
Error bitrevorder_elems(ArrayRef<c64> in, MutArrayRef<c64> out) noexcept {
    return bitrevorder_impl(in, out);
}

Error bitrevorder_slices(ArrayRef<u8> in, usize slice_len, MutArrayRef<u8> out) noexcept {
    return bitrevorder_slices_impl(in, slice_len, out);
}
Error bitrevorder_slices(ArrayRef<u16> in, usize slice_len, MutArrayRef<u16> out) noexcept {
    return bitrevorder_slices_impl(in, slice_len, out);
}
Error bitrevorder_slices(ArrayRef<u32> in, usize slice_len, MutArrayRef<u32> out) noexcept {
    return bitrevorder_slices_impl(in, slice_len, out);
}
Error bitrevorder_slices(ArrayRef<u64> in, usize slice_len, MutArrayRef<u64> out) noexcept {
    return bitrevorder_slices_impl(in, slice_len, out);
}
Error bitrevorder_slices(ArrayRef<c64> in, usize slice_len, MutArrayRef<c64> out) noexcept {
    return bitrevorder_slices_impl(in, slice_len, out);
}

Error downsample_cols(MatRef<u8> x, usize n, usize phase, MutMatRef<u8> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}
Error downsample_cols(MatRef<u16> x, usize n, usize phase, MutMatRef<u16> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}
Error downsample_cols(MatRef<u32> x, usize n, usize phase, MutMatRef<u32> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}
Error downsample_cols(MatRef<f64> x, usize n, usize phase, MutMatRef<f64> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}
Error downsample_cols(MatRef<c64> x, usize n, usize phase, MutMatRef<c64> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}
Error downsample_cols(MatRef<i64> x, usize n, usize phase, MutMatRef<i64> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}
Error downsample_cols(MatRef<u64> x, usize n, usize phase, MutMatRef<u64> out) noexcept {
    return downsample_cols_impl(x, n, phase, out);
}

Error upsample_cols(MatRef<u8> x, usize n, usize phase, MutMatRef<u8> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}
Error upsample_cols(MatRef<u16> x, usize n, usize phase, MutMatRef<u16> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}
Error upsample_cols(MatRef<u32> x, usize n, usize phase, MutMatRef<u32> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}
Error upsample_cols(MatRef<f64> x, usize n, usize phase, MutMatRef<f64> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}
Error upsample_cols(MatRef<c64> x, usize n, usize phase, MutMatRef<c64> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}
Error upsample_cols(MatRef<i64> x, usize n, usize phase, MutMatRef<i64> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}
Error upsample_cols(MatRef<u64> x, usize n, usize phase, MutMatRef<u64> out) noexcept {
    return upsample_cols_impl(x, n, phase, out);
}

void interleave_complex(ArrayRef<f64> re, ArrayRef<f64> im, MutArrayRef<c64> out) noexcept {
    const usize n = keel::min(out.size(), keel::min(re.size(), im.size()));
    for (usize i = 0u; i < n; ++i) {
        out[i] = c64{re[i], im[i]};
    }
}

void deinterleave_complex(ArrayRef<c64> z, MutArrayRef<f64> re, MutArrayRef<f64> im) noexcept {
    const usize n = keel::min(z.size(), keel::min(re.size(), im.size()));
    for (usize i = 0u; i < n; ++i) {
        re[i] = z[i].real();
        im[i] = z[i].imag();
    }
}

Error intfilt_band_spec(usize r, usize n, f64 alpha, Array<f64>& out_f2,
                        Array<f64>& out_m, Allocator* alloc) {
    if (r < 1u || n < 1u || !(alpha > 0.0) || !(alpha <= 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 r_f = as<f64>(r);
    out_f2 = Array<f64>(alloc);
    out_m = Array<f64>(alloc);
    if (alpha == 1.0) {
        out_m = {r_f, r_f, 0.0, 0.0};
        out_f2 = {0.0, 1.0 / r_f, 1.0 / r_f, 1.0};
        return Error::ok();
    }
    const f64 hw = alpha / (2.0 * r_f);
    out_m = {r_f, r_f};
    out_f2 = {0.0, hw * 2.0};
    for (usize k = 1u; as<f64>(k) / r_f <= 0.5 + 1e-9; ++k) {
        const f64 f = as<f64>(k) / r_f;
        out_f2.push_back((f - hw) * 2.0);
        f64 hi = (f + hw) * 2.0;
        if (hi > 1.0) {
            hi = 1.0;
        }
        out_f2.push_back(hi);
        out_m.push_back(0.0);
        out_m.push_back(0.0);
    }
    return Error::ok();
}

bool sos_has_zero_a0(MatRef<f64> sos) noexcept {
    const usize l_rows = sos.rows();
    for (usize s = 0u; s < l_rows; ++s) {
        if (sos.at(s, 3u) == 0.0) {
            return true;
        }
    }
    return false;
}

Error sosfilt_cols(MatRef<f64> sos, MatRef<f64> x, MutMatRef<f64> y, Allocator* alloc) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (y.rows() != rows || y.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const f64* src = x.data();
    f64* dst = y.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(sosfilt(sos, ArrayRef<f64>(src + c * rows, rows),
                         MutArrayRef<f64>(dst + c * rows, rows), alloc));
    }
    return Error::ok();
}

Error sosfilt_bno(MatRef<f64> sos, ArrayRef<f64> x, usize b_inner, usize sig_len, usize o_outer,
                  MutArrayRef<f64> y, Allocator* alloc) {
    const usize total = b_inner * sig_len * o_outer;
    if (x.size() < total || y.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0u || sig_len == 0u) {
        return Error::ok();
    }
    if (b_inner <= 1u) {
        return sosfilt_cols(sos, MatRef<f64>(x.slice(0u, total), sig_len, o_outer),
                            MutMatRef<f64>(y.slice(0u, total), sig_len, o_outer), alloc);
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> in_fib(sig_len, 0.0, scratch.allocator());
    Array<f64> out_fib(sig_len, 0.0, scratch.allocator());
    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * sig_len * b_inner;
        for (usize b_idx = 0u; b_idx < b_inner; ++b_idx) {
            for (usize k = 0u; k < sig_len; ++k) {
                in_fib[k] = x[o_base + k * b_inner + b_idx];
            }
            KEEL_TRY(sosfilt(sos, in_fib.as_ref(), out_fib.as_mut_ref(), scratch.allocator()));
            for (usize k = 0u; k < sig_len; ++k) {
                y[o_base + k * b_inner + b_idx] = out_fib[k];
            }
        }
    }
    return Error::ok();
}

Error sosfiltfilt_cols(MatRef<f64> sos, MatRef<f64> x, MutMatRef<f64> y, Allocator* alloc) {
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (y.rows() != rows || y.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const f64* src = x.data();
    f64* dst = y.data();
    for (usize c = 0u; c < cols; ++c) {
        KEEL_TRY(sosfiltfilt(sos, ArrayRef<f64>(src + c * rows, rows),
                             MutArrayRef<f64>(dst + c * rows, rows), alloc));
    }
    return Error::ok();
}

Error shiftdata_perm(usize dim, usize ndims, Array<i32>& out_perm, Allocator* alloc) {
    if (dim < 1u) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = keel::max(dim, ndims);
    out_perm = Array<i32>(n, 0, alloc);
    out_perm[0] = as<i32>(dim);
    usize k = 1u;
    for (usize i = 1u; i < dim; ++i) {
        out_perm[k++] = as<i32>(i);
    }
    for (usize i = dim + 1u; i <= n; ++i) {
        out_perm[k++] = as<i32>(i);
    }
    return Error::ok();
}

Error validate_perm_vector(ArrayRef<f64> perm, Array<i32>& out_perm, Allocator* alloc) {
    const usize n = perm.size();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<u8> seen(n + 1u, u8{0}, scratch.allocator());
    out_perm = Array<i32>(n, 0, alloc);
    for (usize i = 0u; i < n; ++i) {
        const f64 v = perm[i];
        const f64 vi = keel::floor(v);
        if (v != vi || vi < 1.0 || vi > as<f64>(n)) {
            return ErrorCode::InvalidData;
        }
        const usize idx = as<usize>(vi);
        if (seen[idx] != 0u) {
            return ErrorCode::InvalidData;
        }
        seen[idx] = u8{1};
        out_perm[i] = as<i32>(vi);
    }
    return Error::ok();
}

void uencode_quantize(ArrayRef<f64> u, f64 v, i32 n_bits, bool signed_out,
                      MutArrayRef<f64> out) noexcept {
    const f64 q_val = keel::pow(2.0, as<f64>(n_bits)) - 1.0;
    const f64 t_scale = keel::pow(2.0, as<f64>(n_bits - 1)) / v;
    const f64 sign_min = signed_out ? -keel::pow(2.0, as<f64>(n_bits - 1)) : 0.0;
    const f64 sign_max = signed_out ? (keel::pow(2.0, as<f64>(n_bits - 1)) - 1.0) : q_val;
    const usize n = keel::min(u.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        const f64 scaled = (u[i] + v) * t_scale;
        out[i] = signed_out ? floor_clip(scaled + sign_min, sign_min, sign_max)
                            : floor_clip(scaled, 0.0, q_val);
    }
}

void udecode_values(ArrayRef<f64> u, i32 n_bits, f64 v, bool is_signed, bool wrap,
                    MutArrayRef<f64> out) noexcept {
    const f64 w_off = is_signed ? keel::pow(2.0, as<f64>(n_bits - 1)) : 0.0;
    const f64 t_step = v * keel::pow(2.0, as<f64>(1 - n_bits));
    const f64 upper = is_signed ? (keel::pow(2.0, as<f64>(n_bits - 1)) - 1.0)
                                : (keel::pow(2.0, as<f64>(n_bits)) - 1.0);
    const f64 lower = is_signed ? -keel::pow(2.0, as<f64>(n_bits - 1)) : 0.0;
    const f64 mod2n = keel::pow(2.0, as<f64>(n_bits));
    const usize n = keel::min(u.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        f64 val = u[i];
        if (wrap) {
            f64 m = keel::fmod(val - lower, mod2n);
            if (m < 0.0) {
                m += mod2n;
            }
            val = m + lower;
        } else {
            if (val > upper) {
                val = upper;
            }
            if (val < lower) {
                val = lower;
            }
        }
        out[i] = (val + w_off) * t_step - v;
    }
}

Error validate_fir_bands(ArrayRef<f64> f, ArrayRef<f64> a, ArrayRef<f64> w,
                         bool check_total_width) noexcept {
    const usize fn = f.size();
    if (fn == 0u || fn != a.size() || (fn % 2u) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_bands = fn / 2u;
    if (!w.empty() && w.size() != num_bands) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < fn; ++i) {
        if (f[i] < 0.0 || f[i] > 1.0 || !keel::is_finite(f[i])) {
            return ErrorCode::OutOfRange;
        }
        if (i > 0u && f[i] < f[i - 1u]) {
            return ErrorCode::InvalidData;
        }
    }
    if (check_total_width) {
        f64 total_width = 0.0;
        for (usize k = 0u; k < num_bands; ++k) {
            total_width += f[2u * k + 1u] - f[2u * k];
        }
        if (total_width <= 0.0) {
            return ErrorCode::InvalidData;
        }
    }
    for (usize k = 0u; k < w.size(); ++k) {
        if (!(w[k] > 0.0) || !keel::is_finite(w[k])) {
            return ErrorCode::InvalidData;
        }
    }
    return Error::ok();
}

bool check_freq_edges_nyquist(ArrayRef<f64> f, f64 fs, bool strict_lt) noexcept {
    if (!(fs > 0.0)) {
        return false;
    }
    for (usize i = 0u; i < f.size(); ++i) {
        const f64 norm = f[i] / fs;
        if (strict_lt ? (norm >= 0.5) : (norm > 0.5)) {
            return false;
        }
    }
    return true;
}

Error check_wn_strict_increasing(ArrayRef<f64> wn) noexcept {
    for (usize k = 0u; k < wn.size(); ++k) {
        if (!(wn[k] > 0.0 && wn[k] < 1.0)) {
            return ErrorCode::OutOfRange;
        }
        if (k > 0u && !(wn[k] > wn[k - 1u])) {
            return ErrorCode::InvalidData;
        }
    }
    return Error::ok();
}

bool is_nondecreasing(ArrayRef<f64> f) noexcept {
    for (usize i = 1u; i < f.size(); ++i) {
        if (f[i] < f[i - 1u]) {
            return false;
        }
    }
    return true;
}

bool is_strictly_increasing_finite(ArrayRef<f64> x) noexcept {
    for (usize i = 0u; i < x.size(); ++i) {
        if (!keel::is_finite(x[i])) {
            return false;
        }
        if (i > 0u && x[i] <= x[i - 1u]) {
            return false;
        }
    }
    return true;
}

bool all_positive_finite(ArrayRef<f64> x) noexcept {
    for (usize i = 0u; i < x.size(); ++i) {
        if (!(x[i] > 0.0) || !keel::is_finite(x[i])) {
            return false;
        }
    }
    return true;
}

bool all_in_closed_range(ArrayRef<f64> x, f64 lo, f64 hi) noexcept {
    for (usize i = 0u; i < x.size(); ++i) {
        if (x[i] < lo || x[i] > hi || keel::is_nan(x[i])) {
            return false;
        }
    }
    return true;
}

Error polystab_trim(ArrayRef<f64> a, Array<f64>& out, Allocator* alloc) {
    const usize n = a.size();
    usize lead = 0u;
    while (lead < n && a[lead] == 0.0) {
        ++lead;
    }
    if (lead == n) {
        out = Array<f64>(n, 0.0, alloc);
        return Error::ok();
    }
    const usize m = n - lead;
    out = Array<f64>(m, 0.0, alloc);
    return polystab(a.slice(lead, m), out.as_mut_ref(), alloc);
}

Error polystab_trim(ArrayRef<c64> a, Array<c64>& out, Allocator* alloc) {
    const usize n = a.size();
    usize lead = 0u;
    while (lead < n && a[lead] == c64{0.0, 0.0}) {
        ++lead;
    }
    if (lead == n) {
        out = Array<c64>(n, c64{0.0, 0.0}, alloc);
        return Error::ok();
    }
    const usize m = n - lead;
    out = Array<c64>(m, c64{0.0, 0.0}, alloc);
    return polystab(a.slice(lead, m), out.as_mut_ref(), alloc);
}

static Array<f64> trim_trailing_impl(ArrayRef<f64> p, f64 tol, Allocator* alloc) {
    Array<f64> v(p.size(), 0.0, alloc);
    if (!p.empty()) {
        keel::copy_n(p.data(), p.size(), v.data());
    }
    while (v.size() > 1u && keel::abs(v.back()) <= tol) {
        v.pop_back();
    }
    return v;
}

Error trim_trailing_zeros(ArrayRef<f64> p, f64 tol, Array<f64>& out, Allocator* alloc) {
    out = trim_trailing_impl(p, tol, alloc);
    return Error::ok();
}

bool is_trivial_den(ArrayRef<f64> a, f64 tol) noexcept {
    if (a.empty()) {
        return true;
    }
    if (keel::abs(a[0] - 1.0) > tol) {
        return false;
    }
    for (usize i = 1u; i < a.size(); ++i) {
        if (keel::abs(a[i]) > tol) {
            return false;
        }
    }
    return true;
}

f64 max_abs_f64(ArrayRef<f64> x) noexcept {
    f64 mx = 0.0;
    for (usize i = 0u; i < x.size(); ++i) {
        mx = keel::max(mx, keel::abs(x[i]));
    }
    return mx;
}

f64 max_abs_c64(ArrayRef<c64> x) noexcept {
    f64 mx = 0.0;
    for (usize i = 0u; i < x.size(); ++i) {
        mx = keel::max(mx, keel::abs(x[i]));
    }
    return mx;
}

Result<bool> is_stable_den(ArrayRef<f64> a, Allocator* alloc) {
    if (is_trivial_den(a)) {
        return true;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    return max_root_modulus(a, scratch.allocator()) < 1.0 - 1e-9;
}

Result<bool> is_stable_sos(MatRef<f64> sos, Allocator* alloc) {
    if (sos.empty() || sos.cols() != 6u) {
        return ErrorCode::InvalidArgument;
    }
    const usize l_rows = sos.rows();
    const f64* sd = sos.data();
    for (usize s = 0u; s < l_rows; ++s) {
        const f64 a_sec[3] = {sd[s + 3u * l_rows], sd[s + 4u * l_rows], sd[s + 5u * l_rows]};
        if (keel::abs(a_sec[0]) < 1e-15) {
            return false;
        }
        KEEL_TRY_ASSIGN(const bool ok, is_stable_den(ArrayRef<f64>(a_sec, 3u), alloc));
        if (!ok) {
            return false;
        }
    }
    return true;
}

Result<bool> is_stable_ctf(MatRef<f64> den, Allocator* alloc) {
    const usize k_rows = den.rows();
    const usize q_cols = den.cols();
    if (k_rows == 0u || q_cols == 0u) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> a_row(q_cols, 0.0, scratch.allocator());
    const f64* dd = den.data();
    for (usize s = 0u; s < k_rows; ++s) {
        for (usize j = 0u; j < q_cols; ++j) {
            a_row[j] = dd[s + j * k_rows];
        }
        if (keel::abs(a_row[0]) < 1e-15) {
            return false;
        }
        KEEL_TRY_ASSIGN(const bool ok, is_stable_den(a_row.as_ref(), scratch.allocator()));
        if (!ok) {
            return false;
        }
    }
    return true;
}

Result<bool> is_minphase_tf(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const bool stable, is_stable_den(a, alloc));
    if (!stable) {
        return false;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    return max_root_modulus(b, scratch.allocator()) < 1.0 - 1e-9;
}

Result<bool> is_maxphase_tf(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc) {
    if (b.size() < 2u) {
        return false;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> coeffs = trim_trailing_impl(b, 1e-12, scratch.allocator());
    if (coeffs.size() < 2u) {
        return false;
    }
    keel::reverse(coeffs.begin(), coeffs.end());
    if (max_root_modulus(coeffs.as_ref(), scratch.allocator()) >= 1.0 - 1e-9) {
        return false;
    }
    return is_stable_den(a, scratch.allocator());
}

static bool is_symmetric_slice(ArrayRef<f64> v, f64 scale, f64 tol) noexcept {
    const usize n = v.size();
    for (usize i = 0u; i < n / 2u; ++i) {
        if (keel::abs(v[i] - scale * v[n - 1u - i]) > tol * (1.0 + keel::abs(v[i]))) {
            return false;
        }
    }
    return true;
}

bool is_linphase_coeffs(ArrayRef<f64> b, f64 tol) noexcept {
    if (b.size() <= 1u) {
        return true;
    }
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const Array<f64> v = trim_trailing_impl(b, tol, scratch.allocator());
    if (v.size() <= 1u) {
        return true;
    }
    return is_symmetric_slice(v.as_ref(), 1.0, tol) ||
           is_symmetric_slice(v.as_ref(), -1.0, tol);
}

bool is_allpass_coeffs(ArrayRef<f64> b, ArrayRef<f64> a, f64 tol) noexcept {
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    const Array<f64> bv = trim_trailing_impl(b, 1e-12, scratch.allocator());
    const Array<f64> av = trim_trailing_impl(a, 1e-12, scratch.allocator());
    if (bv.size() != av.size() || bv.empty() || keel::abs(bv.back()) < 1e-12) {
        return false;
    }
    const f64 scale = av.front() / bv.back();
    for (usize i = 0u; i < bv.size(); ++i) {
        const f64 expected = scale * bv[bv.size() - 1u - i];
        if (keel::abs(av[i] - expected) > tol * (1.0 + keel::abs(av[i]))) {
            return false;
        }
    }
    return true;
}

bool is_allpass_coeffs(ArrayRef<c64> b, ArrayRef<c64> a, f64 tol) noexcept {
    usize bn = b.size();
    while (bn > 1u && keel::abs(b[bn - 1u]) <= 1e-12) --bn;
    usize an = a.size();
    while (an > 1u && keel::abs(a[an - 1u]) <= 1e-12) --an;
    if (bn == 0u || bn != an || keel::abs(b[bn - 1u]) < 1e-12) {
        return false;
    }
    const c64 scale = a[0] / keel::conj(b[bn - 1u]);
    for (usize i = 0u; i < bn; ++i) {
        const c64 expected = scale * keel::conj(b[bn - 1u - i]);
        if (keel::abs(a[i] - expected) > tol * (1.0 + keel::abs(a[i]))) {
            return false;
        }
    }
    return true;
}

static usize effective_poly_order_len(ArrayRef<f64> p, f64 tol) noexcept {
    usize n = p.size();
    while (n > 1u && keel::abs(p[n - 1u]) <= tol) {
        --n;
    }
    return n;
}

usize filtord_sos(MatRef<f64> sos, f64 tol) noexcept {
    if (sos.empty() || sos.cols() != 6u) {
        return 0u;
    }
    const usize l_rows = sos.rows();
    const f64* sd = sos.data();
    usize ord = 0u;
    for (usize s = 0u; s < l_rows; ++s) {
        const f64 bs[3] = {sd[s + 0u * l_rows], sd[s + 1u * l_rows], sd[s + 2u * l_rows]};
        const f64 as_r[3] = {sd[s + 3u * l_rows], sd[s + 4u * l_rows], sd[s + 5u * l_rows]};
        const usize nb = effective_poly_order_len(ArrayRef<f64>(bs, 3u), tol);
        const usize na = effective_poly_order_len(ArrayRef<f64>(as_r, 3u), tol);
        const usize m = keel::max(nb, na);
        if (m > 0u) ord += m - 1u;
    }
    return ord;
}

usize filtord_ctf(MatRef<f64> num, MatRef<f64> den, f64 tol) noexcept {
    const usize k_num = num.rows();
    const usize k_den = den.rows();
    const usize k_sec = keel::max(k_num, k_den);
    if (k_sec == 0u || num.cols() == 0u || den.cols() == 0u) {
        return 0u;
    }
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    Array<f64> b_row(num.cols(), 0.0, scratch.allocator());
    Array<f64> a_row(den.cols(), 0.0, scratch.allocator());
    usize ord = 0u;
    for (usize s = 0u; s < k_sec; ++s) {
        const usize rn = keel::min(s, k_num - 1u);
        const usize rd = keel::min(s, k_den - 1u);
        for (usize j = 0u; j < num.cols(); ++j) b_row[j] = num.data()[rn + j * k_num];
        for (usize j = 0u; j < den.cols(); ++j) a_row[j] = den.data()[rd + j * k_den];
        const usize nb = effective_poly_order_len(b_row.as_ref(), tol);
        const usize na = effective_poly_order_len(a_row.as_ref(), tol);
        const usize m = keel::max(nb, na);
        if (m > 0u) ord += m - 1u;
    }
    return ord;
}

static void extract_ctf_row(MatRef<f64> m, usize row_idx, Array<f64>& out) {
    const usize rows = m.rows();
    const usize cols = m.cols();
    out.resize(cols);
    const f64* ptr = m.data();
    if (rows == 1u) {
        keel::copy_n(ptr, cols, out.data());
    } else {
        for (usize k = 0u; k < cols; ++k) {
            out[k] = ptr[row_idx + k * rows];
        }
    }
}

Result<ZpkResult> ctf2zp(MatRef<f64> num, MatRef<f64> den, ArrayRef<f64> sv, Allocator* alloc) {
    const usize k_num = num.rows();
    const usize k_den = den.rows();
    const usize k_sec = keel::max(k_num, k_den);
    if (k_sec == 0u || num.cols() == 0u || den.cols() == 0u) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    ZpkResult out(alloc);
    f64 gain_accum = 1.0;
    Array<f64> b_row(scratch.allocator());
    Array<f64> a_row(scratch.allocator());

    for (usize i = 0u; i < k_sec; ++i) {
        extract_ctf_row(num, keel::min(i, k_num - 1u), b_row);
        extract_ctf_row(den, keel::min(i, k_den - 1u), a_row);
        if (keel::abs(a_row[0]) < 1e-15) {
            return ErrorCode::InvalidData;
        }
        const usize q_sec = keel::max(b_row.size(), a_row.size());
        if (b_row.size() < q_sec) b_row.resize(q_sec, 0.0);
        if (a_row.size() < q_sec) a_row.resize(q_sec, 0.0);
        const f64 b0 = b_row[0];
        const f64 a0 = a_row[0];
        usize b_lead = 0u;
        while (b_lead + 1u < b_row.size() && b_row[b_lead] == 0.0) {
            ++b_lead;
        }
        if (b_row.size() - b_lead >= 2u && b_row[b_lead] != 0.0) {
            KEEL_TRY_ASSIGN(const Array<c64> zr,
                            stem::poly::roots(ArrayRef<f64>(b_row.data() + b_lead, b_row.size() - b_lead),
                                              scratch.allocator()));
            for (usize k = 0u; k < zr.size(); ++k) {
                out.z.push_back(zr[k]);
            }
            gain_accum *= b_row[b_lead] / a0;
        } else {
            gain_accum *= b0 / a0;
        }
        if (a_row.size() >= 2u) {
            KEEL_TRY_ASSIGN(const Array<c64> pr,
                            stem::poly::roots(a_row.as_ref(), scratch.allocator()));
            for (usize k = 0u; k < pr.size(); ++k) {
                out.p.push_back(pr[k]);
            }
        }
    }
    gain_accum *= product_f64(sv);
    out.k = gain_accum;
    return out;
}

f64 product_f64(ArrayRef<f64> x) noexcept {
    f64 prod = 1.0;
    for (usize i = 0u; i < x.size(); ++i) {
        prod *= x[i];
    }
    return prod;
}

void pack_sos_row(ArrayRef<f64> b, ArrayRef<f64> a, usize row_idx, MutMatRef<f64> sos) noexcept {
    const usize out_rows = sos.rows();
    if (row_idx >= out_rows || sos.cols() < 6u) {
        return;
    }
    f64* sd = sos.data();
    const usize nb = keel::min<usize>(b.size(), 3u);
    const usize na = keel::min<usize>(a.size(), 3u);
    for (usize k = 0u; k < nb; ++k) {
        sd[row_idx + k * out_rows] = b[k];
    }
    for (usize k = 0u; k < na; ++k) {
        sd[row_idx + (3u + k) * out_rows] = a[k];
    }
}

Error medfilt1_cols(MatRef<f64> x, usize k, bool zeropad, MutMatRef<f64> out, Allocator* alloc) {
    const usize r = x.rows();
    const usize c = x.cols();
    if (out.rows() != r || out.cols() != c) {
        return ErrorCode::InvalidArgument;
    }
    const f64* src = x.data();
    f64* dst = out.data();
    for (usize col = 0u; col < c; ++col) {
        KEEL_TRY(medfilt1(ArrayRef<f64>(src + col * r, r), k, zeropad,
                          MutArrayRef<f64>(dst + col * r, r), alloc));
    }
    return Error::ok();
}

Error medfilt1_bno(ArrayRef<f64> x, usize b_inner, usize sig_len, usize o_outer, usize k,
                   bool zeropad, bool omitnan, MutArrayRef<f64> out, Allocator* alloc) {
    const usize total = b_inner * sig_len * o_outer;
    if (x.size() < total || out.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0u || sig_len == 0u) {
        return Error::ok();
    }
    if (b_inner <= 1u) {
        const f64* src = x.data();
        f64* dst = out.data();
        for (usize o = 0u; o < o_outer; ++o) {
            KEEL_TRY(medfilt1(ArrayRef<f64>(src + o * sig_len, sig_len), k, zeropad, omitnan,
                              MutArrayRef<f64>(dst + o * sig_len, sig_len), alloc));
        }
        return Error::ok();
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> in_fib(sig_len, 0.0, scratch.allocator());
    Array<f64> out_fib(sig_len, 0.0, scratch.allocator());
    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * sig_len * b_inner;
        for (usize b_idx = 0u; b_idx < b_inner; ++b_idx) {
            for (usize i = 0u; i < sig_len; ++i) {
                in_fib[i] = x[o_base + i * b_inner + b_idx];
            }
            KEEL_TRY(medfilt1(in_fib.as_ref(), k, zeropad, omitnan, out_fib.as_mut_ref(),
                              scratch.allocator()));
            for (usize i = 0u; i < sig_len; ++i) {
                out[o_base + i * b_inner + b_idx] = out_fib[i];
            }
        }
    }
    return Error::ok();
}

Error fillgaps_cols(MatRef<f64> x, usize maxlen, usize order, MutMatRef<f64> out, Allocator* alloc) {
    const usize r = x.rows();
    const usize c = x.cols();
    if (out.rows() != r || out.cols() != c) {
        return ErrorCode::InvalidArgument;
    }
    const f64* src = x.data();
    f64* dst = out.data();
    for (usize col = 0u; col < c; ++col) {
        KEEL_TRY(fillgaps(ArrayRef<f64>(src + col * r, r), maxlen, order,
                          MutArrayRef<f64>(dst + col * r, r), alloc));
    }
    return Error::ok();
}

Error fillgaps_cols(MatRef<c64> x, usize maxlen, usize order, MutMatRef<c64> out, Allocator* alloc) {
    const usize r = x.rows();
    const usize c = x.cols();
    if (out.rows() != r || out.cols() != c) {
        return ErrorCode::InvalidArgument;
    }
    const c64* src = x.data();
    c64* dst = out.data();
    for (usize col = 0u; col < c; ++col) {
        KEEL_TRY(fillgaps(ArrayRef<c64>(src + col * r, r), maxlen, order,
                          MutArrayRef<c64>(dst + col * r, r), alloc));
    }
    return Error::ok();
}

Error sgolayfilt_batch(MatRef<f64> x, i32 order, i32 framelen, ArrayRef<f64> weights,
                       i32 dim, MutMatRef<f64> out, Allocator* alloc) {
    const usize r = x.rows();
    const usize c = x.cols();
    if (out.rows() != r || out.cols() != c) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const f64* src = x.data();
    f64* dst = out.data();
    if (dim == 1) {
        for (usize col = 0u; col < c; ++col) {
            const ArrayRef<f64> xs(src + col * r, r);
            const MutArrayRef<f64> ys(dst + col * r, r);
            KEEL_TRY(weights.empty()
                         ? sgolayfilt(xs, order, framelen, ys, scratch.allocator())
                         : sgolayfilt(xs, order, framelen, weights, ys, scratch.allocator()));
        }
        return Error::ok();
    }
    Array<f64> rbuf(c, 0.0, scratch.allocator());
    Array<f64> obuf(c, 0.0, scratch.allocator());
    for (usize row = 0u; row < r; ++row) {
        for (usize col = 0u; col < c; ++col) {
            rbuf[col] = src[row + col * r];
        }
        KEEL_TRY(weights.empty()
                     ? sgolayfilt(rbuf.as_ref(), order, framelen, obuf.as_mut_ref(), scratch.allocator())
                     : sgolayfilt(rbuf.as_ref(), order, framelen, weights, obuf.as_mut_ref(), scratch.allocator()));
        for (usize col = 0u; col < c; ++col) {
            dst[row + col * r] = obuf[col];
        }
    }
    return Error::ok();
}

Error dct_batch(MatRef<f64> x, usize n_out, i32 dim, DctType type, bool inverse,
                MutMatRef<f64> out, Allocator* alloc) {
    const usize r = x.rows();
    const usize c = x.cols();
    const usize n_native = (dim == 1) ? r : c;
    const usize n_lines = (dim == 1) ? c : r;
    const usize expected_r = (dim == 1) ? n_out : r;
    const usize expected_c = (dim == 1) ? c : n_out;
    if (out.rows() != expected_r || out.cols() != expected_c || n_out == 0u) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> in_buf(n_out, 0.0, scratch.allocator());
    Array<f64> out_buf(n_out, 0.0, scratch.allocator());
    const usize copy_n = keel::min(n_out, n_native);
    const f64* src = x.data();
    f64* dst = out.data();

    for (usize line = 0u; line < n_lines; ++line) {
        if (dim == 1) {
            keel::copy_n(src + line * r, copy_n, in_buf.data());
        } else {
            for (usize i = 0u; i < copy_n; ++i) {
                in_buf[i] = src[line + i * r];
            }
        }
        if (copy_n < n_out) {
            keel::zero_n(in_buf.data() + copy_n, n_out - copy_n);
        }
        if (inverse) {
            KEEL_TRY(idct(in_buf.as_ref(), type, out_buf.as_mut_ref(), scratch.allocator()));
        } else {
            KEEL_TRY(dct(in_buf.as_ref(), type, out_buf.as_mut_ref(), scratch.allocator()));
        }
        if (dim == 1) {
            keel::copy_n(out_buf.data(), n_out, dst + line * n_out);
        } else {
            for (usize i = 0u; i < n_out; ++i) {
                dst[line + i * r] = out_buf[i];
            }
        }
    }
    return Error::ok();
}

Error goertzel(ArrayRef<f64> x, ArrayRef<f64> ind_1based, MutArrayRef<c64> out) noexcept {
    const usize m = ind_1based.size();
    if (out.size() != m) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0u; k < m; ++k) {
        out[k] = goertzel_bin(x, ind_1based[k] - 1.0);
    }
    return Error::ok();
}

Error goertzel(ArrayRef<c64> x, ArrayRef<f64> ind_1based, MutArrayRef<c64> out) noexcept {
    const usize m = ind_1based.size();
    if (out.size() != m) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0u; k < m; ++k) {
        out[k] = goertzel_bin(x, ind_1based[k] - 1.0);
    }
    return Error::ok();
}

Error goertzel_bno(ArrayRef<f64> x, usize b_inner, usize sig_len, usize o_outer,
                   ArrayRef<f64> ind_1based, MutArrayRef<c64> out, Allocator* alloc) {
    return goertzel_bno_impl(x, b_inner, sig_len, o_outer, ind_1based, out, alloc);
}

Error goertzel_bno(ArrayRef<c64> x, usize b_inner, usize sig_len, usize o_outer,
                   ArrayRef<f64> ind_1based, MutArrayRef<c64> out, Allocator* alloc) {
    return goertzel_bno_impl(x, b_inner, sig_len, o_outer, ind_1based, out, alloc);
}

void copy_row0(MatRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize cols = x.cols();
    if (x.rows() == 0u || out.size() < cols) return;
    const f64* p = x.data();
    const usize rows = x.rows();
    for (usize c = 0u; c < cols; ++c) out[c] = p[c * rows];
}

void copy_row0(MatRef<c64> x, MutArrayRef<c64> out) noexcept {
    const usize cols = x.cols();
    if (x.rows() == 0u || out.size() < cols) return;
    const c64* p = x.data();
    const usize rows = x.rows();
    for (usize c = 0u; c < cols; ++c) out[c] = p[c * rows];
}

Error hilbert_slices(ArrayRef<f64> real_all, usize slice_len, usize fft_len,
                     usize n_slices, MutArrayRef<c64> out, Allocator* alloc) {
    if (slice_len == 0u || fft_len == 0u || n_slices == 0u ||
        real_all.size() < slice_len * n_slices || out.size() < fft_len * n_slices) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> slice_in(fft_len, 0.0, scratch.allocator());
    const usize copy_len = keel::min(slice_len, fft_len);
    for (usize s = 0u; s < n_slices; ++s) {
        keel::copy_n(real_all.data() + s * slice_len, copy_len, slice_in.data());
        if (copy_len < fft_len) {
            keel::zero_n(slice_in.data() + copy_len, fft_len - copy_len);
        }
        KEEL_TRY(hilbert(slice_in.as_ref(), MutArrayRef<c64>(out.data() + s * fft_len, fft_len),
                         scratch.allocator()));
    }
    return Error::ok();
}

void db_voltage(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return 20.0 * keel::log10(v); });
}
void db_voltage(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return 20.0 * keel::log10(v); });
}
void db_power(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return 10.0 * keel::log10(v); });
}
void db_power(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return 10.0 * keel::log10(v); });
}
void db2mag(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return keel::pow(10.0, v / 20.0); });
}
void db2mag(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return keel::pow(10.0, v / 20.0); });
}
void mag2db(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    db_voltage(x, out);
}
void mag2db(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    db_voltage(x, out);
}
void db2pow(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return keel::pow(10.0, v / 10.0); });
}
void db2pow(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    db_transform_mag_real(x, out, [](f64 v) { return keel::pow(10.0, v / 10.0); });
}
void pow2db(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    db_power(x, out);
}
void pow2db(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    db_power(x, out);
}

f64 slice_rms(ArrayRef<f64> x) noexcept {
    if (x.empty()) {
        return Limits<f64>::quiet_nan();
    }
    return keel::sqrt(sum_squares(x) / as<f64>(x.size()));
}

f64 slice_rssq(ArrayRef<f64> x) noexcept {
    return keel::sqrt(sum_squares(x));
}

f64 slice_peak2peak(ArrayRef<f64> x) noexcept {
    if (x.empty()) {
        return Limits<f64>::quiet_nan();
    }
    f64 mn = x[0];
    f64 mx = x[0];
    for (usize i = 0u; i < x.size(); ++i) {
        const f64 v = x[i];
        if (keel::is_nan(v)) {
            return Limits<f64>::quiet_nan();
        }
        if (v < mn) {
            mn = v;
        }
        if (v > mx) {
            mx = v;
        }
    }
    return mx - mn;
}

f64 slice_peak2rms(ArrayRef<f64> x) noexcept {
    if (x.empty()) {
        return Limits<f64>::quiet_nan();
    }
    f64 s = 0.0;
    f64 peak = 0.0;
    for (usize i = 0u; i < x.size(); ++i) {
        const f64 a = keel::abs(x[i]);
        s += a * a;
        if (a > peak) {
            peak = a;
        }
    }
    const f64 r = keel::sqrt(s / as<f64>(x.size()));
    if (r == 0.0) {
        return Limits<f64>::infinity();
    }
    return peak / r;
}

usize seqperiod(ArrayRef<f64> x, f64 tol) noexcept {
    const usize n = x.size();
    if (n == 0u) {
        return 0u;
    }
    for (usize d = 1u; d <= n; ++d) {
        bool ok = true;
        for (usize i = d; i < n; ++i) {
            if (keel::abs(x[i] - x[i % d]) > tol) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return d;
        }
    }
    return n;
}

bool has_negative(ArrayRef<f64> x) noexcept {
    for (usize i = 0u; i < x.size(); ++i) {
        if (x[i] < 0.0) return true;
    }
    return false;
}

void complex_abs(ArrayRef<c64> x, MutArrayRef<f64> out) noexcept {
    const usize n = keel::min(x.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        out[i] = keel::abs(x[i]);
    }
}

Error seqperiod_cols(MatRef<f64> x, f64 tol, MutArrayRef<f64> p_out, MutArrayRef<f64> num_out) noexcept {
    const usize m = x.rows();
    const usize c = x.cols();
    if (p_out.size() < c || num_out.size() < c) return ErrorCode::InvalidArgument;
    for (usize col = 0u; col < c; ++col) {
        const ArrayRef<f64> slice(x.data() + col * m, m);
        const usize p = (m == 0u) ? 0u : seqperiod(slice, tol);
        p_out[col] = as<f64>(p);
        num_out[col] = (p > 0u) ? (as<f64>(m) / as<f64>(p)) : 0.0;
    }
    return Error::ok();
}

Error zerocrossrate_cols(MatRef<f64> x, const ZeroCrossRateOptions& opts, MutMatRef<f64> rate_out,
                         MutMatRef<f64> count_out, Allocator* alloc) {
    const usize m = x.rows();
    const usize cols = x.cols();
    if (m == 0u || cols == 0u) return Error::ok();
    if (!keel::is_finite(opts.level) || !keel::is_finite(opts.threshold) || opts.threshold < 0.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize w = (opts.window_length == 0u) ? m : opts.window_length;
    const usize ov = opts.overlap_length;
    if (w == 0u || w > m || ov >= w) return ErrorCode::InvalidArgument;
    if (!opts.initial_state.empty() && opts.initial_state.size() != 1u &&
        opts.initial_state.size() != cols) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0u; i < opts.initial_state.size(); ++i) {
        if (!keel::is_finite(opts.initial_state[i])) return ErrorCode::InvalidArgument;
    }
    const usize hop = w - ov;
    const usize frames = (m - w) / hop + 1u;
    if (rate_out.rows() != frames || rate_out.cols() != cols ||
        count_out.rows() != frames || count_out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<i32> sgn(m + 1u, 0, scratch.allocator());
    Array<f64> zc(m, 0.0, scratch.allocator());
    const f64* xp = x.data();
    f64* rp = rate_out.data();
    f64* cp = count_out.data();

    for (usize c = 0u; c < cols; ++c) {
        const f64 init_c = opts.initial_state.empty()
            ? 0.0
            : (opts.initial_state.size() == 1u ? opts.initial_state[0] : opts.initial_state[c]);
        auto to_sgn = [&](f64 val) noexcept -> i32 {
            const f64 d = val - opts.level;
            if (keel::abs(d) <= opts.threshold) return 0;
            return (d > 0.0) ? 1 : -1;
        };
        sgn[0] = to_sgn(init_c);
        for (usize i = 0u; i < m; ++i) sgn[i + 1u] = to_sgn(xp[c * m + i]);

        if (opts.method == ZeroCrossMethod::Difference) {
            for (usize i = 0u; i < m; ++i) {
                const i32 d = sgn[i + 1u] - sgn[i];
                if (opts.edge == ZeroCrossEdge::Both) {
                    zc[i] = 0.5 * as<f64>(d >= 0 ? d : -d);
                } else if (opts.edge == ZeroCrossEdge::Rising) {
                    zc[i] = (d > 0) ? (0.5 * as<f64>(d)) : 0.0;
                } else {
                    zc[i] = (d < 0) ? (0.5 * as<f64>(-d)) : 0.0;
                }
            }
        } else {
            i32 prev_nz = sgn[0];
            for (usize i = 0u; i < m; ++i) {
                const i32 cur = sgn[i + 1u];
                f64 hit = 0.0;
                if (cur != 0) {
                    if (prev_nz != 0 && cur != prev_nz) {
                        if (opts.edge == ZeroCrossEdge::Both ||
                            (opts.edge == ZeroCrossEdge::Rising && cur > 0) ||
                            (opts.edge == ZeroCrossEdge::Falling && cur < 0)) {
                            hit = 1.0;
                        }
                    }
                    prev_nz = cur;
                }
                zc[i] = hit;
            }
        }

        for (usize f = 0u; f < frames; ++f) {
            const usize beg = f * hop;
            f64 sum = 0.0;
            for (usize i = beg; i < beg + w; ++i) sum += zc[i];
            cp[c * frames + f] = sum;
            rp[c * frames + f] = sum / as<f64>(w);
        }
    }
    return Error::ok();
}

void zerocrossrate(ArrayRef<f64> x, f64 level, f64* rate_out, f64* count_out) noexcept {
    const usize n = x.size();
    if (n <= 1u) {
        const f64 cnt = (n == 0u) ? 0.0 : 0.5;
        const f64 rate = (n == 0u) ? 0.0 : (cnt / as<f64>(n));
        if (rate_out) *rate_out = rate;
        if (count_out) *count_out = cnt;
        return;
    }
    i64 crossings = 0;
    const f64 prev = x[0] - level;
    i32 prev_sign = (prev > 0.0) ? 1 : (prev < 0.0 ? -1 : 0);
    for (usize i = 1u; i < n; ++i) {
        const f64 v = x[i] - level;
        const i32 s = (v > 0.0) ? 1 : (v < 0.0 ? -1 : 0);
        if (s != 0 && prev_sign != 0 && s != prev_sign) ++crossings;
        if (s != 0) prev_sign = s;
    }
    const f64 count = as<f64>(crossings) + 0.5;
    if (rate_out) *rate_out = count / as<f64>(n);
    if (count_out) *count_out = count;
}

void cusum(ArrayRef<f64> x, f64 climit, f64 mshift, Optional<f64> tmean, Optional<f64> tdev,
           MutArrayRef<f64> uppersum, MutArrayRef<f64> lowersum,
           i64* iupper_first, i64* ilower_first) noexcept {
    const usize n = x.size();
    if (iupper_first) *iupper_first = -1;
    if (ilower_first) *ilower_first = -1;
    if (n == 0u || uppersum.size() < n || lowersum.size() < n) return;
    const usize base_n = keel::min<usize>(25u, n);
    f64 tmean_eff = tmean.value_or(0.0);
    f64 tdev_eff = tdev.value_or(0.0);
    if (!tmean.has_value() || !tdev.has_value()) {
        f64 sum = 0.0;
        for (usize i = 0u; i < base_n; ++i) sum += x[i];
        const f64 m = sum / as<f64>(base_n);
        if (!tmean.has_value()) tmean_eff = m;
        if (!tdev.has_value()) {
            f64 var_acc = 0.0;
            for (usize i = 0u; i < base_n; ++i) {
                const f64 d = x[i] - tmean_eff;
                var_acc += d * d;
            }
            const f64 var = var_acc / as<f64>(base_n > 1u ? base_n - 1u : 1u);
            tdev_eff = keel::sqrt(keel::max(0.0, var));
        }
    }
    f64 up = 0.0, lo = 0.0;
    i64 iup = -1, ilo = -1;
    const f64 k_shift = 0.5 * mshift * tdev_eff;
    const f64 thr = climit * tdev_eff;
    for (usize i = 0u; i < n; ++i) {
        const f64 dx = x[i] - tmean_eff;
        up = keel::max(0.0, up + dx - k_shift);
        lo = keel::min(0.0, lo + dx + k_shift);
        uppersum[i] = up;
        lowersum[i] = lo;
        if (iup < 0 && up > thr) iup = as<i64>(i + 1u);
        if (ilo < 0 && lo < -thr) ilo = as<i64>(i + 1u);
    }
    if (iupper_first) *iupper_first = iup;
    if (ilower_first) *ilower_first = ilo;
}

Result<CusumAllResult> cusum_ext(ArrayRef<f64> x, f64 climit, f64 mshift,
                                 Optional<f64> tmean, Optional<f64> tdev,
                                 bool report_all, Allocator* alloc) {
    if (!keel::is_finite(climit) || !(climit > 0.0) || !keel::is_finite(mshift) || !(mshift > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (tmean.has_value() && !keel::is_finite(*tmean)) return ErrorCode::InvalidArgument;
    if (tdev.has_value() && (!keel::is_finite(*tdev) || !(*tdev > 0.0))) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    CusumAllResult out(alloc);
    out.uppersum = Array<f64>(n, 0.0, alloc);
    out.lowersum = Array<f64>(n, 0.0, alloc);
    if (n == 0u) return out;
    const usize base_n = keel::min<usize>(25u, n);
    f64 tmean_eff = tmean.value_or(0.0);
    f64 tdev_eff = tdev.value_or(0.0);
    if (!tmean.has_value() || !tdev.has_value()) {
        f64 sum = 0.0;
        for (usize i = 0u; i < base_n; ++i) sum += x[i];
        const f64 m = sum / as<f64>(base_n);
        if (!tmean.has_value()) tmean_eff = m;
        if (!tdev.has_value()) {
            f64 var_acc = 0.0;
            for (usize i = 0u; i < base_n; ++i) {
                const f64 d = x[i] - tmean_eff;
                var_acc += d * d;
            }
            const f64 var = var_acc / as<f64>(base_n > 1u ? base_n - 1u : 1u);
            tdev_eff = keel::sqrt(keel::max(0.0, var));
        }
    }
    f64 up = 0.0, lo = 0.0;
    const f64 k_shift = 0.5 * mshift * tdev_eff;
    const f64 thr = climit * tdev_eff;
    for (usize i = 0u; i < n; ++i) {
        const f64 dx = x[i] - tmean_eff;
        up = keel::max(0.0, up + dx - k_shift);
        lo = keel::min(0.0, lo + dx + k_shift);
        out.uppersum[i] = up;
        out.lowersum[i] = lo;
        if (up > thr && (report_all || out.iupper.empty())) out.iupper.push_back(as<f64>(i + 1u));
        if (lo < -thr && (report_all || out.ilower.empty())) out.ilower.push_back(as<f64>(i + 1u));
    }
    return out;
}

void sigroi_to_col_pairs(ArrayRef<SigRoi> rois, MutMatRef<f64> out) noexcept {
    const usize m = keel::min(rois.size(), out.rows());
    if (out.cols() < 2u) {
        return;
    }
    f64* od = out.data();
    const usize out_rows = out.rows();
    for (usize i = 0u; i < m; ++i) {
        od[i] = as<f64>(rois[i].start + 1);
        od[i + out_rows] = as<f64>(rois[i].end + 1);
    }
}

void col_pairs_to_sigroi(MatRef<f64> mat, MutArrayRef<SigRoi> out) noexcept {
    const usize n = keel::min(mat.rows(), out.size());
    if (mat.cols() < 2u) {
        return;
    }
    const f64* rv = mat.data();
    const usize m_rows = mat.rows();
    for (usize i = 0u; i < n; ++i) {
        out[i] = SigRoi{as<i64>(rv[i]) - 1, as<i64>(rv[i + m_rows]) - 1};
    }
}

void rainflow_to_matrix(ArrayRef<RainflowCycle> cycles, MutMatRef<f64> out) noexcept {
    const usize rows = keel::min(cycles.size(), out.rows());
    if (out.cols() < 5u) {
        return;
    }
    f64* d = out.data();
    const usize out_rows = out.rows();
    for (usize i = 0u; i < rows; ++i) {
        d[i + 0u * out_rows] = cycles[i].count;
        d[i + 1u * out_rows] = cycles[i].range;
        d[i + 2u * out_rows] = cycles[i].mean;
        d[i + 3u * out_rows] = cycles[i].start_idx;
        d[i + 4u * out_rows] = cycles[i].end_idx;
    }
}

void add_scalar(ArrayRef<f64> in, f64 offset, MutArrayRef<f64> out) noexcept {
    const usize n = keel::min(in.size(), out.size());
    for (usize i = 0u; i < n; ++i) {
        out[i] = in[i] + offset;
    }
}

f64 sum_squares(ArrayRef<f64> x) noexcept {
    f64 s = 0.0;
    for (usize i = 0u; i < x.size(); ++i) {
        s += x[i] * x[i];
    }
    return s;
}

f64 sum_norm_squares(ArrayRef<c64> x) noexcept {
    f64 s = 0.0;
    for (usize i = 0u; i < x.size(); ++i) {
        s += keel::norm(x[i]);
    }
    return s;
}

void psd_conf_interval_scale(ArrayRef<f64> pxx, f64 r1_lo, f64 r1_hi, f64 r2_lo, f64 r2_hi,
                             bool real_input, bool nfft_even, MutMatRef<f64> out) noexcept {
    const usize nf = keel::min(pxx.size(), out.rows());
    if (out.cols() < 2u) {
        return;
    }
    f64* o = out.data();
    const usize out_rows = out.rows();
    for (usize i = 0u; i < nf; ++i) {
        const bool one_dof = real_input && (i == 0u || (nfft_even && i + 1u == nf));
        o[i] = pxx[i] * (one_dof ? r1_lo : r2_lo);
        o[out_rows + i] = pxx[i] * (one_dof ? r1_hi : r2_hi);
    }
}

void psd_conf_interval_scale_cols(MatRef<f64> pxx, f64 r1_lo, f64 r1_hi, f64 r2_lo, f64 r2_hi,
                                  bool real_input, bool nfft_even, StftRange range,
                                  MutMatRef<f64> out) noexcept {
    const usize nf = keel::min(pxx.rows(), out.rows());
    const usize n_ch = pxx.cols();
    if (nf == 0u || n_ch == 0u || out.cols() < 2u * n_ch) {
        return;
    }
    const usize neg_cnt = nfft_even ? (nf > 1u ? (nf / 2u - 1u) : 0u) : (nf / 2u);
    const f64* in = pxx.data();
    f64* o = out.data();
    const usize in_rows = pxx.rows();
    const usize out_rows = out.rows();
    for (usize i = 0u; i < nf; ++i) {
        bool is_dc = false;
        bool is_nyq = false;
        if (range == StftRange::OneSided) {
            is_dc = (i == 0u);
            is_nyq = nfft_even && (i + 1u == nf);
        } else if (range == StftRange::TwoSided) {
            is_dc = (i == 0u);
            is_nyq = nfft_even && (i == nf / 2u);
        } else {
            is_dc = (i == neg_cnt);
            is_nyq = nfft_even && (i + 1u == nf);
        }
        const bool one_dof = real_input && (is_dc || is_nyq);
        const f64 mlo = one_dof ? r1_lo : r2_lo;
        const f64 mhi = one_dof ? r1_hi : r2_hi;
        for (usize ch = 0u; ch < n_ch; ++ch) {
            const f64 v = in[ch * in_rows + i];
            o[(2u * ch) * out_rows + i] = v * mlo;
            o[(2u * ch + 1u) * out_rows + i] = v * mhi;
        }
    }
}

void psd_conf_interval_uniform(ArrayRef<f64> pxx, f64 lo_mult, f64 hi_mult,
                               MutMatRef<f64> out) noexcept {
    const usize nf = keel::min(pxx.size(), out.rows());
    if (out.cols() < 2u) {
        return;
    }
    f64* o = out.data();
    const usize out_rows = out.rows();
    for (usize i = 0u; i < nf; ++i) {
        o[i] = pxx[i] * lo_mult;
        o[out_rows + i] = pxx[i] * hi_mult;
    }
}

void hann_periodic(MutArrayRef<f64> out) noexcept {
    const usize n = out.size();
    if (n == 0u) {
        return;
    }
    if (n == 1u) {
        out[0] = 1.0;
        return;
    }
    for (usize i = 0u; i < n; ++i) {
        out[i] = 0.5 * (1.0 - keel::cos(kTau * as<f64>(i) / as<f64>(n)));
    }
}

Error stft_batch(MatRef<f64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                 StftRange range, MutArrayRef<c64> out_3d, Allocator* alloc) {
    const usize n = x.rows();
    const usize n_ch = x.cols();
    const usize m = window.size();
    if (m == 0u || noverlap >= m || n < m || nfft < m) {
        return ErrorCode::InvalidArgument;
    }
    const usize hop = m - noverlap;
    const usize k_cols = (n - m) / hop + 1u;
    const usize out_rows = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    if (out_3d.size() < out_rows * k_cols * n_ch) {
        return ErrorCode::InvalidArgument;
    }
    c64* sd = out_3d.data();
    for (usize ch = 0u; ch < n_ch; ++ch) {
        MutMatRef<c64> s_ch(MutArrayRef<c64>(sd + ch * (out_rows * k_cols), out_rows * k_cols),
                            out_rows, k_cols);
        KEEL_TRY(stft(ArrayRef<f64>(x.data() + ch * n, n), window, noverlap, nfft, range, s_ch, alloc));
    }
    return Error::ok();
}

Error stft_batch(MatRef<c64> x, ArrayRef<f64> window, usize noverlap, usize nfft,
                 StftRange range, MutArrayRef<c64> out_3d, Allocator* alloc) {
    const usize n = x.rows();
    const usize n_ch = x.cols();
    const usize m = window.size();
    if (m == 0u || noverlap >= m || n < m || nfft < m) {
        return ErrorCode::InvalidArgument;
    }
    const usize hop = m - noverlap;
    const usize k_cols = (n - m) / hop + 1u;
    const usize out_rows = (range == StftRange::OneSided) ? (nfft / 2u + 1u) : nfft;
    if (out_3d.size() < out_rows * k_cols * n_ch) {
        return ErrorCode::InvalidArgument;
    }
    c64* sd = out_3d.data();
    for (usize ch = 0u; ch < n_ch; ++ch) {
        MutMatRef<c64> s_ch(MutArrayRef<c64>(sd + ch * (out_rows * k_cols), out_rows * k_cols),
                            out_rows, k_cols);
        KEEL_TRY(stft(ArrayRef<c64>(x.data() + ch * n, n), window, noverlap, nfft, range, s_ch, alloc));
    }
    return Error::ok();
}

Error instfreq_batch(MatRef<f64> x, const PspectrumOptions& opts,
                     Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                     Allocator* alloc) {
    return inst_metric_batch_impl(
        x, opts, out_flat, t_out, n_t_out,
        [](MatRef<f64> p, ArrayRef<f64> f, MutArrayRef<f64> out) {
            return instfreq_from_spec(p, f, out);
        },
        alloc);
}

Error instfreq_batch(MatRef<c64> x, const PspectrumOptions& opts,
                     Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                     Allocator* alloc) {
    return inst_metric_batch_impl(
        x, opts, out_flat, t_out, n_t_out,
        [](MatRef<f64> p, ArrayRef<f64> f, MutArrayRef<f64> out) {
            return instfreq_from_spec(p, f, out);
        },
        alloc);
}

Error instbw_batch(MatRef<f64> x, const PspectrumOptions& opts,
                   Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                   Allocator* alloc) {
    return inst_metric_batch_impl(
        x, opts, out_flat, t_out, n_t_out,
        [](MatRef<f64> p, ArrayRef<f64> f, MutArrayRef<f64> out) {
            return instbw_from_spec(p, f, out);
        },
        alloc);
}

Error instbw_batch(MatRef<c64> x, const PspectrumOptions& opts,
                   Array<f64>& out_flat, Array<f64>& t_out, usize* n_t_out,
                   Allocator* alloc) {
    return inst_metric_batch_impl(
        x, opts, out_flat, t_out, n_t_out,
        [](MatRef<f64> p, ArrayRef<f64> f, MutArrayRef<f64> out) {
            return instbw_from_spec(p, f, out);
        },
        alloc);
}

Error pulstran_eval(ArrayRef<f64> t, ArrayRef<f64> d,
                    Error (*cb)(ArrayRef<f64> shifted, MutArrayRef<f64> pulse, void* ctx),
                    void* ctx, MutArrayRef<f64> out, Allocator* alloc) {
    const usize n = t.size();
    if (!cb || out.size() != n) {
        return ErrorCode::InvalidArgument;
    }
    f64* dst = out.data();
    keel::zero_n(dst, n);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> shifted(n, 0.0, scratch.allocator());
    Array<f64> pulse(n, 0.0, scratch.allocator());
    for (usize k = 0u; k < d.size(); ++k) {
        const f64 dk = d[k];
        for (usize i = 0u; i < n; ++i) {
            shifted[i] = t[i] - dk;
        }
        KEEL_TRY(cb(shifted.as_ref(), pulse.as_mut_ref(), ctx));
        for (usize i = 0u; i < n; ++i) {
            dst[i] += pulse[i];
        }
    }
    return Error::ok();
}

Error grpdelay_fvec(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> fvec, f64 fs,
                    MutArrayRef<f64> gd_out, Allocator* alloc) {
    const usize nf = fvec.size();
    const usize nb = b.size();
    const usize na = a.size();
    if (gd_out.size() != nf) {
        return ErrorCode::InvalidArgument;
    }
    if (nf == 0u || nb == 0u || na == 0u) {
        keel::zero_n(gd_out.data(), nf);
        return Error::ok();
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const usize nc = nb + na - 1u;
    Array<f64> c(nc, 0.0, scratch.allocator());
    for (usize i = 0u; i < nb; ++i) {
        for (usize j = 0u; j < na; ++j) {
            c[i + j] += b[i] * a[na - 1u - j];
        }
    }
    const f64 offset = as<f64>(na) - 1.0;
    for (usize k = 0u; k < nf; ++k) {
        const f64 fk = fvec[k];
        const f64 w = (fs > 0.0) ? (kTau * fk / fs) : fk;
        const c64 ejw(keel::cos(w), -keel::sin(w));
        c64 c_sum(0.0, 0.0);
        c64 cr_sum(0.0, 0.0);
        c64 ejwk(1.0, 0.0);
        for (usize n = 0u; n < nc; ++n) {
            c_sum += c[n] * ejwk;
            cr_sum += (as<f64>(n) * c[n]) * ejwk;
            ejwk *= ejw;
        }
        const f64 cmag2 = keel::norm(c_sum);
        gd_out[k] = (cmag2 < 1e-300) ? 0.0 : ((cr_sum / c_sum).real() - offset);
    }
    return Error::ok();
}

Result<f64> filternorm_eval(ArrayRef<c64> h_freqz, f64 pnorm) noexcept {
    const usize n = h_freqz.size();
    if (n < 2u) {
        return ErrorCode::InvalidArgument;
    }
    if (keel::is_inf(pnorm)) {
        return max_abs_c64(h_freqz);
    }
    if (pnorm != 2.0) {
        return ErrorCode::InvalidArgument;
    }
    f64 sum = 0.0;
    for (usize k = 0u; k < n; ++k) {
        sum += keel::norm(h_freqz[k]);
    }
    return keel::sqrt(sum / as<f64>(n));
}

template <typename T>
Result<Array<f64>> freqs_auto_grid_tpl(ArrayRef<T> b, ArrayRef<T> a, i32 npts, Allocator* alloc) {
    if (npts < 2) {
        return ErrorCode::InvalidArgument;
    }
    constexpr f64 kEps = 2.220446049250313e-16;
    keel::ArenaTemp scratch = keel::get_scratch(alloc);

    Array<c64> ep(scratch.allocator());
    Array<c64> tz(scratch.allocator());
    if (a.size() >= 2u) {
        auto r = stem::poly::roots(a, scratch.allocator());
        if (r.is_ok()) {
            ep = keel::move(*r);
        }
    }
    if (b.size() >= 2u) {
        auto r = stem::poly::roots(b, scratch.allocator());
        if (r.is_ok()) {
            tz = keel::move(*r);
        }
    }
    if (ep.empty()) {
        ep.push_back(c64{-1000.0, 0.0});
    }

    Array<c64> ez(scratch.allocator());
    for (usize i = 0u; i < ep.size(); ++i) {
        if (ep[i].imag() >= 0.0) {
            ez.push_back(ep[i]);
        }
    }
    for (usize i = 0u; i < tz.size(); ++i) {
        if (keel::abs(tz[i]) < 1e5 && tz[i].imag() >= 0.0) {
            ez.push_back(tz[i]);
        }
    }

    f64 lo_num = 1e300;
    f64 hi_num = 0.0;
    for (usize i = 0u; i < ez.size(); ++i) {
        const bool integ = keel::abs(ez[i]) < 1e-10;
        const f64 re_abs = keel::abs(ez[i].real() + (integ ? 1.0 : 0.0));
        lo_num = keel::min(lo_num, re_abs + 2.0 * ez[i].imag());
        hi_num = keel::max(hi_num, 3.0 * re_abs + 1.5 * ez[i].imag());
    }
    const i32 low = as<i32>(keel::round(keel::log10(0.1 * lo_num) - 0.5));
    const i32 high = as<i32>(keel::round(keel::log10(hi_num) + 0.5));
    const i32 diffzp = as<i32>(ep.size()) - as<i32>(tz.size());
    bool any_real_dom_zero = false;
    for (usize i = 0u; i < tz.size(); ++i) {
        if (keel::abs(tz[i].imag()) < keel::abs(tz[i].real())) {
            any_real_dom_zero = true;
        }
    }
    const i32 n_long = keel::max(2, npts + diffzp + (any_real_dom_zero ? 10 : 0));

    auto make_logspace = [&](f64 l, f64 u, i32 n) {
        Array<f64> v(as<usize>(n), 0.0, scratch.allocator());
        const f64 d = (u - l) / as<f64>(n - 1);
        for (i32 i = 0; i < n; ++i) {
            v[as<usize>(i)] = keel::pow(10.0, l + as<f64>(i) * d);
        }
        v[as<usize>(n - 1)] = keel::pow(10.0, u);
        return v;
    };

    Array<f64> w = make_logspace(as<f64>(low), as<f64>(high), n_long);
    Array<usize> osc(scratch.allocator());
    for (usize k = 0u; k < ez.size(); ++k) {
        if (ez[k].imag() > keel::abs(ez[k].real())) {
            osc.push_back(k);
        }
    }
    keel::stable_sort(osc.begin(), osc.end(), [&](usize lhs, usize rhs) {
        return keel::abs(ez[lhs].real()) > keel::abs(ez[rhs].real());
    });
    const f64 npts2 = 2.0 + 8.0 / keel::ceil(keel::abs((as<f64>(diffzp) + kEps) / 10.0));

    Array<f64> f = w.clone(scratch.allocator());
    Array<f64> z(scratch.allocator());
    for (usize oi = 0u; oi < osc.size(); ++oi) {
        const usize k = osc[oi];
        const f64 r1 = keel::max(0.8 * ez[k].imag() - 3.0 * keel::abs(ez[k].real()),
                                 keel::pow(10.0, as<f64>(low)));
        const f64 r2 = 1.2 * ez[k].imag() + 4.0 * keel::abs(ez[k].real());
        auto outside = [&](f64 x) { return x > r2 || x < r1; };
        z.resize(as<usize>(keel::remove_if(z.begin(), z.end(), [&](f64 x) { return !outside(x); }) - z.begin()));
        f.resize(as<usize>(keel::remove_if(f.begin(), f.end(), [&](f64 x) { return !outside(x); }) - f.begin()));
        i64 cnt = 0;
        for (usize wi = 0u; wi < w.size(); ++wi) {
            if (w[wi] >= r1 && w[wi] <= r2) {
                ++cnt;
            }
        }
        Array<f64> seg = make_logspace(keel::log10(r1), keel::log10(r2), as<i32>(cnt + as<i64>(npts2)));
        z.append(seg.as_ref());
    }
    f.append(z.as_ref());
    keel::sort(f.begin(), f.end());

    Array<f64> lw(f.size(), 0.0, scratch.allocator());
    for (usize i = 0u; i < f.size(); ++i) {
        lw[i] = keel::log10(f[i]);
    }
    const f64 dxi = as<f64>(f.size() - 1u) / as<f64>(npts - 1);
    Array<f64> out(as<usize>(npts), 0.0, alloc);
    for (i32 i = 0; i < npts; ++i) {
        const f64 x = (i == npts - 1) ? as<f64>(f.size()) : 1.0 + as<f64>(i) * dxi;
        const usize j = as<usize>(x) - 1u;
        const f64 t = x - as<f64>(j + 1u);
        const usize j2 = keel::min(j + 1u, lw.size() - 1u);
        out[as<usize>(i)] = keel::pow(10.0, lw[j] + t * (lw[j2] - lw[j]));
    }
    return out;
}

Result<Array<f64>> freqs_auto_grid(ArrayRef<f64> b, ArrayRef<f64> a, i32 npts, Allocator* alloc) {
    return freqs_auto_grid_tpl(b, a, npts, alloc);
}

Result<Array<f64>> freqs_auto_grid(ArrayRef<c64> b, ArrayRef<c64> a, i32 npts, Allocator* alloc) {
    return freqs_auto_grid_tpl(b, a, npts, alloc);
}

Error tsa_pulse_times(ArrayRef<f64> x, f64 fs, ArrayRef<f64> t_pulse,
                      Array<f64>& avg_out, Array<f64>& time_out, Allocator* alloc) {
    if (x.size() < 2u || t_pulse.size() < 2u || !(fs > 0.0)) {
        avg_out = Array<f64>(alloc);
        time_out = Array<f64>(alloc);
        return ErrorCode::InvalidArgument;
    }
    const usize nx = x.size();
    const usize np = t_pulse.size();
    const f64 t_total = t_pulse[np - 1u] - t_pulse[0];
    const usize n_rev = np - 1u;
    const f64 t_avg = t_total / as<f64>(n_rev);
    usize len = as<usize>(keel::floor(t_avg * fs));
    if (len < 1u) {
        len = 1u;
    }

    avg_out = Array<f64>(len, 0.0, alloc);
    time_out = Array<f64>(len, 0.0, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> sample(len, 0.0, scratch.allocator());
    usize n_valid_revs = 0u;

    for (usize r = 0u; r < n_rev; ++r) {
        const f64 t0 = t_pulse[r];
        const f64 dur = t_pulse[r + 1u] - t0;
        if (dur <= 0.0) {
            continue;
        }
        bool rev_ok = true;
        for (usize k = 0u; k < len; ++k) {
            const f64 tk = t0 + dur * as<f64>(k) / as<f64>(len);
            const f64 idx_f = tk * fs;
            const i64 i0 = as<i64>(keel::floor(idx_f));
            const f64 frac = idx_f - as<f64>(i0);
            if (i0 < 0 || as<usize>(i0 + 1) >= nx) {
                rev_ok = false;
                break;
            }
            const usize iu = as<usize>(i0);
            sample[k] = (1.0 - frac) * x[iu] + frac * x[iu + 1u];
        }
        if (!rev_ok) {
            continue;
        }
        for (usize k = 0u; k < len; ++k) {
            avg_out[k] += sample[k];
        }
        ++n_valid_revs;
    }
    if (n_valid_revs > 0u) {
        for (usize k = 0u; k < len; ++k) {
            avg_out[k] /= as<f64>(n_valid_revs);
        }
    }
    for (usize k = 0u; k < len; ++k) {
        time_out[k] = t_avg * as<f64>(k) / as<f64>(len);
    }
    return Error::ok();
}

void psd_onesided_to_twosided(ArrayRef<f64> p_one, f64 fs, usize full_n,
                              MutArrayRef<f64> p_two, MutArrayRef<f64> f_two) noexcept {
    const usize n_one = p_one.size();
    if (n_one == 0u || full_n == 0u || p_two.size() < full_n || f_two.size() < full_n) {
        return;
    }
    p_two[0] = p_one[0];
    for (usize k = 1u; k < n_one; ++k) {
        if ((full_n % 2u) == 0u && k == full_n / 2u) {
            p_two[k] = p_one[k];
        } else {
            p_two[k] = 0.5 * p_one[k];
            if (full_n - k < full_n) {
                p_two[full_n - k] = 0.5 * p_one[k];
            }
        }
    }
    for (usize k = 0u; k < full_n; ++k) {
        f_two[k] = fs * as<f64>(k) / as<f64>(full_n);
    }
}

void hamming_sym(MutArrayRef<f64> out) noexcept {
    const usize n = out.size();
    if (n == 0u) {
        return;
    }
    if (n == 1u) {
        out[0] = 1.0;
        return;
    }
    for (usize i = 0u; i < n; ++i) {
        out[i] = 0.54 - 0.46 * keel::cos(kTau * as<f64>(i) / as<f64>(n - 1u));
    }
}

void scale_freq_time_axes(MutArrayRef<f64> f, MutArrayRef<f64> t, f64 fs) noexcept {
    const usize n_freqs = f.size();
    const usize nfft_eff = (n_freqs > 1u) ? (n_freqs - 1u) * 2u : 1u;
    for (usize i = 0u; i < n_freqs; ++i) {
        f[i] = as<f64>(i) * fs / as<f64>(nfft_eff);
    }
    for (usize j = 0u; j < t.size(); ++j) {
        t[j] /= fs;
    }
}

void spectrogram_psd(MatRef<c64> s, ArrayRef<f64> win, f64 fs, MutMatRef<f64> ps_out) noexcept {
    const usize r = s.rows();
    const usize c = s.cols();
    if (ps_out.rows() != r || ps_out.cols() != c) {
        return;
    }
    f64 u_sum = 0.0;
    for (usize i = 0u; i < win.size(); ++i) {
        u_sum += win[i] * win[i];
    }
    const usize nfft_eff = (r > 1u) ? (r - 1u) * 2u : 1u;
    const bool nyquist = (nfft_eff % 2u) == 0u;
    const f64 denom = fs * u_sum;
    const c64* sd = s.data();
    f64* pd = ps_out.data();
    for (usize k = 0u; k < r; ++k) {
        const f64 scale = (k == 0u || (nyquist && k + 1u == r)) ? 1.0 : 2.0;
        for (usize m = 0u; m < c; ++m) {
            pd[m * r + k] = scale * keel::norm(sd[m * r + k]) / denom;
        }
    }
}

void spectrogram_psd_db(MatRef<f64> ps, MutMatRef<f64> pdb_out) noexcept {
    const usize total = keel::min(ps.rows() * ps.cols(), pdb_out.rows() * pdb_out.cols());
    const f64* pd = ps.data();
    f64* od = pdb_out.data();
    for (usize i = 0u; i < total; ++i) {
        const f64 v = (pd[i] < 1e-15) ? 1e-15 : pd[i];
        od[i] = 10.0 * keel::log10(v);
    }
}

Error spectrogram_reassigned(ArrayRef<f64> x, ArrayRef<f64> win, usize noverlap,
                             usize nfft_eff, f64 fs, MatRef<c64> s,
                             ArrayRef<f64> f, ArrayRef<f64> t,
                             MutMatRef<f64> fc_out, MutMatRef<f64> tc_out,
                             Allocator* alloc) {
    const usize r = s.rows();
    const usize c = s.cols();
    const usize l_win = win.size();
    if (fc_out.rows() != r || fc_out.cols() != c || tc_out.rows() != r || tc_out.cols() != c ||
        f.size() < r || t.size() < c || l_win == 0u || nfft_eff < 2u) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> wt(l_win, 0.0, scratch.allocator());
    Array<f64> wd(l_win, 0.0, scratch.allocator());
    const f64 half_l = 0.5 * as<f64>(l_win - 1u);
    for (usize i = 0u; i < l_win; ++i) {
        wt[i] = (as<f64>(i) - half_l) * win[i];
    }
    if (l_win == 1u) {
        wd[0] = 0.0;
    } else if (l_win == 2u) {
        wd[0] = wd[1] = win[1] - win[0];
    } else {
        Array<f64> sub(l_win, 1.0, scratch.allocator());
        Array<f64> diag(l_win, 4.0, scratch.allocator());
        Array<f64> sup(l_win, 1.0, scratch.allocator());
        Array<f64> rhs(l_win, 0.0, scratch.allocator());
        diag[0] = 1.0;
        sup[0] = 2.0;
        rhs[0] = -2.5 * win[0] + 2.0 * win[1] + 0.5 * win[2];
        for (usize i = 1u; i + 1u < l_win; ++i) {
            rhs[i] = 3.0 * (win[i + 1u] - win[i - 1u]);
        }
        sub[l_win - 1u] = 2.0;
        diag[l_win - 1u] = 1.0;
        rhs[l_win - 1u] = 2.5 * win[l_win - 1u] - 2.0 * win[l_win - 2u] - 0.5 * win[l_win - 3u];
        for (usize i = 1u; i < l_win; ++i) {
            const f64 factor = sub[i] / diag[i - 1u];
            diag[i] -= factor * sup[i - 1u];
            rhs[i] -= factor * rhs[i - 1u];
        }
        wd[l_win - 1u] = rhs[l_win - 1u] / diag[l_win - 1u];
        for (usize i = l_win - 1u; i-- > 0u;) {
            wd[i] = (rhs[i] - sup[i] * wd[i + 1u]) / diag[i];
        }
    }

    const usize nov_eff = (noverlap == 0u) ? (l_win / 2u) : noverlap;
    const usize step = (l_win > nov_eff) ? (l_win - nov_eff) : 1u;
    Array<f64> frame_t(nfft_eff, 0.0, scratch.allocator());
    Array<f64> frame_d(nfft_eff, 0.0, scratch.allocator());
    const usize spec_bins = nfft_eff / 2u + 1u;
    Array<c64> st_spec(spec_bins, c64{0.0, 0.0}, scratch.allocator());
    Array<c64> sd_spec(spec_bins, c64{0.0, 0.0}, scratch.allocator());
    const c64* sd = s.data();
    f64* fcd = fc_out.data();
    f64* tcd = tc_out.data();

    for (usize m = 0u; m < c; ++m) {
        const usize start = m * step;
        if (start + l_win > x.size()) {
            return ErrorCode::OutOfRange;
        }
        for (usize i = 0u; i < l_win; ++i) {
            const f64 xv = x[start + i];
            frame_t[i] = xv * wt[i];
            frame_d[i] = xv * wd[i];
        }
        if (l_win < nfft_eff) {
            keel::zero_n(frame_t.data() + l_win, nfft_eff - l_win);
            keel::zero_n(frame_d.data() + l_win, nfft_eff - l_win);
        }
        KEEL_TRY(keel::fft::rfft_1d(frame_t.as_ref(), st_spec.as_mut_ref(), scratch.allocator()));
        KEEL_TRY(keel::fft::rfft_1d(frame_d.as_ref(), sd_spec.as_mut_ref(), scratch.allocator()));
        for (usize k = 0u; k < r; ++k) {
            const c64 s_val = sd[m * r + k];
            const f64 mag2 = keel::norm(s_val);
            if (mag2 > 0.0) {
                const c64 st_cs = st_spec[k] * keel::conj(s_val);
                const c64 sd_cs = sd_spec[k] * keel::conj(s_val);
                tcd[m * r + k] = t[m] + st_cs.real() / (mag2 * fs);
                const f64 f_raw = f[k] - (sd_cs.imag() / (kTau * mag2)) * fs;
                fcd[m * r + k] = keel::fmod(keel::fmod(f_raw, fs) + fs, fs);
            } else {
                tcd[m * r + k] = t[m];
                fcd[m * r + k] = f[k];
            }
        }
    }
    return Error::ok();
}

Error bitrev_indices_1based(MutArrayRef<f64> out) noexcept {
    const usize n = out.size();
    if (n == 0u || (n & (n - 1u)) != 0u) {
        return ErrorCode::InvalidArgument;
    }
    usize bits = 0u;
    for (usize v = n; v > 1u; v >>= 1u) {
        ++bits;
    }
    for (usize i = 0u; i < n; ++i) {
        out[bit_reverse_index(i, bits)] = as<f64>(i + 1u);
    }
    return Error::ok();
}

void iota_1based(MutArrayRef<f64> out) noexcept {
    for (usize i = 0u; i < out.size(); ++i) {
        out[i] = as<f64>(i + 1u);
    }
}

void lin_grid(f64 start, f64 step, MutArrayRef<f64> out) noexcept {
    for (usize i = 0u; i < out.size(); ++i) {
        out[i] = start + as<f64>(i) * step;
    }
}

void for_each_roi_slice(ArrayRef<SigRoi> rois, i64 sig_len,
                        void (*cb)(usize idx, usize start, usize len, void* ctx),
                        void* ctx) noexcept {
    if (!cb) return;
    for (usize i = 0u; i < rois.size(); ++i) {
        const i64 s = keel::max<i64>(0, rois[i].start);
        const i64 e = keel::min<i64>(sig_len - 1, rois[i].end);
        const usize start = (e >= s) ? as<usize>(s) : 0u;
        const usize len = (e >= s) ? as<usize>(e - s + 1) : 0u;
        cb(i, start, len, ctx);
    }
}

Result<i32> firtype(ArrayRef<f64> b, f64 tol) noexcept {
    const usize n = b.size();
    if (n < 2u) return ErrorCode::InvalidArgument;
    bool sym = true;
    bool anti = true;
    for (usize i = 0u; i < n / 2u; ++i) {
        if (keel::abs(b[i] - b[n - 1u - i]) > tol) sym = false;
        if (keel::abs(b[i] + b[n - 1u - i]) > tol) anti = false;
    }
    if ((n % 2u) == 1u && keel::abs(b[n / 2u]) > tol) {
        anti = false;
    }
    if (sym) return (n % 2u == 1u) ? 1 : 2;
    if (anti) return (n % 2u == 1u) ? 3 : 4;
    return ErrorCode::InvalidArgument;
}

namespace {

[[nodiscard]] bool all_finite_c64(ArrayRef<c64> v) noexcept {
    for (usize i = 0u; i < v.size(); ++i) {
        if (!keel::is_finite(v[i].real()) || !keel::is_finite(v[i].imag())) {
            return false;
        }
    }
    return true;
}

Array<c64> strip_leading_zero_c64(ArrayRef<c64> v, Allocator* alloc) {
    usize start = 0u;
    while (start < v.size() && v[start].real() == 0.0 && v[start].imag() == 0.0) {
        ++start;
    }
    Array<c64> out(alloc);
    if (start < v.size()) {
        out.resize(v.size() - start);
        for (usize i = start; i < v.size(); ++i) {
            out[i - start] = v[i];
        }
    }
    return out;
}

Array<c64> synthetic_divide_c64(ArrayRef<c64> poly, c64 p, Allocator* alloc) {
    if (poly.size() <= 1u) {
        return Array<c64>(alloc);
    }
    Array<c64> q(poly.size() - 1u, c64(0.0, 0.0), alloc);
    q[0] = poly[0];
    for (usize i = 1u; i + 1u < poly.size(); ++i) {
        q[i] = poly[i] + p * q[i - 1u];
    }
    return q;
}

Array<c64> taylor_coeffs_c64(ArrayRef<c64> poly, c64 p, usize max_terms, Allocator* alloc) {
    Array<c64> cur(poly.size(), c64(0.0, 0.0), alloc);
    for (usize i = 0u; i < poly.size(); ++i) {
        cur[i] = poly[i];
    }
    Array<c64> out(alloc);
    const usize limit = (max_terms > 0u) ? keel::min(max_terms, poly.size()) : poly.size();
    out.reserve(limit);
    while (!cur.empty() && out.size() < limit) {
        if (cur.size() == 1u) {
            out.push_back(cur[0]);
            break;
        }
        Array<c64> q = synthetic_divide_c64(cur.as_ref(), p, alloc);
        out.push_back(cur[cur.size() - 1u] + p * q[q.size() - 1u]);
        cur = keel::move(q);
    }
    return out;
}

Error residue_complex_strictly_proper(ArrayRef<c64> b_in, ArrayRef<c64> a_in,
                                      Array<c64>& r_out, Array<c64>& p_out,
                                      Allocator* alloc) {
    if (!all_finite_c64(b_in) || !all_finite_c64(a_in)) {
        return ErrorCode::InvalidArgument;
    }
    Array<c64> a_poly = strip_leading_zero_c64(a_in, alloc);
    Array<c64> b_poly = strip_leading_zero_c64(b_in, alloc);
    if (a_poly.empty() || (a_poly[0].real() == 0.0 && a_poly[0].imag() == 0.0)) {
        return ErrorCode::Singular;
    }

    Array<c64> r_poly(alloc);
    if (b_poly.size() >= a_poly.size()) {
        const usize q_len = b_poly.size() - a_poly.size() + 1u;
        Array<c64> bb(b_poly.size(), c64(0.0, 0.0), alloc);
        for (usize i = 0u; i < b_poly.size(); ++i) {
            bb[i] = b_poly[i];
        }
        const c64 a_lead = a_poly[0];
        for (usize i = 0u; i < q_len; ++i) {
            const c64 coef = bb[i] / a_lead;
            for (usize j = 0u; j < a_poly.size(); ++j) {
                bb[i + j] -= coef * a_poly[j];
            }
        }
        usize r_off = q_len;
        while (r_off < bb.size() && bb[r_off].real() == 0.0 && bb[r_off].imag() == 0.0) {
            ++r_off;
        }
        if (r_off < bb.size()) {
            const usize r_len = bb.size() - r_off;
            r_poly.resize(r_len);
            for (usize i = 0u; i < r_len; ++i) {
                r_poly[i] = bb[r_off + i];
            }
        }
    } else {
        r_poly = keel::move(b_poly);
    }

    KEEL_TRY_ASSIGN(Array<c64> poles, stem::poly::roots(a_poly.as_ref(), alloc));
    struct PoleGroup {
        c64 p;
        usize m;
    };
    Array<PoleGroup> groups(alloc);
    Array<u8> grouped(poles.size(), u8{0}, alloc);
    for (usize i = 0u; i < poles.size(); ++i) {
        if (grouped[i] != 0u) continue;
        grouped[i] = 1u;
        PoleGroup g{poles[i], 1u};
        for (usize j = i + 1u; j < poles.size(); ++j) {
            if (grouped[j] != 0u) continue;
            const f64 scale = keel::max(1.0, keel::max(keel::abs(poles[i]), keel::abs(poles[j])));
            if (keel::abs(poles[j] - poles[i]) < 5e-4 * scale) {
                grouped[j] = 1u;
                ++g.m;
                g.p += poles[j];
            }
        }
        if (g.m > 1u) {
            g.p /= as<f64>(g.m);
            for (i32 it = 0; it < 16; ++it) {
                const Array<c64> tv = taylor_coeffs_c64(a_poly.as_ref(), g.p, g.m + 1u, alloc);
                if (g.m >= tv.size()) break;
                const c64 den = as<f64>(g.m) * tv[g.m];
                if (keel::abs(den) < 1e-300) break;
                const c64 step = tv[g.m - 1u] / den;
                g.p -= step;
                if (keel::abs(step) <= 1e-15 * keel::max(1.0, keel::abs(g.p))) break;
            }
        }
        groups.push_back(g);
    }

    Array<c64> a_prime(alloc);
    if (a_poly.size() > 1u) {
        const usize n = a_poly.size() - 1u;
        a_prime.resize(n);
        for (usize i = 0u; i < n; ++i) {
            a_prime[i] = a_poly[i] * as<f64>(n - i);
        }
    }

    r_out.clear();
    p_out.clear();
    r_out.reserve(poles.size());
    p_out.reserve(poles.size());

    for (usize gi = 0u; gi < groups.size(); ++gi) {
        const PoleGroup& g = groups[gi];
        if (g.m == 1u) {
            const c64 num = r_poly.empty() ? c64(0.0, 0.0)
                                           : stem::poly::polyval(r_poly.as_ref(), g.p);
            const c64 den = stem::poly::polyval(a_prime.as_ref(), g.p);
            if (keel::abs(den) < 1e-300) {
                return ErrorCode::Singular;
            }
            r_out.push_back(num / den);
            p_out.push_back(g.p);
            continue;
        }

        Array<c64> dk(a_poly.size(), c64(0.0, 0.0), alloc);
        for (usize i = 0u; i < a_poly.size(); ++i) {
            dk[i] = a_poly[i];
        }
        for (usize d = 0u; d < g.m && dk.size() > 1u; ++d) {
            dk = synthetic_divide_c64(dk.as_ref(), g.p, alloc);
        }
        const Array<c64> dser = taylor_coeffs_c64(dk.as_ref(), g.p, g.m, alloc);
        if (dser.empty() || keel::abs(dser[0]) < 1e-300) {
            return ErrorCode::Singular;
        }

        Array<c64> recip(g.m, c64(0.0, 0.0), alloc);
        recip[0] = c64(1.0, 0.0) / dser[0];
        for (usize j = 1u; j < g.m; ++j) {
            c64 s(0.0, 0.0);
            for (usize i = 1u; i <= j; ++i) {
                const c64 di = (i < dser.size()) ? dser[i] : c64(0.0, 0.0);
                s += di * recip[j - i];
            }
            recip[j] = -s / dser[0];
        }

        Array<c64> rser(g.m, c64(0.0, 0.0), alloc);
        if (!r_poly.empty()) {
            const Array<c64> rt = taylor_coeffs_c64(r_poly.as_ref(), g.p, g.m, alloc);
            for (usize j = 0u; j < g.m && j < rt.size(); ++j) {
                rser[j] = rt[j];
            }
        }

        Array<c64> h_coeffs(g.m, c64(0.0, 0.0), alloc);
        for (usize j = 0u; j < g.m; ++j) {
            c64 acc(0.0, 0.0);
            for (usize i = 0u; i <= j; ++i) {
                acc += rser[i] * recip[j - i];
            }
            h_coeffs[j] = acc;
        }
        for (usize i = 0u; i < g.m; ++i) {
            r_out.push_back(h_coeffs[g.m - 1u - i]);
            p_out.push_back(g.p);
        }
    }
    return Error::ok();
}

} // namespace

Error analog_impulse_from_poles(ArrayRef<c64> residues, ArrayRef<c64> poles, ArrayRef<f64> t,
                                bool real_outputs, MutArrayRef<c64> h_out,
                                MutArrayRef<f64> h_real_out,
                                Allocator* scratch_alloc) noexcept {
    keel::unused(scratch_alloc);
    if (residues.size() != poles.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize nt = t.size();
    if (real_outputs) {
        if (h_real_out.size() < nt) {
            return ErrorCode::InvalidArgument;
        }
        if (!h_out.empty() && h_out.size() < nt) {
            return ErrorCode::InvalidArgument;
        }
    } else {
        if (h_out.size() < nt) {
            return ErrorCode::InvalidArgument;
        }
        if (!h_real_out.empty() && h_real_out.size() < nt) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (nt == 0u) {
        return Error::ok();
    }

    if (real_outputs) {
        keel::zero_n(h_real_out.data(), nt);
        if (!h_out.empty()) {
            keel::zero_n(h_out.data(), nt);
        }
    } else {
        keel::zero_n(h_out.data(), nt);
        if (!h_real_out.empty()) {
            keel::zero_n(h_real_out.data(), nt);
        }
    }

    constexpr f64 kTol = 1e-8;
    const usize n = poles.size();
    for (usize k = 0u; k < n; ++k) {
        usize m = 1u;
        const f64 pk_abs = keel::abs(poles[k]);
        const f64 thresh = kTol * (1.0 + pk_abs);
        for (usize j = k + 1u; j-- > 0u;) {
            if (keel::abs(poles[j] - poles[k]) <= thresh) {
                m = k - j + 1u;
            }
        }
        const usize p = m - 1u;
        const c64 rk = residues[k];
        const c64 pk = poles[k];
        for (usize i = 0u; i < nt; ++i) {
            const f64 ti = t[i];
            f64 t_pow_over_fact = 1.0;
            for (usize r = 1u; r <= p; ++r) {
                t_pow_over_fact *= ti / as<f64>(r);
            }
            const c64 term = rk * t_pow_over_fact * keel::exp(pk * ti);
            if (real_outputs) {
                h_real_out[i] += term.real();
            } else {
                h_out[i] += term;
            }
        }
    }

    if (real_outputs && !h_out.empty()) {
        for (usize i = 0u; i < nt; ++i) {
            h_out[i] = c64(h_real_out[i], 0.0);
        }
    } else if (!real_outputs && !h_real_out.empty()) {
        for (usize i = 0u; i < nt; ++i) {
            h_real_out[i] = h_out[i].real();
        }
    }
    return Error::ok();
}

Error analog_impulse_response(ArrayRef<c64> b, ArrayRef<c64> a, ArrayRef<f64> t,
                              bool real_inputs, MutArrayRef<c64> h_out, Allocator* alloc) {
    const usize nt = t.size();
    if (h_out.size() < nt) {
        return ErrorCode::InvalidArgument;
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    bool zero_imag = true;
    for (usize i = 0u; i < b.size(); ++i) {
        if (b[i].imag() != 0.0) {
            zero_imag = false;
            break;
        }
    }
    if (zero_imag) {
        for (usize i = 0u; i < a.size(); ++i) {
            if (a[i].imag() != 0.0) {
                zero_imag = false;
                break;
            }
        }
    }

    if (real_inputs || zero_imag) {
        Array<f64> br(b.size(), 0.0, salloc);
        Array<f64> ar(a.size(), 0.0, salloc);
        for (usize i = 0u; i < b.size(); ++i) br[i] = b[i].real();
        for (usize i = 0u; i < a.size(); ++i) ar[i] = a[i].real();
        KEEL_TRY_ASSIGN(const stem::poly::ResidueResult res,
                        stem::poly::residue(br.as_ref(), ar.as_ref(), salloc));
        if (real_inputs) {
            Array<f64> h_re(nt, 0.0, salloc);
            return analog_impulse_from_poles(res.r.as_ref(), res.p.as_ref(), t, true, h_out,
                                             h_re.as_mut_ref(), salloc);
        }
        return analog_impulse_from_poles(res.r.as_ref(), res.p.as_ref(), t, false, h_out, {},
                                         salloc);
    }

    Array<c64> r_out(salloc);
    Array<c64> p_out(salloc);
    KEEL_TRY(residue_complex_strictly_proper(b, a, r_out, p_out, salloc));
    return analog_impulse_from_poles(r_out.as_ref(), p_out.as_ref(), t, false, h_out, {}, salloc);
}

Error analog_impulse_response(ArrayRef<f64> b, ArrayRef<f64> a, ArrayRef<f64> t,
                              MutArrayRef<f64> h_out, Allocator* alloc) {
    if (h_out.size() < t.size()) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    KEEL_TRY_ASSIGN(const stem::poly::ResidueResult res, stem::poly::residue(b, a, salloc));
    return analog_impulse_from_poles(res.r.as_ref(), res.p.as_ref(), t, true, {}, h_out, salloc);
}

void make_freq_grid(usize npts, bool whole, f64 fs, MutArrayRef<f64> w_rad,
                    MutArrayRef<f64> w_axis) noexcept {
    if (npts == 0u || w_rad.size() < npts) return;
    const f64 span_rad = whole ? kTau : keel::kPi;
    const f64 span_axis = (fs > 0.0) ? (whole ? fs : 0.5 * fs) : span_rad;
    const f64 inv_n = 1.0 / as<f64>(npts);
    for (usize k = 0u; k < npts; ++k) {
        const f64 fk = as<f64>(k);
        w_rad[k] = span_rad * fk * inv_n;
        if (!w_axis.empty() && k < w_axis.size()) {
            w_axis[k] = span_axis * fk * inv_n;
        }
    }
}

void hz_to_rad(ArrayRef<f64> f_hz, f64 fs, MutArrayRef<f64> w_rad) noexcept {
    const usize n = keel::min(f_hz.size(), w_rad.size());
    if (fs > 0.0) {
        const f64 scale = kTau / fs;
        for (usize k = 0u; k < n; ++k) w_rad[k] = f_hz[k] * scale;
    } else {
        for (usize k = 0u; k < n; ++k) w_rad[k] = f_hz[k];
    }
}

Error freqz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, ArrayRef<f64> w_rad,
                MutArrayRef<c64> h_out) noexcept {
    const usize n = w_rad.size();
    if (b_rows.empty() || a_rows.empty() || h_out.size() < n) return ErrorCode::InvalidArgument;
    const usize kb = b_rows.rows(), nb = b_rows.cols();
    const usize ka = a_rows.rows(), na = a_rows.cols();
    const usize k_sec = keel::max(kb, ka);
    for (usize k = 0u; k < n; ++k) {
        const c64 ejw(keel::cos(w_rad[k]), -keel::sin(w_rad[k]));
        c64 prod(1.0, 0.0);
        for (usize s = 0u; s < k_sec; ++s) {
            const usize sb = keel::min(s, kb - 1u);
            const usize sa = keel::min(s, ka - 1u);
            c64 num(0.0, 0.0), den(0.0, 0.0), ejwk(1.0, 0.0);
            for (usize j = 0u; j < nb; ++j) {
                num += c64(b_rows.at(sb, j), 0.0) * ejwk;
                ejwk *= ejw;
            }
            ejwk = c64(1.0, 0.0);
            for (usize j = 0u; j < na; ++j) {
                den += c64(a_rows.at(sa, j), 0.0) * ejwk;
                ejwk *= ejw;
            }
            prod *= (num / den);
        }
        h_out[k] = prod;
    }
    return Error::ok();
}

void phasez_from_h(ArrayRef<c64> h, MutArrayRef<f64> phi_out) noexcept {
    const usize n = keel::min(h.size(), phi_out.size());
    if (n == 0u) return;
    f64 max_mag = 0.0;
    for (usize k = 0u; k < n; ++k) max_mag = keel::max(max_mag, keel::abs(h[k]));
    const f64 zero_thresh = 1e-14 * keel::max(1.0, max_mag);
    for (usize k = 0u; k < n; ++k) {
        phi_out[k] = (keel::abs(h[k]) <= zero_thresh) ? Limits<f64>::quiet_nan()
                                                      : keel::atan2(h[k].imag(), h[k].real());
    }
    KEEL_ASSERT(unwrap_phase(phi_out.slice(0u, n), kTau, phi_out.slice(0u, n)).is_ok());
}

void phasedelay_from_phi(ArrayRef<f64> phi, ArrayRef<f64> freq_axis,
                         MutArrayRef<f64> pd_out) noexcept {
    const usize n = keel::min(keel::min(phi.size(), freq_axis.size()), pd_out.size());
    const f64 nan_val = Limits<f64>::quiet_nan();
    for (usize k = 0u; k < n; ++k) {
        pd_out[k] = (freq_axis[k] == 0.0 || !keel::is_finite(phi[k])) ? nan_val
                                                                      : (-phi[k] / freq_axis[k]);
    }
}

namespace {

void copy_mat_row(MatRef<f64> m, usize r, Array<f64>& dst) {
    const usize cols = m.cols();
    dst.resize(cols);
    for (usize j = 0u; j < cols; ++j) dst[j] = m.at(r, j);
}

void zerophase_poly_factor(ArrayRef<f64> p, ArrayRef<f64> w_rad, Array<f64>& hr_p,
                           Array<f64>& phi_p) {
    const usize npts = w_rad.size();
    f64 max_p = 0.0;
    for (usize i = 0u; i < p.size(); ++i) max_p = keel::max(max_p, keel::abs(p[i]));
    const f64 zero_eps = 1e-15 * max_p;

    usize d_end = p.size();
    while (d_end > 1u && keel::abs(p[d_end - 1u]) <= zero_eps) --d_end;
    usize d_lead = 0u;
    while (d_lead + 1u < d_end && keel::abs(p[d_lead]) <= zero_eps) ++d_lead;
    const usize act_len = d_end - d_lead;

    bool is_sym = true;
    bool is_anti = true;
    const f64 sym_tol = 1e-10 * max_p + 1e-12;
    for (usize i = 0u; i < act_len; ++i) {
        const f64 a = p[d_lead + i];
        const f64 b = p[d_end - 1u - i];
        if (keel::abs(a - b) > sym_tol) is_sym = false;
        if (keel::abs(a + b) > sym_tol) is_anti = false;
    }

    auto eval_p = [&](f64 w) noexcept -> c64 {
        const c64 ejw(keel::cos(w), -keel::sin(w));
        c64 acc(0.0, 0.0), pw(1.0, 0.0);
        for (usize i = 0u; i < d_end; ++i) {
            acc += c64(p[i], 0.0) * pw;
            pw *= ejw;
        }
        return acc;
    };

    if (is_sym || is_anti) {
        const f64 tau = 0.5 * as<f64>(d_lead + (d_end - 1u));
        for (usize k = 0u; k < npts; ++k) {
            const f64 w = w_rad[k];
            const c64 val = eval_p(w) * keel::polar(1.0, tau * w);
            if (is_sym) {
                hr_p[k] = val.real();
                phi_p[k] = -tau * w;
            } else {
                hr_p[k] = val.imag();
                phi_p[k] = keel::kHalfPi - tau * w;
            }
        }
        return;
    }

    for (usize k = 0u; k < npts; ++k) {
        const c64 val = eval_p(w_rad[k]);
        hr_p[k] = keel::abs(val);
        phi_p[k] = keel::atan2(val.imag(), val.real());
    }
    KEEL_ASSERT(unwrap_phase(phi_p.as_mut_ref().slice(0u, npts), kTau,
                             phi_p.as_mut_ref().slice(0u, npts)).is_ok());
}

} // namespace

Error grpdelay_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, ArrayRef<f64> w_rad,
                   MutArrayRef<f64> gd_out, Allocator* alloc) {
    const usize n = w_rad.size();
    if (b_rows.empty() || a_rows.empty() || gd_out.size() < n) return ErrorCode::InvalidArgument;
    keel::zero_n(gd_out.data(), n);
    if (n == 0u) return Error::ok();

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> brow(scratch.allocator()), arow(scratch.allocator()), gsec(n, 0.0, scratch.allocator());
    const usize kb = b_rows.rows(), ka = a_rows.rows();
    const usize k_sec = keel::max(kb, ka);
    for (usize s = 0u; s < k_sec; ++s) {
        copy_mat_row(b_rows, keel::min(s, kb - 1u), brow);
        copy_mat_row(a_rows, keel::min(s, ka - 1u), arow);
        KEEL_TRY(grpdelay_fvec(brow.as_ref(), arow.as_ref(), w_rad, 0.0, gsec.as_mut_ref(),
                               scratch.allocator()));
        for (usize k = 0u; k < n; ++k) gd_out[k] += gsec[k];
    }
    return Error::ok();
}

Error zerophase_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, ArrayRef<f64> w_rad,
                    MutArrayRef<f64> hr_out, MutArrayRef<f64> phi_out, Allocator* alloc) {
    const usize n = w_rad.size();
    if (b_rows.empty() || a_rows.empty() || hr_out.size() < n ||
        (!phi_out.empty() && phi_out.size() < n)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0u; k < n; ++k) {
        hr_out[k] = 1.0;
        if (!phi_out.empty()) phi_out[k] = 0.0;
    }
    if (n == 0u) return Error::ok();

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> brow(scratch.allocator()), arow(scratch.allocator());
    Array<f64> hr_b(n, 0.0, scratch.allocator()), phi_b(n, 0.0, scratch.allocator());
    Array<f64> hr_a(n, 0.0, scratch.allocator()), phi_a(n, 0.0, scratch.allocator());
    const usize kb = b_rows.rows(), ka = a_rows.rows();
    const usize k_sec = keel::max(kb, ka);
    for (usize s = 0u; s < k_sec; ++s) {
        copy_mat_row(b_rows, keel::min(s, kb - 1u), brow);
        copy_mat_row(a_rows, keel::min(s, ka - 1u), arow);
        zerophase_poly_factor(brow.as_ref(), w_rad, hr_b, phi_b);
        zerophase_poly_factor(arow.as_ref(), w_rad, hr_a, phi_a);
        for (usize k = 0u; k < n; ++k) {
            hr_out[k] *= (hr_a[k] != 0.0) ? (hr_b[k] / hr_a[k]) : 0.0;
            if (!phi_out.empty()) phi_out[k] += (phi_b[k] - phi_a[k]);
        }
    }
    return Error::ok();
}

Result<usize> impzlength_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, f64 tol, Allocator* alloc) {
    if (b_rows.empty() || a_rows.empty() || !keel::is_finite(tol) || !(tol > 0.0 && tol < 1.0)) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> brow(scratch.allocator()), arow(scratch.allocator());
    const usize kb = b_rows.rows(), ka = a_rows.rows();
    const usize k_sec = keel::max(kb, ka);
    f64 max_rho = 0.0;
    usize fir_taps_sum = 0u;
    bool all_fir = true;
    for (usize s = 0u; s < k_sec; ++s) {
        copy_mat_row(b_rows, keel::min(s, kb - 1u), brow);
        copy_mat_row(a_rows, keel::min(s, ka - 1u), arow);
        usize b_act = brow.size();
        while (b_act > 1u && keel::abs(brow[b_act - 1u]) <= 1e-12) --b_act;
        if (b_act > 0u) fir_taps_sum += (b_act - 1u);
        usize a_act = arow.size();
        while (a_act > 1u && keel::abs(arow[a_act - 1u]) <= 1e-12) --a_act;
        if (a_act >= 2u) {
            all_fir = false;
            KEEL_TRY_ASSIGN(const Array<c64> r,
                            stem::poly::roots(arow.as_ref().slice(0u, a_act), scratch.allocator()));
            for (usize i = 0u; i < r.size(); ++i) {
                max_rho = keel::max(max_rho, keel::abs(r[i]));
            }
        }
    }
    if (all_fir || !(max_rho > 0.0)) return fir_taps_sum + 1u;
    if (max_rho >= 1.0) return usize{8192u};
    const f64 n_est = keel::log(tol) / keel::log(max_rho);
    i64 n_int = as<i64>(keel::floor(n_est));
    if (n_int < 1) n_int = 1;
    if (n_int > 8192) n_int = 8192;
    return as<usize>(n_int);
}

namespace {

Error step_or_impz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, usize n, f64 fs, bool is_step,
                       MutArrayRef<f64> y_out, MutArrayRef<f64> t_out, Allocator* alloc) {
    if (b_rows.empty() || a_rows.empty() || y_out.size() < n ||
        (!t_out.empty() && t_out.size() < n)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0u) return Error::ok();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> brow(scratch.allocator()), arow(scratch.allocator());
    Array<f64> cur(n, is_step ? 1.0 : 0.0, scratch.allocator());
    if (!is_step) cur[0] = 1.0;
    const usize kb = b_rows.rows(), ka = a_rows.rows();
    const usize k_sec = keel::max(kb, ka);
    for (usize s = 0u; s < k_sec; ++s) {
        copy_mat_row(b_rows, keel::min(s, kb - 1u), brow);
        copy_mat_row(a_rows, keel::min(s, ka - 1u), arow);
        if (arow.empty() || arow[0] == 0.0) return ErrorCode::InvalidArgument;
        const f64 a0 = arow[0];
        for (usize j = 0u; j < brow.size(); ++j) brow[j] /= a0;
        for (usize j = 0u; j < arow.size(); ++j) arow[j] /= a0;
        KEEL_TRY(filter_df2t(brow.as_ref(), arow.as_ref(), cur.as_ref(), y_out.slice(0u, n),
                             scratch.allocator()));
        keel::copy_n(y_out.data(), n, cur.data());
    }
    if (!t_out.empty()) {
        const f64 dt = (fs > 0.0) ? (1.0 / fs) : 1.0;
        for (usize i = 0u; i < n; ++i) t_out[i] = as<f64>(i) * dt;
    }
    return Error::ok();
}

template <typename T>
Error spectrogram_fvec_tpl(ArrayRef<T> x, ArrayRef<f64> win, usize noverlap, ArrayRef<f64> fvec,
                           f64 fs, MutMatRef<c64> s_out, MutArrayRef<f64> t_out) noexcept {
    const usize nx = x.size(), l_win = win.size(), nf = fvec.size();
    if (l_win == 0u || l_win > nx || noverlap >= l_win || !(fs > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize step = l_win - noverlap;
    const usize n_seg = (nx - l_win) / step + 1u;
    if (s_out.rows() != nf || s_out.cols() != n_seg || t_out.size() < n_seg) {
        return ErrorCode::InvalidArgument;
    }
    c64* sd = s_out.data();
    for (usize m = 0u; m < n_seg; ++m) {
        const usize start = m * step;
        t_out[m] = (as<f64>(start) + 0.5 * as<f64>(l_win)) / fs;
        for (usize k = 0u; k < nf; ++k) {
            const f64 w = kTau * fvec[k] / fs;
            const c64 ejw(keel::cos(w), -keel::sin(w));
            c64 acc(0.0, 0.0), ejwn(1.0, 0.0);
            for (usize n = 0u; n < l_win; ++n) {
                acc += c64(x[start + n]) * win[n] * ejwn;
                ejwn *= ejw;
            }
            sd[m * nf + k] = acc;
        }
    }
    return Error::ok();
}

} // namespace

Error impz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, usize n, f64 fs, MutArrayRef<f64> h_out,
               MutArrayRef<f64> t_out, Allocator* alloc) {
    return step_or_impz_ctf(b_rows, a_rows, n, fs, false, h_out, t_out, alloc);
}

Error stepz_ctf(MatRef<f64> b_rows, MatRef<f64> a_rows, usize n, f64 fs, MutArrayRef<f64> s_out,
                MutArrayRef<f64> t_out, Allocator* alloc) {
    return step_or_impz_ctf(b_rows, a_rows, n, fs, true, s_out, t_out, alloc);
}

Error spectrogram_fvec(ArrayRef<f64> x, ArrayRef<f64> win, usize noverlap, ArrayRef<f64> fvec,
                       f64 fs, MutMatRef<c64> s_out, MutArrayRef<f64> t_out) noexcept {
    return spectrogram_fvec_tpl(x, win, noverlap, fvec, fs, s_out, t_out);
}

Error spectrogram_fvec(ArrayRef<c64> x, ArrayRef<f64> win, usize noverlap, ArrayRef<f64> fvec,
                       f64 fs, MutMatRef<c64> s_out, MutArrayRef<f64> t_out) noexcept {
    return spectrogram_fvec_tpl(x, win, noverlap, fvec, fs, s_out, t_out);
}

void spectrogram_spectrum(MatRef<c64> s, ArrayRef<f64> win, f64 fs, StftRange range,
                          bool nfft_even, bool power_mode, f64 min_thresh_db, bool is_fvec,
                          ArrayRef<f64> fvec, bool is_real_in, MutMatRef<f64> ps_out) noexcept {
    const usize r = s.rows(), c = s.cols();
    if (ps_out.rows() != r || ps_out.cols() != c) return;
    f64 w_sum = 0.0, w_sq = 0.0;
    for (usize i = 0u; i < win.size(); ++i) {
        w_sum += win[i];
        w_sq += win[i] * win[i];
    }
    const f64 denom = power_mode ? (w_sum * w_sum) : (fs * w_sq);
    const bool has_thresh = keel::is_finite(min_thresh_db);
    const f64 lin_thresh = has_thresh ? keel::pow(10.0, 0.1 * min_thresh_db) : 0.0;
    const c64* sd = s.data();
    f64* pd = ps_out.data();
    for (usize k = 0u; k < r; ++k) {
        f64 scale = 1.0;
        if (range == StftRange::OneSided && is_real_in) {
            if (is_fvec) {
                if (k < fvec.size() && fvec[k] > 0.0 && fvec[k] < 0.5 * fs) scale = 2.0;
            } else if (k > 0u && (!nfft_even || k + 1u < r)) {
                scale = 2.0;
            }
        }
        for (usize m = 0u; m < c; ++m) {
            f64 v = (denom > 0.0) ? (scale * keel::norm(sd[m * r + k]) / denom) : 0.0;
            if (has_thresh && v < lin_thresh) v = 0.0;
            pd[m * r + k] = v;
        }
    }
}

void transpose_mat(MatRef<f64> in, MutMatRef<f64> out) noexcept {
    const usize r = in.rows(), c = in.cols();
    if (out.rows() != c || out.cols() != r) return;
    const f64* src = in.data();
    f64* dst = out.data();
    for (usize j = 0u; j < c; ++j) {
        for (usize i = 0u; i < r; ++i) dst[i * c + j] = src[j * r + i];
    }
}

void transpose_mat(MatRef<c64> in, MutMatRef<c64> out) noexcept {
    const usize r = in.rows(), c = in.cols();
    if (out.rows() != c || out.cols() != r) return;
    const c64* src = in.data();
    c64* dst = out.data();
    for (usize j = 0u; j < c; ++j) {
        for (usize i = 0u; i < r; ++i) dst[i * c + j] = src[j * r + i];
    }
}

void transpose_pages_3d(ArrayRef<c64> in, usize rows, usize cols, usize pages,
                        MutArrayRef<c64> out) noexcept {
    const usize page_sz = rows * cols;
    if (in.size() < page_sz * pages || out.size() < page_sz * pages) return;
    for (usize p = 0u; p < pages; ++p) {
        const c64* sp = in.data() + p * page_sz;
        c64* dp = out.data() + p * page_sz;
        for (usize j = 0u; j < cols; ++j) {
            for (usize i = 0u; i < rows; ++i) dp[i * cols + j] = sp[j * rows + i];
        }
    }
}

void filter_tfd_freq_limits(MatRef<f64> p, ArrayRef<f64> f, f64 fmin, f64 fmax,
                            Array<f64>& p_sub, Array<f64>& f_sub, Allocator* alloc) {
    const usize nf = p.rows(), nt = p.cols();
    f_sub = Array<f64>(alloc);
    Array<usize> idx(alloc);
    for (usize k = 0u; k < keel::min(nf, f.size()); ++k) {
        if (f[k] >= fmin && f[k] <= fmax) {
            idx.push_back(k);
            f_sub.push_back(f[k]);
        }
    }
    const usize nkeep = idx.size();
    p_sub = Array<f64>(nkeep * nt, 0.0, alloc);
    const f64* sp = p.data();
    for (usize j = 0u; j < nt; ++j) {
        for (usize r = 0u; r < nkeep; ++r) p_sub[j * nkeep + r] = sp[j * nf + idx[r]];
    }
}

void scale_inplace(MutArrayRef<f64> a, f64 factor) noexcept {
    for (usize i = 0u; i < a.size(); ++i) a[i] *= factor;
}

template <typename T>
Error xcorr_matrix_auto_tpl(MatRef<T> x, i32 maxlag, XcorrScale scale, bool is_xcov,
                            MutMatRef<T> r_out, MutArrayRef<f64> lags_out, Allocator* alloc) {
    const usize rows = x.rows(), cols = x.cols();
    const usize out_len = xcov_length(rows, rows, maxlag);
    if (r_out.rows() != out_len || r_out.cols() != cols * cols ||
        (!lags_out.empty() && lags_out.size() != out_len)) {
        return ErrorCode::InvalidArgument;
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize i = 0u; i < cols; ++i) {
        const ArrayRef<T> xi(x.data() + i * rows, rows);
        for (usize j = 0u; j < cols; ++j) {
            const ArrayRef<T> xj(x.data() + j * rows, rows);
            const MutArrayRef<T> dst(r_out.data() + (i * cols + j) * out_len, out_len);
            const MutArrayRef<f64> lr = (i == 0u && j == 0u) ? lags_out : MutArrayRef<f64>{};
            KEEL_TRY(is_xcov ? xcov(xi, xj, maxlag, scale, dst, lr, scratch.allocator())
                             : xcorr(xi, xj, maxlag, scale, dst, lr, scratch.allocator()));
        }
    }
    return Error::ok();
}

Error xcorr_matrix_auto(MatRef<f64> x, i32 maxlag, XcorrScale scale, bool is_xcov,
                        MutMatRef<f64> r_out, MutArrayRef<f64> lags_out, Allocator* alloc) {
    return xcorr_matrix_auto_tpl(x, maxlag, scale, is_xcov, r_out, lags_out, alloc);
}

Error xcorr_matrix_auto(MatRef<c64> x, i32 maxlag, XcorrScale scale, bool is_xcov,
                        MutMatRef<c64> r_out, MutArrayRef<f64> lags_out, Allocator* alloc) {
    return xcorr_matrix_auto_tpl(x, maxlag, scale, is_xcov, r_out, lags_out, alloc);
}

Error finddelay_cols(MatRef<f64> x, MatRef<f64> y, i64 maxlag, bool has_maxlag, MutArrayRef<f64> out,
                     Allocator* alloc) {
    const usize cx = x.cols(), cy = y.cols();
    const usize n_cols = keel::max(cx, cy);
    if ((cx != cy && cx != 1u && cy != 1u) || out.size() < n_cols) {
        return ErrorCode::InvalidArgument;
    }
    if (has_maxlag && maxlag == 0) {
        keel::zero_n(out.data(), n_cols);
        return Error::ok();
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    for (usize c = 0u; c < n_cols; ++c) {
        const ArrayRef<f64> xc(x.data() + ((cx == 1u) ? 0u : c) * x.rows(), x.rows());
        const ArrayRef<f64> yc(y.data() + ((cy == 1u) ? 0u : c) * y.rows(), y.rows());
        KEEL_TRY_ASSIGN(const i64 d, finddelay(xc, yc, maxlag, scratch.allocator()));
        out[c] = as<f64>(d);
    }
    return Error::ok();
}

Error pulstran_eval_ext(ArrayRef<f64> t, ArrayRef<f64> delays, ArrayRef<f64> gains,
                        Error (*cb)(ArrayRef<f64> shifted, MutArrayRef<f64> pulse, void* ctx),
                        void* ctx, MutArrayRef<f64> out, Allocator* alloc) {
    const usize n = t.size();
    if (!cb || out.size() != n || (!gains.empty() && gains.size() != delays.size())) {
        return ErrorCode::InvalidArgument;
    }
    f64* dst = out.data();
    keel::zero_n(dst, n);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> shifted(n, 0.0, scratch.allocator());
    Array<f64> pulse(n, 0.0, scratch.allocator());
    for (usize k = 0u; k < delays.size(); ++k) {
        const f64 dk = delays[k];
        const f64 gk = gains.empty() ? 1.0 : gains[k];
        for (usize i = 0u; i < n; ++i) {
            shifted[i] = t[i] - dk;
        }
        KEEL_TRY(cb(shifted.as_ref(), pulse.as_mut_ref(), ctx));
        for (usize i = 0u; i < n; ++i) {
            dst[i] += gk * pulse[i];
        }
    }
    return Error::ok();
}

} // namespace stem::signal
