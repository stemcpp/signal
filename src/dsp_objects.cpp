#include "stem/signal_stream.h"

namespace stem::signal {

using keel::as;
using keel::ErrorCode;

void IirFilterBank::reset() noexcept {
    states.clear();
    is_complex = false;
}

Error IirFilterBank::clone_into(IirFilterBank& dst, Allocator* alloc) const {
    auto* a = alloc ? alloc : keel::default_allocator();
    dst.states = Array<Array<c64>>(a);
    dst.is_complex = is_complex;
    dst.states.reserve(states.size());
    for (usize i = 0u; i < states.size(); ++i) {
        dst.states.push_back(states[i].clone(a));
    }
    return Error::ok();
}

static Error prepare_iir_states(Array<Array<c64>>& states, usize n_cols, usize n_state,
                                Allocator* alloc) {
    auto* a = alloc ? alloc : keel::default_allocator();
    if (states.size() != n_cols) {
        states.clear();
        states.reserve(n_cols);
        for (usize ch = 0u; ch < n_cols; ++ch) {
            states.push_back(Array<c64>(n_state, c64{0.0, 0.0}, a));
        }
    } else {
        for (usize ch = 0u; ch < n_cols; ++ch) {
            if (states[ch].size() != n_state) {
                states[ch].resize(n_state, c64{0.0, 0.0});
            }
        }
    }
    return Error::ok();
}

Error IirFilterBank::step_real(ArrayRef<f64> num, ArrayRef<f64> den, MatRef<f64> x,
                               MutMatRef<f64> y, Allocator* alloc) {
    const usize nb = num.size();
    const usize na = den.size();
    if (nb == 0u || na == 0u || den[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    if (is_complex) {
        return ErrorCode::InvalidData;
    }
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    if (y.rows() != n_rows || y.cols() != n_cols) {
        return ErrorCode::InvalidArgument;
    }
    const f64 a0 = den[0];
    const usize n_order = keel::max(nb, na);
    const usize n_state = (n_order > 0u) ? (n_order - 1u) : 0u;
    KEEL_TRY(prepare_iir_states(states, n_cols, n_state, alloc));

    const f64 b0 = num[0] / a0;
    const f64* x_ptr = x.data();
    f64* y_ptr = y.data();
    for (usize ch = 0u; ch < n_cols; ++ch) {
        auto& z = states[ch];
        for (usize r = 0u; r < n_rows; ++r) {
            const usize idx = r + ch * n_rows;
            const f64 xin = x_ptr[idx];
            const f64 z0 = (n_state > 0u) ? z[0].real() : 0.0;
            const f64 yout = b0 * xin + z0;
            for (usize k = 0u; k < n_state; ++k) {
                const f64 bk = (k + 1u < nb) ? (num[k + 1u] / a0) : 0.0;
                const f64 ak = (k + 1u < na) ? (den[k + 1u] / a0) : 0.0;
                const f64 znext = (k + 1u < n_state) ? z[k + 1u].real() : 0.0;
                z[k] = c64{bk * xin - ak * yout + znext, 0.0};
            }
            y_ptr[idx] = yout;
        }
    }
    return Error::ok();
}

Error IirFilterBank::step_complex(ArrayRef<f64> num, ArrayRef<f64> den, MatRef<c64> x,
                                  MutMatRef<c64> y, Allocator* alloc) {
    const usize nb = num.size();
    const usize na = den.size();
    if (nb == 0u || na == 0u || den[0] == 0.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    if (y.rows() != n_rows || y.cols() != n_cols) {
        return ErrorCode::InvalidArgument;
    }
    is_complex = true;
    const f64 a0 = den[0];
    const usize n_order = keel::max(nb, na);
    const usize n_state = (n_order > 0u) ? (n_order - 1u) : 0u;
    KEEL_TRY(prepare_iir_states(states, n_cols, n_state, alloc));

    const f64 b0 = num[0] / a0;
    const c64* x_ptr = x.data();
    c64* y_ptr = y.data();
    for (usize ch = 0u; ch < n_cols; ++ch) {
        auto& z = states[ch];
        for (usize r = 0u; r < n_rows; ++r) {
            const usize idx = r + ch * n_rows;
            const c64 xin = x_ptr[idx];
            const c64 z0 = (n_state > 0u) ? z[0] : c64{0.0, 0.0};
            const c64 yout{b0 * xin.real() + z0.real(), b0 * xin.imag() + z0.imag()};
            for (usize k = 0u; k < n_state; ++k) {
                const f64 bk = (k + 1u < nb) ? (num[k + 1u] / a0) : 0.0;
                const f64 ak = (k + 1u < na) ? (den[k + 1u] / a0) : 0.0;
                const c64 znext = (k + 1u < n_state) ? z[k + 1u] : c64{0.0, 0.0};
                z[k] = c64{
                    bk * xin.real() - ak * yout.real() + znext.real(),
                    bk * xin.imag() - ak * yout.imag() + znext.imag(),
                };
            }
            y_ptr[idx] = yout;
        }
    }
    return Error::ok();
}

void FirInterpolatorBank::reset() noexcept {
    delay.clear();
    is_complex = false;
}

void FirInterpolatorBank::ensure_default_filter(Allocator* alloc) {
    if (!num.empty()) {
        return;
    }
    auto* a = alloc ? alloc : keel::default_allocator();
    num = Array<f64>(a);
    const i32 l_fac = keel::max<i32>(1, factor);
    const i32 half_len = 12 * l_fac;
    const usize n_taps = as<usize>(2 * half_len + 1);
    num.resize(n_taps, 0.0);
    const f64 fc = 0.5 / as<f64>(l_fac);
    for (usize k = 0u; k < n_taps; ++k) {
        const f64 n = as<f64>(k) - as<f64>(half_len);
        const f64 sinc_v = (n == 0.0) ? (2.0 * fc)
                                      : (keel::sin(keel::kTau * fc * n) / (keel::kPi * n));
        const f64 win = 0.54 - 0.46 * keel::cos(keel::kTau * as<f64>(k) / as<f64>(n_taps - 1u));
        num[k] = as<f64>(l_fac) * sinc_v * win;
    }
}

Error FirInterpolatorBank::clone_into(FirInterpolatorBank& dst, Allocator* alloc) const {
    auto* a = alloc ? alloc : keel::default_allocator();
    dst.factor = factor;
    dst.num = num.clone(a);
    dst.is_complex = is_complex;
    dst.delay = Array<Array<c64>>(a);
    dst.delay.reserve(delay.size());
    for (usize i = 0u; i < delay.size(); ++i) {
        dst.delay.push_back(delay[i].clone(a));
    }
    return Error::ok();
}

Error FirInterpolatorBank::step_real(MatRef<f64> x, MutMatRef<f64> y, Allocator* alloc) {
    if (is_complex) {
        return ErrorCode::InvalidData;
    }
    ensure_default_filter(alloc);
    auto* a = alloc ? alloc : keel::default_allocator();
    const usize l_fac = as<usize>(keel::max<i32>(1, factor));
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    const usize out_rows = n_rows * l_fac;
    if (y.rows() != out_rows || y.cols() != n_cols || num.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize hist_init = num.size() > 0u ? (num.size() - 1u) : 0u;
    KEEL_TRY(prepare_iir_states(delay, n_cols, hist_init, a));

    const f64* x_ptr = x.data();
    f64* y_ptr = y.data();
    for (usize ch = 0u; ch < n_cols; ++ch) {
        auto& buf = delay[ch];
        const usize hist_len = buf.size();
        for (usize r = 0u; r < n_rows; ++r) {
            const f64 xin = x_ptr[r + ch * n_rows];
            for (usize sub = 0u; sub < l_fac; ++sub) {
                const f64 s = (sub == 0u) ? xin : 0.0;
                f64 acc = num[0] * s;
                for (usize k = 0u; k < hist_len; ++k) {
                    acc += num[k + 1u] * buf[k].real();
                }
                for (usize k = hist_len; k > 1u; --k) {
                    buf[k - 1u] = buf[k - 2u];
                }
                if (hist_len > 0u) {
                    buf[0] = c64{s, 0.0};
                }
                y_ptr[(r * l_fac + sub) + ch * out_rows] = acc;
            }
        }
    }
    return Error::ok();
}

Error FirInterpolatorBank::step_complex(MatRef<c64> x, MutMatRef<c64> y, Allocator* alloc) {
    ensure_default_filter(alloc);
    auto* a = alloc ? alloc : keel::default_allocator();
    is_complex = true;
    const usize l_fac = as<usize>(keel::max<i32>(1, factor));
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    const usize out_rows = n_rows * l_fac;
    if (y.rows() != out_rows || y.cols() != n_cols || num.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize hist_init = num.size() > 0u ? (num.size() - 1u) : 0u;
    KEEL_TRY(prepare_iir_states(delay, n_cols, hist_init, a));

    const c64* x_ptr = x.data();
    c64* y_ptr = y.data();
    for (usize ch = 0u; ch < n_cols; ++ch) {
        auto& buf = delay[ch];
        const usize hist_len = buf.size();
        for (usize r = 0u; r < n_rows; ++r) {
            const c64 xin = x_ptr[r + ch * n_rows];
            for (usize sub = 0u; sub < l_fac; ++sub) {
                const c64 s = (sub == 0u) ? xin : c64{0.0, 0.0};
                f64 acc_re = num[0] * s.real();
                f64 acc_im = num[0] * s.imag();
                for (usize k = 0u; k < hist_len; ++k) {
                    acc_re += num[k + 1u] * buf[k].real();
                    acc_im += num[k + 1u] * buf[k].imag();
                }
                for (usize k = hist_len; k > 1u; --k) {
                    buf[k - 1u] = buf[k - 2u];
                }
                if (hist_len > 0u) {
                    buf[0] = s;
                }
                y_ptr[(r * l_fac + sub) + ch * out_rows] = c64{acc_re, acc_im};
            }
        }
    }
    return Error::ok();
}

void VarFracDelayBank::reset() noexcept {
    rings.clear();
    ring_cap = 0u;
    head = 0u;
    filled = 0u;
    is_complex = false;
}

Error VarFracDelayBank::clone_into(VarFracDelayBank& dst, Allocator* alloc) const {
    auto* a = alloc ? alloc : keel::default_allocator();
    dst.max_delay = max_delay;
    dst.init_cond = init_cond;
    dst.ring_cap = ring_cap;
    dst.head = head;
    dst.filled = filled;
    dst.is_complex = is_complex;
    dst.rings = Array<Array<c64>>(a);
    dst.rings.reserve(rings.size());
    for (usize i = 0u; i < rings.size(); ++i) {
        dst.rings.push_back(rings[i].clone(a));
    }
    return Error::ok();
}

static void ensure_vfd_rings(VarFracDelayBank& bank, usize n_cols, ArrayRef<f64> delay,
                             Allocator* alloc) {
    auto* a = alloc ? alloc : keel::default_allocator();
    f64 max_d = 0.0;
    const f64 max_df = as<f64>(bank.max_delay);
    for (usize i = 0u; i < delay.size(); ++i) {
        const f64 dv = keel::clamp(delay[i], 0.0, max_df);
        if (dv > max_d) {
            max_d = dv;
        }
    }
    const usize req_cap = as<usize>(keel::floor(max_d)) + 4u;
    const usize max_cap = as<usize>(bank.max_delay) + 4u;
    const usize target_cap = keel::min(max_cap, keel::max<usize>(req_cap, 64u));

    if (bank.rings.size() != n_cols) {
        bank.rings.clear();
        bank.rings.reserve(n_cols);
        for (usize ch = 0u; ch < n_cols; ++ch) {
            bank.rings.push_back(Array<c64>(target_cap, c64{bank.init_cond, 0.0}, a));
        }
        bank.ring_cap = target_cap;
        bank.head = 0u;
        bank.filled = 0u;
    } else if (target_cap > bank.ring_cap) {
        const usize old_cap = bank.ring_cap;
        const usize keep = keel::min(bank.filled, old_cap);
        for (usize ch = 0u; ch < n_cols; ++ch) {
            Array<c64> nr(target_cap, c64{bank.init_cond, 0.0}, a);
            for (usize k = 0u; k < keep; ++k) {
                const usize old_idx = (bank.head + old_cap - keep + k) % old_cap;
                nr[k] = bank.rings[ch][old_idx];
            }
            bank.rings[ch] = keel::move(nr);
        }
        bank.ring_cap = target_cap;
        bank.head = keep % target_cap;
        bank.filled = keep;
    }
}

Error VarFracDelayBank::step_real(MatRef<f64> x, ArrayRef<f64> delay, MutMatRef<f64> y,
                                  Allocator* alloc) {
    if (is_complex) {
        return ErrorCode::InvalidData;
    }
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    if (y.rows() != n_rows || y.cols() != n_cols || delay.empty()) {
        return ErrorCode::InvalidArgument;
    }
    ensure_vfd_rings(*this, n_cols, delay, alloc);

    const usize cap = ring_cap;
    const usize d_num = delay.size();
    const f64 d_max_f = as<f64>(max_delay);
    const f64* x_ptr = x.data();
    f64* y_ptr = y.data();

    for (usize r = 0u; r < n_rows; ++r) {
        const usize cur_pos = head;
        for (usize ch = 0u; ch < n_cols; ++ch) {
            const usize idx = r + ch * n_rows;
            const f64 xin = x_ptr[idx];
            rings[ch][cur_pos] = c64{xin, 0.0};

            const f64 d_raw = (d_num == 1u)
                ? delay[0]
                : (d_num == n_rows ? delay[r] : delay[idx % d_num]);
            const f64 d = keel::clamp(d_raw, 0.0, d_max_f);
            const usize d0 = as<usize>(keel::floor(d));
            const f64 frac = d - as<f64>(d0);

            auto sample_at = [&](usize lag) -> f64 {
                if (lag > filled || lag >= cap) {
                    return init_cond;
                }
                return rings[ch][(cur_pos + cap - lag) % cap].real();
            };

            const f64 s0 = sample_at(d0);
            const f64 s1 = (frac > 0.0) ? sample_at(d0 + 1u) : s0;
            y_ptr[idx] = (1.0 - frac) * s0 + frac * s1;
        }
        head = (head + 1u) % cap;
        if (filled < cap) {
            ++filled;
        }
    }
    return Error::ok();
}

Error VarFracDelayBank::step_complex(MatRef<c64> x, ArrayRef<f64> delay, MutMatRef<c64> y,
                                     Allocator* alloc) {
    const usize n_rows = x.rows();
    const usize n_cols = x.cols();
    if (y.rows() != n_rows || y.cols() != n_cols || delay.empty()) {
        return ErrorCode::InvalidArgument;
    }
    is_complex = true;
    ensure_vfd_rings(*this, n_cols, delay, alloc);

    const usize cap = ring_cap;
    const usize d_num = delay.size();
    const f64 d_max_f = as<f64>(max_delay);
    const c64* x_ptr = x.data();
    c64* y_ptr = y.data();

    for (usize r = 0u; r < n_rows; ++r) {
        const usize cur_pos = head;
        for (usize ch = 0u; ch < n_cols; ++ch) {
            const usize idx = r + ch * n_rows;
            const c64 xin = x_ptr[idx];
            rings[ch][cur_pos] = xin;

            const f64 d_raw = (d_num == 1u)
                ? delay[0]
                : (d_num == n_rows ? delay[r] : delay[idx % d_num]);
            const f64 d = keel::clamp(d_raw, 0.0, d_max_f);
            const usize d0 = as<usize>(keel::floor(d));
            const f64 frac = d - as<f64>(d0);

            auto sample_at = [&](usize lag) -> c64 {
                if (lag > filled || lag >= cap) {
                    return c64{init_cond, 0.0};
                }
                return rings[ch][(cur_pos + cap - lag) % cap];
            };

            const c64 s0 = sample_at(d0);
            const c64 s1 = (frac > 0.0) ? sample_at(d0 + 1u) : s0;
            y_ptr[idx] = c64{
                (1.0 - frac) * s0.real() + frac * s1.real(),
                (1.0 - frac) * s0.imag() + frac * s1.imag(),
            };
        }
        head = (head + 1u) % cap;
        if (filled < cap) {
            ++filled;
        }
    }
    return Error::ok();
}

} // namespace stem::signal
