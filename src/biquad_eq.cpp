#include "stem/signal.h"

#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

template <typename T>
bool valid_rbj_params(T freq_hz, T fs_hz, T q) noexcept {
    if (!keel::is_finite(freq_hz) || !keel::is_finite(fs_hz) || !keel::is_finite(q)) {
        return false;
    }
    if (!(fs_hz > as<T>(0)) || !(q > as<T>(0))) {
        return false;
    }
    return (freq_hz > as<T>(0)) && (freq_hz < as<T>(0.5) * fs_hz);
}

template <typename T>
BiquadCoeffs<T> norm_biquad(f64 b0, f64 b1, f64 b2, f64 a0, f64 a1, f64 a2) noexcept {
    const f64 inv_a0 = 1.0 / a0;
    return BiquadCoeffs<T>{
        as<T>(b0 * inv_a0),
        as<T>(b1 * inv_a0),
        as<T>(b2 * inv_a0),
        as<T>(a1 * inv_a0),
        as<T>(a2 * inv_a0),
    };
}

} // namespace

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_lowpass(T freq_hz, T fs_hz, T q) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    const f64 omc = 1.0 - c;
    return norm_biquad<T>(0.5 * omc, omc, 0.5 * omc, 1.0 + alpha, -2.0 * c, 1.0 - alpha);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_highpass(T freq_hz, T fs_hz, T q) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    const f64 opc = 1.0 + c;
    return norm_biquad<T>(0.5 * opc, -opc, 0.5 * opc, 1.0 + alpha, -2.0 * c, 1.0 - alpha);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_bandpass_skirt(T freq_hz, T fs_hz, T q) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    return norm_biquad<T>(0.5 * s, 0.0, -0.5 * s, 1.0 + alpha, -2.0 * c, 1.0 - alpha);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_bandpass_peak(T freq_hz, T fs_hz, T q) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    return norm_biquad<T>(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_notch(T freq_hz, T fs_hz, T q) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    return norm_biquad<T>(1.0, -2.0 * c, 1.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_allpass(T freq_hz, T fs_hz, T q) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    return norm_biquad<T>(1.0 - alpha, -2.0 * c, 1.0 + alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_peaking_db(T freq_hz, T fs_hz, T q, T gain_db) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, q) || !keel::is_finite(gain_db)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 a_lin = keel::pow(10.0, as<f64>(gain_db) / 40.0);
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(q));
    const f64 alpha_mul = alpha * a_lin;
    const f64 alpha_div = alpha / a_lin;
    return norm_biquad<T>(1.0 + alpha_mul, -2.0 * c, 1.0 - alpha_mul, 1.0 + alpha_div, -2.0 * c,
                          1.0 - alpha_div);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_lowshelf_db(T freq_hz, T fs_hz, T slope_or_q, T gain_db) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, slope_or_q) || !keel::is_finite(gain_db)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 a_lin = keel::pow(10.0, as<f64>(gain_db) / 40.0);
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(slope_or_q));
    const f64 beta = 2.0 * keel::sqrt(a_lin) * alpha;
    const f64 ap1 = a_lin + 1.0;
    const f64 am1 = a_lin - 1.0;
    const f64 b0 = a_lin * (ap1 - am1 * c + beta);
    const f64 b1 = 2.0 * a_lin * (am1 - ap1 * c);
    const f64 b2 = a_lin * (ap1 - am1 * c - beta);
    const f64 a0 = ap1 + am1 * c + beta;
    const f64 a1 = -2.0 * (am1 + ap1 * c);
    const f64 a2 = ap1 + am1 * c - beta;
    return norm_biquad<T>(b0, b1, b2, a0, a1, a2);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_highshelf_db(T freq_hz, T fs_hz, T slope_or_q, T gain_db) noexcept {
    if (!valid_rbj_params(freq_hz, fs_hz, slope_or_q) || !keel::is_finite(gain_db)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 a_lin = keel::pow(10.0, as<f64>(gain_db) / 40.0);
    const f64 w0 = kTau * as<f64>(freq_hz) / as<f64>(fs_hz);
    const f64 c = keel::cos(w0);
    const f64 s = keel::sin(w0);
    const f64 alpha = s / (2.0 * as<f64>(slope_or_q));
    const f64 beta = 2.0 * keel::sqrt(a_lin) * alpha;
    const f64 ap1 = a_lin + 1.0;
    const f64 am1 = a_lin - 1.0;
    const f64 b0 = a_lin * (ap1 + am1 * c + beta);
    const f64 b1 = -2.0 * a_lin * (am1 + ap1 * c);
    const f64 b2 = a_lin * (ap1 + am1 * c - beta);
    const f64 a0 = ap1 - am1 * c + beta;
    const f64 a1 = 2.0 * (am1 - ap1 * c);
    const f64 a2 = ap1 - am1 * c - beta;
    return norm_biquad<T>(b0, b1, b2, a0, a1, a2);
}

template <typename T>
    requires(keel::IsSame<T, f32> || keel::IsSame<T, f64>)
Result<BiquadCoeffs<T>> biquad_dc_block(T pole_r) noexcept {
    if (!keel::is_finite(pole_r) || !(pole_r > as<T>(0)) || !(pole_r < as<T>(1))) {
        return ErrorCode::InvalidArgument;
    }
    const f64 r = as<f64>(pole_r);
    const f64 g = 0.5 * (1.0 + r);
    return BiquadCoeffs<T>{as<T>(g), as<T>(-g), as<T>(0), as<T>(-r), as<T>(0)};
}

Error biquad_df2t(const BiquadCoeffs<f64>& c, ArrayRef<f64> x, MutArrayRef<f64> y) noexcept {
    return biquad_df2t(c.b0, c.b1, c.b2, c.a1, c.a2, x, y);
}

Error biquad_df2t(const BiquadCoeffs<f32>& c, ArrayRef<f32> x, MutArrayRef<f32> y) noexcept {
    return biquad_df2t(c.b0, c.b1, c.b2, c.a1, c.a2, x, y);
}

Result<BiquadState> biquad_df2t_state(const BiquadCoeffs<f64>& c, ArrayRef<f64> x,
                                      BiquadState init_state, MutArrayRef<f64> y) noexcept {
    return biquad_df2t_state(c.b0, c.b1, c.b2, c.a1, c.a2, x, init_state, y);
}

Result<BiquadStateF32> biquad_df2t_state(const BiquadCoeffs<f32>& c, ArrayRef<f32> x,
                                         BiquadStateF32 init_state, MutArrayRef<f32> y) noexcept {
    return biquad_df2t_state(c.b0, c.b1, c.b2, c.a1, c.a2, x, init_state, y);
}

BiquadState biquad_zi(const BiquadCoeffs<f64>& c) noexcept {
    return biquad_zi(c.b0, c.b1, c.b2, c.a1, c.a2);
}

BiquadStateF32 biquad_zi(const BiquadCoeffs<f32>& c) noexcept {
    return biquad_zi(c.b0, c.b1, c.b2, c.a1, c.a2);
}

template Result<BiquadCoeffs<f64>> biquad_lowpass<f64>(f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_lowpass<f32>(f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_highpass<f64>(f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_highpass<f32>(f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_bandpass_skirt<f64>(f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_bandpass_skirt<f32>(f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_bandpass_peak<f64>(f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_bandpass_peak<f32>(f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_notch<f64>(f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_notch<f32>(f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_allpass<f64>(f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_allpass<f32>(f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_peaking_db<f64>(f64, f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_peaking_db<f32>(f32, f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_lowshelf_db<f64>(f64, f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_lowshelf_db<f32>(f32, f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_highshelf_db<f64>(f64, f64, f64, f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_highshelf_db<f32>(f32, f32, f32, f32) noexcept;
template Result<BiquadCoeffs<f64>> biquad_dc_block<f64>(f64) noexcept;
template Result<BiquadCoeffs<f32>> biquad_dc_block<f32>(f32) noexcept;

} // namespace stem::signal
