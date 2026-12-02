#include "stem/signal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

void dct2_direct(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    const f64 w0 = keel::sqrt(1.0 / as<f64>(n));
    const f64 wk = keel::sqrt(2.0 / as<f64>(n));
    const f64 pi_over_2n = kPi / (2.0 * as<f64>(n));
    for (usize k = 0; k < n; ++k) {
        f64 acc = 0.0;
        const f64 ang_k = pi_over_2n * as<f64>(k);
        for (usize i = 0; i < n; ++i) {
            acc += x[i] * keel::cos(ang_k * as<f64>(2 * i + 1));
        }
        out[k] = (k == 0 ? w0 : wk) * acc;
    }
}

void idct2_direct(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    const f64 w0 = keel::sqrt(1.0 / as<f64>(n));
    const f64 wk = keel::sqrt(2.0 / as<f64>(n));
    const f64 pi_over_2n = kPi / (2.0 * as<f64>(n));
    for (usize i = 0; i < n; ++i) {
        f64 acc = w0 * x[0];
        const f64 ang_n = pi_over_2n * as<f64>(2 * i + 1);
        for (usize k = 1; k < n; ++k) {
            acc += wk * x[k] * keel::cos(ang_n * as<f64>(k));
        }
        out[i] = acc;
    }
}

Error dct2_fft(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize n = x.size();
    const usize m = 2 * n;
    Array<f64> y(m, 0.0, scratch_alloc);
    for (usize i = 0; i < n; ++i) {
        y[i] = x[i];
        y[m - 1 - i] = x[i];
    }
    Array<c64> spec(n + 1, c64(0.0, 0.0), scratch_alloc);
    KEEL_TRY(keel::fft::rfft_1d(y.as_ref(), spec.as_mut_ref(), scratch_alloc));

    const f64 w0 = keel::sqrt(1.0 / as<f64>(n));
    const f64 wk = keel::sqrt(2.0 / as<f64>(n));
    const f64 pi_over_2n = kPi / (2.0 * as<f64>(n));
    for (usize k = 0; k < n; ++k) {
        const f64 phase = -pi_over_2n * as<f64>(k);
        const c64 rot(keel::cos(phase), keel::sin(phase));
        const f64 v = (spec[k] * rot).real() * 0.5;
        out[k] = (k == 0 ? w0 : wk) * v;
    }
    return Error::ok();
}

Error idct2_fft(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize n = x.size();
    const usize m = 2 * n;
    const f64 w0 = keel::sqrt(1.0 / as<f64>(n));
    const f64 wk = keel::sqrt(2.0 / as<f64>(n));
    const f64 pi_over_2n = kPi / (2.0 * as<f64>(n));

    Array<c64> half(n + 1, c64(0.0, 0.0), scratch_alloc);
    for (usize k = 0; k < n; ++k) {
        const f64 vk = ((k == 0) ? (x[0] / w0) : (x[k] / wk)) * 2.0;
        const f64 phase = pi_over_2n * as<f64>(k);
        half[k] = vk * c64(keel::cos(phase), keel::sin(phase));
    }
    half[n] = c64(0.0, 0.0);

    Array<f64> y(m, 0.0, scratch_alloc);
    KEEL_TRY(keel::fft::irfft_1d(half.as_ref(), m, y.as_mut_ref(), scratch_alloc));
    for (usize i = 0; i < n; ++i) {
        out[i] = y[i];
    }
    return Error::ok();
}

void dct1_direct(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    if (n == 1) {
        out[0] = x[0];
        return;
    }
    const f64 scale = keel::sqrt(2.0 / as<f64>(n - 1));
    const f64 s0 = kInvSqrt2;
    const f64 pi_over_nm1 = kPi / as<f64>(n - 1);
    auto beta = [&](usize i) noexcept -> f64 { return (i == 0 || i == n - 1) ? s0 : 1.0; };
    for (usize k = 0; k < n; ++k) {
        f64 acc = 0.0;
        for (usize i = 0; i < n; ++i) {
            acc += beta(i) * x[i] * keel::cos(pi_over_nm1 * as<f64>(i) * as<f64>(k));
        }
        out[k] = scale * beta(k) * acc;
    }
}

void dct4_direct(ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize n = x.size();
    const f64 scale = keel::sqrt(2.0 / as<f64>(n));
    const f64 pi_over_n = kPi / as<f64>(n);
    for (usize k = 0; k < n; ++k) {
        f64 acc = 0.0;
        const f64 kk = as<f64>(k) + 0.5;
        for (usize i = 0; i < n; ++i) {
            acc += x[i] * keel::cos(pi_over_n * (as<f64>(i) + 0.5) * kk);
        }
        out[k] = scale * acc;
    }
}

Error dct2_impl(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n == 1) {
        out[0] = x[0];
        return Error::ok();
    }
    if (n >= 16) {
        return dct2_fft(x, out, scratch_alloc);
    }
    dct2_direct(x, out);
    return Error::ok();
}

Error idct2_impl(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n == 1) {
        out[0] = x[0];
        return Error::ok();
    }
    if (n >= 16) {
        return idct2_fft(x, out, scratch_alloc);
    }
    idct2_direct(x, out);
    return Error::ok();
}

} // namespace

Error dct(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc) {
    return dct(x, DctType::Type2, out, alloc);
}

Error dct(ArrayRef<f64> x, DctType type, MutArrayRef<f64> out, Allocator* alloc) {
    if (out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    switch (type) {
    case DctType::Type1:
    case DctType::Type2:
    case DctType::Type3:
    case DctType::Type4:
        break;
    default:
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) {
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tmp(scratch.allocator());
    ArrayRef<f64> src = x;
    if (x.data() == out.data()) {
        tmp = Array<f64>::from(x, scratch.allocator());
        src = tmp.as_ref();
    }
    if (type == DctType::Type1) {
        dct1_direct(src, out);
    } else if (type == DctType::Type2) {
        KEEL_TRY(dct2_impl(src, out, scratch.allocator()));
    } else if (type == DctType::Type3) {
        KEEL_TRY(idct2_impl(src, out, scratch.allocator()));
    } else {
        dct4_direct(src, out);
    }
    return Error::ok();
}

Error idct(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc) {
    return idct(x, DctType::Type2, out, alloc);
}

Error idct(ArrayRef<f64> x, DctType type, MutArrayRef<f64> out, Allocator* alloc) {
    if (out.size() < x.size()) {
        return ErrorCode::InvalidArgument;
    }
    switch (type) {
    case DctType::Type1:
    case DctType::Type2:
    case DctType::Type3:
    case DctType::Type4:
        break;
    default:
        return ErrorCode::InvalidArgument;
    }
    if (x.empty()) {
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tmp(scratch.allocator());
    ArrayRef<f64> src = x;
    if (x.data() == out.data()) {
        tmp = Array<f64>::from(x, scratch.allocator());
        src = tmp.as_ref();
    }
    if (type == DctType::Type1) {
        dct1_direct(src, out);
    } else if (type == DctType::Type2) {
        KEEL_TRY(idct2_impl(src, out, scratch.allocator()));
    } else if (type == DctType::Type3) {
        KEEL_TRY(dct2_impl(src, out, scratch.allocator()));
    } else {
        dct4_direct(src, out);
    }
    return Error::ok();
}

} // namespace stem::signal
