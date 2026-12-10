#include <stem/signal.h>

#include "keel/array.h"
#include "keel/format.h"
#include "keel/math.h"
#include "keel/string.h"

namespace {

using namespace keel;
namespace sig = stem::signal;

i32 g_failures = 0;

void check_true(bool cond, const char* expr, i32 line) {
    if (!cond) {
        keel::eprintln("FAIL line %d: %s", line, expr);
        ++g_failures;
    }
}

void check_near(f64 actual, f64 expected, f64 tol, const char* expr, i32 line) {
    if (!(keel::abs(actual - expected) <= tol)) {
        keel::eprintln("FAIL line %d: %s (actual=%.15g, expected=%.15g, tol=%.15g)", line, expr,
                       actual, expected, tol);
        ++g_failures;
    }
}

#define CHECK(cond) check_true((cond), #cond, __LINE__)
#define CHECK_NEAR(a, e, t) check_near((a), (e), (t), #a " ~= " #e, __LINE__)

void test_windows() {
    f64 w[16]{};
    auto w_slice = [&](usize n) { return MutArrayRef<f64>(w, n); };

    // Single-sample edge cases
    sig::rectwin(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::hann(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::hamming(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::blackman(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::bartlett(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::triang(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    CHECK(sig::kaiser(5.0, w_slice(1)).is_ok()); CHECK_NEAR(w[0], 1.0, 1e-15);
    CHECK(sig::tukeywin(0.5, w_slice(1)).is_ok()); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::flattopwin(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::parzenwin(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::nuttallwin(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::blackmanharris(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::bohmanwin(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    sig::barthannwin(w_slice(1)); CHECK_NEAR(w[0], 1.0, 1e-15);
    CHECK(sig::gausswin(2.5, w_slice(1)).is_ok());
    CHECK_NEAR(w[0], 1.0, 1e-15);
    CHECK(sig::chebwin(100.0, w_slice(1)).is_ok());
    CHECK_NEAR(w[0], 1.0, 1e-15);

    // Hann N=5: 0, 0.5, 1, 0.5, 0
    sig::hann(w_slice(5));
    CHECK_NEAR(w[0], 0.0, 1e-14);
    CHECK_NEAR(w[1], 0.5, 1e-14);
    CHECK_NEAR(w[2], 1.0, 1e-14);
    CHECK_NEAR(w[3], 0.5, 1e-14);
    CHECK_NEAR(w[4], 0.0, 1e-14);

    // Hamming N=5: 0.08, 0.54, 1.0, 0.54, 0.08
    sig::hamming(w_slice(5));
    CHECK_NEAR(w[0], 0.08, 1e-14);
    CHECK_NEAR(w[2], 1.0, 1e-14);
    CHECK_NEAR(w[4], 0.08, 1e-14);

    // Bartlett N=5: 0, 0.5, 1, 0.5, 0
    sig::bartlett(w_slice(5));
    CHECK_NEAR(w[0], 0.0, 1e-14);
    CHECK_NEAR(w[1], 0.5, 1e-14);
    CHECK_NEAR(w[2], 1.0, 1e-14);
    CHECK_NEAR(w[4], 0.0, 1e-14);

    // Triang N=4 & N=5
    sig::triang(w_slice(4));
    CHECK_NEAR(w[0], 0.25, 1e-14);
    CHECK_NEAR(w[1], 0.75, 1e-14);
    CHECK_NEAR(w[2], 0.75, 1e-14);
    CHECK_NEAR(w[3], 0.25, 1e-14);
    sig::triang(w_slice(5));
    CHECK_NEAR(w[0], 1.0 / 3.0, 1e-14);
    CHECK_NEAR(w[2], 1.0, 1e-14);

    // Kaiser symmetry and peak
    CHECK(sig::kaiser(-1.0, w_slice(9)).code == ErrorCode::InvalidArgument);
    CHECK(sig::kaiser(4.0, w_slice(9)).is_ok());
    CHECK_NEAR(w[4], 1.0, 1e-14);
    for (usize i = 0; i < 4; ++i) CHECK_NEAR(w[i], w[8 - i], 1e-14);

    // Tukey r=0 -> rect, r=1 -> hann
    f64 h[9]{};
    sig::hann(h);
    CHECK(sig::tukeywin(1.0, w_slice(9)).is_ok());
    for (usize i = 0; i < 9; ++i) CHECK_NEAR(w[i], h[i], 1e-14);
    CHECK(sig::tukeywin(0.0, w_slice(9)).is_ok());
    for (usize i = 0; i < 9; ++i) CHECK_NEAR(w[i], 1.0, 1e-14);

    auto check_sym = [&](usize n) {
        for (usize i = 0; i < n / 2; ++i) {
            CHECK_NEAR(w[i], w[n - 1 - i], 1e-13);
        }
    };
    sig::blackman(w_slice(11)); check_sym(11); CHECK_NEAR(w[5], 1.0, 1e-14);
    sig::flattopwin(w_slice(11)); check_sym(11); CHECK_NEAR(w[5], 1.0, 1e-6);
    sig::parzenwin(w_slice(11)); check_sym(11); CHECK_NEAR(w[5], 1.0, 1e-14);
    sig::nuttallwin(w_slice(11)); check_sym(11); CHECK_NEAR(w[5], 1.0, 1e-14);
    sig::blackmanharris(w_slice(11)); check_sym(11); CHECK_NEAR(w[5], 1.0, 1e-14);
    sig::bohmanwin(w_slice(11)); check_sym(11); CHECK_NEAR(w[0], 0.0, 1e-14); CHECK_NEAR(w[5], 1.0, 1e-14);
    sig::barthannwin(w_slice(11)); check_sym(11); CHECK_NEAR(w[5], 1.0, 1e-14);

    // Gausswin validation & values
    CHECK(sig::gausswin(0.0, w_slice(8)).code == ErrorCode::InvalidArgument);
    CHECK(sig::gausswin(-1.0, w_slice(8)).code == ErrorCode::InvalidArgument);
    CHECK(sig::gausswin(2.5, w_slice(9)).is_ok());
    CHECK_NEAR(w[4], 1.0, 1e-14);
    check_sym(9);

    // Chebwin validation & symmetry (odd & even)
    CHECK(sig::chebwin(0.0, w_slice(8)).code == ErrorCode::InvalidArgument);
    CHECK(sig::chebwin(80.0, w_slice(9)).is_ok());
    CHECK_NEAR(w[4], 1.0, 1e-14);
    check_sym(9);
    CHECK(sig::chebwin(60.0, w_slice(10)).is_ok());
    check_sym(10);

    // Taylorwin validation & symmetry
    CHECK(sig::taylorwin(1, -30.0, w_slice(10)).code == ErrorCode::InvalidArgument);
    CHECK(sig::taylorwin(4, 0.0, w_slice(10)).code == ErrorCode::InvalidArgument);
    CHECK(sig::taylorwin(4, -30.0, w_slice(11)).is_ok());
    check_sym(11);
    CHECK(w[5] > w[0]);

    // DPSS orthonormality and concentration ratios
    constexpr usize N = 32;
    constexpr usize K = 4;
    f64 tapers[N * K]{};
    f64 ratios[K]{};
    CHECK(sig::dpss(N, 3.0, MutMatRef<f64>(tapers, N, K), ratios).is_ok());
    for (usize j = 0; j < K; ++j) {
        CHECK(ratios[j] > 0.0 && ratios[j] <= 1.0);
        if (j > 0) CHECK(ratios[j] <= ratios[j - 1] + 1e-12);
        for (usize j2 = j; j2 < K; ++j2) {
            f64 dot = 0.0;
            for (usize i = 0; i < N; ++i) {
                dot += tapers[j * N + i] * tapers[j2 * N + i];
            }
            CHECK_NEAR(dot, (j == j2) ? 1.0 : 0.0, 1e-11);
        }
    }
}

void test_conv() {
    const f64 a[3] = {1.0, 2.0, 3.0};
    const f64 b[2] = {4.0, 5.0};
    f64 c[4]{};
    CHECK(sig::conv_1d(a, b, c).is_ok());
    CHECK_NEAR(c[0], 4.0, 1e-15);
    CHECK_NEAR(c[1], 13.0, 1e-15);
    CHECK_NEAR(c[2], 22.0, 1e-15);
    CHECK_NEAR(c[3], 15.0, 1e-15);

    // Undersized output rejected
    CHECK(sig::conv_1d(a, b, MutArrayRef<f64>(c, 3)).code == ErrorCode::InvalidArgument);

    // 2D conv (column-major): 2x2 * 2x2 -> 3x3
    const f64 A[4] = {1.0, 2.0, 3.0, 4.0};
    const f64 B[4] = {1.0, 0.0, 0.0, 2.0};
    f64 C[9]{};
    CHECK(sig::conv_2d(MatRef<f64>(A, 2, 2), MatRef<f64>(B, 2, 2), MutMatRef<f64>(C, 3, 3)).is_ok());
    CHECK_NEAR(C[0], 1.0, 1e-15);
    CHECK_NEAR(C[1], 2.0, 1e-15);
    CHECK_NEAR(C[2], 0.0, 1e-15);
    CHECK_NEAR(C[3], 3.0, 1e-15);
    CHECK_NEAR(C[4], 6.0, 1e-15);
    CHECK_NEAR(C[5], 4.0, 1e-15);
    CHECK_NEAR(C[6], 0.0, 1e-15);
    CHECK_NEAR(C[7], 6.0, 1e-15);
    CHECK_NEAR(C[8], 8.0, 1e-15);
}

void test_iir_and_sos() {
    // DF2T chunk continuity test
    const f64 b[3] = {0.2, 0.4, 0.2};
    const f64 a[3] = {1.0, -0.5, 0.25};
    const f64 x[8] = {1.0, -2.0, 3.0, 0.5, -1.0, 4.0, 2.0, -0.5};
    f64 y_full[8]{};
    CHECK(sig::filter_df2t(b, a, x, y_full).is_ok());

    f64 y_part[8]{};
    f64 zf[2]{};
    CHECK(sig::filter_df2t(b, a, ArrayRef<f64>(x, 3), ArrayRef<f64>{}, MutArrayRef<f64>(y_part, 3), zf)
              .is_ok());
    CHECK(sig::filter_df2t(b, a, ArrayRef<f64>(x + 3, 5), ArrayRef<f64>(zf, 2),
                           MutArrayRef<f64>(y_part + 3, 5))
              .is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(y_part[i], y_full[i], 1e-14);
    }

    // Complex DF2T matches real when imag == 0
    c64 bc[3] = {c64(0.2, 0.0), c64(0.4, 0.0), c64(0.2, 0.0)};
    c64 ac[3] = {c64(1.0, 0.0), c64(-0.5, 0.0), c64(0.25, 0.0)};
    c64 xc[8]{};
    c64 yc[8]{};
    for (usize i = 0; i < 8; ++i) xc[i] = c64(x[i], 0.0);
    CHECK(sig::filter_df2t(bc, ac, xc, yc).is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(yc[i].real(), y_full[i], 1e-14);
        CHECK_NEAR(yc[i].imag(), 0.0, 1e-14);
    }

    // Biquad steady-state initial conditions: constant 1 -> constant DC gain
    const f64 dc = (b[0] + b[1] + b[2]) / (1.0 + a[1] + a[2]);
    const sig::BiquadState zi = sig::biquad_zi(b[0], b[1], b[2], a[1], a[2]);
    f64 ones[10]{};
    f64 y_ss[10]{};
    for (usize i = 0; i < 10; ++i) ones[i] = 1.0;
    auto bq_res = sig::biquad_df2t_state(b[0], b[1], b[2], a[1], a[2], ones, zi, y_ss);
    CHECK(bq_res.is_ok());
    for (usize i = 0; i < 10; ++i) {
        CHECK_NEAR(y_ss[i], dc, 1e-14);
    }

    // SOS 2-section cascade (column-major 2x6)
    const f64 sos[12] = {
        b[0], 0.5,   // b0 col
        b[1], 0.5,   // b1 col
        b[2], 0.0,   // b2 col
        1.0,  1.0,   // a0 col
        a[1], 0.0,   // a1 col
        a[2], 0.0,   // a2 col
    };
    const MatRef<f64> sos_mat(sos, 2, 6);
    f64 y_sos[8]{};
    CHECK(sig::sosfilt(sos_mat, x, y_sos).is_ok());

    f64 tmp[8]{};
    f64 ref[8]{};
    CHECK(sig::biquad_df2t(b[0], b[1], b[2], a[1], a[2], x, tmp).is_ok());
    CHECK(sig::biquad_df2t(0.5, 0.5, 0.0, 0.0, 0.0, tmp, ref).is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(y_sos[i], ref[i], 1e-14);
    }

    // Chunked sosfilt continuity via zi / zf
    f64 y_sos_chunk[8]{};
    f64 sos_zf[4]{};
    CHECK(sig::sosfilt(sos_mat, ArrayRef<f64>(x, 3), ArrayRef<f64>{},
                       MutArrayRef<f64>(y_sos_chunk, 3), sos_zf)
              .is_ok());
    CHECK(sig::sosfilt(sos_mat, ArrayRef<f64>(x + 3, 5), ArrayRef<f64>(sos_zf, 4),
                       MutArrayRef<f64>(y_sos_chunk + 3, 5))
              .is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(y_sos_chunk[i], y_sos[i], 1e-14);
    }

    // Zero leading coeff check
    f64 bad_sos[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const MatRef<f64> bad_sos_mat(bad_sos, 1, 6);
    CHECK(sig::sosfilt(bad_sos_mat, x, y_sos).code == ErrorCode::InvalidArgument);
    CHECK(sig::sosfiltfilt(bad_sos_mat, x, y_sos).code == ErrorCode::InvalidArgument);

    // sosfiltfilt on constant signal preserves constant * dc^2
    constexpr usize M = 40;
    f64 c_in[M]{};
    f64 c_out[M]{};
    for (usize i = 0; i < M; ++i) c_in[i] = 3.5;
    CHECK(sig::sosfiltfilt(sos_mat, c_in, c_out).is_ok());
    const f64 expected_dc = 3.5 * dc * dc;
    for (usize i = 0; i < M; ++i) {
        CHECK_NEAR(c_out[i], expected_dc, 1e-12);
    }
}

void test_goertzel_and_unwrap() {
    constexpr usize N = 16;
    f64 xr[N]{};
    c64 xc[N]{};
    for (usize n = 0; n < N; ++n) {
        xr[n] = keel::cos(kTau * 3.0 * keel::as<f64>(n) / keel::as<f64>(N)) +
                0.5 * keel::sin(kTau * 5.0 * keel::as<f64>(n) / keel::as<f64>(N));
        xc[n] = c64(xr[n], 0.25 * keel::as<f64>(n));
    }

    const f64 bins[3] = {0.0, 3.0, 4.25};
    for (usize bi = 0; bi < 3; ++bi) {
        const f64 k = bins[bi];
        c64 ref_r(0.0, 0.0);
        c64 ref_c(0.0, 0.0);
        for (usize n = 0; n < N; ++n) {
            const f64 ang = -kTau * k * keel::as<f64>(n) / keel::as<f64>(N);
            const c64 tw(keel::cos(ang), keel::sin(ang));
            ref_r = ref_r + c64(xr[n], 0.0) * tw;
            ref_c = ref_c + xc[n] * tw;
        }
        const c64 gr = sig::goertzel_bin(xr, k);
        const c64 gc = sig::goertzel_bin(xc, k);
        CHECK_NEAR(gr.real(), ref_r.real(), 1e-11);
        CHECK_NEAR(gr.imag(), ref_r.imag(), 1e-11);
        CHECK_NEAR(gc.real(), ref_c.real(), 1e-11);
        CHECK_NEAR(gc.imag(), ref_c.imag(), 1e-11);
    }

    // Unwrap synthetic wrapped linear ramp (also test in-place)
    constexpr usize P = 20;
    f64 true_p[P]{};
    f64 wrapped[P]{};
    f64 out_p[P]{};
    for (usize i = 0; i < P; ++i) {
        true_p[i] = 0.7 * keel::as<f64>(i) - 5.0;
        wrapped[i] = true_p[i] - kTau * keel::round(true_p[i] / kTau);
    }
    CHECK(sig::unwrap_phase(wrapped, out_p).is_ok());
    const f64 offset = out_p[0] - true_p[0];
    for (usize i = 0; i < P; ++i) {
        CHECK_NEAR(out_p[i] - offset, true_p[i], 1e-12);
    }
    // In-place
    CHECK(sig::unwrap_phase(wrapped, wrapped).is_ok());
    for (usize i = 0; i < P; ++i) {
        CHECK_NEAR(wrapped[i], out_p[i], 1e-14);
    }
}

void test_dct_fwht_hilbert() {
    // DCT types 1..4 roundtrip (both small direct N=10 and FFT-accelerated N=32 & non-pow2 N=25)
    for (usize len : {usize{10}, usize{25}, usize{32}}) {
        keel::Array<f64> x(len, 0.0), y(len, 0.0), z(len, 0.0);
        for (usize i = 0; i < len; ++i) {
            x[i] = keel::sin(0.37 * keel::as<f64>(i)) + 0.5 * keel::cos(1.1 * keel::as<f64>(i));
        }
        for (sig::DctType type :
             {sig::DctType::Type1, sig::DctType::Type2, sig::DctType::Type3, sig::DctType::Type4}) {
            CHECK(sig::dct(x.as_ref(), type, y.as_mut_ref()).is_ok());
            CHECK(sig::idct(y.as_ref(), type, z.as_mut_ref()).is_ok());
            for (usize i = 0; i < len; ++i) {
                CHECK_NEAR(z[i], x[i], 1e-11);
            }
        }
    }

    // FWHT roundtrip across all 3 orderings
    const f64 fw_in[8] = {1.0, 2.0, -1.0, 4.0, 0.5, -2.5, 3.0, 1.5};
    f64 fw_y[8]{}, fw_z[8]{};
    for (sig::FwhtOrdering ord : {sig::FwhtOrdering::Sequency, sig::FwhtOrdering::Hadamard,
                                  sig::FwhtOrdering::Dyadic}) {
        CHECK(sig::fwht(fw_in, ord, fw_y).is_ok());
        CHECK_NEAR(fw_y[0], 1.0625, 1e-12); // DC = mean(fw_in)
        CHECK(sig::ifwht(fw_y, ord, fw_z).is_ok());
        for (usize i = 0; i < 8; ++i) {
            CHECK_NEAR(fw_z[i], fw_in[i], 1e-12);
        }
    }

    // Hilbert analytic signal on non-power-of-2 cosine -> constant magnitude 1
    constexpr usize HN = 60;
    f64 hx[HN]{};
    c64 hy[HN]{};
    for (usize i = 0; i < HN; ++i) {
        hx[i] = keel::cos(kTau * 5.0 * keel::as<f64>(i) / keel::as<f64>(HN));
    }
    CHECK(sig::hilbert(hx, hy).is_ok());
    for (usize i = 0; i < HN; ++i) {
        CHECK_NEAR(hy[i].real(), hx[i], 1e-11);
        CHECK_NEAR(keel::abs(hy[i]), 1.0, 1e-11);
    }

    // Envelope (analytic, FIR, RMS)
    f64 up[HN]{}, lo[HN]{};
    CHECK(sig::envelope_analytic(hx, up, lo).is_ok());
    CHECK_NEAR(up[30], 1.0, 1e-10);
    CHECK_NEAR(lo[30], -1.0, 1e-10);
    CHECK(sig::envelope_fir(hx, 15, up, lo).is_ok());
    CHECK(up[30] > 0.85 && up[30] < 1.15);
    CHECK(sig::envelope_rms(hx, 12, up, lo).is_ok());
    CHECK_NEAR(up[30], kInvSqrt2, 0.05);
}

void test_smoothing_and_findpeaks() {
    // medfilt1 spike removal
    const f64 mx[7] = {1.0, 1.0, 100.0, 1.0, -50.0, 1.0, 1.0};
    f64 my[7]{};
    CHECK(sig::medfilt1(mx, 3, false, my).is_ok());
    for (usize i = 0; i < 7; ++i) {
        CHECK_NEAR(my[i], 1.0, 1e-12);
    }

    // fillgaps on pure cosine with 3 missing samples
    constexpr usize GN = 40;
    f64 gx[GN]{}, gy[GN]{};
    for (usize i = 0; i < GN; ++i) gx[i] = keel::cos(0.4 * keel::as<f64>(i));
    gx[18] = Limits<f64>::quiet_nan();
    gx[19] = Limits<f64>::quiet_nan();
    gx[20] = Limits<f64>::quiet_nan();
    CHECK(sig::fillgaps(gx, 0, 4, gy).is_ok());
    for (usize i = 18; i <= 20; ++i) {
        CHECK_NEAR(gy[i], keel::cos(0.4 * keel::as<f64>(i)), 1e-2);
    }

    // sgolay (column-major) & sgolayfilt preserve exact quadratic polynomial
    f64 sg_b[25]{};
    f64 sg_g[15]{};
    CHECK(sig::sgolay(2, 5, MutMatRef<f64>(sg_b, 5, 5), MutMatRef<f64>(sg_g, 5, 3)).is_ok());
    f64 sx[15]{}, sy[15]{};
    for (usize i = 0; i < 15; ++i) {
        const f64 t = keel::as<f64>(i);
        sx[i] = 2.0 - 3.0 * t + 0.5 * t * t;
    }
    CHECK(sig::sgolayfilt(sx, 2, 7, sy).is_ok());
    for (usize i = 0; i < 15; ++i) {
        CHECK_NEAR(sy[i], sx[i], 1e-11);
    }

    // findpeaks with prominence & 0-based default sample indices
    const f64 px[11] = {0.0, 1.0, 5.0, 2.0, 3.0, 1.0, 0.0, 2.0, 8.0, 1.0, 0.0};
    sig::PeakOptions opts;
    opts.use_min_prom = true;
    opts.min_prom = 2.0;
    auto pr_res = sig::findpeaks(px, opts);
    CHECK(pr_res.is_ok());
    const sig::PeakResult& pr = pr_res.value();
    CHECK(pr.values.size() == 2);
    CHECK_NEAR(pr.values[0], 5.0, 1e-12);
    CHECK_NEAR(pr.locations[0], 2.0, 1e-12); // 0-based index 2
    CHECK_NEAR(pr.values[1], 8.0, 1e-12);
    CHECK_NEAR(pr.locations[1], 8.0, 1e-12); // 0-based index 8
}

void test_spectral_and_stft() {
    // Periodogram & pwelch peak bin on tone at fs/8
    constexpr usize N = 256;
    const f64 fs = 256.0;
    f64 x[N]{};
    for (usize i = 0; i < N; ++i) {
        x[i] = keel::cos(kTau * 32.0 * keel::as<f64>(i) / fs);
    }
    f64 pxx[N / 2 + 1]{}, freq[N / 2 + 1]{};
    CHECK(sig::periodogram(x, {}, N, fs, pxx, freq).is_ok());
    usize peak_bin = 0;
    for (usize i = 1; i < N / 2 + 1; ++i) {
        if (pxx[i] > pxx[peak_bin]) peak_bin = i;
    }
    CHECK(peak_bin == 32);
    CHECK_NEAR(freq[32], 32.0, 1e-12);

    // mscohere(x, 2*x) == 1 and tfestimate(x, 2*x) == 2
    f64 y[N]{};
    for (usize i = 0; i < N; ++i) y[i] = 2.0 * x[i];
    f64 win[64]{};
    sig::hamming(win);
    f64 cxy[65]{}, cf[65]{};
    c64 txy[65]{};
    CHECK(sig::mscohere(x, y, win, 32, 128, fs, cxy, cf).is_ok());
    CHECK_NEAR(cxy[16], 1.0, 1e-10);
    CHECK(sig::tfestimate(x, y, win, 32, 128, fs, txy, cf).is_ok());
    CHECK_NEAR(txy[16].real(), 2.0, 1e-10);
    CHECK_NEAR(txy[16].imag(), 0.0, 1e-10);

    // pyulear & pburg peak near w = 2*pi*32/256 = pi/4
    f64 ar_p[129]{}, ar_f[129]{};
    CHECK(sig::pburg(x, 4, 256, ar_p, ar_f).is_ok());
    usize ar_peak = 0;
    for (usize i = 1; i < 129; ++i) {
        if (ar_p[i] > ar_p[ar_peak]) ar_peak = i;
    }
    CHECK(ar_peak >= 31 && ar_peak <= 33);

    // STFT + ISTFT exact roundtrip with periodic Hann window & 75% overlap + iscola
    f64 hann_p[64]{};
    for (usize i = 0; i < 64; ++i) {
        hann_p[i] = 0.5 * (1.0 - keel::cos(kTau * keel::as<f64>(i) / 64.0));
    }
    auto cola_res = sig::iscola(hann_p, 48, false);
    CHECK(cola_res.is_ok());
    CHECK(cola_res.value().is_cola);
    CHECK_NEAR(cola_res.value().median, 2.0, 1e-12);

    const usize n_frames = (N - 64) / 16 + 1;
    keel::Array<c64> S(64 * n_frames, c64(0.0, 0.0));
    CHECK(sig::stft(x, hann_p, 48, 64, sig::StftRange::TwoSided,
                    MutMatRef<c64>(S.as_mut_ref(), 64, n_frames))
              .is_ok());
    f64 x_rec[N]{};
    CHECK(sig::istft(MatRef<c64>(S.as_ref(), 64, n_frames), hann_p, 48, 64,
                     sig::StftRange::TwoSided, x_rec)
              .is_ok());
    for (usize i = 32; i < N - 32; ++i) {
        CHECK_NEAR(x_rec[i], x[i], 1e-12);
    }
}

void test_iir_design() {
    // Analog prototypes
    auto zpk_res = sig::buttap(4);
    CHECK(zpk_res.is_ok());
    sig::ZpkResult zpk = keel::move(zpk_res).value();
    CHECK(zpk.z.empty());
    CHECK(zpk.p.size() == 4);
    CHECK_NEAR(zpk.k, 1.0, 1e-12);
    for (usize i = 0; i < 4; ++i) {
        CHECK(zpk.p[i].real() < 0.0);
        CHECK_NEAR(keel::abs(zpk.p[i]), 1.0, 1e-12);
    }

    zpk_res = sig::cheb1ap(3, 1.0);
    CHECK(zpk_res.is_ok());
    zpk = keel::move(zpk_res).value();
    CHECK(zpk.z.empty() && zpk.p.size() == 3);

    zpk_res = sig::cheb2ap(4, 40.0);
    CHECK(zpk_res.is_ok());
    zpk = keel::move(zpk_res).value();
    CHECK(zpk.z.size() == 4 && zpk.p.size() == 4);

    zpk_res = sig::besselap(3);
    CHECK(zpk_res.is_ok());
    zpk = keel::move(zpk_res).value();
    CHECK(zpk.z.empty() && zpk.p.size() == 3);

    zpk_res = sig::ellipap(4, 1.0, 40.0);
    CHECK(zpk_res.is_ok());
    zpk = keel::move(zpk_res).value();
    CHECK(zpk.z.size() == 4 && zpk.p.size() == 4);

    // lp2lp / lp2hp / lp2bp / lp2bs
    auto bp_res = sig::buttap(2);
    CHECK(bp_res.is_ok());
    const sig::ZpkResult& bp_zpk = bp_res.value();
    auto tx_res = sig::lp2lp(bp_zpk.z.as_ref(), bp_zpk.p.as_ref(), bp_zpk.k, 10.0);
    CHECK(tx_res.is_ok());
    CHECK_NEAR(keel::abs(tx_res.value().p[0]), 10.0, 1e-12);

    tx_res = sig::lp2hp(bp_zpk.z.as_ref(), bp_zpk.p.as_ref(), bp_zpk.k, 5.0);
    CHECK(tx_res.is_ok());
    CHECK(tx_res.value().z.size() == 2 && tx_res.value().p.size() == 2);

    tx_res = sig::lp2bp(bp_zpk.z.as_ref(), bp_zpk.p.as_ref(), bp_zpk.k, 10.0, 2.0);
    CHECK(tx_res.is_ok());
    CHECK(tx_res.value().z.size() == 2 && tx_res.value().p.size() == 4);

    tx_res = sig::lp2bs(bp_zpk.z.as_ref(), bp_zpk.p.as_ref(), bp_zpk.k, 10.0, 2.0);
    CHECK(tx_res.is_ok());
    CHECK(tx_res.value().z.size() == 4 && tx_res.value().p.size() == 4);

    // bilinear, impinvar, freqs on 1st-order RC H(s) = 1 / (s + 1)
    const f64 b1[1] = {1.0};
    const f64 a1[2] = {1.0, 1.0};
    auto tf_res = sig::bilinear(b1, a1, 10.0, 0.0);
    CHECK(tf_res.is_ok());
    sig::TfResult tf = keel::move(tf_res).value();
    CHECK(tf.b.size() == 2 && tf.a.size() == 2);
    CHECK_NEAR((tf.b[0] + tf.b[1]) / (tf.a[0] + tf.a[1]), 1.0, 1e-12);

    tf_res = sig::impinvar(b1, a1, 10.0);
    CHECK(tf_res.is_ok());
    tf = keel::move(tf_res).value();
    CHECK(tf.b.size() >= 1 && tf.a.size() == 2);
    CHECK_NEAR(tf.a[1], -keel::exp(-0.1), 1e-12);

    const f64 w[2] = {0.0, 1.0};
    c64 h[2]{};
    CHECK(sig::freqs(b1, a1, w, h).is_ok());
    CHECK_NEAR(h[0].real(), 1.0, 1e-12);
    CHECK_NEAR(keel::abs(h[1]), 1.0 / keel::kSqrt2, 1e-12);

    // Digital Butterworth lowpass: DC gain = 1, Nyquist gain = 0
    const f64 wn_lp[1] = {0.4};
    tf_res = sig::butter(4, wn_lp, sig::FilterType::Lowpass, false);
    CHECK(tf_res.is_ok());
    tf = keel::move(tf_res).value();
    CHECK(tf.b.size() == 5 && tf.a.size() == 5);
    f64 sum_b = 0.0, sum_a = 0.0, alt_b = 0.0;
    for (usize i = 0; i < 5; ++i) {
        sum_b += tf.b[i];
        sum_a += tf.a[i];
        alt_b += (i % 2 == 0 ? 1.0 : -1.0) * tf.b[i];
    }
    CHECK_NEAR(sum_b / sum_a, 1.0, 1e-12);
    CHECK_NEAR(alt_b, 0.0, 1e-12);

    // Chebyshev I/II, Elliptic bandpass, Bessel analog
    const f64 wn_bp[2] = {0.2, 0.5};
    tf_res = sig::cheby1(3, 1.0, wn_lp, sig::FilterType::Highpass, false);
    CHECK(tf_res.is_ok() && tf_res.value().b.size() == 4 && tf_res.value().a.size() == 4);
    tf_res = sig::cheby2(3, 40.0, wn_lp, sig::FilterType::Lowpass, false);
    CHECK(tf_res.is_ok() && tf_res.value().b.size() == 4 && tf_res.value().a.size() == 4);
    tf_res = sig::ellip(2, 1.0, 40.0, wn_bp, sig::FilterType::Bandpass, false);
    CHECK(tf_res.is_ok() && tf_res.value().b.size() == 5 && tf_res.value().a.size() == 5);
    const f64 wn_an[1] = {100.0};
    tf_res = sig::besself(3, wn_an, sig::FilterType::Lowpass, true);
    CHECK(tf_res.is_ok() && tf_res.value().b.size() == 4 && tf_res.value().a.size() == 4);

    // Order estimators
    const f64 wp[1] = {0.2}, ws[1] = {0.3};
    auto ord_res = sig::buttord(wp, ws, 3.0, 40.0, false);
    CHECK(ord_res.is_ok());
    CHECK(ord_res.value().order >= 10 && ord_res.value().wn_count == 1);
    auto ord_c1 = sig::cheb1ord(wp, ws, 3.0, 40.0, false);
    auto ord_c2 = sig::cheb2ord(wp, ws, 3.0, 40.0, false);
    auto ord_el = sig::ellipord(wp, ws, 3.0, 40.0, false);
    CHECK(ord_c1.is_ok() && ord_c2.is_ok() && ord_el.is_ok());
    CHECK(ord_el.value().order <= ord_c1.value().order &&
          ord_c1.value().order <= ord_res.value().order);

    const f64 f_fir[2] = {1500.0, 2000.0};
    const f64 a_fir[2] = {1.0, 0.0};
    const f64 dev_fir[2] = {0.01, 0.1};
    auto pm = sig::firpmord(f_fir, a_fir, dev_fir, 8000.0);
    CHECK(pm.is_ok());
    CHECK(pm.value().order > 0 && pm.value().f.size() == 4 && pm.value().a.size() == 4 &&
          pm.value().w.size() == 2);

    auto ko = sig::kaiserord(f_fir, a_fir, dev_fir, 8000.0);
    CHECK(ko.is_ok());
    CHECK(ko.value().order > 0 && ko.value().wn.size() == 1 &&
          ko.value().ftype == sig::KaiserBandType::Low);
}

void test_multirate() {
    // upfirdn: p=1, q=1 matches linear convolution
    const f64 x[4] = {1.0, 2.0, 3.0, 4.0};
    const f64 h[3] = {0.5, 1.0, 0.5};
    f64 conv_ref[6]{};
    CHECK(sig::conv_1d(x, h, conv_ref).is_ok());
    f64 y1[6]{};
    static_assert(sig::upfirdn_length(4, 3, 1, 1) == 6);
    CHECK(sig::upfirdn(x, h, 1, 1, y1).is_ok());
    for (usize i = 0; i < 6; ++i) {
        CHECK_NEAR(y1[i], conv_ref[i], 1e-12);
    }

    // upfirdn p=3, q=2 matches explicit upsample -> conv -> downsample
    const usize p = 3, q = 2;
    const usize up_len = (4 - 1) * p + 1;
    f64 x_up[10]{};
    for (usize i = 0; i < 4; ++i) x_up[i * p] = x[i];
    f64 full[12]{};
    CHECK(sig::conv_1d(keel::ArrayRef<f64>(x_up, up_len), h, full).is_ok());
    const usize out_len = sig::upfirdn_length(4, 3, p, q);
    CHECK(out_len == 6);
    f64 ypq[6]{};
    CHECK(sig::upfirdn(x, h, p, q, ypq).is_ok());
    for (usize i = 0; i < out_len; ++i) {
        CHECK_NEAR(ypq[i], full[i * q], 1e-12);
    }

    // upfirdn pure decimation p=1, q=4 with longer filter matches explicit conv
    const f64 xd[12] = {1, -2, 3, 4, -1, 2, 5, -3, 0.5, 1.5, -0.5, 2.5};
    const f64 hd[7] = {0.1, 0.2, 0.3, 0.4, 0.3, 0.2, 0.1};
    f64 cdec[18]{};
    CHECK(sig::conv_1d(xd, hd, cdec).is_ok());
    const usize dec_len = sig::upfirdn_length(12, 7, 1, 4);
    CHECK(dec_len == 5);
    f64 ydec[5]{};
    CHECK(sig::upfirdn(xd, hd, 1, 4, ydec).is_ok());
    for (usize i = 0; i < dec_len; ++i) {
        CHECK_NEAR(ydec[i], cdec[i * 4], 1e-12);
    }

    // fftfilt matches direct FIR filter_df2t (real and complex)
    f64 sig_x[100]{};
    for (usize i = 0; i < 100; ++i) {
        sig_x[i] = keel::sin(0.13 * keel::as<f64>(i)) + 0.3 * keel::cos(0.7 * keel::as<f64>(i));
    }
    const f64 b_fir[7] = {0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05};
    const f64 a_one[1] = {1.0};
    f64 y_ref[100]{}, y_fft[100]{};
    CHECK(sig::filter_df2t(b_fir, a_one, sig_x, y_ref).is_ok());
    CHECK(sig::fftfilt(b_fir, sig_x, 0, y_fft).is_ok());
    for (usize i = 0; i < 100; ++i) {
        CHECK_NEAR(y_fft[i], y_ref[i], 1e-12);
    }

    c64 b_c[3] = {c64(1.0, 0.5), c64(0.5, -0.25), c64(0.25, 0.1)};
    c64 x_c[40]{}, y_cref[40]{}, y_cfft[40]{};
    const c64 a_cone[1] = {c64(1.0, 0.0)};
    for (usize i = 0; i < 40; ++i) {
        x_c[i] = c64(keel::cos(0.2 * keel::as<f64>(i)), keel::sin(0.3 * keel::as<f64>(i)));
    }
    CHECK(sig::filter_df2t(b_c, a_cone, x_c, y_cref).is_ok());
    CHECK(sig::fftfilt(b_c, x_c, 16, y_cfft).is_ok());
    for (usize i = 0; i < 40; ++i) {
        CHECK_NEAR(y_cfft[i].real(), y_cref[i].real(), 1e-12);
        CHECK_NEAR(y_cfft[i].imag(), y_cref[i].imag(), 1e-12);
    }
}

void test_fir_design() {
    // 1. fir1_single lowpass DC gain == 1 and symmetry
    f64 h1[21]{};
    CHECK(sig::fir1_single(20, 0.4, false, h1).is_ok());
    f64 sum1 = 0.0;
    for (usize i = 0; i < 21; ++i) sum1 += h1[i];
    CHECK_NEAR(sum1, 1.0, 1e-12);
    CHECK_NEAR(h1[0], h1[20], 1e-12);

    // fir1_multiband bandpass
    const f64 wn_bp[2] = {0.2, 0.6};
    CHECK(sig::fir1_multiband_length(24, 2, false) == 25);
    f64 h_bp[25]{};
    CHECK(sig::fir1_multiband(24, wn_bp, false, {}, true, h_bp).is_ok());
    CHECK_NEAR(h_bp[0], h_bp[24], 1e-12);

    // 2. fir2 lowpass
    const f64 f2[4] = {0.0, 0.4, 0.4, 1.0};
    const f64 m2[4] = {1.0, 1.0, 0.0, 0.0};
    CHECK(sig::fir2_length(30, m2[3]) == 31);
    f64 h2[31]{};
    CHECK(sig::fir2(30, f2, m2, 0, 0, {}, h2).is_ok());
    f64 dc2 = 0.0;
    for (usize i = 0; i < 31; ++i) dc2 += h2[i];
    CHECK_NEAR(dc2, 1.0, 0.05);

    // 3. firls Type I lowpass
    const f64 fls[4] = {0.0, 0.3, 0.4, 1.0};
    const f64 als[4] = {1.0, 1.0, 0.0, 0.0};
    f64 hls[21]{};
    CHECK(sig::firls(20, fls, als, {}, sig::FirFtype::Standard, hls).is_ok());
    CHECK_NEAR(hls[0], hls[20], 1e-12);
    f64 dcls = 0.0;
    for (usize i = 0; i < 21; ++i) dcls += hls[i];
    CHECK_NEAR(dcls, 1.0, 0.05);

    // 4. firpm Type I lowpass & Type IV differentiator
    f64 hpm[21]{};
    auto err_res = sig::firpm(20, fls, als, {}, sig::FirFtype::Standard, hpm);
    CHECK(err_res.is_ok());
    const f64 err = err_res.value();
    CHECK(err > 0.0 && err < 0.15);
    CHECK_NEAR(hpm[0], hpm[20], 1e-12);
    f64 hpm40[41]{};
    auto err40_res = sig::firpm(40, fls, als, {}, sig::FirFtype::Standard, hpm40);
    CHECK(err40_res.is_ok());
    CHECK(err40_res.value() > 0.0 && err40_res.value() < err);

    const f64 fdiff[2] = {0.1, 0.9};
    const f64 adiff[2] = {0.1, 0.9};
    f64 hdiff[16]{};
    CHECK(sig::firpm(15, fdiff, adiff, {}, sig::FirFtype::Differentiator, hdiff).is_ok());
    CHECK_NEAR(hdiff[0], -hdiff[15], 1e-12);
}

void test_filter_analysis_and_poly() {
    // 1. filtfilt zero-phase property on symmetric signal
    const f64 wn = 0.25;
    auto tf_res = sig::butter(4, keel::ArrayRef<f64>(&wn, 1), sig::FilterType::Lowpass, false);
    CHECK(tf_res.is_ok());
    const sig::TfResult& tf = tf_res.value();
    keel::Array<f64> x(128, 0.0);
    for (usize i = 0; i < 128; ++i) {
        x[i] = keel::sin(2.0 * keel::kPi * 0.03 * keel::as<f64>(i)) +
               0.5 * keel::sin(2.0 * keel::kPi * 0.4 * keel::as<f64>(i));
    }
    keel::Array<f64> y(128, 0.0);
    CHECK(sig::filtfilt(tf.b.as_ref(), tf.a.as_ref(), x.as_ref(), y.as_mut_ref()).is_ok());
    CHECK_NEAR(y[64], keel::sin(2.0 * keel::kPi * 0.03 * 64.0), 0.15);

    // 2. freqz / phasez / grpdelay / phasedelay / zerophase
    const f64 b_fir[5] = {0.2, 0.2, 0.2, 0.2, 0.2};
    const f64 a_fir[1] = {1.0};
    c64 h_grid[16]{};
    f64 w_grid[16]{};
    CHECK(sig::freqz_grid(b_fir, a_fir, 16, false, 0.0, h_grid, w_grid).is_ok());
    CHECK_NEAR(h_grid[0].real(), 1.0, 1e-12);
    CHECK_NEAR(h_grid[0].imag(), 0.0, 1e-12);

    f64 gd[16]{};
    CHECK(sig::grpdelay(b_fir, a_fir, 16, 0.0, gd, w_grid).is_ok());
    CHECK_NEAR(gd[0], 2.0, 1e-12);
    CHECK_NEAR(gd[1], 2.0, 1e-12);

    f64 pd[16]{};
    CHECK(sig::phasedelay(b_fir, a_fir, 16, pd, w_grid).is_ok());
    CHECK(keel::is_nan(pd[0]));
    CHECK_NEAR(pd[1], 2.0, 1e-12);

    f64 hr[16]{};
    CHECK(sig::zerophase(b_fir, a_fir, 16, hr, w_grid).is_ok());
    CHECK_NEAR(hr[0], 1.0, 1e-12);

    // 3. impzlength / impz / stepz
    auto ilen_res = sig::impzlength(tf.b.as_ref(), tf.a.as_ref());
    CHECK(ilen_res.is_ok());
    CHECK(ilen_res.value() > 10 && ilen_res.value() <= 8192);
    keel::Array<f64> hi(32, 0.0);
    keel::Array<f64> ti(32, 0.0);
    CHECK(sig::impz(b_fir, a_fir, 32, hi.as_mut_ref(), ti.as_mut_ref()).is_ok());
    CHECK_NEAR(hi[0], 0.2, 1e-12);
    CHECK_NEAR(hi[4], 0.2, 1e-12);
    CHECK_NEAR(hi[5], 0.0, 1e-12);
    CHECK(sig::stepz(b_fir, a_fir, 32, hi.as_mut_ref(), ti.as_mut_ref()).is_ok());
    CHECK_NEAR(hi[10], 1.0, 1e-12);

    // 4. polyscale / polystab
    const f64 p_in[3] = {1.0, -3.0, 2.0}; // roots 1, 2
    const f64 sc = 0.5;
    f64 p_sc[3]{};
    CHECK(sig::polyscale(MatRef<f64>(p_in, 1, 3), keel::ArrayRef<f64>(&sc, 1),
                         MutMatRef<f64>(p_sc, 1, 3))
              .is_ok());
    CHECK_NEAR(p_sc[0], 1.0, 1e-12);
    CHECK_NEAR(p_sc[1], -1.5, 1e-12);
    CHECK_NEAR(p_sc[2], 0.5, 1e-12);

    f64 p_st[3]{};
    CHECK(sig::polystab(p_in, p_st).is_ok());
    CHECK_NEAR(p_st[0], 1.0, 1e-9);
    CHECK_NEAR(p_st[1], -1.5, 1e-9);
    CHECK_NEAR(p_st[2], 0.5, 1e-9);
}

void test_conversions() {
    const f64 wn = 0.3;
    auto tf_res = sig::butter(4, keel::ArrayRef<f64>(&wn, 1), sig::FilterType::Lowpass, false);
    CHECK(tf_res.is_ok());
    const sig::TfResult& tf = tf_res.value();

    // tf2sos -> sos2tf roundtrip
    auto sos_res = sig::tf2sos(tf.b.as_ref(), tf.a.as_ref());
    CHECK(sos_res.is_ok());
    const sig::SosResult& sos = sos_res.value();
    CHECK(sos.num_sections == 2);

    auto tf2_res = sig::sos2tf(sos.view(), sos.gain);
    CHECK(tf2_res.is_ok());
    const sig::TfResult& tf2 = tf2_res.value();
    CHECK(tf2.b.size() == tf.b.size());
    CHECK(tf2.a.size() == tf.a.size());
    for (usize i = 0; i < tf.b.size(); ++i) {
        CHECK_NEAR(tf2.b[i], tf.b[i], 1e-4);
        CHECK_NEAR(tf2.a[i], tf.a[i], 1e-9);
    }

    // sos2zp
    auto zpk_res = sig::sos2zp(sos.view(), sos.gain);
    CHECK(zpk_res.is_ok());
    CHECK(zpk_res.value().p.size() == 4);

    // tf2ss -> ss2tf roundtrip
    auto ss_res = sig::tf2ss(tf.b.as_ref(), tf.a.as_ref());
    CHECK(ss_res.is_ok());
    const sig::StateSpaceResult& ss = ss_res.value();
    CHECK(ss.order == 4);
    CHECK(ss.b_view().rows() == 4 && ss.b_view().cols() == 1);
    CHECK(ss.c_view().rows() == 1 && ss.c_view().cols() == 4);
    CHECK(ss.d_view().rows() == 1 && ss.d_view().cols() == 1);
    auto tf3_res = sig::ss2tf(ss.a_view(), ss.b.as_ref(), ss.c.as_ref(), ss.d);
    CHECK(tf3_res.is_ok());
    const sig::TfResult& tf3 = tf3_res.value();
    for (usize i = 0; i < tf.b.size(); ++i) {
        CHECK_NEAR(tf3.b[i], tf.b[i], 1e-8);
        CHECK_NEAR(tf3.a[i], tf.a[i], 1e-8);
    }
}

void test_conv_xcorr_transforms_multirate() {
    // cconv & deconv
    const f64 a[3] = {1.0, 2.0, 3.0};
    const f64 b[2] = {4.0, 5.0};
    f64 cc[4]{};
    CHECK(sig::cconv(a, b, 0, cc).is_ok());
    CHECK_NEAR(cc[0], 4.0, 1e-12);
    CHECK_NEAR(cc[1], 13.0, 1e-12);
    CHECK_NEAR(cc[2], 22.0, 1e-12);
    CHECK_NEAR(cc[3], 15.0, 1e-12);

    auto decv = sig::deconv(cc, b);
    CHECK(decv.is_ok());
    CHECK(decv.value().q.size() == 3);
    CHECK_NEAR(decv.value().q[0], 1.0, 1e-12);
    CHECK_NEAR(decv.value().q[1], 2.0, 1e-12);
    CHECK_NEAR(decv.value().q[2], 3.0, 1e-12);

    // xcorr / finddelay / xcov / xcorr2
    const f64 s1[8] = {0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    const f64 s2[8] = {0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0};
    auto delay_res = sig::finddelay(s1, s2, 0);
    CHECK(delay_res.is_ok());
    CHECK(delay_res.value() == 2);

    CHECK(sig::xcov_length(8, 8, 3) == 7);
    f64 xc[7]{}, xlags[7]{};
    CHECK(sig::xcov(s1, s1, 3, sig::XcorrScale::Coeff, xc, xlags).is_ok());
    CHECK_NEAR(xc[3], 1.0, 1e-12);

    // Scaled & maxlag-bounded xcorr (f64: None/Biased/Unbiased/Coeff + unequal + maxlag > N-1)
    const f64 xr[3] = {1.0, 2.0, 3.0};
    f64 xrb[5]{}, xrl[5]{};
    CHECK(sig::xcorr(xr, xr, -1, sig::XcorrScale::Biased, xrb, xrl).is_ok());
    CHECK_NEAR(xrb[2], 14.0 / 3.0, 1e-12);
    CHECK_NEAR(xrl[0], -2.0, 1e-12);
    CHECK_NEAR(xrl[4],  2.0, 1e-12);
    f64 xru[3]{};
    CHECK(sig::xcorr(xr, xr, 1, sig::XcorrScale::Unbiased, xru).is_ok());
    CHECK_NEAR(xru[0], 8.0 / 2.0, 1e-12);
    CHECK_NEAR(xru[1], 14.0 / 3.0, 1e-12);
    CHECK_NEAR(xru[2], 8.0 / 2.0, 1e-12);
    const f64 yr[2] = {4.0, 5.0};
    f64 xrw[9]{}, xrwl[9]{};
    CHECK(sig::xcorr(xr, yr, 4, sig::XcorrScale::None, xrw, xrwl).is_ok());
    CHECK_NEAR(xrw[0], 0.0, 1e-12);
    CHECK_NEAR(xrw[4], 14.0, 1e-12); // 1*4 + 2*5 + 3*0
    CHECK_NEAR(xrw[8], 0.0, 1e-12);
    CHECK_NEAR(xrwl[0], -4.0, 1e-12);

    // Scaled & maxlag-bounded xcorr + xcov (c64)
    {
        const c64 cx[2] = {c64(1.0, 1.0), c64(2.0, -1.0)};
        c64 cxr[5]{};
        f64 cxl[5]{};
        CHECK(sig::xcorr(cx, cx, 2, sig::XcorrScale::Coeff, cxr, cxl).is_ok());
        CHECK_NEAR(cxr[2].real(), 1.0, 1e-12);
        CHECK_NEAR(cxr[2].imag(), 0.0, 1e-12);
        CHECK_NEAR(cxr[0].real(), 0.0, 1e-12);
        CHECK_NEAR(cxl[0], -2.0, 1e-12);
        c64 cxc[3]{};
        CHECK(sig::xcov(cx, cx, 1, sig::XcorrScale::Coeff, cxc).is_ok());
        CHECK_NEAR(cxc[1].real(), 1.0, 1e-12);
        CHECK_NEAR(cxc[1].imag(), 0.0, 1e-12);
    }

    f64 m2[9]{};
    const f64 m1[4] = {1.0, 2.0, 3.0, 4.0};
    CHECK(sig::xcorr2(MatRef<f64>(m1, 2, 2), MatRef<f64>(m1, 2, 2), MutMatRef<f64>(m2, 3, 3)).is_ok());
    CHECK_NEAR(m2[4], 30.0, 1e-12);

    // dftmtx & dst / idst
    c64 dm[16]{};
    CHECK(sig::dftmtx(MutMatRef<c64>(dm, 4, 4)).is_ok());
    CHECK_NEAR(dm[0].real(), 1.0, 1e-14);

    f64 ds[4]{};
    f64 ids[4]{};
    const f64 v4[4] = {1.0, 2.0, 3.0, 4.0};
    CHECK(sig::dst(v4, ds).is_ok());
    CHECK(sig::idst(ds, ids).is_ok());
    for (usize i = 0; i < 4; ++i) CHECK_NEAR(ids[i], v4[i], 1e-12);

    // cceps / icceps roundtrip & rceps
    const f64 seq[5] = {1.0, 0.5, 0.25, 0.1, 0.0};
    f64 ce[5]{};
    f64 rec[5]{};
    auto nd_res = sig::cceps(seq, ce);
    CHECK(nd_res.is_ok());
    CHECK(sig::icceps(ce, rec).is_ok());
    for (usize i = 0; i < 5; ++i) CHECK_NEAR(rec[i], seq[i], 1e-10);

    f64 rc[5]{};
    f64 mp[5]{};
    CHECK(sig::rceps_minphase(seq, rc, mp).is_ok());
    CHECK(mp[0] > 0.0);

    // czt matches DFT when w = exp(-2*pi*i/N), a = 1
    c64 cx[4] = {c64(1.0, 0.0), c64(2.0, 0.0), c64(3.0, 0.0), c64(4.0, 0.0)};
    f64 rx[4] = {1.0, 2.0, 3.0, 4.0};
    c64 cy[4]{}, ry[4]{};
    CHECK(sig::czt(cx, 4, keel::polar(1.0, -keel::kTau / 4.0), c64(1.0, 0.0), cy).is_ok());
    CHECK(sig::czt(keel::ArrayRef<f64>(rx, 4), 4, keel::polar(1.0, -keel::kTau / 4.0), c64(1.0, 0.0), ry).is_ok());
    CHECK_NEAR(cy[0].real(), 10.0, 1e-11);
    CHECK_NEAR(cy[1].real(), -2.0, 1e-11);
    CHECK_NEAR(cy[1].imag(), 2.0, 1e-11);
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(ry[i].real(), cy[i].real(), 1e-11);
        CHECK_NEAR(ry[i].imag(), cy[i].imag(), 1e-11);
    }

    // interpft_nd on 3-D volume along axis 2 (depth)
    const usize vdims_in[3] = {2u, 2u, 4u};
    keel::Array<c64> v3(16, c64(0.0, 0.0));
    for (usize p = 0; p < 4u; ++p) {
        for (usize idx_rc = 0; idx_rc < 4u; ++idx_rc) {
            v3[p * 4u + idx_rc] = c64(keel::as<f64>(idx_rc + 1u) * (1.0 + 0.5 * keel::cos(keel::kTau * keel::as<f64>(p) / 4.0)), 0.0);
        }
    }
    keel::Array<c64> v3_out(32, c64(0.0, 0.0));
    CHECK(sig::interpft_nd(v3.as_ref(), keel::ArrayRef<usize>(vdims_in, 3u), 8u, 2u, v3_out.as_mut_ref()).is_ok());
    for (usize p = 0; p < 4u; ++p) {
        for (usize idx_rc = 0; idx_rc < 4u; ++idx_rc) {
            CHECK_NEAR(v3_out[(2u * p) * 4u + idx_rc].real(), v3[p * 4u + idx_rc].real(), 1e-11);
        }
    }

    // conv_2d_separable matches conv_2d_shaped(A, hcol * hrow^T, shape)
    const f64 hc[3] = {1.0, 2.0, -1.0};
    const f64 hr[4] = {0.5, -1.5, 2.0, 1.0};
    keel::Array<f64> hmat(12, 0.0);
    for (usize c = 0; c < 4u; ++c)
        for (usize r = 0; r < 3u; ++r)
            hmat[c * 3u + r] = hc[r] * hr[c];
    keel::Array<f64> mat(5u * 6u, 0.0);
    for (usize i = 0; i < mat.size(); ++i) mat[i] = keel::as<f64>(i + 1u) * 0.25;
    for (sig::ConvShape sh : {sig::ConvShape::Full, sig::ConvShape::Same, sig::ConvShape::Valid}) {
        usize orow = 0u, ocol = 0u;
        sig::conv_2d_shaped_dims(5u, 6u, 3u, 4u, sh, orow, ocol);
        keel::Array<f64> got_sep(orow * ocol, 0.0), ref_2d(orow * ocol, 0.0);
        CHECK(sig::conv_2d_separable(keel::ArrayRef<f64>(hc, 3u), keel::ArrayRef<f64>(hr, 4u),
                                     keel::MatRef<f64>(mat.as_ref(), 5u, 6u), sh,
                                     keel::MutMatRef<f64>(got_sep.as_mut_ref(), orow, ocol)).is_ok());
        CHECK(sig::conv_2d_shaped(keel::MatRef<f64>(mat.as_ref(), 5u, 6u),
                                  keel::MatRef<f64>(hmat.as_ref(), 3u, 4u), sh,
                                  keel::MutMatRef<f64>(ref_2d.as_mut_ref(), orow, ocol)).is_ok());
        for (usize i = 0; i < got_sep.size(); ++i) CHECK_NEAR(got_sep[i], ref_2d[i], 1e-11);
    }

    // interpft_nd downsampling 8 -> 4 preserves even-indexed samples on [1..8]
    const usize ds_dim = 8u;
    keel::Array<c64> ds_in(8, c64(0.0, 0.0)), ds_out(4, c64(0.0, 0.0));
    for (usize i = 0; i < 8u; ++i) ds_in[i] = c64(keel::as<f64>(i + 1u), 0.0);
    CHECK(sig::interpft_nd(ds_in.as_ref(), keel::ArrayRef<usize>(&ds_dim, 1u), 4u, 0u, ds_out.as_mut_ref()).is_ok());
    for (usize i = 0; i < 4u; ++i) {
        CHECK_NEAR(ds_out[i].real(), keel::as<f64>(2u * i + 1u), 1e-11);
        CHECK_NEAR(ds_out[i].imag(), 0.0, 1e-11);
    }

    // Complex conv_2d_separable matches conv_2d_shaped
    const c64 chc[2] = {c64(1.0, 0.5), c64(-0.5, 1.0)};
    const c64 chr[3] = {c64(0.5, -0.5), c64(1.5, 0.0), c64(0.0, 1.0)};
    keel::Array<c64> chmat(6, c64(0.0, 0.0)), cmat(4u * 5u, c64(0.0, 0.0));
    for (usize c = 0; c < 3u; ++c)
        for (usize r = 0; r < 2u; ++r)
            chmat[c * 2u + r] = chc[r] * chr[c];
    for (usize i = 0; i < cmat.size(); ++i) cmat[i] = c64(keel::as<f64>(i + 1u), -0.25 * keel::as<f64>(i % 4u));
    usize cor = 0u, coc = 0u;
    sig::conv_2d_shaped_dims(4u, 5u, 2u, 3u, sig::ConvShape::Same, cor, coc);
    keel::Array<c64> cgot(cor * coc, c64(0.0, 0.0)), cref(cor * coc, c64(0.0, 0.0));
    CHECK(sig::conv_2d_separable(keel::ArrayRef<c64>(chc, 2u), keel::ArrayRef<c64>(chr, 3u),
                                 keel::MatRef<c64>(cmat.as_ref(), 4u, 5u), sig::ConvShape::Same,
                                 keel::MutMatRef<c64>(cgot.as_mut_ref(), cor, coc)).is_ok());
    CHECK(sig::conv_2d_shaped(keel::MatRef<c64>(cmat.as_ref(), 4u, 5u),
                              keel::MatRef<c64>(chmat.as_ref(), 2u, 3u), sig::ConvShape::Same,
                              keel::MutMatRef<c64>(cref.as_mut_ref(), cor, coc)).is_ok());
    for (usize i = 0; i < cgot.size(); ++i) {
        CHECK_NEAR(cgot[i].real(), cref[i].real(), 1e-11);
        CHECK_NEAR(cgot[i].imag(), cref[i].imag(), 1e-11);
    }

    // decimate & resample
    keel::Array<f64> sig64(64, 1.0);
    auto dec_res = sig::decimate(sig64.as_ref(), 2);
    CHECK(dec_res.is_ok());
    CHECK(dec_res.value().size() == 32);
    CHECK_NEAR(dec_res.value()[16], 0.988553, 1e-3);

    auto res_wf = sig::resample_with_filter(sig64.as_ref(), 3, 2, 10, 5.0);
    CHECK(res_wf.is_ok());
    CHECK(res_wf.value().y.size() == 96 && !res_wf.value().b.empty());
    CHECK_NEAR(res_wf.value().y[48], 1.0, 1e-2);
}

void test_modeling_and_subspace() {
    keel::Array<f64> x(256, 0.0);
    x[0] = 1.0;
    for (usize i = 1; i < 256; ++i) {
        const f64 prev1 = x[i - 1];
        const f64 prev2 = (i >= 2) ? x[i - 2] : 0.0;
        x[i] = 0.75 * prev1 - 0.5 * prev2;
    }

    auto yw = sig::aryule(x.as_ref(), 2);
    CHECK(yw.is_ok());
    CHECK(yw.value().a.size() == 3);
    CHECK_NEAR(yw.value().a[1], -0.75, 0.05);
    CHECK_NEAR(yw.value().a[2], 0.5, 0.05);

    keel::Array<f64> sin2(128, 0.0);
    for (usize i = 0; i < 128; ++i) {
        sin2[i] = keel::cos(keel::kTau * 0.1 * keel::as<f64>(i));
    }
    auto bg = sig::arburg(sin2.as_ref(), 2);
    CHECK(bg.is_ok());
    CHECK_NEAR(bg.value().a[1], -2.0 * keel::cos(keel::kTau * 0.1), 1e-2);
    CHECK_NEAR(bg.value().a[2], 1.0, 1e-3);

    auto ac_res = sig::arcov(sin2.as_ref(), 2);
    CHECK(ac_res.is_ok());
    CHECK_NEAR(ac_res.value().a[1], -2.0 * keel::cos(keel::kTau * 0.1), 1e-10);
    CHECK_NEAR(ac_res.value().a[2], 1.0, 1e-10);

    // poly2rc / rc2poly / poly2lsf / lsf2poly / rlevinson roundtrips
    const f64 a_true[3] = {1.0, -0.75, 0.5};
    f64 k_rc[2]{};
    f64 a_rec[3]{};
    f64 lsf[2]{};
    f64 a_lsf[3]{};
    auto r0_res = sig::poly2rc(a_true, 0.25, k_rc);
    CHECK(r0_res.is_ok());
    auto ef_res = sig::rc2poly(k_rc, r0_res.value(), a_rec);
    CHECK(ef_res.is_ok());
    CHECK_NEAR(ef_res.value(), 0.25, 1e-12);
    for (usize i = 0; i < 3; ++i) CHECK_NEAR(a_rec[i], a_true[i], 1e-12);

    CHECK(sig::poly2lsf(a_true, lsf).is_ok());
    CHECK(sig::lsf2poly(lsf, a_lsf).is_ok());
    for (usize i = 0; i < 3; ++i) CHECK_NEAR(a_lsf[i], a_true[i], 1e-9);

    auto rlev = sig::rlevinson(a_true, 0.25);
    CHECK(rlev.is_ok());
    auto lev_back = sig::levinson(rlev.value().r.as_ref(), 2);
    CHECK(lev_back.is_ok());
    for (usize i = 0; i < 3; ++i) CHECK_NEAR(lev_back.value().a[i], a_true[i], 1e-11);

    // prony & stmcb recover impulse response of 1 / (1 - 0.75 z^-1 + 0.5 z^-2)
    auto pr_res = sig::prony(x.as_ref(), 0, 2);
    CHECK(pr_res.is_ok());
    CHECK_NEAR(pr_res.value().b[0], 1.0, 1e-9);
    CHECK_NEAR(pr_res.value().a[1], -0.75, 1e-9);
    CHECK_NEAR(pr_res.value().a[2], 0.5, 1e-9);

    auto st_res = sig::stmcb(x.as_ref(), {}, 0, 2, 5);
    CHECK(st_res.is_ok());
    CHECK_NEAR(st_res.value().a[1], -0.75, 1e-9);
    CHECK_NEAR(st_res.value().a[2], 0.5, 1e-9);

    // pmusic detects a single tone at 100 Hz (fs = 1000 Hz)
    keel::Array<f64> tone(256, 0.0);
    for (usize i = 0; i < 256; ++i) {
        tone[i] = keel::cos(keel::kTau * 100.0 * keel::as<f64>(i) / 1000.0);
    }
    f64 pm[129]{};
    f64 fm[129]{};
    CHECK(sig::pmusic(tone.as_ref(), 2, 256, 1000.0, pm, fm).is_ok());
    usize best_k = 0;
    for (usize k = 1; k < 129; ++k) {
        if (pm[k] > pm[best_k]) best_k = k;
    }
    CHECK_NEAR(fm[best_k], 100.0, 10.0);
}

void test_spectral_metrics_and_vibration() {
    const usize n = 1024;
    const f64 fs = 1000.0;
    keel::Array<f64> x(n, 0.0);
    for (usize i = 0; i < n; ++i) {
        x[i] = keel::sin(keel::kTau * 200.0 * keel::as<f64>(i) / fs);
    }

    auto mf = sig::meanfreq_time(x.as_ref(), fs);
    auto medf = sig::medfreq_time(x.as_ref(), fs);
    auto bp = sig::bandpower_time(x.as_ref(), fs, 150.0, 250.0);
    CHECK(mf.is_ok() && medf.is_ok() && bp.is_ok());
    CHECK_NEAR(mf.value(), 200.0, 5.0);
    CHECK_NEAR(medf.value(), 200.0, 5.0);
    CHECK_NEAR(bp.value(), 0.5, 0.05);

    auto obw_r = sig::obw_time(x.as_ref(), fs, 0.99);
    CHECK(obw_r.is_ok());
    CHECK(obw_r.value().flo < 200.0 && obw_r.value().fhi > 200.0);

    // pspectrum power mode peak at 200 Hz
    sig::PspectrumOptions opts;
    opts.mode = sig::PspectrumMode::Power;
    opts.is_norm_freq = false;
    opts.fs = fs;
    auto ps_res = sig::pspectrum(MatRef<f64>(x.as_ref(), n, 1), opts);
    CHECK(ps_res.is_ok());
    const sig::PspectrumResult& ps = ps_res.value();
    CHECK(ps.n_freq == 4096 && ps.n_cols == 1);
    usize pk = 0;
    for (usize k = 1; k < ps.n_freq; ++k) {
        if (ps.p[k] > ps.p[pk]) pk = k;
    }
    CHECK_NEAR(ps.f[pk], 200.0, 2.0);

    // rainflow simple sequence (0-based indices)
    const f64 rf_in[7] = {0.0, 2.0, -1.0, 3.0, -2.0, 1.0, 0.0};
    auto cycles_res = sig::rainflow(rf_in);
    CHECK(cycles_res.is_ok());
    CHECK(!cycles_res.value().empty());
    CHECK(cycles_res.value()[0].start_idx >= 0.0 && cycles_res.value()[0].end_idx <= 6.0);
}

void test_waveforms_and_pulse_roi() {
    const f64 t5[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
    f64 out5[5]{};
    CHECK(sig::sinc(t5, out5).is_ok());
    CHECK_NEAR(out5[2], 1.0, 1e-12);
    CHECK_NEAR(out5[0], 0.0, 1e-12);

    // modulate + demod roundtrip (PM)
    const usize n = 256;
    keel::Array<f64> msg(n, 0.0);
    keel::Array<f64> mod_y(n, 0.0);
    keel::Array<f64> dem_x(n, 0.0);
    for (usize i = 0; i < n; ++i) {
        msg[i] = 0.3 * keel::sin(keel::kTau * 5.0 * keel::as<f64>(i) / 1000.0);
    }
    CHECK(sig::modulate(MatRef<f64>(msg.as_ref(), n, 1), 100.0, 1000.0, sig::ModulationMethod::Pm,
                        Optional<f64>(1.0), MutMatRef<f64>(mod_y.as_mut_ref(), n, 1))
              .is_ok());
    CHECK(sig::demod(MatRef<f64>(mod_y.as_ref(), n, 1), 100.0, 1000.0, sig::ModulationMethod::Pm,
                     Optional<f64>(1.0), MutMatRef<f64>(dem_x.as_mut_ref(), n, 1))
              .is_ok());
    CHECK_NEAR(dem_x[128], msg[128], 0.05);

    // Pulse metrics on clean square wave (0-based crossing index when fs == 0)
    keel::Array<f64> pulse(100, 0.0);
    for (usize i = 20; i < 60; ++i) pulse[i] = 5.0;
    auto sl_res = sig::statelevels(pulse.as_ref());
    CHECK(sl_res.is_ok());
    CHECK_NEAR(sl_res.value().low, 0.0, 0.1);
    CHECK_NEAR(sl_res.value().high, 5.0, 0.1);

    auto pw_res = sig::pulsewidth(pulse.as_ref(), 1.0);
    CHECK(pw_res.is_ok());
    CHECK(pw_res.value().size() == 1);
    CHECK_NEAR(pw_res.value()[0], 40.0, 0.5);

    auto mc_idx = sig::midcross(pulse.as_ref(), 0.0);
    CHECK(mc_idx.is_ok() && mc_idx.value().size() == 2);
    CHECK_NEAR(mc_idx.value()[0], 19.5, 0.1); // 0-based crossing between sample 19 and 20!

    // SigROI 0-based roundtrip
    const u8 mask[10] = {0, 1, 1, 1, 0, 0, 1, 1, 0, 0};
    auto rois_res = sig::binmask2sigroi(mask);
    CHECK(rois_res.is_ok());
    const Array<sig::SigRoi>& rois = rois_res.value();
    CHECK(rois.size() == 2);
    CHECK(rois[0].start == 1 && rois[0].end == 3);
    CHECK(rois[1].start == 6 && rois[1].end == 7);

    auto mask_back = sig::sigroi2binmask(rois.as_ref(), 10);
    CHECK(mask_back.is_ok() && mask_back.value().size() == 10);
    for (usize i = 0; i < 10; ++i) CHECK(mask_back.value()[i] == mask[i]);

    auto merged_res = sig::mergesigroi(rois.as_ref(), 2);
    CHECK(merged_res.is_ok());
    CHECK(merged_res.value().size() == 1);
    CHECK(merged_res.value()[0].start == 1 && merged_res.value()[0].end == 7);
}

void test_hardening_regressions() {
    const f64 nan = Limits<f64>::quiet_nan();
    const f64 inf = Limits<f64>::infinity();

    // 1. Kaiser large beta (no overflow) & NaN handling
    {
        f64 w[11]{};
        CHECK(sig::kaiser(1000.0, w).is_ok());
        CHECK_NEAR(w[5], 1.0, 1e-14);
        for (usize i = 0; i < 11; ++i) CHECK(keel::is_finite(w[i]) && w[i] >= 0.0 && w[i] <= 1.0);
        CHECK(sig::kaiser(nan, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::kaiser(inf, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::tukeywin(nan, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::tukeywin(inf, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::gausswin(nan, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::gausswin(inf, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::chebwin(nan, w).code == ErrorCode::InvalidArgument);
        CHECK(sig::taylorwin(4, nan, w).code == ErrorCode::InvalidArgument);
        f64 t_buf[32]{}, r_buf[2]{};
        CHECK(sig::dpss(16, nan, MutMatRef<f64>(t_buf, 16, 2), r_buf).code ==
              ErrorCode::InvalidArgument);
        CHECK(sig::dpss(16, 8.0, MutMatRef<f64>(t_buf, 16, 2), r_buf).code ==
              ErrorCode::InvalidArgument);
    }

    // 2. cconv modular folding when nx > n or ny > n
    {
        const f64 a[4] = {1.0, 2.0, 3.0, 4.0};
        const f64 b[3] = {1.0, 1.0, 1.0};
        f64 c2[2]{}, c3[3]{};
        CHECK(sig::cconv(a, b, 2, c2).is_ok());
        CHECK_NEAR(c2[0], 14.0, 1e-12);
        CHECK_NEAR(c2[1], 16.0, 1e-12);
        CHECK(sig::cconv(a, b, 3, c3).is_ok());
        CHECK_NEAR(c3[0], 10.0, 1e-12);
        CHECK_NEAR(c3[1], 10.0, 1e-12);
        CHECK_NEAR(c3[2], 10.0, 1e-12);
    }

    // 3. unwrap_phase skips NaN without poisoning subsequent samples
    {
        const f64 p[5] = {0.0, 3.0, nan, -3.0, -2.0};
        f64 out[5]{};
        CHECK(sig::unwrap_phase(p, out).is_ok());
        CHECK_NEAR(out[0], 0.0, 1e-14);
        CHECK_NEAR(out[1], 3.0, 1e-14);
        CHECK(keel::is_nan(out[2]));
        CHECK_NEAR(out[3], -3.0 + kTau, 1e-12);
        CHECK_NEAR(out[4], -2.0 + kTau, 1e-12);
    }

    // 4. medfilt1 with NaN matches includenan (no heap corruption)
    {
        const f64 x[5] = {1.0, 2.0, nan, 4.0, 5.0};
        f64 y[5]{};
        CHECK(sig::medfilt1(x, 3, true, y).is_ok());
        CHECK_NEAR(y[0], 1.0, 1e-14);
        CHECK(keel::is_nan(y[1]));
        CHECK(keel::is_nan(y[2]));
        CHECK(keel::is_nan(y[3]));
        CHECK_NEAR(y[4], 4.0, 1e-14);
    }

    // 5. Odd nfft periodogram/pwelch/pyulear frequency grid & one-sided doubling
    {
        const f64 x[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
        f64 pxx[3]{}, f[3]{};
        CHECK(sig::periodogram(x, {}, 5, 10.0, pxx, f).is_ok());
        CHECK_NEAR(f[0], 0.0, 1e-14);
        CHECK_NEAR(f[1], 2.0, 1e-14);
        CHECK_NEAR(f[2], 4.0, 1e-14);
        CHECK_NEAR(pxx[0], 4.5, 1e-12);
        CHECK_NEAR(pxx[1], 0.723606797749979, 1e-11);
        CHECK_NEAR(pxx[2], 0.276393202250021, 1e-11);

        const f64 zw[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        CHECK(sig::periodogram(x, zw, 5, 10.0, pxx, f).code == ErrorCode::InvalidArgument);
    }

    // 6. In-place fftfilt & upfirdn & chirp quadratic convex
    {
        const f64 b[3] = {0.25, 0.5, 0.25};
        f64 x1[16]{}, x2[16]{}, ref[16]{};
        for (usize i = 0; i < 16; ++i) {
            x1[i] = keel::sin(0.3 * as<f64>(i));
            x2[i] = x1[i];
        }
        CHECK(sig::fftfilt(b, x1, 0, ref).is_ok());
        CHECK(sig::fftfilt(b, x2, 0, x2).is_ok());
        for (usize i = 0; i < 16; ++i) CHECK_NEAR(x2[i], ref[i], 1e-12);

        f64 dec_x[4] = {1.0, 2.0, 3.0, 4.0};
        CHECK(sig::decimate(dec_x, 0).error().code == ErrorCode::InvalidArgument);

        const f64 tc[3] = {0.0, 0.2, 0.5};
        f64 ch_ref[3]{}, ch_ip[3] = {0.0, 0.2, 0.5};
        CHECK(sig::chirp(tc, 1.0, 1.0, 5.3, sig::ChirpMethod::Quadratic, 0.0,
                         sig::ChirpQuadShape::Convex, ch_ref)
                  .is_ok());
        CHECK(sig::chirp(ch_ip, 1.0, 1.0, 5.3, sig::ChirpMethod::Quadratic, 0.0,
                         sig::ChirpQuadShape::Convex, ch_ip)
                  .is_ok());
        CHECK_NEAR(ch_ref[0], -0.983254907563954, 1e-12);
        CHECK_NEAR(ch_ref[1], 0.953863789434885, 1e-12);
        CHECK_NEAR(ch_ref[2], 1.0, 1e-12);
        for (usize i = 0; i < 3; ++i) CHECK_NEAR(ch_ip[i], ch_ref[i], 1e-14);
    }

    // 7. IIR: besselap(9), buttord bandpass/bandstop, invfreqs descending s, lar2rc large g
    {
        auto b9 = sig::besselap(9);
        CHECK(b9.is_ok());
        CHECK(b9.value().p.size() == 9);
        CHECK_NEAR(b9.value().k, 1.0, 1e-14);
        CHECK(sig::besselap(-1).error().code == ErrorCode::InvalidArgument);
        CHECK(sig::besselap(129).error().code == ErrorCode::InvalidArgument);

        const f64 wp_bp[2] = {0.2, 0.5}, ws_bp[2] = {0.1, 0.6};
        auto ord = sig::buttord(wp_bp, ws_bp, 3.0, 40.0, false);
        CHECK(ord.is_ok());
        CHECK(ord.value().order == 9);
        CHECK_NEAR(ord.value().wn[0], 0.198801418121658, 1e-10);
        CHECK_NEAR(ord.value().wn[1], 0.502044442564962, 1e-10);

        const f64 wp_bs[2] = {0.1, 0.6}, ws_bs[2] = {0.2, 0.5};
        ord = sig::buttord(wp_bs, ws_bs, 1.0, 40.0, false);
        CHECK(ord.is_ok() && ord.value().order == 11);

        // invfreqs recovers H(s) = (2s + 3) / (s^2 + 4s + 5)
        const f64 w_s[7] = {0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0};
        c64 h_s[7]{};
        for (usize i = 0; i < 7; ++i) {
            const c64 s(0.0, w_s[i]);
            h_s[i] = (2.0 * s + 3.0) / (s * s + 4.0 * s + 5.0);
        }
        auto tf_s = sig::invfreqs(h_s, w_s, 1, 2);
        CHECK(tf_s.is_ok());
        CHECK_NEAR(tf_s.value().b[0], 2.0, 1e-9);
        CHECK_NEAR(tf_s.value().b[1], 3.0, 1e-9);
        CHECK_NEAR(tf_s.value().a[0], 1.0, 1e-12);
        CHECK_NEAR(tf_s.value().a[1], 4.0, 1e-9);
        CHECK_NEAR(tf_s.value().a[2], 5.0, 1e-9);

        // lar2rc large value (no exp overflow) & rc2lar precision near 1
        const f64 g_big[2] = {1000.0, -1000.0};
        f64 k_big[2]{};
        CHECK(sig::lar2rc(g_big, k_big).is_ok());
        CHECK_NEAR(k_big[0], 1.0, 1e-15);
        CHECK_NEAR(k_big[1], -1.0, 1e-15);

        const f64 k_near1[1] = {0.999999999};
        f64 g_near1[1]{};
        CHECK(sig::rc2lar(k_near1, g_near1).is_ok());
        CHECK_NEAR(g_near1[0], 21.4164130452883, 1e-8);

        // poly2rc with a[0] != 1
        const f64 a_scaled[3] = {2.0, -1.5, 1.0};
        f64 k_sc[2]{};
        auto r0_sc = sig::poly2rc(a_scaled, 0.25, k_sc);
        CHECK(r0_sc.is_ok());
        CHECK_NEAR(k_sc[0], -0.5, 1e-12);
        CHECK_NEAR(k_sc[1], 0.5, 1e-12);
    }

    // 8. rectpuls boundary, rainflow plateau, pulsewidth fs < 1, fir1_single odd HP reject
    {
        const f64 t_rp[3] = {-0.5, 0.0, 0.5};
        f64 y_rp[3]{};
        CHECK(sig::rectpuls(t_rp, 1.0, y_rp).is_ok());
        CHECK_NEAR(y_rp[0], 1.0, 1e-15);
        CHECK_NEAR(y_rp[1], 1.0, 1e-15);
        CHECK_NEAR(y_rp[2], 0.0, 1e-15);

        const f64 plat[4] = {0.0, 2.0, 2.0, 0.0};
        auto rf = sig::rainflow(plat);
        CHECK(rf.is_ok());
        CHECK(rf.value().size() == 2);
        CHECK_NEAR(rf.value()[0].range, 2.0, 1e-12);
        CHECK_NEAR(rf.value()[1].range, 2.0, 1e-12);
        CHECK_NEAR(rf.value()[0].start_idx, 0.0, 1e-12);
        CHECK_NEAR(rf.value()[0].end_idx, 1.0, 1e-12);

        keel::Array<f64> pulse(100, 0.0);
        for (usize i = 20; i < 60; ++i) pulse[i] = 5.0;
        auto pw_half = sig::pulsewidth(pulse.as_ref(), 0.5);
        CHECK(pw_half.is_ok() && pw_half.value().size() == 1);
        CHECK_NEAR(pw_half.value()[0], 80.0, 1.0);

        f64 b_odd[6]{};
        CHECK(sig::fir1_single(5, 0.4, true, b_odd).code == ErrorCode::InvalidArgument);

        const f64 tc_phi[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
        f64 yc_phi[5]{};
        CHECK(sig::chirp(tc_phi, 3.0, 1.0, 11.0, sig::ChirpMethod::Quadratic, 30.0,
                         sig::ChirpQuadShape::Convex, yc_phi)
                  .is_ok());
        CHECK_NEAR(yc_phi[0], 0.0, 1e-12);
        CHECK_NEAR(yc_phi[4], keel::sqrt(3.0) * 0.5, 1e-12);

        const f64 wp_bs[2] = {100.0, 600.0};
        const f64 ws_bs[2] = {200.0, 500.0};
        auto ord_bs = sig::ellipord(wp_bs, ws_bs, 3.0, 40.0, true);
        CHECK(ord_bs.is_ok());
        CHECK(ord_bs.value().order == 5);
        CHECK(ord_bs.value().wn_count == 2);
        CHECK_NEAR(ord_bs.value().wn[0], 100.0, 1e-12);
        CHECK_NEAR(ord_bs.value().wn[1], 600.0, 1e-12);
    }
}

struct CountingAllocCtx {
    Allocator* upstream = nullptr;
    usize alloc_calls = 0;
    usize realloc_calls = 0;
    usize free_calls = 0;
};

void* counting_alloc_fn(void* ctx_ptr, usize size, usize align) noexcept {
    auto* ctx = static_cast<CountingAllocCtx*>(ctx_ptr);
    ++ctx->alloc_calls;
    return ctx->upstream->alloc(ctx->upstream->ctx, size, align);
}

void* counting_realloc_fn(void* ctx_ptr, void* ptr, usize old_size, usize new_size,
                          usize align) noexcept {
    auto* ctx = static_cast<CountingAllocCtx*>(ctx_ptr);
    ++ctx->realloc_calls;
    return ctx->upstream->realloc(ctx->upstream->ctx, ptr, old_size, new_size, align);
}

void counting_free_fn(void* ctx_ptr, void* ptr, usize size, usize align) noexcept {
    auto* ctx = static_cast<CountingAllocCtx*>(ctx_ptr);
    ++ctx->free_calls;
    ctx->upstream->free(ctx->upstream->ctx, ptr, size, align);
}

struct CountingAllocator {
    CountingAllocCtx ctx{};
    Allocator alloc{};

    CountingAllocator() noexcept {
        ctx.upstream = keel::default_allocator();
        alloc.alloc = &counting_alloc_fn;
        alloc.realloc = &counting_realloc_fn;
        alloc.free = &counting_free_fn;
        alloc.ctx = &ctx;
    }

    void reset_counts() noexcept {
        ctx.alloc_calls = 0;
        ctx.realloc_calls = 0;
        ctx.free_calls = 0;
    }

    [[nodiscard]] usize heap_ops() const noexcept { return ctx.alloc_calls + ctx.realloc_calls; }
};

template <typename T, typename TapT>
void ref_fir_causal(ArrayRef<TapT> b, ArrayRef<T> x, MutArrayRef<T> y) noexcept {
    const usize nb = b.size();
    const usize nx = x.size();
    for (usize n = 0; n < nx; ++n) {
        T acc{};
        const usize m_max = (n + 1 < nb) ? (n + 1) : nb;
        for (usize m = 0; m < m_max; ++m) {
            acc = acc + x[n - m] * b[m];
        }
        y[n] = acc;
    }
}

void check_complex_near(c64 a, c64 e, f64 tol, i32 line) {
    check_near(a.re, e.re, tol, "c.re", line);
    check_near(a.im, e.im, tol, "c.im", line);
}

void check_complex32_near(c32 a, c32 e, f64 tol, i32 line) {
    check_near(as<f64>(a.re), as<f64>(e.re), tol, "c32.re", line);
    check_near(as<f64>(a.im), as<f64>(e.im), tol, "c32.im", line);
}

void test_phase1_simd_fir() {
    // 1. Real f64 & f32 SIMD FIR: short (<= 32 fast path), 1-tap, and long (> 64 blocked path)
    const usize kN = 579;
    Array<f64> x64(kN, 0.0);
    Array<f32> x32(kN, 0.0f);
    for (usize i = 0; i < kN; ++i) {
        const f64 v = keel::sin(0.11 * as<f64>(i)) + 0.35 * keel::cos(0.43 * as<f64>(i));
        x64[i] = v;
        x32[i] = as<f32>(v);
    }

    const usize tap_counts[4] = {1, 7, 31, 73};
    for (usize tc_idx = 0; tc_idx < 4; ++tc_idx) {
        const usize nb = tap_counts[tc_idx];
        Array<f64> b64(nb, 0.0);
        Array<f32> b32(nb, 0.0f);
        for (usize k = 0; k < nb; ++k) {
            const f64 bk = keel::cos(0.27 * as<f64>(k + 1)) / as<f64>(k + 2);
            b64[k] = bk;
            b32[k] = as<f32>(bk);
        }

        Array<f64> y64(kN, 0.0), ref64(kN, 0.0), y64_df2t(kN, 0.0);
        ref_fir_causal<f64, f64>(b64.as_ref(), x64.as_ref(), ref64.as_mut_ref());
        CHECK(sig::fir_filter(b64.as_ref(), x64.as_ref(), y64.as_mut_ref()).is_ok());
        const f64 a1_64[1] = {1.0};
        CHECK(sig::filter_df2t(b64.as_ref(), a1_64, x64.as_ref(), y64_df2t.as_mut_ref()).is_ok());
        for (usize i = 0; i < kN; ++i) {
            CHECK_NEAR(y64[i], ref64[i], 1e-12);
            CHECK_NEAR(y64_df2t[i], ref64[i], 1e-12);
        }

        // In-place & partial buffer overlap safety
        Array<f64> ip64(kN + 8, 0.0);
        for (usize i = 0; i < kN; ++i) ip64[i] = x64[i];
        CHECK(sig::fir_filter(b64.as_ref(), ArrayRef<f64>(ip64.data(), kN),
                              MutArrayRef<f64>(ip64.data(), kN))
                  .is_ok());
        for (usize i = 0; i < kN; ++i) CHECK_NEAR(ip64[i], ref64[i], 1e-12);

        for (usize i = 0; i < kN; ++i) ip64[i] = x64[i];
        CHECK(sig::fir_filter(b64.as_ref(), ArrayRef<f64>(ip64.data(), kN),
                              MutArrayRef<f64>(ip64.data() + 3, kN))
                  .is_ok());
        for (usize i = 0; i < kN; ++i) CHECK_NEAR(ip64[i + 3], ref64[i], 1e-12);

        // Stateful zi/zf chunked streaming (including chunks shorter than nb - 1)
        const usize chunks[6] = {1, 3, 7, 16, 64, 211};
        for (usize ci = 0; ci < 6; ++ci) {
            const usize cs = chunks[ci];
            Array<f64> zi(nb - 1, 0.0), zf(nb - 1, 0.0), y_chunk(kN, 0.0);
            Array<f64> zi_df(nb - 1, 0.0), zf_df(nb - 1, 0.0), y_df(kN, 0.0);
            usize pos = 0;
            while (pos < kN) {
                const usize rem = (kN - pos < cs) ? (kN - pos) : cs;
                CHECK(sig::fir_filter(b64.as_ref(), x64.as_ref().slice(pos, rem), zi.as_ref(),
                                      y_chunk.as_mut_ref().slice(pos, rem), zf.as_mut_ref())
                          .is_ok());
                CHECK(sig::filter_df2t(b64.as_ref(), a1_64, x64.as_ref().slice(pos, rem),
                                       zi_df.as_ref(), y_df.as_mut_ref().slice(pos, rem),
                                       zf_df.as_mut_ref())
                          .is_ok());
                for (usize s = 0; s < nb - 1; ++s) {
                    CHECK_NEAR(zf[s], zf_df[s], 1e-12);
                    zi[s] = zf[s];
                    zi_df[s] = zf_df[s];
                }
                pos += rem;
            }
            for (usize i = 0; i < kN; ++i) {
                CHECK_NEAR(y_chunk[i], ref64[i], 1e-12);
                CHECK_NEAR(y_df[i], ref64[i], 1e-12);
            }
        }

        // Single-precision f32
        Array<f32> y32(kN, 0.0f), ref32(kN, 0.0f), y32_chunk(kN, 0.0f);
        ref_fir_causal<f32, f32>(b32.as_ref(), x32.as_ref(), ref32.as_mut_ref());
        CHECK(sig::fir_filter(b32.as_ref(), x32.as_ref(), y32.as_mut_ref()).is_ok());
        Array<f32> zi32(nb - 1, 0.0f), zf32(nb - 1, 0.0f);
        usize p32 = 0;
        while (p32 < kN) {
            const usize rem = (kN - p32 < 19) ? (kN - p32) : 19;
            CHECK(sig::fir_filter(b32.as_ref(), x32.as_ref().slice(p32, rem), zi32.as_ref(),
                                  y32_chunk.as_mut_ref().slice(p32, rem), zf32.as_mut_ref())
                      .is_ok());
            for (usize s = 0; s < nb - 1; ++s) zi32[s] = zf32[s];
            p32 += rem;
        }
        for (usize i = 0; i < kN; ++i) {
            CHECK_NEAR(as<f64>(y32[i]), as<f64>(ref32[i]), 1e-5);
            CHECK_NEAR(as<f64>(y32_chunk[i]), as<f64>(ref32[i]), 1e-5);
        }
    }

    // 2. Complex (c64, c32) and mixed real-taps + complex-IQ ((f64,c64), (f32,c32))
    const usize kNc = 263;
    Array<c64> xc64(kNc, c64{}), bc64(37, c64{}), yc64(kNc, c64{}), refc64(kNc, c64{});
    Array<c32> xc32(kNc, c32{}), bc32(37, c32{}), yc32(kNc, c32{}), refc32(kNc, c32{});
    Array<f64> br64(25, 0.0);
    Array<f32> br32(25, 0.0f);
    for (usize i = 0; i < kNc; ++i) {
        xc64[i] = c64(keel::cos(0.13 * as<f64>(i)), keel::sin(0.29 * as<f64>(i)));
        xc32[i] = c32(as<f32>(xc64[i].re), as<f32>(xc64[i].im));
    }
    for (usize k = 0; k < 37; ++k) {
        bc64[k] = c64(0.5 / as<f64>(k + 1), -0.25 * keel::sin(0.4 * as<f64>(k)));
        bc32[k] = c32(as<f32>(bc64[k].re), as<f32>(bc64[k].im));
    }
    for (usize k = 0; k < 25; ++k) {
        br64[k] = keel::sin(0.31 * as<f64>(k + 1)) / as<f64>(k + 2);
        br32[k] = as<f32>(br64[k]);
    }

    ref_fir_causal<c64, c64>(bc64.as_ref(), xc64.as_ref(), refc64.as_mut_ref());
    ref_fir_causal<c32, c32>(bc32.as_ref(), xc32.as_ref(), refc32.as_mut_ref());
    CHECK(sig::fir_filter(bc64.as_ref(), xc64.as_ref(), yc64.as_mut_ref()).is_ok());
    CHECK(sig::fir_filter(bc32.as_ref(), xc32.as_ref(), yc32.as_mut_ref()).is_ok());
    const c32 a1_c32[1] = {c32(1.0f, 0.0f)};
    Array<c32> yc32_df(kNc, c32{});
    CHECK(sig::filter_df2t(bc32.as_ref(), a1_c32, xc32.as_ref(), yc32_df.as_mut_ref()).is_ok());
    for (usize i = 0; i < kNc; ++i) {
        check_complex_near(yc64[i], refc64[i], 1e-12, __LINE__);
        check_complex32_near(yc32[i], refc32[i], 1e-5, __LINE__);
        check_complex32_near(yc32_df[i], refc32[i], 1e-5, __LINE__);
    }

    // Mixed real taps over complex IQ + stateful chunked continuity
    Array<c64> ref_mix64(kNc, c64{}), y_mix64(kNc, c64{}), y_mix64_ch(kNc, c64{});
    Array<c32> ref_mix32(kNc, c32{}), y_mix32(kNc, c32{}), y_mix32_ch(kNc, c32{});
    ref_fir_causal<c64, f64>(br64.as_ref(), xc64.as_ref(), ref_mix64.as_mut_ref());
    ref_fir_causal<c32, f32>(br32.as_ref(), xc32.as_ref(), ref_mix32.as_mut_ref());
    CHECK(sig::fir_filter(br64.as_ref(), xc64.as_ref(), y_mix64.as_mut_ref()).is_ok());
    CHECK(sig::fir_filter(br32.as_ref(), xc32.as_ref(), y_mix32.as_mut_ref()).is_ok());

    Array<c64> zim64(24, c64{}), zfm64(24, c64{});
    Array<c32> zim32(24, c32{}), zfm32(24, c32{});
    usize pm = 0;
    while (pm < kNc) {
        const usize rem = (kNc - pm < 11) ? (kNc - pm) : 11;
        CHECK(sig::fir_filter(br64.as_ref(), xc64.as_ref().slice(pm, rem), zim64.as_ref(),
                              y_mix64_ch.as_mut_ref().slice(pm, rem), zfm64.as_mut_ref())
                  .is_ok());
        CHECK(sig::fir_filter(br32.as_ref(), xc32.as_ref().slice(pm, rem), zim32.as_ref(),
                              y_mix32_ch.as_mut_ref().slice(pm, rem), zfm32.as_mut_ref())
                  .is_ok());
        for (usize s = 0; s < 24; ++s) {
            zim64[s] = zfm64[s];
            zim32[s] = zfm32[s];
        }
        pm += rem;
    }
    for (usize i = 0; i < kNc; ++i) {
        check_complex_near(y_mix64[i], ref_mix64[i], 1e-12, __LINE__);
        check_complex_near(y_mix64_ch[i], ref_mix64[i], 1e-12, __LINE__);
        check_complex32_near(y_mix32[i], ref_mix32[i], 1e-5, __LINE__);
        check_complex32_near(y_mix32_ch[i], ref_mix32[i], 1e-5, __LINE__);
    }

    // General IIR filter_df2t f32 & c32
    const f32 bi32[3] = {0.2f, 0.3f, 0.1f};
    const f32 ai32[3] = {1.0f, -0.5f, 0.2f};
    const f64 bi64[3] = {0.2, 0.3, 0.1};
    const f64 ai64[3] = {1.0, -0.5, 0.2};
    Array<f32> yi32(kN, 0.0f);
    Array<f64> yi64(kN, 0.0);
    CHECK(sig::filter_df2t(bi32, ai32, x32.as_ref(), yi32.as_mut_ref()).is_ok());
    CHECK(sig::filter_df2t(bi64, ai64, x64.as_ref(), yi64.as_mut_ref()).is_ok());
    for (usize i = 0; i < kN; ++i) CHECK_NEAR(as<f64>(yi32[i]), yi64[i], 2e-5);

    // Validation errors
    Array<f64> empty_b;
    CHECK(sig::fir_filter(empty_b.as_ref(), x64.as_ref(), yi64.as_mut_ref()).code ==
          ErrorCode::InvalidArgument);
    CHECK(sig::fir_filter(br64.as_ref(), x64.as_ref(), yi64.as_mut_ref().slice(0, 10)).code ==
          ErrorCode::InvalidArgument);
}

void test_phase1_simd_biquad_and_sos() {
    // 1. Block State-Space SIMD biquad_df2t / biquad_df2t_state / biquad_zi (f64 & f32)
    const usize kN = 317;
    Array<f64> x64(kN, 0.0), y64(kN, 0.0), y64_ref(kN, 0.0);
    Array<f32> x32(kN, 0.0f), y32(kN, 0.0f), y32_ref(kN, 0.0f);
    for (usize i = 0; i < kN; ++i) {
        x64[i] = keel::sin(0.07 * as<f64>(i)) - 0.4 * keel::cos(0.61 * as<f64>(i));
        x32[i] = as<f32>(x64[i]);
    }

    const sig::BiquadCoeffsF64 c64_bq{0.206572083826148, 0.413144167652296, 0.206572083826148,
                                      -0.369527377351241, 0.195815712655833};
    const sig::BiquadCoeffsF32 c32_bq{as<f32>(c64_bq.b0), as<f32>(c64_bq.b1), as<f32>(c64_bq.b2),
                                      as<f32>(c64_bq.a1), as<f32>(c64_bq.a2)};
    const f64 b_arr64[3] = {c64_bq.b0, c64_bq.b1, c64_bq.b2};
    const f64 a_arr64[3] = {1.0, c64_bq.a1, c64_bq.a2};
    const f32 b_arr32[3] = {c32_bq.b0, c32_bq.b1, c32_bq.b2};
    const f32 a_arr32[3] = {1.0f, c32_bq.a1, c32_bq.a2};

    CHECK(sig::biquad_df2t(c64_bq, x64.as_ref(), y64.as_mut_ref()).is_ok());
    CHECK(sig::filter_df2t(b_arr64, a_arr64, x64.as_ref(), y64_ref.as_mut_ref()).is_ok());
    CHECK(sig::biquad_df2t(c32_bq, x32.as_ref(), y32.as_mut_ref()).is_ok());
    CHECK(sig::filter_df2t(b_arr32, a_arr32, x32.as_ref(), y32_ref.as_mut_ref()).is_ok());
    for (usize i = 0; i < kN; ++i) {
        CHECK_NEAR(y64[i], y64_ref[i], 1e-12);
        CHECK_NEAR(as<f64>(y32[i]), as<f64>(y32_ref[i]), 2e-5);
    }

    // Chunked biquad_df2t_state continuity
    sig::BiquadState st64{};
    sig::BiquadStateF32 st32{};
    Array<f64> y64_ch(kN, 0.0);
    Array<f32> y32_ch(kN, 0.0f);
    usize p = 0;
    const usize bq_steps[4] = {1, 5, 16, 47};
    usize step_i = 0;
    while (p < kN) {
        const usize cs = bq_steps[step_i % 4];
        ++step_i;
        const usize rem = (kN - p < cs) ? (kN - p) : cs;
        auto r64 = sig::biquad_df2t_state(c64_bq, x64.as_ref().slice(p, rem), st64,
                                          y64_ch.as_mut_ref().slice(p, rem));
        auto r32 = sig::biquad_df2t_state(c32_bq, x32.as_ref().slice(p, rem), st32,
                                          y32_ch.as_mut_ref().slice(p, rem));
        CHECK(r64.is_ok());
        CHECK(r32.is_ok());
        st64 = r64.value();
        st32 = r32.value();
        p += rem;
    }
    for (usize i = 0; i < kN; ++i) {
        CHECK_NEAR(y64_ch[i], y64_ref[i], 1e-12);
        CHECK_NEAR(as<f64>(y32_ch[i]), as<f64>(y32_ref[i]), 2e-5);
    }

    // biquad_zi steady-state unit step check
    Array<f64> ones64(33, 1.0), y_ss64(33, 0.0);
    Array<f32> ones32(33, 1.0f), y_ss32(33, 0.0f);
    const auto zi64 = sig::biquad_zi(c64_bq);
    const auto zi32 = sig::biquad_zi(c32_bq);
    CHECK(sig::biquad_df2t_state(c64_bq, ones64.as_ref(), zi64, y_ss64.as_mut_ref()).is_ok());
    CHECK(sig::biquad_df2t_state(c32_bq, ones32.as_ref(), zi32, y_ss32.as_mut_ref()).is_ok());
    const f64 dc_gain = (c64_bq.b0 + c64_bq.b1 + c64_bq.b2) / (1.0 + c64_bq.a1 + c64_bq.a2);
    for (usize i = 0; i < 33; ++i) {
        CHECK_NEAR(y_ss64[i], dc_gain, 1e-13);
        CHECK_NEAR(as<f64>(y_ss32[i]), dc_gain, 1e-5);
    }

    // 2. L1-tiled sosfilt (N = 2600 > 2 * 1024 tiles), SosResult, SosResultF32, and sosfiltfilt
    const f64 wn[1] = {0.25};
    auto sos_res = sig::butter_sos(12, wn, sig::FilterType::Lowpass);
    CHECK(sos_res.is_ok());
    const auto& sos64 = sos_res.value();
    CHECK(sos64.num_sections == 6);
    CHECK(sos64.gain < 1.0 && sos64.gain > 0.0);

    auto sos_emb = sos64.with_embedded_gain();
    CHECK(sos_emb.is_ok());
    CHECK_NEAR(sos_emb.value().gain, 1.0, 1e-15);

    auto sos32_res = sos64.to_f32();
    CHECK(sos32_res.is_ok());
    const auto& sos32 = sos32_res.value();
    CHECK_NEAR(as<f64>(sos32.gain), 1.0, 1e-7);

    const usize kLongN = 2600;
    Array<f64> xl64(kLongN, 0.0), yl64(kLongN, 0.0), yl64_emb(kLongN, 0.0), yl64_ch(kLongN, 0.0);
    Array<f32> xl32(kLongN, 0.0f), yl32(kLongN, 0.0f), yl32_ch(kLongN, 0.0f);
    for (usize i = 0; i < kLongN; ++i) {
        xl64[i] = keel::sin(0.05 * as<f64>(i)) + 0.5 * keel::sin(1.9 * as<f64>(i));
        xl32[i] = as<f32>(xl64[i]);
    }

    CountingAllocator ca;
    CHECK(sig::sosfilt(sos64, xl64.as_ref(), yl64.as_mut_ref(), &ca.alloc).is_ok());
    CHECK(sig::sosfilt(sos_emb.value().view(), xl64.as_ref(), yl64_emb.as_mut_ref(), &ca.alloc)
              .is_ok());
    CHECK(sig::sosfilt(sos32, xl32.as_ref(), yl32.as_mut_ref(), &ca.alloc).is_ok());
    // Stack path for <= 32 sections & non-overlapping x/y must do 0 heap allocations
    CHECK(ca.heap_ops() == 0);

    for (usize i = 0; i < kLongN; ++i) {
        CHECK_NEAR(yl64[i], yl64_emb[i], 1e-12);
        CHECK_NEAR(as<f64>(yl32[i]), yl64[i], 2e-4);
    }

    // Chunked sosfilt zi/zf continuity across L1 tile boundaries
    Array<f64> zi_s64(12, 0.0), zf_s64(12, 0.0);
    Array<f32> zi_s32(12, 0.0f), zf_s32(12, 0.0f);
    usize ps = 0;
    const usize sos_chunks[4] = {1, 17, 300, 1150};
    usize sci = 0;
    while (ps < kLongN) {
        const usize cs = sos_chunks[sci % 4];
        ++sci;
        const usize rem = (kLongN - ps < cs) ? (kLongN - ps) : cs;
        CHECK(sig::sosfilt(sos64, xl64.as_ref().slice(ps, rem), zi_s64.as_ref(),
                           yl64_ch.as_mut_ref().slice(ps, rem), zf_s64.as_mut_ref())
                  .is_ok());
        CHECK(sig::sosfilt(sos32, xl32.as_ref().slice(ps, rem), zi_s32.as_ref(),
                           yl32_ch.as_mut_ref().slice(ps, rem), zf_s32.as_mut_ref())
                  .is_ok());
        for (usize k = 0; k < 12; ++k) {
            zi_s64[k] = zf_s64[k];
            zi_s32[k] = zf_s32[k];
        }
        ps += rem;
    }
    for (usize i = 0; i < kLongN; ++i) {
        CHECK_NEAR(yl64_ch[i], yl64[i], 1e-12);
        CHECK_NEAR(as<f64>(yl32_ch[i]), as<f64>(yl32[i]), 2e-5);
    }

    // sosfiltfilt f64, f32, SosResult & SosResultF32
    const usize kFfN = 256;
    Array<f64> xff64(kFfN, 0.0), yff64(kFfN, 0.0), yff64_mat(kFfN, 0.0);
    Array<f32> xff32(kFfN, 0.0f), yff32(kFfN, 0.0f), yff32_mat(kFfN, 0.0f);
    for (usize i = 0; i < kFfN; ++i) {
        xff64[i] = keel::cos(0.08 * as<f64>(i)) + 0.25 * keel::sin(2.4 * as<f64>(i));
        xff32[i] = as<f32>(xff64[i]);
    }
    CHECK(sig::sosfiltfilt(sos64, xff64.as_ref(), yff64.as_mut_ref()).is_ok());
    CHECK(sig::sosfiltfilt(sos_emb.value().view(), xff64.as_ref(), yff64_mat.as_mut_ref()).is_ok());
    CHECK(sig::sosfiltfilt(sos32, xff32.as_ref(), yff32.as_mut_ref()).is_ok());
    CHECK(sig::sosfiltfilt(sos32.view(), xff32.as_ref(), yff32_mat.as_mut_ref()).is_ok());
    for (usize i = 0; i < kFfN; ++i) {
        CHECK_NEAR(yff64[i], yff64_mat[i], 1e-11);
        CHECK_NEAR(as<f64>(yff32[i]), yff64[i], 5e-4);
        CHECK_NEAR(as<f64>(yff32_mat[i]), as<f64>(yff32[i]), 1e-5);
    }
}

f64 eval_sos_mag_z(const sig::SosResult& sos, f64 w_rad) noexcept {
    const c64 em1(keel::cos(-w_rad), keel::sin(-w_rad));
    const c64 em2(keel::cos(-2.0 * w_rad), keel::sin(-2.0 * w_rad));
    const auto v = sos.view();
    f64 log_mag = keel::log(keel::abs(sos.gain));
    for (usize s = 0; s < sos.num_sections; ++s) {
        const c64 num = v(s, 0) + v(s, 1) * em1 + v(s, 2) * em2;
        const c64 den = v(s, 3) + v(s, 4) * em1 + v(s, 5) * em2;
        const f64 num_abs = keel::hypot(num.re, num.im);
        const f64 den_abs = keel::hypot(den.re, den.im);
        if (num_abs == 0.0) return 0.0;
        log_mag += keel::log(num_abs) - keel::log(den_abs);
    }
    return keel::exp(log_mag);
}

bool sos_is_stable(const sig::SosResult& sos) noexcept {
    const auto v = sos.view();
    for (usize s = 0; s < sos.num_sections; ++s) {
        if (keel::abs(v(s, 3) - 1.0) > 1e-12) return false;
        const f64 a1 = v(s, 4);
        const f64 a2 = v(s, 5);
        // Jury stability test for 1 + a1*z^{-1} + a2*z^{-2}: |a2| < 1 and |a1| < 1 + a2
        if (!(keel::abs(a2) < 1.0 && keel::abs(a1) < 1.0 + a2)) return false;
    }
    return true;
}

void test_phase1_direct_zpk_sos_and_bessel() {
    // 1. bilinear_zpk with & without frequency prewarping
    {
        const f64 wn_an[1] = {keel::kTau * 250.0};
        auto tf_a = sig::butter(4, wn_an, sig::FilterType::Lowpass, true);
        auto lp = sig::butter_zpk(4, wn_an, sig::FilterType::Lowpass, true);
        CHECK(tf_a.is_ok() && lp.is_ok());

        // Compare bilinear_zpk(fp = 0) with bilinear(b, a)
        auto tf_d = sig::bilinear(tf_a.value().b.as_ref(), tf_a.value().a.as_ref(), 2000.0, 0.0);
        auto zpk_d = sig::bilinear_zpk(lp.value().z.as_ref(), lp.value().p.as_ref(), lp.value().k,
                                       2000.0, 0.0);
        CHECK(tf_d.is_ok() && zpk_d.is_ok());
        auto sos_d = sig::zp2sos(zpk_d.value().z.as_ref(), zpk_d.value().p.as_ref(),
                                 zpk_d.value().k, false);
        CHECK(sos_d.is_ok());
        const f64 w_test[3] = {0.1, 0.7, 1.5};
        c64 h_tf[3]{};
        CHECK(sig::freqz(tf_d.value().b.as_ref(), tf_d.value().a.as_ref(), w_test, h_tf).is_ok());
        for (usize i = 0; i < 3; ++i) {
            CHECK_NEAR(eval_sos_mag_z(sos_d.value(), w_test[i]),
                       keel::hypot(h_tf[i].re, h_tf[i].im), 1e-11);
        }

        // Prewarped bilinear_zpk at fp = 250 Hz hits exact -3 dB (1/sqrt(2)) at w = 2*pi*250/2000
        auto zpk_pw = sig::bilinear_zpk(lp.value().z.as_ref(), lp.value().p.as_ref(), lp.value().k,
                                        2000.0, 250.0);
        CHECK(zpk_pw.is_ok());
        auto sos_pw = sig::zp2sos(zpk_pw.value().z.as_ref(), zpk_pw.value().p.as_ref(),
                                  zpk_pw.value().k, false);
        CHECK(sos_pw.is_ok());
        const f64 w_cut = keel::kTau * 250.0 / 2000.0;
        CHECK_NEAR(eval_sos_mag_z(sos_pw.value(), w_cut), keel::kInvSqrt2, 1e-12);
    }

    // 2. BesselNorm::{Phase, Delay, Mag} on analog prototypes (n = 5, 20, and 128)
    const i32 bessel_orders[3] = {5, 20, 128};
    for (usize oi = 0; oi < 3; ++oi) {
        const i32 n = bessel_orders[oi];
        auto bp_phase = sig::besselap(n, sig::BesselNorm::Phase);
        auto bp_delay = sig::besselap(n, sig::BesselNorm::Delay);
        auto bp_mag = sig::besselap(n, sig::BesselNorm::Mag);
        CHECK(bp_phase.is_ok() && bp_delay.is_ok() && bp_mag.is_ok());

        // Phase norm: product of |p_i| == 1 and k == 1
        f64 sum_log_r = 0.0;
        for (usize i = 0; i < bp_phase.value().p.size(); ++i) {
            CHECK(bp_phase.value().p[i].re < 0.0);
            sum_log_r +=
                keel::log(keel::hypot(bp_phase.value().p[i].re, bp_phase.value().p[i].im));
        }
        CHECK_NEAR(sum_log_r, 0.0, 1e-11);
        CHECK_NEAR(bp_phase.value().k, 1.0, 1e-12);

        // Delay norm: DC group delay tau(0) = sum_i (-Re(p_i) / |p_i|^2) == 1.0 s
        f64 tau0 = 0.0;
        for (usize i = 0; i < bp_delay.value().p.size(); ++i) {
            const c64 pi = bp_delay.value().p[i];
            tau0 += (-pi.re) / (pi.re * pi.re + pi.im * pi.im);
        }
        CHECK_NEAR(tau0, 1.0, 1e-11);

        // Mag norm: |H(j * 1.0)| == 1 / sqrt(2)
        f64 log_mag_1 = keel::log(bp_mag.value().k);
        for (usize i = 0; i < bp_mag.value().p.size(); ++i) {
            const c64 diff = c64(0.0, 1.0) - bp_mag.value().p[i];
            log_mag_1 -= keel::log(keel::hypot(diff.re, diff.im));
        }
        CHECK_NEAR(keel::exp(log_mag_1), keel::kInvSqrt2, 1e-11);
    }

    // 3. High-order direct ZPK & SOS digital designs (n = 32 and n = 64, LP/HP/BP/BS)
    const f64 wn_lp[1] = {0.3};
    const f64 wn_hp[1] = {0.4};
    const f64 wn_bp[2] = {0.25, 0.55};
    const f64 wn_bs[2] = {0.25, 0.55};

    // Butterworth n = 32 & n = 64
    {
        auto b32_lp = sig::butter_sos(32, wn_lp, sig::FilterType::Lowpass);
        auto b64_lp = sig::butter_sos(64, wn_lp, sig::FilterType::Lowpass);
        auto b32_hp = sig::butter_sos(32, wn_hp, sig::FilterType::Highpass);
        auto b32_bp = sig::butter_sos(32, wn_bp, sig::FilterType::Bandpass);
        auto b32_bs = sig::butter_sos(32, wn_bs, sig::FilterType::Bandstop);
        auto bz64 = sig::butter_zpk(64, wn_lp, sig::FilterType::Lowpass);
        CHECK(b32_lp.is_ok() && b64_lp.is_ok() && b32_hp.is_ok() && b32_bp.is_ok() &&
              b32_bs.is_ok() && bz64.is_ok());
        CHECK(bz64.value().p.size() == 64);
        CHECK(sos_is_stable(b32_lp.value()) && sos_is_stable(b64_lp.value()));
        CHECK(sos_is_stable(b32_hp.value()) && sos_is_stable(b32_bp.value()) &&
              sos_is_stable(b32_bs.value()));

        CHECK_NEAR(eval_sos_mag_z(b64_lp.value(), 0.0), 1.0, 1e-10);
        CHECK_NEAR(eval_sos_mag_z(b64_lp.value(), 0.3 * keel::kPi), keel::kInvSqrt2, 1e-9);
        CHECK(eval_sos_mag_z(b64_lp.value(), 0.6 * keel::kPi) < 1e-12);

        CHECK_NEAR(eval_sos_mag_z(b32_hp.value(), keel::kPi), 1.0, 1e-10);
        CHECK_NEAR(eval_sos_mag_z(b32_hp.value(), 0.4 * keel::kPi), keel::kInvSqrt2, 1e-9);
        CHECK(eval_sos_mag_z(b32_hp.value(), 0.15 * keel::kPi) < 1e-10);

        CHECK_NEAR(eval_sos_mag_z(b32_bp.value(), 0.4 * keel::kPi), 1.0, 1e-6);
        CHECK(eval_sos_mag_z(b32_bp.value(), 0.05 * keel::kPi) < 1e-12);
        CHECK(eval_sos_mag_z(b32_bp.value(), 0.85 * keel::kPi) < 1e-12);

        CHECK_NEAR(eval_sos_mag_z(b32_bs.value(), 0.0), 1.0, 1e-10);
        CHECK_NEAR(eval_sos_mag_z(b32_bs.value(), keel::kPi), 1.0, 1e-10);
        CHECK(eval_sos_mag_z(b32_bs.value(), 0.4 * keel::kPi) < 1e-10);

        // Verify f32 SOS conversion & time-domain filtering at order 64 without overflow!
        auto b64_f32 = b64_lp.value().to_f32();
        CHECK(b64_f32.is_ok());
        Array<f32> x_pass(512, 0.0f), y_pass(512, 0.0f);
        for (usize i = 0; i < 512; ++i) {
            x_pass[i] = keel::sin(as<f32>(0.1 * keel::kPi * as<f64>(i)));
        }
        CHECK(sig::sosfilt(b64_f32.value(), x_pass.as_ref(), y_pass.as_mut_ref()).is_ok());
        f32 peak = 0.0f;
        for (usize i = 256; i < 512; ++i) {
            CHECK(keel::is_finite(y_pass[i]));
            const f32 a = keel::abs(y_pass[i]);
            if (a > peak) peak = a;
        }
        CHECK_NEAR(as<f64>(peak), 1.0, 2e-2);
    }

    // Chebyshev I, Chebyshev II, Elliptic & Bessel at order 32 / 64
    {
        auto c1_32 = sig::cheby1_sos(32, 0.5, wn_lp, sig::FilterType::Lowpass);
        auto c2_32 = sig::cheby2_sos(32, 60.0, wn_lp, sig::FilterType::Lowpass);
        auto el_24 = sig::ellip_sos(24, 0.5, 80.0, wn_lp, sig::FilterType::Lowpass);
        auto el_32_bs = sig::ellip_sos(16, 0.5, 70.0, wn_bs, sig::FilterType::Bandstop);
        auto be_32_mag =
            sig::besself_sos(32, wn_lp, sig::FilterType::Lowpass, sig::BesselNorm::Mag);
        auto be_64_ph =
            sig::besself_sos(64, wn_lp, sig::FilterType::Lowpass, sig::BesselNorm::Phase);
        auto be_16_dl =
            sig::besself_sos(16, wn_hp, sig::FilterType::Highpass, sig::BesselNorm::Delay);

        CHECK(c1_32.is_ok() && c2_32.is_ok() && el_24.is_ok() && el_32_bs.is_ok() &&
              be_32_mag.is_ok() && be_64_ph.is_ok() && be_16_dl.is_ok());
        CHECK(sos_is_stable(c1_32.value()) && sos_is_stable(c2_32.value()));
        CHECK(sos_is_stable(el_24.value()) && sos_is_stable(el_32_bs.value()));
        CHECK(sos_is_stable(be_32_mag.value()) && sos_is_stable(be_64_ph.value()) &&
              sos_is_stable(be_16_dl.value()));

        const f64 rp_lin = keel::pow(10.0, -0.5 / 20.0);
        CHECK(eval_sos_mag_z(c1_32.value(), 0.1 * keel::kPi) >= rp_lin - 1e-6);
        CHECK(eval_sos_mag_z(c1_32.value(), 0.45 * keel::kPi) < 1e-8);

        CHECK_NEAR(eval_sos_mag_z(c2_32.value(), 0.0), 1.0, 1e-10);
        CHECK(eval_sos_mag_z(c2_32.value(), 0.35 * keel::kPi) <= 1e-3 + 1e-6);

        CHECK(eval_sos_mag_z(el_24.value(), 0.28 * keel::kPi) >= rp_lin - 1e-6);
        CHECK(eval_sos_mag_z(el_24.value(), 0.32 * keel::kPi) <= 1e-4 + 1e-6);

        CHECK_NEAR(eval_sos_mag_z(be_32_mag.value(), 0.0), 1.0, 1e-9);
        CHECK_NEAR(eval_sos_mag_z(be_32_mag.value(), 0.3 * keel::kPi), keel::kInvSqrt2, 1e-8);
        CHECK_NEAR(eval_sos_mag_z(be_64_ph.value(), 0.0), 1.0, 1e-8);
        CHECK_NEAR(eval_sos_mag_z(be_16_dl.value(), keel::kPi), 1.0, 1e-9);
    }
}

template <typename T>
f64 eval_biquad_mag(const sig::BiquadCoeffs<T>& c, f64 w_rad) noexcept {
    const c64 em1(keel::cos(-w_rad), keel::sin(-w_rad));
    const c64 em2(keel::cos(-2.0 * w_rad), keel::sin(-2.0 * w_rad));
    const c64 num = as<f64>(c.b0) + as<f64>(c.b1) * em1 + as<f64>(c.b2) * em2;
    const c64 den = 1.0 + as<f64>(c.a1) * em1 + as<f64>(c.a2) * em2;
    return keel::hypot(num.re, num.im) / keel::hypot(den.re, den.im);
}

void test_phase1_rbj_biquad_eq() {
    const f64 fs = 48000.0;
    const f64 f0 = 1000.0;
    const f64 q = keel::kInvSqrt2;
    const f64 w0 = keel::kTau * f0 / fs;

    auto lp = sig::biquad_lowpass<f64>(f0, fs, q);
    auto hp = sig::biquad_highpass<f64>(f0, fs, q);
    auto bps = sig::biquad_bandpass_skirt<f64>(f0, fs, 2.0);
    auto bpp = sig::biquad_bandpass_peak<f64>(f0, fs, 2.0);
    auto nch = sig::biquad_notch<f64>(f0, fs, 4.0);
    auto ap = sig::biquad_allpass<f64>(f0, fs, 1.5);
    auto pk = sig::biquad_peaking_db<f64>(f0, fs, 1.2, 6.0);
    auto ls = sig::biquad_lowshelf_db<f64>(f0, fs, 1.0, 6.0);
    auto hs = sig::biquad_highshelf_db<f64>(f0, fs, 1.0, -6.0);
    auto dc = sig::biquad_dc_block<f64>(0.995);

    CHECK(lp.is_ok() && hp.is_ok() && bps.is_ok() && bpp.is_ok() && nch.is_ok());
    CHECK(ap.is_ok() && pk.is_ok() && ls.is_ok() && hs.is_ok() && dc.is_ok());

    CHECK_NEAR(eval_biquad_mag(lp.value(), 0.0), 1.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(lp.value(), w0), keel::kInvSqrt2, 1e-12);
    CHECK_NEAR(eval_biquad_mag(lp.value(), keel::kPi), 0.0, 1e-13);

    CHECK_NEAR(eval_biquad_mag(hp.value(), 0.0), 0.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(hp.value(), w0), keel::kInvSqrt2, 1e-12);
    CHECK_NEAR(eval_biquad_mag(hp.value(), keel::kPi), 1.0, 1e-13);

    CHECK_NEAR(eval_biquad_mag(bps.value(), 0.0), 0.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(bps.value(), w0), 2.0, 1e-12);
    CHECK_NEAR(eval_biquad_mag(bps.value(), keel::kPi), 0.0, 1e-13);

    CHECK_NEAR(eval_biquad_mag(bpp.value(), 0.0), 0.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(bpp.value(), w0), 1.0, 1e-12);
    CHECK_NEAR(eval_biquad_mag(bpp.value(), keel::kPi), 0.0, 1e-13);

    CHECK_NEAR(eval_biquad_mag(nch.value(), 0.0), 1.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(nch.value(), w0), 0.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(nch.value(), keel::kPi), 1.0, 1e-13);

    CHECK_NEAR(eval_biquad_mag(ap.value(), 0.0), 1.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(ap.value(), 0.3 * w0), 1.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(ap.value(), w0), 1.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(ap.value(), keel::kPi), 1.0, 1e-13);

    const f64 g6 = keel::pow(10.0, 6.0 / 20.0);
    const f64 g3 = keel::pow(10.0, 3.0 / 20.0);
    CHECK_NEAR(eval_biquad_mag(pk.value(), 0.0), 1.0, 1e-13);
    CHECK_NEAR(eval_biquad_mag(pk.value(), w0), g6, 1e-12);
    CHECK_NEAR(eval_biquad_mag(pk.value(), keel::kPi), 1.0, 1e-13);

    CHECK_NEAR(eval_biquad_mag(ls.value(), 0.0), g6, 1e-12);
    CHECK_NEAR(eval_biquad_mag(ls.value(), w0), g3, 1e-12);
    CHECK_NEAR(eval_biquad_mag(ls.value(), keel::kPi), 1.0, 1e-12);

    CHECK_NEAR(eval_biquad_mag(hs.value(), 0.0), 1.0, 1e-12);
    CHECK_NEAR(eval_biquad_mag(hs.value(), w0), 1.0 / g3, 1e-12);
    CHECK_NEAR(eval_biquad_mag(hs.value(), keel::kPi), 1.0 / g6, 1e-12);

    CHECK_NEAR(eval_biquad_mag(dc.value(), 0.0), 0.0, 1e-14);
    CHECK_NEAR(eval_biquad_mag(dc.value(), keel::kPi), 1.0, 1e-14);
    CHECK(eval_biquad_mag(dc.value(), w0) > 0.999);

    // f32 RBJ variants match f64
    auto pk32 = sig::biquad_peaking_db<f32>(1000.0f, 48000.0f, 1.2f, 6.0f);
    auto ls32 = sig::biquad_lowshelf_db<f32>(1000.0f, 48000.0f, 1.0f, 6.0f);
    auto dc32 = sig::biquad_dc_block<f32>(0.995f);
    CHECK(pk32.is_ok() && ls32.is_ok() && dc32.is_ok());
    CHECK_NEAR(eval_biquad_mag(pk32.value(), w0), g6, 5e-5);
    CHECK_NEAR(eval_biquad_mag(ls32.value(), 0.0), g6, 5e-5);
    CHECK_NEAR(eval_biquad_mag(dc32.value(), 0.0), 0.0, 1e-6);

    // Validation checks
    CHECK(sig::biquad_lowpass<f64>(0.0, fs, q).error().code == ErrorCode::InvalidArgument);
    CHECK(sig::biquad_lowpass<f64>(24000.0, fs, q).error().code == ErrorCode::InvalidArgument);
    CHECK(sig::biquad_lowpass<f64>(f0, 0.0, q).error().code == ErrorCode::InvalidArgument);
    CHECK(sig::biquad_lowpass<f64>(f0, fs, 0.0).error().code == ErrorCode::InvalidArgument);
    CHECK(sig::biquad_dc_block<f64>(1.0).error().code == ErrorCode::InvalidArgument);
    CHECK(sig::biquad_dc_block<f64>(0.0).error().code == ErrorCode::InvalidArgument);
}

void test_phase1_f32_c32_overloads() {
    // 1. All 15 f32 window functions vs f64
    {
        const usize kW = 32;
        f64 w64[kW]{};
        f32 w32[kW]{};
        auto cmp_win = [&]() {
            for (usize i = 0; i < kW; ++i) CHECK_NEAR(as<f64>(w32[i]), w64[i], 1e-6);
        };
        sig::rectwin(MutArrayRef<f64>(w64, kW));
        sig::rectwin(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::hann(MutArrayRef<f64>(w64, kW));
        sig::hann(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::hamming(MutArrayRef<f64>(w64, kW));
        sig::hamming(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::blackman(MutArrayRef<f64>(w64, kW));
        sig::blackman(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::bartlett(MutArrayRef<f64>(w64, kW));
        sig::bartlett(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::triang(MutArrayRef<f64>(w64, kW));
        sig::triang(MutArrayRef<f32>(w32, kW));
        cmp_win();
        CHECK(sig::kaiser(6.0, MutArrayRef<f64>(w64, kW)).is_ok());
        CHECK(sig::kaiser(6.0, MutArrayRef<f32>(w32, kW)).is_ok());
        cmp_win();
        CHECK(sig::tukeywin(0.4, MutArrayRef<f64>(w64, kW)).is_ok());
        CHECK(sig::tukeywin(0.4, MutArrayRef<f32>(w32, kW)).is_ok());
        cmp_win();
        sig::flattopwin(MutArrayRef<f64>(w64, kW));
        sig::flattopwin(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::parzenwin(MutArrayRef<f64>(w64, kW));
        sig::parzenwin(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::nuttallwin(MutArrayRef<f64>(w64, kW));
        sig::nuttallwin(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::blackmanharris(MutArrayRef<f64>(w64, kW));
        sig::blackmanharris(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::bohmanwin(MutArrayRef<f64>(w64, kW));
        sig::bohmanwin(MutArrayRef<f32>(w32, kW));
        cmp_win();
        sig::barthannwin(MutArrayRef<f64>(w64, kW));
        sig::barthannwin(MutArrayRef<f32>(w32, kW));
        cmp_win();
        CHECK(sig::gausswin(2.5, MutArrayRef<f64>(w64, kW)).is_ok());
        CHECK(sig::gausswin(2.5, MutArrayRef<f32>(w32, kW)).is_ok());
        cmp_win();
    }

    // 2. conv_1d, conv_1d_auto (FFT path), and fftfilt for f32, c64, c32
    {
        const usize kA = 160;
        const usize kB = 96;
        const usize kOut = kA + kB - 1;
        Array<f32> a32(kA, 0.0f), b32(kB, 0.0f), c_dir32(kOut, 0.0f), c_auto32(kOut, 0.0f);
        Array<c64> ac64(kA, c64{}), bc64(kB, c64{}), cc_dir64(kOut, c64{}), cc_auto64(kOut, c64{});
        Array<c32> ac32(kA, c32{}), bc32(kB, c32{}), cc_dir32(kOut, c32{}), cc_auto32(kOut, c32{});
        for (usize i = 0; i < kA; ++i) {
            a32[i] = as<f32>(keel::sin(0.17 * as<f64>(i)));
            ac64[i] = c64(keel::cos(0.11 * as<f64>(i)), keel::sin(0.23 * as<f64>(i)));
            ac32[i] = c32(as<f32>(ac64[i].re), as<f32>(ac64[i].im));
        }
        for (usize i = 0; i < kB; ++i) {
            b32[i] = as<f32>(keel::cos(0.31 * as<f64>(i)) / as<f64>(i + 2));
            bc64[i] = c64(0.4 / as<f64>(i + 1), -0.3 * keel::cos(0.19 * as<f64>(i)));
            bc32[i] = c32(as<f32>(bc64[i].re), as<f32>(bc64[i].im));
        }
        CHECK(sig::conv_1d(a32.as_ref(), b32.as_ref(), c_dir32.as_mut_ref()).is_ok());
        CHECK(sig::conv_1d_auto(a32.as_ref(), b32.as_ref(), c_auto32.as_mut_ref()).is_ok());
        CHECK(sig::conv_1d(ac64.as_ref(), bc64.as_ref(), cc_dir64.as_mut_ref()).is_ok());
        CHECK(sig::conv_1d_auto(ac64.as_ref(), bc64.as_ref(), cc_auto64.as_mut_ref()).is_ok());
        CHECK(sig::conv_1d(ac32.as_ref(), bc32.as_ref(), cc_dir32.as_mut_ref()).is_ok());
        CHECK(sig::conv_1d_auto(ac32.as_ref(), bc32.as_ref(), cc_auto32.as_mut_ref()).is_ok());
        for (usize i = 0; i < kOut; ++i) {
            CHECK_NEAR(as<f64>(c_auto32[i]), as<f64>(c_dir32[i]), 5e-5);
            check_complex_near(cc_auto64[i], cc_dir64[i], 1e-11, __LINE__);
            check_complex32_near(cc_auto32[i], cc_dir32[i], 5e-5, __LINE__);
        }

        // fftfilt f32 & c32
        Array<f32> ff32(kA, 0.0f);
        Array<c32> ffc32(kA, c32{});
        CHECK(sig::fftfilt(b32.as_ref().slice(0, 31), a32.as_ref(), 0, ff32.as_mut_ref()).is_ok());
        CHECK(sig::fftfilt(bc32.as_ref().slice(0, 31), ac32.as_ref(), 0, ffc32.as_mut_ref())
                  .is_ok());
        Array<f32> fir32(kA, 0.0f);
        Array<c32> firc32(kA, c32{});
        CHECK(sig::fir_filter(b32.as_ref().slice(0, 31), a32.as_ref(), fir32.as_mut_ref())
                  .is_ok());
        CHECK(sig::fir_filter(bc32.as_ref().slice(0, 31), ac32.as_ref(), firc32.as_mut_ref())
                  .is_ok());
        for (usize i = 0; i < kA; ++i) {
            CHECK_NEAR(as<f64>(ff32[i]), as<f64>(fir32[i]), 5e-5);
            check_complex32_near(ffc32[i], firc32[i], 5e-5, __LINE__);
        }
    }

    // 3. Highway-vectorized upfirdn & resample (f32, c64, c32)
    {
        const usize lx = 128;
        const usize lh = 75;
        const usize p = 3;
        const usize q = 2;
        const usize lout = sig::upfirdn_length(lx, lh, p, q);
        Array<f64> x64(lx, 0.0), h64(lh, 0.0), u64(lout, 0.0);
        Array<f32> x32(lx, 0.0f), h32(lh, 0.0f), u32(lout, 0.0f);
        Array<c64> xc64(lx, c64{}), hc64(lh, c64{}), uc64_r(lout, c64{}), uc64_c(lout, c64{});
        Array<c32> xc32(lx, c32{}), hc32(lh, c32{}), uc32_r(lout, c32{}), uc32_c(lout, c32{});

        for (usize i = 0; i < lx; ++i) {
            x64[i] = keel::sin(0.14 * as<f64>(i));
            x32[i] = as<f32>(x64[i]);
            xc64[i] = c64(x64[i], keel::cos(0.09 * as<f64>(i)));
            xc32[i] = c32(as<f32>(xc64[i].re), as<f32>(xc64[i].im));
        }
        for (usize i = 0; i < lh; ++i) {
            h64[i] = keel::cos(0.21 * as<f64>(i)) / as<f64>(i + 3);
            h32[i] = as<f32>(h64[i]);
            hc64[i] = c64(h64[i], -0.5 * h64[i]);
            hc32[i] = c32(as<f32>(hc64[i].re), as<f32>(hc64[i].im));
        }

        CHECK(sig::upfirdn(x64.as_ref(), h64.as_ref(), p, q, u64.as_mut_ref()).is_ok());
        CHECK(sig::upfirdn(x32.as_ref(), h32.as_ref(), p, q, u32.as_mut_ref()).is_ok());
        CHECK(sig::upfirdn(xc64.as_ref(), h64.as_ref(), p, q, uc64_r.as_mut_ref()).is_ok());
        CHECK(sig::upfirdn(xc64.as_ref(), hc64.as_ref(), p, q, uc64_c.as_mut_ref()).is_ok());
        CHECK(sig::upfirdn(xc32.as_ref(), h32.as_ref(), p, q, uc32_r.as_mut_ref()).is_ok());
        CHECK(sig::upfirdn(xc32.as_ref(), hc32.as_ref(), p, q, uc32_c.as_mut_ref()).is_ok());

        for (usize i = 0; i < lout; ++i) {
            CHECK_NEAR(as<f64>(u32[i]), u64[i], 2e-5);
            CHECK_NEAR(uc64_r[i].re, u64[i], 1e-12);
            check_complex32_near(uc32_r[i], c32(as<f32>(uc64_r[i].re), as<f32>(uc64_r[i].im)),
                                 3e-5, __LINE__);
            check_complex32_near(uc32_c[i], c32(as<f32>(uc64_c[i].re), as<f32>(uc64_c[i].im)),
                                 3e-5, __LINE__);
        }

        auto rs64 = sig::resample_with_filter(x64.as_ref(), 3, 4);
        auto rs32 = sig::resample_with_filter(x32.as_ref(), 3, 4);
        auto r32_only = sig::resample(x32.as_ref(), 3, 4);
        auto rc64 = sig::resample(xc64.as_ref(), 3, 4);
        auto rc32 = sig::resample(xc32.as_ref(), 3, 4);
        CHECK(rs64.is_ok() && rs32.is_ok() && r32_only.is_ok() && rc64.is_ok() && rc32.is_ok());
        CHECK(rs32.value().y.size() == rs64.value().y.size());
        for (usize i = 0; i < rs64.value().y.size(); ++i) {
            CHECK_NEAR(as<f64>(rs32.value().y[i]), rs64.value().y[i], 5e-5);
            CHECK_NEAR(as<f64>(r32_only.value()[i]), rs64.value().y[i], 5e-5);
            CHECK_NEAR(rc64.value()[i].re, rs64.value().y[i], 1e-12);
            check_complex32_near(
                rc32.value()[i], c32(as<f32>(rc64.value()[i].re), as<f32>(rc64.value()[i].im)),
                5e-5, __LINE__);
        }
    }

    // 4. dct / idct (f32 Types 1..4), hilbert (f32), stft / istft (f32 & c32)
    {
        const usize kD = 24;
        Array<f64> xd64(kD, 0.0), d64(kD, 0.0);
        Array<f32> xd32(kD, 0.0f), d32(kD, 0.0f), id32(kD, 0.0f);
        for (usize i = 0; i < kD; ++i) {
            xd64[i] = keel::cos(0.22 * as<f64>(i)) - 0.3 * keel::sin(0.7 * as<f64>(i));
            xd32[i] = as<f32>(xd64[i]);
        }
        const sig::DctType types[4] = {sig::DctType::Type1, sig::DctType::Type2,
                                       sig::DctType::Type3, sig::DctType::Type4};
        for (usize ti = 0; ti < 4; ++ti) {
            CHECK(sig::dct(xd64.as_ref(), types[ti], d64.as_mut_ref()).is_ok());
            CHECK(sig::dct(xd32.as_ref(), types[ti], d32.as_mut_ref()).is_ok());
            CHECK(sig::idct(d32.as_ref(), types[ti], id32.as_mut_ref()).is_ok());
            for (usize i = 0; i < kD; ++i) {
                CHECK_NEAR(as<f64>(d32[i]), d64[i], 2e-5);
                CHECK_NEAR(as<f64>(id32[i]), as<f64>(xd32[i]), 2e-5);
            }
        }

        // hilbert f32
        Array<c64> h64(kD, c64{});
        Array<c32> h32(kD, c32{});
        CHECK(sig::hilbert(xd64.as_ref(), h64.as_mut_ref()).is_ok());
        CHECK(sig::hilbert(xd32.as_ref(), h32.as_mut_ref()).is_ok());
        for (usize i = 0; i < kD; ++i) {
            check_complex32_near(h32[i], c32(as<f32>(h64[i].re), as<f32>(h64[i].im)), 2e-5,
                                 __LINE__);
        }

        // stft / istft f32 & c32
        const usize kM = 32;
        const usize kOv = 16;
        const usize kNfft = 32;
        const usize kFrames = 7;
        const usize kSigLen = (kFrames - 1) * (kM - kOv) + kM;
        Array<f32> win32(kM, 0.0f), xs32(kSigLen, 0.0f), xr32(kSigLen, 0.0f);
        Array<c32> xsc32(kSigLen, c32{});
        sig::hann(win32.as_mut_ref());
        // Make periodic Hann (or positive Hamming) so interior + edges reconstruct everywhere:
        sig::hamming(win32.as_mut_ref());
        for (usize i = 0; i < kSigLen; ++i) {
            xs32[i] = as<f32>(keel::sin(0.19 * as<f64>(i)) + 0.4 * keel::cos(0.51 * as<f64>(i)));
            xsc32[i] = c32(xs32[i], 0.5f * xs32[i]);
        }
        Array<c32> s_one((kNfft / 2 + 1) * kFrames, c32{});
        MutMatRef<c32> s_one_mat(s_one.as_mut_ref(), kNfft / 2 + 1, kFrames);
        CHECK(sig::stft(xs32.as_ref(), win32.as_ref(), kOv, kNfft, sig::StftRange::OneSided,
                        s_one_mat)
                  .is_ok());
        CHECK(sig::istft(MatRef<c32>(s_one.as_ref(), kNfft / 2 + 1, kFrames), win32.as_ref(), kOv,
                         kNfft, sig::StftRange::OneSided, xr32.as_mut_ref())
                  .is_ok());
        for (usize i = 0; i < kSigLen; ++i) {
            CHECK_NEAR(as<f64>(xr32[i]), as<f64>(xs32[i]), 2e-5);
        }

        Array<c32> s_cen(kNfft * kFrames, c32{});
        MutMatRef<c32> s_cen_mat(s_cen.as_mut_ref(), kNfft, kFrames);
        CHECK(sig::stft(xsc32.as_ref(), win32.as_ref(), kOv, kNfft, sig::StftRange::Centered,
                        s_cen_mat)
                  .is_ok());
    }
}

void test_phase2_streaming_dsp() {
    CountingAllocator ca;

    // 1. FirStream (<f32,f32>, <f64,f64>, <c32,c32>, <c64,c64>, <c32,f32>, <c64,f64>)
    {
        const usize kN = 413;
        Array<f64> b64(35, 0.0), x64(kN, 0.0), ref64(kN, 0.0), out64(kN, 0.0);
        Array<f32> b32(35, 0.0f), x32(kN, 0.0f), ref32(kN, 0.0f), out32(kN, 0.0f);
        Array<c64> bc64(21, c64{}), xc64(kN, c64{}), refc64(kN, c64{}), outc64(kN, c64{}),
            refm64(kN, c64{}), outm64(kN, c64{});
        Array<c32> bc32(21, c32{}), xc32(kN, c32{}), refc32(kN, c32{}), outc32(kN, c32{}),
            refm32(kN, c32{}), outm32(kN, c32{});

        for (usize k = 0; k < 35; ++k) {
            b64[k] = keel::cos(0.23 * as<f64>(k)) / as<f64>(k + 2);
            b32[k] = as<f32>(b64[k]);
        }
        for (usize k = 0; k < 21; ++k) {
            bc64[k] = c64(0.3 / as<f64>(k + 1), -0.2 * keel::sin(0.5 * as<f64>(k)));
            bc32[k] = c32(as<f32>(bc64[k].re), as<f32>(bc64[k].im));
        }
        for (usize i = 0; i < kN; ++i) {
            x64[i] = keel::sin(0.13 * as<f64>(i)) - 0.25 * keel::cos(0.71 * as<f64>(i));
            x32[i] = as<f32>(x64[i]);
            xc64[i] = c64(x64[i], keel::cos(0.19 * as<f64>(i)));
            xc32[i] = c32(as<f32>(xc64[i].re), as<f32>(xc64[i].im));
        }

        CHECK(sig::fir_filter(b64.as_ref(), x64.as_ref(), ref64.as_mut_ref()).is_ok());
        CHECK(sig::fir_filter(b32.as_ref(), x32.as_ref(), ref32.as_mut_ref()).is_ok());
        CHECK(sig::fir_filter(bc64.as_ref(), xc64.as_ref(), refc64.as_mut_ref()).is_ok());
        CHECK(sig::fir_filter(bc32.as_ref(), xc32.as_ref(), refc32.as_mut_ref()).is_ok());
        CHECK(sig::fir_filter(b64.as_ref(), xc64.as_ref(), refm64.as_mut_ref()).is_ok());
        CHECK(sig::fir_filter(b32.as_ref(), xc32.as_ref(), refm32.as_mut_ref()).is_ok());

        auto fs64 = sig::FirStream<f64, f64>::create(b64.as_ref(), &ca.alloc);
        auto fs32 = sig::FirStream<f32, f32>::create(b32.as_ref(), &ca.alloc);
        auto fsc64 = sig::FirStream<c64, c64>::create(bc64.as_ref(), &ca.alloc);
        auto fsc32 = sig::FirStream<c32, c32>::create(bc32.as_ref(), &ca.alloc);
        auto fsm64 = sig::FirStream<c64, f64>::create(b64.as_ref(), &ca.alloc);
        auto fsm32 = sig::FirStream<c32, f32>::create(b32.as_ref(), &ca.alloc);
        CHECK(fs64.is_ok() && fs32.is_ok() && fsc64.is_ok() && fsc32.is_ok() && fsm64.is_ok() &&
              fsm32.is_ok());

        ca.reset_counts();
        const usize chunks[5] = {1, 7, 19, 64, 150};
        usize pos = 0;
        usize ci = 0;
        while (pos < kN) {
            const usize cs = chunks[ci % 5];
            ++ci;
            const usize rem = (kN - pos < cs) ? (kN - pos) : cs;
            CHECK(fs64.value()
                      .process(x64.as_ref().slice(pos, rem), out64.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(fs32.value()
                      .process(x32.as_ref().slice(pos, rem), out32.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(fsc64.value()
                      .process(xc64.as_ref().slice(pos, rem),
                               outc64.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(fsc32.value()
                      .process(xc32.as_ref().slice(pos, rem),
                               outc32.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(fsm64.value()
                      .process(xc64.as_ref().slice(pos, rem),
                               outm64.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(fsm32.value()
                      .process(xc32.as_ref().slice(pos, rem),
                               outm32.as_mut_ref().slice(pos, rem))
                      .is_ok());
            pos += rem;
        }
        CHECK(ca.heap_ops() == 0);

        for (usize i = 0; i < kN; ++i) {
            CHECK_NEAR(out64[i], ref64[i], 1e-12);
            CHECK_NEAR(as<f64>(out32[i]), as<f64>(ref32[i]), 1e-5);
            check_complex_near(outc64[i], refc64[i], 1e-12, __LINE__);
            check_complex32_near(outc32[i], refc32[i], 1e-5, __LINE__);
            check_complex_near(outm64[i], refm64[i], 1e-12, __LINE__);
            check_complex32_near(outm32[i], refm32[i], 1e-5, __LINE__);
        }

        // reset() + process_sample
        fs64.value().reset();
        for (usize i = 0; i < 40; ++i) {
            CHECK_NEAR(fs64.value().process_sample(x64[i]), ref64[i], 1e-12);
        }
        CHECK(ca.heap_ops() == 0);
    }

    // 2. SosStream (f64 & f32: 1-ch process, 3-ch planar & interleaved, move semantics, reset)
    {
        const f64 wn[1] = {0.2};
        auto sos_res = sig::butter_sos(8, wn, sig::FilterType::Lowpass);
        CHECK(sos_res.is_ok());
        auto sos32_res = sos_res.value().to_f32();
        CHECK(sos32_res.is_ok());

        const usize kN = 1400;
        Array<f64> ch0(kN, 0.0), ch1(kN, 0.0), ch2(kN, 0.0);
        Array<f64> ref0(kN, 0.0), ref1(kN, 0.0), ref2(kN, 0.0);
        for (usize i = 0; i < kN; ++i) {
            ch0[i] = keel::sin(0.06 * as<f64>(i));
            ch1[i] = keel::cos(0.15 * as<f64>(i)) - 0.3 * keel::sin(1.4 * as<f64>(i));
            ch2[i] = 0.5 * keel::sin(0.25 * as<f64>(i)) + 0.5 * keel::cos(2.1 * as<f64>(i));
        }
        CHECK(sig::sosfilt(sos_res.value(), ch0.as_ref(), ref0.as_mut_ref()).is_ok());
        CHECK(sig::sosfilt(sos_res.value(), ch1.as_ref(), ref1.as_mut_ref()).is_ok());
        CHECK(sig::sosfilt(sos_res.value(), ch2.as_ref(), ref2.as_mut_ref()).is_ok());

        auto ss1 = sig::SosStream<f64>::create(sos_res.value(), 1, &ca.alloc);
        auto ss_pl = sig::SosStream<f64>::create(sos_res.value(), 3, &ca.alloc);
        auto ss_il = sig::SosStream<f64>::create(sos_res.value(), 3, &ca.alloc);
        auto ss32 = sig::SosStream<f32>::create(sos32_res.value(), 1, &ca.alloc);
        CHECK(ss1.is_ok() && ss_pl.is_ok() && ss_il.is_ok() && ss32.is_ok());

        // Move construction check
        sig::SosStream<f64> ss1_moved(keel::move(ss1.value()));
        CHECK(!ss1_moved.empty() && ss1_moved.channels() == 1 && ss1_moved.num_sections() == 4);

        Array<f64> out_1ch(kN, 0.0), out_p0(kN, 0.0), out_p1(kN, 0.0), out_p2(kN, 0.0);
        Array<f64> in_inter(kN * 3, 0.0), out_inter(kN * 3, 0.0);
        Array<f32> in32(kN, 0.0f), out32(kN, 0.0f);
        for (usize i = 0; i < kN; ++i) {
            in_inter[i * 3 + 0] = ch0[i];
            in_inter[i * 3 + 1] = ch1[i];
            in_inter[i * 3 + 2] = ch2[i];
            in32[i] = as<f32>(ch0[i]);
        }

        ca.reset_counts();
        usize pos = 0;
        const usize chunks[4] = {1, 13, 64, 513};
        usize ci = 0;
        while (pos < kN) {
            const usize cs = chunks[ci % 4];
            ++ci;
            const usize rem = (kN - pos < cs) ? (kN - pos) : cs;
            CHECK(ss1_moved
                      .process(ch0.as_ref().slice(pos, rem),
                               out_1ch.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(ss32.value()
                      .process(in32.as_ref().slice(pos, rem),
                               out32.as_mut_ref().slice(pos, rem))
                      .is_ok());

            const ArrayRef<f64> in_planes[3] = {ch0.as_ref().slice(pos, rem),
                                                ch1.as_ref().slice(pos, rem),
                                                ch2.as_ref().slice(pos, rem)};
            MutArrayRef<f64> out_planes[3] = {out_p0.as_mut_ref().slice(pos, rem),
                                              out_p1.as_mut_ref().slice(pos, rem),
                                              out_p2.as_mut_ref().slice(pos, rem)};
            CHECK(ss_pl.value().process_planar(in_planes, out_planes).is_ok());

            CHECK(ss_il.value()
                      .process_interleaved(in_inter.as_ref().slice(pos * 3, rem * 3),
                                           out_inter.as_mut_ref().slice(pos * 3, rem * 3))
                      .is_ok());
            pos += rem;
        }
        CHECK(ca.heap_ops() == 0);

        for (usize i = 0; i < kN; ++i) {
            CHECK_NEAR(out_1ch[i], ref0[i], 1e-12);
            CHECK_NEAR(as<f64>(out32[i]), ref0[i], 2e-4);
            CHECK_NEAR(out_p0[i], ref0[i], 1e-12);
            CHECK_NEAR(out_p1[i], ref1[i], 1e-12);
            CHECK_NEAR(out_p2[i], ref2[i], 1e-12);
            CHECK_NEAR(out_inter[i * 3 + 0], ref0[i], 1e-12);
            CHECK_NEAR(out_inter[i * 3 + 1], ref1[i], 1e-12);
            CHECK_NEAR(out_inter[i * 3 + 2], ref2[i], 1e-12);
        }

        ss1_moved.reset();
        Array<f64> again(32, 0.0);
        CHECK(ss1_moved.process(ch0.as_ref().slice(0, 32), again.as_mut_ref()).is_ok());
        for (usize i = 0; i < 32; ++i) CHECK_NEAR(again[i], ref0[i], 1e-12);
        CHECK(ca.heap_ops() == 0);
    }

    // 3. ResamplerStream (f32, f64, c32, c64; all quality presets, push == pull, skip_output)
    {
        const sig::ResampleQuality quals[5] = {
            sig::ResampleQuality::Draft, sig::ResampleQuality::Low, sig::ResampleQuality::Normal,
            sig::ResampleQuality::High, sig::ResampleQuality::Ultra};
        for (usize qi = 0; qi < 5; ++qi) {
            auto rq = sig::ResamplerStream<f64>::create(quals[qi], 3, 2, 1.0, 0.5, &ca.alloc);
            CHECK(rq.is_ok());
        }

        const usize kInLen = 640;
        Array<f64> xin(kInLen, 0.0);
        Array<f32> xin32(kInLen, 0.0f);
        Array<c64> xinc64(kInLen, c64{});
        Array<c32> xinc32(kInLen, c32{});
        for (usize i = 0; i < kInLen; ++i) {
            // Bandlimited two-tone test signal well inside Nyquist
            xin[i] = keel::sin(keel::kTau * 1000.0 * as<f64>(i) / 48000.0) +
                     0.5 * keel::cos(keel::kTau * 3500.0 * as<f64>(i) / 48000.0);
            xin32[i] = as<f32>(xin[i]);
            xinc64[i] = c64(xin[i], keel::cos(keel::kTau * 1000.0 * as<f64>(i) / 48000.0));
            xinc32[i] = c32(as<f32>(xinc64[i].re), as<f32>(xinc64[i].im));
        }

        auto rs_shot =
            sig::ResamplerStream<f64>::create(sig::ResampleQuality::High, 3, 2, 1.0, 0.5, &ca.alloc);
        auto rs_push =
            sig::ResamplerStream<f64>::create(sig::ResampleQuality::High, 3, 2, 1.0, 0.5, &ca.alloc);
        auto rs_pull =
            sig::ResamplerStream<f64>::create(sig::ResampleQuality::High, 3, 2, 1.0, 0.5, &ca.alloc);
        auto rs32 =
            sig::ResamplerStream<f32>::create(sig::ResampleQuality::High, 3, 2, 1.0, 0.5, &ca.alloc);
        auto rsc64 = sig::ResamplerStream<c64>::create_custom(16, 3, 2, 8.6, 1.0, 0.5, &ca.alloc);
        auto rsc32 = sig::ResamplerStream<c32>::create_custom(16, 3, 2, 8.6, 1.0, 0.5, &ca.alloc);
        CHECK(rs_shot.is_ok() && rs_push.is_ok() && rs_pull.is_ok() && rs32.is_ok() &&
              rsc64.is_ok() && rsc32.is_ok());

        const usize total_out = rs_shot.value().output_size_for_input(kInLen);
        CHECK(total_out > 0);
        Array<f64> y_shot(total_out, 0.0), y_push(total_out, 0.0), y_pull(total_out, 0.0);
        Array<f32> y32(total_out, 0.0f);
        Array<c64> yc64(rsc64.value().output_size_for_input(kInLen), c64{});
        Array<c32> yc32(rsc32.value().output_size_for_input(kInLen), c32{});

        ca.reset_counts();
        auto n_shot = rs_shot.value().process_push(xin.as_ref(), y_shot.as_mut_ref());
        CHECK(n_shot.is_ok() && n_shot.value() == total_out);

        // Arbitrary push chunks
        usize in_pos = 0;
        usize out_pos = 0;
        const usize push_chunks[5] = {1, 5, 19, 64, 137};
        usize pci = 0;
        while (in_pos < kInLen) {
            const usize cs = push_chunks[pci % 5];
            ++pci;
            const usize rem = (kInLen - in_pos < cs) ? (kInLen - in_pos) : cs;
            const usize expected_n = rs_push.value().output_size_for_input(rem);
            auto nw = rs_push.value().process_push(xin.as_ref().slice(in_pos, rem),
                                                   y_push.as_mut_ref().slice(out_pos, expected_n));
            CHECK(nw.is_ok() && nw.value() == expected_n);
            auto nw32 = rs32.value().process_push(xin32.as_ref().slice(in_pos, rem),
                                                  y32.as_mut_ref().slice(out_pos, expected_n));
            CHECK(nw32.is_ok() && nw32.value() == expected_n);
            in_pos += rem;
            out_pos += expected_n;
        }
        CHECK(out_pos == total_out);

        // Arbitrary pull chunks
        usize pull_in = 0;
        usize pull_out = 0;
        const usize pull_chunks[4] = {1, 11, 48, 129};
        usize plci = 0;
        while (pull_out < total_out) {
            const usize ocs = pull_chunks[plci % 4];
            ++plci;
            const usize orem = (total_out - pull_out < ocs) ? (total_out - pull_out) : ocs;
            const usize req_in = rs_pull.value().input_size_for_output(orem);
            CHECK(pull_in + req_in <= kInLen);
            auto cons = rs_pull.value().process_pull(xin.as_ref().slice(pull_in, req_in),
                                                     y_pull.as_mut_ref().slice(pull_out, orem));
            CHECK(cons.is_ok() && cons.value() == req_in);
            pull_in += req_in;
            pull_out += orem;
        }

        auto n_c64 = rsc64.value().process_push(xinc64.as_ref(), yc64.as_mut_ref());
        auto n_c32 = rsc32.value().process_push(xinc32.as_ref(), yc32.as_mut_ref());
        CHECK(n_c64.is_ok() && n_c32.is_ok());
        CHECK(ca.heap_ops() == 0);

        for (usize i = 0; i < total_out; ++i) {
            CHECK_NEAR(y_push[i], y_shot[i], 1e-13);
            CHECK_NEAR(y_pull[i], y_shot[i], 1e-13);
            CHECK_NEAR(as<f64>(y32[i]), y_shot[i], 5e-5);
        }
        for (usize i = 0; i < yc64.size(); ++i) {
            check_complex32_near(yc32[i], c32(as<f32>(yc64[i].re), as<f32>(yc64[i].im)), 5e-5,
                                 __LINE__);
        }

        // Verify resampled 72 kHz signal accuracy after group delay compensation via skip_output
        rs_shot.value().reset();
        const usize d_out = rs_shot.value().delay_samples();
        const f64 frac_delay = rs_shot.value().fractional_delay();
        CHECK(frac_delay > 0.0);
        const f64 frac_rem = as<f64>(d_out) - frac_delay;
        const usize consumed_skip = rs_shot.value().skip_output(d_out, xin.as_ref());
        const usize rem_out = rs_shot.value().output_size_for_input(kInLen - consumed_skip);
        Array<f64> y_aligned(rem_out, 0.0);
        auto na = rs_shot.value().process_push(xin.as_ref().slice(consumed_skip),
                                               y_aligned.as_mut_ref());
        CHECK(na.is_ok());
        for (usize m = 40; m + 40 < na.value(); ++m) {
            const f64 t_sec = (as<f64>(m) + frac_rem) / 72000.0;
            const f64 expected = keel::sin(keel::kTau * 1000.0 * t_sec) +
                                 0.5 * keel::cos(keel::kTau * 3500.0 * t_sec);
            CHECK_NEAR(y_aligned[m], expected, 2e-3);
        }
    }

    // 4. FftConvolver (f32 & f64: zero-latency multi-partition causal match vs fir_filter)
    {
        const usize kIrLen = 420;
        const usize kN = 1350;
        Array<f64> ir64(kIrLen, 0.0), x64(kN, 0.0), ref64(kN, 0.0), out64(kN, 0.0);
        Array<f32> ir32(kIrLen, 0.0f), x32(kN, 0.0f), ref32(kN, 0.0f), out32(kN, 0.0f);
        for (usize k = 0; k < kIrLen; ++k) {
            ir64[k] = keel::exp(-0.01 * as<f64>(k)) * keel::cos(0.37 * as<f64>(k));
            ir32[k] = as<f32>(ir64[k]);
        }
        for (usize i = 0; i < kN; ++i) {
            x64[i] = keel::sin(0.09 * as<f64>(i)) + 0.4 * keel::cos(0.63 * as<f64>(i));
            x32[i] = as<f32>(x64[i]);
        }
        CHECK(sig::fir_filter(ir64.as_ref(), x64.as_ref(), ref64.as_mut_ref()).is_ok());
        CHECK(sig::fir_filter(ir32.as_ref(), x32.as_ref(), ref32.as_mut_ref()).is_ok());

        auto fc64 = sig::FftConvolver<f64>::create(ir64.as_ref(), 64, &ca.alloc);
        auto fc32 = sig::FftConvolver<f32>::create(ir32.as_ref(), 64, &ca.alloc);
        CHECK(fc64.is_ok() && fc32.is_ok());
        CHECK(fc64.value().block_size() == 64 && fc64.value().num_partitions() == 7);

        ca.reset_counts();
        usize pos = 0;
        const usize chunks[6] = {1, 7, 19, 64, 100, 257};
        usize ci = 0;
        while (pos < kN) {
            const usize cs = chunks[ci % 6];
            ++ci;
            const usize rem = (kN - pos < cs) ? (kN - pos) : cs;
            CHECK(fc64.value()
                      .process(x64.as_ref().slice(pos, rem), out64.as_mut_ref().slice(pos, rem))
                      .is_ok());
            CHECK(fc32.value()
                      .process(x32.as_ref().slice(pos, rem), out32.as_mut_ref().slice(pos, rem))
                      .is_ok());
            pos += rem;
        }
        CHECK(ca.heap_ops() == 0);

        for (usize i = 0; i < kN; ++i) {
            CHECK_NEAR(out64[i], ref64[i], 1e-11);
            CHECK_NEAR(as<f64>(out32[i]), as<f64>(ref32[i]), 2e-4);
        }

        // In-place & reset() check
        fc64.value().reset();
        Array<f64> ip(200, 0.0);
        for (usize i = 0; i < 200; ++i) ip[i] = x64[i];
        CHECK(fc64.value().process(ip.as_ref(), ip.as_mut_ref()).is_ok());
        for (usize i = 0; i < 200; ++i) CHECK_NEAR(ip[i], ref64[i], 1e-11);
        CHECK(ca.heap_ops() == 0);
    }

    // 5. DelayLine, FracDelayLine (Linear & CubicLagrange), MovingSum & MovingRms
    {
        auto dl = sig::DelayLine<f64>::create(32, 5, &ca.alloc);
        auto dlc = sig::DelayLine<c32>::create(16, 3, &ca.alloc);
        CHECK(dl.is_ok() && dlc.is_ok());

        const usize kN = 80;
        Array<f64> xin(kN, 0.0), yout(kN, 0.0);
        for (usize i = 0; i < kN; ++i) xin[i] = as<f64>(i + 1);

        ca.reset_counts();
        CHECK(dl.value().process(xin.as_ref(), yout.as_mut_ref()).is_ok());
        for (usize i = 0; i < kN; ++i) {
            const f64 exp_v = (i < 5) ? 0.0 : xin[i - 5];
            CHECK_NEAR(yout[i], exp_v, 1e-15);
        }
        CHECK_NEAR(dl.value().tap(0), xin[kN - 1], 1e-15);
        CHECK_NEAR(dl.value().tap(1), xin[kN - 2], 1e-15);

        // FracDelayLine: CubicLagrange reproduces a degree-3 polynomial P(n) -> P(n - d) exactly!
        const f64 d_frac = 4.37;
        auto fdl = sig::FracDelayLine<f64>::create(32, d_frac, sig::FracDelayInterp::CubicLagrange,
                                                   &ca.alloc);
        auto fdl32 = sig::FracDelayLine<f32>::create(
            32, as<f32>(d_frac), sig::FracDelayInterp::Linear, &ca.alloc);
        CHECK(fdl.is_ok() && fdl32.is_ok());

        ca.reset_counts();
        auto poly3 = [](f64 t) noexcept {
            return 0.001 * t * t * t - 0.03 * t * t + 0.5 * t + 1.25;
        };
        for (usize n = 0; n < 40; ++n) {
            const f64 x = poly3(as<f64>(n));
            const f64 y = fdl.value().process_sample(x);
            if (n >= 10) {
                CHECK_NEAR(y, poly3(as<f64>(n) - d_frac), 1e-12);
            }
        }
        Array<f32> lin_in(30, 0.0f), d_mod(30, 2.25f), lin_out(30, 0.0f);
        for (usize n = 0; n < 30; ++n) lin_in[n] = as<f32>(2.0 * as<f64>(n) + 3.0);
        CHECK(fdl32.value()
                  .process_modulated(lin_in.as_ref(), d_mod.as_ref(), lin_out.as_mut_ref())
                  .is_ok());
        for (usize n = 6; n < 30; ++n) {
            CHECK_NEAR(as<f64>(lin_out[n]), 2.0 * (as<f64>(n) - 2.25) + 3.0, 1e-5);
        }
        CHECK(ca.heap_ops() == 0);

        // MovingSum & MovingRms: exact sliding window + drift-free recovery after huge spike
        const usize kW = 29;
        auto ms = sig::MovingSum<f64>::create(kW, &ca.alloc);
        auto mrms = sig::MovingRms<f64>::create(kW, &ca.alloc);
        auto ms32 = sig::MovingSum<f32>::create(kW, &ca.alloc);
        auto mrms32 = sig::MovingRms<f32>::create(kW, &ca.alloc);
        CHECK(ms.is_ok() && mrms.is_ok() && ms32.is_ok() && mrms32.is_ok());

        ca.reset_counts();
        const usize kM = 300;
        Array<f64> xm(kM, 0.0), y_ms(kM, 0.0), y_rms(kM, 0.0);
        Array<f32> xm32(kM, 0.0f), y_ms32(kM, 0.0f), y_rms32(kM, 0.0f);
        for (usize i = 0; i < kM; ++i) {
            xm[i] = (i == 50) ? 1.0e8 : ((i >= 180) ? 0.0 : keel::sin(0.21 * as<f64>(i)));
            xm32[i] = as<f32>(xm[i]);
        }
        CHECK(ms.value().process(xm.as_ref(), y_ms.as_mut_ref()).is_ok());
        CHECK(mrms.value().process(xm.as_ref(), y_rms.as_mut_ref()).is_ok());
        CHECK(ms32.value().process(xm32.as_ref(), y_ms32.as_mut_ref()).is_ok());
        CHECK(mrms32.value().process(xm32.as_ref(), y_rms32.as_mut_ref()).is_ok());
        CHECK(ca.heap_ops() == 0);

        for (usize n = 0; n < kM; ++n) {
            f64 s = 0.0;
            f64 sq = 0.0;
            const usize start = (n + 1 >= kW) ? (n + 1 - kW) : 0;
            for (usize k = start; k <= n; ++k) {
                s += xm[k];
                sq += xm[k] * xm[k];
            }
            CHECK_NEAR(y_ms[n], s, 1e-7);
            CHECK_NEAR(y_rms[n], keel::sqrt(sq / as<f64>(kW)), 1e-7);
        }
        // After >= 2*W zeros following the 1e8 spike, shadow reset clears any FP cancellation residue!
        CHECK_NEAR(y_ms[kM - 1], 0.0, 0.0);
        CHECK_NEAR(y_rms[kM - 1], 0.0, 0.0);
        CHECK_NEAR(as<f64>(y_ms32[kM - 1]), 0.0, 0.0);
        CHECK_NEAR(as<f64>(y_rms32[kM - 1]), 0.0, 0.0);
    }

    // 6. Phasor, SinCosOscillator & Nonlinear Waveshapers (SIMD + scalar)
    {
        auto ph64 = sig::Phasor<f64>::create(1000.0, 48000.0, 0.25, &ca.alloc);
        auto ph32 = sig::Phasor<f32>::create(1000.0f, 48000.0f, 0.25f, &ca.alloc);
        CHECK(ph64.is_ok() && ph32.is_ok());

        const usize kP = 259;
        Array<f64> p_vec(kP, 0.0);
        Array<f32> p_vec32(kP, 0.0f);
        ca.reset_counts();
        ph64.value().process(p_vec.as_mut_ref());
        ph32.value().process(p_vec32.as_mut_ref());
        ph64.value().reset(0.25);
        for (usize i = 0; i < kP; ++i) {
            const f64 s = ph64.value().next();
            CHECK(p_vec[i] >= 0.0 && p_vec[i] < 1.0);
            CHECK_NEAR(p_vec[i], s, 1e-13);
            CHECK_NEAR(as<f64>(p_vec32[i]), s, 1e-5);
        }

        // SinCosOscillator: accuracy, chunk continuity, and 50k-sample unit-circle stability
        const f64 f_osc = 1234.5;
        const f64 fs_osc = 48000.0;
        const f64 phi0 = 0.37;
        auto osc_sc = sig::SinCosOscillator<f64>::create(f_osc, fs_osc, phi0, &ca.alloc);
        auto osc_cis = sig::SinCosOscillator<f64>::create(f_osc, fs_osc, phi0, &ca.alloc);
        auto osc32 = sig::SinCosOscillator<f32>::create(as<f32>(f_osc), as<f32>(fs_osc),
                                                        as<f32>(phi0), &ca.alloc);
        CHECK(osc_sc.is_ok() && osc_cis.is_ok() && osc32.is_ok());

        const usize kO = 333;
        Array<f64> s_out(kO, 0.0), c_out(kO, 0.0);
        Array<c64> cis_out(kO, c64{});
        Array<f32> s32_out(kO, 0.0f), c32_out(kO, 0.0f);
        CHECK(osc_sc.value().process_sincos(s_out.as_mut_ref(), c_out.as_mut_ref()).is_ok());
        osc_cis.value().process_cis(cis_out.as_mut_ref());
        CHECK(osc32.value().process_sincos(s32_out.as_mut_ref(), c32_out.as_mut_ref()).is_ok());

        for (usize i = 0; i < kO; ++i) {
            const f64 ang = phi0 + keel::kTau * f_osc * as<f64>(i) / fs_osc;
            CHECK_NEAR(s_out[i], keel::sin(ang), 1e-11);
            CHECK_NEAR(c_out[i], keel::cos(ang), 1e-11);
            CHECK_NEAR(cis_out[i].re, c_out[i], 1e-13);
            CHECK_NEAR(cis_out[i].im, s_out[i], 1e-13);
            CHECK_NEAR(as<f64>(s32_out[i]), s_out[i], 2e-5);
            CHECK_NEAR(as<f64>(c32_out[i]), c_out[i], 2e-5);
        }

        // Long-run 50,000-sample amplitude stability
        Array<f64> blk_s(1000, 0.0), blk_c(1000, 0.0);
        for (usize b = 0; b < 50; ++b) {
            CHECK(osc_sc.value().process_sincos(blk_s.as_mut_ref(), blk_c.as_mut_ref()).is_ok());
        }
        const f64 mag_sq = blk_s[999] * blk_s[999] + blk_c[999] * blk_c[999];
        CHECK_NEAR(mag_sq, 1.0, 1e-12);
        CHECK(ca.heap_ops() == 0);

        // Nonlinear waveshapers (f64 & f32, SIMD slice vs scalar + clamping/Inf/NaN)
        const usize kWs = 139;
        Array<f64> wx64(kWs, 0.0), whc64(kWs, 0.0), wsc64(kWs, 0.0), wth64(kWs, 0.0),
            wat64(kWs, 0.0), wcb64(kWs, 0.0);
        Array<f32> wx32(kWs, 0.0f), whc32(kWs, 0.0f), wsc32(kWs, 0.0f), wth32(kWs, 0.0f),
            wat32(kWs, 0.0f), wcb32(kWs, 0.0f);
        for (usize i = 0; i < kWs; ++i) {
            const f64 v = -6.0 + 12.0 * as<f64>(i) / as<f64>(kWs - 1);
            wx64[i] = v;
            wx32[i] = as<f32>(v);
        }

        CHECK(sig::waveshape_hard_clip(wx64.as_ref(), 0.8, whc64.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_soft_clip(wx64.as_ref(), wsc64.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_tanh(wx64.as_ref(), 1.7, wth64.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_atan(wx64.as_ref(), 2.3, wat64.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_cubic(wx64.as_ref(), wcb64.as_mut_ref()).is_ok());

        CHECK(sig::waveshape_hard_clip(wx32.as_ref(), 0.8f, whc32.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_soft_clip(wx32.as_ref(), wsc32.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_tanh(wx32.as_ref(), 1.7f, wth32.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_atan(wx32.as_ref(), 2.3f, wat32.as_mut_ref()).is_ok());
        CHECK(sig::waveshape_cubic(wx32.as_ref(), wcb32.as_mut_ref()).is_ok());

        for (usize i = 0; i < kWs; ++i) {
            CHECK_NEAR(whc64[i], sig::waveshape_hard_clip(wx64[i], 0.8), 1e-14);
            CHECK_NEAR(wsc64[i], sig::waveshape_soft_clip(wx64[i]), 1e-14);
            CHECK_NEAR(wth64[i], sig::waveshape_tanh(wx64[i], 1.7), 1e-13);
            CHECK_NEAR(wat64[i], sig::waveshape_atan(wx64[i], 2.3), 1e-13);
            CHECK_NEAR(wcb64[i], sig::waveshape_cubic(wx64[i]), 1e-14);

            CHECK_NEAR(as<f64>(whc32[i]), as<f64>(sig::waveshape_hard_clip(wx32[i], 0.8f)), 1e-6);
            CHECK_NEAR(as<f64>(wsc32[i]), as<f64>(sig::waveshape_soft_clip(wx32[i])), 1e-6);
            CHECK_NEAR(as<f64>(wth32[i]), as<f64>(sig::waveshape_tanh(wx32[i], 1.7f)), 1e-5);
            CHECK_NEAR(as<f64>(wat32[i]), as<f64>(sig::waveshape_atan(wx32[i], 2.3f)), 1e-5);
            CHECK_NEAR(as<f64>(wcb32[i]), as<f64>(sig::waveshape_cubic(wx32[i])), 1e-6);
        }

        CHECK_NEAR(sig::waveshape_cubic(5.0), 2.0 / 3.0, 1e-15);
        CHECK_NEAR(sig::waveshape_cubic(-5.0), -2.0 / 3.0, 1e-15);
        CHECK_NEAR(sig::waveshape_soft_clip(Limits<f64>::infinity()), 1.0, 1e-15);
        CHECK_NEAR(sig::waveshape_soft_clip(-Limits<f64>::infinity()), -1.0, 1e-15);
        CHECK(keel::is_nan(sig::waveshape_hard_clip(Limits<f64>::quiet_nan(), 1.0)));
        CHECK(keel::is_nan(sig::waveshape_cubic(Limits<f64>::quiet_nan())));
        CHECK(sig::waveshape_hard_clip(wx64.as_ref(), -1.0, whc64.as_mut_ref()).code ==
              ErrorCode::InvalidArgument);

        // High-order (32nd-order) batch sosfilt(SosResult) vs SosStream dynamic-range check:
        const f64 wn32 = 0.125;
        auto sos32 = *sig::butter_sos(32, ArrayRef<f64>(&wn32, 1), sig::FilterType::Lowpass);
        auto str32 = *sig::SosStream<f64>::create(sos32);
        Array<f64> hx(2048), hy_batch(2048), hy_str(2048);
        for (usize i = 0; i < 2048; ++i) {
            hx[i] = keel::sin(as<f64>(i) * 0.08) + 0.5 * keel::sin(as<f64>(i) * 1.4);
        }
        CHECK(sig::sosfilt(sos32, hx.as_ref(), hy_batch.as_mut_ref()).is_ok());
        CHECK(str32.process(hx.as_ref(), hy_str.as_mut_ref()).is_ok());
        for (usize i = 0; i < 2048; ++i) {
            CHECK_NEAR(hy_batch[i], hy_str[i], 1e-13);
        }
    }

    // envelope_peak, buffer_frames, scale_filter_sections, sfdr_full_time
    {
        Array<f64> sig_env(64, 0.0);
        for (usize i = 0; i < 64; ++i) {
            sig_env[i] = (1.0 + 0.3 * keel::sin(0.1 * as<f64>(i))) * keel::cos(0.9 * as<f64>(i));
        }
        Array<f64> env_u(64, 0.0), env_l(64, 0.0);
        CHECK(sig::envelope_peak(sig_env.as_ref(), 4u, env_u.as_mut_ref(), env_l.as_mut_ref()).is_ok());
        CHECK(env_u[16] > env_l[16]);

        const f64 bx[7] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
        auto bf = sig::buffer_frames(ArrayRef<f64>(bx, 7), 3, 1, false, 0u, {}, false);
        CHECK(bf.is_ok());
        CHECK(bf->frame_len == 3u && bf->num_frames == 4u);

        const f64 ctf_in[4] = {1.0, 2.0, 0.5, 1.5}; // 2x2 col-major
        const f64 sv_in[1] = {4.0};
        f64 ctf_out[4]{};
        CHECK(sig::scale_filter_sections(
                  MatRef<f64>(ArrayRef<f64>(ctf_in, 4), 2u, 2u),
                  ArrayRef<f64>(sv_in, 1),
                  MutMatRef<f64>(MutArrayRef<f64>(ctf_out, 4), 2u, 2u))
                  .is_ok());
        CHECK_NEAR(ctf_out[0], 2.0, 1e-12);

        auto sf_full = sig::sfdr_full_time(sig_env.as_ref(), 1000.0);
        CHECK(sf_full.is_ok());
        CHECK(keel::is_finite(sf_full->spur_freq));

        const usize sa4[4] = {2u, 3u, 4u, 2u};
        const usize sb4[4] = {1u, 2u, 5u, 2u};
        usize out4[4]{};
        bool is_empty = false;
        CHECK(sig::conv_nd_output_shape(sa4, sb4, sig::ConvShape::Full, out4, &is_empty).is_ok());
        CHECK(!is_empty && out4[0] == 2u && out4[1] == 4u && out4[2] == 8u && out4[3] == 3u);
        CHECK(sig::conv_nd_output_shape(sa4, sb4, sig::ConvShape::Valid, out4, &is_empty).is_ok());
        CHECK(is_empty);
    }
}

void test_stage4b_batch_and_dsp_objects() {
    // convmtx & bitrevorder & downsample_cols & upsample_cols
    {
        const f64 h[2] = {1.0, 2.0};
        f64 m[6]{};
        CHECK(sig::convmtx(ArrayRef<f64>(h, 2), 2u, true, MutMatRef<f64>(MutArrayRef<f64>(m, 6), 3u, 2u)).is_ok());
        CHECK_NEAR(m[0], 1.0, 1e-12);
        CHECK_NEAR(m[1], 2.0, 1e-12);
        CHECK_NEAR(m[4], 1.0, 1e-12);
        CHECK_NEAR(m[5], 2.0, 1e-12);

        const keel::u32 in_br[4] = {0u, 1u, 2u, 3u};
        keel::u32 out_br[4]{};
        CHECK(sig::bitrevorder_elems(ArrayRef<keel::u32>(in_br, 4), MutArrayRef<keel::u32>(out_br, 4)).is_ok());
        CHECK(out_br[0] == 0u && out_br[1] == 2u && out_br[2] == 1u && out_br[3] == 3u);

        const f64 mat_in[4] = {1.0, 2.0, 3.0, 4.0};
        f64 down_out[2]{};
        CHECK(sig::downsample_cols(MatRef<f64>(ArrayRef<f64>(mat_in, 4), 2u, 2u), 2u, 0u,
                                   MutMatRef<f64>(MutArrayRef<f64>(down_out, 2), 1u, 2u)).is_ok());
        CHECK_NEAR(down_out[0], 1.0, 1e-12);
        CHECK_NEAR(down_out[1], 3.0, 1e-12);

        f64 up_out[4]{};
        CHECK(sig::upsample_cols(MatRef<f64>(ArrayRef<f64>(down_out, 2), 1u, 2u), 2u, 1u,
                                 MutMatRef<f64>(MutArrayRef<f64>(up_out, 4), 2u, 2u)).is_ok());
        CHECK_NEAR(up_out[0], 0.0, 1e-12);
        CHECK_NEAR(up_out[1], 1.0, 1e-12);
        CHECK_NEAR(up_out[2], 0.0, 1e-12);
        CHECK_NEAR(up_out[3], 3.0, 1e-12);
    }

    // intfilt_band_spec, predicates, ctf2zp, quantizers, db, sig_utils, pulstran_eval
    {
        Array<f64> f2, m;
        CHECK(sig::intfilt_band_spec(2u, 2u, 0.5, f2, m).is_ok());
        CHECK(f2.size() == m.size() && f2.size() >= 4u);

        const f64 b_lp[3] = {1.0, 2.0, 1.0};
        const f64 a_one[1] = {1.0};
        CHECK(sig::is_linphase_coeffs(b_lp));
        auto stab = sig::is_stable_den(a_one);
        CHECK(stab.is_ok() && *stab);

        const f64 num[2] = {1.0, 1.0};
        const f64 den[2] = {1.0, -0.5};
        const f64 sv[2] = {2.0, 1.0};
        auto ctf = sig::ctf2zp(MatRef<f64>(ArrayRef<f64>(num, 2), 1u, 2u),
                               MatRef<f64>(ArrayRef<f64>(den, 2), 1u, 2u),
                               ArrayRef<f64>(sv, 2));
        CHECK(ctf.is_ok());
        CHECK_NEAR(ctf->k, 2.0, 1e-12);

        const f64 db_in[2] = {1.0, 10.0};
        f64 db_out[2]{};
        sig::mag2db(ArrayRef<f64>(db_in, 2), MutArrayRef<f64>(db_out, 2));
        CHECK_NEAR(db_out[0], 0.0, 1e-12);
        CHECK_NEAR(db_out[1], 20.0, 1e-12);

        const f64 u[2] = {-1.0, 1.0};
        f64 q_out[2]{}, d_out[2]{};
        sig::uencode_quantize(ArrayRef<f64>(u, 2), 1.0, 3, false, MutArrayRef<f64>(q_out, 2));
        CHECK_NEAR(q_out[0], 0.0, 1e-12);
        CHECK_NEAR(q_out[1], 7.0, 1e-12);
        sig::udecode_values(ArrayRef<f64>(q_out, 2), 3, 1.0, false, false, MutArrayRef<f64>(d_out, 2));
        CHECK_NEAR(d_out[0], -1.0, 1e-12);

        const f64 per[6] = {1.0, 2.0, 3.0, 1.0, 2.0, 3.0};
        CHECK(sig::seqperiod(ArrayRef<f64>(per, 6), 1e-9) == 3u);

        f64 zcr_r = 0.0, zcr_c = 0.0;
        const f64 zc[4] = {-1.0, 1.0, -1.0, 1.0};
        sig::zerocrossrate(ArrayRef<f64>(zc, 4), 0.0, &zcr_r, &zcr_c);
        CHECK_NEAR(zcr_c, 3.5, 1e-12);

        const f64 t[4] = {0.0, 1.0, 2.0, 3.0};
        const f64 d[2] = {0.0, 1.0};
        f64 ps_out[4]{};
        auto pulse_cb = [](ArrayRef<f64> sh, MutArrayRef<f64> out, void*) -> Error {
            for (usize i = 0u; i < sh.size(); ++i) {
                out[i] = sh[i] >= 0.0 ? 1.0 : 0.0;
            }
            return Error::ok();
        };
        CHECK(sig::pulstran_eval(ArrayRef<f64>(t, 4), ArrayRef<f64>(d, 2), pulse_cb, nullptr,
                                 MutArrayRef<f64>(ps_out, 4)).is_ok());
        CHECK_NEAR(ps_out[0], 1.0, 1e-12);
        CHECK_NEAR(ps_out[1], 2.0, 1e-12);
    }

    // IirFilterBank, FirInterpolatorBank, VarFracDelayBank
    {
        sig::IirFilterBank iir;
        const f64 num[2] = {0.5, 0.5};
        const f64 den[1] = {1.0};
        const f64 xin[4] = {1.0, 2.0, 3.0, 4.0};
        f64 yout[4]{};
        CHECK(iir.step_real(ArrayRef<f64>(num, 2), ArrayRef<f64>(den, 1),
                            MatRef<f64>(ArrayRef<f64>(xin, 4), 2u, 2u),
                            MutMatRef<f64>(MutArrayRef<f64>(yout, 4), 2u, 2u), nullptr).is_ok());
        CHECK_NEAR(yout[0], 0.5, 1e-12);
        CHECK_NEAR(yout[1], 1.5, 1e-12);

        sig::FirInterpolatorBank interp;
        interp.factor = 2;
        f64 iout[4]{};
        CHECK(interp.step_real(MatRef<f64>(ArrayRef<f64>(xin, 2), 2u, 1u),
                               MutMatRef<f64>(MutArrayRef<f64>(iout, 4), 4u, 1u), nullptr).is_ok());

        sig::VarFracDelayBank vfd;
        const f64 d_arr[1] = {1.0};
        f64 vout[2]{};
        CHECK(vfd.step_real(MatRef<f64>(ArrayRef<f64>(xin, 2), 2u, 1u), ArrayRef<f64>(d_arr, 1),
                            MutMatRef<f64>(MutArrayRef<f64>(vout, 2), 2u, 1u), nullptr).is_ok());
        CHECK_NEAR(vout[0], 0.0, 1e-12);
        CHECK_NEAR(vout[1], 1.0, 1e-12);
    }

    // grpdelay_fvec, filternorm_eval, freqs_auto_grid, tsa_pulse_times, bitrev_indices_1based
    {
        const f64 b[3] = {1.0, 1.0, 1.0};
        const f64 a[1] = {1.0};
        const f64 fv[2] = {0.0, 1.0};
        f64 gd[2]{};
        CHECK(sig::grpdelay_fvec(ArrayRef<f64>(b, 3), ArrayRef<f64>(a, 1), ArrayRef<f64>(fv, 2), 0.0,
                                 MutArrayRef<f64>(gd, 2)).is_ok());
        CHECK_NEAR(gd[0], 1.0, 1e-12);

        const c64 hfz[4] = {{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
        auto fn2 = sig::filternorm_eval(ArrayRef<c64>(hfz, 4), 2.0);
        CHECK(fn2.is_ok() && keel::abs(*fn2 - 1.0) < 1e-12);

        const f64 fb[1] = {1.0};
        const f64 fa[2] = {1.0, 100.0};
        auto fg = sig::freqs_auto_grid(ArrayRef<f64>(fb, 1), ArrayRef<f64>(fa, 2), 200);
        CHECK(fg.is_ok() && fg->size() == 200u);

        f64 idx4[4]{};
        CHECK(sig::bitrev_indices_1based(MutArrayRef<f64>(idx4, 4)).is_ok());
        CHECK_NEAR(idx4[1], 3.0, 1e-12);
        CHECK_NEAR(idx4[2], 2.0, 1e-12);
    }

    // analog_impulse_from_poles & analog_impulse_response (simple, repeated, complex poles)
    {
        // Simple real pole: 1 / (s + 2) -> h(t) = exp(-2t)
        const f64 b1[1] = {1.0};
        const f64 a1[2] = {1.0, 2.0};
        const f64 t[4] = {0.0, 0.5, 1.0, 2.0};
        f64 h1[4]{};
        CHECK(sig::analog_impulse_response(ArrayRef<f64>(b1, 1), ArrayRef<f64>(a1, 2),
                                           ArrayRef<f64>(t, 4), MutArrayRef<f64>(h1, 4)).is_ok());
        for (usize i = 0u; i < 4u; ++i) {
            CHECK_NEAR(h1[i], keel::exp(-2.0 * t[i]), 1e-12);
        }

        // Repeated pole: 1 / (s + 2)^3 -> h(t) = 0.5 * t^2 * exp(-2t)
        const c64 rk_rep[3] = {c64(0.0, 0.0), c64(0.0, 0.0), c64(1.0, 0.0)};
        const c64 pk_rep[3] = {c64(-2.0, 0.0), c64(-2.0, 0.0), c64(-2.0, 0.0)};
        f64 h_rep[4]{};
        CHECK(sig::analog_impulse_from_poles(ArrayRef<c64>(rk_rep, 3), ArrayRef<c64>(pk_rep, 3),
                                             ArrayRef<f64>(t, 4), true, {},
                                             MutArrayRef<f64>(h_rep, 4)).is_ok());
        for (usize i = 0u; i < 4u; ++i) {
            CHECK_NEAR(h_rep[i], 0.5 * t[i] * t[i] * keel::exp(-2.0 * t[i]), 1e-12);
        }

        // Improper TF (direct feedthrough omitted per reference behavior): (s) / (s + 1) = 1 - 1/(s+1) -> -exp(-t)
        const c64 bc[2] = {c64(1.0, 0.0), c64(0.0, 0.0)};
        const c64 ac[2] = {c64(1.0, 0.0), c64(1.0, 0.0)};
        c64 hc[4]{};
        CHECK(sig::analog_impulse_response(ArrayRef<c64>(bc, 2), ArrayRef<c64>(ac, 2),
                                           ArrayRef<f64>(t, 4), true,
                                           MutArrayRef<c64>(hc, 4)).is_ok());
        for (usize i = 0u; i < 4u; ++i) {
            CHECK_NEAR(hc[i].real(), -keel::exp(-t[i]), 1e-12);
            CHECK_NEAR(hc[i].imag(), 0.0, 1e-15);
        }

        // Complex-coefficient TF: 1 / (s + 1 - i) -> exp((-1 + i) * t)
        const c64 bcx[1] = {c64(1.0, 0.0)};
        const c64 acx[2] = {c64(1.0, 0.0), c64(1.0, -1.0)};
        c64 hcx[4]{};
        CHECK(sig::analog_impulse_response(ArrayRef<c64>(bcx, 1), ArrayRef<c64>(acx, 2),
                                           ArrayRef<f64>(t, 4), false,
                                           MutArrayRef<c64>(hcx, 4)).is_ok());
        for (usize i = 0u; i < 4u; ++i) {
            const c64 expected = keel::exp(c64(-1.0, 1.0) * t[i]);
            CHECK_NEAR(hcx[i].real(), expected.real(), 1e-12);
            CHECK_NEAR(hcx[i].imag(), expected.imag(), 1e-12);
        }

        // Mismatched residues/poles rejected
        CHECK(sig::analog_impulse_from_poles(ArrayRef<c64>(rk_rep, 2), ArrayRef<c64>(pk_rep, 3),
                                             ArrayRef<f64>(t, 4), true, {},
                                             MutArrayRef<f64>(h_rep, 4)).code == ErrorCode::InvalidArgument);
    }
}

} // namespace

int main() {
    test_windows();
    test_conv();
    test_iir_and_sos();
    test_goertzel_and_unwrap();
    test_dct_fwht_hilbert();
    test_smoothing_and_findpeaks();
    test_spectral_and_stft();
    test_iir_design();
    test_multirate();
    test_fir_design();
    test_filter_analysis_and_poly();
    test_conversions();
    test_conv_xcorr_transforms_multirate();
    test_modeling_and_subspace();
    test_spectral_metrics_and_vibration();
    test_waveforms_and_pulse_roi();
    test_hardening_regressions();
    test_phase1_simd_fir();
    test_phase1_simd_biquad_and_sos();
    test_phase1_direct_zpk_sos_and_bessel();
    test_phase1_rbj_biquad_eq();
    test_phase1_f32_c32_overloads();
    test_phase2_streaming_dsp();
    test_stage4b_batch_and_dsp_objects();

    if (g_failures == 0) {
        keel::println("ALL stem::signal TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d stem::signal test failure(s)", g_failures);
    return 1;
}
