#include "keel/signal.h"

#include "keel/array.h"
#include "keel/format.h"
#include "keel/math.h"
#include "keel/string.h"

namespace {

using namespace keel;
namespace sig = keel::signal;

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
    CHECK(sig::upfirdn_length(4, 3, 1, 1) == 6);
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
    c64 cy[4]{};
    CHECK(sig::czt(cx, 4, keel::polar(1.0, -keel::kTau / 4.0), c64(1.0, 0.0), cy).is_ok());
    CHECK_NEAR(cy[0].real(), 10.0, 1e-11);
    CHECK_NEAR(cy[1].real(), -2.0, 1e-11);
    CHECK_NEAR(cy[1].imag(), 2.0, 1e-11);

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
        CHECK(sig::besselap(26).error().code == ErrorCode::InvalidArgument);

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

    if (g_failures == 0) {
        keel::println("ALL keel::signal TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d keel::signal test failure(s)", g_failures);
    return 1;
}
