# stem::signal

Zero-STL C++20 digital signal processing kernels built on [`keel`](https://github.com/keelcpp/keel).

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **Window functions**: `rectwin`, `hann`, `hamming`, `blackman`, `bartlett`, `triang`, `kaiser`, `tukeywin`, `flattopwin`, `gausswin`, `chebwin`, `parzenwin`, `nuttallwin`, `taylorwin`, `blackmanharris`, `bohmanwin`, `barthannwin`, and Slepian tapers (`dpss`).
- **Linear convolution**: 1D (`conv_1d`) and 2D column-major (`conv_2d`).
- **IIR & SOS filtering**: Direct-Form-II-transposed real & complex IIR (`filter_df2t`, `filter_df2t_c64`), biquad kernels (`biquad_df2t`, `biquad_df2t_state`, `biquad_zi`), second-order-sections cascade (`sosfilt`), and zero-phase forward-backward SOS filtering (`sosfiltfilt`).
- **Transforms & envelopes**: single-bin Goertzel DFT (`goertzel_bin`), phase unwrapping (`unwrap_phase`), orthonormal DCT/IDCT Types 1–4 (`dct`, `idct`, FFT-accelerated for Types 2/3), Fast Walsh-Hadamard Transform (`fwht`, `ifwht` in sequency/Hadamard/dyadic orderings), analytic Hilbert signal (`hilbert`), and analytic/FIR/RMS envelopes (`envelope_analytic`, `envelope_fir`, `envelope_rms`).
- **Smoothing, gap-filling & peaks**: sliding median (`medfilt1`), forward-backward Burg AR NaN interpolation (`fillgaps`), Savitzky-Golay projection/differentiation matrices & filtering (`sgolay`, `sgolayfilt`), and topographic peak detection (`findpeaks`).
- **Spectral & time-frequency estimation**: `periodogram`, Welch PSD (`pwelch`), cross-spectral estimators (`cpsd`, `mscohere`, `tfestimate`), parametric AR PSDs (`pyulear`, `pburg`), `spectrogram`, `stft`, `istft`, and `iscola`.
- **Analog prototypes, transforms & IIR filter design**: `buttap`, `cheb1ap`, `cheb2ap`, `besselap`, `ellipap`, frequency transforms (`lp2lp`, `lp2hp`, `lp2bp`, `lp2bs`), `bilinear`, `impinvar`, `freqs`, IIR designs (`butter`, `cheby1`, `cheby2`, `ellip`, `besself`), and order estimators (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `firpmord`, `kaiserord`).
- **Multirate & overlap-add filtering**: polyphase rational resampling (`upfirdn`) and FFT overlap-add FIR filtering (`fftfilt`).

## Design

- Strict zero-STL public headers and implementation files (`keel_enforce_guidelines` + `CheckHeaderPurity`).
- Compiles cleanly under `-fno-exceptions -fno-rtti`.
- All public symbols live in `namespace stem::signal` under `<stem/signal.h>`.

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`-fno-exceptions -fno-rtti` build:

```bash
cmake -S . -B build-noeh -DCMAKE_BUILD_TYPE=Release -DSTEM_SIGNAL_NO_EXCEPTIONS_RTTI=ON
cmake --build build-noeh -j
ctest --test-dir build-noeh --output-on-failure
```
