#include "stem/signal.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/math.h"

using namespace keel;

namespace stem::signal {

namespace {

constexpr f64 kLowPct = 0.10;
constexpr f64 kHighPct = 0.90;
constexpr f64 kMidPct = 0.50;
constexpr i32 kHistBins = 100;

inline f64 crossing_idx(ArrayRef<f64> x, usize i, f64 level) noexcept {
    const f64 a = x[i];
    const f64 b = x[i + 1];
    if (a == b) return as<f64>(i);
    return as<f64>(i) + (level - a) / (b - a);
}

inline f64 idx_to_time(f64 idx, f64 fs) noexcept {
    return (fs > 0.0) ? (idx / fs) : idx;
}

struct Transition {
    i32 sign = 0;
    f64 start_idx = 0.0;
    f64 end_idx = 0.0;
};

Array<Transition> find_transitions(ArrayRef<f64> x, f64 low, f64 high, Allocator* alloc) {
    Array<Transition> out(alloc);
    const usize n = x.size();
    if (n < 2 || !(high > low)) return out;

    const f64 range = high - low;
    const f64 trail = low + kLowPct * range;
    const f64 lead = low + kHighPct * range;

    enum class State : u8 { Below = 0, Mid, Above };
    auto classify = [trail, lead](f64 v) noexcept -> State {
        if (v <= trail) return State::Below;
        if (v >= lead) return State::Above;
        return State::Mid;
    };

    State cur = classify(x[0]);
    f64 pending_start = 0.0;
    bool in_rise = false;
    bool in_fall = false;

    for (usize i = 1; i < n; ++i) {
        const State s = classify(x[i]);
        if (s == State::Below) {
            in_rise = false;
            if (in_fall) {
                out.push_back(Transition{-1, pending_start, crossing_idx(x, i - 1, trail)});
                in_fall = false;
            }
        } else if (s == State::Above) {
            in_fall = false;
            if (in_rise) {
                out.push_back(Transition{+1, pending_start, crossing_idx(x, i - 1, lead)});
                in_rise = false;
            }
        }

        if (cur == State::Below && s != State::Below && !in_rise) {
            in_rise = true;
            pending_start = crossing_idx(x, i - 1, trail);
            if (s == State::Above) {
                out.push_back(Transition{+1, pending_start, crossing_idx(x, i - 1, lead)});
                in_rise = false;
            }
        }
        if (cur == State::Above && s != State::Above && !in_fall) {
            in_fall = true;
            pending_start = crossing_idx(x, i - 1, lead);
            if (s == State::Below) {
                out.push_back(Transition{-1, pending_start, crossing_idx(x, i - 1, trail)});
                in_fall = false;
            }
        }
        cur = s;
    }
    return out;
}

struct DirectedCross {
    f64 idx = 0.0;
    i32 dir = 0;
};

Array<DirectedCross> mid_crosses_directed(ArrayRef<f64> x, f64 mid, Allocator* alloc) {
    Array<DirectedCross> out(alloc);
    for (usize i = 0; i + 1 < x.size(); ++i) {
        const f64 a = x[i];
        const f64 b = x[i + 1];
        if (a < mid && b >= mid) {
            out.push_back(DirectedCross{crossing_idx(x, i, mid), +1});
        } else if (a > mid && b <= mid) {
            out.push_back(DirectedCross{crossing_idx(x, i, mid), -1});
        }
    }
    return out;
}

StateLevels compute_statelevels(ArrayRef<f64> x) noexcept {
    const usize n = x.size();
    if (n == 0) {
        return {0.0, 0.0};
    }
    bool have_finite = false;
    f64 xmin = 0.0;
    f64 xmax = 0.0;
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_finite(x[i])) continue;
        if (!have_finite) {
            xmin = x[i];
            xmax = x[i];
            have_finite = true;
        } else {
            if (x[i] < xmin) xmin = x[i];
            if (x[i] > xmax) xmax = x[i];
        }
    }
    if (!have_finite || !(xmax > xmin)) {
        return {xmin, xmax};
    }

    i32 hist[kHistBins]{};
    const f64 dy = (xmax - xmin) / as<f64>(kHistBins);
    f64 binlevels[kHistBins]{};
    for (i32 b = 0; b < kHistBins; ++b) {
        binlevels[b] = xmin + (as<f64>(b) + 0.5) * dy;
    }
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_finite(x[i])) continue;
        const i32 raw = (dy == 0.0) ? 0 : (as<i32>(keel::ceil((x[i] - xmin) / dy)) - 1);
        const i32 b = keel::clamp<i32>(raw, 0, kHistBins - 1);
        hist[b] += 1;
    }

    i32 i_first = -1;
    i32 i_last = -1;
    for (i32 b = 0; b < kHistBins; ++b) {
        if (hist[b] > 0) {
            if (i_first < 0) i_first = b;
            i_last = b;
        }
    }
    if (i_first < 0) return {xmin, xmax};
    const i32 l_end = i_first + (i_last - i_first) / 2 + 1;
    i32 low_bin = i_first;
    i32 high_bin = (l_end <= i_last) ? l_end : i_last;
    i32 low_max = -1;
    i32 high_max = -1;
    for (i32 b = i_first; b < l_end; ++b) {
        if (hist[b] > low_max) {
            low_max = hist[b];
            low_bin = b;
        }
    }
    for (i32 b = l_end; b <= i_last; ++b) {
        if (hist[b] > high_max) {
            high_max = hist[b];
            high_bin = b;
        }
    }
    return {binlevels[low_bin], binlevels[high_bin]};
}

Error build_pulse_time(usize nx, ArrayRef<f64> t_in, f64 fs, Array<f64>& t_out) {
    if (!keel::is_finite(fs) || fs < 0.0) return ErrorCode::InvalidArgument;
    if (!t_in.empty()) {
        if (t_in.size() != nx) return ErrorCode::InvalidArgument;
        for (usize i = 0; i < nx; ++i) {
            if (!keel::is_finite(t_in[i])) return ErrorCode::InvalidArgument;
            if (i > 0 && !(t_in[i] > t_in[i - 1u])) return ErrorCode::InvalidArgument;
            t_out[i] = t_in[i];
        }
        return Error::ok();
    }
    if (fs > 0.0) {
        for (usize i = 0; i < nx; ++i) t_out[i] = as<f64>(i) / fs;
    } else {
        for (usize i = 0; i < nx; ++i) t_out[i] = as<f64>(i + 1u);
    }
    return Error::ok();
}

Result<StateLevels> resolve_pulse_levels(ArrayRef<f64> x, const PulseOptions& opts, Allocator* alloc) {
    if (x.empty()) return ErrorCode::InvalidArgument;
    if (!keel::is_finite(opts.tolerance) || !(opts.tolerance > 0.0) || !(opts.tolerance < 50.0)) {
        return ErrorCode::InvalidArgument;
    }
    if (opts.has_state_levels) {
        if (!keel::is_finite(opts.low) || !keel::is_finite(opts.high) || !(opts.low < opts.high)) {
            return ErrorCode::InvalidArgument;
        }
        return StateLevels{opts.low, opts.high};
    }
    KEEL_TRY_ASSIGN(const StateLevelsResult sr,
                    statelevels_ext(x, 100, StateLevelMethod::Mode, false, 0.0, 0.0, alloc));
    return sr.levels;
}

Array<Transition> find_state_transitions(ArrayRef<f64> x, f64 low, f64 high, f64 tol_pct,
                                         Allocator* alloc) {
    Array<Transition> out(alloc);
    const usize n = x.size();
    const f64 rng = high - low;
    if (n < 2u || !(rng > 0.0)) return out;

    const f64 tol = (tol_pct / 100.0) * rng;
    const f64 low_hi = low + tol;
    const f64 high_lo = high - tol;
    i32 state = 0;
    usize last_state_idx = 0u;
    for (usize i = 0; i < n; ++i) {
        const f64 v = x[i];
        if (v <= low_hi) {
            if (state == 1) out.push_back(Transition{-1, as<f64>(last_state_idx), as<f64>(i)});
            state = -1;
            last_state_idx = i;
        } else if (v >= high_lo) {
            if (state == -1) out.push_back(Transition{+1, as<f64>(last_state_idx), as<f64>(i)});
            state = 1;
            last_state_idx = i;
        }
    }
    return out;
}

f64 interp_t_at(ArrayRef<f64> x, ArrayRef<f64> t, usize i, f64 level) noexcept {
    const f64 a = x[i];
    const f64 b = x[i + 1u];
    if (a == b) return t[i];
    return t[i] + (t[i + 1u] - t[i]) * (level - a) / (b - a);
}

f64 cross_level_in_span(ArrayRef<f64> x, ArrayRef<f64> t, usize i0, usize i1, f64 level,
                        i32 dir) noexcept {
    for (usize k = i0; k < i1 && k + 1u < x.size(); ++k) {
        const f64 a = x[k];
        const f64 b = x[k + 1u];
        if (dir > 0) {
            if (a <= level && b >= level && (a < level || b > level)) return interp_t_at(x, t, k, level);
        } else {
            if (a >= level && b <= level && (a > level || b < level)) return interp_t_at(x, t, k, level);
        }
    }
    return t[i0];
}

} // namespace

Result<StateLevels> statelevels(ArrayRef<f64> x) noexcept {
    if (x.empty()) {
        return ErrorCode::InvalidArgument;
    }
    return compute_statelevels(x);
}

Result<Array<f64>> midcross(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    if (!keel::is_finite(fs)) return ErrorCode::InvalidArgument;
    const StateLevels lh = compute_statelevels(x);
    const f64 mid = lh.low + kMidPct * (lh.high - lh.low);
    Array<f64> out(alloc);
    for (usize i = 0; i + 1 < x.size(); ++i) {
        const f64 a = x[i];
        const f64 b = x[i + 1];
        if ((a < mid && b >= mid) || (a > mid && b <= mid) || (a == mid && b != mid && i == 0)) {
            out.push_back(idx_to_time(crossing_idx(x, i, mid), fs));
        }
    }
    return out;
}

Result<RiseFallResult> risetime_full(ArrayRef<f64> x, f64 fs, bool rising, Allocator* alloc) {
    if (!keel::is_finite(fs)) return ErrorCode::InvalidArgument;
    const StateLevels lh = compute_statelevels(x);
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<Transition> trs = find_transitions(x, lh.low, lh.high, scratch.allocator());

    const f64 div_f = (fs > 0.0) ? fs : 1.0;
    const f64 range = lh.high - lh.low;
    RiseFallResult out{
        Array<f64>(alloc),
        Array<f64>(alloc),
        Array<f64>(alloc),
        lh.low + kLowPct * range,
        lh.low + kHighPct * range,
    };

    for (usize i = 0; i < trs.size(); ++i) {
        const Transition& t = trs[i];
        if (rising && t.sign <= 0) continue;
        if (!rising && t.sign >= 0) continue;
        const f64 lower_cross = rising ? t.start_idx : t.end_idx;
        const f64 upper_cross = rising ? t.end_idx : t.start_idx;
        out.dur.push_back((t.end_idx - t.start_idx) / div_f);
        out.lt.push_back(idx_to_time(lower_cross, fs));
        out.ut.push_back(idx_to_time(upper_cross, fs));
    }
    return out;
}

Result<Array<f64>> slewrate(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    if (!keel::is_finite(fs)) return ErrorCode::InvalidArgument;
    const StateLevels lh = compute_statelevels(x);
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<Transition> trs = find_transitions(x, lh.low, lh.high, scratch.allocator());
    const f64 div_f = (fs > 0.0) ? fs : 1.0;
    const f64 range = (lh.high - lh.low) * (kHighPct - kLowPct);
    Array<f64> out(alloc);
    for (usize i = 0; i < trs.size(); ++i) {
        const f64 dur = (trs[i].end_idx - trs[i].start_idx) / div_f;
        out.push_back((dur > 0.0) ? (as<f64>(trs[i].sign) * range / dur) : 0.0);
    }
    return out;
}

Result<Array<f64>> overshoot(ArrayRef<f64> x, Allocator* alloc) {
    Array<f64> out(alloc);
    const StateLevels lh = compute_statelevels(x);
    const f64 range = lh.high - lh.low;
    if (range <= 0.0) return out;
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<Transition> trs = find_transitions(x, lh.low, lh.high, scratch.allocator());
    for (usize k = 0; k < trs.size(); ++k) {
        if (trs[k].sign <= 0) continue;
        const usize wbeg = as<usize>(keel::ceil(trs[k].end_idx));
        const usize wend =
            (k + 1 < trs.size()) ? as<usize>(keel::floor(trs[k + 1].start_idx)) : x.size();
        if (wbeg >= wend || wbeg >= x.size()) continue;
        f64 peak = x[wbeg];
        for (usize i = wbeg + 1; i < wend && i < x.size(); ++i) {
            if (x[i] > peak) peak = x[i];
        }
        out.push_back(100.0 * (peak - lh.high) / range);
    }
    return out;
}

Result<Array<f64>> undershoot(ArrayRef<f64> x, Allocator* alloc) {
    Array<f64> out(alloc);
    const StateLevels lh = compute_statelevels(x);
    const f64 range = lh.high - lh.low;
    if (range <= 0.0) return out;
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<Transition> trs = find_transitions(x, lh.low, lh.high, scratch.allocator());
    for (usize k = 0; k < trs.size(); ++k) {
        if (trs[k].sign >= 0) continue;
        const usize wbeg = as<usize>(keel::ceil(trs[k].end_idx));
        const usize wend =
            (k + 1 < trs.size()) ? as<usize>(keel::floor(trs[k + 1].start_idx)) : x.size();
        if (wbeg >= wend || wbeg >= x.size()) continue;
        f64 trough = x[wbeg];
        for (usize i = wbeg + 1; i < wend && i < x.size(); ++i) {
            if (x[i] < trough) trough = x[i];
        }
        out.push_back(100.0 * (lh.low - trough) / range);
    }
    return out;
}

Result<Array<f64>> settlingtime(ArrayRef<f64> x, f64 fs, f64 tol, Allocator* alloc) {
    if (!keel::is_finite(fs) || !keel::is_finite(tol) || !(tol > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> out(alloc);
    const StateLevels lh = compute_statelevels(x);
    const f64 range = lh.high - lh.low;
    if (range <= 0.0) return out;
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<Transition> trs = find_transitions(x, lh.low, lh.high, scratch.allocator());
    const f64 div_f = (fs > 0.0) ? fs : 1.0;
    for (usize k = 0; k < trs.size(); ++k) {
        const Transition& t = trs[k];
        const f64 dest = (t.sign > 0) ? lh.high : lh.low;
        const f64 band = tol * range;
        const usize wend =
            (k + 1 < trs.size()) ? as<usize>(keel::floor(trs[k + 1].start_idx)) : x.size();
        usize last_out = as<usize>(keel::floor(t.start_idx));
        for (usize i = last_out; i + 1 < wend && i < x.size(); ++i) {
            if (keel::abs(x[i] - dest) > band) last_out = i;
        }
        const f64 settled = as<f64>(last_out) - t.start_idx;
        out.push_back(keel::max(0.0, settled) / div_f);
    }
    return out;
}

Result<Array<f64>> pulsewidth(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    if (!keel::is_finite(fs)) return ErrorCode::InvalidArgument;
    const StateLevels lh = compute_statelevels(x);
    const f64 mid = lh.low + kMidPct * (lh.high - lh.low);
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<DirectedCross> crs = mid_crosses_directed(x, mid, scratch.allocator());
    const f64 div_f = (fs > 0.0) ? fs : 1.0;
    Array<f64> out(alloc);
    for (usize i = 0; i + 1 < crs.size(); ++i) {
        if (crs[i].dir == +1 && crs[i + 1].dir == -1) {
            out.push_back((crs[i + 1].idx - crs[i].idx) / div_f);
        }
    }
    return out;
}

Result<Array<f64>> pulseperiod(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    if (!keel::is_finite(fs)) return ErrorCode::InvalidArgument;
    const StateLevels lh = compute_statelevels(x);
    const f64 mid = lh.low + kMidPct * (lh.high - lh.low);
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<DirectedCross> crs = mid_crosses_directed(x, mid, scratch.allocator());
    const f64 div_f = (fs > 0.0) ? fs : 1.0;
    Array<f64> rising(scratch.allocator());
    for (usize i = 0; i < crs.size(); ++i) {
        if (crs[i].dir == +1) rising.push_back(crs[i].idx);
    }
    Array<f64> out(alloc);
    for (usize i = 0; i + 1 < rising.size(); ++i) {
        out.push_back((rising[i + 1] - rising[i]) / div_f);
    }
    return out;
}

Result<Array<f64>> pulsesep(ArrayRef<f64> x, f64 fs, Allocator* alloc) {
    if (!keel::is_finite(fs)) return ErrorCode::InvalidArgument;
    const StateLevels lh = compute_statelevels(x);
    const f64 mid = lh.low + kMidPct * (lh.high - lh.low);
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<DirectedCross> crs = mid_crosses_directed(x, mid, scratch.allocator());
    const f64 div_f = (fs > 0.0) ? fs : 1.0;
    Array<f64> out(alloc);
    for (usize i = 0; i + 1 < crs.size(); ++i) {
        if (crs[i].dir == -1 && crs[i + 1].dir == +1) {
            out.push_back((crs[i + 1].idx - crs[i].idx) / div_f);
        }
    }
    return out;
}

Result<Array<f64>> dutycycle(ArrayRef<f64> x, Allocator* alloc) {
    const StateLevels lh = compute_statelevels(x);
    const f64 mid = lh.low + kMidPct * (lh.high - lh.low);
    ArenaTemp scratch = keel::get_scratch(alloc);
    const Array<DirectedCross> crs = mid_crosses_directed(x, mid, scratch.allocator());
    Array<f64> out(alloc);
    for (usize i = 0; i + 2 < crs.size(); ++i) {
        if (crs[i].dir == +1 && crs[i + 1].dir == -1 && crs[i + 2].dir == +1) {
            const f64 width = crs[i + 1].idx - crs[i].idx;
            const f64 period = crs[i + 2].idx - crs[i].idx;
            if (period > 0.0) out.push_back(width / period);
        }
    }
    return out;
}

Result<StateLevelsResult> statelevels_ext(ArrayRef<f64> x, i32 nbins, StateLevelMethod method,
                                          bool has_bounds, f64 bound_lo, f64 bound_hi,
                                          Allocator* alloc) {
    if (x.empty() || nbins < 1) return ErrorCode::InvalidArgument;
    f64 lo = bound_lo;
    f64 hi = bound_hi;
    if (has_bounds) {
        if (!keel::is_finite(lo) || !keel::is_finite(hi) || !(lo < hi)) return ErrorCode::InvalidArgument;
    } else {
        bool have = false;
        for (usize i = 0; i < x.size(); ++i) {
            if (!keel::is_finite(x[i])) continue;
            if (!have) { lo = x[i]; hi = x[i]; have = true; }
            else { lo = keel::min(lo, x[i]); hi = keel::max(hi, x[i]); }
        }
        if (!have) return ErrorCode::InvalidArgument;
    }

    const usize nb = as<usize>(nbins);
    Array<f64> hist(nb, 0.0, alloc);
    Array<f64> binlevels(nb, 0.0, alloc);
    const f64 dy = (hi - lo) / as<f64>(nbins);
    for (usize b = 0; b < nb; ++b) {
        binlevels[b] = lo + (as<f64>(b) + 0.5) * dy;
    }
    for (usize i = 0; i < x.size(); ++i) {
        const f64 v = x[i];
        if (!keel::is_finite(v) || v < lo || v > hi) continue;
        const i32 raw = (dy == 0.0) ? 0 : (as<i32>(keel::ceil((v - lo) / dy)) - 1);
        const usize idx = as<usize>(keel::clamp<i32>(raw, 0, nbins - 1));
        hist[idx] += 1.0;
    }

    if (!(hi > lo)) {
        return StateLevelsResult{{lo, hi}, keel::move(hist), keel::move(binlevels)};
    }
    i64 i_first = -1;
    i64 i_last = -1;
    for (usize b = 0; b < nb; ++b) {
        if (hist[b] > 0.0) {
            if (i_first < 0) i_first = as<i64>(b);
            i_last = as<i64>(b);
        }
    }
    if (i_first < 0) {
        return StateLevelsResult{{lo, hi}, keel::move(hist), keel::move(binlevels)};
    }
    const usize uf = as<usize>(i_first);
    const usize ul = as<usize>(i_last);
    const usize l_end = uf + (ul - uf) / 2u + 1u;
    const usize h_beg = (l_end <= ul) ? l_end : ul;
    const usize h_end = ul + 1u;

    auto sub_level = [&](usize beg, usize end) noexcept -> f64 {
        if (method == StateLevelMethod::Mean) {
            f64 wsum = 0.0, csum = 0.0;
            for (usize b = beg; b < end; ++b) {
                wsum += hist[b] * binlevels[b];
                csum += hist[b];
            }
            return (csum > 0.0) ? (wsum / csum) : binlevels[beg];
        }
        usize best = beg;
        f64 bval = -1.0;
        for (usize b = beg; b < end; ++b) {
            if (hist[b] > bval) { bval = hist[b]; best = b; }
        }
        return binlevels[best];
    };

    const StateLevels lv{sub_level(uf, l_end), sub_level(h_beg, h_end)};
    return StateLevelsResult{lv, keel::move(hist), keel::move(binlevels)};
}

Result<MidCrossResult> midcross_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, const PulseOptions& opts,
                                    Allocator* alloc) {
    KEEL_TRY_ASSIGN(const StateLevels lh, resolve_pulse_levels(x, opts, alloc));
    if (!keel::is_finite(opts.mid_pct) || !(opts.mid_pct > opts.tolerance) ||
        !(opts.mid_pct < 100.0 - opts.tolerance)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(x.size(), 0.0, scratch.allocator());
    KEEL_TRY(build_pulse_time(x.size(), t, fs, tv));
    const Array<Transition> trs =
        find_state_transitions(x, lh.low, lh.high, opts.tolerance, scratch.allocator());
    const f64 midlev = lh.low + (opts.mid_pct / 100.0) * (lh.high - lh.low);
    Array<f64> crossings(alloc);
    for (usize k = 0; k < trs.size(); ++k) {
        const usize i0 = as<usize>(trs[k].start_idx);
        const usize i1 = as<usize>(trs[k].end_idx);
        crossings.push_back(cross_level_in_span(x, tv.as_ref(), i0, i1, midlev, trs[k].sign));
    }
    return MidCrossResult{keel::move(crossings), midlev};
}

Result<RiseFallResult> risetime_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, bool rising,
                                    const PulseOptions& opts, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const StateLevels lh, resolve_pulse_levels(x, opts, alloc));
    if (!keel::is_finite(opts.pct_low) || !keel::is_finite(opts.pct_high) ||
        !(opts.pct_low > opts.tolerance) || !(opts.pct_low < opts.pct_high) ||
        !(opts.pct_high < 100.0 - opts.tolerance)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(x.size(), 0.0, scratch.allocator());
    KEEL_TRY(build_pulse_time(x.size(), t, fs, tv));
    const Array<Transition> trs =
        find_state_transitions(x, lh.low, lh.high, opts.tolerance, scratch.allocator());
    const f64 rng = lh.high - lh.low;
    const f64 ll = lh.low + (opts.pct_low / 100.0) * rng;
    const f64 ul = lh.low + (opts.pct_high / 100.0) * rng;
    RiseFallResult out{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc), ll, ul};
    for (usize k = 0; k < trs.size(); ++k) {
        if (rising && trs[k].sign <= 0) continue;
        if (!rising && trs[k].sign >= 0) continue;
        const usize i0 = as<usize>(trs[k].start_idx);
        const usize i1 = as<usize>(trs[k].end_idx);
        const f64 lt = cross_level_in_span(x, tv.as_ref(), i0, i1, ll, trs[k].sign);
        const f64 ut = cross_level_in_span(x, tv.as_ref(), i0, i1, ul, trs[k].sign);
        out.dur.push_back(rising ? (ut - lt) : (lt - ut));
        out.lt.push_back(lt);
        out.ut.push_back(ut);
    }
    return out;
}

Result<RiseFallResult> slewrate_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, const PulseOptions& opts,
                                    Allocator* alloc) {
    KEEL_TRY_ASSIGN(const StateLevels lh, resolve_pulse_levels(x, opts, alloc));
    if (!keel::is_finite(opts.pct_low) || !keel::is_finite(opts.pct_high) ||
        !(opts.pct_low > opts.tolerance) || !(opts.pct_low < opts.pct_high) ||
        !(opts.pct_high < 100.0 - opts.tolerance)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(x.size(), 0.0, scratch.allocator());
    KEEL_TRY(build_pulse_time(x.size(), t, fs, tv));
    const Array<Transition> trs =
        find_state_transitions(x, lh.low, lh.high, opts.tolerance, scratch.allocator());
    const f64 rng = lh.high - lh.low;
    const f64 ll = lh.low + (opts.pct_low / 100.0) * rng;
    const f64 ul = lh.low + (opts.pct_high / 100.0) * rng;
    RiseFallResult out{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc), ll, ul};
    for (usize k = 0; k < trs.size(); ++k) {
        const i32 dir = trs[k].sign;
        const usize i0 = as<usize>(trs[k].start_idx);
        const usize i1 = as<usize>(trs[k].end_idx);
        const f64 lt = cross_level_in_span(x, tv.as_ref(), i0, i1, ll, dir);
        const f64 ut = cross_level_in_span(x, tv.as_ref(), i0, i1, ul, dir);
        const f64 dur = (dir > 0) ? (ut - lt) : (lt - ut);
        out.dur.push_back((dur > 0.0) ? (as<f64>(dir) * (ul - ll) / dur) : 0.0);
        out.lt.push_back(lt);
        out.ut.push_back(ut);
    }
    return out;
}

namespace {
Result<ShootResult> shoot_ext_impl(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, bool is_over,
                                   const PulseOptions& opts, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const StateLevels lh, resolve_pulse_levels(x, opts, alloc));
    if (!keel::is_finite(opts.pct_low) || !keel::is_finite(opts.pct_high) ||
        !(opts.pct_low > opts.tolerance) || !(opts.pct_low < opts.pct_high) ||
        !(opts.pct_high < 100.0 - opts.tolerance) ||
        !keel::is_finite(opts.seek_factor) || !(opts.seek_factor > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(x.size(), 0.0, scratch.allocator());
    KEEL_TRY(build_pulse_time(x.size(), t, fs, tv));
    const Array<Transition> trs =
        find_state_transitions(x, lh.low, lh.high, opts.tolerance, scratch.allocator());
    const f64 rng = lh.high - lh.low;
    const f64 ll = lh.low + (opts.pct_low / 100.0) * rng;
    const f64 ul = lh.low + (opts.pct_high / 100.0) * rng;
    ShootResult out{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc)};
    const usize nx = x.size();
    for (usize k = 0; k < trs.size(); ++k) {
        const i32 dir = trs[k].sign;
        const usize i0 = as<usize>(trs[k].start_idx);
        const usize i1 = as<usize>(trs[k].end_idx);
        const f64 lt = cross_level_in_span(x, tv.as_ref(), i0, i1, ll, dir);
        const f64 ut = cross_level_in_span(x, tv.as_ref(), i0, i1, ul, dir);
        const f64 dur = keel::abs(ut - lt);
        usize w_beg = i1;
        usize w_end = nx;
        f64 ref_lvl = lh.high;
        if (opts.region == PulseRegion::Postshoot) {
            const f64 t_next = (k + 1u < trs.size()) ? tv[as<usize>(trs[k + 1u].start_idx)] : tv[nx - 1u];
            const f64 t_lim = keel::min(tv[i1] + opts.seek_factor * dur, t_next);
            w_beg = i1;
            usize j = i1;
            while (j < nx && tv[j] <= t_lim) ++j;
            w_end = j;
            ref_lvl = (dir > 0) ? lh.high : lh.low;
        } else {
            const f64 t_prev = (k > 0u) ? tv[as<usize>(trs[k - 1u].end_idx)] : tv[0];
            const f64 t_lim = keel::max(tv[i0] - opts.seek_factor * dur, t_prev);
            usize j = i0;
            while (j > 0u && tv[j - 1u] >= t_lim) --j;
            w_beg = j;
            w_end = i0 + 1u;
            ref_lvl = (dir > 0) ? lh.low : lh.high;
        }
        if (w_beg >= w_end) continue;
        usize best = w_beg;
        for (usize j = w_beg + 1u; j < w_end; ++j) {
            if (is_over ? (x[j] > x[best]) : (x[j] < x[best])) best = j;
        }
        const f64 pct = is_over ? (100.0 * (x[best] - ref_lvl) / rng)
                                : (100.0 * (ref_lvl - x[best]) / rng);
        out.pct.push_back(pct);
        out.lev.push_back(x[best]);
        out.inst.push_back(tv[best]);
    }
    return out;
}
} // namespace

Result<ShootResult> overshoot_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, const PulseOptions& opts,
                                  Allocator* alloc) {
    return shoot_ext_impl(x, t, fs, true, opts, alloc);
}

Result<ShootResult> undershoot_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, const PulseOptions& opts,
                                   Allocator* alloc) {
    return shoot_ext_impl(x, t, fs, false, opts, alloc);
}

Result<SettlingResult> settlingtime_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs, f64 d,
                                        const PulseOptions& opts, Allocator* alloc) {
    if (!keel::is_finite(d) || !(d > 0.0)) return ErrorCode::InvalidArgument;
    KEEL_TRY_ASSIGN(const StateLevels lh, resolve_pulse_levels(x, opts, alloc));
    if (!keel::is_finite(opts.mid_pct) || !(opts.mid_pct > opts.tolerance) ||
        !(opts.mid_pct < 100.0 - opts.tolerance)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(x.size(), 0.0, scratch.allocator());
    KEEL_TRY(build_pulse_time(x.size(), t, fs, tv));
    const Array<Transition> trs =
        find_state_transitions(x, lh.low, lh.high, opts.tolerance, scratch.allocator());
    const f64 rng = lh.high - lh.low;
    const f64 tol_abs = (opts.tolerance / 100.0) * rng;
    const f64 midlev = lh.low + (opts.mid_pct / 100.0) * rng;
    SettlingResult out{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc)};
    const usize nx = x.size();
    for (usize k = 0; k < trs.size(); ++k) {
        const i32 dir = trs[k].sign;
        const usize i0 = as<usize>(trs[k].start_idx);
        const usize i1 = as<usize>(trs[k].end_idx);
        const f64 t_mid = cross_level_in_span(x, tv.as_ref(), i0, i1, midlev, dir);
        const f64 dest = (dir > 0) ? lh.high : lh.low;
        const f64 lo_b = dest - tol_abs;
        const f64 hi_b = dest + tol_abs;
        usize start_idx = 0u;
        while (start_idx < nx && !(tv[start_idx] > t_mid)) ++start_idx;
        const usize end_idx =
            (k + 1u < trs.size()) ? as<usize>(trs[k + 1u].start_idx) : (nx - 1u);

        bool found = false;
        f64 res_s = kNaN, res_lev = kNaN, res_inst = kNaN;
        usize idx = start_idx;
        while (idx <= end_idx) {
            if (x[idx] >= lo_b && x[idx] <= hi_b) {
                const usize run_beg = idx;
                while (idx < end_idx && x[idx + 1u] >= lo_b && x[idx + 1u] <= hi_b) ++idx;
                const usize run_end = idx;
                f64 t_enter = tv[run_beg];
                f64 lev_enter = x[run_beg];
                if (run_beg > 0u && (x[run_beg - 1u] < lo_b || x[run_beg - 1u] > hi_b)) {
                    const f64 bnd = (x[run_beg - 1u] < lo_b) ? lo_b : hi_b;
                    t_enter = interp_t_at(x, tv.as_ref(), run_beg - 1u, bnd);
                    lev_enter = bnd;
                }
                f64 t_exit = tv[end_idx];
                if (run_end < end_idx) {
                    const f64 bnd_ex = (x[run_end + 1u] < lo_b) ? lo_b : hi_b;
                    t_exit = interp_t_at(x, tv.as_ref(), run_end, bnd_ex);
                }
                if ((t_exit - t_enter) >= d) {
                    res_s = t_enter - t_mid;
                    res_lev = lev_enter;
                    res_inst = t_enter;
                    found = true;
                    break;
                }
            }
            ++idx;
        }
        keel::unused(found);
        out.s.push_back(res_s);
        out.slev.push_back(res_lev);
        out.sinst.push_back(res_inst);
    }
    return out;
}

Result<PulseTimingResult> pulse_timing_ext(ArrayRef<f64> x, ArrayRef<f64> t, f64 fs,
                                           PulseTimingKind kind, const PulseOptions& opts,
                                           Allocator* alloc) {
    KEEL_TRY_ASSIGN(const StateLevels lh, resolve_pulse_levels(x, opts, alloc));
    if (!keel::is_finite(opts.mid_pct) || !(opts.mid_pct > opts.tolerance) ||
        !(opts.mid_pct < 100.0 - opts.tolerance)) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> tv(x.size(), 0.0, scratch.allocator());
    KEEL_TRY(build_pulse_time(x.size(), t, fs, tv));
    const Array<Transition> trs =
        find_state_transitions(x, lh.low, lh.high, opts.tolerance, scratch.allocator());
    const f64 midlev = lh.low + (opts.mid_pct / 100.0) * (lh.high - lh.low);
    const usize nc = trs.size();
    Array<f64> crs(nc, 0.0, scratch.allocator());
    Array<i32> dirs(nc, 0, scratch.allocator());
    for (usize k = 0; k < nc; ++k) {
        dirs[k] = trs[k].sign;
        crs[k] = cross_level_in_span(x, tv.as_ref(), as<usize>(trs[k].start_idx),
                                     as<usize>(trs[k].end_idx), midlev, dirs[k]);
    }

    PulseTimingResult out{Array<f64>(alloc), Array<f64>(alloc), Array<f64>(alloc),
                          Array<f64>(alloc), midlev};
    const i32 want_dir = (opts.polarity == PulsePolarity::Positive) ? +1 : -1;
    if (kind == PulseTimingKind::Width) {
        for (usize k = 0; k + 1u < nc; ++k) {
            if (dirs[k] == want_dir && dirs[k + 1u] == -want_dir) {
                out.val.push_back(crs[k + 1u] - crs[k]);
                out.initcross.push_back(crs[k]);
                out.finalcross.push_back(crs[k + 1u]);
            }
        }
    } else {
        for (usize k = 0; k + 2u < nc; ++k) {
            if (dirs[k] == want_dir && dirs[k + 1u] == -want_dir && dirs[k + 2u] == want_dir) {
                const f64 c0 = crs[k], c1 = crs[k + 1u], c2 = crs[k + 2u];
                const f64 v = (kind == PulseTimingKind::Period)
                    ? (c2 - c0)
                    : ((kind == PulseTimingKind::Sep) ? (c2 - c1) : ((c1 - c0) / (c2 - c0)));
                out.val.push_back(v);
                out.initcross.push_back(c0);
                out.finalcross.push_back(c1);
                out.nextcross.push_back(c2);
            }
        }
    }
    return out;
}

// ============================================================================
// Signal Regions of Interest (ROI) - 0-based inclusive [start, end]
// ============================================================================

Result<Array<SigRoi>> binmask2sigroi(ByteRef mask, Allocator* alloc) {
    Array<SigRoi> out(alloc);
    bool in_run = false;
    i64 cur_start = 0;
    for (usize i = 0; i < mask.size(); ++i) {
        const bool v = (mask[i] != 0);
        if (v && !in_run) {
            in_run = true;
            cur_start = as<i64>(i);
        } else if (!v && in_run) {
            in_run = false;
            out.push_back(SigRoi{cur_start, as<i64>(i - 1)});
        }
    }
    if (in_run) {
        out.push_back(SigRoi{cur_start, as<i64>(mask.size() - 1)});
    }
    return out;
}

Result<Array<u8>> sigroi2binmask(ArrayRef<SigRoi> rois, i64 len_user, Allocator* alloc) {
    if (len_user == 0) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < rois.size(); ++i) {
        if (rois[i].start < 0 || rois[i].start > rois[i].end) return ErrorCode::InvalidArgument;
    }
    i64 len = len_user;
    if (len < 0) {
        len = 0;
        for (usize i = 0; i < rois.size(); ++i) {
            if (rois[i].end >= 0 && rois[i].end + 1 > len) {
                len = rois[i].end + 1;
            }
        }
    }
    Array<u8> out_mask(as<usize>(len), u8{0}, alloc);
    if (len == 0) return out_mask;
    for (usize i = 0; i < rois.size(); ++i) {
        const i64 s = keel::max<i64>(0, rois[i].start);
        const i64 e = keel::min<i64>(len - 1, rois[i].end);
        for (i64 k = s; k <= e; ++k) out_mask[as<usize>(k)] = 1;
    }
    return out_mask;
}

Result<Array<SigRoi>> extendsigroi(ArrayRef<SigRoi> rois, i64 l_pre, i64 l_post, Allocator* alloc) {
    if (l_pre < 0 || l_post < 0) return ErrorCode::InvalidArgument;
    Array<SigRoi> out(rois.size(), SigRoi{}, alloc);
    for (usize i = 0; i < rois.size(); ++i) {
        i64 s = rois[i].start - l_pre;
        const i64 e = rois[i].end + l_post;
        if (s < 0) s = 0;
        out[i] = SigRoi{s, e};
    }
    return out;
}

Result<Array<SigRoi>> shortensigroi(ArrayRef<SigRoi> rois, i64 l_pre, i64 l_post,
                                    Allocator* alloc) {
    if (l_pre < 0 || l_post < 0) return ErrorCode::InvalidArgument;
    Array<SigRoi> out(alloc);
    for (usize i = 0; i < rois.size(); ++i) {
        const i64 s = rois[i].start + l_pre;
        const i64 e = rois[i].end - l_post;
        if (s <= e) out.push_back(SigRoi{s, e});
    }
    return out;
}

Result<Array<SigRoi>> mergesigroi(ArrayRef<SigRoi> rois, i64 sep, Allocator* alloc) {
    if (sep < 0) return ErrorCode::InvalidArgument;
    Array<SigRoi> out(alloc);
    if (rois.empty()) return out;

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<SigRoi> sorted(rois, scratch.allocator());
    keel::sort(sorted, [](const SigRoi& a, const SigRoi& b) noexcept {
        if (a.start != b.start) return a.start < b.start;
        return a.end < b.end;
    });

    for (usize k = 0; k < sorted.size(); ++k) {
        const i64 s = sorted[k].start;
        const i64 e = sorted[k].end;
        if (!out.empty()) {
            const i64 prev_end = out[out.size() - 1].end;
            if (s <= prev_end || (s - prev_end - 1) <= sep) {
                if (e > prev_end) out[out.size() - 1].end = e;
                continue;
            }
        }
        out.push_back(SigRoi{s, e});
    }
    return out;
}

Result<Array<SigRoi>> removesigroi(ArrayRef<SigRoi> rois, i64 max_len, Allocator* alloc) {
    if (max_len < 0) return ErrorCode::InvalidArgument;
    Array<SigRoi> out(alloc);
    for (usize i = 0; i < rois.size(); ++i) {
        const i64 len = rois[i].end - rois[i].start + 1;
        if (len > max_len) out.push_back(rois[i]);
    }
    return out;
}

void sigrangebinmask_gt(ArrayRef<f64> x, f64 threshold, MutArrayRef<u8> out) noexcept {
    const usize n = (x.size() < out.size()) ? x.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        out[i] = (x[i] > threshold) ? u8{1} : u8{0};
    }
}

void sigrangebinmask_range(ArrayRef<f64> x, f64 lo, f64 hi, MutArrayRef<u8> out) noexcept {
    const usize n = (x.size() < out.size()) ? x.size() : out.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 v = x[i];
        out[i] = (v >= lo && v <= hi) ? u8{1} : u8{0};
    }
}

Error sigrangebinmask_bounds(ArrayRef<f64> x, MatRef<f64> bounds_m2, MutArrayRef<u8> out) noexcept {
    const usize m = bounds_m2.rows();
    const usize c = bounds_m2.cols();
    if (c != 2u || out.size() < x.size()) return ErrorCode::InvalidArgument;
    const f64* bp = bounds_m2.data();
    for (usize r = 0u; r < m; ++r) {
        const f64 lo = bp[r];
        const f64 hi = bp[r + m];
        if (keel::is_nan(lo) || keel::is_nan(hi) || lo > hi) return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    for (usize i = 0u; i < n; ++i) {
        const f64 v = x[i];
        u8 hit = 0u;
        for (usize r = 0u; r < m; ++r) {
            if (v >= bp[r] && v <= bp[r + m]) {
                hit = 1u;
                break;
            }
        }
        out[i] = hit;
    }
    return Error::ok();
}

Result<Array<SigRoi>> parse_validate_rois_1based(MatRef<f64> roi_m2, bool require_positive,
                                                   Allocator* alloc) {
    const usize m = roi_m2.rows();
    if (roi_m2.cols() != 2u) return ErrorCode::InvalidArgument;
    Array<SigRoi> out(m, SigRoi{}, alloc);
    const f64* bp = roi_m2.data();
    for (usize r = 0u; r < m; ++r) {
        const f64 sv = bp[r];
        const f64 ev = bp[r + m];
        if (!keel::is_finite(sv) || !keel::is_finite(ev)) return ErrorCode::InvalidArgument;
        if (keel::floor(sv) != sv || keel::floor(ev) != ev) return ErrorCode::InvalidArgument;
        const i64 s = as<i64>(sv);
        const i64 e = as<i64>(ev);
        if (require_positive && (s < 1 || e < 1)) return ErrorCode::InvalidArgument;
        if (s > e) return ErrorCode::InvalidArgument;
        out[r] = SigRoi{s - 1, e - 1};
    }
    return out;
}

Result<BufferFramesResult> buffer_frames(ArrayRef<f64> x, i32 frame_len, i32 overlap,
                                         bool no_delay, usize underlap_offset,
                                         ArrayRef<f64> init_cond, bool force_complete_only,
                                         Allocator* alloc) {
    if (frame_len <= 0) {
        return BufferFramesResult{Array<f64>(alloc), 0u, 0u, 0u, 0u};
    }
    const usize n_sig = x.size();
    const usize nn = as<usize>(frame_len);
    const i32 hop = frame_len - overlap;

    if (overlap < 0) {
        const usize max_off = as<usize>(-overlap);
        if (underlap_offset > max_off) {
            return ErrorCode::InvalidArgument;
        }
        const usize start_n = (underlap_offset < n_sig) ? (n_sig - underlap_offset) : 0u;
        const usize step = as<usize>(hop);
        usize num_frames = 0u;
        if (start_n >= nn) {
            num_frames = (start_n - nn) / step + 1u;
        } else if (!force_complete_only && start_n > 0u) {
            num_frames = 1u;
        }
        Array<f64> y(nn * num_frames, 0.0, alloc);
        if (num_frames == 0u) {
            return BufferFramesResult{keel::move(y), nn, 0u, underlap_offset, n_sig};
        }
        for (usize f = 0u; f < num_frames; ++f) {
            const usize base = underlap_offset + f * step;
            for (usize i = 0u; i < nn; ++i) {
                if (base + i < n_sig) {
                    y[i + f * nn] = x[base + i];
                }
            }
        }
        const usize last_consumed = underlap_offset + (num_frames - 1u) * step + nn;
        const usize p_start = (last_consumed < n_sig) ? last_consumed : n_sig;
        return BufferFramesResult{keel::move(y), nn, num_frames, p_start, n_sig};
    }

    if (hop <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize hop_p = as<usize>(hop);
    usize init_len = (overlap > 0 && !no_delay) ? as<usize>(overlap) : 0u;
    if (overlap > 0 && !no_delay && !init_cond.empty() && init_cond.size() != init_len) {
        return ErrorCode::InvalidArgument;
    }

    const usize eff_n = n_sig + init_len;
    usize num_complete = 0u;
    if (eff_n >= nn) {
        num_complete = (eff_n - nn) / hop_p + 1u;
    }
    usize num_frames_one_out = num_complete;
    const usize last_consumed =
        num_complete * hop_p + ((num_complete > 0u && overlap > 0) ? as<usize>(overlap) : 0u);
    if (last_consumed < eff_n) {
        ++num_frames_one_out;
    }
    if (num_complete == 0u && eff_n > 0u) {
        num_frames_one_out = 1u;
    }

    const usize num_frames_out = force_complete_only ? num_complete : num_frames_one_out;
    Array<f64> y(nn * num_frames_out, 0.0, alloc);
    for (usize f = 0u; f < num_frames_out; ++f) {
        const usize base = f * hop_p;
        for (usize i = 0u; i < nn; ++i) {
            const usize idx = base + i;
            if (idx < init_len) {
                y[i + f * nn] = init_cond.empty() ? 0.0 : init_cond[idx];
            } else {
                const usize xi = idx - init_len;
                y[i + f * nn] = (xi < n_sig) ? x[xi] : 0.0;
            }
        }
    }

    const usize last_consumed_complete =
        (num_complete > 0u) ? ((num_complete - 1u) * hop_p + nn) : 0u;
    usize z_start = (last_consumed_complete > init_len) ? (last_consumed_complete - init_len) : 0u;
    if (num_complete == 0u) {
        z_start = 0u;
    }
    return BufferFramesResult{keel::move(y), nn, num_frames_out, keel::min(z_start, n_sig), n_sig};
}

} // namespace stem::signal
