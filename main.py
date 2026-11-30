"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
per matching .out file in MAKEFUN_OUTPUT_DIR (default /output).
Python 3.13, standard library only. Fully deterministic: no randomness,
no wall-clock use, fixed float formatting.

Method (all work in log10(value)):
  1. Split off the low inactive "floor" cluster when the value distribution
     shows one wide log gap with the lower cluster far below the upper median.
  2. Rules A/B on active readings: <15 active readings, or active span <14d
     -> insufficient_data.
  3. Remove isolated glitches (a reading disagreeing with both sides).
  4. Build a level curve: per reading, the mean of the largest ~34% of
     readings within +-3.5 days (widened to +-7 when sparse). This tracks
     the top recurring operating level, so a shift in the mix of levels
     cannot fake a trend, and it never borrows distant readings across
     sparse gaps.
  5. Search the level curve for the best single changepoint under three
     positive-only models (step, rise, continuous kink) via prefix sums;
     a split is valid only with >=6 pre readings spanning >=10d and >=7
     post readings spanning >=14d. Gates use medians and MAD-sigma.
  6. Rule C (tail-only departure, 2-5 elevated readings, <7d to the
     midpoint) is tested before accepting a candidate, unless an earlier
     sustained change is already confirmed before the tail.
  7. Shape classification on index-based post-onset quartiles of the level
     curve, with the spike test done on raw readings (a smeared glitch must
     not count as a spike); a recovered-but-brief elevation is a transient.
  8. Onset by shape: step/spike from raw readings with a rolling max over
     3 consecutive readings (robust to low operating-level readings) plus a
     second-reading confirmation (kills a lone glitch on a low level);
     rise from the best two-constant split of local slopes.
  9. Spike fallback when no changepoint candidate survives.
"""

import json
import math
import os
from bisect import bisect_left, bisect_right

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, center=None):
    if not xs:
        return 0.0
    c = median(xs) if center is None else center
    return 1.4826 * median([abs(x - c) for x in xs])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def pct(xs, q):
    """Nearest-rank percentile, deterministic."""
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[i]


def upper_mean(vals, frac=0.34):
    """Mean of the largest values in the window: tracks the top recurring
    operating level, so a shift in the mix of levels cannot fake a trend."""
    s = sorted(vals, reverse=True)
    k = max(1, int(math.ceil(frac * len(s))))
    return sum(s[:k]) / k


def _seg_sse(ps, ps2, a, b):
    m = b - a
    if m <= 0:
        return 0.0
    ss = ps2[b] - ps2[a]
    ssum = ps[b] - ps[a]
    v = ss - ssum * ssum / m
    return v if v > 0.0 else 0.0


def split_floor(ts, ys):
    """Return a boolean keep-list marking active (non-floor) readings.

    Inactive periods log a distinct low floor cluster. Split it off only
    when the value distribution shows one wide log gap and the lower
    cluster sits far below the upper median. No density condition: floor
    readings can cluster densely, and a real baseline / plateau jump is
    distinguished by the gap + level test alone.
    """
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    sv = [ys[i] for i in order]
    best_j, best_gap = -1, 0.0
    lim = max(1, int(0.6 * n))
    for j in range(1, min(n, lim + 1)):
        g = sv[j] - sv[j - 1]
        if g > best_gap:
            best_gap, best_j = g, j
    if best_j < 0 or best_gap < 0.6:
        return [True] * n
    high = order[best_j:]
    if sv[best_j - 1] >= median([ys[i] for i in high]) + math.log10(0.2):
        return [True] * n
    keep = [True] * n
    for i in order[:best_j]:
        keep[i] = False
    return keep


def remove_glitches(ts, ys):
    """Isolated readings that disagree with both neighbours are glitches
    (single-reading spikes or dips). A step / spike onset agrees with the
    readings after it, a ramp agrees with both sides, so they survive."""
    n = len(ys)
    keep = [True] * n
    for i in range(n):
        prev = ys[max(0, i - 3):i]
        nxt = ys[i + 1:i + 4]
        if prev and nxt:
            pm, nm = median(prev), median(nxt)
            if (abs(ys[i] - pm) > 0.6 and abs(ys[i] - nm) > 0.6
                    and abs(pm - nm) <= 0.6):
                keep[i] = False
        elif i == 0 and nxt:
            if abs(ys[i] - median(nxt)) > 0.6:
                keep[i] = False
        elif i == n - 1 and prev:
            if abs(ys[i] - median(prev)) > 0.6:
                keep[i] = False
    return keep


def level_curve(ts, ys):
    """Smoothed log-level, one point per reading. Window +-3.5 days
    (widened to +-7 when sparse); when the window holds >15 readings use
    the 15 nearest by index (no sorting). Never smears across sparse gaps
    by borrowing distant readings."""
    n = len(ys)
    lt, lv = [], []
    for i in range(n):
        t = ts[i]
        lo = bisect_left(ts, t - 3.5)
        hi = bisect_right(ts, t + 3.5)
        if hi - lo < 3:
            lo = bisect_left(ts, t - 7.0)
            hi = bisect_right(ts, t + 7.0)
        if hi - lo > 15:
            lo, hi = max(0, i - 7), min(n, i + 8)
        lt.append(t)
        lv.append(upper_mean(ys[lo:hi]))
    return lt, lv


def line_sse(pt, pt2, pts, ps, ps2, a, b):
    m = b - a
    if m <= 1:
        return (_seg_sse(ps, ps2, a, b), 0.0, 0.0)
    st = pt[b] - pt[a]
    stt = pt2[b] - pt2[a]
    sts = pts[b] - pts[a]
    ss = ps[b] - ps[a]
    ss2 = ps2[b] - ps2[a]
    den = m * stt - st * st
    if den <= 1e-9:
        return (_seg_sse(ps, ps2, a, b), 0.0, ss / m)
    slope = (m * sts - st * ss) / den
    inter = (ss - slope * st) / m
    sse = ss2 - inter * ss - slope * sts
    return (sse if sse > 0 else 0.0, slope, inter)


def kink_sse(pt, pt2, pts, ps, ps2, ct, cy, a, b, k):
    """Continuous piecewise-linear: line on [a,k), then a line on [k,b)
    forced through the pre-line's value at ct[k]. Returns
    (sse, pre_slope, post_slope)."""
    sse_pre, sl1, ic1 = line_sse(pt, pt2, pts, ps, ps2, a, k)
    yk = ic1 + sl1 * ct[k]
    m = b - k
    if m <= 1:
        return (sse_pre, sl1, 0.0)
    # Fit slope only: y = yk + b2*(t-ct[k]).
    st = pt[b] - pt[k]
    stt = pt2[b] - pt2[k]
    sts = pts[b] - pts[k]
    ss = ps[b] - ps[k]
    ss2 = ps2[b] - ps2[k]
    tk = ct[k]
    # Sums of (t-tk), (t-tk)^2, (y-yk)(t-tk), (y-yk)^2.
    s_dt = st - m * tk
    s_dt2 = stt - 2 * tk * st + m * tk * tk
    s_dy_dt = sts - yk * st - tk * ss + yk * tk * m
    s_dy2 = ss2 - 2 * yk * ss + m * yk * yk
    if s_dt2 <= 1e-9:
        return (sse_pre + _seg_sse(ps, ps2, k, b), sl1, 0.0)
    b2 = s_dy_dt / s_dt2
    sse_post = s_dy2 - b2 * s_dy_dt
    return (sse_pre + (sse_post if sse_post > 0 else 0.0), sl1, b2)


def search_level(lt, lv):
    """Changepoint search on the level curve; uses prefix sums everywhere
    (O(n)). When the curve is long, search on a decimated copy
    (<=4000 points). Returns (null_sse, best, lt, lv) where best maps
    'step'/'rise'/'kink' to (sse, k, ...) and k is the first post-change
    index, or -1 when no valid split exists."""
    n = len(lv)
    if n > 4000:
        m = int(math.ceil(n / 4000.0))
        lt = lt[::m]
        lv = lv[::m]
        n = len(lv)
    ps = [0.0]
    ps2 = [0.0]
    pt = [0.0]
    pt2 = [0.0]
    pts = [0.0]
    for t, s in zip(lt, lv):
        ps.append(ps[-1] + s)
        ps2.append(ps2[-1] + s * s)
        pt.append(pt[-1] + t)
        pt2.append(pt2[-1] + t * t)
        pts.append(pts[-1] + t * s)
    null = _seg_sse(ps, ps2, 0, n)
    best = {"step": (float("inf"), -1), "rise": (float("inf"), -1),
            "kink": (float("inf"), -1, 0.0, 0.0)}
    for k in range(n):
        if k < 6 or n - k < 7:
            continue
        if lt[k - 1] - lt[0] < 10.0:
            continue
        if lt[-1] - lt[k] < 14.0:
            continue
        # Step: two constants, positive shift only (means via prefix sums).
        pre_m = ps[k] / k
        post_m = (ps[n] - ps[k]) / (n - k)
        sse_step = _seg_sse(ps, ps2, 0, k) + _seg_sse(ps, ps2, k, n)
        if post_m > pre_m and sse_step < best["step"][0]:
            best["step"] = (sse_step, k)
        sse_pl, slope, inter = line_sse(pt, pt2, pts, ps, ps2, k, n)
        sse_rise = _seg_sse(ps, ps2, 0, k) + sse_pl
        if slope > 0 and sse_rise < best["rise"][0]:
            best["rise"] = (sse_rise, k)
        sse_k, sl1, sl2 = kink_sse(pt, pt2, pts, ps, ps2, lt, lv, 0, n, k)
        if sl2 > sl1 and sse_k < best["kink"][0]:
            best["kink"] = (sse_k, k, sl1, sl2)
    return null, best, lt, lv


def slope_onset(lt, lv, med_gap):
    """Onset of a rise: local slopes (line fit over +-max(7, 2.5*med_gap)
    days on a grid of max(2, med_gap) days), then the best two-constant
    split of the slope series. Returns None when the slope jump is too
    small to trust."""
    half = max(7.0, 2.5 * med_gap)
    step = max(2.0, med_gap)
    ps = [0.0]
    ps2 = [0.0]
    pt = [0.0]
    pt2 = [0.0]
    pts = [0.0]
    for t, s in zip(lt, lv):
        ps.append(ps[-1] + s)
        ps2.append(ps2[-1] + s * s)
        pt.append(pt[-1] + t)
        pt2.append(pt2[-1] + t * t)
        pts.append(pts[-1] + t * s)

    def line_at(a, b):
        m = b - a
        if m < 5:
            return None
        st = pt[b] - pt[a]
        stt = pt2[b] - pt2[a]
        sts = pts[b] - pts[a]
        ss = ps[b] - ps[a]
        den = m * stt - st * st
        if den <= 1e-9:
            return 0.0
        return (m * sts - st * ss) / den

    grid = []
    slopes = []
    g = lt[0]
    while g <= lt[-1] + 1e-9:
        a = bisect_left(lt, g - half)
        b = bisect_right(lt, g + half)
        sl = line_at(a, b)
        if sl is not None:
            grid.append(g)
            slopes.append(sl)
        g += step
    m = len(slopes)
    if m < 8:
        return None
    sp = [0.0]
    sp2 = [0.0]
    for s in slopes:
        sp.append(sp[-1] + s)
        sp2.append(sp2[-1] + s * s)
    best = (float("inf"), -1, 0.0)
    for k in range(m):
        if k < 3 or m - k < 3:
            continue
        if grid[k - 1] - grid[0] < 10.0:
            continue
        if grid[-1] - grid[k] < 14.0:
            continue
        sse = _seg_sse(sp, sp2, 0, k) + _seg_sse(sp, sp2, k, m)
        jump = (sp[m] - sp[k]) / (m - k) - sp[k] / k
        if jump > 0 and sse < best[0]:
            best = (sse, k, jump)
    if best[1] < 0:
        return None
    _, k, jump = best
    if jump < 0.004:
        return None
    return 0.5 * (grid[k - 1] + grid[k])


def refine_onset(ct, cy, b0, thr_dex, onset0, med_gap):
    """First departure from raw readings, robust to low operating-level
    readings: use the rolling max over 3 consecutive readings, requiring
    3 consecutive windows above threshold; place the onset at the first
    reading inside the first such window that itself exceeds the threshold,
    confirmed by a second above-threshold reading within the next 3
    readings (kills a lone glitch on a low level, whose x10 is only
    ~0.4 dex above the top level). Falls back to a single exceedance,
    then to onset0."""
    w = max(7.0, 2.5 * med_gap)
    lo_t, hi_t = onset0 - w, onset0 + w
    thr = b0 + thr_dex
    idx = [i for i in range(len(cy)) if lo_t <= ct[i] <= hi_t]
    if not idx:
        return onset0
    wmax = {}
    for j in idx:
        wmax[j] = max(cy[j:min(len(cy), j + 3)])
    for p in range(len(idx) - 2):
        i0, i1, i2 = idx[p], idx[p + 1], idx[p + 2]
        if wmax[i0] > thr and wmax[i1] > thr and wmax[i2] > thr:
            for j in (i0, i1, i2):
                if cy[j] > thr:
                    if any(cy[j2] > thr for j2 in range(j + 1, min(len(cy), j + 4))):
                        return 0.5 * (ct[j - 1] + ct[j]) if j > 0 else ct[j]
                    break
            continue
    for i in idx:
        if cy[i] > thr:
            return 0.5 * (ct[i - 1] + ct[i]) if i > 0 else ct[i]
    return onset0


def classify_shape(lt, lv, ct, cy, onset, b0, sig):
    """Given a confirmed departure at `onset`, decide spike / rise / step
    from the post-onset shape of the smoothed level. Quartiles are
    index-based (a long gap must not empty a time-based quartile)."""
    post = [(t, s) for t, s in zip(lt, lv) if t >= onset]
    if len(post) < 7:
        return "step_stable"
    t0 = post[0][0]
    t1 = post[-1][0]
    span = t1 - t0
    if span <= 0:
        return "step_stable"
    peak = max(s for _, s in post)
    amp = peak - b0
    m = len(post)

    def q(a, b):
        return median([s for _, s in post[int(a * m):max(int(a * m) + 1, int(b * m))]])

    q2 = q(0.25, 0.50)
    q3 = q(0.50, 0.75)
    q4 = q(0.75, 1.0)
    end_amp = q4 - b0
    if amp > 0.0 and end_amp < 0.45 * amp:
        # Elevation must be real in RAW readings, not just a smeared glitch.
        hi = [t for t, y in zip(ct, cy) if t >= onset and y > b0 + 0.5 * amp]
        if hi and hi[-1] - hi[0] >= 2.5 and len(hi) >= 5:
            return "spike_recovery"
        if end_amp <= max(0.06, 2.0 * sig):
            return "no_change"
        return "step_stable"
    # Still climbing late, or reaching the end level very late: a rise.
    if q4 - q2 > max(0.08, 2.5 * sig):
        return "sustained_rise"
    if q4 - q3 > max(0.05, 2.0 * sig):
        return "sustained_rise"
    if q4 - b0 > 0.12:
        t90 = None
        for t, s in post:
            if s >= b0 + 0.9 * (q4 - b0):
                t90 = t
                break
        if t90 is not None and (t90 - t0) / span > 0.6 and q4 - q2 > max(0.04, 1.5 * sig):
            return "sustained_rise"
    return "step_stable"


def rule_c_test(lt, lv, ct, cy, at):
    """Returns (fires, tail_start, b0c): True when rule C fires (a clear
    upward departure only at the very end, 2-5 elevated active readings,
    last active timestamp minus the midpoint between the last pre-departure
    active reading and the first elevated one < 7 days)."""
    half = lv[:max(6, len(lv) // 2)]
    b0c = median(half)
    sigc = max(mad_sigma(half), 0.01)
    delta_c = max(0.06, 2.0 * sigc)
    j = None
    for i in range(len(lv) - 1, -1, -1):
        if lv[i] <= b0c + delta_c:
            break
        j = i
    if j is None:
        return False, None, None
    tail_level = median(lv[j:])
    # A return to an earlier high regime (or a cycle phase) is not C:
    # the tail must beat everything the series showed before it.
    if tail_level <= pct(lv[:j], 0.9) + 0.02:
        return False, None, None
    thr = b0c + 0.5 * (tail_level - b0c)
    elev = [t for t, y in zip(ct, cy) if t >= lt[j] and y > thr]
    if not (2 <= len(elev) <= 5):
        return False, None, None
    t_first = elev[0]
    pre_t = [t for t in at if t < t_first]
    if not pre_t:
        return False, None, None
    mid = 0.5 * (pre_t[-1] + t_first)
    if at[-1] - mid < 7.0:
        return True, lt[j], b0c
    return False, None, None


def classify(ts, vs):
    n = len(ts)
    if n < 4 or len(vs) != n:
        return "insufficient_data", None
    try:
        ys = [math.log10(v) for v in vs]
    except (ValueError, TypeError):
        return "insufficient_data", None
    if not all(math.isfinite(y) for y in ys):
        return "insufficient_data", None
    keep = split_floor(ts, ys)
    at = [ts[i] for i in range(n) if keep[i]]
    ay = [ys[i] for i in range(n) if keep[i]]
    # Rules A and B on active readings (glitches count, floor excluded).
    if len(at) < 15 or (at[-1] - at[0]) < 14.0:
        return "insufficient_data", None
    gk = remove_glitches(at, ay)
    ct = [t for t, k in zip(at, gk) if k]
    cy = [y for y, k in zip(ay, gk) if k]
    if len(ct) < 10:
        ct, cy = at, ay
    med_gap = median([b - a for a, b in zip(ct, ct[1:])]) if len(ct) > 1 else 1.0
    lt, lv = level_curve(ct, cy)
    if len(lt) < 13:
        return "no_change", None
    null, best, slt, slv = search_level(lt, lv)

    def stats_before(onset0):
        preL = [s for t, s in zip(lt, lv) if t < onset0]
        preR = [y for t, y in zip(ct, cy) if t < onset0]
        if len(preL) < 6:
            preL = lv[:max(6, len(lv) // 4)]
        if len(preR) < 6:
            preR = cy[:max(6, len(cy) // 4)]
        sig = min(mad_sigma(preL), mad_sigma(preR))
        return max(sig, 0.01), median(preL)

    def end_level(onset0):
        post = [s for t, s in zip(lt, lv) if t >= onset0]
        if not post:
            return median(lv)
        return median(post[-max(1, len(post) // 4):])

    cands = []
    if best["step"][1] >= 0:
        sse, k = best["step"]
        onset0 = 0.5 * (slt[k - 1] + slt[k])
        sig, b0 = stats_before(onset0)
        post = [s for t, s in zip(lt, lv) if t >= onset0]
        shift = median(post) - b0 if post else 0.0
        if shift > max(0.06, 2.0 * sig):
            cands.append((null - sse, "step", k, shift, sig, b0, onset0))
    if best["rise"][1] >= 0:
        sse, k = best["rise"]
        onset0 = 0.5 * (slt[k - 1] + slt[k])
        sig, b0 = stats_before(onset0)
        amp = end_level(onset0) - b0
        if amp > max(0.08, 2.0 * sig):
            cands.append((null - sse, "rise", k, amp, sig, b0, onset0))
    if best["kink"][1] >= 0:
        sse, k, sl1, sl2 = best["kink"]
        onset0 = 0.5 * (slt[k - 1] + slt[k])
        sig, b0 = stats_before(onset0)
        amp = end_level(onset0) - b0
        if amp > max(0.08, 2.0 * sig) and (sl2 - sl1) > 0.003:
            cands.append((null - sse, "kink", k, amp, sig, b0, onset0))
    # Rule C before accepting any candidate, unless an earlier confirmed
    # change is already sustained before the tail.
    c_fires, tail_start, b0c = rule_c_test(lt, lv, ct, cy, at)
    if c_fires:
        earlier = False
        if cands:
            _, _, _, _, sig0, b00, onset0 = cands[0]
            pre_tail = [s for t, s in zip(lt, lv) if onset0 <= t < tail_start]
            if (onset0 <= tail_start - 7.0 and pre_tail
                    and median(pre_tail) > b0c + max(0.06, 2.0 * sig0)):
                earlier = True
        if not earlier:
            return "insufficient_data", None
    if cands:
        cands.sort(key=lambda c: c[0], reverse=True)
        _, kind, k, metric, sig, b0, onset0 = cands[0]
        label = classify_shape(lt, lv, ct, cy, onset0, b0, sig)
        if label == "no_change":
            return "no_change", None
        post = [s for t, s in zip(lt, lv) if t >= onset0]
        amp = max(post) - b0 if post else 0.0
        if label == "step_stable":
            onset = refine_onset(ct, cy, b0,
                                 max(0.7 * metric if kind == "step" else 0.7 * amp, 2.5 * sig),
                                 onset0, med_gap)
        elif label == "spike_recovery":
            onset = refine_onset(ct, cy, b0, max(0.5 * amp, 2.5 * sig), onset0, med_gap)
        else:
            onset = slope_onset(lt, lv, med_gap)
            if onset is None:
                onset = onset0
        return label, min(max(onset, ts[0]), ts[-1])
    # Spike fallback: a peak too brief for the changepoint fit, but with a
    # clear peak that returns to baseline.
    early = lv[:max(6, len(lv) // 4)]
    b0 = median(early)
    sig = max(mad_sigma(early), 0.01)
    peak = max(lv)
    amp = peak - b0
    if amp > max(0.08, 2.0 * sig):
        q4 = median(lv[-max(1, len(lv) // 5):])
        if q4 - b0 < 0.45 * amp:
            hi = [t for t, y in zip(ct, cy) if y > b0 + 0.5 * amp]
            if hi and hi[-1] - hi[0] >= 2.5 and len(hi) >= 5:
                j0 = next(i for i, s in enumerate(lv) if s > b0 + max(0.05, 2.0 * sig))
                onset0 = lt[j0]
                onset = refine_onset(ct, cy, b0, max(0.5 * amp, 2.5 * sig), onset0, med_gap)
                return "spike_recovery", min(max(onset, ts[0]), ts[-1])
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isfile(in_dir):
        names = [os.path.basename(in_dir)]
        in_dir = os.path.dirname(in_dir) or "."
    else:
        try:
            names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        except OSError:
            names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label,
               "onset_time": (round(onset, 4) if onset is not None else None)}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
