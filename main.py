#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<stem>.in and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<stem>.out. Standard library only.

Method: floor/active split by log-gap (validated by ratio and by
time-interleaving, so a clean step is never mistaken for a floor),
rule A/B guards first, explicit rule C on the raw values, a robust
log-space rolling-median baseline (fixed-size window, no edge
shrinking), change detection against a noise floor, shape
classification (step vs rise by late slope, spike by peak drop),
change-point onset for steps, slope-knee onset for rises, and
walkback onset for spikes.
"""
import json
import math
import os
import statistics


def median(xs):
    return statistics.median(xs)


def rolling_median(vals, win):
    """Rolling median with a FIXED window size (no shrinking at edges).

    For i near the start the window is vals[0:win]; near the end it is
    vals[n-win:n]. A few outliers at the very end can therefore never
    dominate the median.
    """
    n = len(vals)
    if n <= win:
        return [median(vals)] * n
    half = win // 2
    out = []
    for i in range(n):
        lo = min(max(0, i - half), n - win)
        out.append(median(vals[lo:lo + win]))
    return out


def floor_split(logvals, times):
    """Largest log-gap in lower 70% of sorted log-values.

    Returns (index, ratio) where values[:index+1] are floor-like, or
    None. Validated so a genuine step is not mistaken for a floor:
    split only if the lower median is < 0.15x the upper median (an
    extreme floor), or < 0.35x AND the low readings are time-interleaved
    with the high readings (they appear on both sides of the median
    high time, i.e. they recur rather than forming one early block).
    """
    n = len(logvals)
    if n < 8:
        return None
    s = sorted(logvals)
    lim = max(2, int(n * 0.7))
    best_gap = 0.0
    best_j = -1
    for j in range(lim):
        g = s[j + 1] - s[j]
        if g > best_gap:
            best_gap = g
            best_j = j
    if best_gap < 0.12 or best_j < 0:
        return None
    low = s[:best_j + 1]
    high = s[best_j + 1:]
    ratio = 10 ** (median(low) - median(high))
    if ratio >= 0.35:
        return None
    if ratio < 0.15:
        return best_j, ratio
    # ambiguous zone: require time-interleaving (recurring floor)
    thresh = (s[best_j] + s[best_j + 1]) / 2.0
    low_t = [t for t, lv in zip(times, logvals) if lv <= thresh]
    high_t = [t for t, lv in zip(times, logvals) if lv > thresh]
    if not low_t or not high_t:
        return None
    med_high = median(high_t)
    before = sum(1 for t in low_t if t < med_high)
    after = sum(1 for t in low_t if t > med_high)
    if before >= 2 and after >= 2:
        return best_j, ratio
    return None




def classify(ts, vs):
    n = len(ts)
    t0, t1 = ts[0], ts[-1]
    logv = [math.log10(max(v, 1e-12)) for v in vs]

    # ---- floor/active split -------------------------------------------
    split = floor_split(logv, ts)
    floor_like = [False] * n
    if split is not None:
        k, _ratio = split
        s = sorted(logv)
        thresh = (s[k] + s[k + 1]) / 2.0
        floor_like = [lv <= thresh for lv in logv]

    # ---- active periods: floor runs >= 3 are inactive ------------------
    inactive = [False] * n
    i = 0
    while i < n:
        if floor_like[i]:
            j = i
            while j < n and floor_like[j]:
                j += 1
            if j - i >= 3:
                for q in range(i, j):
                    inactive[q] = True
            i = j
        else:
            i += 1
    active_idx = [i for i in range(n) if not inactive[i]]
    act_t = [ts[i] for i in active_idx]

    # ---- rules A and B (take precedence regardless of shape) -----------
    if len(active_idx) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    # ---- clean values for baseline: active, not floor-like -------------
    clean_t = []
    clean_lv = []
    for i in active_idx:
        if not floor_like[i]:
            clean_t.append(ts[i])
            clean_lv.append(logv[i])
    if len(clean_t) < 8:
        return "insufficient_data", None
    # local glitch filter against rolling median (isolated dips/spikes)
    rm0 = rolling_median(clean_lv, 9)
    ct, cl = [], []
    for t, lv, r in zip(clean_t, clean_lv, rm0):
        if lv < r - 0.46 or lv > r + 0.48:
            continue
        ct.append(t)
        cl.append(lv)
    if len(ct) < 8:
        ct, cl = clean_t, clean_lv
    rm = rolling_median(cl, 9)
    m = len(ct)
    k = max(6, m // 5)

    # ---- early / late / peak levels (raw clean values, robust to a ------
    # ---- transient inflating the smoothed early window) -----------------
    e_med = median(cl[:k])
    l_med = median(cl[-k:])
    peak = max(rm)
    peak_i = rm.index(peak)
    peak_t = ct[peak_i]
    end_ratio = l_med - e_med
    peak_ratio = peak - e_med

    # ---- noise and thresholds -------------------------------------------
    diffs = sorted(abs(rm[i + 1] - rm[i]) for i in range(m - 1))
    noise = (median(diffs) / 0.954) if diffs else 0.02
    thresh = max(0.05, 3.0 * noise)
    # departure band from the median successive difference of the early
    # raw values (robust: a restart transient makes only 2 large diffs,
    # and the median ignores them)
    early_diffs = sorted(abs(cl[i + 1] - cl[i]) for i in range(k - 1))
    band = max(0.03, 2.0 * median(early_diffs) / 0.954) if early_diffs else 0.03

    # ---- rule C (tail-only departure) on the RAW clean values ----------
    # The rolling median cannot see a 2-5 reading tail, so check the
    # raw values directly: the only significant elevation is a suffix
    # of 2-5 elevated readings at the very end.
    elev = [cl[i] > e_med + thresh for i in range(m)]
    # length of the elevated suffix (consecutive from the end)
    suffix = 0
    for i in range(m - 1, -1, -1):
        if elev[i]:
            suffix += 1
        else:
            break
    if 2 <= suffix <= 5:
        # no earlier sustained elevation (an earlier change wins)
        earlier = any(elev[i] for i in range(0, m - suffix))
        # count the earlier elevated readings, ignoring isolated ones
        early_runs = 0
        run = 0
        for i in range(0, m - suffix):
            if elev[i]:
                run += 1
                early_runs = max(early_runs, run)
            else:
                run = 0
        if early_runs < 3:
            first_elev_t = ct[m - suffix]
            pre_dep = [t for t in act_t if t < first_elev_t]
            last_pre = pre_dep[-1] if pre_dep else act_t[0]
            mid = (last_pre + first_elev_t) / 2.0
            if act_t[-1] - mid < 7.0:
                # exclusions: restart transient (tail decays back)
                tail_vals = cl[m - suffix:]
                decaying = tail_vals[-1] < tail_vals[0] - thresh
                # return to an earlier high regime (level seen before)
                tail_level = median(tail_vals)
                earlier_high = False
                for i in range(0, max(0, m - suffix - 4)):
                    window = cl[i:i + 5]
                    if len(window) >= 5 and abs(median(window) - tail_level) <= thresh:
                        earlier_high = True
                        break
                if not decaying and not earlier_high:
                    return "insufficient_data", None

    # ---- mix-change guard: ranges overlap heavily -> recurring levels ---
    def qrange(xs):
        s = sorted(xs)
        return s[len(s) // 10], s[(9 * len(s)) // 10]

    ea, eb = qrange(cl[:k])
    la, lb = qrange(cl[-k:])
    overlap = max(0.0, min(eb, lb) - max(ea, la))
    span = max(eb - ea, lb - la, 1e-9)
    mixed = (end_ratio >= thresh) and (overlap / span > 0.7)

    if peak_ratio < thresh or mixed:
        return "no_change", None

    # ---- first SUSTAINED departure from baseline band -------------------
    # (rm must stay above the band for the next readings, so a brief
    # transient blip does not count as a departure)
    dep_i = None
    for i in range(m):
        if rm[i] > e_med + band:
            nxt = rm[i:min(m, i + 5)]
            if median(nxt) > e_med + band:
                dep_i = i
                break
    if dep_i is None:
        return "no_change", None
    dep_t = ct[dep_i]

    # ---- spike test: level drops substantially from the peak and -------
    # ---- settles much closer to the old baseline than to the peak ------
    post_level = median(rm[int(m * 0.75):])
    is_spike = (
        peak_i < 0.85 * m
        and (peak - post_level) > thresh
        and (post_level - e_med) < 0.5 * (peak - e_med)
    )

    # ---- 10-day forward slopes of the smoothed baseline -----------------
    # A 10-day window (not 5) so a brief baseline dip and recovery does
    # not produce a spurious steep slope before the real rise.
    win = 10.0
    slopes = []
    for i in range(m):
        j = i
        while j < m and ct[j] - ct[i] < win:
            j += 1
        if j < m:
            slopes.append((rm[j] - rm[i]) / (ct[j] - ct[i]))
        else:
            slopes.append(0.0)
    max_slope = max(slopes[dep_i:]) if dep_i < m else 0.0

    # ---- shape: post-departure halves -----------------------------------
    # A rise keeps climbing after its departure (second post-departure
    # half is clearly above the first); a step flattens (the halves
    # agree). This survives a rise that slows down in its second stage.
    # The first 10% of the post-departure readings (the transition
    # itself) is excluded from the half comparison.
    post_idx = [i for i in range(m) if ct[i] >= dep_t - 1e-9]
    still_rising = False
    if len(post_idx) >= 8:
        skip = max(1, len(post_idx) // 10)
        rest = post_idx[skip:]
        half = len(rest) // 2
        first_half = median([rm[i] for i in rest[:half]])
        second_half = median([rm[i] for i in rest[half:]])
        still_rising = (second_half - first_half) > thresh

    if is_spike:
        label = "spike_recovery"
        onset = dep_t
    elif still_rising:
        label = "sustained_rise"
        # onset: first time the 5-day slope exceeds half its maximum
        onset = dep_t
        if max_slope > 0:
            for i in range(dep_i, m):
                if slopes[i] > 0.5 * max_slope:
                    onset = ct[i]
                    break
    else:
        label = "step_stable"
        onset = dep_t

    # ---- confirmation ----------------------------------------------------
    post = [t for t in act_t if t >= onset - 1e-9]
    pre = [t for t in act_t if t < onset - 1e-9]
    post_span = (post[-1] - post[0]) if post else 0.0
    pre_span = (pre[-1] - pre[0]) if len(pre) >= 2 else 0.0
    confirmed = (len(pre) >= 6 and pre_span >= 10.0
                 and len(post) >= 7 and post_span >= 14.0)
    if not confirmed:
        return "insufficient_data", None

    onset = min(max(onset, t0), t1)
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for fname in files:
        stem = fname[:-3]
        with open(os.path.join(in_dir, fname), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        pairs = sorted(zip(ts, vs), key=lambda p: p[0])
        ts = [p[0] for p in pairs]
        vs = [p[1] for p in pairs]
        label, onset = classify(ts, vs)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
