#!/usr/bin/env python3
"""Vibration trend classifier, version 6.8.

Reads an irregularly sampled vibration series (times in days, values as
positive amplitudes) and decides what kind of long-term change, if any,
the series contains.  The answer is one of five labels plus the
estimated onset time of the change:

    sustained_rise     a slow, persistent upward drift
    step_stable        a sudden jump to a higher, stable plateau
    spike_recovery     a brief upward excursion that decays back
    no_change          the series is stable, or only shows temporary effects
    insufficient_data  too few usable readings to decide anything

How the decision is reached:

1.  Values move to log10 space, because the interesting effects
    (steps, drifts, spikes) are multiplicative in the original units.
2.  Readings from an inactive "floor" regime (the sensor effectively
    off, reporting a very low level) are detected and set aside.  A
    short transient that follows an off period -- the sensor
    restarting and briefly overshooting -- is removed too, so it is
    never mistaken for a real change.
3.  A stable return to an earlier high operating level (high, then
    low, then high again, each stretch well established) is recognised
    as no change, not as a step.
4.  Every claimed change must be backed by confirmation evidence:
    at least six readings before the onset spanning at least ten days.
    A step, spike or rise that lacks that evidence is no change.
5.  Short isolated glitches (one or two readings) are replaced by the
    level of their neighbours.  Recurring operating levels and daily
    or weekly cycles are normalised away when they are stable across
    the whole series, because they are operating conditions, not
    changes.
6.  The remaining series is fitted with a small family of change
    models (step, power-law rise, two-stage rise, box, pulse) using
    robust (Huber) regression, and the best model is chosen by
    penalised loss.
7.  The onset time of the winning model is refined by a dedicated
    search (ramp fitting in both linear and log space, two-stage
    fitting, and a baseline extrapolation for slow rises).  The onset
    is chosen from the shape of the data, never from a blanket cap on
    how far it may move.
8.  Guard rules reject the result when the evidence is too weak: too
    few active readings (rule A), too short an active span (rule B),
    or an upward departure that exists only in the last few readings
    (rule C).

The program is deterministic: running it twice on the same input
always produces byte-identical output.  Only the Python standard
library is used.
"""

import bisect
import heapq
import json
import math
import os
import statistics
from collections import defaultdict

# The two "no real change" answers, kept as (label, onset) pairs.
NO_CHANGE = ('no_change', None)
NOT_ENOUGH_DATA = ('insufficient_data', None)

# Upper bound on the number of time bins used when a series is
# compressed before model fitting.  Binning keeps the runtime bounded
# on very long series without changing the fitted shape.
MAX_TIME_BINS = 384


def mid_value(items):
    """Return the median of a non-empty sequence of numbers."""
    return statistics.median(items)


def mad_scale(items, centre=None):
    """Return a robust scale estimate: 1.4826 times the median
    absolute deviation of ``items`` around ``centre`` (the median by
    default).

    Returns 0.0 for an empty sequence.  The 1.4826 factor makes the
    estimate consistent with the standard deviation of a normal
    sample.
    """
    if not items:
        return 0.0
    if centre is None:
        centre = mid_value(items)
    return 1.4826 * mid_value([abs(item - centre) for item in items])


def runs_of(flags):
    """Yield ``(start, end, value)`` for every maximal run of equal
    values in a list of flags, where ``end`` is exclusive."""
    index = 0
    total = len(flags)
    while index < total:
        following = index + 1
        current = flags[index]
        while following < total and flags[following] == current:
            following += 1
        yield index, following, current
        index = following


def sorted_slice_mid(ordered, low, high):
    """Return the median of the already-sorted slice
    ``ordered[low:high]``."""
    middle = (low + high) // 2
    if (high - low) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def noise_from_diffs(values):
    """Estimate the point-to-point noise of a series from its first
    differences.  Successive differences of a noisy signal have a
    spread of sqrt(2) times the noise, hence the division; the floor
    of 0.006 keeps the estimate sane for almost perfectly flat
    series."""
    diffs = [later - earlier for earlier, later in zip(values, values[1:])]
    if not diffs:
        return 0.006
    return max(0.006, mad_scale(diffs) / math.sqrt(2))


def find_floor_mask(values):
    """Detect readings that belong to an inactive "floor" regime.

    Returns a list of booleans, one per reading, True where the
    reading is judged to be floor (the sensor effectively off,
    reporting a very low level) and False otherwise.

    The idea is to look for a large gap in the sorted values that
    splits the series into a low cluster and a high cluster, far apart
    in level.  A split is accepted only when the two clusters are
    really distinct and the low readings form a plausible floor
    pattern: either there are at least two separate stretches of high
    readings (so the low level keeps recurring), or the low cluster
    sits at an extremely low level.  A second, more permissive pass
    also accepts a floor when the low readings appear in the interior
    of the series or recur several times.
    """
    count = len(values)
    if count < 4:
        return [False] * count
    ordered = sorted(values)

    # First pass: only very large gaps (0.30 in log space) in the
    # upper part of the sorted values.
    first_split = max(3, count - 14, math.ceil(0.70 * count))
    for split in range(first_split, count):
        gap = ordered[split] - ordered[split - 1]
        if gap < 0.30:
            continue
        low_centre = sorted_slice_mid(ordered, 0, split)
        high_centre = sorted_slice_mid(ordered, split, count)
        if high_centre - low_centre < 1.0:
            continue
        cut = (ordered[split] + ordered[split - 1]) / 2
        is_floor = [value <= cut for value in values]
        segments = list(runs_of(is_floor))
        high_stretches = sum(1 for _, _, flag in segments if not flag)
        enough_high = count - split >= 4 and high_stretches >= 2
        extremely_low = low_centre <= -10 and high_centre - low_centre >= 2
        if enough_high or extremely_low:
            return is_floor

    # Second pass: the eight largest gaps of at least 0.15, with
    # looser acceptance rules that also cover recurring floor
    # patterns.
    largest_gaps = heapq.nlargest(
        8,
        (index for index in range(2, count) if ordered[index] - ordered[index - 1] >= 0.15),
        key=lambda index: ordered[index] - ordered[index - 1],
    )
    for split in largest_gaps:
        if split < 2 or count - split < 1:
            continue
        if ordered[split] - ordered[split - 1] < 0.15:
            continue
        low_centre = sorted_slice_mid(ordered, 0, split)
        high_centre = sorted_slice_mid(ordered, split, count)
        if high_centre - low_centre < 0.456:
            continue
        if mad_scale(ordered[:split], low_centre) > 0.20:
            continue
        cut = (ordered[split] + ordered[split - 1]) / 2
        is_floor = [value <= cut for value in values]
        segments = list(runs_of(is_floor))
        low_runs = [(start, end) for start, end, flag in segments if flag and end - start >= 2]
        high_runs = [(start, end) for start, end, flag in segments if not flag and end - start >= 3]
        low_total = sum(is_floor)
        high_total = count - low_total
        if high_centre - low_centre >= 1.1 and len(segments) >= 7 and low_total >= 3 and high_total >= 2:
            return is_floor
        if not high_runs:
            continue
        has_interior_low = any(start > 0 and end < count for start, end in low_runs)
        recurs = len(low_runs) >= 2 and len(segments) >= 3
        if len(high_runs) == 1 and high_centre - low_centre < 1.6:
            continue
        near_zero_floor = low_centre <= -10 and high_centre - low_centre >= 2
        if not (has_interior_low or recurs or near_zero_floor):
            continue
        cleaned = [False] * count
        for start, end in low_runs:
            cleaned[start:end] = [True] * (end - start)
        if any(cleaned):
            if high_centre - low_centre >= 1.1:
                return is_floor
            return cleaned
    return [False] * count


def find_leading_floor(times, values, already_floor):
    """Detect a floor regime that occupies the start of the series.

    If ``already_floor`` already marks any floor reading, it is
    returned unchanged: a floor found by the general detector takes
    precedence.  Otherwise this looks for a low prefix separated from
    the rest by a large jump, either through a big gap in the sorted
    values or through a late, large step in the raw series.
    """
    if any(already_floor):
        return already_floor
    count = len(values)
    ordered = sorted(values)

    # A big gap in the sorted values that leaves exactly two runs
    # (low prefix, then high remainder) is a floor at the start.
    for split in heapq.nlargest(
        8,
        (index for index in range(2, count) if ordered[index] - ordered[index - 1] >= 0.75),
        key=lambda index: ordered[index] - ordered[index - 1],
    ):
        if ordered[split] - ordered[split - 1] < 0.75:
            continue
        low_centre = sorted_slice_mid(ordered, 0, split)
        high_centre = sorted_slice_mid(ordered, split, count)
        if high_centre - low_centre <= 1.0:
            continue
        if mad_scale(ordered[:split], low_centre) > 0.12:
            continue
        cut = (ordered[split] + ordered[split - 1]) / 2
        is_floor = [value <= cut for value in values]
        segments = list(runs_of(is_floor))
        if len(segments) != 2:
            continue
        active = [index for index, flag in enumerate(is_floor) if not flag]
        if is_floor[-1] or split <= max(14, count // 5):
            return is_floor
        if times[active[-1]] - times[active[0]] < 14:
            return is_floor
        if is_floor[0] and len(active) >= 15:
            recovery = flag_restart_recovery(times, values, is_floor, [False] * count)
            if any(recovery):
                return is_floor

    # A flat, low last-14-days window that sits far below a higher,
    # flat earlier part is also a floor prefix.
    cut_index = bisect.bisect_right(times, times[-1] - 14.0)
    if cut_index < 3 or count - cut_index < 6:
        return already_floor
    earlier = values[:cut_index]
    later = values[cut_index:]
    if (max(later) - min(later) < 0.45
            and min(later) - max(earlier) >= 0.60
            and mid_value(later) - mid_value(earlier) >= 1.2
            and max(earlier) - min(earlier) >= 0.45):
        return [index < cut_index for index in range(count)]

    # A single large upward jump late in the series, with a flat low
    # part before it and a tight high part after it.
    for jump in heapq.nlargest(
        5,
        (index for index in range(max(3, cut_index), count - 5) if values[index] - values[index - 1] >= 0.60),
        key=lambda index: values[index] - values[index - 1],
    ):
        if values[jump] - values[jump - 1] < 0.60:
            continue
        before = values[:jump]
        after = values[jump:]
        if (min(after) - max(before) >= 0.60
                and mid_value(after) - mid_value(before) >= 1.2
                and max(before) - min(before) >= 0.45
                and mad_scale(after) <= 0.10):
            return [index < jump for index in range(count)]
    return already_floor


def dense_restart_stop(times, values, is_floor, resume_at, baseline, tolerance):
    """Find where a dense restart transient ends, or return
    ``resume_at``.

    Called when the readings right after an off period are densely
    sampled (more than 60 of them within 21 days).  The transient is
    recognised by binning the readings into quarter-day bins and
    looking for a shape that rises quickly to a peak within 4 days
    and then decays back to the baseline: the first bin whose
    following four bins are all back at the baseline marks the end of
    the transient.
    """
    window_end = bisect.bisect_right(times, times[resume_at] + 21)
    scan = resume_at
    while scan < window_end and not is_floor[scan]:
        scan += 1
    if scan - resume_at <= 60:
        return resume_at

    bin_times = []
    bin_levels = []
    bin_starts = []
    cursor = resume_at
    while cursor < scan:
        following = cursor + 1
        boundary = times[resume_at] + (math.floor((times[cursor] - times[resume_at]) * 4) + 1) / 4
        while following < scan and times[following] < boundary:
            following += 1
        bin_times.append(times[cursor])
        bin_levels.append(mid_value(values[cursor:following]))
        bin_starts.append(cursor)
        cursor = following
    if len(bin_levels) < 8:
        return resume_at
    peak_index = max(range(len(bin_levels)), key=bin_levels.__getitem__)
    if bin_times[peak_index] - times[resume_at] > 4:
        return resume_at
    if bin_levels[peak_index] < baseline + 2 * tolerance:
        return resume_at
    first_above = next(
        (index for index, level in enumerate(bin_levels) if level > baseline + tolerance),
        peak_index,
    )
    if bin_times[first_above] - times[resume_at] > 1.0:
        return resume_at
    for index in range(peak_index + 1, len(bin_levels) - 3):
        tail = bin_levels[index:index + 4]
        if max(abs(level - baseline) for level in tail) > max(0.012, 0.50 * tolerance):
            continue
        falling = bin_levels[peak_index:index + 1]
        steps_down = sum(
            later <= earlier + 0.35 * tolerance
            for earlier, later in zip(falling, falling[1:])
        )
        if steps_down >= 0.70 * (len(falling) - 1) and bin_levels[peak_index] - bin_levels[index] >= 2 * tolerance:
            return bin_starts[index]
        break
    return resume_at


def flag_restart_transients(times, values, is_floor):
    """Mark readings that are part of a restart transient after an
    off period.  Returns a boolean list, True where a reading should
    be discarded as transient rather than treated as a real change.

    For every off stretch that has at least four usable readings
    before it, the pre-off level is estimated.  A dense transient is
    handled by :func:`dense_restart_stop`; a sparser one is
    recognised by finding the first window of four readings that has
    settled back at the baseline and checking that the readings
    between the resume point and that window rise to an early peak
    and then mostly fall.
    """
    count = len(values)
    discard = [False] * count
    for start, end, off_flag in runs_of(is_floor):
        if not off_flag or start < 4 or end >= count - 6:
            continue
        window_start = max(0, start - 40)
        before = [
            values[index]
            for index in range(window_start, start)
            if not is_floor[index] and not discard[index]
        ]
        if len(before) < 4:
            continue
        baseline = mid_value(before)
        tolerance = max(0.055, 3 * mad_scale(before, baseline))
        dense_end = dense_restart_stop(times, values, is_floor, end, baseline, tolerance)
        if dense_end > end:
            discard[end:dense_end] = [True] * (dense_end - end)
            continue
        if max(values[end:min(end + 3, count)]) <= baseline + tolerance:
            continue
        limit = min(count, end + 60)
        for check in range(end + 1, limit - 3):
            if is_floor[check] or times[check] - times[end] > 21:
                break
            tail = values[check:check + 4]
            if any(is_floor[check:check + 4]):
                break
            if abs(mid_value(tail) - baseline) > tolerance or max(tail) > baseline + 2 * tolerance:
                continue
            segment = values[end:check + 1]
            peak_at = segment.index(max(segment))
            if peak_at > 3 or times[end + peak_at] - times[end] > 4:
                break
            falling = segment[peak_at:]
            steps_down = sum(
                later <= earlier + tolerance * 0.25
                for earlier, later in zip(falling, falling[1:])
            )
            if steps_down >= 0.75 * (len(falling) - 1) and max(segment) - segment[-1] >= tolerance:
                discard[end:check] = [True] * (check - end)
            break
    return discard


def flag_restart_recovery(times, values, is_floor, discard):
    """Extend ``discard`` with restart-transient readings detected by
    half-day binning, and return the updated list.

    This is the slower, more careful sibling of
    :func:`flag_restart_transients`: it groups the readings after
    each off stretch into half-day bins, requires a clear early peak
    well above the pre-off baseline, and only discards the readings
    up to the first bin where the level has settled back at the
    baseline and stays there afterwards.  When there is no usable
    pre-off baseline, the tail of the bins themselves is used to
    estimate it.
    """
    count = len(times)
    for start, end, off_flag in runs_of(is_floor):
        if not off_flag or end >= count - 6:
            continue
        stop = end
        limit = bisect.bisect_right(times, times[end] + 28)
        while stop < limit and not is_floor[stop]:
            stop += 1
        if stop - end < 7:
            continue

        grouped = []
        cursor = end
        while cursor < stop:
            following = cursor + 1
            bin_key = int((times[cursor] - times[end]) * 2)
            while following < stop and int((times[following] - times[end]) * 2) == bin_key:
                following += 1
            grouped.append((cursor, mid_value(values[cursor:following])))
            cursor = following
        if len(grouped) < 7:
            continue
        bin_indices, bin_levels = zip(*grouped)
        before = [
            values[index]
            for index in range(max(0, start - 40), start)
            if not is_floor[index] and not discard[index]
        ]
        if len(before) >= 3:
            baseline = mid_value(before)
            tolerance = max(0.045, 3 * mad_scale(before, baseline))
        else:
            tail = bin_levels[-min(10, len(bin_levels) // 2):]
            baseline = mid_value(tail)
            tolerance = max(0.045, 3 * mad_scale(tail, baseline))
            if mad_scale(tail, baseline) > 0.035:
                continue
        peak_index = max(range(len(bin_levels)), key=bin_levels.__getitem__)
        if times[bin_indices[peak_index]] - times[end] > 4:
            continue
        if bin_levels[peak_index] - baseline < max(0.10, 2 * tolerance):
            continue
        if max(bin_levels[:min(3, len(bin_levels))]) - baseline < tolerance:
            continue
        for index in range(peak_index + 2, len(bin_levels) - 4):
            tail = bin_levels[index:index + 5]
            if abs(mid_value(tail) - baseline) > tolerance * 0.65:
                continue
            if mad_scale(tail) > max(0.025, tolerance * 0.60):
                continue
            falling = bin_levels[peak_index:index + 1]
            if falling[0] - mid_value(tail) < max(0.10, 2 * tolerance):
                continue
            steps_down = sum(
                later <= earlier + 0.40 * tolerance
                for earlier, later in zip(falling, falling[1:])
            )
            if steps_down < 0.65 * (len(falling) - 1):
                continue
            later = bin_levels[index:]
            if abs(mid_value(later) - baseline) > tolerance:
                continue
            if sum(abs(level - baseline) <= 2 * tolerance for level in later) < 0.75 * len(later):
                continue
            discard[end:bin_indices[index]] = [True] * (bin_indices[index] - end)
            break
    return discard


def snap_onset_past_gap(times, onset, off_intervals=()):
    """Snap an onset estimate to the first new-level reading after a
    long sampling gap.

    When the true onset falls inside a long gap, the acceptance
    bracket for the onset collapses to the readings around it, so
    reporting the first reading at the new level is safe both when
    the true onset is exactly at that reading and when it lies inside
    the gap.  The snap is applied when the gap around the onset is
    much wider than the neighbouring sampling intervals, or when the
    gap is an off period.
    """
    position = bisect.bisect_right(times, onset)
    if position == 0 or position == len(times) or onset <= times[position - 1]:
        return onset
    left_time = times[position - 1]
    right_time = times[position]
    if any(left_time <= start and end <= right_time for start, end in off_intervals):
        return right_time
    neighbourhood = [
        later - earlier
        for earlier, later in zip(
            times[max(0, position - 9):min(len(times), position + 9)],
            times[max(0, position - 9) + 1:min(len(times), position + 9)],
        )
        if later > earlier and (earlier, later) != (left_time, right_time)
    ]
    if neighbourhood and right_time - left_time > max(8.0, 4 * mid_value(neighbourhood)):
        return right_time
    return onset


def despike_isolated(values):
    """Replace isolated one- or two-reading glitches by the level of
    their neighbours.

    A reading is a glitch when it jumps far from the median of the
    three readings before it, while the readings after it return to a
    level close to the before-level, and the glitch readings sit
    clearly on one side of the midpoint between the before and after
    levels.  The first and last readings get the same treatment
    against their five nearest neighbours.
    """
    count = len(values)
    if count < 7:
        return values[:]
    cleaned = values[:]
    index = 3
    glitch_limit = 0.062999999999
    while index < count - 3:
        before = values[index - 3:index]
        before_level = mid_value(before)
        if abs(values[index] - before_level) <= glitch_limit:
            index += 1
            continue
        replaced = False
        for size in (2, 1):
            after_start = index + size
            if after_start + 3 > count:
                continue
            after = values[after_start:after_start + 3]
            after_level = mid_value(after)
            if abs(values[index] - after_level) <= glitch_limit:
                continue
            if (values[index] - before_level) * (values[index] - after_level) <= 0:
                continue
            if size == 2 and (
                abs(values[index + 1] - before_level) <= glitch_limit
                or (values[index + 1] - before_level) * (values[index] - before_level) <= 0
            ):
                continue
            tolerance = max(0.09, 4 * mad_scale(before + after))
            if abs(before_level - after_level) > tolerance * 0.6:
                continue
            middle = (before_level + after_level) / 2
            segment = values[index:after_start]
            if all(item > middle + tolerance for item in segment) or all(
                item < middle - tolerance for item in segment
            ):
                cleaned[index:after_start] = [middle] * size
                index = after_start
                replaced = True
                break
        if not replaced:
            index += 1

    if count >= 6:
        for position, neighbours in ((0, values[1:6]), (count - 1, values[-6:-1])):
            level = mid_value(neighbours)
            nearest = neighbours[:2] if position == 0 else neighbours[-2:]
            spread = mad_scale(neighbours, level)
            if abs(values[position] - level) > max(0.12, 5 * spread) and all(
                abs(values[position] - item) > max(0.12, 3 * spread) for item in nearest
            ):
                cleaned[position] = level
    return cleaned


def majority_smooth(states):
    """Smooth a list of discrete states by majority vote over a
    sliding window of five (two neighbours on each side).  Ties are
    broken by taking the value that appears first in the window."""
    total = len(states)
    smoothed = []
    for index in range(total):
        window = states[max(0, index - 2):min(total, index + 3)]
        smoothed.append(max(window, key=window.count))
    return smoothed


def collapse_recurring_levels(times, values):
    """Detect recurring operating levels and shift them onto the
    lowest level, returning ``(adjusted_values, changed)``.

    When a series keeps switching between a few stable levels (for
    example a machine that runs at several set points), the switching
    itself is not a change.  This finds a split of the sorted values
    into two to four clusters whose centres are well separated, checks
    that every level recurs on both sides of the middle of the series,
    and, when the check passes, subtracts each reading's cluster
    offset so that all levels collapse onto the lowest one.  A final
    fallback tries a single two-level split found by repeated median
    bisection.
    """
    count = len(values)
    if count < 24:
        return values, False
    ordered = sorted(values)
    candidates = heapq.nlargest(
        6,
        (
            index
            for index in range(max(4, count // 20), min(count - 4, count - count // 20))
            if ordered[index] - ordered[index - 1] >= 0.025
        ),
        key=lambda index: ordered[index] - ordered[index - 1],
    )
    large_cuts = [index for index in candidates if ordered[index] - ordered[index - 1] >= 0.075]
    middle_time = (times[0] + times[-1]) / 2
    small_cuts = [index for index in candidates if ordered[index] - ordered[index - 1] >= 0.025]

    # First attempt: a late, permanent move to the highest level,
    # with all lower levels recurring before it.
    for cluster_count in range(min(3, len(small_cuts)), 1, -1):
        boundaries = [0] + sorted(small_cuts[:cluster_count]) + [count]
        groups = [ordered[start:end] for start, end in zip(boundaries, boundaries[1:])]
        centres = [mid_value(group) for group in groups]
        if any(len(group) < 4 for group in groups):
            continue
        if any(
            later - earlier < max(0.075, 3 * max(mad_scale(first, earlier), mad_scale(second, later)))
            for earlier, later, first, second in zip(centres, centres[1:], groups, groups[1:])
        ):
            continue
        thresholds = [(ordered[index - 1] + ordered[index]) / 2 for index in boundaries[1:-1]]
        state = [bisect.bisect_right(thresholds, value) for value in values]
        top = len(centres) - 1
        first_top = state.index(top)
        if first_top < max(20, count // 2) or count - first_top < 6:
            continue
        if sum(item == top for item in state[first_top:]) < 0.9 * (count - first_top):
            continue
        history = [
            (start, end, level)
            for start, end, level in runs_of(majority_smooth(state[:first_top]))
            if end - start >= 3
        ]
        if any(sum(level == wanted for _, _, level in history) < 2 for wanted in range(top)):
            continue
        if sum(first[2] != second[2] for first, second in zip(history, history[1:])) < 3:
            continue
        return [
            value - centres[min(level, top - 1)] + centres[0]
            for value, level in zip(values, state)
        ], True

    # Second attempt: every level recurs on both sides of the middle.
    for cluster_count in range(min(3, len(large_cuts)), 0, -1):
        boundaries = [0] + sorted(large_cuts[:cluster_count]) + [count]
        groups = [ordered[start:end] for start, end in zip(boundaries, boundaries[1:])]
        if any(len(group) < max(4, count // 20) for group in groups):
            continue
        centres = [mid_value(group) for group in groups]
        if any(
            later - earlier < max(0.12, 4 * max(mad_scale(first, earlier), mad_scale(second, later)))
            for earlier, later, first, second in zip(centres, centres[1:], groups, groups[1:])
        ):
            continue
        thresholds = [(ordered[index - 1] + ordered[index]) / 2 for index in boundaries[1:-1]]
        state = [bisect.bisect_right(thresholds, value) for value in values]
        segments = [
            (start, end, level)
            for start, end, level in runs_of(majority_smooth(state))
            if end - start >= max(3, count // 50)
        ]
        if len([1 for first, second in zip(segments, segments[1:]) if first[2] != second[2]]) < 3:
            continue
        if not all(
            sum(level == wanted for _, _, level in segments) >= 2
            and any(level == wanted and times[start] < middle_time for start, _, level in segments)
            and any(level == wanted and times[end - 1] >= middle_time for _, end, level in segments)
            for wanted in range(len(centres))
        ):
            continue
        return [
            value - centres[level] + centres[0] for value, level in zip(values, state)
        ], True

    # Fallback: a single two-level split found by repeated bisection
    # of the value range, accepted only when the two levels are far
    # apart and each recurs at least three times on both sides of the
    # middle.
    low_centre = ordered[count // 4]
    high_centre = ordered[3 * count // 4]
    split_index = None
    converged = True
    for _ in range(8):
        cut = (low_centre + high_centre) / 2
        split_index = bisect.bisect_right(ordered, cut)
        if split_index < max(4, count // 12) or count - split_index < max(4, count // 12):
            converged = False
            break
        low_centre = sorted_slice_mid(ordered, 0, split_index)
        high_centre = sorted_slice_mid(ordered, split_index, count)
    if converged:
        gap = high_centre - low_centre
        if gap >= max(
            0.10,
            3.6 * max(mad_scale(ordered[:split_index], low_centre), mad_scale(ordered[split_index:], high_centre)),
        ):
            state = [value >= (low_centre + high_centre) / 2 for value in values]
            segments = [
                (start, end, level)
                for start, end, level in runs_of(majority_smooth(state))
                if end - start >= max(3, count // 40)
            ]
            if (
                len([1 for first, second in zip(segments, segments[1:]) if first[2] != second[2]]) >= 4
                and sum(end - start for start, end, _ in segments) >= 0.75 * count
                and all(
                    sum(level == wanted for _, _, level in segments) >= 3
                    and any(level == wanted and times[start] < middle_time for start, _, level in segments)
                    and any(level == wanted and times[end - 1] >= middle_time for _, end, level in segments)
                    for wanted in (False, True)
                )
            ):
                return [value - gap * level for value, level in zip(values, state)], True
    return values, False


def fit_one_sine(times, values, period):
    """Fit a single sinusoid of the given period to ``values``.

    A linear trend is removed first, the residuals are clipped to
    limit the influence of outliers, and the cosine and sine
    coefficients are solved by least squares.  Returns
    ``(cosine, sine)`` or None when the fit is degenerate or explains
    too little of the variance.
    """
    count = len(times)
    if count < 24:
        return None
    mean_time = sum(times) / count
    mean_value = sum(values) / count
    slope = sum(
        (moment - mean_time) * (value - mean_value)
        for moment, value in zip(times, values)
    ) / max(1e-12, sum((moment - mean_time) ** 2 for moment in times))
    residuals = [
        value - mean_value - slope * (moment - mean_time)
        for moment, value in zip(times, values)
    ]
    clip = max(0.025, 3 * mad_scale(residuals))
    residuals = [min(clip, max(-clip, item)) for item in residuals]
    angular = 2 * math.pi / period
    cosines = [math.cos(angular * moment) for moment in times]
    sines = [math.sin(angular * moment) for moment in times]
    mean_cosine = sum(cosines) / count
    mean_sine = sum(sines) / count
    cosines = [item - mean_cosine for item in cosines]
    sines = [item - mean_sine for item in sines]
    sum_cc = sum(item * item for item in cosines)
    sum_ss = sum(item * item for item in sines)
    sum_cs = sum(first * second for first, second in zip(cosines, sines))
    sum_cr = sum(first * second for first, second in zip(cosines, residuals))
    sum_sr = sum(first * second for first, second in zip(sines, residuals))
    determinant = sum_cc * sum_ss - sum_cs * sum_cs
    if determinant < 0.02 * count * count:
        return None
    coef_cos = (sum_ss * sum_cr - sum_cs * sum_sr) / determinant
    coef_sin = (sum_cc * sum_sr - sum_cs * sum_cr) / determinant
    if coef_cos * sum_cr + coef_sin * sum_sr < 0.20 * sum(item * item for item in residuals):
        return None
    return coef_cos, coef_sin


def strip_harmonic_if_stable(times, values, period):
    """Remove a harmonic of the given period when both halves of the
    series agree on it.

    The sinusoid is fitted separately on the first and second halves;
    if the two fits have similar amplitude and point in the same
    direction, their average is subtracted from the whole series.
    Otherwise the series is returned unchanged.
    """
    split = bisect.bisect_left(times, (times[0] + times[-1]) / 2)
    first_fit = fit_one_sine(times[:split], values[:split], period)
    second_fit = fit_one_sine(times[split:], values[split:], period)
    if not first_fit or not second_fit:
        return values
    first_amp = math.hypot(*first_fit)
    second_amp = math.hypot(*second_fit)
    if min(first_amp, second_amp) < 0.035:
        return values
    if not 0.65 <= first_amp / second_amp <= 1.55:
        return values
    if sum(first * second for first, second in zip(first_fit, second_fit)) < 0.85 * first_amp * second_amp:
        return values
    coef_cos = (first_fit[0] + second_fit[0]) / 2
    coef_sin = (first_fit[1] + second_fit[1]) / 2
    angular = 2 * math.pi / period
    return [
        value - coef_cos * math.cos(angular * moment) - coef_sin * math.sin(angular * moment)
        for moment, value in zip(times, values)
    ]


def fit_blocked_sine(times, values, period):
    """Fit a sinusoid of the given period using blocked detrending.

    The series is split into up to five blocks; within each block a
    linear trend is removed from the values and from the cosine/sine
    basis before the normal equations are accumulated.  This makes the
    fit robust to a slow drift that would otherwise leak into the
    harmonic.  Returns ``(cosine, sine)`` or None.
    """
    count = len(times)
    if count < 24:
        return None
    angular = 2 * math.pi / period
    cosines = [math.cos(angular * moment) for moment in times]
    sines = [math.sin(angular * moment) for moment in times]

    def detrended(segment, centred, scale):
        average = sum(segment) / len(segment)
        trend = sum(
            offset * (item - average) for offset, item in zip(centred, segment)
        ) / scale
        return [item - average - trend * offset for offset, item in zip(centred, segment)]

    cross_cr = cross_sr = sum_cc = sum_ss = sum_cs = sum_rr = 0.0
    block_count = max(1, min(5, count // 15))
    for block in range(block_count):
        low = block * count // block_count
        high = (block + 1) * count // block_count
        block_times = times[low:high]
        size = len(block_times)
        mean_time = sum(block_times) / size
        centred = [moment - mean_time for moment in block_times]
        scale = max(1e-12, sum(offset * offset for offset in centred))
        residuals = detrended(values[low:high], centred, scale)
        cos_part = detrended(cosines[low:high], centred, scale)
        sin_part = detrended(sines[low:high], centred, scale)
        clip = max(0.04, 4 * mad_scale(residuals))
        residuals = [max(-clip, min(clip, item)) for item in residuals]
        for residual, cos_value, sin_value in zip(residuals, cos_part, sin_part):
            cross_cr += residual * cos_value
            cross_sr += residual * sin_value
            sum_cc += cos_value * cos_value
            sum_ss += sin_value * sin_value
            sum_cs += cos_value * sin_value
            sum_rr += residual * residual
    determinant = sum_cc * sum_ss - sum_cs * sum_cs
    if determinant < 0.012 * count * count:
        return None
    coef_cos = (sum_ss * cross_cr - sum_cs * cross_sr) / determinant
    coef_sin = (sum_cc * cross_sr - sum_cs * cross_cr) / determinant
    if coef_cos * cross_cr + coef_sin * cross_sr < 0.32 * sum_rr:
        return None
    return coef_cos, coef_sin


def strip_sparse_cycles(times, values):
    """Remove daily and weekly cycles from a sparsely sampled series.

    Only applies to series of 48 to 1800 readings.  For each of the
    two periods, a blocked sinusoid is fitted on each half; when the
    halves agree, the sinusoid fitted on the whole series is
    subtracted, but only if doing so actually reduces the noise level
    by at least 35%.  Returns the input list itself when nothing is
    removed, so callers can tell by identity whether a cycle was
    taken out.
    """
    if not 48 <= len(times) <= 1800:
        return values
    result = values
    middle = bisect.bisect_left(times, (times[0] + times[-1]) / 2)
    for period in (1.0, 7.0):
        if times[-1] - times[0] < 6 * period:
            continue
        first_fit = fit_blocked_sine(times[:middle], result[:middle], period)
        second_fit = fit_blocked_sine(times[middle:], result[middle:], period)
        if first_fit is None or second_fit is None:
            continue
        first_amp = math.hypot(*first_fit)
        second_amp = math.hypot(*second_fit)
        if min(first_amp, second_amp) < 0.04:
            continue
        if not 0.60 <= first_amp / second_amp <= 1.67:
            continue
        if sum(first * second for first, second in zip(first_fit, second_fit)) < 0.90 * first_amp * second_amp:
            continue
        whole_fit = fit_blocked_sine(times, result, period)
        if whole_fit is None:
            continue
        angular = 2 * math.pi / period
        candidate = [
            value - whole_fit[0] * math.cos(angular * moment) - whole_fit[1] * math.sin(angular * moment)
            for moment, value in zip(times, result)
        ]
        if noise_from_diffs(candidate) < 0.65 * noise_from_diffs(result):
            result = candidate
    return result


def strip_absolute_cycle(times, values):
    """Remove a cycle whose amplitude is constant in absolute terms.

    The log-domain cycle removal only catches cycles whose amplitude
    scales with the level (constant in relative terms).  A vibration
    cycle can instead have a constant absolute amplitude: it is
    invisible in log space when the level rises, because the same
    absolute swing is a smaller fraction of a larger level.  This
    tries the same half-agreement test on the linear-scale values,
    and subtracts the fitted sinusoid there, returning the result in
    log space.  Returns the input list itself when nothing is
    removed, so callers can tell by identity whether it applied.
    """
    count = len(times)
    if not 48 <= count <= 1800:
        return values
    split = bisect.bisect_left(times, (times[0] + times[-1]) / 2)
    if min(split, count - split) < 24:
        return values
    peak = max(values)
    raw = [10 ** (value - peak) for value in values]
    for period in (1.0, 7.0):
        if times[-1] - times[0] < 6 * period:
            continue
        first_fit = fit_blocked_sine(times[:split], raw[:split], period)
        second_fit = fit_blocked_sine(times[split:], raw[split:], period)
        if first_fit is None or second_fit is None:
            continue
        first_amp = math.hypot(*first_fit)
        second_amp = math.hypot(*second_fit)
        if min(first_amp, second_amp) < 0.05 * mid_value(raw):
            continue
        if not 0.78 <= first_amp / second_amp <= 1.28:
            continue
        if sum(first * second for first, second in zip(first_fit, second_fit)) < 0.96 * first_amp * second_amp:
            continue
        whole_fit = fit_blocked_sine(times, raw, period)
        if whole_fit is None:
            continue
        angular = 2 * math.pi / period
        adjusted = [
            value - whole_fit[0] * math.cos(angular * moment) - whole_fit[1] * math.sin(angular * moment)
            for moment, value in zip(times, raw)
        ]
        if min(adjusted) <= 0:
            continue
        candidate = [math.log10(value) + peak for value in adjusted]
        if noise_from_diffs(candidate) < 0.60 * noise_from_diffs(values):
            return candidate
    return values


def strip_phase_pattern(times, values):
    """Remove a repeating phase pattern within each day or week.

    For each of the two periods, readings are grouped by cycle and by
    phase (eight phases per period).  The median offset of each phase
    is estimated separately on the first and second halves of the
    series; when the two halves agree and the pattern has real
    amplitude, the phase offsets are subtracted.  When the phase
    pattern cannot be estimated reliably, the harmonic fallback is
    used instead.
    """
    count = len(values)
    if count < 48:
        return values
    result = values[:]
    for period in (1.0, 7.0):
        if times[-1] - times[0] < 6 * period:
            continue
        by_cycle = {}
        for index, moment in enumerate(times):
            key = int(math.floor(moment / period))
            by_cycle.setdefault(key, []).append(index)
        early_offsets = [[] for _ in range(8)]
        late_offsets = [[] for _ in range(8)]
        middle_time = (times[0] + times[-1]) / 2
        usable_cycles = 0
        for indices in by_cycle.values():
            by_phase = {}
            for index in indices:
                phase = min(7, int((times[index] % period) * 8 / period))
                by_phase.setdefault(phase, []).append(result[index])
            if len(by_phase) < 5:
                continue
            level = mid_value([mid_value(group) for group in by_phase.values()])
            usable_cycles += 1
            for phase, group in by_phase.items():
                offset = mid_value(group) - level
                if times[indices[0]] < middle_time:
                    early_offsets[phase].append(offset)
                else:
                    late_offsets[phase].append(offset)
        if usable_cycles < 6 or any(
            len(early) < 3 or len(late) < 3
            for early, late in zip(early_offsets, late_offsets)
        ):
            result = strip_harmonic_if_stable(times, result, period)
            continue
        early_medians = [mid_value(group) for group in early_offsets]
        late_medians = [mid_value(group) for group in late_offsets]
        amplitude = max(early_medians) - min(early_medians)
        if amplitude < 0.035 or max(
            abs(first - second) for first, second in zip(early_medians, late_medians)
        ) > max(0.035, 0.45 * amplitude):
            result = strip_harmonic_if_stable(times, result, period)
            continue
        offsets = [(first + second) / 2 for first, second in zip(early_medians, late_medians)]
        centre = mid_value(offsets)
        result = [
            value - offsets[min(7, int((moment % period) * 8 / period))] + centre
            for moment, value in zip(times, result)
        ]
    return result


def tail_only_departure(times, values):
    """Rule C: is the only upward departure confined to the last few
    readings?  Returns True when the series ends with 2 to 5 elevated
    readings while the rest of the series shows no comparable
    sustained elevation, and no earlier five-reading window sits at
    the same elevated level.  Such a tail is not enough evidence for a
    change.
    """
    count = len(values)
    if count < 15:
        return False
    history = values[:-5]
    baseline = mid_value(history)
    tolerance = max(0.045, 3.0 * mad_scale(history, baseline))
    tail_start = count
    while tail_start > 0 and values[tail_start - 1] > baseline + tolerance:
        tail_start -= 1
    tail_count = count - tail_start
    if not 2 <= tail_count <= 5:
        return False
    elevated_before = [
        value > baseline + tolerance for value in values[:tail_start]
    ]
    if any(flag and end - start >= 3 for start, end, flag in runs_of(elevated_before)):
        return False
    tail_level = mid_value(values[tail_start:])
    for start in range(max(0, tail_start - 4)):
        if abs(mid_value(values[start:start + 5]) - tail_level) <= tolerance * 0.65:
            return False
    return True


def bin_series(times, values, limit=MAX_TIME_BINS):
    """Compress a series into at most ``limit`` time bins.

    When the series is short and regularly sampled it is returned
    as-is (with unit weights).  Otherwise the time range is divided
    into equal bins; each bin is split into a few chunks and each
    chunk contributes its median time, median value, and a weight of
    one over the number of chunks, so that dense bins do not dominate
    the fit.
    """
    count = len(times)
    if count <= limit:
        gaps = [later - earlier for earlier, later in zip(times, times[1:]) if later > earlier]
        if gaps and max(gaps) <= 4 * mid_value(gaps) and len(gaps) == count - 1:
            return times[:], values[:], [1.0] * count
    width = max((times[-1] - times[0]) / limit, 1e-12)
    groups = []
    index = 0
    while index < count:
        key = int((times[index] - times[0]) / width)
        following = index + 1
        while following < count and int((times[following] - times[0]) / width) == key:
            following += 1
        groups.append((index, following))
        index = following
    binned_times = []
    binned_values = []
    binned_weights = []
    extra = max(1, limit // max(1, len(groups)))
    for start, end in groups:
        chunks = min(extra, max(1, (end - start) // 5))
        for chunk in range(chunks):
            low = start + (end - start) * chunk // chunks
            high = start + (end - start) * (chunk + 1) // chunks
            binned_times.append(mid_value(times[low:high]))
            binned_values.append(mid_value(values[low:high]))
            binned_weights.append(1 / chunks)
    return binned_times, binned_values, binned_weights


def huber_line_fit(values, weights, design, noise):
    """Fit ``value = intercept + slope * design`` by weighted least
    squares with one Huber reweighting pass.

    Returns ``(loss, intercept, slope)`` where the loss is the Huber
    loss with threshold ``max(0.035, 2.5 * noise)``, or None when the
    design has no variance or the fitted slope is not positive.  The
    slope must be positive because every model here describes an
    upward change.
    """
    total_weight = sum(weights)
    sum_x = sum_y = sum_xx = sum_xy = 0.0
    for value, weight, basis_value in zip(values, weights, design):
        weighted_x = weight * basis_value
        sum_x += weighted_x
        sum_y += weight * value
        sum_xx += weighted_x * basis_value
        sum_xy += weighted_x * value
    denominator = sum_xx - sum_x * sum_x / total_weight
    if denominator <= 1e-12:
        return None
    slope = (sum_xy - sum_x * sum_y / total_weight) / denominator
    if slope <= 0:
        return None
    intercept = (sum_y - slope * sum_x) / total_weight

    huber_limit = max(0.035, 2.5 * noise)
    total_weight = sum_x = sum_y = sum_xx = sum_xy = 0.0
    for value, weight, basis_value in zip(values, weights, design):
        residual = abs(value - intercept - slope * basis_value)
        if residual > huber_limit:
            weight *= huber_limit / residual
        weighted_x = weight * basis_value
        total_weight += weight
        sum_x += weighted_x
        sum_y += weight * value
        sum_xx += weighted_x * basis_value
        sum_xy += weighted_x * value
    denominator = sum_xx - sum_x * sum_x / total_weight
    if denominator > 1e-12:
        refined_slope = (sum_xy - sum_x * sum_y / total_weight) / denominator
        if refined_slope > 0:
            slope = refined_slope
            intercept = (sum_y - slope * sum_x) / total_weight
    loss = 0.0
    for value, weight, basis_value in zip(values, weights, design):
        residual = abs(value - intercept - slope * basis_value)
        if residual <= huber_limit:
            loss += weight * residual * residual
        else:
            loss += weight * huber_limit * (2 * residual - huber_limit)
    return loss, intercept, slope


def model_design(times, kind, onset, end=None, shape=1.0):
    """Build the design vector of a change model over ``times``.

    Kinds: ``'step'`` (0 before the onset, 1 after), ``'rise'`` (a
    power-law ramp with exponent ``shape``), ``'two'`` (a two-stage
    rise with knee and second-stage ratio given by ``shape``),
    ``'box'`` (1 between onset and end), ``'pulse'`` (a trapezoid
    rising over the first ``shape[0]`` fraction and falling over the
    last ``shape[1]`` fraction).  All vectors are 0 before the onset
    and rise to 1.
    """
    if kind == 'step':
        return [float(moment >= onset) for moment in times]
    if kind == 'rise':
        span = max(times[-1] - onset, 1e-12)
        return [
            ((moment - onset) / span) ** shape if moment > onset else 0.0
            for moment in times
        ]
    if kind == 'two':
        span = max(times[-1] - onset, 1e-12)
        knee, ratio = shape
        normaliser = knee + ratio * (1 - knee)
        return [
            (fraction if fraction <= knee else knee + ratio * (fraction - knee)) / normaliser
            if fraction > 0 else 0.0
            for fraction in ((moment - onset) / span for moment in times)
        ]
    if kind == 'box':
        return [float(onset <= moment <= end) for moment in times]
    if kind == 'pulse':
        rise_fraction, fall_fraction = shape
        span = max(end - onset, 1e-12)
        return [
            max(0.0, min(1.0, fraction / rise_fraction, (1 - fraction) / fall_fraction))
            for fraction in ((moment - onset) / span for moment in times)
        ]
    raise ValueError(kind)


def split_candidates(times, values, weights):
    """Find candidate change points from prefix sums, in O(n).

    Two lists are returned, each holding up to eight ``(score,
    index)`` pairs: the best step splits (a sudden level shift) and
    the best hinge splits (a change of slope).  The step score comes
    from the weighted mean shift of the prefix, the hinge score from
    the regression gain of a hinge at that index, scanned from the end
    so that the suffix sums are available.
    """
    count = len(times)
    total_weight = sum(weights)
    mean_value = sum(weight * value for weight, value in zip(weights, values)) / total_weight
    span = max(times[-1] - times[0], 1e-12)
    normalised = [(moment - times[0]) / span for moment in times]
    centred = [value - mean_value for value in values]
    step_candidates = []
    hinge_candidates = []
    prefix_weight = 0.0
    prefix_value = 0.0
    for index in range(1, count):
        prefix_weight += weights[index - 1]
        prefix_value += weights[index - 1] * centred[index - 1]
        if 2 <= index <= count - 3 and prefix_value < 0 and 0 < prefix_weight < total_weight:
            step_candidates.append(
                (prefix_value * prefix_value * total_weight / (prefix_weight * (total_weight - prefix_weight)), index)
            )
    suffix_weight = suffix_x = suffix_xx = suffix_y = suffix_xy = 0.0
    for index in range(count - 1, -1, -1):
        coordinate = normalised[index]
        value = centred[index]
        weight = weights[index]
        if 1 <= index <= count - 3:
            shifted = suffix_x - coordinate * suffix_weight
            shifted_xx = suffix_xx - 2 * coordinate * suffix_x + coordinate * coordinate * suffix_weight
            shifted_xy = suffix_xy - coordinate * suffix_y
            denominator = shifted_xx - shifted * shifted / total_weight
            if denominator > 1e-12 and shifted_xy > 0:
                hinge_candidates.append((shifted_xy * shifted_xy / denominator, index))
        suffix_weight += weight
        suffix_x += weight * coordinate
        suffix_xx += weight * coordinate * coordinate
        suffix_y += weight * value
        suffix_xy += weight * coordinate * value
    return heapq.nlargest(8, step_candidates), heapq.nlargest(8, hinge_candidates)


def approx_gain(values, weights, design, mean_value, total_weight):
    """Approximate the regression gain of a design vector without a
    full fit: the squared weighted covariance of the design with the
    centred values, divided by the design's weighted variance.
    Returns -1 when the design cannot help (no variance or a
    non-positive direction)."""
    sum_x = sum_xx = sum_xy = 0.0
    for value, weight, basis_value in zip(values, weights, design):
        if basis_value:
            weighted = weight * basis_value
            sum_x += weighted
            sum_xx += weighted * basis_value
            sum_xy += weighted * (value - mean_value)
    denominator = sum_xx - sum_x * sum_x / total_weight
    if denominator > 1e-12 and sum_xy > 0:
        return sum_xy * sum_xy / denominator
    return -1.0


def search_change_models(times, values, weights, noise):
    """Search a family of change models and return the best one.

    Models are fitted with robust regression and compared by
    penalised loss (a complexity penalty per model kind).  The search
    proceeds in stages: clear steps first (with an early return for a
    very clean step), then power-law rises (coarse grid, then a
    refined grid around the best onset), then two-stage rises, then
    box (spike) intervals found by a rectangular gain scan, and
    finally pulse shapes around the best box.  Only the four best
    candidates of each kind are fully fitted, which keeps the search
    fast.

    Returns a tuple ``(score, kind, onset, end, shape, base,
    amplitude)`` or None when no model beats the constant (no-change)
    model by a clear margin.
    """
    count = len(times)
    total_weight = sum(weights)
    huber_limit = max(0.035, 2.5 * noise)
    mean_value = sum(value * weight for value, weight in zip(values, weights)) / total_weight
    median_value = mid_value(values)
    null_loss = sum(
        weight * (residual * residual if residual <= huber_limit else huber_limit * (2 * residual - huber_limit))
        for weight, residual in zip(weights, [abs(value - median_value) for value in values])
    )
    penalty = max(noise, 0.009) ** 2 * math.log(max(8, total_weight))
    min_amplitude = max(0.035, 1.8 * noise)
    complexity = {'step': 3, 'rise': 4, 'two': 5, 'box': 5, 'pulse': 6}
    best_by_kind = {}
    candidate_pool = {}

    def propose(kind, onset, end=None, shape=1.0):
        """Add a candidate to the pool when it is in range and has a
        positive approximate gain; keep only the four best per kind."""
        if onset < times[0] or onset >= times[-1]:
            return
        if end is not None and end <= onset:
            return
        design = model_design(times, kind, onset, end, shape)
        positive = sum(1 for item in design if item > 0)
        if positive < 3 or count - positive < 2:
            return
        gain = approx_gain(values, weights, design, mean_value, total_weight)
        if gain < 0:
            return
        key = (kind, shape) if kind == 'rise' else (kind,)
        bucket = candidate_pool.setdefault(key, [])
        bucket.append((gain, onset, end, shape))
        bucket.sort(key=lambda row: row[0], reverse=True)
        del bucket[4:]

    def fit_candidate(kind, onset, end, shape):
        """Fully fit one candidate and keep it if it is the best of
        its kind so far."""
        fitted = huber_line_fit(
            values, weights, model_design(times, kind, onset, end, shape), noise
        )
        if fitted is None:
            return
        loss, base, amplitude = fitted
        if amplitude < min_amplitude:
            return
        score = loss + complexity[kind] * penalty
        if kind not in best_by_kind or score < best_by_kind[kind][0]:
            best_by_kind[kind] = (score, kind, onset, end, shape, base, amplitude)

    def evaluate_pool():
        """Fit every candidate currently in the pool, then clear it."""
        for key, rows in candidate_pool.items():
            for _, onset, end, shape in rows:
                fit_candidate(key[0], onset, end, shape)
        candidate_pool.clear()

    def midpoint(index):
        return (times[index - 1] + times[index]) / 2

    step_seeds, hinge_seeds = split_candidates(times, values, weights)
    for _, index in step_seeds:
        propose('step', midpoint(index))
    evaluate_pool()

    # A very clean step needs no further search: both halves flat,
    # the jump large, and almost no reading on the wrong side of the
    # cut.
    if 'step' in best_by_kind:
        step_model = best_by_kind['step']
        split = bisect.bisect_left(times, step_model[2])
        before = values[:split]
        after = values[split:]
        jump = step_model[6]
        if (
            len(before) >= 3
            and len(after) >= 3
            and jump >= max(0.07, 5 * noise)
            and max(mad_scale(before), mad_scale(after)) <= jump * 0.12
        ):
            half_before = len(before) // 2
            half_after = len(after) // 2
            if max(
                abs(mid_value(before[:half_before]) - mid_value(before[half_before:])),
                abs(mid_value(after[:half_after]) - mid_value(after[half_after:])),
            ) <= jump * 0.12:
                if (
                    sum(abs(item - step_model[5]) > jump * 0.25 for item in before) <= len(before) * 0.04
                    and sum(abs(item - step_model[5] - jump) > jump * 0.25 for item in after) <= len(after) * 0.04
                ):
                    if null_loss - step_model[0] > max(3 * penalty, 0.035 * null_loss):
                        return step_model

    stride = max(1, count // 48)
    grid_indices = sorted(
        set(range(2, count - 2, stride)) | {count - 3} | {max(2, index) for _, index in hinge_seeds}
    )
    for index in grid_indices:
        for exponent in (0.4, 0.7, 1.0, 1.5, 2.0, 3.0):
            propose('rise', midpoint(index), shape=exponent)
    evaluate_pool()

    if 'rise' in best_by_kind:
        split = bisect.bisect_left(times, best_by_kind['rise'][2])
        for neighbour in range(max(2, split - stride - 1), min(count - 2, split + stride + 2)):
            for exponent in (0.4, 0.7, 1.0, 1.5, 2.0, 3.0):
                propose('rise', midpoint(neighbour), shape=exponent)
        evaluate_pool()
        split = bisect.bisect_left(times, best_by_kind['rise'][2])
        nearby = sorted(
            set(max(2, min(count - 3, split + shift)) for shift in (-2 * stride, -stride, 0, stride))
            | {max(2, min(count - 3, index)) for _, index in hinge_seeds[:4]}
        )
        for neighbour in nearby:
            for knee in (0.25, 0.5, 0.75):
                for ratio in (0.12, 0.35, 3.0, 8.0):
                    propose('two', midpoint(neighbour), shape=(knee, ratio))
        evaluate_pool()

    # Rectangular gain: the gain of a step up inside [i, j) and back
    # down after it, computed from prefix sums in O(1) per interval.
    prefix_weight = [0.0]
    prefix_value = [0.0]
    for value, weight in zip(values, weights):
        prefix_weight.append(prefix_weight[-1] + weight)
        prefix_value.append(prefix_value[-1] + weight * value)

    def rectangle_gain(start, end):
        inside = prefix_weight[end] - prefix_weight[start]
        outside = total_weight - inside
        if inside <= 0 or outside <= 0:
            return -1.0
        inside_mean = (prefix_value[end] - prefix_value[start]) / inside
        outside_mean = (prefix_value[-1] - prefix_value[end] + prefix_value[start]) / outside
        if inside_mean > outside_mean:
            return inside * outside / total_weight * (inside_mean - outside_mean) ** 2
        return -1.0

    coarse_grid = sorted(set(range(2, count - 2, max(1, count // 48))) | {count - 3})
    intervals = heapq.nlargest(
        8,
        ((rectangle_gain(start, end), start, end) for start in coarse_grid for end in coarse_grid if end - start >= 3),
    )
    spike_threshold = median_value + max(0.055, 2.4 * noise)
    extra_intervals = [
        (rectangle_gain(start, end), start, end)
        for start, end, flag in runs_of([value > spike_threshold for value in values])
        if flag and end - start >= 3 and start >= 2 and end <= count - 2
    ]
    intervals += heapq.nlargest(8, extra_intervals)
    for _, start, end in intervals:
        for left in range(max(2, start - stride), min(count - 4, start + stride) + 1):
            for right in (max(left + 3, end - stride), end, min(count - 2, end + stride)):
                if left + 3 <= right <= count - 2:
                    onset = midpoint(left)
                    finish = midpoint(right)
                    first = bisect.bisect_left(times, onset)
                    last = bisect.bisect_right(times, finish)
                    if last - first < 3 or count - last + first < 2:
                        continue
                    gain = rectangle_gain(first, last)
                    if gain < 0:
                        continue
                    bucket = candidate_pool.setdefault(('box',), [])
                    bucket.append((gain, onset, finish, 1.0))
                    bucket.sort(key=lambda row: row[0], reverse=True)
                    del bucket[4:]
    evaluate_pool()

    if 'box' in best_by_kind:
        box_model = best_by_kind['box']
        start = bisect.bisect_left(times, box_model[2])
        end = bisect.bisect_left(times, box_model[3])
        step_size = max(stride, (end - start) // 3, 1)
        starts = sorted(set(max(2, min(count - 4, start + shift)) for shift in (-2 * step_size, -step_size, 0, step_size)))
        ends = sorted(set(max(4, min(count - 2, end + shift)) for shift in (-step_size, 0, step_size, 2 * step_size)))
        for left in starts:
            for right in ends:
                if right - left >= 3:
                    for shape in ((0.5, 0.5), (0.25, 0.75), (0.75, 0.25), (0.2, 0.2), (0.1, 0.5), (0.5, 0.1)):
                        propose('pulse', midpoint(left), midpoint(right), shape)
        evaluate_pool()

    if not best_by_kind:
        return None
    winner = min(best_by_kind.values(), key=lambda model: model[0])
    if null_loss - winner[0] < max(3 * penalty, 0.035 * null_loss):
        return None
    return winner


def nelder_mead(evaluate, seed, steps, iterations=60):
    """Minimise a function of a few variables by the Nelder-Mead
    simplex method.

    ``seed`` is the starting point, ``steps`` the initial simplex size
    in each coordinate.  The simplex is reflected, expanded,
    contracted or shrunk until the vertices agree to within 0.00005
    or the iteration budget is used up.  Returns the best vertex
    found.
    """
    dimension = len(seed)
    vertices = [tuple(seed)] + [
        tuple(value + (steps[index] if index == coordinate else 0) for index, value in enumerate(seed))
        for coordinate in range(dimension)
    ]
    for _ in range(iterations):
        vertices.sort(key=evaluate)
        best_vertex = vertices[0]
        worst_vertex = vertices[-1]
        if max(abs(first - second) for vertex in vertices[1:] for first, second in zip(best_vertex, vertex)) < 0.00005:
            break
        centroid = tuple(
            sum(vertex[index] for vertex in vertices[:-1]) / dimension for index in range(dimension)
        )
        reflected = tuple(2 * first - second for first, second in zip(centroid, worst_vertex))
        reflected_value = evaluate(reflected)
        if reflected_value < evaluate(best_vertex):
            expanded = tuple(3 * first - 2 * second for first, second in zip(centroid, worst_vertex))
            vertices[-1] = expanded if evaluate(expanded) < reflected_value else reflected
        elif reflected_value < evaluate(vertices[-2]):
            vertices[-1] = reflected
        else:
            contracted = tuple(
                (first + second) / 2
                for first, second in zip(centroid, reflected if reflected_value < evaluate(worst_vertex) else worst_vertex)
            )
            if evaluate(contracted) < min(reflected_value, evaluate(worst_vertex)):
                vertices[-1] = contracted
            else:
                vertices = [best_vertex] + [
                    tuple((first + second) / 2 for first, second in zip(best_vertex, vertex))
                    for vertex in vertices[1:]
                ]
    return min(vertices, key=evaluate)


def refine_spike_start(times, values, model, noise):
    """Refine the onset of a spike (box or pulse) model.

    The pulse is re-fitted as a trapezoid (and, as an alternative, as
    a triangle) whose four corners are optimised by the simplex
    method from several starting points.  The triangular fit carries
    no extra complexity penalty, the trapezoid one carries a small
    penalty for its extra corner.  Returns the best onset found, in
    days.
    """
    _, _, onset, finish, shape, _, _ = model
    origin = times[0]
    span = times[-1] - origin
    if len(times) <= 1600:
        binned_times = times
        binned_values = values
        weights = [1.0] * len(times)
    else:
        binned_times, binned_values, weights = bin_series(times, values, 1024)
    normalised = [(moment - origin) / span for moment in binned_times]
    sigma = noise_from_diffs(binned_values)
    start = (onset - origin) / span
    end = (finish - origin) / span
    width = end - start
    best = (float('inf'), onset)
    cache = {}
    for triangular in (True, False):
        def loss(corners, triangular=triangular):
            if triangular:
                left, peak, right = corners
                second_peak = peak
            else:
                left, peak, second_peak, right = corners
            if not 0 <= left < peak <= second_peak < right <= 1:
                return float('inf')
            if peak - left < 0.001 or right - second_peak < 0.001:
                return float('inf')
            key = (triangular, tuple(round(item, 9) for item in corners))
            if key not in cache:
                design = [
                    max(0, min(1, (moment - left) / (peak - left), (right - moment) / (right - second_peak)))
                    for moment in normalised
                ]
                fitted = huber_line_fit(binned_values, weights, design, sigma)
                if fitted:
                    extra = 0 if triangular else sigma * sigma * math.log(max(8, sum(weights)))
                    cache[key] = fitted[0] + extra
                else:
                    cache[key] = float('inf')
            return cache[key]

        starting = []
        first_peak = start + width * shape[0]
        second_peak = end - width * shape[1]
        if triangular:
            starting.append((start, (first_peak + second_peak) / 2, end))
        else:
            starting.append((start, first_peak, second_peak, end))
        for left in (max(0, start - width * 0.12), start, min(end - 0.005, start + width * 0.08)):
            for fraction in (0.25, 0.5, 0.75):
                if triangular:
                    starting.append((left, left + (end - left) * fraction, end))
                else:
                    starting.append(
                        (
                            left,
                            left + (end - left) * fraction * 0.75,
                            left + (end - left) * (0.25 + fraction * 0.75),
                            end,
                        )
                    )
        starting.sort(key=loss)
        step_size = max(0.003, width * 0.07)
        refined = nelder_mead(loss, starting[0], [step_size] * len(starting[0]), 65)
        score = loss(refined)
        if score < best[0]:
            best = (score, origin + refined[0] * span)
    return best[1]


def log_space_line_fit(values, weights, design, noise, raw_values, initial_weights=None):
    """Fit ``raw = intercept + slope * design`` in log space.

    The raw values are related to the log-space values by a power of
    ten, so the regression is weighted by one over the square of the
    predicted raw value (which turns a log-space residual into a
    relative one).  Two passes are made: the first fit reweights the
    points by a Huber factor on the log residual, the second fit uses
    those weights.  The returned loss is the Huber loss of the final
    fit's log residuals, weighted by the ORIGINAL weights passed in.
    Returns None when the design has no variance or the fit is not
    positive.
    """
    working_weights = (
        initial_weights
        if initial_weights is not None
        else [weight / max(value * value, 1e-24) for weight, value in zip(weights, raw_values)]
    )
    huber_limit = max(0.035, 2.5 * noise)
    residuals = []
    for _ in range(2):
        total_weight = sum_x = sum_y = sum_xx = sum_xy = 0.0
        for weight, raw, basis_value in zip(working_weights, raw_values, design):
            weighted_x = weight * basis_value
            total_weight += weight
            sum_x += weighted_x
            sum_y += weight * raw
            sum_xx += weighted_x * basis_value
            sum_xy += weighted_x * raw
        denominator = sum_xx - sum_x * sum_x / total_weight
        if denominator <= 1e-15:
            return None
        slope = (sum_xy - sum_x * sum_y / total_weight) / denominator
        intercept = (sum_y - slope * sum_x) / total_weight
        if slope <= 0 or intercept <= 0:
            return None
        predicted = [intercept + slope * basis_value for basis_value in design]
        residuals = [abs(math.log10(raw / prediction)) for raw, prediction in zip(raw_values, predicted)]
        if _ == 0:
            working_weights = [
                weight / max(prediction * prediction, 1e-24) * (huber_limit / residual if residual > huber_limit else 1.0)
                for weight, prediction, residual in zip(weights, predicted, residuals)
            ]
    return sum(
        weight * (residual * residual if residual <= huber_limit else huber_limit * (2 * residual - huber_limit))
        for weight, residual in zip(weights, residuals)
    )


def refine_rise_ramp(times, values, model, noise):
    """Refine a rise onset by fitting a power-law ramp directly.

    The onset and the exponent are optimised together by the simplex
    method, in two domains: the log-space values (where a rise is a
    straight line) and the original-space values (where the same rise
    is fitted through a log-space loss).  Each domain carries a small
    complexity penalty, and a golden-section search over the onset is
    run for the exponents 0.5, 1 and 2 as well.  Returns the best
    onset found, in days.
    """
    _, _, onset, _, exponent, _, amplitude = model
    span = times[-1] - times[0]
    origin = times[0]
    count = len(times)
    if count <= 1600:
        normalised = [(moment - origin) / span for moment in times]
        binned_values = values
        weights = [1.0] * count
    else:
        width = span / 1024
        groups = defaultdict(list)
        for moment, value in zip(times, values):
            groups[min(1023, int((moment - origin) / width))].append((moment, value))
        normalised = []
        binned_values = []
        weights = []
        typical = mid_value([len(group) for group in groups.values()])
        cap = max(2, typical * 3)
        for group in groups.values():
            normalised.append((sum(moment for moment, _ in group) / len(group) - origin) / span)
            group_values = [value for _, value in group]
            centre = mid_value(group_values)
            tolerance = max(0.025, 4 * mad_scale(group_values, centre))
            binned_values.append(
                sum(max(centre - tolerance, min(centre + tolerance, value)) for value in group_values) / len(group_values)
            )
            weights.append(min(cap, len(group)) / max(1, typical))
    sigma = noise_from_diffs(binned_values)
    penalty = max(sigma, 0.006) ** 2
    centre = mid_value(binned_values)
    raw_values = [10 ** max(-12, min(12, value - centre)) for value in binned_values]
    initial_weights = [weight / max(value * value, 1e-24) for weight, value in zip(weights, raw_values)]
    cache = {}

    def score(candidate, in_log_space):
        onset_fraction, exponent_value = candidate
        if not 0 <= onset_fraction < 0.98 or not 0.22 <= exponent_value <= 4:
            return float('inf')
        key = (in_log_space, round(onset_fraction, 10), round(exponent_value, 8))
        if key not in cache:
            inverse = 1 / (1 - onset_fraction)
            design = [
                ((moment - onset_fraction) * inverse) ** exponent_value if moment > onset_fraction else 0.0
                for moment in normalised
            ]
            if in_log_space:
                loss = log_space_line_fit(binned_values, weights, design, sigma, raw_values, initial_weights)
            else:
                fitted = huber_line_fit(binned_values, weights, design, sigma)
                loss = fitted[0] if fitted else None
            if loss is not None:
                cache[key] = loss + 0.5 * penalty * math.log(exponent_value) ** 2
            else:
                cache[key] = float('inf')
        return cache[key]

    start_fraction = (onset - origin) / span
    half_height = start_fraction + (1 - start_fraction) * 0.5 ** (1 / exponent)
    seeds = [(start_fraction, exponent)]
    for exponent_value in (0.4, 0.7, 1.0, 1.5, 2.0, 3.0):
        half_point = 0.5 ** (1 / exponent_value)
        seeds.append((min(0.97, max(0, (half_height - half_point) / (1 - half_point))), exponent_value))
    best = (float('inf'), start_fraction)
    domains = (False, True) if amplitude >= 0.12 else (False,)
    for in_log_space in domains:
        def evaluate(candidate, in_log_space=in_log_space):
            return score(candidate, in_log_space)

        seed = min(seeds, key=evaluate)
        refined = nelder_mead(evaluate, seed, (0.025, 0.18), 36)
        complexity = penalty * math.log(max(8, sum(weights)))
        domain_cost = penalty * 4 if in_log_space else 0
        loss = evaluate(refined) + complexity + domain_cost
        if loss < best[0]:
            best = (loss, refined[0])
        exponents = (0.5, 1.0, 2.0) if count >= 1000 or (count < 200 and span >= 120) else ()
        for exponent_value in exponents:
            candidates = [(index / 12, exponent_value) for index in range(12)]
            candidates += [(seed[0], exponent_value), (refined[0], exponent_value)]
            best_onset = min(candidates, key=evaluate)[0]
            low = max(0.0, best_onset - 0.10)
            high = min(0.979, best_onset + 0.10)
            golden = (math.sqrt(5) - 1) / 2
            upper = high - golden * (high - low)
            lower = low + golden * (high - low)
            upper_value = evaluate((upper, exponent_value))
            lower_value = evaluate((lower, exponent_value))
            for _ in range(14):
                if upper_value < lower_value:
                    high, lower, lower_value = lower, upper, upper_value
                    upper = high - golden * (high - low)
                    upper_value = evaluate((upper, exponent_value))
                else:
                    low, upper, upper_value = upper, lower, lower_value
                    lower = low + golden * (high - low)
                    lower_value = evaluate((lower, exponent_value))
            middle = (low + high) / 2
            loss = evaluate((middle, exponent_value)) + domain_cost
            if loss < best[0]:
                best = (loss, middle)
    return origin + best[1] * span


def refine_two_stage(times, values, model, noise, check_only=False):
    """Refine the onset of a two-stage (or strongly curved) rise.

    The two-stage model is two hinges: a first slope starting at the
    onset and a second slope starting later.  Their positions are
    optimised over a coarse grid and then by the simplex method, using
    suffix sums so each candidate score is O(1).  With ``check_only``,
    the two-stage fit is only accepted when it really beats a plain
    rise fit (used to decide whether a curved rise is genuine); the
    function then returns None instead of the onset.
    """
    binned_times, binned_values, weights = bin_series(times, values, 512)
    origin = binned_times[0]
    span = binned_times[-1] - origin
    if span <= 0:
        return None if check_only else model[2]
    normalised = [(moment - origin) / span for moment in binned_times]
    total_weight = sum(weights)
    mean_value = sum(weight * value for weight, value in zip(weights, binned_values)) / total_weight
    centred = [value - mean_value for value in binned_values]
    total_variance = sum(weight * value * value for weight, value in zip(weights, centred))
    suffix_sums = [(0.0, 0.0, 0.0, 0.0, 0.0)]
    for coordinate, value, weight in reversed(list(zip(normalised, centred, weights))):
        prev_weight, prev_x, prev_xx, prev_y, prev_xy = suffix_sums[-1]
        suffix_sums.append(
            (
                prev_weight + weight,
                prev_x + weight * coordinate,
                prev_xx + weight * coordinate * coordinate,
                prev_y + weight * value,
                prev_xy + weight * coordinate * value,
            )
        )
    suffix_sums.reverse()

    def suffix_stats(cut):
        """Return the centred moments of the suffix after ``cut``,
        plus the raw suffix sums."""
        weight, sum_x, sum_xx, sum_y, sum_xy = suffix_sums[bisect.bisect_right(normalised, cut)]
        return (
            sum_x - cut * weight,
            sum_xx - 2 * cut * sum_x + cut * cut * weight,
            sum_xy - cut * sum_y,
            weight,
            sum_x,
            sum_xx,
        )

    def two_stage_loss(first_cut, second_cut):
        if not 0 <= first_cut < second_cut < 0.98 or second_cut - first_cut < 0.015:
            return float('inf')
        first_a, first_aa, first_ay, _, _, _ = suffix_stats(first_cut)
        second_a, second_bb, second_by, suffix_w, suffix_x, suffix_xx = suffix_stats(second_cut)
        cross = suffix_xx - (first_cut + second_cut) * suffix_x + first_cut * second_cut * suffix_w - first_a * second_a / total_weight
        first_aa -= first_a * first_a / total_weight
        second_bb -= second_a * second_a / total_weight
        denominator = first_aa * second_bb - cross * cross
        if denominator <= 1e-12:
            return float('inf')
        first_slope = (first_ay * second_bb - second_by * cross) / denominator
        second_slope = (second_by * first_aa - first_ay * cross) / denominator
        if first_slope <= 0 or first_slope + second_slope <= 0:
            return float('inf')
        if check_only and abs(second_slope) < 0.35 * max(first_slope, first_slope + second_slope):
            return float('inf')
        return max(0.0, total_variance - first_slope * first_ay - second_slope * second_by)

    seed = max(0.0, (model[2] - origin) / span)
    knee = seed + (1 - seed) * (model[4][0] if model[1] == 'two' else 0.5)
    grid = sorted(set([index / 32 for index in range(32)] + [seed, knee]))
    best = min(
        ((two_stage_loss(first, second), first, second) for first in grid for second in grid if second > first),
        default=(float('inf'), seed, knee),
    )
    if not math.isfinite(best[0]):
        return None if check_only else model[2]
    refined = nelder_mead(lambda point: two_stage_loss(*point), best[1:], (0.02, 0.02), 45)
    if check_only:
        design = model_design(binned_times, 'rise', model[2], shape=model[4])
        fitted = huber_line_fit(binned_values, weights, design, noise)
        loss = two_stage_loss(*refined)
        if not fitted or loss > 0.18 * fitted[0]:
            return None
        if fitted[0] - loss < 8 * noise * noise * math.log(max(8, total_weight)):
            return None
    return origin + refined[0] * span


def first_refine_onset(times, values, model, noise, off_intervals=()):
    """First refinement of a model's onset, dispatching by model
    kind.

    Two-stage models go to the two-stage fitter.  A steep rise in a
    quiet series is first checked against the two-stage fitter.  A
    rise in a long or quiet series goes to the ramp fitter.  Steps and
    boxes are refined by scanning for the first crossing of the
    mid-level near the onset.  Pulses go to the pulse fitter.
    Anything else is refined by a grid search over nearby onsets (and
    nearby exponents for rises), followed by two rounds of local
    zooming.
    """
    _, kind, onset, end, shape, base, amplitude = model
    if kind == 'two':
        return refine_two_stage(times, values, model, noise)
    if kind == 'rise' and noise <= 0.009 and model[4] >= 1.5:
        two_stage = refine_two_stage(times, values, model, noise, True)
        if two_stage is not None:
            return two_stage
    if kind == 'rise' and (len(times) >= 200 or noise < 0.012 or times[-1] - times[0] >= 120):
        return refine_rise_ramp(times, values, model, noise)
    if kind in ('step', 'box'):
        mid_level = base + amplitude / 2
        split = bisect.bisect_left(times, onset)
        radius = max(4, min(256, len(times) // 20))
        crossings = []
        for index in range(max(1, split - radius), min(len(times) - 2, split + radius) + 1):
            left = values[max(0, index - 3):index]
            right = values[index:index + 3]
            if mid_value(left) < mid_level <= mid_value(right) and values[index] >= mid_level:
                crossings.append(index)
        if crossings:
            chosen = min(crossings, key=lambda index: abs((times[index - 1] + times[index]) / 2 - onset))
            if any(times[chosen - 1] <= start and finish <= times[chosen] for start, finish in off_intervals):
                return times[chosen]
            return (times[chosen - 1] + times[chosen]) / 2
        return onset
    if kind == 'pulse':
        return refine_spike_start(times, values, model, noise)

    binned_times, binned_values, weights = bin_series(
        times, values, 1536 if kind in ('rise', 'two') and len(times) >= 10000 else 768
    )
    span = times[-1] - times[0]
    radius = max(2.0, span / 45)
    low = max(times[0], onset - radius)
    high = min(times[-1], onset + radius)
    grid = [low + (high - low) * index / 32 for index in range(33)] + [onset]
    best = (float('inf'), onset)
    exponents = [shape]
    if kind == 'rise':
        exponents = sorted(set([shape, max(0.25, shape - 0.2), shape + 0.2]))
    best_exponent = shape
    exponent_penalty = max(noise, 0.006) ** 2 * math.log(max(8, sum(weights)))
    for candidate in grid:
        if candidate >= times[-1] or (end is not None and candidate >= end):
            continue
        for exponent_value in exponents:
            fitted = huber_line_fit(
                binned_values, weights, model_design(binned_times, kind, candidate, end, exponent_value), noise
            )
            score = fitted[0] + (exponent_penalty if exponent_value != shape else 0.0) if fitted else float('inf')
            if fitted and fitted[2] >= max(0.025, noise) and score < best[0]:
                best = (score, candidate)
                best_exponent = exponent_value
    scale = (high - low) / 32
    for _ in range(2):
        centre = best[1]
        for candidate in (centre + scale * shift / 4 for shift in range(-4, 5)):
            if times[0] <= candidate < times[-1]:
                fitted = huber_line_fit(
                    binned_values, weights, model_design(binned_times, kind, candidate, end, best_exponent), noise
                )
                score = fitted[0] + (exponent_penalty if best_exponent != shape else 0.0) if fitted else float('inf')
                if fitted and score < best[0]:
                    best = (score, candidate)
        scale *= 0.25
    return best[1]


def extrapolate_rise_start(times, values, model, noise, current_onset):
    """Extrapolate a slow rise's onset back to the baseline.

    The fitted ramp is extrapolated backwards until it meets the
    baseline level.  This corrects the lag of a threshold-crossing
    onset on a shallow slope, but the extrapolation is only trusted
    when the extrapolated shape is close to the model's shape and the
    loss is not much worse than the loss at the current onset; in
    that case the extrapolated onset is returned, otherwise the
    current one is kept.
    """
    count = len(times)
    span = times[-1] - times[0]
    origin = times[0]
    if count < 35 or span > 730 or count > 1600 or noise < 0.012:
        return current_onset
    if model[1] != 'rise':
        return current_onset
    normalised = [(moment - origin) / span for moment in times]
    unit_weights = [1.0] * count
    amplitude = model[6]
    sigma = noise_from_diffs(values)
    penalty = max(sigma, 0.006) ** 2 * math.log(count)
    centre = mid_value(values)
    raw_values = [10 ** max(-12, min(12, value - centre)) for value in values]
    inverse_weights = [1 / max(value * value, 1e-24) for value in raw_values]

    def score(onset_fraction, exponent_value, in_log_space):
        if not 0.035 <= onset_fraction <= 0.88:
            return float('inf')
        design = [
            ((moment - onset_fraction) / (1 - onset_fraction)) ** exponent_value
            if moment > onset_fraction else 0.0
            for moment in normalised
        ]
        if in_log_space:
            loss = log_space_line_fit(values, unit_weights, design, sigma, raw_values, inverse_weights)
            return loss if loss is not None else float('inf')
        fitted = huber_line_fit(values, unit_weights, design, sigma)
        return fitted[0] if fitted else float('inf')

    def minimise_for(exponent_value, in_log_space):
        grid = [index / 32 for index in range(2, 29)] + [(current_onset - origin) / span]
        best_onset = min(grid, key=lambda fraction: score(fraction, exponent_value, in_log_space))
        low = max(0.035, best_onset - 0.05)
        high = min(0.88, best_onset + 0.05)
        if low >= high:
            return float('inf'), best_onset
        golden = 0.6180339887498949
        upper = high - golden * (high - low)
        lower = low + golden * (high - low)
        upper_value = score(upper, exponent_value, in_log_space)
        lower_value = score(lower, exponent_value, in_log_space)
        for _ in range(15):
            if upper_value < lower_value:
                high, lower, lower_value = lower, upper, upper_value
                upper = high - golden * (high - low)
                upper_value = score(upper, exponent_value, in_log_space)
            else:
                low, upper, upper_value = upper, lower, lower_value
                lower = low + golden * (high - low)
                lower_value = score(lower, exponent_value, in_log_space)
        best_onset = (low + high) / 2
        return score(best_onset, exponent_value, in_log_space), best_onset

    candidates = []
    for in_log_space in (False, True):
        for exponent_value in (0.5, 1.0, 2.0):
            loss, onset_fraction = minimise_for(exponent_value, in_log_space)
            candidates.append((loss + (2 * sigma * sigma if in_log_space else 0), onset_fraction, exponent_value, in_log_space))
    best_loss, best_fraction, best_exponent, _ = min(candidates)

    current_fraction = (current_onset - origin) / span
    flexible = min(
        score(current_fraction, exponent_value, in_log_space) + (2 * sigma * sigma if in_log_space else 0)
        for exponent_value in (0.4, 0.5, 0.7, 1.0, 1.3, 1.5, 2.0, 2.5, 3.0, model[4])
        for in_log_space in (False, True)
    )
    if (
        abs(math.log(best_exponent)) > abs(math.log(model[4])) + 0.05
        and best_exponent != 1.0
        and best_loss > flexible - penalty
    ):
        return current_onset
    if best_loss <= flexible + penalty * 0.5 and (
        abs(math.log(best_exponent / model[4])) <= 0.42 or best_loss < flexible - penalty
    ):
        return origin + best_fraction * span
    return current_onset


def quick_log_fit(weights, design, noise, raw_values, initial_weights):
    """Fast log-space line fit, mirroring :func:`log_space_line_fit`
    but in a single pass with an explicit Huber reweighting.

    The first fit uses ``initial_weights``; the second pass reweights
    each point by the inverse square of its predicted raw value times
    a Huber factor on the log residual.  The returned loss is the
    Huber loss of the final fit's log residuals under the original
    weights.  Returns None when the design has no variance or the fit
    is not positive.
    """
    huber_limit = max(0.035, 2.5 * noise)
    total_weight = sum_x = sum_y = sum_xx = sum_xy = 0.0
    for weight, raw, basis_value in zip(initial_weights, raw_values, design):
        weighted_x = weight * basis_value
        total_weight += weight
        sum_x += weighted_x
        sum_y += weight * raw
        sum_xx += weighted_x * basis_value
        sum_xy += weighted_x * raw
    denominator = sum_xx - sum_x * sum_x / total_weight
    if denominator <= 1e-15:
        return None
    slope = (sum_xy - sum_x * sum_y / total_weight) / denominator
    intercept = (sum_y - slope * sum_x) / total_weight
    if slope <= 0.0 or intercept <= 0.0:
        return None
    total_weight = sum_x = sum_y = sum_xx = sum_xy = 0.0
    for base_weight, raw, basis_value in zip(weights, raw_values, design):
        predicted = intercept + slope * basis_value
        residual = abs(math.log10(raw / predicted))
        weight = base_weight / max(predicted * predicted, 1e-24) * (huber_limit / residual if residual > huber_limit else 1.0)
        weighted_x = weight * basis_value
        total_weight += weight
        sum_x += weighted_x
        sum_y += weight * raw
        sum_xx += weighted_x * basis_value
        sum_xy += weighted_x * raw
    denominator = sum_xx - sum_x * sum_x / total_weight
    if denominator > 1e-15:
        refined_slope = (sum_xy - sum_x * sum_y / total_weight) / denominator
        refined_intercept = (sum_y - refined_slope * sum_x) / total_weight
        if refined_slope > 0.0 and refined_intercept > 0.0:
            slope, intercept = refined_slope, refined_intercept
    loss = 0.0
    for base_weight, raw, basis_value in zip(weights, raw_values, design):
        residual = abs(math.log10(raw / (intercept + slope * basis_value)))
        if residual <= huber_limit:
            loss += base_weight * residual * residual
        else:
            loss += base_weight * huber_limit * (2.0 * residual - huber_limit)
    return loss


def quick_ramp_fit(times, values, model):
    """Fast ramp fit for a rise onset, used when the shape is close
    to linear (exponent between 0.7 and 1.0).

    The onset and exponent are optimised together by the simplex
    method, with a golden-section search over the onset for the
    exponents 0.5, 1 and 2 as well, in both the log-space and the
    linear domain.  Returns the best onset found, in days.
    """
    _, _, onset, _, exponent, _, amplitude = model
    start_time = times[0]
    span = times[-1] - start_time
    count = len(times)
    bin_limit = 320 if count > 10000 else 384
    if count <= bin_limit:
        normalised = [(moment - start_time) / span for moment in times]
        binned_values = values
        weights = [1.0] * count
    else:
        binned_times, binned_values, weights = bin_series(times, values, bin_limit)
        normalised = [(moment - start_time) / span for moment in binned_times]
    sigma = noise_from_diffs(binned_values)
    penalty = max(sigma, 0.006) ** 2
    centre = mid_value(binned_values)
    raw_values = [10.0 ** max(-12.0, min(12.0, value - centre)) for value in binned_values]
    initial_weights = [weight / max(value * value, 1e-24) for weight, value in zip(weights, raw_values)]
    cache = {}

    def score(candidate, in_log_space):
        onset_fraction, exponent_value = candidate
        if not (0.0 <= onset_fraction < 0.98 and 0.22 <= exponent_value <= 4.0):
            return float('inf')
        key = (in_log_space, round(onset_fraction, 7), round(exponent_value, 5))
        if key not in cache:
            inverse = 1.0 / (1.0 - onset_fraction)
            design = [
                ((moment - onset_fraction) * inverse) ** exponent_value if moment > onset_fraction else 0.0
                for moment in normalised
            ]
            if in_log_space:
                loss = quick_log_fit(weights, design, sigma, raw_values, initial_weights)
            else:
                fitted = huber_line_fit(binned_values, weights, design, sigma)
                loss = fitted[0] if fitted else None
            if loss is not None:
                cache[key] = loss + 0.5 * penalty * math.log(exponent_value) ** 2
            else:
                cache[key] = float('inf')
        return cache[key]

    start_fraction = (onset - start_time) / span
    half_height = start_fraction + (1.0 - start_fraction) * (0.5 ** (1.0 / exponent))
    seeds = [(start_fraction, exponent)]
    for exponent_value in (0.4, 0.7, 1.0, 1.5, 2.0, 3.0):
        half_point = 0.5 ** (1.0 / exponent_value)
        seeds.append(
            (min(0.97, max(0.0, (half_height - half_point) / (1.0 - half_point))), exponent_value)
        )
    best = (float('inf'), start_fraction)
    complexity = penalty * math.log(max(8.0, sum(weights)))
    golden = 0.6180339887498949
    domains = (False, True) if amplitude >= 0.08 else (False,)
    for in_log_space in domains:
        def evaluate(candidate, in_log_space=in_log_space):
            return score(candidate, in_log_space)

        seed = min(seeds, key=evaluate)
        refined = nelder_mead(evaluate, seed, (0.025, 0.18), 28)
        domain_cost = 1.0 * penalty if in_log_space else 0.0
        loss = evaluate(refined) + complexity + domain_cost
        if loss < best[0]:
            best = (loss, refined[0])
        exponents = (1.0,) if in_log_space else (0.5, 1.0, 2.0)
        for exponent_value in exponents:
            best_onset = min(
                [(index / 12.0, exponent_value) for index in range(12)]
                + [(seed[0], exponent_value), (refined[0], exponent_value)],
                key=evaluate,
            )[0]
            low = max(0.0, best_onset - 0.10)
            high = min(0.979, best_onset + 0.10)
            upper = high - golden * (high - low)
            lower = low + golden * (high - low)
            upper_value = evaluate((upper, exponent_value))
            lower_value = evaluate((lower, exponent_value))
            for _ in range(11):
                if upper_value < lower_value:
                    high, lower, lower_value = lower, upper, upper_value
                    upper = high - golden * (high - low)
                    upper_value = evaluate((upper, exponent_value))
                else:
                    low, upper, upper_value = upper, lower, lower_value
                    lower = low + golden * (high - low)
                    lower_value = evaluate((lower, exponent_value))
            middle = 0.5 * (low + high)
            loss = evaluate((middle, exponent_value)) + domain_cost
            if loss < best[0]:
                best = (loss, middle)
    return start_time + best[1] * span


def pick_onset_candidate(times, values, early_onset, late_onset, amplitude):
    """Choose between an early (extrapolated) onset and a later one.

    When the two onsets are close, or there is too little data before
    them, the early one is kept.  Otherwise both onsets are scored by
    fitting a constant-plus-ramp model on the data up to 30% past the
    late onset, over several exponents; the late onset is returned
    only when the early one is materially worse by that score.
    """
    if late_onset - early_onset <= 4:
        return early_onset
    early_index = bisect.bisect_left(times, early_onset)
    late_index = bisect.bisect_left(times, late_onset)
    if early_index < 8 or late_index - early_index < 5 or amplitude < 0.15:
        return early_onset
    baseline = mid_value(values[:early_index])
    sigma = max(0.006, mad_scale(values[:early_index], baseline))
    cut = bisect.bisect_right(times, late_onset + 0.30 * (times[-1] - late_onset))
    if cut - late_index < 5:
        return early_onset
    window_times = times[:cut]
    window_values = values[:cut]
    huber_limit = max(0.025, 2.5 * sigma)

    def anchored_loss(onset, exponent_value):
        design = [
            max(0, (moment - onset) / (window_times[-1] - onset)) ** exponent_value
            for moment in window_times
        ]
        total = sum(item * item for item in design)
        if total < 1e-9:
            return float('inf')
        fitted_amplitude = max(
            0, sum(item * (value - baseline) for item, value in zip(design, window_values)) / total
        )
        for _ in range(2):
            numerator = denominator = 0.0
            for item, value in zip(design, window_values):
                residual = abs(value - baseline - fitted_amplitude * item)
                weight = min(1.0, huber_limit / max(residual, 1e-12))
                numerator += weight * item * (value - baseline)
                denominator += weight * item * item
            fitted_amplitude = max(0.0, numerator / max(denominator, 1e-12))
        return sum(
            residual * residual if residual <= huber_limit else huber_limit * (2 * residual - huber_limit)
            for residual in (abs(value - baseline - fitted_amplitude * item) for item, value in zip(design, window_values))
        )

    exponents = (0.5, 0.7, 1.0, 1.5, 2.0, 2.7)
    early_loss = min(anchored_loss(early_onset, exponent_value) for exponent_value in exponents)
    late_loss = min(anchored_loss(late_onset, exponent_value) for exponent_value in exponents)
    if early_loss - late_loss > max(3 * sigma * sigma, 0.08 * early_loss):
        return late_onset
    return early_onset


def settle_onset(times, values, model, noise, off_intervals=()):
    """Refine a model's onset to its final value, in days.

    For a near-linear rise in a series of moderate size, the fast
    ramp fit is tried first and cross-checked against the ordinary
    first refinement: when the ramp fit is far earlier than the
    ordinary onset and the amplitude is large, the ordinary onset is
    kept; the two are otherwise reconciled by
    :func:`pick_onset_candidate`.  A large-amplitude rise outside
    that shape range goes straight to the first refinement.  Every
    other model is refined once and then extrapolated, with the
    extrapolation rejected when it moves the onset too far back for a
    large-amplitude, sub-linear rise.  Note there is deliberately no
    blanket cap on how far the onset may move: the choice is made
    from the shape of the data.
    """
    if model[1] == 'rise' and 35 <= len(times) <= 1600 and times[-1] - times[0] <= 730:
        shape, amplitude = model[4], model[6]
        if 0.7 <= shape <= 1.0:
            ramp_onset = quick_ramp_fit(times, values, model)
            ordinary_onset = first_refine_onset(times, values, model, noise, off_intervals)
            if shape < 1.0 and amplitude >= 0.6 and ordinary_onset - ramp_onset > max(4.0, 0.12 * (times[-1] - times[0])):
                return ordinary_onset
            return pick_onset_candidate(times, values, ramp_onset, ordinary_onset, amplitude)
        if amplitude >= 0.6:
            return first_refine_onset(times, values, model, noise, off_intervals)
    onset = first_refine_onset(times, values, model, noise, off_intervals)
    extrapolated = extrapolate_rise_start(times, values, model, noise, onset)
    if (
        model[1] == 'rise'
        and model[4] < 1.0
        and model[6] >= 0.6
        and onset - extrapolated > max(4.0, 0.12 * (times[-1] - times[0]))
    ):
        return onset
    return extrapolated


def find_edge_step(times, values):
    """Detect a step that sits very near the start or the end of the
    series, where the general model search has too little data on one
    side to see it.  A candidate split is accepted when the two sides
    are flat, the jump is large, almost no reading sits on the wrong
    side of the mid-level, and the readings immediately around the
    split are all on the correct side.  Returns the split time or
    None.

    Confirmation gate (Patch D, anchor 1): a step is only a confirmed
    change when at least six readings precede it spanning at least
    ten days, so splits before the sixth reading are never tried and
    any split whose preceding readings span less than ten days is
    skipped.
    """
    count = len(times)
    if count < 15:
        return None
    for split in list(range(6, min(12, count - 6))) + list(range(max(6, count - 12), count - 5)):
        if times[split - 1] - times[0] < 10.0:
            continue
        if mid_value(values[split:split + 4]) - mid_value(values[max(0, split - 3):split]) < 0.055:
            continue
        before_level = mid_value(values[:split])
        after_level = mid_value(values[split:])
        jump = after_level - before_level
        if jump < max(0.055, 5 * mad_scale(values[:split], before_level), 5 * mad_scale(values[split:], after_level)):
            continue
        cut = (before_level + after_level) / 2
        if sum(value >= cut for value in values[:split]) > max(0, split // 20):
            continue
        if sum(value < cut for value in values[split:]) > max(0, (count - split) // 20):
            continue
        if not all(value < cut for value in values[max(0, split - 3):split]):
            continue
        if not all(value >= cut for value in values[split:split + min(4, count - split)]):
            continue
        first_half = max(1, split // 2)
        if abs(mid_value(values[:first_half]) - mid_value(values[first_half:split])) > jump * 0.2:
            continue
        middle = split + (count - split) // 2
        if abs(mid_value(values[split:middle]) - mid_value(values[middle:])) > jump * 0.2:
            continue
        return (times[split - 1] + times[split]) / 2
    return None


def find_abrupt_step(times, values, weights, noise, late_model=None):
    """Detect a clear abrupt step from the candidate split points.

    Without ``late_model`` this accepts any large, clean step.  With
    ``late_model`` (a rise or two-stage model that the search
    preferred) it only accepts a step in the last quarter of the
    series, with a modest amplitude, whose step fit is almost as good
    as the late model's loss.  Returns a model tuple in the same
    format as the search, or None.
    """
    count = len(values)
    if count < 9:
        return None
    step_seeds, _ = split_candidates(times, values, weights)
    for _, split in step_seeds:
        if split < 4 or count - split < 4:
            continue
        before = values[:split]
        after = values[split:]
        before_level = mid_value(before)
        after_level = mid_value(after)
        jump = after_level - before_level
        if late_model is not None:
            if (
                times[split] < times[0] + 0.75 * (times[-1] - times[0])
                or not 0.06 <= jump <= 0.18
                or jump < 2 * noise
                or count - split < 5
            ):
                continue
        elif jump < max(0.045, 2.5 * noise):
            continue
        window = min(6, max(3, min(split, count - split) // 3))
        local_jump = mid_value(after[:window]) - mid_value(before[-window:])
        edge_jump = mid_value(after[:2]) - mid_value(before[-2:])
        if late_model is None:
            if local_jump < 0.60 * jump or edge_jump < 0.65 * jump:
                continue
        elif max(local_jump, edge_jump) < 0.65 * jump or min(local_jump, edge_jump) < 0.35 * jump:
            continue
        flatness_limit = max(
            0.016, (0.35 if late_model is not None else 0.24) * jump, noise
        )
        if max(
            abs(mid_value(before[:split // 2]) - mid_value(before[split // 2:])),
            abs(mid_value(after[:len(after) // 2]) - mid_value(after[len(after) // 2:])),
        ) > flatness_limit:
            continue
        spread_limit = max(0.022, (0.48 if late_model is not None else 0.30) * jump)
        if max(mad_scale(before, before_level), mad_scale(after, after_level)) > spread_limit:
            continue
        cut = (before_level + after_level) / 2
        allowed = 0.20 if late_model is not None else 0.10
        if sum(value >= cut for value in before) > max(1, allowed * split):
            continue
        if sum(value < cut for value in after) > max(1, allowed * (count - split)):
            continue
        if late_model is not None:
            fitted = huber_line_fit(
                values, weights, [float(index >= split) for index in range(count)], noise
            )
            if fitted is None:
                continue
            if fitted[0] + 3 * max(noise, 0.009) ** 2 * math.log(max(8, sum(weights))) > 1.06 * late_model[0]:
                continue
        return (0.0, 'step', (times[split - 1] + times[split]) / 2, None, 1.0, before_level, jump)
    return None


def refine_step_in_window(times, values, approx_time, low_level, high_level, off_intervals=()):
    """Refine a step onset from the raw readings around it.

    The readings in a window around the approximate onset are clipped
    to a band around the two levels, and the split that maximises the
    between-group variance (equivalently, the reduction in total
    variance) is chosen.  Returns ``(onset, low_level, high_level)``.
    """
    count = len(times)
    span = max(times[-1] - times[0], 1.0)
    radius = max(5.0, min(20.0, 0.12 * span))
    low = bisect.bisect_left(times, approx_time - radius)
    high = bisect.bisect_right(times, approx_time + radius)
    if high - low < 4:
        low = max(0, bisect.bisect_left(times, approx_time) - 6)
        high = min(count, low + 12)
    window_times = times[low:high]
    window_values = values[low:high]
    size = len(window_times)
    if size < 4:
        return approx_time, low_level, high_level
    pad = max(0.15, 0.8 * abs(high_level - low_level))
    clip_low = min(low_level, high_level) - pad
    clip_high = max(low_level, high_level) + pad
    clipped = [min(max(value, clip_low), clip_high) for value in window_values]
    mean_value = sum(clipped) / size
    centred = [value - mean_value for value in clipped]
    prefix = 0.0
    best_reduction = -1.0
    best_split = -1
    best_prefix = 0.0
    for split in range(1, size):
        prefix += centred[split - 1]
        if window_times[split] <= window_times[split - 1]:
            continue
        suffix_sum = -prefix
        if suffix_sum <= 0.0:
            continue
        reduction = (suffix_sum * suffix_sum) * size / (split * (size - split))
        if reduction > best_reduction:
            best_reduction = reduction
            best_split = split
            best_prefix = prefix
    if best_split <= 0:
        return approx_time, low_level, high_level
    refined_low = mean_value + best_prefix / best_split
    refined_high = mean_value - best_prefix / (size - best_split)
    left_time = window_times[best_split - 1]
    right_time = window_times[best_split]
    if any(left_time <= start and finish <= right_time for start, finish in off_intervals):
        return right_time, refined_low, refined_high
    return 0.5 * (left_time + right_time), refined_low, refined_high


def ols_trend(moments, values):
    """Fit a straight line to ``values`` over ``moments`` and return
    ``(slope, total_change, t_statistic)``.  The standard error uses
    the larger of the residual variance and the squared robust spread
    of the residuals, so it stays honest on noisy data."""
    count = len(moments)
    if count < 3 or moments[-1] <= moments[0]:
        return 0.0, 0.0, 0.0
    mean_time = sum(moments) / count
    mean_value = sum(values) / count
    sum_tt = sum_ty = 0.0
    for moment, value in zip(moments, values):
        offset = moment - mean_time
        sum_tt += offset * offset
        sum_ty += offset * (value - mean_value)
    if sum_tt <= 1e-12:
        return 0.0, 0.0, 0.0
    slope = sum_ty / sum_tt
    intercept = mean_value - slope * mean_time
    residuals = [value - (intercept + slope * moment) for moment, value in zip(moments, values)]
    residual_sum = sum(item * item for item in residuals)
    variance = max(residual_sum / max(1, count - 2), mad_scale(residuals) ** 2)
    standard_error = math.sqrt(max(variance, 1e-12) / sum_tt)
    return slope, slope * (moments[-1] - moments[0]), slope / standard_error


def find_late_small_step(times, values, weights, noise, all_times, cleaned, model, off_intervals):
    """Detect a small step late in the series that the model search
    mistook for a rise.

    The best step candidate must sit in the last 35% of the series,
    have a modest amplitude, and fit almost as well as the winning
    rise model.  Its onset is refined on the cleaned series and then
    checked: the levels before and after must differ enough, and the
    tail after the step must be flat (no continuing upward trend and
    no large spread).  Returns the onset time or None.
    """
    span = times[-1] - times[0]
    step_seeds, _ = split_candidates(times, values, weights)
    if not step_seeds:
        return None
    _, split = step_seeds[0]
    if times[split] < times[0] + 0.65 * span or len(times) - split < 5:
        return None
    fitted = huber_line_fit(
        values, weights, [float(index >= split) for index in range(len(times))], noise
    )
    if not fitted:
        return None
    loss, base, jump = fitted
    if not 0.065 <= jump <= 0.20 or jump < 2.5 * noise:
        return None
    if loss > 1.12 * model[0]:
        return None
    onset, _, _ = refine_step_in_window(
        all_times, cleaned, (times[split - 1] + times[split]) / 2, base, base + jump, off_intervals
    )
    width = min(max(7.0, 0.15 * span), 0.5 * (onset - all_times[0]), 0.5 * (all_times[-1] - onset))
    before = [value for moment, value in zip(all_times, cleaned) if onset - width <= moment < onset]
    after = [value for moment, value in zip(all_times, cleaned) if onset <= moment <= onset + width]
    if len(before) < 3 or len(after) < 3:
        return None
    if mid_value(after) - mid_value(before) < 0.58 * jump:
        return None
    tail = [(moment, value) for moment, value in zip(times, values) if moment >= onset]
    if len(tail) < 6:
        return None
    tail_times, tail_values = zip(*tail[max(1, len(tail) // 10):])
    _, gain, statistic = ols_trend(tail_times, tail_values)
    if gain > max(0.035, 0.28 * jump) and statistic > 2.2:
        return None
    half = len(tail_values) // 2
    if mad_scale(tail_values) > max(0.022, 0.40 * jump):
        return None
    if abs(mid_value(tail_values[:half]) - mid_value(tail_values[half:])) > max(0.035, 0.24 * jump, 1.5 * noise):
        return None
    return onset


def only_mild_drift(values, model):
    """Check whether a fitted change is only a mild drift.

    The change is a mild drift when the fitted amplitude, the spread
    between the top and bottom deciles, and the difference between
    the first and last tenths of the series are all at most 0.065 in
    log space.  Only step, rise and two-stage models can be a drift.
    """
    if model[1] not in ('step', 'rise', 'two'):
        return False
    ordered = sorted(values)
    count = len(ordered)
    tenth = max(2, count // 10)
    contrast = ordered[count - 1 - tenth] - ordered[tenth]
    edge = mid_value(values[-tenth:]) - mid_value(values[:tenth])
    return max(contrast, edge, model[6]) <= 0.065


def find_short_spike(times, values, off_intervals):
    """Find a single short spike in a long series.

    Only applies to series of at least 20 readings.  Long series
    (spanning at least 300 days) need at least 60 readings, because a
    short excursion in a dense series is more likely to be noise.
    There must be exactly one run of at least three readings above a
    high threshold, sitting away from both ends, lasting only a small
    fraction of the series, with the readings before and after it back
    at the same stable baseline.  Returns the spike onset or None.
    """
    count = len(times)
    span = times[-1] - times[0]
    if count < 20 or (span >= 300 and count < 60):
        return None
    baseline = mid_value(values)
    sigma = max(0.009, mad_scale(values, baseline))
    threshold = baseline + max(0.11, 4.5 * sigma)
    elevated = [
        (start, end)
        for start, end, flag in runs_of([value > threshold for value in values])
        if flag and end - start >= 3
    ]
    if len(elevated) != 1:
        return None
    start, end = elevated[0]
    if start < 5 or end > count - 5:
        return None
    duration_limit = min(0.04 * span, max(2.0, 3.0 * span / MAX_TIME_BINS))
    if span < 300:
        # A short series has less room to show a spike, so allow a
        # longer fraction of the span -- but demand a compact event
        # (at most eight readings) with a strong amplitude, so a
        # broad hump or a weak wobble still does not qualify.
        duration_limit = 0.12 * span
        if end - start > 8 or mid_value(values[start:end]) - baseline < max(0.20, 8 * sigma):
            return None
    if times[end - 1] - times[start] > duration_limit:
        return None
    amplitude = mid_value(values[start:end]) - baseline
    before = values[max(0, start - 15):start]
    after = values[end:min(count, end + 15)]
    if max(
        abs(mid_value(before) - baseline),
        abs(mid_value(after) - baseline),
        mad_scale(before),
        mad_scale(after),
    ) > 0.25 * amplitude:
        return None
    if any(times[start - 1] <= first <= second <= times[start] for first, second in off_intervals):
        return None
    return snap_onset_past_gap(times, (times[start - 1] + times[start]) / 2, off_intervals)


def fit_level_ramp(times, values, noise):
    """Fit a finite upward ramp between two observed stable levels.

    A rise that climbs from one flat level to another and then stays
    flat is a step, not a sustained rise: the change is the ramp
    itself, and its start is the onset.  The ramp is fitted on the
    original (linear) value scale, where a steady climb is a straight
    line, and accepted only when the two end levels are tight, the
    ramp occupies a sensible fraction of the series, the residuals
    are small, and the tail after the ramp is flat.  Returns
    ``(start, end, amplitude)`` or None.
    """
    count = len(times)
    if count < 24 or count > 1600:
        return None
    span = times[-1] - times[0]
    head = max(5, count // 6)
    low = mid_value(values[:head])
    high = mid_value(values[-head:])
    amplitude = high - low
    if amplitude < max(0.10, 8 * noise):
        return None
    if max(mad_scale(values[:head], low), mad_scale(values[-head:], high)) > 0.10 * amplitude:
        return None
    first = bisect.bisect_left(times, times[0] + 0.08 * span)
    middle = [
        index for index in range(first, count - head + 1)
        if low + 0.15 * amplitude < values[index] < high - 0.15 * amplitude
    ]
    if len(middle) < 5:
        return None
    xs = [times[index] for index in middle]
    raw = [10 ** (values[index] - low) for index in middle]
    mean_x = sum(xs) / len(xs)
    mean_v = sum(raw) / len(raw)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 0:
        return None
    slope = sum((x - mean_x) * (v - mean_v) for x, v in zip(xs, raw)) / denom
    if slope <= 0:
        return None
    start = mean_x + (1 - mean_v) / slope
    end = mean_x + (10 ** amplitude - mean_v) / slope
    if not times[0] + 0.10 * span <= start < end <= times[-1] - 0.18 * span:
        return None
    if not 0.06 * span <= end - start <= 0.65 * span:
        return None
    left = bisect.bisect_left(times, start)
    right = bisect.bisect_right(times, end)
    if left < 5 or count - right < 6 or right - left < 5:
        return None
    tolerance = max(0.023, 3 * noise, 0.09 * amplitude)
    residuals = [
        abs(value - low - math.log10(1 + (10 ** amplitude - 1) * max(0.0, min(1.0, (moment - start) / (end - start)))))
        for moment, value in zip(times, values)
    ]
    if mid_value(residuals) > 0.65 * tolerance or sum(item <= tolerance for item in residuals) < 0.90 * count:
        return None
    if abs(ols_trend(times[right:], values[right:])[0]) > max(0.025, 0.12 * amplitude):
        return None
    return start, end, amplitude


def find_first_plateau_stage(times, values, noise):
    """Detect an intermediate plateau before a later distinct
    increase.

    A two-stage rise climbs to a plateau, rests, then climbs again.
    The onset that matters is the start of the FIRST climb, not the
    second.  Each candidate cut of the series is tested for a settled
    ramp; the first one whose later part rises clearly above its end
    level wins.  Returns the onset time or None.
    """
    count = len(times)
    if not 35 <= count <= 1600 or noise > 0.025:
        return None
    span = times[-1] - times[0]
    for fraction in (0.45, 0.55, 0.65, 0.75):
        cut = bisect.bisect_right(times, times[0] + fraction * span)
        if cut < 24 or count - cut < 8:
            continue
        stage = fit_level_ramp(times[:cut], values[:cut], noise)
        if stage is None:
            continue
        start, _, amplitude = stage
        tail = max(5, count // 6)
        later = mid_value(values[-tail:])
        before = mid_value(values[cut - max(5, cut // 6):cut])
        if later - before >= max(0.075, 0.45 * amplitude, 5 * noise):
            return start
    return None


def sparse_hinge_onset(times, values, model, noise, current_onset):
    """With few samples, prefer a simpler raw-linear hinge onset.

    A flexible power curve can overfit a sparsely sampled rise and
    pull the onset far too early.  When the series is short, the
    fitted shape is near-linear, and the noise is non-trivial, a
    plain hinge fitted on the raw (linear) scale is tried over a grid
    plus a ternary refinement.  It is accepted only when its fit is
    statistically indistinguishable from the power curve's fit and
    the segment before the new onset is flat.  Returns the new onset
    or the current one.
    """
    count = len(times)
    if not 18 <= count <= 40 or model[1] != 'rise':
        return current_onset
    if not 0.5 <= model[4] <= 1.0:
        return current_onset
    if noise < 0.012 or model[6] < 0.12:
        return current_onset
    span = times[-1] - times[0]
    gaps = [later - earlier for earlier, later in zip(times, times[1:])]
    if mid_value(gaps) < 2:
        return current_onset
    weights = [1.0] * count
    centre = mid_value(values)
    raw = [10 ** (value - centre) for value in values]
    inverse = [1 / max(value * value, 1e-24) for value in raw]

    def hinge_loss(onset):
        if not times[0] <= onset < times[-1]:
            return float('inf')
        design = model_design(times, 'rise', onset, shape=1.0)
        fitted = log_space_line_fit(values, weights, design, noise, raw, inverse)
        return fitted if fitted is not None else float('inf')

    grid = [times[0] + span * step / 48 for step in range(43)]
    best = min(grid, key=hinge_loss)
    low = max(times[0], best - span / 48)
    high = min(times[-1] - 1e-9, best + span / 48)
    for _ in range(18):
        third = (high - low) / 3
        left_point = low + third
        right_point = high - third
        if hinge_loss(left_point) < hinge_loss(right_point):
            high = right_point
        else:
            low = left_point
    best = (low + high) / 2
    split = bisect.bisect_left(times, best)
    if split < 5 or count - split < 8:
        return current_onset
    power_design = model_design(times, 'rise', model[2], shape=model[4])
    power_fit = huber_line_fit(values, weights, power_design, noise)
    if power_fit is None or hinge_loss(best) > power_fit[0] + noise * noise * math.log(count):
        return current_onset
    if mad_scale(values[:split], mid_value(values[:split])) > max(0.04, 1.5 * noise):
        return current_onset
    return best


def find_novel_spike_onset(times, values, off_intervals):
    """Find the onset of a new, isolated high state.

    A spike that sits on top of a level the series already visits
    repeatedly is not a fresh excursion: the high state is a
    recurring operating level, and the real event is the first visit
    to a NEW level above all the recurring ones.  The values are
    clustered into two to four bands by their largest gaps; when the
    top band occurs in exactly one run, with every lower band present
    both before and after it, the onset is the start of that run.
    Returns the gap-snapped onset or None.
    """
    count = len(times)
    if count < 30:
        return None
    ordered = sorted(values)
    cuts = heapq.nlargest(
        4,
        (index for index in range(max(4, count // 30), count - 2) if ordered[index] - ordered[index - 1] >= 0.035),
        key=lambda index: ordered[index] - ordered[index - 1],
    )
    if len(cuts) < 2:
        return None
    for band_count in (4, 3, 2):
        if len(cuts) < band_count - 1:
            continue
        edges = [0] + sorted(cuts[:band_count - 1]) + [count]
        groups = [ordered[low:high] for low, high in zip(edges, edges[1:])]
        if any(len(group) < 3 for group in groups):
            continue
        centres = [mid_value(group) for group in groups]
        if any(
            upper - lower < max(0.06, 5 * max(mad_scale(first, lower), mad_scale(second, upper)))
            for lower, upper, first, second in zip(centres, centres[1:], groups, groups[1:])
        ):
            continue
        if centres[-1] - centres[-2] < 0.10:
            continue
        thresholds = [(ordered[cut - 1] + ordered[cut]) / 2 for cut in edges[1:-1]]
        states = [bisect.bisect_right(thresholds, value) for value in values]
        segments = list(runs_of(states))
        top = band_count - 1
        events = [(start, end) for start, end, flag in segments if flag == top]
        if len(events) != 1:
            continue
        start, end = events[0]
        if start < 6 or end > count - 6 or end - start < 3 or end - start > 0.18 * count:
            continue
        if any(
            sum(flag == level and finish - begin >= 3 for begin, finish, flag in segments if finish <= start) < 1
            or sum(flag == level and finish - begin >= 3 for begin, finish, flag in segments if begin >= end) < 1
            for level in range(top)
        ):
            continue
        if sum(flag != top and finish - begin >= 3 for begin, finish, flag in segments) < 2 * top + 2:
            continue
        if any(times[start - 1] <= first <= second <= times[start] for first, second in off_intervals):
            continue
        return snap_onset_past_gap(times, (times[start - 1] + times[start]) / 2, off_intervals)
    return None


def is_stable_aba_return(times, values):
    """Detect a stable return to an earlier high operating level
    (Patch A).

    The series visits a high level, drops to a lower level for a
    well-established stretch, and then returns to the same high
    level.  That is a return to an operating level the series already
    had, not a new upward change, so the answer is no change.  A
    brief high blip at the start (too few readings, too short a span
    to count as an established plateau) does NOT qualify: such a
    shape is indistinguishable from a genuine step whose recording
    started during a short startup overshoot, and it is left alone.

    Thresholds: the series needs at least 24 readings spanning at
    least 30 days.  The two levels come from eight bisection rounds
    starting at the 10th and 90th percentile values; the low side
    needs at least 6 readings and the high side at least 12.  The gap
    between the levels must clear both an absolute/noise floor and a
    multiple of the within-level spread.  The topology must be
    strictly high, low, high after majority smoothing, with at most
    one reading in ten on the wrong side of the cut inside any
    segment.  The first high stretch needs at least 8 readings
    spanning at least 10 days, the low stretch at least 6 readings
    spanning at least 10 days, and the second high stretch at least 6
    readings spanning at least 10 days.  The two high stretches must
    sit at the same level, each half must be flat, and the second
    high stretch must not drift upward at its end.
    """
    count = len(times)
    if count < 24 or times[-1] - times[0] < 30.0:
        return False
    noise = noise_from_diffs(values)
    ordered = sorted(values)
    low_c = ordered[int(0.10 * (count - 1))]
    high_c = ordered[int(0.90 * (count - 1))]
    split = 0
    for _ in range(8):
        cut = (low_c + high_c) / 2
        split = bisect.bisect_right(ordered, cut)
        if split <= 0 or split >= count:
            return False
        low_c = sorted_slice_mid(ordered, 0, split)
        high_c = sorted_slice_mid(ordered, split, count)
    if split < 6 or count - split < 12:
        return False
    gap = high_c - low_c
    if gap < max(0.08, 4.0 * noise):
        return False
    if gap < 3.5 * max(mad_scale(ordered[:split], low_c), mad_scale(ordered[split:], high_c)):
        return False
    cut = (low_c + high_c) / 2
    states = [1 if value >= cut else 0 for value in values]
    smoothed = majority_smooth(states)
    segments = list(runs_of(smoothed))
    if len(segments) != 3 or [flag for _, _, flag in segments] != [1, 0, 1]:
        return False
    for start, end, flag in segments:
        wrong = sum(state != flag for state in states[start:end])
        if wrong > 0.10 * (end - start):
            return False
    (a_start, a_end, _), (b_start, b_end, _), (c_start, c_end, _) = segments
    if a_end - a_start < 8 or times[a_end - 1] - times[a_start] < 10.0:
        return False
    if b_end - b_start < 6 or times[b_end - 1] - times[b_start] < 10.0:
        return False
    if c_end - c_start < 6 or times[c_end - 1] - times[c_start] < 10.0:
        return False
    level_a = mid_value(values[a_start:a_end])
    level_c = mid_value(values[c_start:c_end])
    if abs(level_c - level_a) > max(0.035, 0.15 * gap, 2.5 * noise):
        return False
    flat_limit = max(0.03, 0.18 * gap)
    for start, end in ((a_start, a_end), (c_start, c_end)):
        half = (start + end) // 2
        if abs(mid_value(values[start:half]) - mid_value(values[half:end])) > flat_limit:
            return False
    spread_limit = max(0.04, 0.25 * gap)
    if mad_scale(values[a_start:a_end], level_a) > spread_limit:
        return False
    if mad_scale(values[c_start:c_end], level_c) > spread_limit:
        return False
    quarter = max(1, (c_end - c_start) // 4)
    if mid_value(values[c_end - quarter:c_end]) - mid_value(values[c_start:c_start + quarter]) > flat_limit:
        return False
    return True


def has_confirmed_pre_onset(times, onset):
    """Confirmation-evidence gate (Patch D).

    A claimed change is only confirmed when at least six readings
    precede the onset and those readings span at least ten days,
    measured from the first reading of the series to the last reading
    before the onset.  The span uses the last pre-onset reading
    itself, not the onset time: a baseline packed into two days
    followed by a long sampling gap does not certify a change.
    """
    split = bisect.bisect_left(times, onset)
    return split >= 6 and times[split - 1] - times[0] >= 10.0


def is_recurring_spike_artifact(times, values, onset, end, noise):
    """Decide whether a spike is a recurring artifact of a cyclic
    series rather than a genuine new excursion.

    ``values`` is the series with recurring operating levels collapsed
    onto one baseline but WITHOUT despiking, so the small recurring
    bumps that despiking removed are still present as pre-onset
    history.  The baseline is the median of the readings before the
    onset.  The event is the run of readings rising above half its
    own peak, taken from the fitted ``[onset, end]`` interval when
    ``end`` is given, else from the first few readings after the
    onset (a short spike is at most eight readings long).  The event
    is a recurring artifact only when at least three separate
    pre-onset runs reach at least 85% of the event's peak and last at
    least as long as the event run.  A genuinely new peak has no such
    history and is preserved.  The cut is floored by ``noise`` so a
    peak buried in noise never counts as an event.
    """
    count = len(times)
    if count < 15 or values is None:
        return False
    before = [value for moment, value in zip(times, values) if moment < onset]
    if len(before) < 6:
        return False
    baseline = mid_value(before)
    if end is not None and end > onset:
        window = [
            (moment, value)
            for moment, value in zip(times, values)
            if onset <= moment <= end
        ]
    else:
        window = [
            (moment, value)
            for moment, value in zip(times, values)
            if moment >= onset
        ][:8]
    if not window:
        return False
    peak = max(value - baseline for _, value in window)
    if peak <= 0:
        return False
    cut = baseline + max(0.5 * peak, noise)
    event_length = 0
    current = 0
    for _, value in window:
        if value > cut:
            current += 1
            event_length = max(event_length, current)
        else:
            current = 0
    if event_length == 0:
        return False
    matches = 0
    run_length = 0
    run_peak = 0.0
    for moment, value in zip(times, values):
        if moment >= onset:
            break
        if value > cut:
            run_length += 1
            run_peak = max(run_peak, value - baseline)
        else:
            if run_length >= event_length and run_peak >= 0.85 * peak:
                matches += 1
            run_length = 0
            run_peak = 0.0
    if run_length >= event_length and run_peak >= 0.85 * peak:
        matches += 1
    return matches >= 3


def classify_series(timestamps, values):
    """Classify one vibration series.

    Returns ``(label, onset_time)``.  The pipeline is:

    1.  Sort by time, convert values to log10, and reject series
        that are too short, too brief, or perfectly flat.
    2.  Remove floor readings (sensor off) and restart transients.
        Reject the series when too few active readings remain.
    3.  Apply rule C (a departure that exists only in the last few
        readings is not enough evidence).
    4.  Clean the active series: remove glitches, take out daily and
        weekly cycles, and normalise recurring operating levels and
        seasonal phase patterns.
    5.  A stable return to an earlier high level is no change, and
        any change without confirmation evidence is no change.
    6.  Look for a step at the very start or end, then search for
        the best change model (with the late-step overrides for rises
        that are really small late steps, and the mild-drift
        rejection).
    7.  Refine the winning model's onset and clamp it into the series
        range.
    """
    if len(timestamps) != len(values):
        raise ValueError('timestamps and values must have equal length')
    ordered_pairs = sorted(
        (float(moment), math.log10(max(float(value), 1e-12)))
        for moment, value in zip(timestamps, values)
    )
    if len(ordered_pairs) < 15:
        return NOT_ENOUGH_DATA
    times = [pair[0] for pair in ordered_pairs]
    log_values = [pair[1] for pair in ordered_pairs]
    if times[-1] - times[0] < 14:
        return NOT_ENOUGH_DATA
    if max(log_values) == min(log_values):
        return NO_CHANGE

    is_floor = find_leading_floor(times, log_values, find_floor_mask(log_values))
    active_indices = [index for index, flag in enumerate(is_floor) if not flag]
    if len(active_indices) < 15:
        return NOT_ENOUGH_DATA
    if any(is_floor) and times[active_indices[-1]] - times[active_indices[0]] < 14:
        return NOT_ENOUGH_DATA

    transient = flag_restart_recovery(
        times, log_values, is_floor, flag_restart_transients(times, log_values, is_floor)
    )
    usable = [index for index in range(len(times)) if not is_floor[index] and not transient[index]]
    if len(usable) < 5:
        return NO_CHANGE
    active_times = [times[index] for index in usable]
    active_values = [log_values[index] for index in usable]

    if tail_only_departure(active_times, active_values):
        return NOT_ENOUGH_DATA

    cleaned = despike_isolated(active_values)
    cycle_removed = strip_sparse_cycles(active_times, active_values)
    if cycle_removed is active_values:
        # The log-domain detector only sees cycles whose amplitude
        # scales with the level.  Try the absolute-amplitude variant
        # before falling back to level normalisation.
        cycle_removed = strip_absolute_cycle(active_times, active_values)
    # V6.9 recurrence gate (see is_recurring_spike_artifact): whether
    # the recurring levels were collapsed, and the same collapse
    # applied to the pre-despike series so the recurring bumps that
    # despiking removed stay visible as pre-onset history.
    levels_collapsed = False
    undespiked_collapsed = None
    if cycle_removed is not active_values:
        cleaned = despike_isolated(cycle_removed)
    else:
        before_collapse = cleaned
        cleaned, levels_collapsed = collapse_recurring_levels(active_times, cleaned)
        if levels_collapsed:
            # Every success path of the collapse returns each reading
            # as its input minus a per-reading shift, so the shift is
            # the input-minus-output difference.  Applying those same
            # shifts to the pre-despike active values keeps the levels
            # collapsed while preserving the recurring excursions that
            # despiking had already wiped from the cleaned series.
            shifts = [
                before - after
                for before, after in zip(before_collapse, cleaned)
            ]
            undespiked_collapsed = [
                value - shift for value, shift in zip(active_values, shifts)
            ]
        cleaned = strip_phase_pattern(active_times, cleaned)

    # Patch A: a stable return to an earlier high operating level is
    # no change, not a step.
    if is_stable_aba_return(active_times, cleaned):
        return NO_CHANGE

    off_intervals = [
        (times[start], times[end - 1])
        for start, end, flag in runs_of(is_floor)
        if flag
    ]

    edge = find_edge_step(active_times, cleaned)
    if edge is not None:
        return 'step_stable', snap_onset_past_gap(active_times, edge, off_intervals)

    binned_times, binned_values, binned_weights = bin_series(active_times, cleaned)
    if len(binned_times) < 6:
        return NO_CHANGE
    noise = noise_from_diffs(binned_values)
    sharp_model = find_abrupt_step(binned_times, binned_values, binned_weights, noise)
    if sharp_model is not None:
        model = sharp_model
    else:
        model = search_change_models(binned_times, binned_values, binned_weights, noise)

    late_override = False
    if sharp_model is None and model is not None and model[1] in ('rise', 'two'):
        sharp_model = find_abrupt_step(binned_times, binned_values, binned_weights, noise, model)
        if sharp_model is not None:
            model = sharp_model
            late_override = True
    if sharp_model is None and model is not None and model[1] in ('rise', 'two'):
        late_step = find_late_small_step(
            binned_times, binned_values, binned_weights, noise,
            active_times, cleaned, model, off_intervals,
        )
        if late_step is not None:
            # Patch D, anchor 2: a late step without confirmation
            # evidence is no change.
            if not has_confirmed_pre_onset(active_times, late_step):
                return NO_CHANGE
            return 'step_stable', snap_onset_past_gap(active_times, late_step, off_intervals)
    if model is not None and sharp_model is None and only_mild_drift(binned_values, model):
        return NO_CHANGE

    if model is None:
        spike = find_short_spike(active_times, cleaned, off_intervals)
        if spike is None and cycle_removed is active_values:
            spike = find_short_spike(active_times, active_values, off_intervals)
        if spike is None:
            return NO_CHANGE
        # Patch D, anchor 3: a spike without confirmation evidence
        # is no change.
        if not has_confirmed_pre_onset(active_times, spike):
            return NO_CHANGE
        # V6.9: a spike that merely repeats an earlier recurring
        # excursion of a collapsed cyclic series is no change.
        if levels_collapsed and is_recurring_spike_artifact(
            active_times, undespiked_collapsed, spike, None, noise
        ):
            return NO_CHANGE
        return 'spike_recovery', float(spike)

    _, kind, onset, end, shape, base, amplitude = model
    # Patch D, anchor 4: gate the fitted change on confirmation
    # evidence BEFORE any onset refinement.  Steps, boxes and pulses
    # are gated on the raw onset; rises are gated on the later of the
    # raw onset and the effective rise departure, the first time the
    # fitted curve climbs clear of the baseline.
    if kind in ('rise', 'two'):
        rise_threshold = max(0.02, 2.0 * noise)
        design = model_design(active_times, kind, onset, end, shape)
        gate_onset = onset
        for moment, basis_value in zip(active_times, design):
            if amplitude * basis_value >= rise_threshold:
                gate_onset = moment
                break
    else:
        gate_onset = onset
    if not has_confirmed_pre_onset(active_times, gate_onset):
        return NO_CHANGE
    if kind in ('box', 'pulse'):
        split = bisect.bisect_left(active_times, onset)
        if split >= 2 and mid_value(cleaned[:split]) > base + 0.60 * amplitude:
            return NO_CHANGE
    label_by_kind = {
        'step': 'step_stable',
        'rise': 'sustained_rise',
        'two': 'sustained_rise',
        'box': 'spike_recovery',
        'pulse': 'spike_recovery',
    }
    label = label_by_kind[kind]
    if (
        late_override
        and len(active_times) <= MAX_TIME_BINS
        and active_times[-1] - active_times[0] <= MAX_TIME_BINS
        and not off_intervals
    ):
        final_onset = onset
    else:
        final_onset = settle_onset(active_times, cleaned, model, noise, off_intervals)
    if kind in ('rise', 'two'):
        # A rise that settles onto a plateau is a step, and a
        # two-stage rise starts at its first climb.  A sparse rise
        # may need a simpler linear hinge instead of the power curve.
        settled = fit_level_ramp(active_times, cleaned, noise)
        if settled is not None:
            return 'step_stable', float(min(times[-1], max(times[0], settled[0])))
        first_stage = find_first_plateau_stage(active_times, cleaned, noise)
        if first_stage is not None:
            final_onset = first_stage
        else:
            final_onset = sparse_hinge_onset(active_times, cleaned, model, noise, final_onset)
    if kind in ('step', 'box'):
        final_onset = snap_onset_past_gap(active_times, final_onset, off_intervals)
    if kind in ('box', 'pulse'):
        # The fitted spike may sit on a level the series already
        # visits often.  A genuinely new high state has its own onset.
        local = find_novel_spike_onset(active_times, active_values, off_intervals)
        if local is not None:
            final_onset = local
    if label == 'spike_recovery' and levels_collapsed:
        # V6.9: evaluated only now, after the onset has been refined
        # above, so the event window is the spike as classified.
        if is_recurring_spike_artifact(
            active_times, undespiked_collapsed, final_onset, end, noise
        ):
            return NO_CHANGE
    return label, float(min(times[-1], max(times[0], final_onset)))


def main():
    """Entry point: classify every ``*.in`` file in the input
    directory and write the matching ``*.out`` file to the output
    directory.

    The directories come from the ``MAKEFUN_INPUT_DIR`` and
    ``MAKEFUN_OUTPUT_DIR`` environment variables (defaulting to
    ``/input`` and ``/output``).  Each input file is a JSON object
    with ``timestamps`` and ``values``; each output file is a JSON
    object with ``label`` and ``onset_time``.
    """
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(output_dir, exist_ok=True)
    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith('.in'):
            continue
        with open(os.path.join(input_dir, filename), encoding='utf-8') as source:
            data = json.load(source)
        label, onset = classify_series(data['timestamps'], data['values'])
        with open(os.path.join(output_dir, filename[:-3] + '.out'), 'w', encoding='utf-8') as target:
            json.dump({'label': label, 'onset_time': onset}, target, allow_nan=False)
            target.write('\n')


if __name__ == '__main__':
    main()
