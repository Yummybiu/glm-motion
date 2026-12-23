"""Compare motion-driven proposals with identical source, width and GLM-frame budgets.

Inputs are anonymous in-memory arrays. No network, archive or weights required.
The predictor receives history only. The caller supplies outputs in pixel units.
"""
from collections import defaultdict

import numpy as np

from dense_motion import tracks, packets, forecasts, past_scores, observed
from window_contract import (validate_time, validate_run, make_slots, plan_query, four,
                             width, ratio_at_least)

SIGNALS = ('hold', 'linear', 'accel', 'raw', 'e2d', 'pre_linear', 'pre_accel',
           'pre_e2d', 'uncertain', 'arm')


def motion_streams(ts, frames, boxes, body, change, size, predict, horizon=160000):
    """Score 12 bilateral joints (shoulder, elbow, wrist, hip, knee, ankle).

    ts is the array of integer microsecond PTS. frames indexes the original frames
    selected by the image bank. body is [frames, people, 12, 3] (xy, confidence).
    predict(xy, valid, relative_seconds, horizon_seconds) returns two [12, 2]
    arrays: estimates at the cutoff and requested instant. No future observations
    or annotations are passed. Predictions for masked joints are never scored.
    """
    ts, frames = np.asarray(ts), np.asarray(frames)
    if ts.ndim != 1 or frames.ndim != 1 or ts.dtype.kind != 'i' or frames.dtype.kind != 'i':
        raise ValueError("signed integer times and indices required")
    validate_time(ts.tolist())
    if (not len(frames) or frames[0] < 0 or frames[-1] >= len(ts) or
            np.any(np.diff(frames) <= 0) or horizon not in (80000, 160000)):
        raise ValueError("invalid frame map or horizon")
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("invalid frame dimensions")
    boxes, body, change = (np.asarray(x, dtype=np.float32) for x in (boxes, body, change))
    ids = tracks(ts, boxes, body, change, size)
    signals = {k: np.zeros(len(frames)) for k in (*SIGNALS, 'past', 'seen')}
    for p in packets(ts, frames, ids, boxes, body, horizon):
        row = p['row']
        obs = np.where(p['valid'][..., None], p['xy'], 0.)
        pair = predict(obs, p['valid'].copy(), p['times'].copy(), p['dt'])
        pair = np.asarray(pair, dtype=float)
        if pair.shape != (2, 12, 2) or not np.isfinite(pair).all():
            raise ValueError("invalid predictor output")
        pred = forecasts(p, *pair)
        scores = past_scores(p, pred)
        signals['past'][row] = 1
        actual = observed(p, ids, body, pred)
        if actual is not None:
            scores.update(actual[0])
            signals['seen'][row] = 1
        for k, value in scores.items():
            signals[k][row] = max(signals[k][row], value)
    signals['shift'] = np.roll(signals['e2d'], len(frames)//2)
    return signals


def build_arms(files, times, anchors, semantic, streams):
    """Cross each signal with both rules. Require explicit values even on hard clips."""
    base = {u: tuple(map(tuple, anchors[u])) for u in files}
    if 'sem' in streams:
        raise ValueError("sem is reserved for the semantic-only arm")
    arms = {'original': base}
    for policy in ('fixed4', 'free4'):
        for name, signal in [('sem', None), *streams.items()]:
            if signal is None and name != 'sem':
                raise ValueError("missing stream")
            arms[policy + '_' + name] = plan_query(files, times, anchors, semantic, signal, policy)
    return arms


def nudge(slots, spans, sign, original=False):
    """Post hoc sensitivity to a signed single-grid shift. Never combine both sides."""
    if sign not in (-1, 1):
        raise ValueError('expected signed direction')
    out = list(map(tuple, spans))
    validate_run(slots, out)
    for i, slot in enumerate(slots):
        if width(out[i]) != 750000 or (not original and out[i] == slot.anchor):
            continue
        t = out[i][0] + sign*250000
        if t not in slot.starts:
            continue
        trial = out.copy()
        trial[i] = slot.place(t)
        try:
            validate_run(slots, trial)
        except ValueError:
            continue
        out = trial
    return tuple(out)


def reading_plan(query, files, times, anchors, arms):
    """Map each unique question, source and exact frame tuple to all its uses.

    Only valid for a reader which sees *no* candidate boundaries, surrounding
    frames or method-specific text. Extra inputs require their own cache key.
    """
    if len(set(files)) != 4 or len(files) != 4 or set(files) != set(anchors):
        raise ValueError("expected four distinct sources")
    result = defaultdict(list)
    for name, groups in arms.items():
        if set(groups) != set(files):
            raise ValueError("partial group")
        policy = 'free4' if name.startswith('free4_') else 'fixed4'
        for i, u in enumerate(files):
            slots = make_slots(times[u][-1], anchors[u], policy)
            validate_run(slots, groups[u])
            for j, span in enumerate(groups[u]):
                result[query, u, four(times[u], span)].append((name, 8*i+j))
    return dict(result)


def matching_count(spans, events):
    """Maximum cardinality at tIoU >= .5, one event per window and vice versa."""
    owner = {}

    def assign(j, seen):
        for i, event in enumerate(events):
            if i in seen or not ratio_at_least(spans[j], event, 1, 2):
                continue
            seen.add(i)
            if i not in owner or assign(owner[i], seen):
                owner[i] = j
                return True
        return False

    return sum(assign(j, set()) for j in range(len(spans)))
