"""Causal tracklets and matched motion scores on real display timestamps (microseconds)."""
import numpy as np


def nearest(ts, t):
    j = min(int(np.searchsorted(ts, t)), len(ts) - 1)
    return j - int(j > 0 and t - ts[j-1] <= ts[j] - t)


def history(ts, target, horizon=160000):
    """No interpolation, duplicate observations, or samples past the cutoff."""
    if not 0 <= target < len(ts) or horizon <= 20000:
        raise ValueError("invalid target or horizon")
    base = ts[target] - horizon
    end = nearest(ts, base)
    if end >= target or abs(ts[end] - base) > 20000:
        return None
    wanted = ts[end] + np.arange(-15, 1)*40000
    h = np.array([nearest(ts[:end+1], t) for t in wanted])
    if np.any(np.diff(h) <= 0) or np.any(abs(ts[h]-wanted) > 20000):
        return None
    return h


def tracks(ts, boxes, body, change, size):
    """Greedy, one-to-one, consecutive-frame matching. Ambiguous links are broken."""
    n, people = boxes.shape[:2]
    if (body.shape != (n, people, 12, 3) or boxes.shape != (n, people, 4)
            or len(ts) != n or len(change) != n or not np.all(np.diff(ts) > 0)
            or not all(np.isfinite(x).all() for x in (ts, boxes, body, change, size))):
        raise ValueError("bad track inputs")
    ids = np.full((n, people), -1, dtype=int)
    areas = np.prod(np.maximum(0, boxes[:, :, 2:] - boxes[:, :, :2]), axis=2)
    live = areas >= .01 * np.prod(size)
    valid = body[..., 2] >= .4
    counter = 0
    for i in range(n):
        prev = [] if not i or change[i] > 40 or ts[i]-ts[i-1] > 120000 else np.flatnonzero(live[i-1])
        now = np.flatnonzero(live[i])
        links = []
        for a in prev:
            x = boxes[i-1, a]
            for b in now:
                y = boxes[i, b]
                area = np.prod(np.maximum(0, np.minimum(x[2:], y[2:]) - np.maximum(x[:2], y[:2])))
                iou = area / (areas[i-1, a] + areas[i, b] - area)
                use = valid[i-1, a] & valid[i, b]
                if iou < .25 or use.sum() < 3:
                    continue
                offset = body[i-1, a, use, :2] - body[i, b, use, :2]
                dist = np.median(np.linalg.norm(offset, axis=1)) / (x[3] - x[1])
                if dist <= .25:
                    links.append((iou-dist, a, b))
        for score, a, b in sorted(links, reverse=True):
            if any((c == a or d == b) and (c, d) != (a, b) and s >= score-.05
                   for s, c, d in links):
                continue
            ids[i, b] = ids[i-1, a]
        for b in now:
            if ids[i, b] < 0:
                ids[i, b] = counter
                counter += 1
    return ids


def packets(ts, frames, ids, boxes, body, horizon):
    """Construct histories without reading any future detections."""
    for row, t in enumerate(frames):
        h = history(ts, t, horizon)
        if h is None:
            continue
        for j, track in enumerate(ids[h[-1]]):
            if track < 0:
                continue
            match = ids[h] == track
            if not match.any(axis=1).all():
                continue
            b = body[h, match.argmax(axis=1)]
            visible = b[:, :, 2] >= .4
            common = visible[[-9, -5, -1]].all(axis=0)
            if common.sum() < 4 or visible.sum(axis=1).min() < 4:
                continue
            box = boxes[h[-1], j]
            yield dict(row=row, target=int(t), history=h, track=int(track), mask=common,
                       xy=b[..., :2].astype(float), valid=visible, conf=b[..., 2],
                       height=float(box[3]-box[1]), times=(ts[h]-ts[h[-1]])/1e6,
                       dt=float(ts[t]-ts[h[-1]])/1e6)


def forecasts(p, raw0, raw1):
    """Use actual observation intervals for both kinematic extrapolators."""
    x0, x1, x2 = p['xy'][[-9, -5, -1]]
    a, b, c = p['times'][[-9, -5, -1]]
    dt = p['dt']
    if not a < b < c == 0 or dt <= 0 or p['height'] <= 0:
        raise ValueError("invalid time or scale")
    v = (x2-x1)/(c-b)
    acc = 2*(v - (x1-x0)/(b-a))/(c-a)
    return dict(hold=x2, linear=x2 + v*dt,
                accel=x2 + v*dt + .5*acc*dt*(dt+c-b),
                raw=raw1, e2d=x2 + (raw1-raw0))


def distance(p, est, target, mask):
    if mask.sum() < 4:
        raise ValueError("too few joints")
    d = np.linalg.norm(est[mask]-target[mask], axis=1)/p['height']
    return float(np.quantile(d, .8))


def arm_turn(p):
    """Shoulder relative to wrist and change in elbow flexion, on visible sides."""
    x = p['xy'][[-9, -5, -1]]
    scores = [0.]
    for side in (0, 1):
        j = [side, side+2, side+4]
        if not p['mask'][j].all():
            continue
        shoulder, elbow, wrist = x[:, j].transpose(1, 0, 2)
        u, v = shoulder-elbow, wrist-elbow
        den = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
        if (den < 1).any():
            continue
        angle = np.arccos(np.clip((u*v).sum(axis=1)/den, -1, 1))/np.pi
        y = (shoulder-wrist)[:, 1]/p['height']
        scores.append(float(np.max(abs(np.diff(angle)) + abs(np.diff(y)))))
    return max(scores)


def past_scores(p, predictions):
    result = {'pre_'+k: distance(p, predictions[k], predictions['hold'], p['mask'])
              for k in ('linear', 'accel', 'e2d')}
    result['uncertain'] = float(1.-np.clip(p['conf'][-1, 4:6].min(), 0., 1.))
    result['arm'] = arm_turn(p)
    return result


def observed(p, ids, body, predictions):
    """Explicitly separate retrospective errors from estimates available at the cutoff."""
    i = p['target']
    match = np.flatnonzero(ids[i] == p['track'])
    if len(match) != 1:
        return None
    point = body[i, match[0]]
    mask = p['mask'] & (point[:, 2] >= .4)
    if mask.sum() < 4:
        return None
    actual = point[:, :2]
    scores = {k: distance(p, x, actual, mask) for k, x in predictions.items()}
    errors = {k: float(np.linalg.norm(x[mask]-actual[mask], axis=1).mean()/p['height'])
              for k, x in predictions.items()}
    return scores, errors, mask
