"""Read-only measurements. No torch, learned classifier, optimised threshold or tuning loop."""
from math import comb
import numpy as np

from contact_track import require
from relay_score import choice, stats


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    require(np.all(np.isfinite(v)) and np.all(n > 0), "Missing or non-finite embedding")
    return v/n


def signed_summary(x):
    x = np.asarray(x, float).ravel()
    require(len(x) > 0 and np.isfinite(x).all())
    pos, neg = int((x > 0).sum()), int((x < 0).sum())
    n = pos+neg
    p = min(1., 2*sum(comb(n, i) for i in range(min(pos, neg)+1))/2**n)
    return dict(win=pos, loss=neg, tie=len(x)-n, median=round(float(np.median(x)), 8),
                sign_p=round(p, 6))


def trials(signed):
    """Signed margins toward truth. Rows are recordings, never different views of one question."""
    x = np.asarray(signed, float)
    require(x.ndim == 2 and x.shape[1] == 2)
    return [[None if choice(v) is None else int(v > 0) for v in row] for row in x]


def measure(margins):
    x = np.asarray(margins, float)
    t = trials(x)
    # Two single-query rankings versus the separately named, joint one-to-one diagnostic.
    s = stats(t)
    s.update(people=len(t), joint=signed_summary(x.sum(axis=1)), split=(x > 0).sum(axis=0).tolist())
    return s


def match(source, options):
    """Scores only, correct column first for reporting. No previous answer or other query used."""
    q, a = unit(source), unit(options)
    require(q.shape == a.shape and q.ndim == 3 and q.shape[1] == 2)
    return np.sum(q*(a-a[:, ::-1]), axis=-1)


def reference(x):
    """Use other people's labelled unit vectors. Exclude both slots of the held-out recording."""
    z = unit(x)
    require(z.ndim == 3 and z.shape[1] == 2 and len(z) >= 2)
    out = []
    for i in range(len(z)):
        refs = np.delete(z, i, axis=0).mean(0)
        out.append(np.sum(z[i]*(refs-refs[::-1]), axis=-1))
    return np.array(out)


def distance(a, b):
    return np.maximum(0., 1-np.sum(unit(a)*unit(b), axis=-1))


def decode(scores, targets):
    """N people x two opposite queries x two candidate orders, in displayed A-B coordinates."""
    scores = np.asarray(scores, float)
    t = np.asarray(targets, int)
    require(scores.shape == t.shape+(2,) and t.shape[1] == 2)
    require(np.isin(t, (0, 1)).all() and (t.sum(1) == 1).all())
    signed = scores*(1-2*t)[..., None]*np.array([1, -1])
    a, b = signed[..., 0], signed[..., 1]
    stable = np.where(np.sign(a) == np.sign(b), a, 0)
    delta = scores[:, 0]-scores[:, 1]
    return dict(first=measure(a), reverse=measure(b), stable=measure(stable),
                balanced=measure((a+b)/2), arg_a=int((scores > 0).sum()),
                arg_b=int((scores < 0).sum()), changed=int(np.count_nonzero(delta)),
                switched=int((scores[:, 0]*scores[:, 1] < 0).sum()),
                delta_abs_median=round(float(np.median(abs(delta))), 8),
                range=[float(scores.min()), float(scores.max())])
