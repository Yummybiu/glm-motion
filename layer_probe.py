"""Nonparametric cross-session probes for a frozen frame or clip encoder.

Supports (and their order) must be selected independently of class labels.
Returned distances are query x frame x support. Each support can contribute
only one match per query frame. Clip vectors use a single frame.
"""
import numpy as np


def _groups(groups, n):
    groups = np.asarray(groups, dtype=object)
    if groups.shape != (n,) or not all(isinstance(s, str) and s for s in groups):
        raise ValueError("Missing session identifier")
    return groups


class FrameProbe:
    """Cache a Gram matrix. Only eligible support rows determine the center."""

    def __init__(self, features, sessions):
        f = np.asarray(features, dtype=np.float64)
        if f.ndim != 3 or min(f.shape) < 1 or not np.isfinite(f).all():
            raise ValueError("Expected finite clips x frames x features")
        self.n, self.t, dim = f.shape
        self.groups = _groups(sessions, self.n)
        z = f.reshape(-1, dim)
        self.gram = z @ z.T
        if not np.isfinite(self.gram).all():
            raise ValueError("Non-finite Gram matrix")

    def _index(self, indices):
        a = np.asarray(indices)
        if (a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or
                min(a) < 0 or max(a) >= self.n or len(set(a.tolist())) != len(a)):
            raise ValueError("Invalid or duplicate clip positions")
        return a.astype(int)

    def compare(self, queries, supports):
        """Cosine dissimilarity after centering on other-session references."""
        qs, bank = self._index(queries), self._index(supports)
        out = np.full((len(qs), self.t, len(bank)), np.inf)
        for session in sorted(set(self.groups[qs])):
            qi = np.flatnonzero(self.groups[qs] == session)
            bi = np.flatnonzero(self.groups[bank] != session)
            if not len(bi):
                raise ValueError("No eligible other-session support")
            x = (qs[qi, None] * self.t + np.arange(self.t)).ravel()
            y = (bank[bi, None] * self.t + np.arange(self.t)).ravel()
            xy = self.gram[np.ix_(x, y)]
            mu_x = xy.mean(1)
            mu_y = self.gram[np.ix_(y, y)].mean(1)
            mu2 = mu_y.mean()
            diag = self.gram.diagonal()
            xx = diag[x] - 2 * mu_x + mu2
            yy = diag[y] - 2 * mu_y + mu2
            if min(xx.min(), yy.min()) <= 0:
                raise ValueError("Zero-length centered representation")
            norm = np.sqrt(xx[:, None] * yy[None, :])
            sim = (xy - mu_x[:, None] - mu_y[None, :] + mu2) / norm
            scores = sim.reshape(len(qi), self.t, len(bi), self.t).max(-1)
            out[np.ix_(qi, np.arange(self.t), bi)] = 1. - np.clip(scores, -1., 1.)
        return out


def paired_controls(distances, labels, support_labels, classes=(2, 4)):
    """Fix a same-class and a competing support per query using geometry.

    Labels define the diagnostic subset only. Never pass the returned pairs
    or the difficulty ordering to an acquisition algorithm or a classifier.
    """
    d = np.asarray(distances, dtype=float)
    y, bank = np.asarray(labels), np.asarray(support_labels)
    if (d.ndim != 3 or min(d.shape) == 0 or y.shape != (len(d),)
            or bank.shape != (d.shape[2],) or len(classes) != 2
            or classes[0] == classes[1] or np.isnan(d).any() or (d < 0).any()):
        raise ValueError("Invalid diagnostic inputs")
    q = np.flatnonzero(np.isin(y, classes))
    cost = d[q].mean(1)
    same = y[q, None] == bank
    rival = (~same) & np.isin(bank, classes)
    match = np.where(same, cost, np.inf).argmin(1)
    other = np.where(rival, cost, np.inf).argmin(1)
    i = np.arange(len(q))
    good, bad = cost[i, match], cost[i, other]
    if not len(q) or not (same[i, match].all() and rival[i, other].all()
                          and np.isfinite(good).all() and np.isfinite(bad).all()):
        raise ValueError("Each query needs both types of reference")
    order = np.argsort(bad / np.maximum(good, 1e-12), kind="stable")
    return q[order], match[order], other[order]


def score_pairs(d, pairs):
    """Return +1 for a correct rank, -1 for an incorrect rank, 0 for a tie."""
    q, a, b = (np.asarray(x) for x in pairs)
    z = np.asarray(d, dtype=float)
    if (z.ndim != 3 or not z.shape[1] or q.ndim != 1 or not len(q)
            or a.shape != q.shape or b.shape != q.shape or np.any(a == b)
            or any(i.dtype.kind not in "iu" or i.min() < 0 or i.max() >= bound
                   for i, bound in ((q, len(z)), (a, z.shape[2]), (b, z.shape[2])))):
        raise ValueError("Invalid pairs")
    x, y = z[q, :, a], z[q, :, b]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Pair includes excluded reference")
    return np.sign(y.mean(1) - x.mean(1)).astype(int)
