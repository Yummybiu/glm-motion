"""Exploratory contact-point proposal from local finger proximity before tracking."""
import argparse
from pathlib import Path

import numpy as np

from contact_track import STEPS, automatic, frame, index, pink, read, require, save


def skin(im):
    """Fixed RGB heuristic for this toy domain, not a general skin detector."""
    p = im.astype(np.int16)
    r, g, b = (p[..., i] for i in range(3))
    return (r > 58) & (g > 22) & (b > 14) & (r-g > 17) & (g-b > 2) & (r-b > 24)


def fraction(mask, xy, inner, outer):
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    r2 = (xx-xy[0])**2+(yy-xy[1])**2
    ring = (inner**2 <= r2) & (r2 < outer**2)
    return float(mask[ring].mean()) if ring.any() else 0.


def candidate(im, hands):
    import cv2
    ref, base, has_hand, _ = automatic(im, hands)
    n, _, stats, centers = cv2.connectedComponentsWithStats(pink(im).astype(np.uint8))
    flesh = skin(im)
    best = None
    for i in range(1, n):
        _, _, w, h, size = stats[i]
        if not (12 <= size <= 720 and max(w, h) <= 44):
            continue
        d = np.linalg.norm(centers[i]-ref)
        if d > (115 if has_hand else 180):
            continue
        near = fraction(flesh, centers[i], 3, 14)
        far = fraction(flesh, centers[i], 14, 28)
        value = 2*near+far-d/200
        if best is None or value > best[0]:
            best = (value, i)
    return centers[best[1]] if best else base


def make(bank, root):
    records = index(bank)
    out = {}
    for k, rec in sorted(records.items()):
        proposals = []
        for step in STEPS:
            t = rec["spans"][step]["end"]-4
            raw, _ = frame(root, k, t, rec)
            proposals.append(candidate(raw, rec["pictures"][str(t)]["hands"]).tolist())
        out[k] = proposals
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for p in ("bank", "root", "dest"):
        cli.add_argument(p, type=Path)
    a = cli.parse_args()
    save(a.dest, make(a.bank, a.root))
