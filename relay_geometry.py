"""Exploratory, training-free controls for the toy chassis. No label or file-order inputs."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from contact_anchor import skin, fraction
from contact_track import pink, save
from evidence_glm import sha
from relay_inputs import unpack


def measure(pic):
    """Find a ring with a dark metal core, then measure to a nut next to fingers."""
    import cv2
    arr = np.asarray(pic.resize((448, 252), Image.Resampling.LANCZOS))
    mask, flesh = pink(arr), skin(arr)
    dark = (arr.max(axis=2) < 135) & (np.ptp(arr, axis=2) < 48)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    rings, parts = [], []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (9 <= area <= 1350 and 5 <= max(w, h) <= 54):
            continue
        c = centers[i]
        near = fraction(flesh, c, 3, 14)
        touch = 2*near+fraction(flesh, c, 14, 28)
        parts.append((i, c, touch))
        if not (100 <= area <= 1000 and min(w, h) >= .56*max(w, h)):
            continue
        r = .5*max(w, h)
        centre = np.array([x+(w-1)/2, y+(h-1)/2])
        core = fraction(dark, centre, 0, r*.38)
        rim = fraction(mask, centre, r*.43, r*.85)
        if core < .22 or rim < .43:
            continue
        val = 2*core+rim-.7*fraction(flesh, centre, r, 1.5*r)-np.linalg.norm(centre-[224, 155])/290
        rings.append((val, i, centre, 2*r))
    if not rings:
        return dict(distance=None, anchor=None, point=None)
    _, j, a, width = max(rings, key=lambda t: t[0])
    tips = []
    for i, c, touch in parts:
        d = np.linalg.norm(c-a)/width
        if i != j and 1.05 <= d <= 4.5 and touch > .08:
            tips.append((touch-.1*abs(d-2.45), c.tolist(), d))
    ans = dict(anchor=a.tolist(), width=width, distance=None, point=None)
    if tips:
        _, ans["point"], ans["distance"] = max(tips)
    return ans


def relative(q, a, b):
    if any(v is None for v in (q, a, b)):
        return 0.
    return abs(q-b)-abs(q-a)


def context(pic):
    p = np.asarray(pic.resize((112, 64)), float)/255.
    inside = np.zeros(p.shape[:2], bool)
    inside[8:56, 14:98] = True
    return dict(center=p[inside], edge=p[~inside])


def run(archive, dest):
    import cv2
    cv2.setNumThreads(1)
    jobs, pics = unpack(archive)
    geo = {k: measure(p) for k, p in pics.items()}
    contexts = {k: context(p) for k, p in pics.items()}
    out = {}
    for k, job in jobs.items():
        q, a, b = job["receipt"], *job["options"]
        row = dict(geometry=relative(*(geo[h]["distance"] for h in [q, a, b])))
        for j in ["center", "edge"]:
            def d(x):
                return float(np.mean((contexts[q][j]-contexts[x][j])**2))
            row[j] = d(b)-d(a)
        out[k] = row
    save(dest, dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()), rows=out, points=geo))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("dest", type=Path)
    run(**vars(cli.parse_args()))
