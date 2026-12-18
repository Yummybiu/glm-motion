"""Rank fixed fastener candidates with current-frame cues and a separate delayed diagnostic."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from contact_anchor import skin, fraction
from contact_track import STEPS, frame, index, pink, read, require, save

SOURCES = ("point", "auto")
CUES = ("fingers", "ring", "pinch_device", "pinch_rgb", "joint", "late", "relative")
DECISIONS = (0, 4, 8, 12, 16)
TIPS = (5, 10, 15, 20, 25)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load_hands(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        pairs = [(int(Path(r[0]).stem), r[1:]) for r in csv.reader(f) if r and Path(r[0]).stem.isdigit()]
    require([t for t, _ in pairs] == list(range(len(pairs))))
    values = np.asarray([r for _, r in pairs], float).reshape(len(pairs), 2, 26, 2)
    # Preserve projected off-screen points for motion, never turn a missing wrist into (0,0).
    valid = (values != 0).any(axis=-1) & np.isfinite(values).all(axis=-1)
    return np.where(valid[..., None], values*.35, np.nan)


def affinity(c, hands, tips):
    """Thumb-index joint support with a small allowance for middle-finger contact."""
    best = 0.
    for hand in hands:
        p = np.asarray(hand, float)[list(tips)]
        if not np.isfinite(p).all():
            continue
        weights = np.exp(-np.square(p-c).sum(axis=1)/(2*20**2))
        pinch = np.sqrt(weights[0]*max(weights[1], .7*weights[2]))
        best = max(best, .7*pinch+.3*float(weights.max()))
    return float(best)


def contact(im, xy, sensor, rgb):
    point = np.asarray(xy)
    a = affinity(point, sensor, TIPS[:3])
    b = affinity(point, rgb, (4, 8, 12))
    hand = skin(im)
    patch = fraction(hand, point, 3, 14)*.67+fraction(hand, point, 14, 28)*.33
    return dict(pinch_device=a, pinch_rgb=b, joint=.55*patch+.45*max(a, b), patch=patch)


def relative_motion(images, xy):
    """Median displacement of the immediate vicinity relative to a wider annulus."""
    import cv2
    mask = np.zeros(images[0].shape[:2], np.uint8)
    p = tuple(np.rint(xy).astype(int))
    cv2.circle(mask, p, 43, 255, -1)
    first = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY)
    last = cv2.cvtColor(images[-1], cv2.COLOR_RGB2GRAY)
    pts = cv2.goodFeaturesToTrack(first, 80, .01, 3, mask=mask)
    if pts is None:
        return np.asarray(xy), 0.
    dest, ok, _ = cv2.calcOpticalFlowPyrLK(first, last, pts, None)
    rev, flag, _ = cv2.calcOpticalFlowPyrLK(last, first, dest, None)
    valid = (ok[:, 0] > 0) & (flag[:, 0] > 0) & (np.linalg.norm((rev-pts)[:, 0], axis=1) < 2.)
    d = np.linalg.norm(pts[:, 0]-xy, axis=1)
    delta = (dest-pts)[:, 0]
    inside = valid & (d <= 15)
    outside = valid & (d >= 22)
    if outside.sum() < 4 or inside.sum() < 2:
        return np.asarray(xy), 0.
    dv = np.median(delta[outside], axis=0)
    moved = np.median(delta[inside], axis=0)
    return np.asarray(xy)+moved, float(min(1., np.linalg.norm(moved-dv)/8.))


def build(bank, root, folder, dest):
    from contact_rank import proposals, hand_xy
    import cv2
    cv2.setNumThreads(1)
    cases, cache = {}, {}
    for part in ("dev", "more"):
        cache.update(read(folder/("seeds_"+part+".json")))
    for k, rec in index(bank).items():
        handpath = root/(k+"_main_0_1")/"hands.csv"
        hands = load_hands(handpath)
        detections = read(dest/"handmarks"/(k+".json"))
        require(detections["meta"]["code"] == sha(Path(__file__).with_name("retain_hands.py")))
        with handpath.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f) if r and Path(r[0]).stem.isdigit()]
        for j, step in enumerate(STEPS):
            t = rec["spans"][step]["end"]-4
            first, last = (frame(root, k, z, rec)[0] for z in (t, t+4))
            for z in (t, t+4):
                require(detections["rows"][str(z)]["source"] == rec["pictures"][str(z)]["source"])
            choices = proposals(first, rec["pictures"][str(t)]["hands"], hand_xy(rows[t]))
            require(len(choices) > 0)
            for c in choices:
                xy = c["xy"]
                c.update(contact(first, xy, hands[t], detections["rows"][str(t)]["points"]))
                end, motion = relative_motion([first, last], xy)
                b = contact(last, end, hands[t+4], detections["rows"][str(t+4)]["points"])
                c["late"] = .5*(c["joint"]+b["joint"])
                c["relative"] = .7*c["late"]+.3*motion
                c["motion"] = motion
            def pick(method):
                return max(range(len(choices)), key=lambda i: (choices[i][method], choices[i]["fingers"]))
            picks = {method: pick(method) for method in CUES}
            require(np.allclose(choices[picks["fingers"]]["xy"], read(folder/"seeds_fingers.json")[k][j]))
            cases[k+"_"+step] = dict(t=t, hand_file=sha(handpath), choices=choices, picks=picks,
                valid=int(np.isfinite(hands[t, :, 1, 0]).sum()), rgb=len(detections["rows"][str(t)]["points"]),
                starts=dict(point=cache[k][j], auto=choices[picks["joint"]]["xy"]))
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "root", "folder", "dest"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    cases = build(**vars(a))
    save(a.dest/"roles.json", cases)
    # Exclude all cues, including delayed features, from the tracking and caching API.
    save(a.dest/"starts.json", {key: row["starts"] for key, row in cases.items()})
    print(len(cases), "windows")
