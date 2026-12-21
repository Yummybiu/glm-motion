"""Replay a one-frame buffer. Forecasts are external, frozen and optional. No future images used."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from contact_anchor import candidate
from contact_track import require, read, save
from relay_geometry import measure as detect
from retain_forecast import forecasts, history, measure
from retain_roles import load_hands, sha


def view(hands, rgb, t, prediction=None):
    """Only current RGB plus hands up to and including t. Coordinates on 448 x 252 grid."""
    h = history(hands, t)
    now = hands[t]
    centers = []
    for hand in now:
        tips = hand[[5, 10]]
        centers.append((tips.mean(0)/.35).tolist() if np.isfinite(tips).all() else None)
    small = np.asarray(rgb.resize((448, 252), Image.Resampling.LANCZOS))
    p = candidate(small, centers)
    out = measure(small, p, now, forecasts(h, prediction))
    out["xy"] = p.tolist()
    out["geometry"] = detect(rgb)
    return out


def inside(xy):
    return 0 <= xy[0] < 448 and 0 <= xy[1] < 252


def picks(frames, mid, guard=False):
    require(mid in frames)
    times = sorted(frames)
    result = dict(first=times[0], middle=mid, last=times[-1])
    for family in ["quality", *sorted(frames[mid]["risks"])]:
        def score(t):
            row = frames[t]
            bonus = 0 if family == "quality" else row["risks"][family]
            return row["quality"]+.5*bonus, t
        valid = [t for t in times if not guard or inside(frames[t]["xy"])]
        # Keep a fixed frame for backends that can still operate without a sensor proposal.
        result[family] = max(valid, key=score) if valid else mid
    return result


def run(labels, plan, dest, external=None):
    import cv2
    cv2.setNumThreads(1)
    source = read(plan)["pool"]
    ext = read(external) if external else None
    if ext is not None:
        require(sha(plan) == ext["inputs"] and ext["delta"] <= 1.e-4)
    data = dict(plan=sha(plan), model=None if ext is None else ext["model"], hands={}, rows={}, picks={})
    for k, rec in source.items():
        f = labels/k/"hands.csv"
        samples = load_hands(f)
        data["hands"][k] = sha(f)
        if ext is not None:
            require(ext["hands"][k] == data["hands"][k])
        data["rows"][k], data["picks"][k] = {}, {}
        for s, event in rec["events"].items():
            if "views" not in event:
                continue
            frames = {}
            for t in event["views"]:
                p = labels/k/"rgb"/f"{t:06d}.jpg"
                pred = None if ext is None else ext["rows"][k][str(t)]
                with Image.open(p) as rgb:
                    require(rgb.size == (1280, 720))
                    z = view(samples, rgb.convert("RGB"), t, pred)
                frames[t] = dict(z, sha=sha(p))
            data["picks"][k][s] = picks(frames, event["mid"])
            data["rows"][k][s] = {str(t): r for t, r in frames.items()}
    save(dest, data)
    print(len(source), "clips", sum(len(d) for d in data["picks"].values()), "actions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("labels", "plan", "dest"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--external", type=Path)
    run(**vars(cli.parse_args()))
