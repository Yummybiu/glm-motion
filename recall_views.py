"""Take causal historical views around frozen procedure anchors; never pass event labels to GLM."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import numpy as np

from evidence_glm import sha, write
from procedure_audit import ensure
from wheel_views import box, center, points, render, WIDTH, HEIGHT

HISTORY = (-24, -20, -16, -12, -8, -4)
FIXED = -12
CASE = "18_assy_0_1"
REFERENCE = {2151: (2151, 2179, 2191), 2471: (2439, 2471, 2483), 3387: (3371, 3387, 3407)}


def windows(t, example):
    plans = {"original": (t, t+4, t+8)}
    plans.update({str(d): (t+d, t, t+8) for d in HISTORY})
    if example:
        plans["manual"] = REFERENCE[t]
        if t == 2151:
            plans.update(last=(2151, 2155, 2191), after=(2187, 2191, 2199))
    return plans


def choose(scores):
    """Prefer a higher score, then the planned fixed lag, then the most recent frame."""
    ensure(scores and set(scores) <= set(HISTORY), "Noncausal time")
    return max(scores, key=lambda k: (scores[k], -abs(k-FIXED), k))


def pose_lag(hands):
    current = [center(hands[d]) for d in (0, 8)]
    anchors = [v for v in current if v is not None]
    if not anchors:
        return FIXED, "no_anchor"
    focus = np.mean(anchors, axis=0)
    score = {}
    for d in HISTORY:
        visible = np.asarray([x for x in hands[d] if x is not None], dtype=float)
        if len(visible):
            distance = np.linalg.norm(visible-focus, axis=1).min()
            drift = np.linalg.norm(visible.mean(0)-focus)
            score[d] = (len(visible), float(distance-drift))
    if not score:
        return FIXED, "no_history"
    k = choose(score)
    return k, "two" if score[k][0] == 2 else "one"


def pixels(rgb, hands, mode):
    im = render(rgb, box(center(hands)), mode)
    stream = io.BytesIO()
    im.save(stream, "PNG", compress_level=2)
    return stream.getvalue()


def bundle(frozen, root, out, clips):
    data = json.loads((frozen/"matched_key.json").read_bytes())
    meta = {k: r for k, r in data.items() if r["clip"] in clips}
    ensure(len(meta) == 3*len(clips) and len(set(clips)) == len(clips) > 0, "Unknown clip")
    folders = {p.parent.name: p.parent for p in root.rglob("hands.csv")}
    out.mkdir(exist_ok=True, parents=True)
    private, plan = {}, {}
    with zipfile.ZipFile(out/"history.zip", "x") as z:
        for name in sorted(clips):
            folder = folders[name]
            group = sorted(k for k, r in meta.items() if r["clip"] == name)
            cases = {t: windows(meta[t]["time"], name == CASE) for t in group}
            required = {j for g in cases.values() for seq in g.values() for j in seq}
            with (folder/"hands.csv").open(encoding="utf-8-sig", newline="") as fp:
                poses = {int(Path(r[0]).stem): points(r) for r in csv.reader(fp)
                         if r and int(Path(r[0]).stem) in required}
            ensure(set(poses) == required, "Missing hand data")
            images = {}
            for j in sorted(required):
                raw = (folder/"rgb"/f"{j:06d}.jpg").read_bytes()
                pic = Image.open(io.BytesIO(raw)).convert("RGB")
                ensure(pic.size == (WIDTH, HEIGHT), "Unexpected dimensions")
                rec = dict(sha=sha(raw), bounds=box(center(poses[j])), hands=poses[j], frame=j)
                for mode in ("hand", "full"):
                    blob = pixels(pic, poses[j], mode)
                    h = sha(blob)
                    if h+".png" not in z.NameToInfo:
                        z.writestr(h+".png", blob)
                    rec[mode] = h
                images[j] = rec
            for tag in group:
                t = meta[tag]["time"]
                lag, status = pose_lag({d: poses[t+d] for d in (*HISTORY, 0, 8)})
                spec = dict(lag=lag, status=status, items={}, frames={})
                for code, frames in cases[tag].items():
                    spec["items"][code] = {}
                    for mode in ("full", "hand"):
                        names = [images[j][mode] for j in frames]
                        if code == "original":
                            ensure(names == meta[tag]["views"][mode], "Original inputs changed")
                        uid = sha("".join(names).encode())[:16]
                        ensure(uid not in plan or plan[uid]["images"] == names, "Hash collision")
                        plan[uid] = dict(images=names, generate=name == CASE)
                        spec["items"][code][mode] = uid
                    spec["frames"][code] = [images[j] for j in frames]
                private[tag] = spec
        z.writestr("plan.json", json.dumps(plan, sort_keys=True))
    write(out/"history_map.json", private)
    print("windows", len(meta), "inference triplets", len(plan))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for var in ("frozen", "root", "output"):
        cli.add_argument(var, type=Path)
    cli.add_argument("clips", nargs="+")
    a = cli.parse_args()
    bundle(a.frozen, a.root, a.output, a.clips)
