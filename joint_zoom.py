"""Repeat endpoint RTMPose with a preselected, label-free crop on the original pixels."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from motion_pool import check, digest, image, joints, load, write
from vision import MODELS, WEIGHTS, measure

SCALES = ("upper", "arm")


def window(track, side, mode="upper"):
    check(side in ("left", "right") and mode in SCALES)
    k = 5 if side == "left" else 6
    a = np.array(track["joints"], dtype=float)
    x, y, u, v = track["box"]
    base = max(v-y, (u-x)*4/3)
    check(base > 0 and a.shape == (17, 3) and np.isfinite(a).all())
    ids = [k, k+2, k+4]
    lo, hi = (.50, .90) if mode == "upper" else (.35, .80)
    if mode == "upper":
        ids.extend([0, 11-k])
    xy = a[ids, :2]
    lower, upper = xy.min(0), xy.max(0)
    center = (lower + upper) * .5
    w, h = upper - lower
    height = np.clip(1.15 * max(h, w*4/3), base*lo, base*hi)
    radius = np.array([.375, .5]) * height
    return np.concatenate([center-radius, center+radius]).tolist()


def remeasure(engine, images, ends, side, mode):
    boxes = [window(t, side, mode) for t in ends]
    start = perf_counter()
    obs = [joints(engine, im, box) for im, box in zip(images, boxes)]
    est = measure([dict(joints=r) for r in obs], side)
    check(len(obs) == 2 and est is not None)
    return dict(boxes=boxes, joints=obs, estimate=est, pose_s=round(perf_counter()-start, 6))


def run(root, folders, keys=None):
    import cv2
    from rtmlib import RTMPose
    cv2.setNumThreads(1)
    weight = MODELS / WEIGHTS[1]
    model = RTMPose(str(weight), device="cpu")
    check(model.session.get_providers() == ["CPUExecutionProvider"])
    for folder in folders:
        records = load(folder/"requests.json")["requests"]
        meta = load(folder/"pool_meta.json")
        manifest = load(folder/"pairs.json")["meta"]
        check(meta["engine"]["weights"][WEIGHTS[1]] == digest(weight))
        check(meta["source"] == manifest["requests"] == digest(folder/"requests.json"))
        recipe = dict(model=digest(weight), source=meta["source"], code=digest(Path(__file__)),
                      pairs=digest(folder/"pairs.json"), scales=SCALES)
        write(folder/"joint_meta.json", recipe, True)
        if keys:
            check(set(keys) <= {q["id"] for q in records})
        n = 0
        for q in records:
            k = q["id"]
            if keys and k not in keys:
                continue
            path = folder/"pool"/(k+".json")
            check(digest(path) == manifest["rows"][k])
            row = load(path)
            check(row["id"] == k and row["side"] == q["side"])
            if row["estimate"] is None:
                continue
            dest = folder/"zoom"/(k+".json")
            n += 1
            if dest.exists():
                check(load(dest)["input"] == digest(path))
                continue
            ends = row["tracks"][::3]
            views = [image(root, q, i) for i in (0, 3)]
            engine = SimpleNamespace(pose=model)
            out = {m: remeasure(engine, views, ends, q["side"], m) for m in SCALES}
            write(dest, dict(id=k, input=digest(path), results=out), True)
            if n % 20 == 0 or keys:
                print(folder.name, k, n, flush=True)
        print("ready", folder.name, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--keys", nargs="+")
    run(**vars(p.parse_args()))
