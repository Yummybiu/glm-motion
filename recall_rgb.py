"""RGB-only selectors over full images. No part labels, hand data, or GLM predictions."""
import argparse
import io
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from evidence_glm import sha, write
from procedure_audit import ensure
from recall_views import choose, HISTORY
from wheel_baselines import Streams, clip_features, norm
from wheel_matched import SCOPE
from wheel_score import read


def sharpness(im):
    x = np.asarray(im.convert("L"), dtype=float)
    y = x[:-2,1:-1]+x[2:,1:-1]+x[1:-1,:-2]+x[1:-1,2:]-4*x[1:-1,1:-1]
    return float(y.var())


def select(folder, batches, config, safe, dest):
    pool = {}
    paths = []
    for name in batches:
        path = folder/name
        paths.append(path/"history.zip")
        for k, v in read(path/"history_map.json").items():
            ensure(k not in pool, "Repeated window")
            raw = v["frames"]
            pool[k] = {d: raw[str(d)][0]["full"] for d in HISTORY}
            pool[k].update({4*i: f["full"] for i, f in enumerate(raw["original"])})
    images = {k: dict(views={"full": list(v.values())}) for k, v in pool.items()}
    start = perf_counter()
    vec, labels = clip_features(paths, images, ["full"], config, safe, SCOPE)
    elapsed = perf_counter()-start
    result = {}
    with Streams(paths) as z:
        for k, frames in pool.items():
            original = norm(np.mean([vec[frames[d]] for d in (0, 4, 8)], axis=0))
            votes = {key: {} for key in ("novelty", "semantic", "sharp")}
            for d in HISTORY:
                h = frames[d]
                raw = z.read(h+".png")
                ensure(sha(raw) == h, "Frame checksum")
                votes["sharp"][d] = sharpness(Image.open(io.BytesIO(raw)))
                votes["novelty"][d] = -float(vec[h] @ original)
                votes["semantic"][d] = float(vec[h] @ (labels[0]-labels[1]))
            result[k] = dict(chosen={mode: choose(scores) for mode, scores in votes.items()},
                             images=frames, votes=votes)
    write(dest, dict(data=result, weight=sha(safe.read_bytes()), seconds=elapsed, views=len(vec)))
    print(len(result), len(vec), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "config", "weights", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("batches", nargs="+")
    args = cli.parse_args()
    select(args.folder, args.batches, args.config, args.weights, args.dest)
