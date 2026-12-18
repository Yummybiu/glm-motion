"""Additional frozen image baselines. No fine-tuning or nearest neighbors from the same operator."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from contact_track import read, save, require, STEPS
from contact_views import OFFSETS, ROUTES
from wheel_baselines import clip_features

PROMPTS = ("a clear unobstructed view of a pink nut mounted on a white toy car",
           "fingers cover a small nut while assembling a toy car")


def extract(folder, config, weights, visibility):
    archive = folder/"contact.zip"
    info = read(folder/"contact.json")
    ref = info["entries"]
    marked = read(visibility)
    require(info["archive"] == sha256(archive.read_bytes()).hexdigest())
    meta = {k: dict(views={"full": [v["digest"]]}) for k, v in ref.items()}
    vectors, texts = clip_features(archive, meta, ["full"], config, weights, PROMPTS)
    result = {}
    for route in ROUTES:
        samples = []
        for k, v in ref.items():
            if "_"+route+"_" not in k:
                continue
            p, step, _, d = k.split("_")
            if int(d) not in OFFSETS[1:]:
                continue
            samples.append((k, p, v["digest"], int(d) in marked[p][STEPS.index(step)]))
        for key, person, digest, _ in samples:
            u = vectors[digest]
            adjacent = sorted(((float(u @ vectors[h]), h, label) for _, p, h, label in samples
                               if p != person and digest != h), reverse=True)
            require(len(adjacent) >= 5)
            result[key] = dict(zero=float(u @ (texts[0]-texts[1])),
                               neighbor=sum(int(truth) for _, _, truth in adjacent[:5])/5,
                               margin=max(v for v, _, t in adjacent if t)-max(v for v, _, t in adjacent if not t))
    save(folder/"rgb_local.json", dict(scores=result, archive=info["archive"], labels=sha256(visibility.read_bytes()).hexdigest(),
                                      weights=sha256(weights.read_bytes()).hexdigest(), code=sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "config", "weights", "visibility"):
        cli.add_argument(k, type=Path)
    extract(**vars(cli.parse_args()))
