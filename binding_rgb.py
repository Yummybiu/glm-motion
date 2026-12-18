"""CLIP-only retrieval and visual selection. Cache per-image descriptors on CPU."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from binding_glm import require
from binding_views import cases, read
from evidence_glm import sha, write
from wheel_baselines import clip_features, norm


def compute(folder, batches, config, weights, dest):
    paths, manifests, samples = [], {}, {}
    for b in batches:
        archive = folder/b/"views.zip"
        manifests[b] = sha(archive.read_bytes())
        paths.append(archive)
        for record in read(folder/b/"index.json").values():
            for _, _, _, names in cases(record):
                samples[len(samples)] = dict(views={"full": names})
    start = perf_counter()
    table, _ = clip_features(paths, samples, ["full"], config, weights)
    elapsed = perf_counter()-start
    def vector(items):
        return norm(np.mean([table[h] for h in items], axis=0))
    scores = {}
    from binding_glm import uid
    for record in samples.values():
        images = record["views"]["full"]
        scores[uid(images)] = float(vector(images[:2])@vector(images[2:]))
    require(len(samples) == len(scores))
    write(dest, dict(scores=scores, images=len(table), archives=manifests, seconds=elapsed,
                     weight=sha(weights.read_bytes())))
    print(len(table), len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "config", "weights", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("batches", nargs="+")
    a = parser.parse_args()
    compute(a.folder, a.batches, a.config, a.weights, a.dest)
