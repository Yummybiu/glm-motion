"""Post-hoc reader control. Apply the prior CLIP reference classifier to the exact GLM triples."""
import argparse
from pathlib import Path

import numpy as np

from evidence_glm import sha, write
from procedure_audit import ensure
from recall_views import HISTORY
from wheel_baselines import clip_features, norm
from wheel_review import PARTS
from wheel_score import read


def compute(dev, frozen, folder, config, weights, dest, batches):
    train = {t: v for t, v in read(dev/"key.json").items() if v["split"] == "train"}
    meta = read(frozen/"matched_key.json")
    ensure(len(train) == 40 and len(meta) == 57 and not (
        {v["person"] for v in train.values()} & {v["person"] for v in meta.values()}), "Reference cohort")
    weight = sha(weights.read_bytes())
    ensure(weight == read(dev/"clip.json")["weight_hash"] == read(folder/"rgb.json")["weight"], "CLIP mismatch")
    modes = ("full", "hand")
    views = {}
    for name in batches:
        for tag, v in read(folder/name/"history_map.json").items():
            ensure(tag not in views, "Repeated clip")
            views[tag] = {k: {m: [f[m] for f in v["frames"][k]] for m in modes}
                          for k in ("original", *map(str, HISTORY))}
    ensure(set(views) == set(meta) and all(
        views[t]["original"][m] == r["views"][m] for t, r in meta.items() for m in modes), "Input drift")
    # No test label or candidate order is used to build the reader.
    packets = list(train.values())+[dict(views=g) for v in views.values() for g in v.values()]
    archives = [dev/"views.zip"]+[folder/name/"history.zip" for name in batches]
    table, _ = clip_features(archives, dict(enumerate(packets)), modes, config, weights)

    def vector(items):
        return norm(np.mean([table[h] for h in items], axis=0)).astype(float)

    control = {}
    offsets = {}
    for m in modes:
        centers = []
        for side in PARTS:
            vectors = [vector(r["views"][m]) for r in train.values() if r["side"] == side]
            ensure(len(vectors) == 20, "Unbalanced bank")
            centers.append(np.mean(vectors, axis=0))
        a, b = centers
        control[m] = {t: {k: float((vector(g[m])-(a+b)/2) @ (a-b)) for k, g in v.items()}
                      for t, v in views.items()}
        old = read(frozen/"clip.json")["scores"][m]["prototype"]
        offsets[m] = max(abs(control[m][t]["original"]-v) for t, v in old.items() if t in meta)
        ensure(offsets[m] < 1.e-5, "Previous reader not replicated")
    write(dest, dict(data=control, weight=weight, views=len(table), offsets=offsets,
                     manifests={name: sha((folder/name/"history_map.json").read_bytes()) for name in batches}))
    print("CLIP inputs", len(table), "maximum score drift", offsets)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "frozen", "folder", "config", "weights", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("batches", nargs="+")
    a = cli.parse_args()
    compute(a.dev, a.frozen, a.folder, a.config, a.weights, a.dest, a.batches)
