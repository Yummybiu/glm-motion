"""Later operation still in progress. Keep A and replace B by another chronological tightening."""
import argparse
import json
from pathlib import Path
import zipfile

from binding_glm import require, sha, uid, write
from binding_views import read


def later(records):
    for k, clip in records.items():
        for a, b in (("15", "18"), ("18", "30")):
            require(clip["spans"][a]["end"]+20 < clip["spans"][b]["start"])
            yield k, a, b, clip["events"][a]["views"]["A"]+clip["events"][b]["views"]["A"]


def pack(folder, batches, dest):
    images, plan = set(), {}
    with zipfile.ZipFile(dest, "x") as out:
        for b in batches:
            with zipfile.ZipFile(folder/b/"views.zip") as z:
                for _, _, _, names in later(read(folder/b/"index.json")):
                    plan[uid(names)] = names
                    for h in names:
                        if h not in images:
                            blob = z.read(h+".png")
                            require(sha(blob) == h)
                            out.writestr(h+".png", blob)
                            images.add(h)
        require(len(plan) == 30 and len(images) == 90)
        out.writestr("plan.json", json.dumps(plan, sort_keys=True))
    print(len(plan), len(images))


def clip_control(archive, config, weights, dest):
    import numpy as np
    from wheel_baselines import clip_features, norm
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
    items = {h: dict(views={"full": names}) for h, names in plan.items()}
    table, _ = clip_features(archive, items, ["full"], config, weights)
    def vec(seq):
        return norm(np.mean([table[h] for h in seq], axis=0))
    scores = {h: float(vec(v[:2]) @ vec(v[2:])) for h, v in plan.items()}
    write(dest, dict(scores=scores, weight=sha(weights.read_bytes()), archive=sha(archive.read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("batches", nargs="+")
    cli.add_argument("--clip", nargs=2, type=Path)
    a = cli.parse_args()
    if a.clip:
        clip_control(a.dest, *a.clip, a.folder/"shift_clip.json")
    else:
        pack(a.folder, a.batches, a.dest)
