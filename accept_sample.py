"""Lock one four-frame question per remaining PoseTrack source before inference."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from motion_pool import check, digest, load, write
from motion_select import rank, table, truth


def eligible_pair(a, b, side):
    if b is None or a["person_id"] != b["person_id"]:
        return False
    j = 5 if side == "left" else 6
    height = [x["bbox"][3] for x in (a, b)]
    if min(height) < 110:
        return False
    pts = np.array([x["keypoints"] for x in (a, b)]).reshape(2, 17, 3)[:, [j, j+4]]
    return bool(np.isfinite(pts).all() and pts[:, :, 2].min() > 0
                and truth([a, b], side)[1] >= .02 * np.mean(height))


def select(root, exclusions, out, limit=48):
    prev = load(exclusions)
    origins, people, seen = map(set, (prev["sequences"], prev["people"], prev["images"]))
    requests, gold = [], {}
    sources = [p for split in ("train", "val") for p in (root/"posetrack_data"/split).glob("*.json")
               if p.stem.split("_")[0] not in origins]
    for path in sorted(sources, key=lambda p: (rank("accept-v1", p.stem), p.as_posix())):
        prefix = path.stem.split("_")[0]
        if prefix in origins:
            continue
        paths, ix = table(load(path))
        files = {int(Path(p).stem): p for p in paths.values()}
        found = []
        for (track, t), a in ix.items():
            if a["person_id"] in people:
                continue
            for step in (2, 4):
                if any(t+i*step not in files for i in range(4)):
                    continue
                b = ix.get((track, t+3*step))
                for side in ("left", "right"):
                    if eligible_pair(a, b, side):
                        key = rank("accept-v1", path.stem, track, t, step, side)
                        found.append((key, track, t, step, side))
        for _, track, t, step, side in sorted(found):
            frames = [t+i*step for i in range(4)]
            names = [files[f] for f in frames]
            if not all((root/f).is_file() for f in names):
                continue
            hashes = [digest(root/f) for f in names]
            if len(set(hashes)) != 4 or seen.intersection(hashes):
                continue
            with Image.open(root/names[0]) as im:
                w, h = im.size
            a, b = ix[track, t], ix[track, frames[-1]]
            x, y, bw, bh = a["bbox"]
            click = [max(0, min(1, round(v*20)/20)) for v in ((x+bw/2)/w, (y+bh/2)/h)]
            k = "r%03d" % len(requests)
            requests.append(dict(id=k, side=side, click=click, files=names, frames=frames,
                                 width=w, height=h, sha256=hashes))
            gold[k] = dict(id=k, track=track, seq=path.stem, person=a["person_id"],
                           label=truth([a, b], side)[0])
            people.add(a["person_id"])
            origins.add(prefix)
            seen.update(hashes)
            break
        if len(requests) >= limit:
            break
    check(bool(requests))
    write(out/"requests.json", dict(requests=requests), True)
    write(out/"truth.json", gold, True)
    write(out/"acceptance_manifest.json", dict(sources=len(sources), count=len(requests),
          exclusions=digest(exclusions), code=digest(Path(__file__)), limit=limit,
          inputs=digest(out/"requests.json"), truth=digest(out/"truth.json")), True)
    print("sources", len(sources), "frozen", len(requests), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "exclusions", "out"):
        parser.add_argument(name, type=Path)
    select(**vars(parser.parse_args()))
