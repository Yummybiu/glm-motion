"""Anonymous ordered RGB triplets and two point hypotheses, never source IDs, ranks or label keys."""
from io import BytesIO
from pathlib import Path
import argparse
import json
from zipfile import ZipFile, ZipInfo

from PIL import Image
from contact_track import read, require, save
from evidence_glm import sha
from couple_plan import sha_digest


def store(tasks, key, h, name, frames, points, kind):
    if len(points) != 2 or points[0] == points[1]:
        return
    # Salt both choices equally; never order by quality or correctness.
    rev = sha_digest([h, points[0]]) > sha_digest([h, points[1]])
    opts = points[::-1] if rev else points
    task = dict(frames=frames, points=opts, kind=kind)
    id_ = sha_digest(task)
    tasks[id_] = task
    key.setdefault(h, {})[name] = dict(id=id_, flip=rev)


def export(root, tasks, key, name):
    with ZipFile(root/"frames.zip") as src, ZipFile(root/(name+".zip"), "w") as out:
        bank = {}
        for t in tasks.values():
            frames = []
            for h in t["frames"]:
                if h not in bank:
                    raw = src.read(h+".png")
                    im = Image.open(BytesIO(raw))
                    require(im.size == (560, 315))
                    bank[h] = sha(raw)
                    out.writestr(ZipInfo(bank[h]+".png"), raw)
                frames.append(bank[h])
            t["frames"] = frames
        out.writestr(ZipInfo("jobs.json"), json.dumps(tasks, sort_keys=True))
    save(root/(name+"_map.json"), dict(digest=sha((root/(name+".zip")).read_bytes()), rows=key))


def main(root):
    lookup, state = read(root/"key.json"), read(root/"candidates.json")
    require(set(lookup) == set(state["rows"]))
    for name, path in [("key", "key.json"), ("plan","plan.json"), ("inputs","frames.zip")]:
        require(state["meta"][name] == sha((root/path).read_bytes()))
    tasks, keys = {}, {}
    for h, row in state["rows"].items():
        frames = lookup[h]["frames"]
        require(h == frames[1])
        for field in ["rgb", "hands"]:
            opts = row[field]["candidates"]
            store(tasks, keys, h, field, frames, [r["p"] for r in opts], "nut")
        opts = row["rgb"]["candidates"]
        if opts:
            store(tasks, keys, h, "ends", frames, [opts[0]["p"], opts[0]["q"]], "role")
    export(root, tasks, keys, "auto")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    main(**vars(cli.parse_args()))
