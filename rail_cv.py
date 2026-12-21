"""Non-generative controls: fixed projection, motion refinement and a frozen CLIP gallery."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from contact_track import read, require, save
from evidence_glm import sha
from rail_inputs import MODES, signed, ORDER


def read_inputs(root):
    key = read(root/"key.json")
    require(sha((root/"bundle.zip").read_bytes()) == key["archive"])
    for name in ["plan", "marks"]:
        require(sha((root/(name+".json")).read_bytes()) == key[name])
    plan = read(root/"plan.json")
    with zipfile.ZipFile(root/"bundle.zip") as z:
        jobs = json.loads(z.read("jobs.json"))
    require(len(jobs) == len(key["events"]) and {e["job"] for e in key["events"]} == set(jobs))
    for h, pack in jobs.items():
        require(sha(json.dumps(pack, sort_keys=True).encode()) == h and set(pack) == set(MODES))
        a, b, c = pack["axis"], pack["path"], pack["shuffle"]
        require(a["images"][0] == b["images"][0] == c["images"][0])
        require(b["point"] == a["point"] == c["point"] and b["axis"] == a["axis"] == c["axis"])
        require([b["path"][i] for i in ORDER] == c["path"])
        require(signed(a["point"], a["axis"]) == pack["scalar"]["distance"])
    return key, plan, jobs


def gallery(events, query, n):
    """Exclude the complete block and every recording of the query person."""
    pool = {i: [] for i in (5, 6)}
    for e in events:
        if (e["pair"] < 2*n and query["pair"]//2 != e["pair"]//2
                and e["person"] != query["person"]):
            pool[e["target"]].append(e["job"])
    require(len(pool[5]) == len(pool[6]) > 0)
    return pool


def decide(x):
    return None if x is None or x == 0 else (5 if x > 0 else 6)


def project(pack):
    return {k: signed(pack[k]["point"], pack[k]["axis"], pack[k].get("path"))
            for k in ("axis", "path", "shuffle")}


def run(root, config, weights):
    from hole_cv import clip_vectors
    key, plan, jobs = read_inputs(root)
    pics = {}
    with zipfile.ZipFile(root/"bundle.zip") as z:
        for h in sorted({h for pack in jobs.values() for v in pack.values() for h in v["images"]}):
            data = z.read(h+".png")
            require(sha(data) == h)
            pics[h] = Image.open(BytesIO(data)).convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
    vectors = clip_vectors(pics, config, weights)
    events = key["events"]
    out = {}
    for e in events:
        h = e["job"]
        refs = gallery(events, e, len(plan["blocks"]))
        def dist(ref, mode):
            a, b = jobs[h][mode]["images"], jobs[ref][mode]["images"]
            require(len(a) == len(b))
            return float(np.mean([vectors[x].astype(float) @ vectors[y].astype(float) for x, y in zip(a, b)]))
        margin = {}
        for mode in MODES:
            if mode != "scalar":
                s = [np.mean([dist(r, mode) for r in refs[k]]) for k in (5, 6)]
                margin[mode] = float(s[0]-s[1])
        out[h] = dict(margin=margin, geo=project(jobs[h]), support=len(refs[5]))
    save(root/"control.json", dict(archive=key["archive"], out=out,
                                   script=sha(Path(__file__).read_bytes()), model=sha(weights.read_bytes())))
    print("scored", len(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "config", "weights"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.root, a.config, a.weights)
