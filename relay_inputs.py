"""Build a label-isolated two-step IndustReal routing experiment, without fitting."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import zipfile
from PIL import Image

from contact_track import read, require, save
from evidence_glm import sha

MODES = ("blank", "low", "full", "near")
SIZE, THUMB, TINY = (560, 315), (336, 189), (112, 63)
STEPS = (17, 20, 15, 18)


def cohort(labels, actions):
    intervals = {}
    with zipfile.ZipFile(actions) as src:
        for part in sorted(src.namelist()):
            for k, _, name, x, y in csv.reader(src.read(part).decode().splitlines()):
                intervals.setdefault((k, name), []).append((int(x[:-4]), int(y[:-4])))
    out = {}
    for f in sorted(labels.glob("*_main_*/PSR_labels_with_errors.csv")):
        k = f.parent.name
        with f.open(encoding="utf-8-sig", newline="") as file:
            events = [(int(t[:6]), int(n)) for t, n, *_ in csv.reader(file) if 15 <= int(n) <= 20]
        if sorted(n for _, n in events) != sorted(STEPS):
            continue
        row = {}
        for n in STEPS:
            t, = [t for t, code in events if n == code]
            name = "loosen_nut" if n in STEPS[:2] else "tighten_nut"
            found = [(x, y) for x, y in intervals.get((k, name), []) if x-3 <= t <= y+9 and y-x >= 6]
            if len(found) != 1:
                break
            x, y = found[0]
            row[str(n)] = dict(t=t, x=x, y=y, mid=(x+y)//2)
        if len({v["mid"] for v in row.values()}) != 4:
            continue
        if max(row[n]["y"] for n in ("17", "20")) >= min(row[n]["x"] for n in ("15", "18")):
            continue
        out.setdefault(k.split("_")[0], [k, row])
    return out


def check_state(path, row):
    with path.open(encoding="utf-8-sig", newline="") as f:
        states = [(int(t[:6]), list(map(int, rest))) for t, *rest in csv.reader(f)]
    require(all(i < j for (i, _), (j, _) in zip(states, states[1:])))
    for n in STEPS:
        t = row[str(n)]["t"]
        i, = [i for i, (v, _) in enumerate(states) if v == t]
        slot = 5 if n in (15, 17) else 6
        require(i > 0 and [s[slot] for _, s in states[i-1:i+1]] ==
                ([1, 0] if n in (17, 20) else [0, 1]), "step and state disagree")


def render(image, mode):
    if mode == "blank":
        return Image.new("RGB", SIZE, (128, 128, 128))
    if mode == "low":
        image = image.resize(TINY, Image.Resampling.LANCZOS)
    require(mode in (*MODES, "candidate"))
    return image.resize(THUMB if mode == "candidate" else SIZE, Image.Resampling.LANCZOS)


def pack_id(job):
    return sha(json.dumps(job, sort_keys=True).encode())


def serialize(path, jobs, images):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(jobs, sort_keys=True).encode())
        for k, data in sorted(images.items()):
            z.writestr(zipfile.ZipInfo(k+".png"), data)


def unpack(path):
    with zipfile.ZipFile(path) as z:
        jobs = json.loads(z.read("jobs.json"))
        images = {}
        for k, job in jobs.items():
            require(k == pack_id(job) and set(job) == {"options", "receipt"})
            require(len(job["options"]) == 2 and len(set(job["options"])) == 2)
            for h in [*job["options"], job["receipt"]]:
                if h not in images:
                    data = z.read(h+".png")
                    require(h == sha(data))
                    images[h] = Image.open(BytesIO(data)).convert("RGB")
                require(images[h].size == (SIZE if h == job["receipt"] else THUMB))
        require(set(z.namelist()) == {"jobs.json"} | {h+".png" for h in images})
    return jobs, images


def build(labels, actions, root):
    pool = cohort(labels, actions)
    require(len(pool) > 0)
    if (root/"pool.json").exists():
        require(read(root/"pool.json") == pool)
    root.mkdir(exist_ok=True, parents=True)
    jobs, images, rows, sources = {}, {}, [], {}
    for person, (clip, row) in sorted(pool.items()):
        check_state(labels/clip/"PSR_labels_raw.csv", row)

        def item(n, mode):
            t = row[str(n)]["mid"]+(2 if mode == "near" else 0)
            name = f"{clip}/rgb/{t:06d}.jpg"
            data = (labels/name).read_bytes()
            sources[name] = sha(data)
            im = Image.open(BytesIO(data)).convert("RGB")
            require(im.size == (1280, 720))
            buf = BytesIO()
            render(im, mode).save(buf, "PNG")
            h = sha(buf.getvalue())
            images[h] = buf.getvalue()
            return h

        opts = {15: item(15, "candidate"), 18: item(18, "candidate")}
        both = sorted(opts.values())
        require(both[0] != both[1])
        for first, second in [(17, 15), (20, 18)]:
            ids = {}
            for mode in MODES:
                job = dict(options=both, receipt=item(first, mode))
                h = pack_id(job)
                jobs[h] = job
                ids[mode] = h
            rows.append(dict(person=person, clip=clip, first=first, target=both.index(opts[second]),
                             options=[(15 if h == opts[15] else 18) for h in both], ids=ids))
    # Some annotated times are duplicates of a single decoded image.
    # Keep both tasks, but evaluate identical visual inputs just once.
    require(len(jobs) <= len(pool)*(2*len(MODES)-1))
    path = root/"input.zip"
    serialize(path, jobs, images)
    save(root/"key.json", dict(pool=pool, sources=sources, rows=rows, archive=sha(path.read_bytes())))
    print(len(pool), "trials,", len(jobs), "unique jobs,", len(sources), "source frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["labels", "actions", "root"]:
        parser.add_argument(arg, type=Path)
    ns = parser.parse_args()
    build(ns.labels, ns.actions, ns.root)
