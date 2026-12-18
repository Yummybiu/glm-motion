"""Create an anonymous 2x2 evidence bank from IndustReal maintenance recordings."""
import argparse
import csv
from collections import defaultdict
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from binding_glm import uid, require
from evidence_glm import sha, write
from wheel_views import points, center

STEPS = ("15", "18", "30")
DELAYS = (4, 8, 12, 16, 20)
EXCLUDE = ("08_main_0_1", "12_main_0_1", "16_main_0_1", "22_main_0_1", "24_main_0_1")


def read(p):
    return json.loads(p.read_bytes())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return [r for r in csv.reader(src) if r]


def match(events, actions):
    out = {}
    for label in STEPS:
        times = [t for t, c in events if c == label]
        if len(times) != 1:
            return None
        t = times[0]
        matches = [(a, b) for op, a, b in actions if op == "tighten_nut"
                   and a <= t+3 and t <= b+3 and b-a >= 9]
        if len(matches) != 1:
            return None
        a, b = matches[0]
        if any(a <= x <= b+24 and x != t for x, _ in events):
            return None
        out[label] = dict(start=a, end=b, step=t)
    return out if len({v["end"] for v in out.values()}) == 3 else None


def switches(spans, actions):
    found = {}
    for op, c, d in (("take_pin_short", "15", "18"), ("take_wheel", "18", "30")):
        hits = [(a, b) for label, a, b in actions if op == label and spans[c]["end"] <= a
                and b < spans[d]["start"] and b-a >= 5]
        if hits:
            a, b = min(hits)
            found[c] = dict(op=op, start=a, end=b)
    return found


def cohort(archive, root):
    table = defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for name in ("train.csv", "val.csv", "test.csv"):
            for k, _, op, x, y in csv.reader(z.read(name).decode().splitlines()):
                if "_main_" in k and k not in EXCLUDE:
                    table[k].append((op, int(Path(x).stem), int(Path(y).stem)))
    found = {}
    for k in sorted(table):
        events = [(int(Path(r[0]).stem), r[1]) for r in records(root/k/"PSR_labels_with_errors.csv")]
        roles = match(events, table[k])
        if roles:
            found.setdefault(k.split("_")[0], (k, roles))
    pool = dict(found.values())
    extras = {k: switches(v, table[k]) for k, v in pool.items()}
    require(len(pool) == 15 and sum(map(len, extras.values())) == 28)
    return pool, extras


def grid(record):
    a, b = record["start"], record["end"]
    require(b-a >= 9)
    return {"A": [(a+b)//2, b-4], **{str(d): [b+d-4, b+d] for d in DELAYS}}


def pose_scores(series):
    anchors = [center(x) for x in series["A"]]
    active = [x for x in anchors if x is not None]
    origin = np.mean(active, axis=0) if active else None

    def separation(hands):
        if origin is None:
            return 0.
        dist = [np.linalg.norm(np.asarray(x)-origin) for x in hands if x is not None]
        return min(320., float(min(dist))) if dist else 0.

    return {str(d): sum(map(separation, series[str(d)]))/2 for d in DELAYS}


def cases(clip):
    """All B choices are shared across the three A queries. Extra take events are separate."""
    items = clip["events"]
    for a in STEPS:
        left = items[a]["views"]["A"]
        for b in STEPS:
            for d in DELAYS:
                yield a, b, str(d), left+items[b]["views"][str(d)]
        if "change" in items[a]["views"]:
            yield a, "change", "change", left+items[a]["views"]["change"]


def pack(archive, root, out, people):
    pool, extra = cohort(archive, root)
    keys = sorted(k for k in pool if k.split("_")[0] in people)
    require(len(keys) == len(people) and len(keys) > 0)
    out.mkdir(exist_ok=True, parents=True)
    plan, index = {}, {}
    with zipfile.ZipFile(out/"views.zip", "x") as z:
        for k in keys:
            folder = root/k
            timelines = {c: grid(v) for c, v in pool[k].items()}
            for c, row in extra[k].items():
                timelines[c]["change"] = [row["end"]-4, row["end"]]
            times = {j for g in timelines.values() for seq in g.values() for j in seq}
            tracking = {int(Path(r[0]).stem): points(r) for r in records(folder/"hands.csv")
                        if int(Path(r[0]).stem) in times}
            require(times == set(tracking))
            pictures = {}
            for t in sorted(times):
                raw = (folder/"rgb"/f"{t:06d}.jpg").read_bytes()
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                require(image.size == (1280, 720))
                frame = image.resize((448, 252), Image.Resampling.LANCZOS)
                stream = io.BytesIO()
                frame.save(stream, "PNG", compress_level=2)
                data = stream.getvalue()
                h = sha(data)
                if h+".png" not in z.NameToInfo:
                    z.writestr(h+".png", data)
                pictures[str(t)] = dict(source=sha(raw), hands=tracking[t], digest=h)
            events = {}
            for code, g in timelines.items():
                signal = pose_scores({x: [tracking[t] for t in seq] for x, seq in g.items()})
                views = {x: [pictures[str(t)]["digest"] for t in seq] for x, seq in g.items()}
                events[code] = dict(times=g, views=views, pose=signal)
            index[k] = dict(events=events, pictures=pictures, spans=pool[k], changes=extra[k])
            for _, _, _, names in cases(index[k]):
                require(plan.setdefault(uid(names), names) == names)
        z.writestr("plan.json", json.dumps(plan, sort_keys=True))
    write(out/"index.json", index)
    print("recordings", len(index), "inputs", len(plan), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "root", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("people", nargs="+")
    args = cli.parse_args()
    pack(args.archive, args.root, args.output, args.people)
