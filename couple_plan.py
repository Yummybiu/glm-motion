"""Predeclare subject separation and times before reading any evaluation image."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import zipfile

from contact_track import read, require, save
from evidence_glm import sha
from relay_inputs import check_state, cohort


def triplet(x, y, seen, fresh):
    m = (x+y)//2
    choices = [(len(set(ts) & seen), abs(w-m), -b, w, ts)
               for b in (2, 3) for w in range(x+b, y-b+1)
               for ts in [[w-b, w, w+b]]]
    if not choices:
        return
    overlap, _, _, _, ts = min(choices)
    if fresh and overlap:
        return
    return ts


def plan(labels, actions, pivot, prior):
    development = {r["person"] for r in read(pivot)["pool"].values() if r["complete"]}
    relay = cohort(labels, actions)
    assy = defaultdict(list)
    with zipfile.ZipFile(actions) as src:
        for name in sorted(src.namelist()):
            for k, _, op, x, y in csv.reader(src.read(name).decode().splitlines()):
                if op == "tighten_nut" and "_assy_" in k and int(y[:6])-int(x[:6]) >= 6:
                    assy[k].append((int(x[:6]), int(y[:6])))
    candidates = defaultdict(list)
    for k in sorted(assy):
        who = k.split("_")[0]
        if who in development:
            continue
        with (labels/k/"PSR_labels_with_errors.csv").open(encoding="utf-8-sig") as src:
            steps = [(int(t[:6]), code) for t, code, *_ in csv.reader(src)]
        with (labels/k/"PSR_labels_raw.csv").open(encoding="utf-8-sig") as src:
            raw = [(int(t[:6]), list(map(int, a))) for t, *a in csv.reader(src)]
        row = {}
        for s in ("15", "18"):
            t = next((t for t, code in steps if code == s), None)
            if t is None:
                continue
            i, = [j for j, (u, _) in enumerate(raw) if t == u]
            require(i > 0 and [a[5 if s == "15" else 6] for _, a in raw[i-1:i+1]] == [0, 1])
            g, _, x, y = min((max(x-t, t-y, 0), abs(x+y-2*t), x, y) for x, y in assy[k])
            views = triplet(x, y, set(prior[k]), True)
            if g <= 15 and views:
                row[s] = dict(x=x, y=y, t=t, gap=g, views=views)
        if len(row) == 2 and len({t for a in row.values() for t in a["views"]}) == 6:
            candidates[who].append((sum(e["gap"] for e in row.values()), k, row))
    out = {}
    for who, choices in sorted(candidates.items()):
        _, k, row = min(choices)
        out[k] = dict(split="assembly", person=who, earlier_pair=who in relay, events=row)
    for who, (k, row) in sorted(relay.items()):
        if who in development:
            continue
        check_state(labels/k/"PSR_labels_raw.csv", row)
        events = {s: dict(**e, views=triplet(e["x"], e["y"], set(prior[k]), False)) for s, e in row.items()}
        require(all(e["views"] for e in events.values()))
        out[k] = dict(split="maintenance", person=who, earlier_pair=True, events=events)
    require(out and not development.intersection(z["person"] for z in out.values()))
    return dict(pool=out, development=sorted(development), prior=sha_digest(prior),
                pivot=sha(pivot.read_bytes()), actions=sha(actions.read_bytes()))


def sha_digest(obj):
    import json
    return sha(json.dumps(obj, sort_keys=True).encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "actions", "pivot", "prior", "dest"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    v = plan(a.labels, a.actions, a.pivot, read(a.prior))
    if a.dest.exists():
        require(v == read(a.dest))
    else:
        save(a.dest, v)
    print(len(v["pool"]), "clips")
