"""Hold out the remaining IndustReal maintenance clips. First cycle only, no image-based filtering."""
import argparse
import csv
from pathlib import Path
import zipfile
from collections import defaultdict
from contact_track import save, require, read
from evidence_glm import sha


def clocks(x, y):
    """Up to five observations spaced 0.4 s apart around the annotated action midpoint."""
    require(y-x >= 6 and x >= 11)
    mid = (x+y)//2
    return [i for i in range(mid-8, mid+9, 4) if x <= i <= y]


def prepare(labels, actions, previous, dest):
    old = read(previous)
    excluded = {v[0] for v in old["pool"].values()}
    intervals = defaultdict(list)
    with zipfile.ZipFile(actions) as src:
        for split in sorted(src.namelist()):
            for k, _, op, x, y in csv.reader(src.read(split).decode().splitlines()):
                if op in ("tighten_nut", "loosen_nut") and int(y[:6])-int(x[:6]) >= 6:
                    intervals[k, op].append((int(x[:6]), int(y[:6])))
    pool = {}
    for file in sorted(labels.glob("*_main_*/PSR_labels_with_errors.csv")):
        k = file.parent.name
        if k in excluded:
            continue
        with file.open(encoding="utf-8-sig", newline="") as f:
            steps = [(int(t[:6]), int(s)) for t, s, *_ in csv.reader(f) if 15 <= int(s) <= 20]
        with (file.parent/"PSR_labels_raw.csv").open(encoding="utf-8-sig", newline="") as f:
            raw = [(int(t[:6]), list(map(int, a))) for t, *a in csv.reader(f)]
        events = {}
        for t, code in steps:
            if code in (17, 20) and any(n in events for n in ("15", "18", "16", "19")):
                break
            if str(code) in events:
                continue
            slot = 5 if code < 18 else 6
            pos, = [i for i, (u, _) in enumerate(raw) if u == t]
            require(pos > 0)
            change = [raw[pos-1][1][slot], raw[pos][1][slot]]
            require(change == ([1, 0] if code in (17, 20) else
                               [0, -1] if code in (16, 19) else [0, 1]))
            op = "loosen_nut" if code in (17, 20) else "tighten_nut"
            ranks = sorted((max(x-t, t-y, 0), abs(x+y-2*t), x, y) for x, y in intervals[k, op])
            e = dict(t=t, change=change)
            if ranks and ranks[0][0] <= 40:
                gap, _, x, y = ranks[0]
                if (op == "loosen_nut" and y > t+100) or (y < t-40):
                    raise ValueError(k)
                e.update(x=x, y=y, mid=(x+y)//2, gap=gap, views=clocks(x, y))
            events[str(code)] = e
        require({"17", "20"} <= set(events))
        good = [e["mid"] for e in events.values() if "mid" in e]
        require(len(set(good)) == len(good))
        complete = all("mid" in events.get(s, {}) for s in ("17", "20", "15", "18"))
        pool[k] = dict(events=events, complete=complete, person=k.split("_")[0],
                       old_person=k.split("_")[0] in old["pool"])
    require(len(pool) > 0 and not (set(pool) & excluded))
    obj = dict(pool=pool, previous=old["archive"], labels=sha(actions.read_bytes()))
    if dest.exists():
        require(obj == read(dest))
    else:
        save(dest, obj)
    return obj


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "actions", "previous", "dest"):
        cli.add_argument(k, type=Path)
    data = prepare(**vars(cli.parse_args()))
    print("clips", len(data["pool"]), "complete", sum(v["complete"] for v in data["pool"].values()))
