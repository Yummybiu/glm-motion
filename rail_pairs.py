"""Select opposite orders before opening RGBs. Repeats stay in a separate stress set."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
from contact_track import require, save
from position_inputs import trace


def match(rows, tolerance=10):
    """Match on operation family and the nine non-target states at BOTH events."""
    reverse = [r for r in rows if r["order"] == "65"]
    forward = [r for r in rows if r["order"] == "56"]
    used, blocks, rejected = set(), [], []
    for r in sorted(reverse, key=lambda x: (x["gap"], x["name"])):
        pool = [s for s in forward if s["name"] not in used and s["stratum"] == r["stratum"]
                and abs(s["gap"]-r["gap"]) <= tolerance and s["person"] != r["person"]]
        if not pool:
            rejected.append(r)
            continue
        f = min(pool, key=lambda s: (abs(s["gap"]-r["gap"]), s["name"]))
        used.add(f["name"])
        blocks.append([f, r])
    return blocks, rejected


def select(root):
    rows, repeats, counts = [], [], Counter()
    files = sorted(root.glob("*/PSR_labels_raw.csv"))
    for file in files:
        name = file.parent.name
        person, family, *_ = name.split("_")
        _, events, states = trace(file.parent)
        rest = {t: list(s[:5]+s[7:]) for t, s in states}
        for (t, a, x), (u, b, y) in combinations(events, 2):
            if (x, y) != (1, 1):
                continue
            order = str(a)+str(b)
            counts[order] += 1
            row = dict(name=name, person=person, gap=u-t, times=[t, u], order=order,
                       stratum=[family, rest[t], rest[u]])
            if a == b:
                repeats.append(row)
            elif len(events) == 2:
                rows.append(row)
    blocks, other = match(rows)
    main = [r for block in blocks for r in block]
    require(len(set(r["name"] for r in main)) == len(main))
    require({r["name"] for r in main}.isdisjoint(r["name"] for r in repeats))
    return dict(files=len(files), counts=dict(counts), blocks=blocks, repeats=repeats, other=other)


def tasks(plan):
    return [r for b in plan["blocks"] for r in b]+plan["repeats"]+plan["other"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("labels", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    plan = select(args.labels)
    save(args.dest/"plan.json", plan)
    print(plan["files"], plan["counts"], len(plan["blocks"]), len(plan["repeats"]), len(plan["other"]))
