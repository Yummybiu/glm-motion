"""Pair timing policies and answer readers on the same three repetitions.

Input JSONL contains one row per (group k, start i, phase j, sign, method m).
'center' denotes independent reference values at target times. 'at' is the
same reference sampled at the three chosen times. 'meas' contains estimates
shown to the reader. No method gets to use 'center', 'at' or 'hits' as input.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import product
import argparse
import gzip
import json

from sequence_metrics import assess, first_match


@dataclass(frozen=True)
class Trial:
    reference: tuple
    view: tuple
    gold: int
    pred: int
    supported: int
    joint: int


def triple(row, name, *, missing=False, boolean=False):
    values = tuple(row[name])
    if len(values) != 3 or any(
        type(x) is not (bool if boolean else int) and not (missing and x is None)
        for x in values
    ):
        raise ValueError("Invalid three observations for " + name)
    return values


def trial(row):
    if row.get("exists", 1) != 1:
        raise ValueError("Incomplete view")
    sign, pred = row["sign"], row["pred"]
    if type(sign) is not int or sign not in (-1, 1) or type(pred) is not int or pred not in (0, 1, 2):
        raise ValueError("Invalid direction or option")
    reference = triple(row, "center")
    at, hits = triple(row, "at", missing=True), triple(row, "hits", boolean=True)
    meas, times = triple(row, "meas"), triple(row, "ts")
    if not times[0] < times[1] < times[2]:
        raise ValueError("Time must increase across repetitions")
    if row["m"].startswith("cv_") and first_match(meas, sign) != pred:
        raise ValueError("Program answer disagrees with measurements")
    z = assess(reference, at, hits, sign, pred)
    return Trial(reference, (times, meas, at, hits), z["gold"], pred, z["supported"], z["joint"])


def compare(rows, policies=("body", "diff")):
    """Recompute evidence, wins, losses and direction pairs. Reject partial joins."""
    if len(policies) != 2 or len(set(policies)) != 2:
        raise ValueError("Choose two distinct timing policies")
    readers = ("cv", "glm")
    methods = [d + "_" + m for d, m in product(readers, policies)]
    table = {m: {} for m in methods}
    for r in rows:
        m = r["m"]
        if m not in table:
            continue
        k = r["k"], r["i"], r["j"], r["sign"]
        if k in table[m]:
            raise ValueError("Duplicate observation")
        table[m][k] = trial(r)
    keys = table[methods[0]].keys()
    if not keys or any(t.keys() != keys for t in table.values()):
        raise ValueError("Unmatched questions")
    if any((*k[:3], -k[3]) not in keys for k in keys):
        raise ValueError("Missing reverse question")
    totals = {m: Counter() for m in methods}
    contrasts = [(d + "_" + policies[1], d + "_" + policies[0]) for d in readers]
    contrasts += [("glm_" + m, "cv_" + m) for m in policies]
    gains = {a + "_vs_" + b: Counter() for a, b in contrasts}
    for k in keys:
        if len({t[k].reference for t in table.values()}) != 1:
            raise ValueError("Different references")
        for policy in policies:
            if table["cv_" + policy][k].view != table["glm_" + policy][k].view:
                raise ValueError("Different views for the two readers")
        for m, t in table.items():
            x, y = t[k], t[(*k[:3], -k[3])]
            if x.view != y.view or x.reference != y.reference:
                raise ValueError("View or reference depends on question direction")
            totals[m].update(n=1, supported=x.supported, joint=x.joint,
                             positives=int(x.gold != 2), positive_joint=x.joint * int(x.gold != 2),
                             false_positive=int(x.gold == 2 and x.pred != 2),
                             first=int(x.pred == 0))
            if k[-1] == 1:
                lane = ("none" if x.gold == y.gold else "one" if 2 in (x.gold, y.gold) else "two")
                totals[m][lane + "_pairs"] += 1
                totals[m][lane + "_supported"] += x.supported * y.supported
                totals[m][lane + "_joint"] += x.joint * y.joint
                totals[m][lane + "_first_twice"] += int(x.pred == y.pred == 0)
        for a, b in contrasts:
            x, y = table[a][k], table[b][k]
            c = gains[a + "_vs_" + b]
            for name, winner, other in (("win", x, y), ("loss", y, x)):
                discord = winner.joint * (1 - other.joint)
                c[name] += discord
                c["exclusive_" + name] += discord * (1 - other.supported)
                c["shared_" + name] += discord * other.supported
                for pos in (0, 1, 2):
                    c[name + "_gold_" + str(pos)] += discord * int(winner.gold == pos)
    return dict(methods=totals, contrasts=gains)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl")
    parser.add_argument("--policies", nargs=2, default=["body", "diff"])
    args = parser.parse_args()
    opener = gzip.open if args.jsonl.endswith(".gz") else open
    with opener(args.jsonl, "rt", encoding="utf-8") as stream:
        print(json.dumps(compare(map(json.loads, stream), args.policies), indent=2, sort_keys=True))
