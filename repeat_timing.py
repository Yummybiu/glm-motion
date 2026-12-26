"""Audit annotated repetition periods. No training or inference.

Input: one JSON object per line, with id, intervals=[[start, stop], ...]
(half-open, frame indices in chronological order). Optional anchors=[frame, ...]
uses the same motion phase in each interval. null means unavailable.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from statistics import median


def eligible(left, right):
    a, b = left
    c, _ = right
    return abs(c - b) <= max(3, (b - a) / 4)


def shifted(value, base, pct=25):
    delta = abs(value - base)
    return delta >= 4 and delta * 100 >= pct * base


def compare(intervals, anchors=None):
    """Predict the next interval from the three preceding intervals.

    Each i is one-based. A missed anchor breaks continuity, never concatenate
    across the gap. Persistence refers to the same (pre-change) median.
    """
    valid = all(len(t) == 2 and all(type(v) is int for v in t)
                and 0 <= t[0] < t[1] for t in intervals)
    if not valid or any(b[0] <= a[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("need increasing starts and positive lengths")
    if anchors is None:
        anchors = [t[0] for t in intervals]
    if len(anchors) != len(intervals) or any(
        v is not None and (type(v) is not int or not a <= v < b)
        for v, (a, b) in zip(anchors, intervals)
    ):
        raise ValueError("need one anchor within each interval, or null")
    periods = []
    for i, (a, b) in enumerate(zip(anchors, anchors[1:])):
        ok = (a is not None and b is not None and b > a
              and eligible(intervals[i], intervals[i + 1]))
        periods.append(b - a if ok else None)
    checks = []
    for i in range(3, len(periods)):
        if None in periods[i - 3:i + 1]:
            continue
        ref = median(periods[i - 3:i])
        v = periods[i]
        after = periods[i + 1] if i + 1 < len(periods) else None
        change = shifted(v, ref)
        persistent = (after is not None and change and shifted(after, ref)
                      and (v - ref) * (after - ref) > 0)
        checks.append(dict(i=i + 1, period=v, reference=ref,
                           fast_or_slow=change, at20=shifted(v, ref, 20),
                           at30=shifted(v, ref, 30), has_next=after is not None,
                           persistent=persistent, within10=10 * abs(v - ref) <= v))
    return checks


def summarize(records):
    counts = Counter()
    seen = set()
    for r in records:
        key = r["id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("expected unique nonempty clip IDs")
        seen.add(key)
        intervals = r["intervals"]
        counts["files"] += 1
        counts["reps"] += len(intervals)
        for label in ("start", "phase"):
            if label == "phase" and "anchors" not in r:
                continue
            if label == "phase" and not isinstance(r["anchors"], list):
                raise ValueError("anchors must be a list")
            rows = compare(intervals, r["anchors"] if label == "phase" else None)
            values = {"eligible": len(rows)}
            for metric in ("fast_or_slow", "at20", "at30", "has_next", "persistent", "within10"):
                values[metric] = sum(x[metric] for x in rows)
            if label == "start":
                starts = {x["i"]: x for x in rows}
            else:
                values["start_flag_in_common"] = sum(starts[x["i"]]["fast_or_slow"] for x in rows)
                values["same_direction"] = sum(
                    x["fast_or_slow"] and starts[x["i"]]["fast_or_slow"]
                    and (x["period"] - x["reference"]) *
                    (starts[x["i"]]["period"] - starts[x["i"]]["reference"]) > 0
                    for x in rows)
            for k, n in values.items():
                counts[f"{label}_{k}_comparisons"] += n
                counts[f"{label}_{k}_files"] += int(n > 0)
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", help="path to a JSONL file")
    args = parser.parse_args()
    with open(args.input, encoding="utf-8-sig") as src:
        print(json.dumps(summarize(json.loads(s) for s in src if s.strip()), indent=2))
