"""CPU-only paired audit. Input has one 2x2 query-by-window score matrix per method and pair."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def compare(matrix, atol=1e-8):
    """Rows are queries, columns are clips. By convention the diagonal is the reference assignment."""
    if (len(matrix) != 2 or any(len(row) != 2 for row in matrix)
            or not all(math.isfinite(s) for row in matrix for s in row)
            or not math.isfinite(atol) or atol < 0):
        raise ValueError("Expected a finite 2x2 matrix and a nonnegative tolerance")
    (aa, ab), (ba, bb) = matrix
    a, b = aa - ab, bb - ba
    return dict(assignment=int(a + b > atol), tied=int(abs(a + b) <= atol),
                both=int(min(a, b) > atol), same_clip=int(a * b < 0))


def audit(pairs):
    """Require matched observations and unique (source, pair) keys."""
    seen, sources = set(), set()
    totals = {"baseline": Counter(), "candidate": Counter()}
    changes = {k: Counter() for k in ("assignment", "both")}
    for row in pairs:
        key = row["source"], row["pair"]
        if key in seen:
            raise ValueError("Duplicate source/pair key")
        seen.add(key)
        sources.add(row["source"])
        values = {k: compare(row[k]) for k in totals}
        for name, stats in values.items():
            totals[name].update(stats)
        for k, stats in changes.items():
            delta = values["candidate"][k] - values["baseline"][k]
            stats.update(wins=int(delta > 0), losses=int(delta < 0))
    if not seen:
        raise ValueError("No pairs")
    return dict(sources=len(sources), pairs=len(seen), counts=totals, changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    with args.jsonl.open(encoding="utf-8") as stream:
        print(json.dumps(audit(json.loads(line) for line in stream if line.strip()), indent=2))
