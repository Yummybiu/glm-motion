"""Paired scoring of four-frame and fixed-tool responses, using aggregate counts."""

import json
from pathlib import Path


COUNTS = Path(__file__).with_name("reports") / "pose_counts.json"


def score(table):
    """Keep the two questions paired. '-' is an invalid or missing prediction."""
    columns = table["columns"]
    if len(set(columns)) != len(columns) or columns[:3] != ["count", "target", "base"]:
        raise ValueError("Expected distinct columns beginning with count, target, base")
    result = {
        name: dict(n=0, both=0, opposite=0, opposite_both=0, missing=0,
                   gained=0, lost=0, changed=0)
        for name in columns[2:]
    }
    if not table["rows"]:
        raise ValueError("No observations")
    for record in table["rows"]:
        row = dict(zip(columns, record, strict=True))
        n, target = row["count"], row["target"]
        if type(n) is not int or n < 1 or target not in {"UU", "DD", "UD", "DU"}:
            raise ValueError("Invalid count or target")
        opposite = target[0] != target[1]
        base_ok = row["base"] == target
        for name, stats in result.items():
            answer = row[name]
            if len(answer) != 2 or set(answer) - set("UD-"):
                raise ValueError(f"Invalid answer pair for {name}")
            ok = answer == target
            stats["n"] += n
            stats["both"] += n * ok
            stats["opposite"] += n * opposite
            stats["opposite_both"] += n * (opposite and ok)
            stats["missing"] += n * answer.count("-")
            stats["gained"] += n * (ok and not base_ok)
            stats["lost"] += n * (base_ok and not ok)
            if "joint" in row:
                stats["changed"] += n * sum(a != b for a, b in zip(answer, row["joint"]))
    return result


def main():
    for table in json.loads(COUNTS.read_bytes()):
        print(f"\n{table['view']} / {table['seed']}")
        print("method       both     opposite    +/- vs base   missing   changed vs joint")
        for method, r in score(table).items():
            print(f"{method:12} {r['both']:2}/{r['n']}     "
                  f"{r['opposite_both']:2}/{r['opposite']}        "
                  f"+{r['gained']:2} -{r['lost']:2}       {r['missing']:2}       {r['changed']:2}")


if __name__ == "__main__":
    main()
