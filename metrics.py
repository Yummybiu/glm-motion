"""Recompute rates and a paired permutation control from aggregate counts."""

import json
from pathlib import Path


def micro_f1(row):
    tp, fp, fn = (row[key] for key in ("tp", "fp", "fn"))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else None


def hindsight(rows):
    """Look up correct answers after prediction, allowing one choice per question.

    Pair native and fixed outputs throughout. Under a uniform random permutation,
    each output pair meets each target with probability 1/n. Summing those terms
    gives the exact expected number of covered clips without sampling.
    """

    def covers(target, outputs):
        return all(target[i] in (outputs["native"][i], outputs["fixed"][i]) for i in (0, 1))

    n = sum(r["count"] for r in rows)
    individual = sum(r["count"] for r in rows if covers(r["target"], r))
    shared = sum(r["count"] for r in rows if r["target"] in (r["native"], r["fixed"]))
    random_matches = sum(
        t["count"] * p["count"] for t in rows for p in rows if covers(t["target"], p)
    )
    return individual, shared, random_matches / n


def pool(batches):
    """Sum query-level counts across batches over one shared index."""
    methods = {}
    for name in next(iter(batches.values()))["methods"]:
        methods[name] = {
            field: sum(data["methods"][name][field] for data in batches.values())
            for field in ("fields_exact", "sets_exact", "tp", "fp", "fn")
        }
    return {"valid": sum(data["valid"] for data in batches.values()), "methods": methods}


def main():
    report = json.loads((Path(__file__).with_name("reports") / "counts.json").read_bytes())
    motion = report["motion"]
    print("Method        Both correct   Opposite directions")
    for name, row in motion["methods"].items():
        print(
            f"{name:14}{row['pairs_correct']:2d}/{motion['n']}          "
            f"{row['opposite_correct']:2d}/{motion['opposite']}"
        )
    each, same, shuffled = hindsight(motion["pair_counts"])
    print(f"\nHindsight only (out of {motion['n']} clips, native + fixed)")
    print(f"Choose per question: {each}   Choose once per clip: {same}")
    print(f"Shuffle paired outputs, choose per question (expectation): {shuffled:.3f}")
    batches = report["retrieval"]["batches"]
    for batch, data in {**batches, "All": pool(batches)}.items():
        print(f"\n{batch}   method               exact fields   exact sets   micro-F1")
        for key, row in data["methods"].items():
            print(
                f"    {key:21}{row['fields_exact']:2d}/{data['valid']}          "
                f"{row['sets_exact']:2d}/{data['valid']}        {micro_f1(row):.3f}"
            )


if __name__ == "__main__":
    main()
