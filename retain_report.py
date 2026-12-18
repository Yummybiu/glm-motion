"""Aggregate comparisons, with no per-record data or model identifiers in the export."""
import argparse
from collections import Counter
from pathlib import Path
from contact_track import read, require, save
from retain_score import RADIUS, paired


def failure_groups(starts, ends, source, method):
    out = Counter()
    for key, row in ends.items():
        if row[method] <= RADIUS:
            out["hit"] += 1
        elif row["oracle"] <= RADIUS:
            out["recoverable_by_reranking"] += 1
        elif source[key]["coverage"] > RADIUS:
            out["candidate_missing"] += 1
        elif starts[key][method] <= RADIUS:
            out["correct_start_missed_end"] += 1
        else:
            out["wrong_start_no_track_hits"] += 1
    require(sum(out.values()) == len(ends))
    return dict(out)


def report(dest):
    counts = read(dest/"counts.json")
    trial = read(dest/"details.json")
    policy = read(dest/"switch_counts.json")
    cands = read(dest/"replay_counts.json")
    paths = read(dest/"replay_cases.json")
    start, end = paths["start"], paths["dense"]
    source = trial["roles"]["source"]
    require(set(start) == set(source) and set(end) == set(trial["roles"]["dense"]))
    for key, row in end.items():
        require(row["oracle"] <= min(row.values()))
        for name in ("fingers", "joint", "ring"):
            require((row[name] <= RADIUS) == (trial["roles"]["dense"][key][name] <= RADIUS))
    failures, gains = {}, {}
    for name in ("fingers", "joint", "exclude_quality", "exclude_fixed8"):
        failures[name] = failure_groups(start, end, source, name)
        gains[name] = dict(start=paired(start, name, "fingers"), dense=paired(end, name, "fingers"))
    cache = {}
    for source_name, lanes in counts["cache"].items():
        cache[source_name] = {}
        for lane, group in lanes.items():
            table = {}
            rows = trial["cache"][source_name][lane]["errors"]
            require(len(rows) == group["n"])
            for method, values in group["methods"].items():
                require(values["p12"] == sum(r[method] <= RADIUS for r in rows.values()))
                require(all(r["oracle"] <= r[method] for r in rows.values()) or method == "dense")
                table[method] = {k: v for k, v in values.items() if k in (
                    "p8", "p12", "p20", "changed_vs_quality", "classes", "vs_ref", "vs_hold")}
                table[method]["without_dev"] = group["without_dev"]["methods"][method]["p12"]
            cache[source_name][lane] = dict(n=group["n"], ref="quality", methods=table,
                                            timing=group["timing"],
                                            quality_hits_when_dependent=group["quality_hits_when_dependent"],
                                            n_without_dev=group["without_dev"]["n"])
    selections = {}
    for name in ("start", "dense"):
        groups = cands[name]
        selections[name] = {s: dict(n=g["n"], hits={m: x["p12"] for m, x in g["methods"].items()})
                            for s, g in groups.items()}
        selections[name]["thresholds"] = {
            m: [x["p8"], x["p12"], x["p20"]] for m, x in groups["all"]["methods"].items()}
    switch = {}
    for origin, sets in policy.items():
        switch[origin] = dict(forced_pair=sets["forced_pair"])
        for group in ("all", "known", "other", "dual"):
            v = sets[group]
            switch[origin][group] = dict(n=v["n"], methods={
                name: {k: val for k, val in x.items() if k in (
                    "p12", "old_hits", "both", "picked_old_for_new", "changed", "matched", "fallback")}
                for name, x in v["methods"].items()})
    first = counts["start"]
    controls = read(dest/"control_counts.json")
    for table in controls.values():
        for row in table.values():
            require(row["n_old"] == policy["joint"]["known"]["n"])
            require(row["n_new"] == policy["joint"]["all"]["n"])
            require(row["n_end"] == cands["second"]["n"])
            require(row["end"] == cands["second"]["methods"]["joint"]["p12"]+row["win"]-row["loss"])
    fixed = controls["8"]["tracker"]
    require(fixed["old"] == cache["auto"]["switch"]["methods"]["fixed8"]["p12"])
    require(fixed["new"] == policy["joint"]["all"]["methods"]["fixed8"]["p12"])
    require(fixed["end"] == cands["second"]["methods"]["exclude_fixed8"]["p12"])
    return dict(people=counts["people"], windows=counts["windows"], candidates=cands["candidates"],
                controls=controls,
                radius=RADIUS, threshold_order=[8, 12, 20],
                selections=selections, vs_fingers=gains, failures=failures, switch=switch,
                reference={n: {m: x["p12"] for m, x in first[n]["all"]["methods"].items()}
                           for n in ("source", "eligible", "dense")},
                replica_max_px=first["dense_replica_max_px"], alerts=counts["alerts"], cache=cache)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    save(args.out, report(args.dest))
