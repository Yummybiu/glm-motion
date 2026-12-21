"""Publishable aggregates only. Per-view and per-person files remain outside the repository."""
import argparse
from pathlib import Path
from contact_track import read, require, save
from pivot_tasks import ORDER


def compact(root):
    plan = read(root/"plan.json")["pool"]
    prior = read(root/"existing.json")
    score = read(root/"score.json")
    alerts = read(root/"alarms.json")
    shaft = read(root/"shaft.json")
    language = read(root/"language.json")
    selected = read(root/"selected.json")
    groups = score["groups"]
    require(set(prior) == set(plan))
    n = groups["all"]["n"]
    require(n == sum(z["complete"] for z in plan.values()))
    require(alerts["counts"]["actions"] == n*4)
    summary = dict(clips=len(plan), complete=n, previously_no_rgb=sum(not v for v in prior.values()),
                   actions=sum(len(v) for v in selected["picks"].values()),
                   all_views=sum(len(x) for v in selected["rows"].values() for x in v.values()),
                   linked_views=score["views"], prior_mid=score["seen_mid"],
                   prior_views=sum(t in prior[k] for k, z in plan.items() if z["complete"]
                                   for s in ORDER for t in z["events"][s]["views"]),
                   front_first=score["front_installed_first"])
    subset = {}
    for name, group in groups.items():
        subset[name] = dict(n=group["n"], people=group["people"])
        for backend, policies in group["scores"].items():
            if name != "all" and backend not in ("point", "order", "auto"):
                continue
            subset[name][backend] = {
                m: r for m, r in policies.items() if name == "all" or m in
                ("middle", "quality", "original", "anchored", "rgb", "same", "last")}
            if backend != "order":
                for r in policies.values():
                    require(r["hit"]+r["wrong"]+r["abstain"] == group["n"]*2)
    for label, g in shaft["groups"].items():
        if label != "all":
            g["both"] = {m: r for m, r in g["both"].items() if m in ("middle", "quality", "rgb", "original", "anchored")}
        for r in g["both"].values():
            require(r["hit"]+r["wrong"]+r["abstain"] == g["n"]*2)
    for record in language["contrast"]["queries"].values():
        for r in record.values():
            require(sum(r[k] for k in ("right_window", "missed_window", "wrong_window", "no_window")) == r["n"])
    return dict(cohort=summary, scores=subset, paired=score["paired"], noise=score["noise"],
                guard=read(root/"guard.json"),
                hindsight=score["hindsight"], visibility=alerts, shaft=shaft, language=language)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    save(args.dest, compact(args.root))
