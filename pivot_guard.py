"""Re-evaluate without off-screen fallback proposals. No changes to the frozen primary run."""
import argparse
from pathlib import Path
from contact_track import read, save, require
from pivot_cache import inside
from pivot_tasks import ORDER
from pivot_score import bundle, report
from pivot_shaft import report as shaft


def run(root, labels):
    bank = read(root/"selected.json")
    data = bundle(root, labels, guard=True)
    raw, _ = report(data)
    s, _ = shaft(data, read(root/"all_ends.json"))
    missed, outside = 0, 0
    changes = {}
    for k, rec in data.items():
        for action in ORDER:
            frames = bank["rows"][k][action]
            bad = [int(t) for t, r in frames.items() if not inside(r["xy"])]
            outside += len(bad)
            missed += int(len(bad) == len(frames))
            for policy in ("quality", "hold", "velocity", "original", "anchored"):
                if policy not in rec["picks"][action]:
                    continue
                tf = rec["picks"][action][policy]
                require(tf not in bad or len(bad) == len(frames))
                changes[policy] = changes.get(policy, 0)+int(tf != bank["picks"][k][action][policy])
    save(root/"guard.json", dict(outside=outside, no_valid=missed, changes=changes,
                                 scores=raw["groups"]["all"]["scores"], shaft=s["groups"]["all"]["both"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    run(**vars(cli.parse_args()))
