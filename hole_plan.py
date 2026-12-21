"""Export anonymized centre schedules and one-positive-one-negative forced comparisons."""
import argparse
from pathlib import Path
from contact_track import read, require, save
from hole_views import digest
from hole_metrics import comparisons


def schedules(cases):
    center = {k: [s[1] for s in r["frames"]] for k, r in cases.items()}
    probes = dict(centers=sorted({t for row in center.values() for t in row}), triples={})
    refs = {}
    for p, n in comparisons(cases):
        anchor, = set(center[p]) & set(center[n])
        x, = set(center[p])-{anchor}
        y, = set(center[n])-{anchor}
        row = [anchor, *sorted([x, y])]
        key = digest("".join(row).encode())
        require(key not in refs)
        probes["triples"][key] = row
        refs[key] = [p, n, row[1] == x]
    return center, probes, refs


def run(root):
    center, probes, _ = schedules(read(root/"key.json")["cases"])
    save(root/"center.json", center)
    save(root/"probes.json", probes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
