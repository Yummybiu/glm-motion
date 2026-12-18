"""Post-hoc negative controls for a switch. No endpoint data used for predicting the old pin."""
import argparse
from pathlib import Path
import numpy as np
from contact_track import SIZE, frame, index, lk, read, require, save, stencil, transport
from contact_views import labels
from retain_score import RADIUS, dist
from retain_switch import assign, rank
from retain_tracks import DECISIONS


def controls(bank, root, dest):
    records = index(bank)
    roles = read(dest/"roles.json")
    points = {}
    for k, rec in records.items():
        prior, current = roles[k+"_15"], roles[k+"_18"]
        cached = read(dest/"retain_raw"/(k+"_15.json"))
        require(cached["meta"]["frames"][-1] == current["t"])
        query, sha = frame(root, k, current["t"], rec)
        require(sha == cached["meta"]["sha"][-1])
        auto = cached["result"]["auto"]
        points[k] = {}
        for d in DECISIONS:
            im, digest = frame(root, k, prior["t"]+d, rec)
            require(digest == cached["meta"]["sha"][d])
            xy = auto["xy"][str(d)]
            seeds = np.clip(stencil(xy), 0, np.asarray(SIZE)-1)
            pos, ok = lk([im, query], seeds)
            estimate = transport(pos, ok)[-1]
            require(np.isfinite(estimate).all())
            points[k][str(d)] = dict(static=xy, lk=estimate.tolist(),
                                     tracker=auto["ends"]["switch"][str(d)])
    return points


def evaluate(bank, root, folder, dest):
    points = controls(bank, root, dest)
    save(dest/"switch_controls.json", points)
    roles = read(dest/"roles.json")
    marks = read(bank/"visible.json")
    starts, targets = labels(folder)
    out = {}
    for d in DECISIONS:
        table = {}
        for name in ("static", "lk", "tracker"):
            counter = dict(old=0, new=0, end=0, wrong_old=0, win=0, loss=0,
                           n_old=0, n_new=0, n_end=0, both=0)
            for k, options in points.items():
                new = starts[k][1]
                old, goal = targets[k]["old"], targets[k]["end"][1]
                if new is None:
                    require(old is None and goal is None)
                    continue
                previous = options[str(d)][name]
                key = k+"_18"
                choices = roles[key]["choices"]
                order = rank(choices, "joint")
                pick = assign(choices, order, previous)["new"]
                where = choices[pick]["xy"]
                correct = dist(where, new) <= RADIUS
                counter["n_new"] += 1
                counter["new"] += correct
                if old is not None:
                    counter["n_old"] += 1
                    found = dist(previous, old) <= RADIUS
                    counter["old"] += found
                    counter["wrong_old"] += dist(where, old) <= RADIUS
                    counter["both"] += found and correct
                if goal is not None:
                    step = 4+max(marks[k][1])
                    paths = read(dest/"point_runs"/(key+".json"))
                    require(paths["meta"]["starts"] == [c["xy"] for c in choices])
                    routes = paths["routes"]
                    was = dist(routes[order[0]][step], goal) <= RADIUS
                    now = dist(routes[pick][step], goal) <= RADIUS
                    counter["n_end"] += 1
                    counter["end"] += now
                    counter["win"] += now and not was
                    counter["loss"] += was and not now
            table[name] = counter
        out[str(d)] = table
    save(dest/"control_counts.json", out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("bank", "root", "folder", "dest"):
        cli.add_argument(field, type=Path)
    evaluate(**vars(cli.parse_args()))
