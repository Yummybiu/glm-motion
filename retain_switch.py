"""Post-hoc two-pin diagnostic. Only for work orders that explicitly require a switch."""
import argparse
from pathlib import Path
from collections import Counter
from contact_track import DEV, STEPS, read, require, save
from contact_views import labels
from retain_score import dist, RADIUS, stats, breakdown
from retain_roles import sha
from retain_tracks import versions

BASES = ("fingers", "joint")
STRATEGIES = ("quality", "fixed8", "hold", "velocity", "original", "anchored")


def rank(choices, method):
    return sorted(range(len(choices)), key=lambda i:
                  (-choices[i][method], -choices[i]["fingers"], i))


def assign(choices, order, previous):
    """Identify the earlier item and remove plausible old candidates from the new request."""
    distances = [dist(item["xy"], previous) for item in choices]
    allowed = [i for i in order if distances[i] > RADIUS]
    old = min(order, key=lambda i: distances[i])
    return dict(new=allowed[0] if allowed else order[0], old=old, fallback=not allowed,
                changed=bool(allowed and allowed[0] != order[0]), matched=distances[old] <= RADIUS)


def predict(dest):
    roles = read(dest/"roles.json")
    decisions = read(dest/"decisions.json")["rows"]
    out = {}
    for key, row in roles.items():
        if not key.endswith("_18"):
            continue
        prior = key[:-2]+"15"
        choices = row["choices"]
        earlier = read(dest/"retain_raw"/(prior+".json"))
        require(earlier["meta"]["frames"][-1] == row["t"])
        end = earlier["result"]["auto"]["ends"]["switch"]
        picks = decisions[prior]["picks"]["auto"]
        out[key] = {}
        for method in BASES:
            order = rank(choices, method)
            require(order[0] == row["picks"][method])
            second = order[min(1, len(order)-1)]
            pairs = dict(top=dict(new=order[0], old=second), reverse=dict(new=second, old=order[0]))
            for policy in active_strategies(picks):
                pairs[policy] = assign(choices, order, end[str(picks[policy])])
            out[key][method] = pairs
    return out


def active_strategies(picks):
    names = [policy for policy in STRATEGIES if policy in picks]
    require(names in [list(STRATEGIES), list(STRATEGIES[:4])], "incomplete forecast")
    return names


def summary(rows):
    if not rows:
        return {}
    base = stats({k: {n: v["new"] for n, v in vals.items()} for k, vals in rows.items()}, "top")
    both = all("old" in v for vals in rows.values() for v in vals.values())
    for method, item in base["methods"].items():
        vals = [r[method] for r in rows.values()]
        if method not in ("top", "reverse"):
            item.update({name: sum(v[name] for v in vals) for name in ("matched", "changed", "fallback")})
        if both:
            item["old_hits"] = sum(v["old"] <= RADIUS for v in vals)
            item["picked_old_for_new"] = sum(v["wrong"] <= RADIUS for v in vals)
            item["both"] = sum(max(v["new"], v["old"]) <= RADIUS for v in vals)
    return base


def replay(bank, folder, dest):
    """Compare seed choices using identical independent per-candidate tracks."""
    seeds, goals = labels(folder)
    marks = read(bank/"visible.json")
    previous = read(dest/"details.json")["roles"]
    priors = read(dest/"switch_picks.json")
    policies = active_strategies(next(iter(priors.values()))["joint"])
    start, ends, step18 = {}, {}, {}
    eligible = {}
    total = 0
    for key, row in read(dest/"roles.json").items():
        k, a = key.split("_")
        j = STEPS.index(a)
        options = row["choices"]
        tracks = read(dest/"point_runs"/(key+".json"))
        meta = tracks["meta"]
        ref = read(dest/"retain_raw"/(key+".json"))["meta"]
        require(meta["code"] == versions()+[sha(Path(__file__).with_name("retain_candidates.py"))])
        require(meta["model"] == ref["model"] and meta["sha"] == ref["sha"][:25])
        require(meta["frames"] == ref["frames"][:25])
        require(meta["starts"] == [c["xy"] for c in options])
        require(len(tracks["routes"]) == len(options))
        total += len(options)
        picked = dict(row["picks"])
        picked["patch"] = rank(options, "patch")[0]
        for cue in ("pinch_rgb", "pinch_device"):
            picked["patch_"+cue] = max(range(len(options)), key=lambda i:
                (.55*options[i]["patch"]+.45*options[i][cue], options[i]["fingers"]))
        for policy in policies:
            picked["exclude_"+policy] = priors[key]["joint"][policy]["new"] if a == "18" else picked["joint"]
        target = seeds[k][j]
        if target is None:
            continue
        start[key] = {name: dist(options[i]["xy"], target) for name, i in picked.items()}
        goal = goals[k]["end"][j]
        if goal is None:
            continue
        eligible[key] = start[key]
        at = 4+max(marks[k][j])
        err = [dist(path[at], goal) for path in tracks["routes"]]
        ends[key] = {name: err[i] for name, i in picked.items()}
        ends[key]["oracle"] = min(err)
        if a == "18":
            step18[key] = ends[key]
        for name in ("joint", "ring", "fingers"):
            require((ends[key][name] <= RADIUS) == (previous["dense"][key][name] <= RADIUS),
                    "check replay instability at "+key)
    bad = set(previous["errors"])
    save(dest/"replay_cases.json", dict(start=start, dense=ends))
    return dict(candidates=total, start=breakdown(start, bad, "joint"),
                eligible=stats(eligible, "joint"), dense=breakdown(ends, bad, "joint"),
                second=stats(step18, "joint"))


def evaluate(folder, dest):
    pred = predict(dest)
    save(dest/"switch_picks.json", pred)
    roles = read(dest/"roles.json")
    seeds, goals = labels(folder)
    report, trials = {}, {}
    for method in BASES:
        rows, dual, known, pair = {}, {}, {}, Counter()
        for key, plans in pred.items():
            k = key.split("_")[0]
            new, old = seeds[k][1], goals[k]["old"]
            if new is None:
                continue
            choices = roles[key]["choices"]
            coords = [v["xy"] for v in choices]
            plan = dict(plans[method])
            if old is not None:
                require(dist(new, old) > 2*RADIUS)
                order = rank(choices, method)
                plan["given_old"] = assign(choices, order, old)
                a = [i for i in order if dist(coords[i], new) <= RADIUS]
                b = [i for i in order if dist(coords[i], old) <= RADIUS]
                if a and b:
                    pair["n"] += 1
                    pair["prefer_new"] += int(order.index(a[0]) < order.index(b[0]))
            values = {}
            for name, p in plan.items():
                v = dict(new=dist(coords[p["new"]], new))
                if old is not None:
                    v.update(old=dist(coords[p["old"]], old), wrong=dist(coords[p["new"]], old))
                if "matched" in p:
                    v.update({x: p[x] for x in ("matched", "changed", "fallback")})
                values[name] = v
            rows[key] = {n: v for n, v in values.items() if n != "given_old"}
            if old is not None:
                known[key] = values
                if a and b:
                    dual[key] = values
        trials[method] = dict(all=rows, known=known)
        report[method] = dict(all=summary(rows), known=summary(known), dual=summary(dual),
                              other=summary({k: v for k, v in known.items() if k.split("_")[0] not in DEV}),
                              forced_pair=dict(pair))
    save(dest/"switch_details.json", trials)
    save(dest/"switch_counts.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--bank", type=Path, help="Also check every candidate trajectory")
    args = cli.parse_args()
    evaluate(args.folder, args.dest)
    if args.bank:
        save(args.dest/"replay_counts.json", replay(args.bank, args.folder, args.dest))
