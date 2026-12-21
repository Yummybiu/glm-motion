"""Verify the blind traces, then replay each selector through the same fixed readers."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from statistics import median, mean
import zipfile

import numpy as np
from PIL import Image

from contact_track import read, require, save
from evidence_glm import parse_tool
from hole_views import digest, OFFSETS
from hole_glm import NAMES
from hole_order import rotate
from hole_plan import schedules
from hole_metrics import block, choices, consistency, cv_grid, delta, gold, logit, stats, uniform
from position_inputs import trace


def validate_sources(records, cases, entries):
    checked, states, correct = {}, {}, {}
    for k, r in cases.items():
        path = records/r["rec"]
        if r["rec"] not in states:
            states[r["rec"]] = {t: (j, state) for t, j, state in trace(path)[1]}
        rec = states[r["rec"]]
        require([rec[t][0] for t in r["times"]] == r["mounts"])
        require(r["multi"] == (len(rec) >= 3) and r["times"][0] < r["times"][1])
        if all(rec[t][1] == 1 for t in r["times"]):
            correct[k] = r
        for t, side in zip(r["times"], r["frames"]):
            for offset, token in zip(OFFSETS, side):
                name = path/"rgb"/f"{t+offset:06d}.jpg"
                if name not in checked:
                    checked[name] = digest(name.read_bytes())
                require(checked[name] == entries[token]["source"])
    require(len(checked) == len(entries))
    return correct


def code(name):
    return digest(Path(__file__).with_name(name+".py").read_bytes())


def outputs(path):
    if path.is_dir():
        return {p.stem: read(p) for p in path.glob("*.json")}
    with zipfile.ZipFile(path) as z:
        files = [k for k in z.namelist() if k.endswith(".json")]
        require(len(files) == len({Path(k).stem for k in files}))
        return {Path(f).stem: json.loads(z.read(f)) for f in files}


def verify(root, data, out, repeat):
    cases, entries = data["cases"], data["entries"]
    archive = digest((root/"frames.zip").read_bytes())
    require(code("hole_views") == data["meta"]["code"] and data["meta"]["archive"] == archive)
    center, probes, refs = schedules(cases)
    require(center == read(root/"center.json") and probes == read(root/"probes.json"))
    require(set(cases) == set(out) == set(repeat["tools"]))
    require(set(probes["centers"]) == set(repeat["repeat"]) and set(refs) == set(repeat["forced"]))
    common = dict(archive=archive, config=repeat["model"]["config"], template=repeat["model"]["template"],
                  engine=code("evidence_glm"))
    require(repeat["meta"] == dict(common, code=code("hole_order"), reader=code("hole_glm"),
                                   schedule=digest((root/"probes.json").read_bytes())))
    with zipfile.ZipFile(root/"frames.zip") as z:
        jobs = json.loads(z.read("jobs.json"))
        require(set(jobs) == set(cases))
        require(set(z.namelist()) == {"jobs.json"} | {t+suffix for t in entries for suffix in (".png", "-local.png")})
        for t, item in entries.items():
            full, crop = z.read(t+".png"), z.read(t+"-local.png")
            require(digest(full) == t and digest(crop) == item["local"])
            with Image.open(BytesIO(full)) as image, Image.open(BytesIO(crop)) as detail:
                require(image.size == (1280, 720) and detail.size == (448, 448))
                require(image.crop(item["box"]).tobytes() == detail.tobytes())
        for k, r in cases.items():
            v, side = out[k], r["frames"]
            require([sorted(s) for s in side] == jobs[k] and len(side) == 2 and all(len(s) == 3 for s in side))
            require(k == digest("".join(sum(side, [])).encode()))
            require(v["meta"] == dict(common, code=code("hole_glm")))
            require(set(v["controls"]) == set(NAMES) and v["center"] == center[k])
            require(v["model"]["config"] == common["config"] and v["model"]["template"] == common["template"])
            require(set(v["grid"]) == {x+"."+y for x, y in product(*side)})
            require(v["grid"][".".join(center[k])] == v["controls"]["both"])
            for tool in (v["tool"], repeat["tools"][k]):
                parsed = parse_tool(tool["raw"])
                require((list(parsed) if parsed else None) == tool["args"])
                require(tool["visual"] > 0)
            require(v["tool"]["prompt_sha"] == repeat["tools"][k]["prompt_sha"])
            for pair in [*v["controls"].values(), *v["grid"].values()]:
                require(all(i["visual"] > 0 and i["top_ab"] == (i["top"] in v["model"]["labels"]) for i in pair))
                logit(pair)
    meta = read(root/"visual_meta.json")
    require(meta["archive"] == archive and meta["key"] == digest((root/"key.json").read_bytes()))
    require(meta["features"] == digest((root/"features.npz").read_bytes()) and meta["code"] == code("hole_cv"))
    geo = read(root/"geometry.json")
    require(all(meta[k] == v for k, v in geo["meta"].items()))
    return refs, geo["rows"]


def groups(cases):
    return dict(previous={k: v for k, v in cases.items() if v["old"]},
                multi={k: v for k, v in cases.items() if v["multi"]}, union=cases)


def policies(data, out, repeat):
    cases = data["cases"]
    plans, d, citations = {}, Counter(), {}
    for k, r in cases.items():
        rows = r["frames"]
        first, next_tool = out[k]["tool"], repeat["tools"][k]
        a, b = block(first["raw"]), block(next_tool["raw"])
        d["strict"] += bool(first["args"])
        d["valid"] += bool(a)
        d["first_two_slots"] += a == (1, 4)
        d["rotated_valid"] += bool(b)
        d["rotated_first_two_slots"] += b == (1, 4)
        p = choices(rows, data["entries"], first["raw"])
        p["first"] = tuple(side.index(sorted(side)[0]) for side in rows)
        shifted = rotate([sorted(s) for s in rows])
        p["rotated"] = ((rows[0].index(shifted[0][b[0]-1]), rows[1].index(shifted[1][b[1]-4]))
                        if b else (1, 1))
        if a and b:
            d["both_valid"] += 1
            d["same_slot_pair"] += a == b
            d["same_photo_pair"] += p["rotated"] == p["agent"]
            d["same_single_photo"] += sum(x == y for x, y in zip(p["rotated"], p["agent"]))
        d["agent_uses_future_second"] += p["agent"][1] == 2
        d["rule_uses_future_second"] += p["rule"][1] == 2
        d["agent_differs_center"] += p["agent"] != (1, 1)
        plans[k] = p
        citations[k] = {n: [t+OFFSETS[i] for t, i in zip(r["times"], idx)] for n, idx in p.items()}
    d["preview_tokens"] = sorted(set(v["tool"]["visual"] for v in out.values()))
    d["median_selection_s"] = round(median(v["tool"]["seconds"] for v in out.values()), 4)
    return plans, dict(d), citations


def matched(cases, refs, votes):
    """One value per matched trial, in {0, .5, 1}. Never treat shared people as independent."""
    recordings, people = defaultdict(list), defaultdict(list)
    for trial, (p, n, _) in refs.items():
        rec = cases[p]["rec"]
        require(rec == cases[n]["rec"])
        recordings[rec].append(votes[trial])
        people[rec.split("_")[0]].append(votes[trial])
    vals = [mean([v for other in people if other != owner for v in people[other]]) for owner in people]
    return dict(wins=sum(v == 1 for v in votes.values()), ties=sum(v == .5 for v in votes.values()),
                total=len(votes), mean=round(mean(votes.values()), 4),
                per_recording=round(mean(mean(s) for s in recordings.values()), 4),
                per_person=round(mean(mean(s) for s in people.values()), 4),
                drop_person_range=[round(min(vals), 4), round(max(vals), 4)])


def forced(cases, refs, extra, scores):
    from hole_metrics import better
    summary, trials = {}, {}
    for method, values in scores.items():
        votes = {k: better(values[p], values[n]) for k, (p, n, _) in refs.items()}
        summary[method] = matched(cases, refs, votes)
    for mode in ("full", "both"):
        controls = [logit(v[mode]) for v in extra["repeat"].values()]
        votes, c = {}, Counter()
        for k, (p, n, positive_first) in refs.items():
            reads = extra["forced"][k][mode]
            a, b = (r["ab"] for r in reads)
            require(np.isfinite([a, b]).all())
            margin = (a-b)*(1 if positive_first else -1)/2
            votes[k] = better(margin, 0.)
            c["both_orders_correct"] += (a > 0 > b if positive_first else b > 0 > a)
            c["both_orders_wrong"] += (a < 0 < b if positive_first else b < 0 < a)
            c["first_choice"] += int(a > 0)+int(b > 0)
            c["ab_top"] += sum(i["top_ab"] for i in reads)
            ref = set(cases[p]["times"]) & set(cases[n]["times"])
            trials.setdefault(k, dict(same=cases[p]["case"], different=cases[n]["case"], anchor=next(iter(ref))))
            trials[k][mode] = dict(margin=margin, both=bool(a > 0 > b if positive_first else b > 0 > a))
        summary["forced_"+mode] = dict(**matched(cases, refs, votes), **c,
            repeated_positive=sum(t > 0 for t in controls), repeated_n=len(controls),
            repeated_ties=controls.count(0), repeated_median=median(controls))
    return summary, trials


def summarize(rows, scores):
    out = {}
    for name, values in scores.items():
        r = stats(rows, values)
        if name.startswith(("cosine", "time_")):
            # Cosine similarity and elapsed time are rankings only. There is no fitted cutoff.
            for k in ("same_hit", "different_hit", "correct", "balanced", "paired_both"):
                del r[k]
        out[name] = r
    return out


def run(root, results, probe, records):
    data = read(root/"key.json")
    cases, out, extra = data["cases"], outputs(results), read(probe)
    refs, geometry = verify(root, data, out, extra)
    good = validate_sources(records, cases, data["entries"])
    with np.load(root/"features.npz", allow_pickle=False) as arrays:
        cv = cv_grid(data, dict(arrays), geometry)
    plans, routing, frames = policies(data, out, extra)
    methods = tuple(next(iter(plans.values())))
    answers = {m: {k: out[k]["controls"][m] for k in cases} for m in NAMES}
    table = {m: {k: logit(v) for k, v in vals.items()} for m, vals in answers.items()}
    table["time_far"] = {k: r["times"][1]-r["times"][0] for k, r in cases.items()}
    table["time_near"] = {k: -v for k, v in table["time_far"].items()}
    grid = {k: {(i, j): logit(out[k]["grid"][x+"."+y]) for i, x in enumerate(r["frames"][0])
                for j, y in enumerate(r["frames"][1])} for k, r in cases.items()}
    report, details = {}, {}
    for name in methods:
        table["glm_"+name] = {k: grid[k][plans[k][name]] for k in cases}
        for method in ("sift", "cosine_full", "cosine_hand", "cosine_both",
                       "gallery_full", "gallery_hand", "gallery_both"):
            table[method+"_"+name] = {k: cv[k][plans[k][name]][method] for k in cases}
    require(table["both"] == table["glm_center"] and len(geometry) == 9*len(cases))
    for k, row in cases.items():
        details[row["case"]] = dict(frames=frames[k], label=gold(row), scores={m: t[k] for m, t in table.items()},
                                    actions={str(ij): v for ij, v in grid[k].items()})
    for group, rows in dict(groups(cases), correct_only=good).items():
        pairs = [("both", "full"), ("both", "wide"), ("both", "hand"), ("both", "scramble"),
                 ("glm_agent", "glm_rule"), ("glm_agent", "glm_center"), ("glm_agent", "glm_early"),
                 ("gallery_both_agent", "gallery_both_rule"), ("glm_agent", "gallery_both_agent"),
                 ("glm_rule", "gallery_both_rule"), ("glm_center", "gallery_both_center")]
        report[group] = dict(records=len({r["rec"] for r in rows.values()}),
            operators=len({r["rec"].split("_")[0] for r in rows.values()}),
            methods=summarize(rows, table), grid=uniform(rows, grid),
            comparisons={a+"_vs_"+b: delta(rows, table[a], table[b]) for a, b in pairs},
            sift_coverage={m: sum(cv[k][plans[k][m]]["valid"] for k in rows) for m in methods})
    summary, trials = forced(cases, refs, extra, table)
    report["matched"] = summary
    report["forced_changes"] = dict(
        new_wins=sum(v["both"]["margin"] > 0 >= v["full"]["margin"] for v in trials.values()),
        lost_wins=sum(v["full"]["margin"] > 0 >= v["both"]["margin"] for v in trials.values()),
        stable_gained=sum(v["both"]["both"] and not v["full"]["both"] for v in trials.values()),
        stable_lost=sum(v["full"]["both"] and not v["both"]["both"] for v in trials.values()))
    report["routing"] = routing
    report["checks"] = {mode: consistency(cases, a) for mode, a in answers.items()}
    report["blank"] = {m: logit(v) for m, v in out[min(out)]["blank"].items()}
    report["profile"] = dict(events=len(extra["repeat"]), images=len(data["entries"]), grid=len(geometry),
        grid_positive=sum(x > 0 for g in grid.values() for x in g.values()),
        grid_ties=sum(x == 0 for g in grid.values() for x in g.values()),
        ties_same=sum(x == 0 for k, g in grid.items() if gold(cases[k]) for x in g.values()),
        sift_valid=sum(row["distance"] is not None for row in geometry.values()),
        no_hands=sum(not v["hands"] for v in data["entries"].values()),
        no_candidate=sum(not v["candidates"] for v in data["entries"].values()),
        preview_and_read_median_s=round(median(out[k]["tool"]["seconds"]+sum(
            v["seconds"] for v in out[k]["grid"][".".join(r[i] for r, i in zip(cases[k]["frames"],
            plans[k]["agent"]))]) for k in cases), 4))
    save(root/"details.json", dict(cases=details, triples=trials))
    save(root/"hole_counts.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "results", "probe", "records"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
