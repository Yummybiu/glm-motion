"""Score matched historical substitutions, frozen gates and grouped decisions."""
import argparse
from collections import Counter
import json
from math import isfinite
from statistics import mean, median
from pathlib import Path
import zipfile

from evidence_glm import sha
from procedure_audit import ensure
from recall_views import CASE, HISTORY, FIXED, windows, pose_lag, choose
from wheel_audit import paired, encode
from wheel_baselines import names_by_clip
from wheel_matched_score import questions
from wheel_review import decision, PARTS, sign
from wheel_score import read

MODES = ("full", "hand")
STRATEGIES = ("original", "pose", "sharp", "semantic", "novelty", *(str(x) for x in HISTORY))


def trigger(v):
    return any(x[0]*x[1] <= 0 for x in (v["glm"], v["scope"]))


def check_images(tag, spec, truth, plan):
    info = truth[tag]
    t = info["time"]
    allowed = windows(t, info["clip"] == CASE)
    ensure(spec["items"].keys() == allowed.keys() == spec["frames"].keys(), "Undeclared frame sets")
    hands = {}
    for code, frames in spec["frames"].items():
        ensure(tuple(f["frame"] for f in frames) == allowed[code], "History protocol violation")
        for f in frames:
            lag = f["frame"]-t
            ensure(hands.setdefault(lag, f["hands"]) == f["hands"], "Inconsistent tracking")
        for mode in MODES:
            uid = spec["items"][code][mode]
            refs = [f[mode] for f in frames]
            ensure(uid == sha("".join(refs).encode())[:16] and refs == plan[uid]["images"], "Changed images")
            if code == "original":
                ensure(refs == info["views"][mode], "Original window pixel drift")
    ensure((spec["lag"], spec["status"]) == pose_lag(hands), "Different pose selection")


def unpack(frozen, batch, truth):
    meta = read(batch/"history_map.json")
    offsets = read(frozen/"calibration.json")["fixed_offsets"]
    baseline = read(frozen/"matched_index.json")
    prev = read(frozen/"matched_results"/"engine.json")
    anchor = read(frozen/"matched_results"/(next(iter(truth))+".json"))
    rows = {}
    latencies = []
    peak_mib = []
    with zipfile.ZipFile(batch/"history.zip") as z, zipfile.ZipFile(batch/"scores.zip") as scores:
        info = json.loads(scores.read("engine.json"))
        ensure(info["archive"] == sha((batch/"history.zip").read_bytes()), "History input drift")
        ensure(info["structure"] == prev["binary"] and info["action"] == prev["runner"] and
               all(info[k] == prev[k] for k in ("template", "config", "model", "torch", "transformers", "attention")),
               "Engine changed")
        plan = json.loads(z.read("plan.json"))
        ensure({uid for r in meta.values() for pair in r["items"].values() for uid in pair.values()} == set(plan),
               "Unplanned samples")
        ensure(set(scores.namelist()) == {"engine.json", *(h+".json" for h in plan)}, "Incomplete scores")
        for h in {h for g in plan.values() for h in g["images"]}:
            ensure(sha(z.read(h+".png")) == h, "Corrupt PNG")
        for tag, spec in meta.items():
            check_images(tag, spec, truth, plan)
            by_view = {m: {} for m in MODES}
            for code, pair in spec["items"].items():
                for mode, uid in pair.items():
                    output = json.loads(scores.read(uid+".json"))
                    ensure(plan[uid]["generate"] == (truth[tag]["clip"] == CASE), "Generation cohort changed")
                    ensure(output["images"] == plan[uid]["images"], "Wrong score mapping")
                    for q in ("binary", "scope"):
                        ensure(len(output[q]) == 2 and all(
                            r["visual"] == 432 and isfinite(r["margin"]) and
                            r["prompt_sha"] == anchor[q][i]["prompt_sha"] for i, r in enumerate(output[q])),
                            "Prompt, score or visual cost drift")
                    v = dict(asset=truth[tag]["clip"], candidate=tag, clip=baseline[tag]["clip"],
                             glm=[x["margin"]-b for x, b in zip(output["binary"], offsets[mode], strict=True)],
                             scope=[x["margin"] for x in output["scope"]])
                    if plan[uid]["generate"]:
                        v["answers"] = [x["answer"] for x in output["binary"]]
                    if code == "original":
                        if mode == "hand":
                            ensure(v["scope"] == baseline[tag]["scope"] and v["glm"] == baseline[tag]["glm"],
                                   "Original hand readout drift")
                        if truth[tag]["side"] != "other":
                            ref = read(frozen/"outputs"/(tag+".json"))["results"][mode]
                            ensure([r["margin"] for r in ref] == [r["margin"] for r in output["binary"]],
                                   "Original structure not replicated")
                    latencies.append(sum(v["seconds"] for v in output["binary"]+output["scope"]))
                    peak_mib.extend(x["peak_mib"] for x in output["binary"])
                    by_view[mode][code] = v
            rows[tag] = by_view
    return meta, rows, info, latencies, peak_mib


def read_all(frozen, folder, batches):
    truth = read(frozen/"matched_key.json")
    rgb = read(folder/"rgb.json")
    ensure(rgb["weight"] == read(frozen/"clip.json")["weight_hash"], "CLIP changed")
    inputs, results, lat, peak, code = {}, {}, [], [], set()
    for name in batches:
        keys, scores, info, secs, mem = unpack(frozen, folder/name, truth)
        ensure(not set(inputs).intersection(keys), "Duplicate candidate")
        inputs.update(keys)
        results.update(scores)
        lat.extend(secs)
        peak.extend(mem)
        code.add(info["reader"])
    ensure(code == {sha(Path(__file__).with_name("recall_glm.py").read_bytes())} and
           len(inputs) == 57 and truth.keys() == inputs.keys() == rgb["data"].keys(),
           "Wrong cohort or reader")
    selection = {}
    for tag, spec in inputs.items():
        data = rgb["data"][tag]
        ensure(set(data["images"]) == {str(d) for d in (*HISTORY, 0, 4, 8)}, "RGB lookahead")
        ensure(all(data["images"][str(f["frame"]-truth[tag]["time"])] == f["full"]
                   for c, frames in spec["frames"].items() if c == "original" or c in map(str, HISTORY)
                   for f in frames), "RGB mismatch")
        selection[tag] = {"pose": spec["lag"], **data["chosen"]}
        ensure(set(selection[tag]) == {"pose", "sharp", "novelty", "semantic"} and
               "pose" not in data["chosen"], "Unexpected selector")
        selection[tag]["status"] = spec["status"]
        for strategy in ("sharp", "semantic", "novelty"):
            opts = {int(k): v for k, v in data["votes"][strategy].items()}
            ensure(set(opts) == set(HISTORY) and all(map(isfinite, opts.values())) and
                   choose(opts) == selection[tag][strategy], "Invalid RGB choice")
    ensure(len(lat) == 808 and rgb["views"] == 513, "Unexpected number of scored inputs")
    audit = dict(triplets=len(lat), visual_per_call=432, checks_per_window=4, n_original=57,
                 seconds_p50=round(median(lat), 4), peak_mib=round(max(peak), 1), rgb_inputs=rgb["views"],
                 rgb_feature_seconds=round(rgb["seconds"], 3),
                 pose=dict(Counter(x["status"] for x in inputs.values())))
    return truth, results, selection, audit


def verify_sources(frozen, root, folder, batches):
    """Rebuild anonymous inputs from the original RGB and hands.csv, without retaining copies."""
    from tempfile import TemporaryDirectory
    from recall_views import bundle
    truth = read(frozen/"matched_key.json")
    checked = 0
    for name in batches:
        path = folder/name
        spec = read(path/"history_map.json")
        clips = sorted({truth[t]["clip"] for t in spec})
        with TemporaryDirectory(dir=folder) as tmp:
            bundle(frozen, root, Path(tmp), clips)
            ensure(spec == read(Path(tmp)/"history_map.json"), "Pose, frame or rendered input changed")
            with zipfile.ZipFile(path/"history.zip") as first, zipfile.ZipFile(Path(tmp)/"history.zip") as rebuilt:
                names = set(first.namelist())
                ensure(names == set(rebuilt.namelist()) and all(first.read(k) == rebuilt.read(k) for k in names),
                       "Source reconstruction mismatch")
                checked += len(names)-1
    return checked


def chosen(row, choices, name, adaptive):
    if name == "original" or (adaptive and not trigger(row["original"])):
        return "original"
    d = choices[name] if name in choices else int(name)
    ensure(d in HISTORY, "Future frame or arbitrary delay")
    return str(d)


def results(meta, packets):
    """Both directions share a vehicle. Count at most one success per relative-order test."""
    res = {k: {} for k in ("single", "pair", "action", "action_rank", "ticket", "wrong", "missing",
                           "accepted", "scoped", "scoped_wrong", "scoped_missing", "both", "dual", "clear")}
    for t, v in meta.items():
        p = packets[t]
        target = v["side"]
        if target in PARTS:
            res["single"][t] = sign(target)*mean(p["glm"]) > 0
            res["dual"][t] = all(sign(target)*z > 0 for z in p["glm"])
            res["clear"][t] = res["dual"][t] and min(p["scope"]) > 0
        res["action"][t] = (all(z > 0 for z in p["scope"]) if target in PARTS
                            else all(z < 0 for z in p["scope"]))
    for ids in names_by_clip(meta).values():
        f, r = [next(t for t in ids if meta[t]["side"] == s) for s in PARTS]
        res["pair"][f] = mean(packets[f]["glm"]) > mean(packets[r]["glm"])
        res["both"][f] = res["single"][f] and res["single"][r]
    for ids, side, target, other in questions(meta):
        res["action_rank"][target] = mean(packets[target]["scope"]) > mean(packets[other]["scope"])
        pool = [packets[t] for t in ids]
        for rule, ok, wrong, missing in (("open", "ticket", "wrong", "missing"),
                                        ("scoped", "scoped", "scoped_wrong", "scoped_missing")):
            c = decision(pool, side, rule)
            res[ok][target] = bool(c and c["candidate"] == target)
            res[wrong][target] = bool(c and c["candidate"] != target)
            res[missing][target] = decision([packets[t] for t in ids if t != target], side, rule) is not None
            if rule == "open":
                res["accepted"][target] = c is not None
    return res


def compare(meta, first, second):
    ensure(first.keys() == second.keys(), "Matched comparisons only")
    return paired([(meta[t]["person"], int(first[t])-int(second[t])) for t in first])


def wheel_pairs(meta):
    for ids in names_by_clip(meta).values():
        yield tuple(next(t for t in ids if meta[t]["side"] == side) for side in PARTS)


def pair_diagnostics(meta, scores, picks, mode, adaptive):
    """Post-hoc tests. Exchange lags only, never the images, hands or scores of the two clips."""
    paired_ok, exchanged = {}, {}
    adjacent = {"earlier": 0, "later": 0}
    by_order = [0, 0]
    gaps, chances = [], []
    signs = Counter()
    different = 0

    def values(t, lag):
        row = scores[t][mode]
        key = chosen(row, {}, str(lag), adaptive)
        return row[key]["glm"]

    for f, r in wheel_pairs(meta):
        a, b = picks[f]["pose"], picks[r]["pose"]
        different += a != b
        u, v = values(f, a), values(r, b)
        for j in range(2):
            by_order[j] += u[j] > v[j]
        gaps.append(mean(u)-mean(v))
        paired_ok[f] = gaps[-1] > 0
        exchanged[f] = mean(values(f, b)) > mean(values(r, a))
        for k, increment in (("earlier", -4), ("later", 4)):
            def step(t, d):
                return mean(values(t, max(min(HISTORY), min(max(HISTORY), d+increment))))
            adjacent[k] += step(f, a) > step(r, b)
        signs["both_positive" if min(mean(u), mean(v)) > 0 else
              "both_negative" if max(mean(u), mean(v)) < 0 else "opposite_or_tie"] += 1
        chances.append(sum(mean(values(f, x)) > mean(values(r, y)) for x in HISTORY for y in HISTORY))
    return dict(pair=sum(paired_ok.values()), exchanged=sum(exchanged.values()),
                pose_vs_exchange=compare(meta, paired_ok, exchanged), candidate_lags_differ=different,
                order_hits=by_order, score_signs=dict(signs), shift_one_interval=adjacent,
                min_gap=round(min(gaps), 6), median_gap=round(median(gaps), 6),
                uniform_expected_pairs=round(sum(chances)/len(HISTORY)**2, 3),
                correct_every_lag_combination=chances.count(len(HISTORY)**2))


def reader_control(meta, scores, picks, reader, mode, adaptive):
    """Hold timestamps and crops fixed. If adaptive, CLIP inherits the original GLM gate."""
    table = {}
    for name in STRATEGIES:
        view = {t: chosen(scores[t][mode], picks[t], name, adaptive) for t in meta}
        clips = {t: reader[t][code] for t, code in view.items()}
        glm = {t: mean(scores[t][mode][code]["glm"]) for t, code in view.items()}
        ensure(all(map(isfinite, clips.values())), "Nonfinite CLIP control")

        def task(row):
            return ({t: sign(v["side"])*row[t] > 0 for t, v in meta.items() if v["side"] in PARTS},
                    {f: row[f] > row[r] for f, r in wheel_pairs(meta)})
        (x, y), (u, v) = task(clips), task(glm)
        table[name] = dict(single=sum(x.values()), pair=sum(y.values()),
                           glm_vs_clip_single=compare(meta, u, x), glm_vs_clip_pair=compare(meta, v, y))
    return table


def distribution(counts, shifts, total):
    """Expected single hits if lag assignments were randomly permuted among active windows."""
    ensure(sum(shifts.values()) == total and set(shifts) <= set(HISTORY), "Lag histogram")
    if total == 0:
        return counts["original"]["single"]
    return round(sum(counts[str(d)]["single"]*shifts[d] for d in shifts)/total, 3)


def summarize(meta, scores, picks, mode, adaptive):
    predictions, counts = {}, {}
    for name in STRATEGIES:
        codes = {t: chosen(scores[t][mode], picks[t], name, adaptive) for t in meta}
        res = results(meta, {t: scores[t][mode][c] for t, c in codes.items()})
        predictions[name] = res
        counts[name] = dict(uses=sum(v != "original" for v in codes.values()),
                            **{k: sum(v.values()) for k, v in res.items()})
    changes = {}
    for name in ("original", str(FIXED), "sharp", "semantic", "novelty"):
        changes[name] = {k: compare(meta, predictions["pose"][k], predictions[name][k]) for k in
                         ("single", "pair", "ticket", "wrong", "missing", "action_rank", "action", "dual", "clear")}
    oracle = {}
    for key in ("single", "dual", "action"):
        y = predictions["original"][key]
        can = {t: any(predictions[str(d)][key][t] for d in HISTORY) for t in y}
        oracle[key] = dict(any_delay=sum(can.values()), original_or_delay=sum(y[t] or can[t] for t in y),
                           originally_wrong_recoverable=sum(not y[t] and can[t] for t in y))
    active = [t for t in meta if not adaptive or trigger(scores[t][mode]["original"])]
    hist = {k: Counter(picks[t][k] for t in active) for k in ("pose", "sharp", "semantic", "novelty")}
    single = predictions["original"]["single"]
    bad = {t for t in single if not single[t]}
    two = [t for t in single if picks[t]["status"] == "two"]
    # This is a sensitivity check, separate from the fixed full-cohort comparison.
    subset = dict(wheels=len(two), replays=len(set(two).intersection(active)),
                  hits={name: sum(row["single"][t] for t in two) for name, row in predictions.items()})
    checks = dict(wheel_replays=len(set(single).intersection(active)),
                  missed_errors=len(bad.difference(active)),
                  stable_errors_with_a_fix=sum(any(
                      sign(meta[t]["side"])*mean(scores[t][mode][str(d)]["glm"]) > 0 for d in HISTORY)
                      for t in bad.difference(active)),
                  matched_lag_expected_hits=distribution(counts, hist["pose"], len(active)),
                  two_hands=subset,
                  active_by_status=dict(Counter(picks[t]["status"] for t in active)),
                  uniform_expected_hits=round(mean(counts[str(d)]["single"] for d in HISTORY), 3),
                  lag_histogram={k: {str(d): v[d] for d in HISTORY} for k, v in hist.items()})
    return dict(n=len(meta), people=len({r["person"] for r in meta.values()}), counts=counts,
                pose_vs=changes, upper_bound=oracle, checks=checks)


def case_diagnostic(meta, scores, picks):
    sample = {t: r for t, r in meta.items() if r["clip"] == CASE}
    ensure(len(sample) == 3, "Missing case")
    rear = next(t for t, r in sample.items() if r["side"] == "rear")
    out = {}
    for mode in MODES:
        def packet(tag, variant):
            return scores[tag][mode][variant]

        views = {}
        for variant in ("original", "last", "manual", "after"):
            v = packet(rear, variant)
            views[variant] = dict(margins=[round(x, 6) for x in v["glm"]], action=v["scope"],
                                  answers=v["answers"])
        for variant in ("pose", "semantic", str(FIXED)):
            code = chosen(scores[rear][mode], picks[rear], variant, True)
            v = packet(rear, code)
            views[variant] = dict(lag=code, margins=[round(x, 6) for x in v["glm"]], action=v["scope"],
                                  answers=v["answers"])
        requests = {}
        for name in ("original", "rear_only", "manual", "rear_and_other"):
            def changed(t):
                return (name == "manual" or (name == "rear_only" and t == rear) or
                        (name == "rear_and_other" and sample[t]["side"] != "front"))

            pool = [packet(t, "manual" if changed(t) else "original") for t in sample]
            winner = decision(pool, "rear", "open")
            requests[name] = sample[winner["candidate"]]["side"] if winner else "review"
        for name in ("pose", "semantic", str(FIXED)):
            pool = [packet(t, chosen(scores[t][mode], picks[t], name, True)) for t in sample]
            winner = decision(pool, "rear", "open")
            requests[name] = sample[winner["candidate"]]["side"] if winner else "review"
        out[mode] = dict(rear=views, recommendation=requests)
    return out


def build(frozen, folder, batches, clip_reader=None):
    meta, scores, picks, audit = read_all(frozen, folder, batches)
    if clip_reader is not None:
        control = read(clip_reader)
        ensure(control["manifests"] == {b: sha((folder/b/"history_map.json").read_bytes()) for b in batches}
               and control["weight"] == read(folder/"rgb.json")["weight"] and
               all(set(v) == set(meta) for v in control["data"].values()), "Reader or inputs differ")
        audit["reader_control"] = dict(images=control["views"], original_max_change=control["offsets"])
    case = case_diagnostic(meta, scores, picks)
    person = next(v["person"] for v in meta.values() if v["clip"] == CASE)
    slices = {"all": meta, "omit_case": {t: v for t, v in meta.items() if v["clip"] != CASE},
              "omit_person": {t: v for t, v in meta.items() if v["person"] != person}}
    report = dict(audit=audit, diagnostic=case)
    ensure([len(v) for v in slices.values()] == [57, 54, 51], "Unexpected exclusions")
    for name, cohort in slices.items():
        report[name] = {}
        for mode in MODES:
            report[name][mode] = {}
            for variant, adaptive in (("triggered", True), ("always", False)):
                group = summarize(cohort, scores, picks, mode, adaptive)
                if name == "all":
                    group["pair_checks"] = pair_diagnostics(meta, scores, picks, mode, adaptive)
                    ensure(group["pair_checks"]["pair"] == group["counts"]["pose"]["pair"], "Rank drift")
                    if clip_reader is not None:
                        group["clip_control"] = reader_control(meta, scores, picks, control["data"][mode],
                                                              mode, adaptive)
                if name != "all":
                    group = dict(n=group["n"], people=group["people"],
                                 counts={k: {col: row[col] for col in ("single", "pair", "ticket", "wrong",
                                         "missing", "uses")} for k, row in group["counts"].items()},
                                 pose_vs={k: row["single"] for k, row in group["pose_vs"].items()})
                report[name][mode][variant] = group
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "folder", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--verify-recordings", type=Path)
    cli.add_argument("--clip-reader", type=Path)
    cli.add_argument("batches", nargs="+")
    args = cli.parse_args()
    if args.verify_recordings:
        print("Verified PNG files", verify_sources(args.frozen, args.verify_recordings, args.folder, args.batches))
    report = build(args.frozen, args.folder, args.batches, args.clip_reader)
    args.output.write_bytes((encode(report)+"\n").encode("utf8"))
    print(report["audit"])
