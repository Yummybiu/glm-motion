"""Post-hoc diagnostics kept outside the original blind scores."""
from pathlib import Path
import argparse
import csv
from collections import Counter

from contact_track import read, require, save
from evidence_glm import sha
from relay_inputs import MODES, unpack
from relay_score import paired, stats, choice, check_rows, unpack_pair, decisions
from relay_support import mapping


def diff(records):
    require([r["flip"] for r in records] == [False, True])
    return (records[0]["ab"]-records[1]["ab"])/2


def score_choices(rows, values):
    require(len(rows) == len(values) and len(rows) % 2 == 0)
    ans = [None if v is None else int(v == r["target"]) for v, r in zip(values, rows)]
    return [ans[i:i+2] for i in range(0, len(ans), 2)]


def strict(x, y):
    return x if x == y else None


def backoff(v, fallback):
    return fallback if v is None else v


def order_slot(row, loc):
    if loc is not None:
        return row["options"].index((15, 18)[loc])


def verified(key, root):
    archive = key["archive"]
    require(archive == sha((root/"input.zip").read_bytes()))
    jobs, _ = unpack(root/"input.zip")
    check_rows(key, jobs)
    given = read(root/"given.json")
    require(given == mapping(key))
    groups = {}
    core = read(root/"score.json")["meta"]
    for name in ("free", "score", "qa", "known", "wrong", "side/relation", "side/source", "side/options"):
        obj = read(root/(name+".json"))
        require(all(obj["meta"][k] == v for k, v in core.items()))
        labelled = name in ("known", "wrong", "side/source", "side/options")
        if labelled:
            require(obj["meta"]["given"] == sha((root/"given.json").read_bytes()))
        require(set(obj["rows"]) == set(given["rows"] if labelled else jobs))
        groups[name.split("/")[-1]] = obj["rows"]
    for name in ("geometry", "cv", "references"):
        obj = read(root/(name+".json"))
        require(obj["archive"] == archive)
        require(set(obj["rows"]) == set(given["rows"] if name == "references" else jobs))
        groups[name] = obj["rows"]
    return groups


def blind(h, groups):
    main = decisions(h, groups["cv"], groups["score"], groups["free"])
    q = groups["qa"][h]
    a, b = groups["relation"][h]
    first, second = unpack_pair(q)
    main.update(qa=choice(diff(q)), qa_both=strict(first, second), independent=choice(diff(a)-diff(b)))
    main.update({name: choice(value) for name, value in groups["geometry"][h].items()})
    for name in ("resnet", "free", "glm", "clip", "pixel"):
        main["geo_"+name] = backoff(main["geometry"], main[name])
    return main


def cues(h, r, groups):
    """Labels are used only in these explicit interventions, never as blind inputs."""
    result, answers = {}, {}
    for name in ("source", "options", "known", "wrong"):
        x, y = unpack_pair(groups[name][h], free=True)
        answers[name] = (x, y)
        result.update({name: x, name+"_rev": y, name+"_both": strict(x, y)})
    ref = groups["references"][h]
    delta = ref["options"][0]-ref["options"][1]
    result["loo"] = choice(ref["source"]*delta)
    result["loo_given_source"] = choice((1 if r["first"] == 17 else -1)*delta)
    result["loo_given_options"] = order_slot(r, choice(ref["source"]))
    result["geo_loo"] = choice((ref["geometry"] or 0.)*delta)
    predicted = None if ref["geometry"] is None else choice(ref["geometry"])
    result["geo_given_options"] = order_slot(r, predicted)
    result["given_direct"] = order_slot(r, int(r["first"] == 20))
    # The two saved prompts cover both possible source positions with the same images.
    if predicted is None:
        a, b = None, None
    else:
        a, b = answers["known" if predicted == int(r["first"] == 20) else "wrong"]
    result.update(geo_given_glm=a, geo_given_glm_rev=b, geo_given_glm_both=strict(a, b))
    return result


def shortcuts(key, labels, full):
    rows = key["rows"]
    same_order, wheel_match, wheel_all, by_sequence = 0, [], [], Counter()
    for i, (p, (clip, e)) in enumerate(sorted(key["pool"].items())):
        with (labels/clip/"PSR_labels_raw.csv").open(encoding="utf-8-sig", newline="") as f:
            hist = [(int(t[:6]), int(v[-1])) for t, *v in csv.reader(f)]
        def wheel(n):
            return next(s for t, s in reversed(hist) if t < e[str(n)]["mid"])
        same_order += (e["17"]["mid"] < e["20"]["mid"]) == (e["15"]["mid"] < e["18"]["mid"])
        by_sequence[("F" if e["17"]["mid"] < e["20"]["mid"] else "R")+
                    ("F" if e["15"]["mid"] < e["18"]["mid"] else "R")] += 1
        if wheel(17) == wheel(20) and wheel(15) == wheel(18):
            wheel_match.append(i)
        if len({wheel(n) for n in (17, 20, 15, 18)}) == 1:
            wheel_all.append(i)
    def summary(subset):
        return {m: stats([score_choices(rows, [x[m] for x in full])[i] for i in subset])
                for m in ("glm", "free", "resnet", "geo_resnet")}
    return dict(same_order=same_order, reverse_order=len(rows)//2-same_order, stages=dict(by_sequence),
                wheels_matched=dict(n=len(wheel_match), counts=summary(wheel_match)),
                wheels_constant=dict(n=len(wheel_all), counts=summary(wheel_all)))


def analyze(root, labels):
    key = read(root/"key.json")
    groups = verified(key, root)
    rows = key["rows"]
    results, trials = {}, {}
    blind_inputs = {h: blind(h, groups) for h in groups["score"]}
    full = []
    for r in rows:
        h = r["ids"]["full"]
        full.append({**blind_inputs[h], **cues(h, r, groups)})
    for name in full[0]:
        values = [x[name] for x in full]
        table = trials[name] = score_choices(rows, values)
        tab = results[name] = {"full": stats(table)}
        if name in next(iter(blind_inputs.values())):
            for mode in ("blank", "low", "near"):
                sub = score_choices(rows, [blind_inputs[r["ids"][mode]][name] for r in rows])
                tab[mode] = stats(sub)
                if mode == "low":
                    tab["vs_low"] = paired(sub, table)
        tab["front"] = sum(q[0] == 1 for q in table)
        tab["rear"] = sum(q[1] == 1 for q in table)
    # Only the blind (unlabelled) selections are sent to the physical replay.
    save(root/"choices.json", dict(archive=key["archive"], rows={
        r["ids"]["full"]: blind_inputs[r["ids"]["full"]] for r in rows}))
    save(root/"all_predictions.json", dict(archive=key["archive"], rows={
        r["ids"]["full"]: x for r, x in zip(rows, full)}))
    ab = [x["ab"] for v in groups["score"].values() for x in v]
    letters = Counter(str(r["choice"]) for v in groups["free"].values() for r in v)
    comparisons = {}
    for base, test in [("resnet", "free"), ("geo_resnet", "free"), ("geo_resnet", "geo_free"),
                       ("geo_resnet", "glm"), ("geo_resnet", "independent"), ("geo_resnet", "geo_glm"),
                       ("geo_given_options", "geo_given_glm"), ("geo_given_options", "geo_given_glm_rev")]:
        comparisons[base+"_to_"+test] = paired(trials[base], trials[test])
    preserve = [x for x in full if x["geometry"] is None]
    rescue = {m: results["geo_"+m]["full"]["correct"]-results["geometry"]["full"]["correct"]
              for m in ("free", "glm", "resnet", "clip", "pixel")}
    ctrl = {}
    for suffix in ("", "_rev"):
        ctrl["original" if not suffix else "swapped"] = dict(
            changed=sum(x["known"+suffix] != x["wrong"+suffix] for x in full),
            followed_wrong=sum(x["wrong"+suffix] is not None and x["wrong"+suffix] != r["target"]
                               for x, r in zip(full, rows)))
    selected = {n: results[n] for n in results if n not in read(root/"counts.json")["methods"]}
    out = dict(archive=key["archive"], ab_range=[min(ab), max(ab)], free_choice=letters, methods=selected,
               clock_control=shortcuts(key, labels, full), paired=comparisons, wrong_receipt=ctrl,
               missing_geometry=dict(n=len(preserve), recovered=rescue))
    save(root/"extra.json", out)
    for n, tab in selected.items():
        line = tab["full"]
        print(n, line["correct"], line["pair"], line["inverted"], line["invalid"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    analyze(**vars(cli.parse_args()))
