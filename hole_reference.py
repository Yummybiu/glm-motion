"""Compare readers on identical, person-disjoint query galleries. No fitting or test threshold."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from contact_track import require, read, save
from hole_library import cards
from hole_metrics import delta, logit, gold, stats
from hole_score import groups, code
from hole_views import digest


def assignments(ref, glm):
    truth = {r["event"]: r["mount"] for r in ref.values()}
    scores = {"cv": {r["event"]: r["cosine"] for r in ref.values()},
              "glm": {r["event"]: logit(glm[k])*(1 if r["first_is_five"] else -1) for k, r in ref.items()}}
    labels = {m: {k: 5 if v > 0 else 6 for k, v in vals.items()} for m, vals in scores.items()}
    return truth, scores, labels


def classify(rows, estimates, labels, truth):
    scores, types = {}, Counter()
    for k, rec in rows.items():
        x, y = [g[1] for g in rec["frames"]]
        require([truth[x], truth[y]] == rec["mounts"])
        a, b = estimates[x], estimates[y]
        value = a*b
        # A zero margin is assigned to slot 6. Preserve this declared decision on signed ties.
        if not value and labels[x] == labels[y]:
            value = float(np.nextafter(0., 1.))
        scores[k] = value
        both = sum(labels[t] == truth[t] for t in (x, y))
        require(((value > 0) == gold(rec)) == (both != 1))
        types[("both_wrong", "one_wrong", "both_right")[both]] += 1
    return scores, dict(types)


def agreement(rows, ours, other):
    ids = [k for k in rows if (ours[k] > 0) == (other[k] > 0)]
    return dict(retain=len(ids), total=len(rows),
                positive=sum(gold(rows[k]) for k in ids),
                correct=sum((ours[k] > 0) == gold(rows[k]) for k in ids),
                same_calls=sum(ours[k] > 0 for k in ids))


def order_control(rows, labels):
    """Exposure to common assembly order. Not a globally consistent per-event assignment."""
    transition = Counter("".join(map(str, r["mounts"])) for r in rows.values())
    exceptions = [r for r in rows.values() if r["mounts"] != [5, 6]]
    return dict(transitions=dict(transition), guess_56_both=transition["56"],
                guess_56_relation=transition["56"]+transition["65"], other=len(exceptions),
                other_both={m: sum([v[t[1]] for t in r["frames"]] == r["mounts"] for r in exceptions)
                            for m, v in labels.items()})


def tower(output, refs, meta):
    require(output["meta"] == dict(meta, code=code("hole_encoder"), reader=code("hole_library")))
    require(set(refs) == set(output["rows"]))
    scores = {"pre": {}, "post": {}}
    stable = Counter()
    for k, r in refs.items():
        rows = output["rows"][k]
        require([v["reverse"] for v in rows] == [False, True])
        for m in scores:
            values = []
            for v in rows:
                sims = v["scores"][m]
                require(v["shape"] == [14, 64, 4096] and v["grid"] == [1, 16, 16])
                require(len(sims) == 6 and np.isfinite(sims).all())
                values.append(mean(sims[:3])-mean(sims[3:]))
            stable[m] += values[0]*values[1] < 0
            scores[m][r["event"]] = (values[0]-values[1])*(1 if r["first_is_five"] else -1)/2
    return scores, dict(stable)


def run(root):
    data, output = read(root/"key.json"), read(root/"library_out.json")
    with np.load(root/"features.npz", allow_pickle=False) as f:
        queue, refs = cards(data, dict(f))
    require(queue == read(root/"library.json") and set(queue) == set(output["rows"]) == set(refs))
    require(output["meta"] == dict(code=code("hole_library"), reader=code("hole_glm"), engine=code("evidence_glm"),
        archive=digest((root/"frames.zip").read_bytes()), plan=digest((root/"library.json").read_bytes()),
        config=output["model"]["config"], template=output["model"]["template"]))
    events = {r["event"]: r["operator"] for r in refs.values()}
    require(len(events) == len(refs))
    for k, (t, a, b) in queue.items():
        require(len(set(a+b)) == 6 and t not in a+b)
        require(all(events[v] != refs[k]["operator"] for v in a+b))
    truth, scores, labels = assignments(refs, output["rows"])
    enc, stability = tower(read(root/"encoder.json"), refs, output["meta"])
    scores.update(enc)
    labels.update({name: {k: 5 if v > 0 else 6 for k, v in s.items()} for name, s in enc.items()})
    report = dict(positions={}, groups={}, encoder_stable=stability)
    for name in scores:
        vals = labels[name]
        counts = {j: [sum(truth[k] == j == vals[k] for k in vals), sum(truth[k] == j for k in vals)] for j in (5, 6)}
        report["positions"][name] = dict(hits=sum(v[0] for v in counts.values()), n=len(truth),
            balanced=round(sum(a/b for a, b in counts.values())/2, 5), by_slot=counts,
            ties=sum(v == 0 for v in scores[name].values()))
    report["event_delta"] = dict(gain=sum(labels["glm"][k] == y != labels["cv"][k] for k, y in truth.items()),
                                 loss=sum(labels["cv"][k] == y != labels["glm"][k] for k, y in truth.items()))
    report["stable"] = sum(x["ab"]*y["ab"] < 0 for x, y in output["rows"].values())
    report["first_choice"] = sum(v["ab"] > 0 for pair in output["rows"].values() for v in pair)
    report["visual_tokens"] = sorted({v["visual"] for pair in output["rows"].values() for v in pair})
    report["median_s"] = round(median(sum(v["seconds"] for v in pair) for pair in output["rows"].values()), 4)
    report["vocab_ab"] = sum(v["top_ab"] for pair in output["rows"].values() for v in pair)
    reference = read(root/"hole_counts.json")
    details = {}
    for g, cases in groups(data["cases"]).items():
        summary, margins = {}, {}
        summary["order_control"] = order_control(cases, labels)
        for m in scores:
            ranking, types = classify(cases, scores[m], labels[m], truth)
            summary[m] = stats(cases, ranking)
            summary[m+"_binding"] = types
            margins[m] = ranking
            if m == "cv":
                require(summary[m] == reference[g]["methods"]["gallery_both_rule"])
        summary["delta"] = delta(cases, margins["glm"], margins["cv"])
        summary["strict_delta"] = {}
        for m in ("cv", "pre", "post"):
            benefit = Counter(gain=0, loss=0)
            for row in cases.values():
                ours, other = ([labels[n][f[1]] for f in row["frames"]] == row["mounts"]
                               for n in ("glm", m))
                benefit["gain"] += ours and not other
                benefit["loss"] += other and not ours
            summary["strict_delta"][m] = dict(benefit)
        summary["agreement"] = agreement(cases, margins["glm"], margins["cv"])
        untied = {k: r for k, r in cases.items() if all(scores["glm"][t[1]] != 0 for t in r["frames"])}
        summary["without_glm_ties"] = {m: classify(untied, scores[m], labels[m], truth)[1] for m in scores}
        report["groups"][g] = summary
        if g == "union":
            for k, row in cases.items():
                ids = [r[1] for r in row["frames"]]
                details[row["case"]] = dict(mounts=row["mounts"],
                    **{m: [labels[m][t] for t in ids] for m in scores})
    save(root/"reference_cases.json", details)
    save(root/"reference_counts.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
