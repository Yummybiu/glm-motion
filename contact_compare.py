"""Score the automatic selection of the initial contact point. No point labels go to the GPU."""
import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json
import zipfile

import numpy as np
from contact_rank import FEATURES, build, word
from contact_track import DEV, STEPS, read, require, save
from evidence_glm import sha
from wheel_audit import paired


def consensus(first, backward, n):
    """Indices are zero-based, the second model output uses reversed order."""
    require(all(v is None or 0 <= v < n for v in (first, backward)))
    b = n-1-backward if backward is not None else None
    return b, first if first == b else None


STARTS = ("ring", "fingers", "glm")


def predict_seeds(folder):
    """Model predictions and CV proposals only. No reference coordinates."""
    x = read(folder/"choice.json")
    data = read(folder/"decisions.json")
    require(data["code"] == sha(Path(__file__).with_name("contact_rank.py").read_bytes()))
    require(sha((folder/"choice.zip").read_bytes()) == data["archive"] == x["archive"])
    outputs = {k: {} for k in STARTS}
    for name, case in x["entries"].items():
        k, step = name.split("_")
        choices = case["choices"]
        result = data["rows"][case["uid"]][0]
        v = word(result["raw"], len(choices))
        require(v == result["vote"])
        for source in STARTS:
            seeds = outputs[source].setdefault(k, [None]*3)
            chosen = (None if v is None else choices[v]) if source == "glm" else max(choices, key=lambda x: x[source])
            seeds[STEPS.index(step)] = chosen["xy"] if chosen else None
    return outputs


def report(package):
    n = len(package)
    ready = sum(r["pick"]["consensus"] is not None for r in package.values())
    out = dict(n=n, present=sum(min(r["d"]) <= 12 for r in package.values()),
               within_three=sum(min(r["d"][i] for i in r["near"][:3]) <= 12 for r in package.values()),
               singles=sum(len(r["d"]) == 1 for r in package.values()),
               mean_random_hits=round(sum(sum(v <= 12 for v in r["d"])/len(r["d"])
                                          for r in package.values()), 2))
    policies = {p: {k: r["pick"][p] for k, r in package.items()}
                for p in (*FEATURES, "glm", "reverse", "consensus")}
    for p in FEATURES:
        order = sorted(package, key=lambda k: (-package[k]["margin"][p], package[k]["uid"]))
        keep = set(order[:ready])
        policies[p+"_equal"] = {k: (v if k in keep else None) for k, v in policies[p].items()}

    def correct(k, idx):
        return int(idx is not None and package[k]["d"][idx] <= 12)

    for p, chosen in policies.items():
        errs = [package[k]["d"][v] for k, v in chosen.items() if v is not None]
        covered = len(errs)
        hits = sum(x <= 12 for x in errs)
        out[p] = dict(recommended=covered, wrong=covered-hits, review=n-covered,
                      p8=sum(x <= 8 for x in errs), p12=hits, p20=sum(x <= 20 for x in errs))
    for a in ("glm", "consensus"):
        for p in FEATURES:
            b = p+"_equal" if a == "consensus" else p
            out[a]["vs_"+p] = paired([(k[0], correct(k, idx)-correct(k, policies[b][k]))
                                       for k, idx in policies[a].items()])
    return out


def evaluate(bank, folder, root, seeds, goals):
    x = read(folder/"choice.json")
    data = read(folder/"decisions.json")
    require(data["meta"]["model"] == "GLM-4.6V-Flash")
    require(sha((folder/"choice.zip").read_bytes()) == data["archive"] == x["archive"])
    require(data["code"] == sha(Path(__file__).with_name("contact_rank.py").read_bytes()))
    if root:
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"choice.zip"
            build(bank, root, target)
            require(read(target.with_suffix(".json"))["entries"] == x["entries"])
    rows, timings, tokens, package = data["rows"], [], [], {}
    with zipfile.ZipFile(folder/"choice.zip") as z:
        plan = json.loads(z.read("plan.json"))
        require(set(plan) == set(rows) == {v["uid"] for v in x["entries"].values()})
        expected = {h for images in plan.values() for h in images}
        require(len(z.namelist()) == len(expected)+1 and all(sha(z.read(h+".png")) == h for h in expected))
    for key, record in x["entries"].items():
        person, step = key.split("_")
        j = STEPS.index(step)
        xy = seeds[person][j]
        uid, choices = record["uid"], record["choices"]
        n = len(choices)
        require(sha("".join(plan[uid]).encode()) == uid and [c["image"] for c in choices] == plan[uid][2:])
        require(len(rows[uid]) == 2)
        votes = []
        for v in rows[uid]:
            pick = word(v["raw"], n)
            require(pick == v["vote"] and v["visual"] > 0)
            votes.append(pick)
            tokens.append(v["visual"])
            timings.append(v["seconds"])
        if xy is None:
            continue
        back, common = consensus(*votes, n)
        pred = dict(glm=votes[0], reverse=back, consensus=common)
        margin = {}
        for feature in FEATURES:
            order = sorted(range(n), key=lambda i: -choices[i][feature])
            if feature == "hand":
                near = order
            pred[feature] = order[0]
            margin[feature] = (choices[order[0]][feature]-choices[order[1]][feature] if n > 1 else float("inf"))
        path = read(folder/"sparse"/(key+".json"))["paths"]["auto_static"][0]
        require(np.allclose(path, choices[near[0]]["xy"], atol=.001))
        dist = [float(np.linalg.norm(np.array(c["xy"])-xy)) for c in choices]
        package[person, step] = dict(uid=uid, pick=pred, margin=margin, d=dist, near=near,
                                    endpoint=goals[person]["end"][j] is not None)
    require(len(rows) == 45 and len(package) == 44)
    return dict(all=report(package),
                remaining=report({k: r for k, r in package.items() if k[0] not in DEV}),
                endpoints=report({k: r for k, r in package.items() if r["endpoint"]}),
                multi=report({k: r for k, r in package.items() if len(r["d"]) > 1}),
                calls=len(tokens), median_seconds=round(median(timings), 4),
                visual_tokens=list(sorted(set(tokens))),
                invalid=sum(v["vote"] is None for pair in rows.values() for v in pair))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    for method, seeds in predict_seeds(folder).items():
        save(folder/("seeds_"+method+".json"), seeds)
