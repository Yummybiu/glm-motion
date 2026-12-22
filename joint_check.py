"""Preselect label-free review keys and grade an optional semantic function-call control."""
import argparse
from collections import Counter
from pathlib import Path

from joint_generate import parse
from joint_glm import MODES, ORDERS
from joint_grade import paired, tally
from joint_route import observations, select
from motion_pool import check, digest, load, write


def selection(base, folders):
    inputs, idx = observations(base)
    keys = {}
    for folder in folders:
        check(idx["source"][folder.name] == digest(folder/"pairs.json"))
        pool = {q["id"]: inputs[q["id"]] for q in load(folder/"requests.json")["requests"]}
        for k in select(pool):
            check(k not in keys)
            keys[k] = idx["ids"][k]
    check(len(keys) == len(set(keys.values())))
    write(base/"semantic_keys.json", sorted(keys.values()), True)
    return keys


def parse_action(raw, alternative, relax):
    name = parse(raw,relax)
    return None if name == "swap" and not alternative else name


def score(base, folders, keys):
    gen = load(base/"route_semantic.json")
    prior = load(base/"route_glm.json")
    for n, path in [("script",Path(__file__).with_name("joint_generate.py")),
                    ("prompt",Path(__file__).with_name("joint_glm.py")),
                    ("selection",base/"semantic_keys.json"), ("archive",base/"route.zip")]:
        check(gen["meta"][n] == digest(path))
    for n in ("model","gpu","attention","config","template","torch","transformers"):
        check(gen["engine"][n] == prior["engine"][n])
    results = gen["rows"]
    check(set(results) == set(keys.values()))
    rows = load(base/"joint_cases.json")
    methods = load(base/"joint_decisions.json")["main"]
    check(set(methods["cv"]) == set(keys))
    decisions = {n:{} for n in ("strict","forward","reverse","agreement")}
    count = Counter()
    seconds = 0.
    for k, h in keys.items():
        v = results[h]
        check(len(v["generations"]) == 2 and v["visual"] == 576 and v["seconds"]>0)
        seconds += v["seconds"]
        acts = []
        for x in v["generations"]:
            check(x["strict"] == parse(x["raw"]) and x["compatible"] == parse(x["raw"],True))
            direct, relaxed = (parse_action(x["raw"], "swap" in rows[k], b) for b in (False, True))
            acts.append((direct,relaxed))
            count.update(dict(outputs=1, strict_valid=int(direct is not None),
                 compatible_valid=int(relaxed is not None), limit=int(x["tokens"]==80),
                 tokens=x["tokens"]))
        a,b = acts[0][1],acts[1][1]
        same = a is not None and a==b
        count["agreement"] += int(same)
        decisions["strict"][k] = acts[0][0] or "keep"
        decisions["forward"][k] = a or "keep"
        decisions["reverse"][k] = b or "keep"
        decisions["agreement"][k] = a if same else "keep"
    write(base/"semantic_decisions.json", decisions)
    score = {n:tally(rows,acts) for n,acts in decisions.items()}
    pairs = {n:paired(rows,acts,methods["cv"]) for n,acts in decisions.items()}
    by_group = {}
    for f in folders:
        batch = {q["id"]:rows[q["id"]] for q in load(f/"requests.json")["requests"]}
        by_group[f.name] = {n:tally(batch,{k:a for k,a in acts.items() if k in batch})
                            for n,acts in decisions.items()}
    all_keys = load(base/"route_index.json")["ids"]
    def bias(ids):
        arms = {}
        for mode in MODES:
            trials = [prior["rows"][all_keys[k]][mode] for k in ids if all_keys[k]]
            labels = prior["meta"]["labels"]
            top = [[labels.index(v) for v in trial["top"]] for trial in trials]
            votes = [dict(Counter(ORDERS[i][v[i]] for v in top)) for i in range(3)]
            arms[mode] = dict(n=len(trials), top_letters=dict(Counter("ABC"[j] for v in top for j in v)),
                              per_order=votes)
        return arms
    write(base/"semantic_counts.json",dict(counts=dict(count), seconds=round(seconds,3),
            methods=score, versus_cv=pairs, groups=by_group, main_bias=bias(keys), all_bias=bias(rows)))
    print(dict(count),round(seconds,3))
    for n,r in score.items():
        print(n,{k:r[k] for k in ("correct","gain","loss","keep","swap","zoom","calls")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["select","score"])
    p.add_argument("base", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    chosen = selection(args.base,args.folders)
    if args.mode == "score":
        score(args.base,args.folders,chosen)
