"""Choose a repair before opening the new pose results. Shared clip and action budgets."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from joint_glm import ACTIONS, MODES, ORDERS, scores, signature, unpack
from motion_pool import check, digest, load


def observations(folder):
    idx = load(folder/"route_index.json")
    archive = folder/"route.zip"
    check(digest(Path(__file__).with_name("joint_input.py")) == idx["script"])
    jobs, _ = unpack(archive)
    check(idx["archive"] == digest(archive))
    check(set(jobs) == {h for h in idx["ids"].values() if h})
    check(len(jobs) == sum(bool(x) for x in idx["ids"].values()))
    return {k:jobs[h]["facts"] if h else None for k,h in idx["ids"].items()}, idx


def ready(folder):
    signals, idx = observations(folder)
    archive = folder/"route.zip"
    result = load(folder/"route_glm.json")
    check(all(result["meta"][k] == v for k, v in signature(archive).items()))
    jobs = result["rows"]
    check(set(jobs) == {h for h in idx["ids"].values() if h})
    log = {}
    for mode in MODES:
        logs = [r for r in result["logs"] if r["mode"] == mode]
        check(sorted(i for r in logs for i in range(r["start"], r["start"]+r["tasks"])) ==
              list(range(len(jobs))))
        check(all(r["visual"] == 288 and r["seconds"] > 0 for r in logs))
        log[mode] = dict(cases=len(jobs), prompts=3*len(jobs), visual_per_case=864,
                         seconds=round(sum(x["seconds"] for x in logs), 3),
                         top_letter=sum(u in result["meta"]["labels"] for v in result["rows"].values()
                                        for u in v[mode]["top"]))
    predictions = {}
    for k, h in idx["ids"].items():
        if h is None:
            continue
        r = result["rows"][h]
        check(set(r) == set(MODES))
        for name, item in r.items():
            check(scores(item["raw"]) == item["scores"] and len(item["top"]) == len(ORDERS))
            check(item["prompts"] == r["real"]["prompts"] and len(set(item["prompts"])) == 3)
        predictions[k] = r
    info = {k: result["engine"][k] for k in ("gpu", "attention", "model", "torch", "transformers")}
    info.update(runs=log, peak_mib=result["peak_mib"], batch=result["meta"]["batch"])
    return signals, predictions, info


def boundary(f):
    return min(abs(v) for v in f["dy"])


def select(signals, share=.2, flow_only=False):
    check(0 <= share <= 1)
    def rank(k):
        f = signals[k]
        if flow_only:
            return -f["flow"], k
        risk = max(f["flow"], 1-boundary(f)/.05)
        return -int(f["cut"]), -risk, k
    eligible = sorted((k for k, f in signals.items() if f is not None), key=rank)
    return eligible[:math.ceil(share*len(eligible))]


def cv_scores(f):
    # Prioritize a confirmed identity interruption over a small displacement.
    c = f["color"][1]-f["color"][0]
    swap = c+int(c > 0) if f["cut"] else c-1
    return {"keep":0., "swap":swap, "zoom":1-boundary(f)/.03}


def best(f, values):
    return max((action for action in ACTIONS if action != "swap" or f["alternative"]),
               key=lambda a: values[a])


def cv_action(f, name="cv"):
    if name == "keep":
        return "keep"
    if name == "always_zoom":
        return "zoom"
    switch = f["alternative"] and f["cut"] and f["color"][1] > f["color"][0]
    if name == "conservative":
        switch = switch and f["resnet"][1] > f["resnet"][0]
    if switch:
        return "swap"
    if name != "identity" and (boundary(f) < .03 or (name == "low" and f["confidence"] < .5)):
        return "zoom"
    return "keep"


def fixed_counts(keys, signals, values, swaps, zooms):
    """Exact dynamic program. Keep an action path for each reachable pair of counts."""
    check(0 <= swaps and 0 <= zooms and swaps+zooms <= len(keys) and len(set(keys)) == len(keys))
    state = {(0, 0):(0., "")}
    for step, k in enumerate(keys):
        s = values[k]
        check(all(math.isfinite(v) for v in s.values()))
        next_state = {}
        for (i, j), (score, path) in state.items():
            for code, action in enumerate(ACTIONS):
                if action == "swap" and not signals[k]["alternative"]:
                    continue
                a, b = i+int(action == "swap"), j+int(action == "zoom")
                if a > swaps or b > zooms or swaps-a+zooms-b > len(keys)-step-1:
                    continue
                v = score+s[action]-s["keep"]
                if (a,b) not in next_state or v > next_state[a,b][0]:
                    next_state[a,b] = (v, path+str(code))
        state = next_state
    check((swaps, zooms) in state, "infeasible review counts")
    return {k:ACTIONS[int(i)] for k, i in zip(keys, state[swaps,zooms][1])}


BASELINES = ("keep", "identity", "always_zoom", "cv", "low", "conservative")


def plan(signals, predictions, keys):
    check(all(signals[k] is not None for k in keys))
    methods = {name: {k:cv_action(signals[k],name) for k in keys}
               for name in BASELINES}
    values = {k:cv_scores(signals[k]) for k in keys}
    check(all(best(signals[k], values[k]) == methods["cv"][k] for k in keys))
    cv = Counter(methods["cv"].values())
    identity = Counter(methods["identity"].values())
    for mode in MODES:
        costs = {k:predictions[k][mode]["scores"] for k in keys}
        name = "glm" if mode == "real" else mode
        methods[name] = {k:best(signals[k], costs[k]) for k in keys}
        methods[name+"_at_cv"] = fixed_counts(keys, signals, costs, cv["swap"], cv["zoom"])
        if mode == "real":
            methods["glm_at_identity"] = fixed_counts(keys, signals, costs, identity["swap"], 0)
    counts = Counter(methods["glm"].values())
    methods["cv_at_glm"] = fixed_counts(keys, signals, values, counts["swap"], counts["zoom"])
    votes = []
    for i, order in enumerate(ORDERS):
        votes.append({k:best(signals[k],dict(zip(order,predictions[k]["real"]["raw"][i]))) for k in keys})
    methods["single"] = votes[0]
    methods["unanimous"] = {k:votes[0][k] if len({v[k] for v in votes}) == 1 else "keep" for k in keys}
    return methods


def apply(row, action, alternate, zoom):
    """Only the selected callback is invoked. Both receive the unmodified original."""
    check(action in ACTIONS)
    return row if action == "keep" else (alternate if action == "swap" else zoom)(row)


def execute(folder, group, method, share, scale="upper"):
    """Label-free replay with responses accessed only after all actions are frozen."""
    from vision import measure
    from motion_decide import direction
    check(scale in ("upper", "arm"))
    if method in BASELINES:
        inputs, meta = observations(folder)
    else:
        inputs, pred, _ = ready(folder)
        meta = load(folder/"route_index.json")
    check(meta["source"][group.name] == digest(group/"pairs.json"))
    pairs = load(group/"pairs.json")
    check(pairs["meta"]["requests"] == digest(group/"requests.json"))
    signals = {q["id"]:inputs[q["id"]] for q in load(group/"requests.json")["requests"]}
    chosen = select(signals, share)
    if method in BASELINES:
        actions = {k:cv_action(signals[k], method) for k in chosen}
    else:
        actions = plan(signals, pred, chosen)[method]
    for k in signals:
        path = group/"pool"/(k+".json")
        check(digest(path) == pairs["meta"]["rows"][k])
        row = load(path)
        side = row["side"]
        check(row["estimate"] == measure(row["tracks"], side))
        action = actions.get(k, "keep")

        def swap(_):
            result = load(group/"poses"/(k+".json"))
            check(result["box"] == row["alts"][pairs["rows"][k]["competitor"]])
            return measure([row["tracks"][0], result], side)

        def zoom(_):
            info = load(group/"zoom"/(k+".json"))
            check(info["input"] == digest(path))
            return measure([dict(joints=j) for j in info["results"][scale]["joints"]], side)

        actual = apply(row["estimate"], action, swap, zoom)
        yield dict(id=k, reviewed=k in actions, action=action, calls=ACTIONS.index(action),
                   original=direction(row["estimate"]), answer=direction(actual))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("group", type=Path)
    p.add_argument("--method", default="cv")
    p.add_argument("--share", type=float, default=.2)
    p.add_argument("--scale", choices=("upper","arm"), default="upper")
    a = p.parse_args()
    for result in execute(**vars(a)):
        print(json.dumps(result))
