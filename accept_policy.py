"""Score the same post-measurement choice. Never open labels in this module."""
from collections import Counter
from pathlib import Path
import math

from accept_glm import MODES, ORDERS, scores, signature, unpack
from motion_pool import check, digest, load


def enough(pair):
    return pair is not None and pair[0]-pair[1] > .01


def decide(f, vote, forecast=None):
    """Both endpoints are committed together. Ties and unavailable evidence keep the old pair."""
    first, second = f["conf"]
    arm = f["length"]
    flow = f["n"] >= 3 and enough(f["flow"])
    actions = dict(keep=False, all=True, confidence=second > first, hold=enough(f["hold"]),
                   linear=enough(f["linear"]), flow=flow,
                   cv=flow and arm is not None and arm[1]-arm[0] <= .02)
    if forecast is not None:
        for name in ("anchor", "raw"):
            actions[name] = enough(forecast[name])
    for mode in MODES:
        s = scores(vote[mode]["raw"])
        actions["glm" if mode == "real" else mode] = s["margin"] > 0
        if mode == "real":
            actions["agree"] = s["both_new"]
    return actions


def check_forecast(path, idx, facts):
    data = load(path)
    check(data["inputs"] == idx["sources"] and set(data["rows"]) == set(facts))
    for k, row in data["rows"].items():
        for mode in ("anchor", "raw"):
            x = row[mode]
            check((x is None) == (facts[k]["hold"] is None))
            check(x is None or (len(x) == 2 and all(math.isfinite(v) and v >= 0 for v in x)))
    check(data["n"] == 2*sum(r["hold"] is not None for r in facts.values()))
    return data["rows"]


def prepare(archive, folders, forecast=None):
    idx = load(archive.with_suffix(".index.json"))
    check(idx["code"] == digest(Path(__file__).with_name("accept_inputs.py")))
    check(idx["sources"] == [digest(d/"requests.json") for d in folders])
    check(idx["archive"] == digest(archive))
    jobs, _ = unpack(archive)
    keys = {k:h for k,h in idx["keys"].items() if h is not None}
    check(set(jobs) == set(keys.values()) and len(keys) == len(jobs))
    facts = {k:jobs[h]["facts"] for k,h in keys.items()}
    result = load(archive.with_suffix(".json"))
    sig = signature(archive)
    check(all(result["meta"][k] == v for k,v in sig.items()))
    check(set(result["rows"]) == set(jobs))
    forecasts = check_forecast(forecast, idx, facts) if forecast else {}
    votes = {}
    choices = {}
    for k, h in keys.items():
        v = result["rows"][h]
        check(set(v) == set(MODES))
        for item in v.values():
            check(scores(item["raw"]) == item["scores"] and len(item["top"]) == len(ORDERS))
            check(item["prompts"] == v["real"]["prompts"] and len(set(item["prompts"])) == 2)
        votes[k] = v
        choices[k] = decide(facts[k], v, forecasts.get(k))
    logs = {}
    for mode in MODES:
        runs = [r for r in result["logs"] if r["mode"] == mode]
        check(sorted(i for r in runs for i in range(r["start"], r["start"]+r["tasks"])) ==
              list(range(len(jobs))))
        check(all(r["visual"] == 192 and r["seconds"] > 0 for r in runs))
        logs[mode] = dict(cases=len(jobs), prompts=2*len(jobs), visual_per_case=384,
                          seconds=round(sum(x["seconds"] for x in runs), 3),
                          max_padded_length=max(x["length"] for x in runs),
                          first_token_in_pair=sum(u in result["meta"]["labels"] for v in votes.values()
                                                  for u in v[mode]["top"]))
    info = {k: result["engine"][k] for k in ("gpu", "attention", "model", "torch", "transformers")}
    info.update(runs=logs, peak_mib=result["peak_mib"], batch=result["meta"]["batch"])
    return facts, choices, votes, info


def groups(facts, frozen=None):
    if frozen is None:
        order = sorted(facts, key=lambda k: (min(abs(x) for x in facts[k]["dy"][0]), k))
        return {"all": (set(order), set()), "near": (set(order[:math.ceil(.2*len(order))]), set())}
    check(set(frozen) <= set(facts) and Counter(frozen.values()) == {"keep":13, "swap":8, "zoom":21})
    zoom = {k for k,a in frozen.items() if a == "zoom"}
    swap = {k for k,a in frozen.items() if a == "swap"}
    return {"fixed": (zoom, swap), "all": (set(facts), set())}
