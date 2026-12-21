"""Evaluate receipt-dependent routing by recording. Predictions never borrow the partner answer."""
from pathlib import Path
from collections import Counter
from math import comb, isfinite
import argparse
import statistics

from contact_track import read, require, save
from evidence_glm import sha
from relay_glm import parse
from relay_inputs import MODES, unpack


def choice(delta):
    require(isfinite(delta))
    return None if delta == 0 else int(delta < 0)


def unpack_pair(records, free=False):
    a, b = records
    require(not a["flip"] and b["flip"])
    if free:
        x, y = (parse(r["raw"]) for r in records)
        require([x, y] == [a["choice"], b["choice"]])
        return x, (None if y is None else 1-y)
    return choice(a["ab"]), choice(-b["ab"])


def decisions(k, cv, score, free):
    u, v = score[k]
    a, b = unpack_pair(score[k])
    x, y = unpack_pair(free[k], True)
    out = dict(glm=choice((u["ab"]-v["ab"])/2), raw=a, reverse=b, both=a if a == b else None,
               free=x, free_rev=y, free_both=x if x == y else None, fixed=0)
    for name, margin in cv[k].items():
        require(name not in out)
        out[name] = choice(margin)
    return out


def stats(trials):
    # A positive number is correct, zero wrong, None invalid or tied.
    counts = Counter()
    for a, b in trials:
        counts["correct"] += (a == 1)+(b == 1)
        counts["invalid"] += (a is None)+(b is None)
        counts["pair"] += (a, b) == (1, 1)
        counts["inverted"] += (a, b) == (0, 0)
        counts["same_window"] += (a, b) in ((0, 1), (1, 0))
    return dict(counts)


def paired(before, after):
    require(len(before) == len(after))
    win, loss, diff = 0, 0, []
    for a, b in zip(before, after):
        x, y = a == [1, 1], b == [1, 1]
        win += y and not x
        loss += x and not y
        diff.append(b.count(1)-a.count(1))
    n = win+loss
    p = min(1., 2*sum(comb(n, k) for k in range(min(win, loss)+1))/2**n)
    gains = sum(x != 1 and y == 1 for a, b in zip(before, after) for x, y in zip(a, b))
    return dict(gained=gains, lost=gains-sum(diff), gained_pairs=win, lost_pairs=loss,
                exact_pair_p=round(p, 5), drop_one_net_range=[sum(diff)-max(diff), sum(diff)-min(diff)])


def check_rows(key, jobs):
    rows = key["rows"]
    require(len(rows) == 2*len(key["pool"]) > 0)
    require(set(jobs) == {x for r in rows for x in r["ids"].values()})
    for i, (p, (clip, info)) in enumerate(sorted(key["pool"].items())):
        a, b = rows[2*i:2*i+2]
        require([a["first"], b["first"]] == [17, 20])
        require(a["options"] == b["options"] and sorted(a["options"]) == [15, 18])
        require(a["ids"]["blank"] == b["ids"]["blank"])
        require(len({r["ids"][m] for r in (a, b) for m in ("blank", "low", "full")}) == 5)
        require(a["ids"]["near"] != b["ids"]["near"])
        for r in (a, b):
            require(r["person"] == p and r["clip"] == clip and set(r["ids"]) == set(MODES))
            require(r["target"] in (0, 1) and r["options"][r["target"]] == r["first"]-2)
            for h in r["ids"].values():
                require(jobs[h]["options"] == jobs[a["ids"]["blank"]]["options"])


def evaluate(root):
    key = read(root/"key.json")
    jobs, _ = unpack(root/"input.zip")
    check_rows(key, jobs)
    score, free, cv = [read(root/name) for name in ("score.json", "free.json", "cv.json")]
    require(key["archive"] == cv["archive"] == score["meta"]["archive"] == sha((root/"input.zip").read_bytes()))
    require(score["meta"] == free["meta"] and all(set(jobs) == set(d["rows"]) for d in (cv, score, free)))
    for d in (score, free):
        require(len({(r["prompt"], r["tokens"], r["visual"]) for rows in d["rows"].values() for r in rows}) == 1)
    pred = {k: decisions(k, cv["rows"], score["rows"], free["rows"]) for k in jobs}
    rows = key["rows"]
    detail = []
    for r in rows:
        selected = {m: pred[r["ids"][m]] for m in MODES}
        detail.append(dict(**r, answer=selected))
    save(root/"by_question.json", detail)
    results, trials = {}, {}
    for name in pred[next(iter(pred))]:
        tab = results[name] = {}
        table = trials[name] = {}
        for mode in MODES:
            outcomes = [None if d["answer"][mode][name] is None else
                        int(d["answer"][mode][name] == d["target"]) for d in detail]
            table[mode] = [outcomes[i:i+2] for i in range(0, len(outcomes), 2)]
            tab[mode] = stats(table[mode])
        tab["vs_low"] = paired(table["low"], table["full"])
        tab["vs_blank"] = paired(table["blank"], table["full"])
        unique = [r["ids"]["near"] != r["ids"]["full"] for r in rows]
        tab["near_n"] = sum(unique)
        tab["near_changed"] = sum(ok and d["answer"]["full"][name] != d["answer"]["near"][name]
                                  for ok, d in zip(unique, detail))
        tab["stable_pair_n"] = sum(all(unique[i:i+2]) for i in range(0, len(unique), 2))
        tab["pair_stable"] = sum(a == b == [1, 1] and all(unique[2*i:2*i+2])
                                 for i, (a, b) in enumerate(zip(table["full"], table["near"])))
        for order in ("FR", "RF"):
            sub = [v for v, (_, e) in zip(table["full"], [key["pool"][p] for p in sorted(key["pool"])])
                   if (e["17"]["mid"] < e["20"]["mid"]) == (order == "FR")]
            tab[order] = dict(n=len(sub), **stats(sub))
        print(name, [(m, tab[m]["correct"], tab[m]["pair"]) for m in MODES])
    inc = {name: paired(trials[name]["full"], trials["glm"]["full"]) for name in cv["rows"][next(iter(jobs))]}
    ins = {}
    for mode in MODES:
        rec = {}
        for name, source in (("score", score), ("free", free)):
            rs = [r for d in detail for r in source["rows"][d["ids"][mode]]]
            rec[name] = dict(tokens=rs[0]["tokens"], visual=rs[0]["visual"],
                             median_ms=round(1000*statistics.median(r["seconds"] for r in rs), 1),
                             peak_mib=round(max(r["peak_mib"] for r in rs), 1),
                             valid=sum(r.get("top_ab", r.get("choice") is not None) for r in rs))
        ins[mode] = rec
    save(root/"counts.json", dict(people=len(key["pool"]), archive=key["archive"], methods=results,
                                 glm_vs_cv=inc, inference=ins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    evaluate(parser.parse_args().root)
