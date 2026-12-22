"""Post-hoc grounded point checks, negative controls and blind rescoring. No training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

import accept_blind as blind
from accept_blind_input import disagree
from accept_glm import unpack
from motion_pool import check, digest, load, write
from motion_select import table


def target_detail(pred, ref, others, side):
    """Distance in pixels and as a fraction of *target* height for two landmarks."""
    j = 5 if side == "left" else 6
    def extract(r):
        return np.array(r["keypoints"], float).reshape(17, 3)[[j,j+4]]
    xy = np.array(pred, float)[[j,j+4], :2]
    t = extract(ref)
    check(t[:,2].min() > 0 and ref["bbox"][3] > 0)
    err = np.linalg.norm(xy-t[:,:2], axis=1)
    closer = [np.zeros(2, bool)]
    covered = [np.zeros(2, bool)]
    for other in others:
        o = extract(other)
        valid = (o[:,2] > 0) & np.isfinite(o).all(1)
        closer.append(valid & (np.linalg.norm(xy-o[:,:2], axis=1) <= err))
        covered.append(valid)
    return dict(distance=err.tolist(), relative=(err/ref["bbox"][3]).tolist(),
                nearest=(~np.any(closer, axis=0)).tolist(), competitor=np.any(covered, axis=0).tolist())


def check_points(root, folders, cases):
    details = {}
    for folder in folders:
        gold = load(folder/"truth.json")
        for q in load(folder/"requests.json")["requests"]:
            k = q["id"]
            c = cases[k]
            if "upper" not in c:
                continue
            g = gold[k]
            split = Path(q["files"][0]).parts[1]
            doc = load(root/"posetrack_data"/split/(g["seq"]+".json"))
            _, ix = table(doc)
            path = folder/"pool"/(k+".json")
            obs = load(folder/"zoom"/(k+".json"))
            check(obs["input"] == digest(path))
            sets = dict(keep=[r["joints"] for r in load(path)["tracks"][::3]],
                        upper=obs["results"]["upper"]["joints"])
            details[k] = {}
            for name, joints in sets.items():
                endpoints = []
                for t, est in zip(q["frames"][::3], joints):
                    ref = ix[g["track"], t]
                    others = [o for (a,b),o in ix.items() if b == t and a != g["track"]]
                    endpoints.append(target_detail(est, ref, others, q["side"]))
                check(np.allclose([r["distance"] for r in endpoints], c[name]["distance"], atol=1e-6))
                details[k][name] = dict(
                    worst=max(max(r["relative"]) for r in endpoints),
                    nearest=all(all(r["nearest"]) for r in endpoints),
                    competitor=all(all(r["competitor"]) for r in endpoints),
                    endpoints=endpoints)
    return details


def bias(rows, mode):
    raw = np.array([r[mode]["raw"] for r in rows.values()])
    delta = raw[:,:,0]-raw[:,:,1]
    a = int((delta > 0).all(1).sum())
    b = int((delta < 0).all(1).sum())
    tie = int((delta == 0).any(1).sum())
    return dict(both_A=a, both_B=b, any_tie=tie, same_meaning=len(rows)-a-b-tie)


def blind_choices(work):
    archive = work/"accept_blind.zip"
    idx = load(archive.with_suffix(".index.json"))
    result = load(archive.with_suffix(".json"))
    check(idx["code"] == digest(Path(__file__).with_name("accept_blind_input.py")))
    check(idx["archive"] == digest(archive) and result["meta"] == blind.signature(archive))
    jobs, _ = blind.unpack(archive)
    check(set(jobs) == set(result["rows"]) == set(idx["keys"].values()))
    check(len(jobs) == len(idx["keys"]))
    rows = {}
    for k,h in idx["keys"].items():
        row = result["rows"][h]
        check(set(row) == set(blind.MODES) and disagree(jobs[h]["facts"]))
        check(row["paired"]["prompts"] == row["blank"]["prompts"])
        for item in row.values():
            check(blind.scores(item["raw"]) == item["scores"])
        rows[k] = {m:row[m]["scores"] for m in blind.MODES}
    log = {}
    for mode in blind.MODES:
        calls = [r for r in result["logs"] if r["mode"] == mode]
        check(sorted(x["i"] for x in calls) == list(range(len(rows))))
        log[mode] = dict(seconds=round(sum(x["seconds"] for x in calls), 3), prompts=4*len(rows))
    write(work/"accept_blind_decisions.json", rows, True)
    return rows, log


def summarize(cases, detail, options, review, swaps):
    changes = {k for k in review if cases[k]["keep"]["pred"] != cases[k]["upper"]["pred"]}
    def summarize_one(keys):
        c = Counter()
        for k in review:
            r = cases[k]
            a = "upper" if k in keys else "keep"
            hit = r[a]["pred"] == r["label"]
            was = r["keep"]["pred"] == r["label"]
            q = detail[k][a]
            c.update(dict(accepted=int(a == "upper"), flips=int(k in changes and a == "upper"),
                          gain=int(hit and not was), loss=int(was and not hit),
                          supported=int(hit and r[a]["supported"]),
                          correct=int(hit), within05=int(hit and q["worst"] <= .05),
                          within10=int(hit and q["worst"] <= .1),
                          close_nearest=int(hit and q["worst"] <= .1 and q["nearest"]),
                          near_gain=int(hit and not was and q["worst"] <= .1 and q["nearest"])))
        c["total"] = c["correct"] + sum(
            r["swap" if k in swaps else "keep"]["pred"] == r["label"]
            for k,r in cases.items() if k not in review)
        return dict(c)
    out = {"keep": summarize_one(set()), "all": summarize_one(review)}
    decisions = {}
    for m in blind.MODES:
        selected = {k for k in changes if options[k][m]["margin"] > 0}
        decisions[m] = selected
        out[m] = dict(**summarize_one(selected),
                      stable=sum(options[k][m]["stable"] for k in changes),
                      unanimous=sum(options[k][m]["unanimous"] for k in changes))
    x, y = decisions["paired"], decisions["blank"]
    def correct(k, s):
        return cases[k]["upper" if k in s else "keep"]["pred"] == cases[k]["label"]
    out["real_vs_blank"] = dict(different=len(x ^ y),
            real_only=sum(correct(k,x) and not correct(k,y) for k in changes),
            blank_only=sum(correct(k,y) and not correct(k,x) for k in changes))
    return out


def audit(root, work, out):
    options, logs = blind_choices(work)
    data = {"blind_log": logs}
    all_flips = set()
    for name, ds in (("old", ("legacy","new","long")), ("fresh", ("fresh",))):
        archive = work/("accept_"+name+".zip")
        jobs, _ = unpack(archive)
        idx = load(archive.with_suffix(".index.json"))["keys"]
        flips = {k for k,h in idx.items() if h and disagree(jobs[h]["facts"])}
        all_flips.update(flips)
        cases = load(work/("joint_cases.json" if name == "old" else "accept_fresh_cases.json"))
        check(flips == {k for k,r in cases.items() if "upper" in r and r["keep"]["pred"] != r["upper"]["pred"]})
        details = check_points(root, [work/d for d in ds], cases)
        write(work/("accept_points_"+name+".json"), details, True)
        raw = load(archive.with_suffix(".json"))["rows"]
        sample = dict(bias={m:bias(raw,m) for m in ("real","gray")})
        plans = load(work/("accepted_"+name+".json"))["plans"]
        for group,(review, swaps) in plans.items():
            sample[group] = summarize(cases, details, options, set(review), set(swaps))
        data[name] = sample
    check(all_flips == options.keys())
    payload = json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)+"\n"
    if out.exists():
        check(out.read_text(encoding="utf8") == payload)
    else:
        out.write_bytes(payload.encode("utf8"))
    print("verified", len(options), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root","work","out"):
        p.add_argument(f, type=Path)
    audit(**vars(p.parse_args()))
