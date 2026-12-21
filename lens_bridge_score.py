"""Evaluate the neutral-tool, isolated-image and pure-vision controls on the same frames."""
import argparse
from pathlib import Path

import numpy as np

from contact_track import read, require, save
from evidence_glm import sha
from lens_frames import MODES
from lens_metrics import decode, measure, trials
from lens_probe import STAGES
from lens_slot import BOX
from relay_glm import parse
from relay_inputs import unpack
from relay_score import check_rows, paired


def signed_choice(x):
    require(x in (0, 1, None))
    return 0 if x is None else 1-2*x


def links(source, option):
    """Front minus rear scores, each query sees just one source and the two displayed options."""
    s, o = np.asarray(source, float), np.asarray(option, float)
    require(s.shape == o.shape and s.ndim == 2 and s.shape[1] == 2)
    # For scoring only we store [front, rear]; the rule picks larger front score for a front request.
    return np.sign(s)*(o-o[:, ::-1])


def verify_slot(first, slot):
    require(slot["meta"]["parent"] == first["meta"] and slot["meta"]["prefix"] == BOX)
    require(set(slot["rows"]) == set(first["rows"]))
    tags = first["model"]["labels"]
    valid = 0
    for k, pair in first["rows"].items():
        for a, b in zip(pair, slot["rows"][k], strict=True):
            require(a["top"] == slot["meta"]["first"] and a["top"] not in tags)
            require(a["flip"] == b["flip"] and a["grid"] == b["grid"] and a["tokens"]+1 == b["tokens"])
            valid += b["top"] in tags
    return dict(answer_open=2*len(first["rows"]), top_ab=valid)


def check_bridge(key, plan, jobs, original, match, single, generated, pics, cv, geo):
    require(key["archive"] == plan["parent"])
    require(set(plan["schedule"]) == {r["ids"]["full"] for r in key["rows"]})
    require({v for tab in plan["schedule"].values() for v in tab.values()} == set(jobs))
    require(len(jobs) == len(MODES)*len(key["rows"]) and len(pics) == 4*len(key["rows"]))
    require(all(t["archive"] == plan["archive"] for t in (cv, geo, match["meta"])))
    require(match["meta"] == single["meta"] == generated["meta"])
    require(set(cv["rows"]) == set(geo["rows"]) == set(match["rows"]) == set(generated["rows"]) == set(jobs))
    require(set(single["rows"]) == set(pics))
    require(len({r["prompt"] for obj in [match, generated] for rows in obj["rows"].values() for r in rows}) == 2)
    require(len({r["prompt"] for rows in single["rows"].values() for r in rows}) == 2)
    for t in (match, single, generated):
        for rows in t["rows"].values():
            require([r["flip"] for r in rows] == [False, True])
    for h, entry in plan["schedule"].items():
        require(set(entry) == set(MODES) and entry["remove"] == h and jobs[h] == original[h])
        for idx in entry.values():
            require(jobs[idx]["options"] == jobs[h]["options"])
    for obj in (match, generated):
        require(len({(r["prompt"], r["tokens"]) for rows in obj["rows"].values() for r in rows}) == 1)
        for rows in obj["rows"].values():
            for r in rows:
                require(r["grid"] == [[1, 14, 24], [1, 14, 24], [1, 22, 40]])
    for k, rows in single["rows"].items():
        require(all(r["grid"] == ([[1, 14, 24]] if pics[k].width == 336 else [[1, 22, 40]]) for r in rows))


def analyze(relay, root):
    key, plan = read(relay/"key.json"), read(root/"frame_key.json")
    original, _ = unpack(relay/"input.zip")
    check_rows(key, original)
    require(key["archive"] == sha((relay/"input.zip").read_bytes()))
    jobs, pics = unpack(root/"frames.zip")
    require(plan["archive"] == sha((root/"frames.zip").read_bytes()))
    match, first, free, single = (read(root/"near"/(s+".json")) for s in ("match", "single", "generate", "slot"))
    cv, geo = read(root/"cv.json"), read(root/"geometry.json")
    check_bridge(key, plan, jobs, original, match, first, free, pics, cv, geo)
    slot_check = verify_slot(first, single)
    oldcv = read(relay/"cv.json")
    primary = read(root/"probe.json")
    require(cv["weight"] == oldcv["weight"] and cv["clip"] == oldcv["clip"])
    for attr in ("gpu", "model", "attention", "labels", "config", "template", "torch", "transformers"):
        require(all(t["model"][attr] == primary["meta"]["model"][attr] for t in (match, first, single, free)))
    details = read(root/"individual.json")
    rows = key["rows"]
    n = len(rows)//2
    hids = [r["ids"]["full"] for r in rows]
    require(details["order"] == hids)
    target = np.array([r["target"] for r in rows]).reshape(n, 2)
    orient = 1-2*target
    positions = np.tile([0, 1], (n, 1))
    options = [jobs[k]["options"][r["target"]] for k, r in zip(hids, rows)]

    def isolated(ids):
        return np.array([[r["ab"] for r in single["rows"][k]] for k in ids]).reshape(n, 2, 2)

    def balance(a):
        return (a[..., 0]-a[..., 1])/2

    opt = isolated(options)
    report = dict(archive=plan["archive"], option=decode(opt, positions), slot=slot_check, n=n, modes={},
                  constrained=2*len(jobs), generated=2*len(jobs), isolated=2*len(pics))
    detail = dict(options=opt.tolist(), order=hids, modes={})
    for mode in MODES:
        ids = [plan["schedule"][h][mode] for h in hids]
        one = isolated([jobs[k]["receipt"] for k in ids])
        constrained, produced = [], []
        for k in ids:
            constrained.append([r["ab"] for r in match["rows"][k]])
            gens = free["rows"][k]
            require(all(parse(r["raw"]) == r["choice"] for r in gens))
            produced.append([signed_choice(r["choice"]) for r in gens])
        a = np.array(constrained).reshape(n, 2, 2)
        g = np.array(produced).reshape(n, 2, 2)
        fp = np.array([[r["fp"] for r in match["rows"][k]] for k in ids]).reshape(n, 2, 2)
        b = dict(constrained=decode(a, target), free=decode(g, target),
                 last_two_fp32=decode(fp, target),
                 format_errors=int((g == 0).sum()), agree=int(((g == np.sign(a)) & (g != 0)).sum()),
                 source=decode(one, positions), linked=measure(links(balance(one), balance(opt))), visual={})
        features = {}
        for name in STAGES:
            x = np.array([[r["cos"][name] for r in match["rows"][k]] for k in ids]).reshape(n, 2, 2)
            require(np.array_equal(np.sign(x[:, :, 0]), -np.sign(x[:, :, 1])))
            features[name] = x[:, :, 0]*orient
            if mode == "remove":
                require(np.array_equal(np.sign(features[name]), np.sign(details["stages"][name]["direct"])))
        for name in ("pixel", "clip", "resnet"):
            features[name] = np.array([cv["rows"][h][name] for h in ids]).reshape(n, 2)*orient
            if mode == "remove":
                require(all(abs(cv["rows"][h][name]-oldcv["rows"][h][name]) < 1e-5 for h in ids))
        geom = np.array([geo["rows"][h]["geometry"] for h in ids]).reshape(n, 2)*orient
        features["geometry"] = geom
        for name in ("clip", "resnet"):
            features["geo_"+name] = np.where(geom == 0, features[name], geom)
        b["visual"] = {k: measure(v) for k, v in features.items()}
        b["vs_free"] = {k: paired(trials(features[k]), trials(g[..., 0]*orient))
                        for k in ("post", "resnet", "geo_clip")}
        b["between"] = paired(trials(g[..., 0]*orient), trials(balance(a)*orient))
        b["correct_feature_but_wrong_action"] = int(((features["post"] > 0) & (g[..., 0]*orient <= 0)).sum())
        b["wrong_feature_but_correct_action"] = int(((features["post"] <= 0) & (g[..., 0]*orient > 0)).sum())
        report["modes"][mode] = b
        detail["modes"][mode] = dict(scores=a.tolist(), free=g.tolist(), source=one.tolist(),
                                     visual={k: v.tolist() for k, v in features.items()})
    save(root/"bridge_private.json", detail)
    save(root/"bridge.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("relay", type=Path)
    cli.add_argument("root", type=Path)
    results = analyze(**vars(cli.parse_args()))
    for mode, tab in results["modes"].items():
        print(mode, tab["free"]["first"], "signed", tab["constrained"]["balanced"]["correct"],
              "linked", tab["linked"]["correct"])
