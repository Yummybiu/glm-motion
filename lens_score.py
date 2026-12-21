"""Join blinded activations to the frozen relay key, keeping query-level scores private."""
import argparse
from pathlib import Path
import numpy as np

from contact_track import read, require, save
from evidence_glm import sha
from lens_metrics import decode, distance, match, measure, reference, trials, unit
from lens_probe import STAGES, LAYERS, POOLS, validate
from relay_inputs import unpack
from relay_score import check_rows, paired


def check(raw, relay, plan, jobs, images, key, blob):
    validate(plan, jobs, images)
    check_rows(key, jobs)
    old, free = [read(relay/(name+".json")) for name in ("score", "free")]
    require(raw["meta"]["archive"] == key["archive"] == plan["archive"] == old["meta"]["archive"]
            == free["meta"]["archive"] == sha((relay/"input.zip").read_bytes()))
    require(raw["states"] == sha(blob.read_bytes()) and raw["seconds"] > 0)
    for attr in ("gpu", "model", "attention", "labels", "config", "template", "torch", "transformers"):
        require(raw["meta"]["model"][attr] == old["model"][attr])
    require(set(raw["rows"]) == set(old["rows"]) == set(free["rows"]) == set(jobs))
    keys = key["rows"]
    original = sorted(sorted(r["ids"]["full"] for r in keys if r["person"] == p) for p in key["pool"])
    require(original == plan["pairs"])
    require(set(raw["patches"]) == {h for pair in original for h in pair})
    require(set(raw["controls"]) == {k for j in jobs.values() for k in j["options"]})
    exact, changes, free_agree, changed_arg = 0, 0, 0, 0
    grid = [[1, 14, 24], [1, 14, 24], [1, 22, 40]]
    for h, j in jobs.items():
        rows = raw["rows"][h]
        require([r["flip"] for r in rows] == [False, True])
        for i, x in enumerate(rows):
            y = old["rows"][h][i]
            require(x["grid"] == grid and y["visual"] == 388)
            require(all(y[k] == x[k] for k in ("prompt", "tokens", "flip")))
            exact += x["ab"] == y["ab"] and x["top"] == y["top"]
            free_agree += int(free["rows"][h][i]["choice"] == int(x["ab"] < 0) and x["ab"] != 0)
    for pair in original:
        for h, other in (pair, pair[::-1]):
            for i, r in enumerate(raw["patches"][h]):
                require(r["donor"] == other and i == r["flip"])
                b = raw["rows"][other][i]
                require({k: r[k] for k in b} == b, "Swap does not reproduce the donor at measured outputs")
                changes += r["ab"] != raw["rows"][h][i]["ab"]
                changed_arg += r["top"] != raw["rows"][h][i]["top"]
            require(len(raw["patches"][h]) == 2)
    for rows in raw["controls"].values():
        require([(r["task"], r["flip"]) for r in rows] ==
                [(k, f) for k in ("route", "copy") for f in (False, True)])
        require(all(r["grid"] == grid[:1]*3 for r in rows))
        require(rows[0]["prompt"] == next(iter(raw["rows"].values()))[0]["prompt"] != rows[2]["prompt"])
    return dict(replays=2*len(jobs), exact=exact, free_agree=free_agree, patched=4*len(original),
                different_ab=changes, changed_arg=changed_arg, unique_images=len(images),
                max_repeat_error=raw["repeat_error"],
                dims=raw["dims"], grid=grid)


def stratify(x, subset):
    return {s: measure(x[k]) for s, k in subset.items() if k.any()}


def activation_scores(v, near, keep, groups):
    """v: person x [source, option] x [front, rear] x dim. Slot order used for evaluation."""
    q, a = v[:, 0], v[:, 1]
    sim = match(q, a)
    qr, ar = reference(q), reference(a)
    near_scores = match(near, q)
    # Correct source readout given known option labels; and vice versa.
    # Eq. matching installation scores requires knowing which of the two was requested.
    order = ar.sum(1)
    both = np.sign(qr)*np.sign(order[:, None])
    out = dict(direct=measure(sim), source=measure(qr), option=measure(ar),
               source_by_order=stratify(qr, groups), option_by_order=stratify(ar, groups),
               direct_by_order=stratify(sim, groups), both_refs=measure(both),
               near=dict(correct=int((near_scores[keep] > 0).sum()), n=int(keep.sum()),
                         complete_pairs=measure(near_scores[keep.all(1)])))
    details = dict(direct=sim.tolist(), source=qr.tolist(), option=ar.tolist(),
                   near=near_scores.tolist(), both_refs=both.tolist())
    return out, details


def lang_scores(z):
    # z = recording, request, display order, 3 images + final, width
    require(z.ndim == 5 and z.shape[1:4] == (2, 2, 4))
    q = z[..., 2, :]
    end = z[..., 3, :]
    opt = z[..., :2, :]
    previous = abs(opt[:, 0]-opt[:, 1])
    out = dict(max_previous_difference=float(previous.max()))
    for name, vec in [("receipt", q), ("end", end)]:
        d = distance(vec[:, 0], vec[:, 1])
        change = np.max(abs(vec[:, 0]-vec[:, 1]), axis=-1)
        out[name] = dict(changed=int((change > 0).sum()), median_distance=round(float(np.median(d)), 10),
                         source=measure(reference(vec[:, :, 0])),
                         source_reordered=measure(reference(vec[:, :, 1])))
    return out


def analyze(relay, root):
    jobs, pics = unpack(relay/"input.zip")
    raw, plan, key = read(root/"probe.json"), read(root/"plan.json"), read(relay/"key.json")
    require(raw["meta"]["schedule"] == sha((root/"plan.json").read_bytes()))
    blob = root/"states.npz"
    checks = check(raw, relay, plan, jobs, pics, key, blob)
    rows, n = key["rows"], len(key["pool"])
    hids = [r["ids"]["full"] for r in rows]
    src = [jobs[h]["receipt"] for h in hids]
    alt = [jobs[r["ids"]["near"]]["receipt"] for r in rows]
    opt = [jobs[h]["options"][r["target"]] for h, r in zip(hids, rows)]
    keep = (np.array(src) != np.array(alt)).reshape(n, 2)
    targets = np.array([r["target"] for r in rows]).reshape(n, 2)
    orient = 1-2*targets
    by_stage = np.array([[e[str(i)]["mid"] < e[str(j)]["mid"] for i, j in [(17, 20), (15, 18)]]
                         for _, (_, e) in sorted(key["pool"].items())])
    groups = dict(remove_front_first=by_stage[:, 0], remove_rear_first=~by_stage[:, 0],
                  install_front_first=by_stage[:, 1], install_rear_first=~by_stage[:, 1])
    with np.load(blob, allow_pickle=False) as f:
        names, ids = f["names"].tolist(), f["jobs"].tolist()
        require(names == sorted(pics) and ids == sorted(hids))
        vec = f["vectors"]
        require(np.isfinite(vec).all() and vec.shape[:2] == (len(pics), len(POOLS)))
        ctx = f["context"][[ids.index(h) for h in hids]]
        require(ctx.shape == (2*n, 2, len(LAYERS), 4, 4096) and np.isfinite(ctx).all())
    ctx = ctx.reshape(n, 2, *ctx.shape[1:])
    lang = {str(k): lang_scores(ctx[:, :, :, i]) for i, k in enumerate(LAYERS)}
    result = dict(checks=checks, recordings=n, language=lang, architecture=raw["meta"]["impl"],
                  archive=key["archive"], inference=dict(seconds=round(raw["seconds"], 2),
                  peak_mib=round(raw["peak_mib"], 2)), stages={}, logits={}, baselines={}, paired={})
    detail = dict(order=hids, stages={}, logits={})
    baseline = {}
    for name in ("cv", "geometry"):
        inp = read(relay/(name+".json"))
        require(inp["archive"] == key["archive"])
        for method in (["clip", "resnet"] if name == "cv" else ["geometry"]):
            baseline[method] = np.array([inp["rows"][h][method] for h in hids]).reshape(n, 2)*orient
    require(plan["xy"] == {k: p["point"] for k, p in inp["points"].items()})
    for method in ("clip", "resnet"):
        baseline["geo_"+method] = np.where(baseline["geometry"] == 0, baseline[method], baseline["geometry"])
    result["baselines"] = {k: measure(v) for k, v in baseline.items()}
    draws = {}
    for task in ("original", "route", "copy"):
        for mode in ("ab", "fp"):
            name = task+"_"+mode
            tab = ([raw["rows"][h] for h in hids] if task == "original" else
                   [[r for r in raw["controls"][k] if r["task"] == task] for k in opt])
            scores = np.asarray([[r[mode] for r in row] for row in tab]).reshape(n, 2, 2)
            result["logits"][name] = decode(scores, targets)
            detail["logits"][name] = scores.tolist()
            draws[name] = scores[..., 0]*orient
    dims = [checks["dims"][k][1] for k in STAGES]
    require(sum(dims) == vec.shape[2])
    for stage, part in zip(STAGES, np.split(vec, np.cumsum(dims)[:-1], axis=2)):
        def select(keys):
            return part[[names.index(k) for k in keys]].reshape(n, 2, len(POOLS), -1)
        v = np.stack([select(src), select(opt)], axis=1)
        extra = select(alt)
        report, det = activation_scores(v[..., 0, :], extra[:, :, 0], keep, groups)
        center = match(v[:, 0, :, 1], v[:, 1, :, 1])
        report["center"] = measure(center)
        ok = np.any(v[..., 2, :] != 0, axis=-1)
        eligible = ok[:, 0] & ok[:, 1].all(axis=1, keepdims=True)
        local = np.zeros((n, 2))
        for i, j in zip(*np.where(eligible)):
            q = unit(v[i, 0, j, 2])
            a = unit(v[i, 1, :, 2])
            local[i, j] = q @ (a[j]-a[1-j])
        report["contact"] = dict(covered=int(eligible.sum()), complete=int(eligible.all(1).sum()),
                                 performance=measure(local))
        det.update(center=center.tolist(), contact=local.tolist())
        result["stages"][stage] = report
        detail["stages"][stage] = det
        draws[stage] = np.asarray(det["direct"])
    for k in ("block24", "pre", "geo_clip", "geo_resnet", "clip", "resnet", "original_ab"):
        v = baseline[k] if k in baseline else draws[k]
        result["paired"][k+"_to_post"] = paired(trials(v), trials(draws["post"]))
    save(root/"individual.json", detail)
    save(root/"counts.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("relay", type=Path)
    cli.add_argument("root", type=Path)
    output = analyze(**vars(cli.parse_args()))
    print(output["checks"])
    for stage, tab in output["stages"].items():
        print(stage, tab["direct"], tab["source"]["correct"], tab["option"]["correct"])
