"""Post-execution audit. Reference landmarks and correctness never enter the action policy."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from joint_glm import ACTIONS
from joint_route import fixed_counts, plan, ready, select
from joint_zoom import SCALES, window
from motion_audit import audit_track
from motion_decide import direction
from motion_pool import check, digest, load, write
from motion_select import table, truth
from vision import measure

DEV = {"v003", "v007", "v008", "v013", "v014", "v032", "v040"}
POLICIES = {"main": (.2, False), "all": (1., False), "flow20": (.2, True),
            "ten": (.1, False), "thirty": (.3, False)}
METHODS = ("keep", "identity", "always_zoom", "cv", "low", "conservative", "glm", "single",
           "unanimous", "glm_at_cv", "cv_at_glm", "gray", "donor", "gray_at_cv", "donor_at_cv",
           "glm_at_identity")


def merge(ends, replacement, side, part):
    """Change only shoulder/wrist on the selected side. Optional single-endpoint ablation."""
    check(part in ("both", "shoulder", "wrist", "start", "end"))
    a = np.array([t["joints"] for t in ends], dtype=float)
    b = np.asarray(replacement, dtype=float)
    check(a.shape == b.shape == (2, 17, 3) and np.isfinite(b).all())
    j = 5 if side == "left" else 6
    idx = [j] if part == "shoulder" else [j+4] if part == "wrist" else [j, j+4]
    for n in ([0] if part == "start" else [1] if part == "end" else [0, 1]):
        a[n, idx] = b[n, idx]
    return [dict(joints=x.tolist()) for x in a]


def quality(ends, ref, side):
    j = 5 if side == "left" else 6
    est = np.array([t["joints"] for t in ends], dtype=float)[:, [j, j+4], :2]
    target = np.asarray([a["keypoints"] for a in ref], dtype=float).reshape(2,17,3)[:, [j,j+4]]
    h = np.array([a["bbox"][3] for a in ref], dtype=float)
    check(min(h) > 0 and target[:,:,2].min() > 0)
    dy = est-target[:,:,:2]
    length = np.linalg.norm(dy,axis=-1)
    return dict(y=float(abs(dy[:,:,1]).mean()), xy=float(length.mean()),
                y_norm=float((abs(dy[:,:,1])/h[:,None]).mean()),
                xy_norm=float((length/h[:,None]).mean()),
                errors=dy.tolist(), distance=length.tolist())


def answer(ends, ref, side, supported):
    est = measure(ends,side)
    if est is None:
        return dict(pred="--", supported=False)
    return dict(pred=direction(est), supported=supported, estimate=est, **quality(ends,ref,side))


def audit(root, folder, signals):
    spec = load(folder/"joint_meta.json")
    check(spec["code"] == digest(Path(__file__).with_name("joint_zoom.py")))
    check(spec["source"] == digest(folder/"requests.json") and spec["pairs"] == digest(folder/"pairs.json"))
    index = load(folder/"pairs.json")
    gold = load(folder/"truth.json")
    previous = load(folder/"outcomes.json")
    rows = {}
    for q in load(folder/"requests.json")["requests"]:
        k, side = q["id"], q["side"]
        path = folder/"pool"/(k+".json")
        check(index["meta"]["rows"][k] == digest(path))
        p = load(path)
        g = gold[k]
        partition = Path(q["files"][0]).parts[1]
        doc = load(root/"posetrack_data"/partition/(g["seq"]+".json"))
        _, ix = table(doc)
        ref = [ix[g["track"], t] for t in q["frames"][::3]]
        check(all(a["person_id"] == g["person"] for a in ref))
        label = truth(ref,side)[0]
        check(label == g["label"] == previous[k]["truth"])
        ends = p["tracks"][::3]
        def identity(n, box):
            return audit_track(doc,q["files"][n],g["track"],box)["ok"]
        start = identity(0, ends[0]["box"])
        old = identity(-1, ends[1]["box"])
        keep = answer(ends, ref, side, start and old)
        check(keep["pred"] == previous[k]["original"])
        check(start == previous[k]["start"]["ok"] and old == previous[k]["old"]["ok"])
        r = dict(label=label, keep=keep)
        rows[k] = r
        if signals[k] is None:
            check(keep["pred"] == "--")
            continue
        z = load(folder/"zoom"/(k+".json"))
        check(z["input"] == digest(path) and z["id"] == k)
        for mode in SCALES:
            out = z["results"][mode]
            check(out["boxes"] == [window(a,side,mode) for a in ends])
            for part in ("both", "start", "end", "shoulder", "wrist"):
                pts = merge(ends,out["joints"],side,part)
                key = mode if part == "both" else mode+"_"+part
                r[key] = answer(pts,ref,side,start and old)
            check(r[mode]["estimate"] == out["estimate"])
            r[mode]["seconds"] = out["pose_s"]
        if signals[k]["alternative"]:
            alt = load(folder/"poses"/(k+".json"))
            check(alt["box"] == p["alts"][index["rows"][k]["competitor"]])
            status = identity(-1,alt["box"])
            check(status == previous[k]["challenger"]["ok"])
            r["swap"] = answer([ends[0],alt],ref,side,start and status)
            check(r["swap"]["pred"] == previous[k]["alternate"])
    check(set(rows) == set(gold) == set(previous))
    return rows


def outcome(r, action, mode="upper"):
    return r[mode if action == "zoom" else action]


def scored(r, action, mode="upper"):
    a = r["keep"]
    b = outcome(r,action,mode)
    hit = b["pred"] == r["label"]
    before = a["pred"] == r["label"]
    gain, loss = hit and not before, before and not hit
    prior = before and a["supported"]
    now = hit and b["supported"]
    improved = b["supported"] and a["supported"] and b["y"] < a["y"] and b["xy"] < a["xy"]
    return dict(correct=int(hit), gain=int(gain), loss=int(loss), net=int(gain)-int(loss),
                stay_correct=int(hit and before), stay_wrong=int(not hit and not before),
                changed_answer=int(a["pred"] != b["pred"]), supported=int(now),
                supported_gain=int(now and not prior), supported_loss=int(prior and not now),
                gain_with_id=int(gain and now), gain_with_better_joints=int(gain and improved),
                id_recovered=int(not a["supported"] and b["supported"]),
                id_lost=int(a["supported"] and not b["supported"]))


def tally(rows, decisions, mode="upper"):
    c = Counter()
    by_action = {act:Counter(dict(n=0, gain=0, loss=0, good_before=0,
                                gain_with_id=0, gain_with_better_joints=0)) for act in ACTIONS}
    for k, r in rows.items():
        action = decisions.get(k, "keep")
        x = scored(r, action, mode)
        c.update(x)
        if k in decisions:
            count = by_action[action]
            count.update(dict(n=1,good_before=int(r["keep"]["pred"]==r["label"])))
            for field in ("gain","loss","gain_with_id","gain_with_better_joints"):
                count[field] += x[field]
    c.update(dict(n=len(rows), slots=len(decisions), swap=by_action["swap"]["n"],
                  zoom=by_action["zoom"]["n"], keep=by_action["keep"]["n"]))
    c["calls"] = c["swap"]+2*c["zoom"]
    check(c["correct"] == c["stay_correct"]+c["gain"] and
          c["n"] == c["correct"]+c["loss"]+c["stay_wrong"])
    return dict(c, actions={k:dict(v) for k,v in by_action.items()})


def paired(rows, first, second, mode="upper"):
    check(set(first) == set(second))
    c = Counter()
    for k, a in first.items():
        b = second[k]
        x, y = (scored(rows[k], t, mode) for t in (a,b))
        c.update(dict(different=int(a!=b), first_only=int(x["correct"] and not y["correct"]),
              second_only=int(y["correct"] and not x["correct"]),
              supported_first_only=int(x["supported"] and not y["supported"]),
              supported_second_only=int(y["supported"] and not x["supported"])))
    return dict(c)


def capacity(rows, keys, mode):
    c = Counter()
    for k in keys:
        r = rows[k]
        orig = r["keep"]["pred"] == r["label"]
        w = "swap" in r and r["swap"]["pred"] == r["label"]
        z = r[mode]["pred"] == r["label"]
        c.update(dict(initial_errors=int(not orig), recoverable=int(not orig and (w or z)),
             swap_only=int(not orig and w and not z), zoom_only=int(not orig and z and not w),
             either=int(not orig and w and z), neither=int(not (orig or w or z)),
             with_id=int(not orig and ((w and r["swap"]["supported"]) or (z and r[mode]["supported"]))),
             safe_only_keep=int(orig and not (w or z))))
    return dict(c)


def opportunities(rows, actions, mode="upper"):
    """Multiple interventions may be correct, so do not assign a fabricated unique action."""
    c = Counter({k:0 for k in ("swap_only_hit", "zoom_only_hit", "either_hit",
                 "only_keep_hit", "avoidable_loss", "failed_to_fix", "took_action_on_unfixable")})
    for k, chosen in actions.items():
        r = rows[k]
        valid = [act for act in ACTIONS if act!="swap" or "swap" in r]
        good = {act for act in valid if outcome(r,act,mode)["pred"] == r["label"]}
        if not good:
            c["took_action_on_unfixable"] += int(chosen != "keep")
        elif "keep" in good:
            c["only_keep_hit"] += int(len(good)==1 and chosen=="keep")
            c["avoidable_loss"] += int(chosen not in good)
        elif chosen in good:
            c["either_hit" if len(good)>1 else chosen+"_only_hit"] += 1
        else:
            c["failed_to_fix"] += 1
    return dict(c)


def oracle_limit(rows, decisions, mode):
    """Optimistic per-group maxima only. These decisions are never provided to any policy."""
    keys = list(decisions)
    counts = Counter(decisions.values())
    signals = {k:dict(alternative="swap" in rows[k]) for k in keys}
    result = {}
    for target in ("correct", "supported"):
        weights = {k:{a:scored(rows[k],a,mode)[target] if a!="swap" or "swap" in rows[k]
                      else 0 for a in ACTIONS} for k in keys}
        oracle = fixed_counts(keys,signals,weights,counts["swap"],counts["zoom"])
        result[target] = tally(rows, oracle, mode)[target]
    return result


def experiment(rows, methods, selected, mode="upper"):
    values = {name:tally(rows, choices, mode) for name, choices in methods.items()}
    for name, choices in methods.items():
        values[name]["opportunities"] = opportunities(rows,choices,mode)
    pairs = {}
    for a,b in [("glm","cv"), ("glm","identity"), ("glm_at_identity","identity"),
                ("glm_at_cv","cv"), ("glm","cv_at_glm"),
                ("glm","gray"), ("glm","donor"), ("glm_at_cv","gray_at_cv"),
                ("glm_at_cv","donor_at_cv")]:
        if (a,b) in [("glm_at_cv","cv"), ("glm","cv_at_glm"), ("glm_at_identity","identity")]:
            check(all(values[a][key] == values[b][key] for key in ("slots","swap","zoom","calls")))
        pairs[a+"__"+b] = paired(rows, methods[a], methods[b], mode)
    return dict(methods=values, pairs=pairs, capacity=capacity(rows,selected,mode))


def diagnostics(rows, keys):
    assigned = {k:"zoom" for k in keys}
    matched = [rows[k] for k in keys if rows[k]["keep"]["supported"]]
    out = {}
    for mode in SCALES:
        parts = {}
        for part in ("both","start","end","wrist","shoulder"):
            name = mode if part=="both" else mode+"_"+part
            parts[part] = tally(rows,assigned,name)
        stats = {}
        for name in ("keep",mode):
            stats[name] = {f:round(float(np.mean([r[name][f] for r in matched])),7)
                           for f in ("y_norm","xy_norm","xy","y")} if matched else {}
        out[mode] = dict(substitute=parts, matched=len(matched), mean=stats,
                 seconds=round(sum(rows[k][mode]["seconds"] for k in keys),3),
                 better_y=sum(r[mode]["y"] < r["keep"]["y"] for r in matched),
                 better_xy=sum(r[mode]["xy"] < r["keep"]["xy"] for r in matched))
    return out


def report(root, base, folders):
    signals, pred, protocol = ready(base)
    manifest = load(base/"route_index.json")
    rows, groups = {}, {}
    for folder in folders:
        check(manifest["source"][folder.name] == digest(folder/"pairs.json"))
        batch = audit(root, folder, signals)
        check(not set(rows).intersection(batch))
        groups[folder.name] = list(batch)
        rows.update(batch)
        print("audited", folder.name, len(batch), flush=True)
    check(set(rows) == set(signals))
    output = dict(protocol=protocol, groups={})
    entries = {}
    for policy,(share,flow) in POLICIES.items():
        methods = {k:{} for k in METHODS}
        for group, members in groups.items():
            f = {k:signals[k] for k in members}
            selected = select(f,share,flow)
            tasks = plan(f,pred,selected)
            check(set(tasks)==set(METHODS))
            for name, m in tasks.items():
                methods[name].update(m)
        entries[policy] = methods
    write(base/"joint_decisions.json",entries)
    write(base/"joint_cases.json",rows)
    groups["total"] = list(rows)
    if DEV <= set(rows):
        groups.update(development=sorted(DEV), except_dev=sorted(set(rows)-DEV),
                      new_except_dev=sorted(set(rows)-DEV-set(groups["legacy"])))
    for group, members in groups.items():
        subset = {k:rows[k] for k in members}
        active = [k for k in members if signals[k] is not None]
        block = dict(n=len(members), eligible=len(active), zoom=diagnostics(subset,active))
        for policy, m in entries.items():
            choices = {name:{k:a for k,a in acts.items() if k in subset} for name,acts in m.items()}
            chosen = list(choices["keep"])
            if group in ("development", "except_dev", "new_except_dev"):
                # A filtered slice inherits the original policy. Fixed counts need not hold within it.
                block[policy] = dict(methods={name:tally(subset,v) for name,v in choices.items()},
                                     capacity=capacity(subset,chosen,"upper"))
            else:
                block[policy] = experiment(subset, choices, chosen)
                if policy in ("main", "all"):
                    block[policy+"_arm"] = experiment(subset, choices, chosen, "arm")
        output["groups"][group] = block
        if group in ("legacy","new","long"):
            block["limits"] = {name:oracle_limit(subset, {k:v for k,v in entries["main"][name].items()
                                 if k in subset},"upper") for name in ("cv","glm","identity")}
    if "total" in output["groups"] and {"legacy","new","long"} <= set(groups):
        output["groups"]["total"]["limits"] = {
            n: {target:sum(output["groups"][group]["limits"][n][target] for group in ("legacy","new","long"))
                for target in ("correct","supported")} for n in ("cv","glm","identity")}
    write(base/"joint_report.json",output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    result = report(**vars(parser.parse_args()))
    for name, row in result["groups"]["total"]["main"]["methods"].items():
        print(name, row["correct"], "+",row["gain"],"-",row["loss"], "calls",row["calls"])
