"""Grade frozen choices after inference. Only the resulting group aggregates are public."""
import argparse
from collections import Counter
import json
from pathlib import Path

from accept_inputs import records
from accept_policy import groups, prepare
from accept_sample import eligible_pair
from joint_grade import answer, merge, paired, scored, DEV
from motion_audit import audit_track
from motion_pool import check, digest, load, write
from motion_select import table, truth


def reference(root, folder):
    meta = load(folder/"acceptance_manifest.json")
    check(meta["inputs"] == digest(folder/"requests.json"))
    check(meta["truth"] == digest(folder/"truth.json"))
    check(meta["code"] == digest(Path(__file__).with_name("accept_sample.py")))
    gold = load(folder/"truth.json")
    rows = {}
    for q, row, replacement in records([folder]):
        k, side = q["id"], q["side"]
        g = gold[k]
        split = Path(q["files"][0]).parts[1]
        doc = load(root/"posetrack_data"/split/(g["seq"]+".json"))
        paths, ix = table(doc)
        refs = [ix[g["track"], t] for t in q["frames"][::3]]
        check([paths[a["image_id"]] for a in refs] == q["files"][::3])
        check(eligible_pair(*refs, side) and all(a["person_id"] == g["person"] for a in refs))
        check(truth(refs, side)[0] == g["label"])
        ends = row["tracks"][::3]
        ok = all(audit_track(doc, q["files"][i], g["track"], row["tracks"][i]["box"])["ok"]
                 for i in (0, 3))
        r = dict(label=g["label"], keep=answer(ends, refs, side, ok))
        if replacement is not None:
            pts = merge(ends, replacement, side, "both")
            r["upper"] = answer(pts, refs, side, ok)
        rows[k] = r
    check(set(rows) == set(gold) and len(rows) == meta["count"])
    return rows


def check_inputs(rows, facts):
    check(set(facts) == {k for k, r in rows.items() if "upper" in r})
    for k, r in rows.items():
        if k not in facts:
            check(r["keep"]["pred"] == "--")
            continue
        for i, a in enumerate(("keep", "upper")):
            f = facts[k]
            s = "".join("U" if x < 0 else "D" if x > 0 else "-" for x in f["dy"][i])
            check(r[a]["pred"] == s and r[a]["estimate"]["confidence"] == f["conf"][i])
        check(r["keep"]["supported"] == r["upper"]["supported"])


def group(rows, choices, review, swaps):
    check(not review.intersection(swaps) and review <= choices.keys() and bool(review))
    names = list(next(iter(choices.values())))
    before = {k: "swap" if k in swaps else "keep" for k in rows}
    changes = {k for k in review if rows[k]["keep"]["pred"] != rows[k]["upper"]["pred"]}
    methods, decisions = {}, {}
    for name in names:
        selected = {k for k in review if choices[k][name]}
        actions = {k:"zoom" if k in selected else a for k, a in before.items()}
        decisions[name] = actions
        c = Counter()
        for k, act in actions.items():
            score = scored(rows[k], act)
            for stat in ("correct", "supported", "gain", "loss"):
                c[stat] += score[stat]
        zz = [scored(rows[k], "zoom") for k in selected]
        for key in ("gain", "loss", "gain_with_id", "gain_with_better_joints", "supported_loss"):
            c["repeat_"+key] = sum(x[key] for x in zz)
        c["accepted"] = len(selected)
        c["flips"] = len(selected & changes)
        c["repeat_net"] = c["repeat_gain"]-c["repeat_loss"]
        c["id_accepted"] = sum(rows[k]["keep"]["supported"] for k in selected)
        for key in ("xy", "y"):
            better = sum(rows[k]["keep"]["supported"] and rows[k]["upper"][key] < rows[k]["keep"][key]
                         for k in selected)
            c[key+"_improved"] = better
        methods[name] = dict(c)
    for m in methods.values():
        check(m["correct"] == methods["keep"]["correct"] + m["repeat_net"])
        check(m["flips"] >= m["repeat_gain"] + m["repeat_loss"])
    pairs = {}
    for a,b in (("glm","cv"), ("glm","gray"), ("cv","flow"), ("glm","keep"),
                ("anchor","linear"), ("anchor","cv"), ("anchor","hold")):
        if a not in decisions:
            continue
        res = paired(rows, decisions[a], decisions[b])
        res["different_on_flips"] = sum(decisions[a][k] != decisions[b][k] for k in changes)
        pairs[a+"_vs_"+b] = res
    return dict(n=len(rows), review=len(review), swaps=len(swaps), pose_calls=2*len(review)+len(swaps),
                flips=len(changes), supported_flips=sum(rows[k]["keep"]["supported"] for k in changes),
                initial=sum(r["keep"]["pred"] == r["label"] for r in rows.values()),
                pre_ceiling=methods["keep"]["correct"]+methods["all"]["repeat_gain"],
                methods=methods, pairs=pairs)


def evaluate(root, work, name, with_forecast):
    hist = name == "old"
    folders = [work/f for f in (("legacy", "new", "long") if hist else ("fresh",))]
    archive = work/("accept_"+name+".zip")
    extra = work/("accept_forecast_"+name+".json") if with_forecast else None
    facts, choices, votes, info = prepare(archive, folders, extra)
    frozen = load(work/"joint_decisions.json")["main"]["cv"] if hist else None
    sets = groups(facts, frozen)
    # The list of approved replacements is fixed before opening evaluation labels.
    suffix = "_plus" if with_forecast else ""
    write(work/("accepted_"+name+suffix+".json"), dict(choices=choices,
          requests=digest(archive.with_suffix(".index.json")), result=digest(archive.with_suffix(".json")),
          plans={t:[sorted(z), sorted(s)] for t,(z,s) in sets.items()}), True)
    rows = load(work/"joint_cases.json") if hist else reference(root, folders[0])
    check_inputs(rows, facts)
    check(set(rows) == set(load(archive.with_suffix(".index.json"))["keys"]))
    if hist:
        check(len(rows) == 210 and len(facts) == 205 and DEV <= facts.keys())
        write(work/("accept_seven"+suffix+".json"), {k: choices[k] for k in DEV}, True)
    else:
        write(work/"accept_fresh_cases.json", rows, True)
    out = {n:group(rows, choices, z, sw) for n,(z,sw) in sets.items()}
    for key, (review, _) in sets.items():
        out[key]["letter_agreement"] = {mode:sum(
            v[mode]["scores"]["both_new"] or v[mode]["scores"]["both_old"]
            for k,v in votes.items() if k in review) for mode in ("real", "gray")}
    out["available"] = len(facts)
    out["missing"] = len(rows)-len(facts)
    out["opposite"] = sum(r["label"][0] != r["label"][1] for r in rows.values())
    out["engine"] = info
    return out


def run(root, work, out, with_forecast=False, fresh_only=False):
    tags = ("fresh",) if fresh_only else ("old", "fresh")
    data = {name:evaluate(root, work, name, with_forecast) for name in tags}
    if not fresh_only:
        check(data["old"]["fixed"]["methods"]["all"]["correct"] == 183)
        check(data["old"]["fixed"]["methods"]["keep"]["correct"] == 184)
    for name in tags:
        for key, g in data[name].items():
            if type(g) is dict and "methods" in g:
                print(name, key, "n", g["n"], "review", g["review"], "flips", g["flips"])
                for method, m in g["methods"].items():
                    print(method, *(m[t] for t in ("accepted","flips","repeat_gain","repeat_loss",
                                                    "correct","supported","repeat_gain_with_better_joints")))
    payload = json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)+"\n"
    if out.exists():
        check(out.read_text(encoding="utf8") == payload, "frozen counts differ")
    else:
        out.write_bytes(payload.encode("utf8"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "work", "out"):
        p.add_argument(f, type=Path)
    p.add_argument("--with-forecast", action="store_true", help="Include optional external residuals")
    p.add_argument("--fresh-only", action="store_true", help="Evaluate a new manifest without historical trials")
    run(**vars(p.parse_args()))
