"""Pair each no-numbers GLM decision with its marker-only control."""
import argparse
import json
from pathlib import Path
import accept_blind as blind
from motion_pool import check, digest, load


def paired(rows, original, control, review, swaps):
    changes = {k for k in review if rows[k]["keep"]["pred"] != rows[k]["upper"]["pred"]}
    def correct(k, choices):
        if k in swaps:
            op = "swap"
        elif k in changes and choices[k]["margin"] > 0:
            op = "upper"
        else:
            op = "keep"
        return rows[k][op]["pred"] == rows[k]["label"]
    def counts(votes):
        selected = {k for k in changes if votes[k]["margin"] > 0}
        gain = sum(correct(k, votes) and rows[k]["keep"]["pred"] != rows[k]["label"] for k in selected)
        loss = sum(not correct(k, votes) and rows[k]["keep"]["pred"] == rows[k]["label"] for k in selected)
        return dict(accept=len(selected), gain=gain, loss=loss, correct=sum(correct(k,votes) for k in rows),
                    stable=sum(votes[k]["stable"] for k in changes))
    x, y = counts(original), counts(control)
    real = sum(correct(k, original) and not correct(k, control) for k in changes)
    dots = sum(correct(k, control) and not correct(k, original) for k in changes)
    check(x["correct"]-y["correct"] == real-dots)
    return dict(flips=len(changes), pixels=x, marks=y, pixels_only=real, marks_only=dots,
                different=sum((original[k]["margin"] > 0) != (control[k]["margin"] > 0) for k in changes))


def complement(rows, full, dots, choices, review):
    """Count corrections that none of the listed single controls also makes.

    This union is diagnostic only. An oracle would be needed to deploy the union.
    """
    gains = {k for k in review if rows[k]["keep"]["pred"] != rows[k]["label"]
             and rows[k]["upper"]["pred"] == rows[k]["label"]}
    yes = {k for k in gains if full[k]["margin"] > 0}
    via_dots = {k for k in yes if dots[k]["margin"] > 0}
    via_score = {k for k in yes if choices[k]["confidence"]}
    via_motion = {k for k in yes if any(choices[k][m] for m in ("hold","linear","flow","cv"))}
    return dict(gains=len(yes), also_markers=len(via_dots), also_confidence=len(via_score),
                also_motion=len(via_motion), outside_markers_and_confidence=len(yes-via_dots-via_score),
                outside_all_listed=len(yes-via_dots-via_score-via_motion))


def compare(work, out):
    get = lambda n: load(work/("accept_"+n+".json"))
    a, b = get("blind"), get("marks")
    i, j = get("blind.index"), get("marks.index")
    check(j["code"] == digest(Path(__file__).with_name("accept_marks.py")))
    check(set(i["keys"]) == set(j["keys"]))
    for name, result, idx in (("blind", a, i), ("marks", b, j)):
        check(result["meta"] == blind.signature(work/("accept_"+name+".zip")))
        check(set(idx["keys"].values()) == set(result["rows"]))
        check(idx["archive"] == result["meta"]["archive"])
    for key in ("model", "gpu", "attention", "template", "config", "torch", "transformers"):
        check(a["engine"][key] == b["engine"][key])
    first, second = {}, {}
    for k, h in i["keys"].items():
        raw = a["rows"][h]["pixels"]
        alt = b["rows"][j["keys"][k]]["pixels"]
        check(raw["prompts"] == alt["prompts"])
        first[k], second[k] = blind.scores(raw["raw"]), blind.scores(alt["raw"])
        check(first[k] == raw["scores"] and second[k] == alt["scores"])
    check(sorted(x["i"] for x in b["logs"] if x["mode"] == "pixels") == list(range(len(first))))
    data = dict(prompts=4*len(first), seconds=round(sum(x["seconds"] for x in b["logs"]), 3))
    for tag in ("old", "fresh"):
        rows = load(work/"joint_cases.json") if tag == "old" else get("fresh_cases")
        decisions = load(work/("accepted_"+tag+".json"))
        data[tag] = {}
        for g,(z,s) in decisions["plans"].items():
            trial = paired(rows, first, second, set(z), set(s))
            trial["overlap"] = complement(rows, first, second, decisions["choices"], set(z))
            check(trial["pixels"]["gain"] == trial["overlap"]["gains"])
            data[tag][g] = trial
    payload = json.dumps(data, allow_nan=False, sort_keys=True, indent=1)+"\n"
    if out.exists():
        check(out.read_text(encoding="utf8") == payload)
    else:
        out.write_bytes(payload.encode("utf8"))
    print(json.dumps(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("work","out"):
        p.add_argument(f, type=Path)
    compare(**vars(p.parse_args()))
