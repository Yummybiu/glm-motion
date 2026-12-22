"""Post-scoring analysis. Never provide the substituted landmarks to a policy."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from motion_audit import summary
from motion_decide import budget, direction
from motion_gate import replay
from motion_pool import check, load
from motion_select import table
from vision import measure


def substitutions(tracks, ref, side):
    """Return the four outcomes using the actual measurement code, varying only y."""
    j = {"left": 5, "right": 6}[side]
    a = np.asarray([tracks[i]["joints"] for i in (0, -1)], dtype=float)
    b = np.asarray([r["keypoints"] for r in ref], dtype=float).reshape(2, 17, 3)
    check(a.shape == b.shape and b[:, [j, j + 4], 2].min() > 0)
    out = {}
    for arm, ids in (("unchanged", []), ("shoulder", [j]), ("wrist", [j+4]),
                     ("both", [j, j+4])):
        pts = a.copy()
        pts[:, ids, 1] = b[:, ids, 1]
        out[arm] = direction(measure([dict(joints=r) for r in pts], side))
    return out


def landmarks(root, folder, requests, truth, rows):
    counts = Counter({name: 0 for name in ("wrong_boxes", "missing", "matched_wrong",
                     "wrist", "shoulder", "either_alone", "need_both", "both")})
    for k, r in rows.items():
        if r["original"] == r["truth"]:
            continue
        if r["original"] == "--":
            counts["missing"] += 1
            continue
        if not (r["start"]["ok"] and r["old"]["ok"]):
            counts["wrong_boxes"] += 1
            continue
        counts["matched_wrong"] += 1
        q, g = requests[k], truth[k]
        split = Path(q["files"][0]).parts[1]
        doc = load(root / "posetrack_data" / split / (g["seq"] + ".json"))
        _, ix = table(doc)
        ref = [ix[g["track"], q["frames"][i]] for i in (0, -1)]
        tracks = load(folder / "pool" / (k + ".json"))["tracks"]
        d = substitutions(tracks, ref, q["side"])
        check(d["unchanged"] == r["original"] and d["both"] == r["truth"])
        wrist, shoulder = (d[key] == r["truth"] for key in ("wrist", "shoulder"))
        counts.update(dict(wrist=int(wrist), shoulder=int(shoulder), both=1,
                           either_alone=int(wrist and shoulder),
                           need_both=int(not (wrist or shoulder))))
    return dict(counts)


def paired(rows, keys, prefix=""):
    """Separate changes to score, supported score, and person choice."""
    counts = Counter()
    for k, r in rows.items():
        def pick(name):
            return k in keys and r["change"].get(prefix + name, False)
        def score(change):
            ok = r["challenger" if change else "old"]["ok"]
            hit = r["alternate" if change else "original"] == r["truth"]
            return hit, hit and ok and r["start"]["ok"]
        a, b = pick("glm"), pick("color")
        first, second = score(a), score(b)
        counts.update(dict(different=int(a != b), glm_only=int(first[0] and not second[0]),
            color_only=int(second[0] and not first[0]), glm_only_supported=int(first[1] and not second[1]),
            color_only_supported=int(second[1] and not first[1])))
    return dict(counts)


def intervention(rows):
    checks = [r for r in rows.values() if r["change"].get("interrupted_glm") and
              r["original"] != r["truth"] == r["alternate"] and
              r["start"]["ok"] and r["challenger"]["ok"]]
    return dict(supported_fixes=len(checks),
                also_color=sum(r["change"]["color"] for r in checks),
                also_gray=sum(r["change"]["gray"] for r in checks),
                also_donor=sum(r["change"]["donor"] for r in checks),
                neither_control=sum(not (r["change"]["gray"] or r["change"]["donor"])
                                    for r in checks))


def verify_replay(folder, rows):
    result = {}
    for method in ("glm", "color", "resnet", "agree", "both", "verified"):
        lines = list(replay(folder, method))
        check(len(lines) == len(rows) and {r["id"] for r in lines} == set(rows))
        for line in lines:
            r = rows[line["id"]]
            flag = r["change"].get("interrupted_" + method, False)
            asked = r["change"].get("interrupted_swap", False)
            check(line["reviewed"] == asked and line["recomputed"] == flag)
            check(line["original"] == r["original"])
            check(line["answer"] == r["alternate" if flag else "original"])
            check(line["queried_glm"] == (asked and (method in ("glm", "agree") or
                  (method == "verified" and r["change"]["interrupted_both"]))))
        result[method] = {key: sum(x[key] for x in lines) for key in
                          ("reviewed", "queried_glm", "recomputed")}
    return result


def short_table(report, full=True):
    keep = ("keep", "glm", "color", "agree", "interrupted_glm", "interrupted_color")
    out = {k: report[k] for k in ("counts", "target", "orders")}
    for p, row in report["policies"].items():
        if not full and p != "all":
            continue
        names = row["methods"] if full and p == "all" else keep[:4] if p != "all" else keep
        out[p] = {k: v for k, v in row.items() if k != "methods"}
        out[p]["methods"] = {n: row["methods"][n] for n in names}
    return out


def collect(root, folders):
    output, seq, people, hashes = {}, set(), set(), set()
    total = 0
    for group, folder in folders.items():
        rows = load(folder / "outcomes.json")
        req = {q["id"]: q for q in load(folder / "requests.json")["requests"]}
        truth = load(folder / "truth.json")
        check(set(rows) == set(req) == set(truth))
        for k, q in req.items():
            g = truth[k]
            origin = g["seq"].split("_")[0]
            check(origin not in seq and g["person"] not in people)
            check(len(set(q["sha256"])) == 4 and not hashes.intersection(q["sha256"]))
            seq.add(origin)
            people.add(g["person"])
            hashes.update(q["sha256"])
            total += 1
        report = load(folder / "report.json")
        current = report["results"]["all"]
        check(current == summary(rows))
        diag = landmarks(root, folder, req, truth, rows)
        check(sum(diag[k] for k in ("missing", "wrong_boxes", "matched_wrong")) ==
              current["counts"]["initial_fail"])
        item = dict(protocol=report["protocol"], results=short_table(current),
                    missed=diag, references=intervention(rows), replay=verify_replay(folder, rows),
                    glm_vs_color=dict(all=paired(rows, set(rows)), flow20=paired(rows, budget(rows)),
                                      interrupted=paired(rows, set(rows), "interrupted_")))
        if len(report["results"]) > 1:
            item["subgroups"] = {k: short_table(v, False) for k, v in report["results"].items()
                                 if k != "all"}
        output[group] = item
    return dict(groups=output, distinct=dict(clips=total, source_prefix=len(seq),
                target_ids=len(people), frame_digests=len(hashes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    for name in ("legacy", "new", "long"):
        parser.add_argument("--" + name, type=Path)
    args = vars(parser.parse_args())
    destination = args.pop("out")
    data = args.pop("root")
    folders = {k: v for k, v in args.items() if v is not None}
    check(folders)
    result = collect(data, folders)
    destination.write_bytes((json.dumps(result, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n").encode())
    print(result["distinct"])
    for name, value in result["groups"].items():
        print(name, value["missed"], value["references"], value["glm_vs_color"]["interrupted"])
