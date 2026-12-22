"""Diagnostic only. Test opposite prompts about the same two people using fixed detections."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from motion_decide import align
from motion_live import Pipe
from motion_pair import as_bytes, histogram, patch
from motion_pool import check, digest, image, load, write
from motion_select import table
from vision import iou, sha


def box(person):
    x, y, w, h = person["bbox"]
    return [x, y, x+w, y+h]


def match_other(ix, frames, actual, main, first):
    scores = sorted(((iou(actual, box(a)), n) for (n, t), a in ix.items() if t == frames[-1]),
                    reverse=True)
    if len(scores) < 2 or scores[0][0] < .5 or scores[0][0] <= scores[1][0]:
        return None
    n = scores[0][1]
    a = ix.get((n, frames[0]))
    if n == main or a is None or a["bbox"][3] < 80:
        return None
    if max(iou(box(a), first), iou(box(a), box(ix[main, frames[0]]))) >= .3:
        return None
    return a


def prepare(root, folder):
    import cv2
    cv2.setNumThreads(1)
    truth = load(folder / "truth.json")
    req = {q["id"]: q for q in load(folder / "requests.json")["requests"]}
    pairs = load(folder / "pairs.json")
    check(pairs["meta"]["archive"] == digest(folder / "review.zip"))
    tasks, bank = {}, {}
    with ZipFile(folder / "review.zip") as archive:
        for k, r in load(folder / "outcomes.json").items():
            if not (r["eligible"] and r["start"]["ok"] and r["old"]["ok"] != r["challenger"]["ok"]):
                continue
            q, g = req[k], truth[k]
            split = Path(q["files"][0]).parts[1]
            _, ix = table(load(root / "posetrack_data" / split / (g["seq"] + ".json")))
            tr = load(folder / "pool" / (k+".json"))["tracks"]
            other = load(folder / "poses" / (k+".json"))["box"] if r["old"]["ok"] else tr[-1]["box"]
            alt = match_other(ix, q["frames"], other, g["track"], tr[0]["box"])
            if alt is None:
                continue
            row = pairs["rows"][k]
            targets = [ix[g["track"], q["frames"][0]], alt]
            start = image(root, q, 0)
            anchors = []
            for a in targets:
                b = as_bytes(patch(start, box(a)))
                bank[sha(b)] = b
                anchors.append(sha(b))
            ends = [row["ids"][1+i] for i in row["order"]]
            for h in ends:
                bank[h] = archive.read(h + ".png")
                check(sha(bank[h]) == h)
            check(anchors[0] != anchors[1] and ends[0] != ends[1])
            tasks[k] = dict(anchors=anchors, ends=ends, order=row["order"],
                            target=0 if r["old"]["ok"] else 1)
    check(tasks)
    dest = folder / "flip.zip"
    tmp = dest.with_suffix(".pending")
    with ZipFile(tmp, "w") as z:
        for h in sorted(bank):
            z.writestr(ZipInfo(h + ".png"), bank[h])
    if dest.is_file():
        check(digest(dest) == digest(tmp))
        tmp.unlink()
    else:
        tmp.replace(dest)
    write(folder / "flip.json", dict(tasks=tasks, archive=digest(dest),
          source=digest(folder / "outcomes.json"), script=digest(Path(__file__))), True)
    print(folder.name, len(tasks), flush=True)


def data(folder):
    f = load(folder / "flip.json")
    check(f["archive"] == digest(folder / "flip.zip") and
          f["source"] == digest(folder / "outcomes.json") and f["script"] == digest(Path(__file__)))
    return f["tasks"]


def jobs(folder):
    triples = {}
    with ZipFile(folder / "flip.zip") as z:
        for row in data(folder).values():
            for anchor in row["anchors"]:
                png = [z.read(h + ".png") for h in [anchor] + row["ends"]]
                check([sha(p) for p in png] == [anchor] + row["ends"])
                key = sha("".join([anchor] + row["ends"]).encode())
                check(key not in triples)
                triples[key] = png
    return triples


def infer(folders, model, worker):
    check(bool(model) != bool(worker))
    if worker:
        reader = Pipe(worker)
    else:
        from motion_infer import Reviewer
        reader = Reviewer(model)
    try:
        for folder in folders:
            tasks = jobs(folder)
            for i, key in enumerate(sorted(tasks)):
                f = folder / "flip_scores" / (key + ".json")
                if not f.is_file():
                    result = reader(tasks[key])
                    check(result["hashes"] == [sha(p) for p in tasks[key]])
                    write(f, result, True)
                if i % 16 == 0 or i+1 == len(tasks):
                    print(folder.name, i+1, len(tasks), flush=True)
    finally:
        if worker:
            reader.close()


def cv(folders, weights):
    from relay_cv import resnet
    bank = {}
    for d in folders:
        check(digest(weights) == load(d / "pairs.json")["meta"]["weights"])
        for png in jobs(d).values():
            for p in png:
                bank[sha(p)] = Image.open(BytesIO(p)).convert("RGB")
    vectors = resnet(bank, weights)
    color = {k: histogram(im) for k, im in bank.items()}
    for folder in folders:
        scores = {}
        for key, imgs in jobs(folder).items():
            x, a, b = [sha(p) for p in imgs]
            scores[key] = {method: float(v[x] @ v[a]) - float(v[x] @ v[b])
                           for method, v in (("resnet", vectors), ("color", color))}
        write(folder / "flip_cv.json", dict(source=digest(folder / "flip.json"),
              weights=digest(weights), rows=scores), True)
        print(folder.name, len(scores), flush=True)


def evaluate(margins, target):
    check(target in (0, 1) and len(margins) == 2 and np.isfinite(margins).all())
    x, y = margins
    sign = 1 if target else -1
    first, second = x*sign > 0, y*sign < 0
    both = first and second
    return dict(first=int(first), second=int(second), both=int(both), flipped=int(x*y < 0),
                reverse_wrong=int(x*y < 0 and not both), ties=int(x == 0 or y == 0))


def grade(folder):
    rows = data(folder)
    ctr, log, per_case = Counter(), [], {}
    control = load(folder / "flip_cv.json")
    check(control["source"] == digest(folder / "flip.json"))
    for k, row in rows.items():
        vals = {method: [] for method in ("glm", "color", "resnet", "order1", "order2")}
        order = row["order"]
        for x in row["anchors"]:
            sig = [x] + row["ends"]
            key = sha("".join(sig).encode())
            r = load(folder / "flip_scores" / (key + ".json"))
            check(r["hashes"] == sig and r["visual"] == 576)
            log.append(r["seconds"])
            g = align(order, *r["gaps"])
            for name, f in (("glm", "margin"), ("order1", "first"), ("order2", "second")):
                vals[name].append(g[f])
            for name, gap in control["rows"][key].items():
                vals[name].append(gap * (1 if order[0] else -1))
        trial = {n: evaluate(v, row["target"]) for n, v in vals.items()}
        per_case[k] = dict(values=vals, scores=trial)
        for n, tests in trial.items():
            ctr.update({n+"_"+key: v for key, v in tests.items()})
        success = {name: bool(v["both"]) for name, v in trial.items()}
        ctr["glm_all_orders"] += int(success["order1"] and success["order2"])
        for baseline in ("color", "resnet"):
            ctr["glm_beats_"+baseline] += int(success["glm"] and not success[baseline])
            ctr[baseline+"_beats_glm"] += int(success[baseline] and not success["glm"])
        ctr["glm_beats_both"] += int(success["glm"] and not (success["color"] or success["resnet"]))
    check(2*len(rows) == len(log) == len(control["rows"]))
    write(folder / "flip_audit.json", per_case)
    return dict(ctr, clips=len(rows), visual_per_pair=1152, seconds=round(sum(log), 2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "cv", "infer", "grade"])
    p.add_argument("folders", type=Path, nargs="+")
    for opt in ("root", "weights", "model", "out"):
        p.add_argument("--"+opt, type=Path)
    p.add_argument("--worker", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.mode == "prepare":
        check(a.root)
        for folder in a.folders:
            prepare(a.root, folder)
    elif a.mode == "cv":
        check(a.weights)
        cv(a.folders, a.weights)
    elif a.mode == "infer":
        infer(a.folders, a.model, a.worker)
    else:
        check(a.out and len(set(d.name for d in a.folders)) == len(a.folders))
        totals = {d.name: grade(d) for d in a.folders}
        write(a.out, totals)
        for k, r in totals.items():
            print(k, r["clips"], r["glm_both"], r["color_both"], r["resnet_both"])


if __name__ == "__main__":
    main()
