"""Non-generative controls. Leave one person out; only reference labels can vote."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from evidence_glm import write
from procedure_audit import ensure, hand_summary, rows
from procedure_probes import color_boxes, frozen_features, predictions


def object_vector(boxes, merit):
    if not boxes:
        return [0, 0, 0, -1, -1, 0]
    x1, y1, x2, y2, prob, _ = max(boxes, key=lambda b: b[4])
    return [len(boxes), prob, (x2-x1)*(y2-y1)/921600, (x1+x2)/2560, (y1+y2)/1440, merit]


def run(folder, root, weights):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    cases = json.loads((folder/"cases.json").read_bytes())
    det = json.loads((folder/"detections.json").read_bytes())["frames"]
    paths = {p.parent.name: p.parent for p in root.rglob("PSR_labels_raw.csv")}
    tags = sorted(manifest, key=lambda k: manifest[k]["clip"])
    people = [manifest[t]["clip"].split("_")[0] for t in tags]
    truth = [cases[t]["local"] for t in tags]
    vectors = defaultdict(list)
    pictures, times = [], []
    for tag in tags:
        item = manifest[tag]
        directory = paths[item["clip"]]
        hands = rows((directory/"hands.csv").read_text(encoding="utf-8-sig"))
        idx = {int(Path(h[0]).stem): h for h in hands}
        stats = hand_summary(hands, item["times"][1], item["times"][3])
        h = list(stats.values())
        vectors["hand"].append(h)
        pink, objects = [], []
        times.append(sum(det[f"{tag}-{i}.jpg"]["seconds"] for i in range(1, 7)))
        for i in range(1, 7):
            t = item["times"][i-1]
            with Image.open(directory/"rgb"/f"{t:06d}.jpg") as im:
                rgb = im.convert("RGB")
            pictures.append(rgb)
            props = cases[tag]["features"][i-1]
            boxes = det[f"{tag}-{i}.jpg"]["boxes"]
            objects.append(object_vector(boxes, props["object_hand"]))
            features, distances = color_boxes(np.asarray(rgb), idx[t])
            pink.append(features + distances)
        for kind, seq in [("hand_color", pink), ("hand_object", objects)]:
            for label, ids in [("fixed", [2, 4]), ("delayed", [2, 6]), ("six", range(1, 7))]:
                vectors[kind+"_"+label].append(h + [v for i in ids for v in seq[i-1]])
    answers, ties = {}, {}
    def save(k, f, image=False):
        pred, ties[k] = predictions(f, people, truth, image=image)
        answers[k] = dict(zip(tags, map(bool, pred)))
    for key, data in vectors.items():
        save(key, data)
    for key, emb in frozen_features(pictures, *weights):
        seq = emb.reshape(len(tags), 6, -1)
        for name, ids in [("fixed", [1, 3]), ("delayed", [1, 5]), ("six", list(range(6)))]:
            save(key+"_"+name, seq[:, ids], True)
    ensure(len(det) == len(pictures), "unexpected cached frames")
    top = Counter(b["boxes"][0][5] for b in det.values() if b["boxes"])
    groups = [v["features"][i:i+3] for v in cases.values() for i in (0, 3)]
    meta = dict(people=len(set(people)), ties=ties, detection_s_median=round(median(times), 3),
                frames_with_boxes=sum(top.values()), top_coco_class_counts=dict(top),
                no_hands=sum(f["hands"] == 0 for g in groups for f in g),
                fallback_groups=sum(max(f["object_hand"] for f in g) == 0 for g in groups))
    write(folder/"controls.json", dict(answers=answers, meta=meta))
    print(meta)
    print({k: sum(x[t] == y for t, y in zip(tags, truth)) for k, x in answers.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "recordings", "resnet", "clip-config", "clip-safe"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    run(args.directory, args.recordings, (args.resnet, args.clip_config, args.clip_safe))
