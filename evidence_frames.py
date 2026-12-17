"""Candidate generation, gold states and independent selectors for IndustReal.

No outcomes are passed to the reader or proposals. The input zip may contain only
the six RGB files per recording, anonymous tokens and their integrity hashes.
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image

from procedure_audit import action_cycles, ensure, fastener_span, first_repair_frame, read_zip, rows
from evidence_glm import sha, write


def prepare(archive, root, out):
    records = defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for split in ("train", "val", "test"):
            for r in rows(read_zip(z, split + ".csv")):
                records[r[0]].append(r)
    folders = {f.parent.name: f.parent for f in root.rglob("PSR_labels_raw.csv")}
    ensure(set(records) == set(folders), "Missing recording")
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    with zipfile.ZipFile(out/"input.zip", "x") as pack:
        for clip, acts in sorted(records.items()):
            if "fastener" not in action_cycles(acts):
                continue
            left, right, *_ = fastener_span(acts)
            times = [left-15, left, left+15, right, right+15, right+50]
            ensure(times == sorted(set(times)), "Nonmonotone frames")
            tag = sha(("pilot-20261217:" + clip).encode())[:12]
            ensure(tag not in meta, "Duplicate token")
            hashes = {}
            for j, t in enumerate(times, 1):
                data = (folders[clip] / "rgb" / f"{t:06d}.jpg").read_bytes()
                name = f"{tag}-{j}.jpg"
                hashes[name] = sha(data)
                pack.writestr(name, data)
            meta[tag] = dict(clip=clip, times=times, images=hashes)
        pack.writestr("manifest.json", json.dumps({k: v["images"] for k, v in meta.items()},
                                                   sort_keys=True))
    write(out/"manifest.json", meta)


def state_labels(raw, times):
    history = [(int(Path(row[0]).stem), tuple(map(int, row[1:]))) for row in raw]
    ensure(all(len(r) == 11 and set(r) <= {-1, 0, 1} for _, r in history), "Bad state row")
    ensure(times == sorted(set(times)) and len(times) == 6, "Bad frame timestamps")
    ensure([t for t, _ in history] == sorted(t for t, _ in history), "Bad state order")
    def at(t):
        return next(r for j, r in reversed(history) if j <= t)
    window = [at(times[0])] + [r for t, r in history if times[0] < t <= times[-1]]
    targets = [j for j, states in enumerate(zip(*window))
               if -1 in states and 1 in states[states.index(-1)+1:]]
    support = []
    for a in range(3):
        for b in range(3, 6):
            if any(at(times[a])[j] == -1 and at(times[b])[j] == 1 for j in targets):
                support.append([a+1, b+1])
    return dict(local=bool(targets), global_label=first_repair_frame(raw) is not None,
                compatible_pairs=support)


def hand_centers(row):
    points = np.asarray(row[1:], dtype=np.float64).reshape(2, 26, 2)
    centers = []
    for hand in points:
        valid = hand[np.isfinite(hand).all(axis=1) & (hand != 0).any(axis=1)]
        if len(valid) >= 13:
            centers.append(np.median(valid, axis=0))
    return centers


def features(rgb, hand_row, detections):
    import cv2
    centers = hand_centers(hand_row)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharp = float(lap[h//6:5*h//6, w//6:5*w//6].var())
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (((hue >= 140) | (hue <= 4)) & (sat >= 80) & (val >= 45)).astype("uint8")
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
    pink = [[x, y, x+dx, y+dy, 1.] for x, y, dx, dy, area in stats if area >= 100]
    def merit(boxes):
        best = 0.
        for x1, y1, x2, y2, confidence in boxes:
            mid = np.array([(x1+x2)/2, (y1+y2)/2])
            d = min([np.linalg.norm(c-mid) for c in centers], default=np.hypot(w, h))
            candidate = confidence * np.exp(-d/(0.22*w))
            best = max(best, float(candidate))
        return best
    cropped = []
    for x, y in centers:
        left, top = max(int(x)-150, 0), max(int(y)-150, 0)
        right, end = min(int(x)+150, w), min(int(y)+150, h)
        if right-left >= 50 and end-top >= 50:
            cropped.append(float(lap[top:end, left:right].var()))
    return dict(center=sharp, hand_sharp=max(cropped, default=sharp), object_hand=merit(detections),
                pink_hand=merit(pink), boxes=len(detections), pink_boxes=len(pink), hands=len(centers))


def select(feats, key):
    """Identical score and tie-break in each half. No labels or reference times."""
    selected = []
    for off in (0, 3):
        group = feats[off:off+3]
        if key in ("object_hand", "pink_hand") and max(x[key] for x in group) > 0:
            scores = [x[key] * np.log1p(x["center"]) for x in group]
        else:
            mode = "center" if key == "center" else "hand_sharp"
            scores = [x[mode] for x in group]
        selected.append(int(np.argmax(scores)) + off + 1)
    return selected


def detect(pack, checkpoint, dest):
    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.transforms.functional import to_tensor
    torch.set_num_threads(4)
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=512, max_size=960)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    settings = dict(model=sha(checkpoint.read_bytes()), source=sha(pack.read_bytes()),
                    minimum=512, maximum=960, score=0.25, exclude=1)
    data = json.loads(dest.read_bytes()) if dest.exists() else {"settings": settings, "frames": {}}
    ensure(data["settings"] == settings, "Incompatible cache")
    with zipfile.ZipFile(pack) as z, torch.inference_mode():
        for tag, names in json.loads(z.read("manifest.json")).items():
            for name, digest in names.items():
                if name in data["frames"]:
                    continue
                buf = z.read(name)
                ensure(sha(buf) == digest, "Frame mismatch")
                im = Image.open(io.BytesIO(buf)).convert("RGB")
                start = perf_counter()
                output = model([to_tensor(im)])[0]
                elapsed = perf_counter() - start
                boxes = []
                for box, score, label in zip(output["boxes"], output["scores"], output["labels"]):
                    x1, y1, x2, y2 = box.tolist()
                    ratio = (x2-x1)*(y2-y1)/(im.width*im.height)
                    if float(score) >= .25 and int(label) != 1 and .002 <= ratio <= .9:
                        boxes.append([x1, y1, x2, y2, float(score), int(label)])
                data["frames"][name] = dict(boxes=boxes, seconds=elapsed)
            write(dest, data)
            print(len(data["frames"]), flush=True)


def compile_cases(folder, root):
    detections = json.loads((folder/"detections.json").read_bytes())
    meta = json.loads((folder/"manifest.json").read_bytes())
    dirs = {p.parent.name: p.parent for p in root.rglob("PSR_labels_raw.csv")}
    cases = {}
    with zipfile.ZipFile(folder/"input.zip") as z:
        for tag, item in sorted(meta.items()):
            loc = dirs[item["clip"]]
            hand = {int(Path(r[0]).stem): r for r in rows((loc/"hands.csv").read_text(encoding="utf-8-sig"))}
            feats = []
            for i, t in enumerate(item["times"], 1):
                name = f"{tag}-{i}.jpg"
                buf = z.read(name)
                ensure(sha(buf) == item["images"][name], "Frame mismatch")
                pic = np.asarray(Image.open(io.BytesIO(buf)).convert("RGB"))
                boxes = [b[:5] for b in detections["frames"][name]["boxes"]]
                feats.append(features(pic, hand[t], boxes))
            policies = {k: select(feats, k) for k in ("center", "hand_sharp", "object_hand", "pink_hand")}
            policies.update(fixed=[2, 4], delayed=[2, 6])
            raw = rows((loc/"PSR_labels_raw.csv").read_text(encoding="utf-8-sig"))
            cases[tag] = dict(**state_labels(raw, item["times"]), features=feats, choices=policies)
    write(folder/"cases.json", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--prepare", type=Path, help="Official archive of action labels")
    parser.add_argument("--detect", type=Path, help="Local COCO Faster R-CNN R50 FPN weights")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.recordings, args.directory)
    if args.detect:
        detect(args.directory/"input.zip", args.detect, args.directory/"detections.json")
        compile_cases(args.directory, args.recordings)
