"""Offline CPU controls on the 18 IndustReal fastener candidates.

Required separately: torch, torchvision, transformers, OpenCV, local checkpoints.
Each query's reference bank excludes all recordings of the same participant.
The pool mixes published splits and is for shortcut diagnosis only.
"""
import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from procedure_audit import (action_cycles, ensure, fastener_span, rank_summary,
                             read_zip, rows, state_flags, visual_probes)


def predictions(features, people, truth, image=False):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(truth, dtype=int)
    groups = np.asarray(people)
    ensure(np.isfinite(x).all() and len(x) == len(groups) == len(y), "Bad features")
    pred, ties = [], 0
    for i, person in enumerate(groups):
        ids = np.flatnonzero(groups != person)
        ensure(len(ids), "No reference people")
        if image:
            # Each of the two image vectors already has unit norm.
            distances = 1 - (x[ids] * x[i]).sum(axis=-1).mean(axis=-1)
        else:
            scale = x[ids].std(axis=0)
            # The reference mean cancels in pairwise differences.
            distances = np.linalg.norm((x[ids] - x[i]) / np.where(scale > 0, scale, 1), axis=1)
        closest = np.flatnonzero(distances == distances.min())
        ties += int(len(closest) > 1)
        pred.append(y[ids[closest[0]]])
    pred = np.asarray(pred)
    return pred, ties


def neighbor(features, people, truth, image=False):
    pred, ties = predictions(features, people, truth, image)
    y = np.asarray(truth, dtype=int)
    return {"hits": int((pred == y).sum()), "tp": int(((pred == 1) & (y == 1)).sum()),
            "fp": int(((pred == 1) & (y == 0)).sum()), "n": len(y), "ties": ties}


def color_boxes(pic, row):
    import cv2
    h, w = pic.shape[:2]
    ensure((w, h) == (1280, 720), "Unexpected RGB dimensions")
    hue, sat, value = cv2.split(cv2.cvtColor(pic, cv2.COLOR_RGB2HSV))
    mask = (((hue >= 140) | (hue <= 4)) & (sat >= 80) & (value >= 45)).astype("uint8")
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
    stats = stats[stats[:, 4] >= 100]
    if len(stats) == 0:
        return [0, 0, 0, -1, -1], [-1, -1]
    centers = stats[:, :2] + 0.5 * stats[:, 2:4]
    nearest = centers[np.argmin(np.linalg.norm(centers - [w/2, h/2], axis=1))]
    features = [len(stats), stats[:, 4].sum() / (w*h),
                (stats[:, 2] * stats[:, 3]).max() / (w*h), nearest[0]/w, nearest[1]/h]
    gaps = []
    for points in np.asarray(row[1:], dtype=float).reshape(2, 26, 2):
        points = points[np.isfinite(points).all(axis=1) & (points != 0).any(axis=1)]
        gap = -1
        if len(points) >= 13:
            gap = np.linalg.norm(centers - np.median(points, axis=0), axis=1).min()
        gaps.append(gap)
    return features, gaps


def frozen_features(images, checkpoint, config, safe):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50
    from safetensors.torch import load_file
    from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor

    torch.set_num_threads(4)
    with torch.inference_mode():
        net = resnet50(weights=None)
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        net.fc = torch.nn.Identity()
        net.eval()
        preprocess = ResNet50_Weights.IMAGENET1K_V2.transforms()
        x = torch.stack([preprocess(im) for im in images])
        y = torch.cat([net(batch) for batch in x.split(6)])
        yield "resnet50", torch.nn.functional.normalize(y).numpy()
        del net, x, y
        model = CLIPVisionModelWithProjection.config_class.from_pretrained(config, local_files_only=True)
        encoder = CLIPVisionModelWithProjection(model)
        subset = {k: v for k, v in load_file(str(safe)).items()
                  if k.startswith(("vision_model.", "visual_projection.")) and not k.endswith("position_ids")}
        encoder.load_state_dict(subset, strict=True)
        encoder.eval()
        preprocess = CLIPImageProcessor.from_pretrained(config, local_files_only=True)
        x = preprocess(images=images, return_tensors="pt")["pixel_values"]
        y = torch.cat([encoder(batch).image_embeds for batch in x.split(6)])
        yield "clip_b32", torch.nn.functional.normalize(y).numpy()


def run(args):
    from PIL import Image
    records = defaultdict(list)
    with zipfile.ZipFile(args.indust) as archive:
        for split in ("train", "val", "test"):
            for r in rows(read_zip(archive, split + ".csv")):
                records[r[0]].append(r)
    folders = {f.parent.name: f.parent for f in args.states.rglob("PSR_labels_raw.csv")}
    ensure(set(folders) == set(records), "All recordings required")
    people, truth, images, later = [], [], [], []
    vectors = defaultdict(list)
    for name, actions in sorted(records.items()):
        if "fastener" not in action_cycles(actions):
            continue
        people.append(name.split("_")[0])
        folder = folders[name]
        states = rows((folder / "PSR_labels_raw.csv").read_text(encoding="utf-8-sig"))
        truth.append("incorrect_then_correct" in state_flags(states))
        props = visual_probes(folder, actions)
        hands = {int(Path(r[0]).stem): r for r in
                 rows((folder / "hands.csv").read_text(encoding="utf-8-sig"))}
        timing = [props[k] for k in ("interval", "loosen_duration", "check_count")]
        hand = [props[k] for k in ("hand_path", "hand_step", "hand_distance", "hand_coverage")]
        boxes, gaps = [], []
        for t in fastener_span(actions)[:2]:
            with Image.open(folder / "rgb" / f"{t:06d}.jpg") as im:
                pic = im.convert("RGB")
            images.append(pic)
            box, gap = color_boxes(np.asarray(pic), hands[t])
            boxes.extend(box)
            gaps.extend(gap)
        vectors["timing"].append(timing)
        vectors["hand"].append(hand)
        vectors["color"].append(boxes)
        vectors["hand_color"].append(hand + boxes + gaps)
        vectors["hand_color_timing"].append(hand + boxes + gaps + timing)
        if args.delayed:
            second = fastener_span(actions)[1]
            with Image.open(folder / "rgb" / f"{second+50:06d}.jpg") as im:
                later.append(im.convert("RGB"))
    result = {"people": len(set(people)), "positive": sum(truth),
              "negative": len(truth) - sum(truth)}
    result["nearest"] = {key: neighbor(vec, people, truth) for key, vec in vectors.items()}
    if args.resnet:
        result["appearance_change"] = {}
        for key, embeddings in frozen_features(images + later, args.resnet, args.clip_config, args.clip_safe):
            paired = embeddings[:len(images)].reshape(len(truth), 2, -1)
            result["nearest"][key] = neighbor(paired, people, truth, image=True)
            diffs = 1 - (paired[:, 0] * paired[:, 1]).sum(axis=1)
            scores = [(label, {"delta": float(value)}) for label, value in zip(truth, diffs)]
            result["appearance_change"][key] = rank_summary(scores)["delta"]
            if later:
                alt = np.stack([paired[:, 0], embeddings[len(images):]], axis=1)
                before = predictions(paired, people, truth, image=True)[0] == truth
                after = predictions(alt, people, truth, image=True)[0] == truth
                result.setdefault("second_frame_plus_50", {})[key] = {
                    **neighbor(alt, people, truth, image=True),
                    "fixed": int((after & ~before).sum()), "broken": int((~after & before).sum())}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("indust", "states", "resnet", "clip-config", "clip-safe"):
        parser.add_argument("--" + flag, type=Path, required=flag in ("indust", "states"))
    parser.add_argument("--delayed", action="store_true", help="Also use second frame + 50")
    args = parser.parse_args()
    sources = (args.resnet, args.clip_config, args.clip_safe)
    if any(sources) and not all(sources):
        parser.error("Supply all three model paths or none.")
    if args.delayed and not all(sources):
        parser.error("--delayed requires all three model paths.")
    print(json.dumps(run(args), indent=2, sort_keys=True))
