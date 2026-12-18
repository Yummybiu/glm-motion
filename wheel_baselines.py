"""Training-free hand, connected-component and CLIP baselines for two-window work orders."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from evidence_glm import sha, write
from procedure_audit import ensure
from wheel_views import WIDTH, HEIGHT

ENGLISH = ("a person attaching a wheel to the wide flat perforated plate of a toy car",
           "a person attaching a wheel to the two long parallel narrow beams of a toy car")


def vector(hands):
    return sum(([x[0]/WIDTH, x[1]/HEIGHT, float(np.hypot(x[0]/WIDTH-.5, x[1]/HEIGHT-.5)), 1.]
                if x is not None else [0., 0., 0., 0.] for x in hands), [])


def proxy(rgb, hands):
    import cv2
    xy = [np.array([h[0]/WIDTH, h[1]/HEIGHT]) for h in hands if h]
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, _, stats, centroids = cv2.connectedComponentsWithStats((gray < 60).astype("uint8"), connectivity=8)
    objs = []
    for (x, y, dx, dy, a), center in zip(stats[1:], centroids[1:]):
        area = a/(w*h)
        if .003 < area < .20 and .5 < dx/dy < 2 and a/(dx*dy) > .32:
            cx, cy = center/[w, h]
            gap = min((np.linalg.norm(p-[cx, cy]) for p in xy), default=1.)
            objs.append([area, cx, cy, gap])
    objs.sort(reverse=True)
    head = objs[0][:3] if objs else [0., 0., 0.]
    base = [len(objs), sum(o[0] for o in objs), *head]
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = ((hue > 140) | (hue <= 4)) & (sat >= 80) & (val >= 45)
    around = [min((q[3] for q in objs), default=1.), mask.mean(), np.mean(gray < 60)]
    return base, around


def names_by_clip(meta):
    groups = defaultdict(list)
    for name, row in sorted(meta.items()):
        groups[row["clip"]].append(name)
    return dict(groups)


def reference(meta, vectors, normalize):
    """Per query, references are train only and exclude the query person. No parameter search."""
    pairs = names_by_clip(meta)
    ref = [(u, v) if meta[u]["side"] == "front" else (v, u) for u, v in pairs.values()
           if meta[u]["split"] == "train"]
    val = {k: np.asarray(v, dtype=float) for k, v in vectors.items()}
    out = defaultdict(dict)
    for pair in pairs.values():
        left, right = pair
        bank = [(a, b) for a, b in ref if meta[a]["person"] != meta[left]["person"]]
        ensure(len(bank) and all(meta[k]["person"] != meta[left]["person"] for p in bank for k in p),
               "Missing or leaked reference")
        a = np.stack([val[k] for k, _ in bank])
        b = np.stack([val[k] for _, k in bank])
        scale = np.concatenate([a, b]).std(0) if normalize else np.ones_like(a[0])
        scale[scale < 1.e-8] = 1.
        a, b = a/scale, b/scale
        u, v = val[left]/scale, val[right]/scale
        ensure(np.isfinite([u, v]).all(), "Invalid features")
        for name, x in zip(pair, [u, v]):
            out["prototype"][name] = float((x-(a.mean(0)+b.mean(0))/2) @ (a-b).mean(0))
            out["neighbor"][name] = float(((b-x)**2).sum(1).min() - ((a-x)**2).sum(1).min())
        same = ((a-b-(u-v))**2).sum(1).min()
        flip = ((a-b+(u-v))**2).sum(1).min()
        out["pair_nn"][left] = float(flip-same)
        out["pair_nn"][right] = float(same-flip)
    return dict(out)


def extract(archive, meta, dest):
    features = defaultdict(dict)
    counts, covered = {}, 0
    with Streams(archive) as z:
        for tag, row in meta.items():
            hands, objects, both = [], [], []
            amount = []
            for key, frame in zip(row["views"]["full"], row["frames"]):
                buf = z.read(key+".png")
                ensure(sha(buf) == key, "Image mismatch")
                rgb = np.asarray(Image.open(io.BytesIO(buf)).convert("RGB"))
                hv = vector(frame["hands"])
                obj, gaps = proxy(rgb, frame["hands"])
                covered += int(obj[0] > 0 and (len(meta) == 60 or row["split"] == "test"))
                amount.append(obj[0])
                hands.extend(hv)
                objects.extend(obj)
                both.extend(hv + obj + gaps)
            features["pose"][tag] = hands
            features["dark_boxes"][tag] = objects
            features["pose_boxes"][tag] = both
            counts[tag] = sum(amount)
    scores = {model: reference(meta, data, True) for model, data in features.items()}
    write(dest, dict(scores=scores, count=counts, frames_with_candidates=covered))


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-10)


class Streams:
    """Use unchanged per-frame images from one or more existing bundles."""
    def __init__(self, paths):
        from contextlib import ExitStack
        self.paths = paths if isinstance(paths, (list, tuple)) else [paths]
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.archives = [self.stack.enter_context(zipfile.ZipFile(f)) for f in self.paths]
        except Exception:
            self.stack.close()
            raise
        return self

    def __exit__(self, *args):
        self.stack.close()

    def read(self, name):
        return next(z for z in self.archives if name in z.NameToInfo).read(name)


def clip_features(archive, meta, modes, config, safe, prompts=ENGLISH):
    import importlib.util
    import sys
    if sys.platform == "win32" and importlib.util.find_spec("pyarrow"):
        import pyarrow  # noqa: F401
    import torch
    from safetensors.torch import load_file
    from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer
    torch.set_num_threads(4)
    network = CLIPModel(CLIPModel.config_class.from_pretrained(config, local_files_only=True))
    weights = load_file(str(safe), device="cpu")
    network.load_state_dict({k: v for k, v in weights.items() if not k.endswith("position_ids")}, strict=True)
    network.eval()
    preprocess = CLIPImageProcessor.from_pretrained(config, local_files_only=True)
    tok = CLIPTokenizer.from_pretrained(config, local_files_only=True)
    names = sorted({digest for row in meta.values() for mode in modes for digest in row["views"][mode]})
    by_hash = {}
    with torch.inference_mode(), Streams(archive) as z:
        txt = tok(list(prompts), padding=True, return_tensors="pt")
        labels = norm(network.text_projection(network.text_model(**txt).pooler_output).numpy())
        for start in range(0, len(names), 12):
            batch = names[start:start+12]
            pictures = []
            for name in batch:
                raw = z.read(name+".png")
                ensure(sha(raw) == name, "CLIP view mismatch")
                pictures.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            pixel = preprocess(images=pictures, return_tensors="pt")["pixel_values"]
            vis = norm(network.visual_projection(network.vision_model(pixel).pooler_output).numpy())
            by_hash.update(zip(batch, vis))
            if start % 240 == 0:
                print("CLIP views", len(by_hash), len(names), flush=True)
    return by_hash, labels


def clip(archive, meta, dest, config, safe):
    modes = ("full", "center", "hand", "swap", "repeat", "no_hand_region", "joint", "joint_center")
    by_hash, labels = clip_features(archive, meta, modes, config, safe)
    scores = {}
    for mode in modes:
        vectors = {name: norm(np.mean([by_hash[k] for k in row["views"][mode]], axis=0))
                   for name, row in meta.items()}
        scores[mode] = reference(meta, vectors, False)
        scores[mode]["zero"] = {k: float(v @ (labels[0]-labels[1])) for k, v in vectors.items()}
    write(dest, dict(scores=scores, english=ENGLISH, weight_hash=sha(safe.read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--safe", type=Path)
    cli.add_argument("--reference", type=Path, help="Development folder supplying training references")
    args = cli.parse_args()
    folder = args.directory
    key = json.loads((folder/"key.json").read_bytes())
    paths = [folder/"views.zip"]
    if args.reference:
        base = json.loads((args.reference/"key.json").read_bytes())
        ref = {t: r for t, r in base.items() if r["split"] == "train"}
        ensure(len(ref) == 40 and len(key) == 38 and all(r["split"] == "test" for r in key.values())
               and not ({x["person"] for x in base.values()} & {x["person"] for x in key.values()}),
               "Unexpected reference bank")
        paths.append(args.reference/"views.zip")
        key.update(ref)
    extract(paths, key, folder/"cv.json")
    if args.config and args.safe:
        clip(paths, key, folder/"clip.json", args.config, args.safe)
