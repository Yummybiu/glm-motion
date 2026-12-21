"""Frozen image-only controls and transparent local SIFT geometry."""
import argparse
from pathlib import Path
from io import BytesIO
import json
import zipfile

import numpy as np
from PIL import Image

from contact_track import require, read, save
from hole_views import digest


def sift_features(im, xy):
    import cv2
    small = np.asarray(im.resize((896, 504), Image.Resampling.LANCZOS))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    mask = np.zeros(gray.shape, "uint8")
    cv2.circle(mask, tuple(np.rint(2*np.array(xy)).astype(int)), 185, 255, -1)
    pts, desc = cv2.SIFT_create(nfeatures=1600, contrastThreshold=.018).detectAndCompute(gray, mask)
    return np.array([p.pt for p in pts], dtype="float32")/2, desc, np.asarray(xy, float)


def geom(first, second):
    """Estimate a partial affine map around the first anchor. Return an explicit missing value on failure."""
    import cv2
    x, a, p = first
    y, b, q = second
    if min(len(x), len(y)) < 4:
        return dict(matches=0, inliers=0, distance=None)
    def knn(m, n):
        pairs = cv2.BFMatcher().knnMatch(m, n, k=2)
        return {(r.queryIdx, r.trainIdx) for r, s in pairs if r.distance < .8*s.distance}
    links = sorted(knn(a, b) & {(j, i) for i, j in knn(b, a)})
    out = dict(matches=len(links), inliers=0, distance=None)
    if len(links) < 4:
        return out
    i, j = zip(*links)
    cv2.setRNGSeed(7)
    A, mask = cv2.estimateAffinePartial2D(x[list(i)], y[list(j)], method=cv2.RANSAC,
                                         ransacReprojThreshold=3., maxIters=1200)
    if A is not None and mask is not None:
        out["inliers"] = int(mask.sum())
        if out["inliers"] >= 4 and .5 <= np.linalg.norm(A[:, 0]) <= 2:
            out["distance"] = float(np.linalg.norm(A@np.r_[p, 1]-q))
    return out


def clip_vectors(images, config, weights):
    import importlib.util
    import sys
    if sys.platform == "win32" and importlib.util.find_spec("pyarrow"):
        import pyarrow  # noqa: F401
    import torch
    from safetensors.torch import load_file
    from transformers import CLIPImageProcessor, CLIPModel
    torch.set_num_threads(3)
    model = CLIPModel(CLIPModel.config_class.from_pretrained(config, local_files_only=True))
    state = load_file(str(weights), device="cpu")
    model.load_state_dict({k: v for k, v in state.items() if not k.endswith("position_ids")}, strict=True)
    model.eval()
    pre = CLIPImageProcessor.from_pretrained(config, local_files_only=True)
    keys, res = sorted(images), {}
    with torch.inference_mode():
        for i in range(0, len(keys), 12):
            batch = keys[i:i+12]
            data = pre(images=[images[k] for k in batch], return_tensors="pt")["pixel_values"]
            y = model.visual_projection(model.vision_model(data).pooler_output)
            vec = torch.nn.functional.normalize(y, dim=-1).cpu().numpy()
            res.update(zip(batch, vec))
            if i % 60 == 0:
                print("views", i+len(batch), len(keys), flush=True)
    return res


def run(root, config, weights):
    import cv2
    cv2.setNumThreads(1)
    key = read(root/"key.json")
    require(key["meta"]["archive"] == digest((root/"frames.zip").read_bytes()))
    features, images, links = {}, {}, {}
    with zipfile.ZipFile(root/"frames.zip") as z:
        jobs = json.loads(z.read("jobs.json"))
        for f, row in key["entries"].items():
            for mode, suffix in (("full", ""), ("hand", "-local")):
                raw = z.read(f+suffix+".png")
                require(digest(raw) == (f if not suffix else row["local"]))
                img = Image.open(BytesIO(raw)).convert("RGB")
                if mode == "full":
                    features[f] = sift_features(img, row["xy"])
                # Keep the full field of view, including the chassis ends, for the CLIP processor.
                images[f+mode] = img.resize((224, 224), Image.Resampling.LANCZOS)
        for left, right in jobs.values():
            for x in left:
                for y in right:
                    links[x+"."+y] = geom(features[x], features[y])
    meta = dict(code=digest(Path(__file__).read_bytes()), archive=key["meta"]["archive"],
                key=digest((root/"key.json").read_bytes()), opencv=cv2.__version__)
    save(root/"geometry.json", dict(meta=meta, rows=links))
    print("geometry", len(links), flush=True)
    vectors = clip_vectors(images, config, weights)
    meta["weights"] = digest(weights.read_bytes())
    np.savez_compressed(root/"features.npz", **vectors)
    meta["features"] = digest((root/"features.npz").read_bytes())
    save(root/"visual_meta.json", meta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "config", "weights"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
