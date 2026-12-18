"""Frozen, point-prompted tracking on a known action window. No target annotations at inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

STEPS = ("15", "18", "30")
DELAY = (0, 4, 8, 12, 16, 20)
SIZE = (448, 252)
DEV = {"17", "27"}


def require(ok, message="Inconsistent input"):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1, sort_keys=True)
    tmp = path.with_suffix(".pending")
    tmp.write_bytes((raw+"\n").encode())
    tmp.replace(path)


def index(folder):
    records = {}
    for batch in ("first", "second"):
        for name, r in read(folder/batch/"index.json").items():
            key = name.split("_")[0]
            require(key not in records and name == key+"_main_0_1")
            records[key] = r
    return records


def times(rec, step, mode):
    b = rec["spans"][step]["end"]
    local = [b-4]+[b+d for d in DELAY]
    if mode == "dense":
        return list(range(b-4, b+21))
    if mode == "sparse":
        return local
    require(step == "15" and mode in ("jump", "bridge"))
    end = rec["spans"]["18"]["end"]-4
    if mode == "bridge":
        return list(range(b-4, end+1))
    middle = rec["events"]["18"]["times"]["A"][0]
    extra = rec["events"][step]["times"].get("change", [])
    return sorted(set(local+[middle, end]+extra))


def frame(root, person, t, rec):
    raw = (root/(person+"_main_0_1")/"rgb"/f"{t:06d}.jpg").read_bytes()
    digest = sha256(raw).hexdigest()
    if str(t) in rec["pictures"]:
        require(digest == rec["pictures"][str(t)]["source"], "input frame changed")
    import io
    with Image.open(io.BytesIO(raw)) as im:
        require(im.size == (1280, 720))
        return np.asarray(im.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)), digest


def pink(image):
    rgb = image.astype(np.int16)
    r, g, b = [rgb[..., i] for i in range(3)]
    return (r > 55) & (r-g > 42) & (b-g > 14) & (r > b)


def automatic(image, hands):
    """Use only current hand locations and RGB. No step, person or future positions."""
    import cv2
    known = [np.asarray(x)*.35 for x in hands if x is not None]
    ref = np.mean(known, axis=0) if known else np.array(SIZE)/2
    n, _, stats, centers = cv2.connectedComponentsWithStats(pink(image).astype(np.uint8))
    candidates = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 12 <= area <= 720 and max(w, h) <= 44:
            distance = np.linalg.norm(centers[i]-ref)
            if distance < (95 if known else 140):
                candidates.append((distance, i))
    return ref, (centers[min(candidates)[1]] if candidates else ref), bool(known), bool(candidates)


def stencil(seed):
    center = np.asarray(seed, dtype=float)
    return np.array([center]+[center+[dx, dy] for d in (12, 24)
                              for dx in (-d, 0, d) for dy in (-d, 0, d) if dx or dy])


def lk(images, seeds):
    import cv2
    pts = np.float32(seeds).reshape(-1, 1, 2)
    out = [pts[:, 0].copy()]
    last = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY)
    flags = [np.ones(len(pts), bool)]
    for im in images[1:]:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        now, good, _ = cv2.calcOpticalFlowPyrLK(last, g, pts, None, winSize=(21, 21), maxLevel=3)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(g, last, now, None, winSize=(21, 21), maxLevel=3)
        ok = (good[:, 0] > 0) & (reverse[:, 0] > 0) & (np.linalg.norm((back-pts)[:, 0], axis=1) < 2)
        pts = np.where(ok[:, None, None], now, pts)
        out.append(pts[:, 0].copy())
        flags.append(ok)
        last = g
    return np.array(out), np.array(flags)


def transport(xy, vis):
    """Move a center by local rigid context. RANSAC excludes independent motions."""
    import cv2
    cv2.setRNGSeed(0)
    ref = xy[0]
    out = []
    for pts, ok in zip(xy, vis, strict=True):
        valid = np.flatnonzero(ok[1:])+1
        center = pts[0]
        if len(valid) >= 4:
            mat, mask = cv2.estimateAffinePartial2D(ref[valid], pts[valid], method=cv2.RANSAC,
                                                    ransacReprojThreshold=4, maxIters=256)
            if mat is not None and mask.sum() >= 4 and .5 <= np.linalg.norm(mat[0, :2]) <= 2.:
                center = mat @ np.r_[ref[0], 1.]
        out.append(center)
    return np.asarray(out)


def tracker(src, weights, device):
    import torch
    import sys
    sys.path.insert(0, str(src.resolve()))
    from cotracker.predictor import CoTrackerPredictor
    torch.set_num_threads(3)
    if device.startswith("cuda"):
        require(torch.cuda.mem_get_info()[0] >= 4500*2**20, "insufficient available memory")
        torch.cuda.set_per_process_memory_fraction(.17)
    net = CoTrackerPredictor(checkpoint=None, window_len=60, v2=False)
    net.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    net.eval().to(device)

    @torch.inference_mode()
    def infer(images, points):
        out, flags = [], []
        # Bounded memory. Re-seed with the last estimates, never with target labels.
        for i in range(0, len(images)-1, 24):
            video = torch.as_tensor(np.stack(images[i:i+25]), device=device).permute(0, 3, 1, 2).float()[None]
            q = torch.tensor(np.c_[np.zeros(len(points)), points], dtype=torch.float32, device=device)[None]
            xy, valid = net(video, queries=q)
            pts = xy[0].cpu().numpy()
            visible = valid[0].cpu().numpy().reshape(len(pts), -1)
            points = pts[-1]
            out.extend(pts[int(i > 0):])
            flags.extend(visible[int(i > 0):])
        require(len(out) == len(images))
        return np.asarray(out), np.asarray(flags)
    return infer


def execute(infer, ims, start, hands):
    hand, auto, known, found = automatic(ims[0], hands)
    # Independent passes prevent privileged seed hints reaching the automatic run.
    paths, flags = {}, {}
    for route, seed in (("point", start), ("auto", auto)):
        if seed is None:
            continue
        seeds = stencil(seed)
        seeds = np.clip(seeds, 0, np.asarray(SIZE)-1)
        paths[route+"_static"] = np.repeat([seed], len(ims), axis=0)
        for name, func in (("lk", lk), ("co", infer)):
            xy, ok = func(ims, seeds)
            require(np.isfinite(xy).all() and xy.shape[:2] == ok.shape)
            paths[route+"_"+name] = xy[:, 0]
            paths[route+"_"+name+"_rigid"] = transport(xy, ok)
            flags[route+"_"+name] = ok[:, 0].tolist()
    return dict(hand=hand.tolist(), hand_available=known, found=found,
                paths={k: np.round(v.astype(float), 3).tolist() for k, v in paths.items()}, visible=flags)


def run(a):
    import cv2
    cv2.setNumThreads(1)
    seeds = read(a.seeds)
    records = index(a.bank)
    infer = tracker(a.src, a.weights, a.device)
    model = sha256(a.weights.read_bytes()).hexdigest()
    version = sha256(Path(__file__).read_bytes()).hexdigest()
    for mode in a.mode:
        for person in sorted(seeds):
            rec = records[person]
            for j, step in enumerate(STEPS if mode in ("dense", "sparse") else STEPS[:1]):
                seq = times(rec, step, mode)
                dest = a.out/mode/(person+"_"+step+".json")
                pairs = [frame(a.root, person, t, rec) for t in seq]
                digests = [d for _, d in pairs]
                first = seeds[person][j]
                meta = dict(frames=seq, sha=digests, seed=first, model=model, code=version)
                if dest.exists():
                    require(read(dest)["meta"] == meta, "stale cache")
                    continue
                start = time.perf_counter()
                result = execute(infer, [v for v, _ in pairs], first, rec["pictures"][str(seq[0])]["hands"])
                save(dest, dict(meta=meta, **result))
                print(person, step, mode, len(seq), round(time.perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("bank", "root", "seeds", "out", "src", "weights"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--mode", nargs="+", choices=("dense", "sparse", "jump", "bridge"), required=True)
    cli.add_argument("--device", default="cuda:0")
    run(cli.parse_args())
