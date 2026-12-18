"""Cross frame schedule with a restart at the same physical instant on all recordings."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from contact_span import inputs, version
from contact_track import frame, read, require, save, stencil, times, transport, SIZE


def segments(seq, split):
    require(len(seq) > 1 and all(a < b for a, b in zip(seq, seq[1:])))
    if split is None:
        return [(0, len(seq))]
    pos = seq.index(split)
    require(0 < pos < len(seq)-1)
    return [(0, pos+1), (pos, len(seq))]


def paths(infer, images, seq, seed, split):
    require(len(seq) == len(images))
    xy, vis = [], []
    points = np.clip(stencil(seed), 0, np.asarray(SIZE)-1)
    for lo, hi in segments(seq, split):
        pts, flags = infer(images[lo:hi], points)
        require(pts.shape == (hi-lo, 17, 2) and flags.shape == (hi-lo, 17))
        points = pts[-1]
        xy.extend(pts[int(lo > 0):])
        vis.extend(flags[int(lo > 0):])
    xy = np.asarray(xy)
    require(len(xy) == len(seq) and np.isfinite(xy).all())
    rigid = transport(xy, np.asarray(vis))
    return dict(center=np.round(xy[:, 0].astype(float), 3).tolist(),
                rigid=np.round(rigid.astype(float), 3).tolist())


def engine(src, weights, device):
    import sys
    import torch
    sys.path.insert(0, str(src.resolve()))
    from cotracker.predictor import CoTrackerPredictor
    torch.set_num_threads(3)
    if device.startswith("cuda"):
        require(torch.cuda.mem_get_info()[0] >= 5500*2**20)
        torch.cuda.set_per_process_memory_fraction(.22)
    model = CoTrackerPredictor(checkpoint=None, window_len=60, v2=False)
    model.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device)

    @torch.inference_mode()
    def infer(images, points):
        video = torch.as_tensor(np.stack(images), device=device).permute(0, 3, 1, 2).float()[None]
        q = torch.tensor(np.c_[np.zeros(len(points)), points], dtype=torch.float32, device=device)[None]
        out, vis = model(video, queries=q)
        return out[0].cpu().numpy(), vis[0].cpu().numpy().reshape(len(images), -1)
    return infer


def code():
    return version()+[sha256(Path(__file__).read_bytes()).hexdigest()]


def run(bank, root, folder, src, weights, device):
    import cv2
    cv2.setNumThreads(1)
    infer = engine(src, weights, device)
    model = sha256(weights.read_bytes()).hexdigest()
    for k, rec, seq, pts in inputs(bank, folder):
        data = {t: frame(root, k, t, rec) for t in seq}
        meta = dict(frames=seq, sha=[data[t][1] for t in seq], code=code(), model=model, seed=pts["point"])
        dest = folder/"split"/(k+".json")
        if dest.exists():
            require(read(dest)["meta"] == meta)
            continue
        output = {}
        for key, order in (("sparse", times(rec, "15", "jump")), ("dense_start", seq)):
            for suffix, cut in (("whole", None), ("restart", seq[24])):
                output[key+"_"+suffix] = paths(infer, [data[t][0] for t in order], order, pts["point"], cut)
        save(dest, dict(meta=meta, paths=output))
        print(k, len(seq), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank", "root", "folder", "src", "weights"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--device", default="cuda:0")
    run(**vars(cli.parse_args()))
