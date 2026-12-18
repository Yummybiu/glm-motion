"""Replay every one-slot cache choice. Prefix tracking is isolated from suffix images."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from contact_track import frame, index, read, require, save, stencil, tracker, transport, SIZE

DECISIONS = (0, 4, 8, 12, 16)
SOURCES = ("point", "auto")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def versions():
    return [digest(Path(__file__).with_name(n+".py")) for n in ("retain_tracks", "contact_track")]


def locate(infer, frames, seed):
    if len(frames) == 1:
        return list(seed)
    pts = np.clip(stencil(seed), 0, np.asarray(SIZE)-1)
    tracks, ok = infer(frames, pts)
    xy = transport(tracks, ok)[-1]
    require(np.isfinite(xy).all())
    return np.round(xy, 4).tolist()


def prefixes(infer, frames, seed):
    return {str(d): locate(infer, frames[:d+1], seed) for d in DECISIONS}


def run(bank, root, starts, dest, src, weights, device):
    import cv2
    cv2.setNumThreads(1)
    net = tracker(src, weights, device)
    records = index(bank)
    h = digest(weights)
    for key, options in sorted(read(starts).items()):
        k, step = key.split("_")
        rec = records[k]
        t = rec["spans"][step]["end"]-4
        ends = {"short": t+24}
        if step == "15":
            ends["switch"] = rec["spans"]["18"]["end"]-4
        seq = list(range(t, t+25))+([ends["switch"]] if step == "15" else [])
        data = [frame(root, k, n, rec) for n in seq]
        images = [v[0] for v in data]
        meta = dict(sha=[v[1] for v in data], frames=seq, code=versions(), model=h, starts=options)
        path = dest/(key+".json")
        if path.is_file():
            require(read(path)["meta"] == meta)
            continue
        result = {}
        for source in SOURCES:
            seed = options[source]
            if seed is None:
                continue
            xy = prefixes(net, images[:17], seed)
            # No suffix output or target position is used to make the one-slot decision.
            predictions = {name: {str(d): locate(net, [images[d], images[seq.index(end)]], xy[str(d)])
                                    for d in DECISIONS} for name, end in ends.items()}
            result[source] = dict(xy=xy, ends=predictions, dense=locate(net, images[:25], seed))
        save(path, dict(meta=meta, result=result))
        print(key, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "root", "starts", "dest", "src", "weights"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--device", default="cuda:0")
    run(**vars(cli.parse_args()))
