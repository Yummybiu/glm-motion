"""Independent 25-frame replays for every candidate. Only used for retrospective scoring."""
import argparse
from pathlib import Path

import numpy as np
from contact_track import frame, index, read, require, save, SIZE, stencil, times, tracker, transport
from retain_tracks import digest, versions


def export(roles, dest):
    save(dest, {k: [c["xy"] for c in v["choices"]] for k, v in read(roles).items()})


def run(bank, root, candidates, dest, src, weights, device):
    import cv2
    cv2.setNumThreads(1)
    net = tracker(src, weights, device)
    records, model = index(bank), digest(weights)
    for key, points in sorted(read(candidates).items()):
        k, step = key.split("_")
        rec = records[k]
        seq = times(rec, step, "dense")
        data = [frame(root, k, n, rec) for n in seq]
        path = dest/(key+".json")
        meta = dict(sha=[v[1] for v in data], code=versions()+[digest(Path(__file__))],
                    model=model, starts=points, frames=seq)
        if path.is_file():
            require(read(path)["meta"] == meta)
            continue
        routes = []
        for xy in points:
            seeds = np.clip(stencil(xy), 0, np.asarray(SIZE)-1)
            positions, flags = net([v[0] for v in data], seeds)
            traj = transport(positions, flags)
            require(np.isfinite(traj).all())
            routes.append(np.round(traj, 4).tolist())
        save(path, dict(meta=meta, routes=routes))
        print(key, len(routes), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "root", "candidates", "dest", "src", "weights"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--device", default="cuda:0")
    run(**vars(cli.parse_args()))
