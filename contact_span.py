"""Transfer the first pin to the second action with a dense first 2.4 s and a sparse gap."""
import argparse
from pathlib import Path

from contact_track import execute, frame, index, read, require, save, times, tracker
from evidence_glm import sha


def moments(rec):
    seq = sorted(set(times(rec, "15", "dense")) | set(times(rec, "15", "jump")))
    require(seq[-1] == rec["spans"]["18"]["end"]-4)
    return seq


def inputs(bank, folder):
    # Tracking never reads endpoint annotations.
    seeds = {}
    for name in ("dev", "more"):
        part = read(folder/("seeds_"+name+".json"))
        require(not seeds.keys() & part.keys())
        seeds.update(part)
    others = {m: read(folder/("seeds_"+m+".json")) for m in ("glm", "ring", "fingers")}
    for k, rec in index(bank).items():
        pts = {"point": seeds[k][0], **{m: r[k][0] for m, r in others.items()}}
        yield k, rec, moments(rec), pts


def version():
    return [sha(Path(__file__).with_name(s+".py").read_bytes()) for s in ("contact_span", "contact_track")]


def run(bank, root, folder, src, weights, device):
    import cv2
    cv2.setNumThreads(1)
    infer = tracker(src, weights, device)
    model = sha(weights.read_bytes())
    for k, rec, seq, pts in inputs(bank, folder):
        data = [frame(root, k, t, rec) for t in seq]
        images = [im for im, _ in data]
        meta = dict(frames=seq, sha=[h for _, h in data], model=model, code=version(), seeds=pts)
        dest = folder/"span"/(k+".json")
        if dest.exists():
            require(read(dest)["meta"] == meta)
            continue
        paths, cache = {}, {}
        for label, seed in pts.items():
            require(seed is not None)
            key = tuple(seed)
            if key not in cache:
                hands = rec["pictures"][str(seq[0])]["hands"]
                cache[key] = execute(infer, images, seed, hands)["paths"]
            for name, line in cache[key].items():
                if name.startswith("point_"):
                    paths[label+name[5:]] = line
                elif name not in paths:
                    paths[name] = line
                else:
                    require(paths[name] == line)
        save(dest, dict(meta=meta, paths=paths))
        print(k, len(seq), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "root", "folder", "src", "weights"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--device", default="cuda:0")
    run(**vars(cli.parse_args()))
