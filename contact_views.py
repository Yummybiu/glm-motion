"""Make anonymous point-centered requests for a frozen verifier. Keep references out of the ZIP."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from contact_track import STEPS, frame, index, read, require, save

OFFSETS = (-4, 4, 12, 20)
ROUTES = ("point", "auto")


def crop(im, center):
    x, y = (int(round(v)) for v in center)
    box = (x-56, y-56, x+56, y+56)
    return Image.fromarray(im).crop(box).resize((224, 224), Image.Resampling.LANCZOS)


def labels(folder):
    seeds, targets = {}, {}
    for part in ("dev", "more"):
        s, t = read(folder/f"seeds_{part}.json"), read(folder/f"targets_{part}.json")
        require(s.keys() == t.keys() and not set(seeds).intersection(s))
        seeds.update(s)
        targets.update(t)
    return seeds, targets


def pack(bank, root, folder, visibility, dest):
    records = index(bank)
    seeds, targets = labels(folder)
    marked = read(visibility)
    require(records.keys() == seeds.keys() == marked.keys())
    paths, images = {}, set()
    with zipfile.ZipFile(dest, "x") as z:
        def emit(key, t, point):
            im, _ = frame(root, k, t, rec)
            region = crop(im, point)
            buf = io.BytesIO()
            region.save(buf, format="PNG")
            data = buf.getvalue()
            h = sha256(data).hexdigest()
            require(key not in paths)
            paths[key] = dict(center=point, digest=h, frame=t)
            if h not in images:
                z.writestr(h+".png", data)
                images.add(h)
        for k, rec in records.items():
            for j, step in enumerate(STEPS):
                row = read(folder/"sparse"/f"{k}_{step}.json")
                b = rec["spans"][step]["end"]
                require(row["meta"]["seed"] == seeds[k][j])
                for d in OFFSETS:
                    t = b+d
                    i = row["meta"]["frames"].index(t)
                    for route in ROUTES:
                        if route == "point" and seeds[k][j] is None:
                            continue
                        xy = row["paths"][route+"_co_rigid"][i]
                        emit(f"{k}_{step}_{route}_{d}", t, xy)
                goal = targets[k]["end"][j]
                if goal is not None:
                    emit(f"{k}_{step}_ref", b+max(marked[k][j]), goal)
            if targets[k]["old"] is not None:
                t = rec["spans"]["18"]["end"]-4
                emit(k+"_old", t, targets[k]["old"])
                emit(k+"_new", t, seeds[k][1])
    save(dest.with_suffix(".json"), dict(archive=sha256(dest.read_bytes()).hexdigest(), entries=paths))
    print("references", len(paths), "distinct anonymous crops", len(images))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank", "root", "folder", "visibility", "dest"):
        cli.add_argument(arg, type=Path)
    pack(**vars(cli.parse_args()))
