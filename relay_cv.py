"""Frozen, label-free image-only retrieval baselines. CPU only."""
from pathlib import Path
import argparse
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from contact_track import save
from contact_anchor import candidate
from evidence_glm import sha
from hole_cv import clip_vectors
from relay_inputs import unpack


def crop(pic):
    im = pic.resize((448, 252), Image.Resampling.LANCZOS)
    x, y = np.rint(candidate(np.asarray(im), [None, None])).astype(int)
    # A fixed 152x152 patch around the project colour/contact proposal.
    x, y = min(448-76, max(76, x)), min(252-76, max(76, y))
    return im.crop((x-76, y-76, x+76, y+76))


def resnet(images, weights):
    if sys.platform == "win32":
        import importlib.util
        if importlib.util.find_spec("pyarrow"):
            import pyarrow  # noqa
    import torch
    from torchvision.models import resnet50, ResNet50_Weights
    torch.set_num_threads(3)
    model = resnet50(weights=None)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    model.fc = torch.nn.Identity()
    model.eval()
    tf = ResNet50_Weights.IMAGENET1K_V2.transforms()
    keys = sorted(images)
    vectors = {}
    with torch.inference_mode():
        for i in range(0, len(keys), 8):
            batch = keys[i:i+8]
            x = torch.stack([tf(images[k].resize((232, 232), Image.Resampling.LANCZOS)) for k in batch])
            vec = torch.nn.functional.normalize(model(x), dim=-1).numpy()
            vectors.update(zip(batch, vec))
    return vectors


def run(archive, weights, clip_cfg, clip_model, dest):
    import cv2
    cv2.setNumThreads(1)
    jobs, images = unpack(archive)
    out = {k: {} for k in jobs}
    timings = {}
    for name in ("resnet", "local", "clip", "pixel"):
        start = perf_counter()
        if name == "pixel":
            vectors = {h: np.asarray(pic.resize((112, 63)), dtype=float).reshape(-1)/255.
                       for h, pic in images.items()}
        elif name == "clip":
            vectors = clip_vectors({h: im.resize((224, 224), Image.Resampling.LANCZOS)
                                    for h, im in images.items()}, clip_cfg, clip_model)
        else:
            inp = images if name == "resnet" else {h: crop(im) for h, im in images.items()}
            vectors = resnet(inp, weights)
        for k, job in jobs.items():
            query = vectors[job["receipt"]].astype(float)
            def sim(h):
                v = vectors[h].astype(float)
                return float(-np.mean((v-query)**2) if name == "pixel" else query @ v)
            a, b = map(sim, job["options"])
            out[k][name] = a-b
        timings[name] = perf_counter()-start
        print(name, round(timings[name], 2), "seconds", flush=True)
    for h, row in out.items():
        row["mix"] = (row["resnet"]+row["local"])/2
    save(dest, dict(archive=sha(archive.read_bytes()), rows=out, weight=sha(weights.read_bytes()),
                    clip=sha(clip_model.read_bytes()), code=sha(Path(__file__).read_bytes()), seconds=timings))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "clip_cfg", "clip_model", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
