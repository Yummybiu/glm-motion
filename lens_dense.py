"""Post-hoc check against a pooling artifact. No spatial fitting or labelled reference bank."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from contact_track import read, require, save
from evidence_glm import Engine, sha
from lens_bridge import render, task
from lens_probe import masks, STAGES, Taps
from relay_glm import PREFIX
from relay_inputs import unpack


def symmetric(matrix):
    """Each row and column gets one vote regardless of grid size. Array or tensor input."""
    if isinstance(matrix, np.ndarray):
        return (matrix.max(0).mean()+matrix.max(1).mean())*.5
    return (matrix.amax(0).mean()+matrix.amax(1).mean())*.5


def prepare(archive, geometry, output):
    _, pics = unpack(archive)
    geo = read(geometry)
    require(geo["archive"] == sha(archive.read_bytes()))
    save(output, dict(archive=geo["archive"], xy={h: geo["points"][h]["point"] for h in pics}))


def compute(model, archive, regions, output):
    jobs, pics = unpack(archive)
    data = read(regions)
    require(set(data) == {"archive", "xy"} and set(data["xy"]) == set(pics))
    require(data["archive"] == sha(archive.read_bytes()))
    e = Engine(model)
    torch = e.t
    torch.backends.cuda.matmul.allow_tf32 = False
    raw = render(e.p, *task())+PREFIX
    result = dict(meta=dict(archive=data["archive"], regions=sha(regions.read_bytes()), model=e.meta,
                            code=sha(Path(__file__).read_bytes()), prompt=sha(raw.encode())), rows={})
    start = perf_counter()
    with torch.inference_mode():
        taps = Taps(e)
        for i, (k, job) in enumerate(sorted(jobs.items())):
            ids = job["options"]+[job["receipt"]]
            x = e.p(text=raw, images=[pics[h] for h in ids], return_tensors="pt").to("cuda:0")
            grid = x.image_grid_thw.tolist()
            require(grid == [[1, 14, 24], [1, 14, 24], [1, 22, 40]])
            taps.h, taps.donor = {}, None
            out = e.model.model.get_image_features(x.pixel_values, x.image_grid_thw, return_dict=True)
            require(torch.equal(taps.h["pre"], out.last_hidden_state))
            require(torch.equal(taps.h["post"], torch.cat(out.pooler_output)))
            contact = [masks(h//2, w//2, data["xy"][key])[-1] for key, (_, h, w) in zip(ids, grid)]
            available = all(x.any() for x in contact)
            scores = {}
            for name in STAGES:
                m = 4 if name in STAGES[:3] else 1
                z = taps.h[name].float()
                split = [h*w*m//4 for _, h, w in grid]
                avg = torch.stack([part.mean(0) for part in z.split(split)])
                a, b, q = torch.nn.functional.normalize(avg).unbind()
                pooled = q @ (a-b)
                a, b, q = torch.nn.functional.normalize(z).split(split)
                ca, cb = q @ a.T, q @ b.T
                scores[name] = dict(mean=float(pooled), dense=float(symmetric(ca)-symmetric(cb)), local=None)
                if available:
                    u, v, w = [torch.as_tensor(np.flatnonzero(np.repeat(sel, m)), device="cuda:0")
                               for sel in contact]
                    local = symmetric(ca[w][:, u])-symmetric(cb[w][:, v])
                    scores[name]["local"] = float(local)
            result["rows"][k] = scores
            if i % 12 == 0 or i+1 == len(jobs):
                save(output, result)
                print("dense", i+1, len(jobs), round(perf_counter()-start, 2), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for cmd, params in [("prepare", ["archive", "geometry", "output"]),
                        ("run", ["model", "archive", "regions", "output"])]:
        child = sub.add_parser(cmd)
        for name in params:
            child.add_argument(name, type=Path)
    args = vars(cli.parse_args())
    func = prepare if args.pop("command") == "prepare" else compute
    func(**args)
