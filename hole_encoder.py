"""Post-hoc readout check with the GLM vision tower, reusing the exact ordered 14 images."""
import argparse
from io import BytesIO
from pathlib import Path
import json
import zipfile
from time import perf_counter

from PIL import Image
from evidence_glm import Engine, sha, write
from hole_glm import check
from hole_library import reader


class Probe:
    """Capture the actual processed vision tensors at the model boundary."""
    def __init__(self, engine):
        self.p, self.t = engine.p, engine.t
        self.engine = engine
        self.ids = engine.ids
        self.model = self
        self.record = None

    def __call__(self, **kwargs):
        torch = self.t
        pixel, grid = kwargs["pixel_values"], kwargs["image_grid_thw"]
        check(grid.tolist() == [[1, 16, 16]]*14)
        features = self.engine.model.get_image_features(pixel, grid, return_dict=True)
        post = torch.stack(tuple(features.pooler_output)).float()
        pre = features.last_hidden_state.reshape(14, 64, -1).float()
        check(post.shape == pre.shape and tuple(post.shape[:2]) == (14, 64))
        self.record = dict(grid=grid[0].tolist(), shape=list(post.shape), scores={})
        for name, x in (("pre", pre), ("post", post)):
            vec = torch.nn.functional.normalize(x.mean(1), dim=-1)
            both = torch.nn.functional.normalize(vec.reshape(7, -1), dim=-1)
            ref = both[:6]@both[6]
            self.record["scores"][name] = ref.tolist()
        # Stop here. Do not run the decoder or create artificial answer scores.
        raise Captured()


class Captured(Exception):
    pass


def launch(model, archive, schedule, dest):
    engine = Engine(model)
    probe = Probe(engine)
    meta = dict(code=sha(Path(__file__).read_bytes()), engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()),
                reader=sha(Path(__file__).with_name("hole_library.py").read_bytes()),
                archive=sha(archive.read_bytes()), plan=sha(schedule.read_bytes()), config=engine.meta["config"],
                template=engine.meta["template"])
    out = (json.loads(dest.read_bytes()) if dest.exists() else dict(meta=meta, model=engine.meta, rows={}))
    check(meta == out["meta"])
    jobs = json.loads(schedule.read_bytes())
    keys = sorted({t for q, a, b in jobs.values() for t in [q]+a+b})
    pack = {}
    with zipfile.ZipFile(archive) as z:
        for key in keys:
            images = []
            for suffix in (".png", "-local.png"):
                raw = z.read(key+suffix)
                check(suffix != ".png" or sha(raw) == key)
                with Image.open(BytesIO(raw)) as im:
                    images.append(im.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS))
            pack[key] = images
    for i, (k, args) in enumerate(sorted(jobs.items())):
        if k not in out["rows"]:
            views = []
            for reverse in (False, True):
                probe.record = None
                start = perf_counter()
                try:
                    reader(probe, pack, *args, reverse)
                except Captured:
                    check(probe.record is not None)
                    views.append(dict(**probe.record, reverse=reverse, seconds=perf_counter()-start))
            check(len(views) == 2)
            out["rows"][k] = views
            write(dest, out)
        print(i+1, len(jobs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "archive", "schedule", "dest"):
        cli.add_argument(field, type=Path)
    launch(**vars(cli.parse_args()))
