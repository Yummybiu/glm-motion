"""Blind GLM reruns on anonymized ordered triples. Reuse the original prompt tokens."""
import argparse
import io
import json
from pathlib import Path
import re
import zipfile
from PIL import Image
from evidence_glm import Engine, sha, write
from wheel_glm import call
from wheel_matched import scope
from wheel_stress import require


def infer(model, archive, dest):
    dest.mkdir(exist_ok=True, parents=True)
    engine = Engine(model)
    meta = dict(engine.meta, archive=sha(archive.read_bytes()), reader=sha(Path(__file__).read_bytes()),
                structure=sha(Path(call.__code__.co_filename).read_bytes()),
                action=sha(Path(scope.__code__.co_filename).read_bytes()))
    path = dest/"engine.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        require(all(old[k] == v for k, v in meta.items() if k not in ("load_s", "free_mib")))
    else:
        write(path, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        for i, (uid, spec) in enumerate(sorted(plan.items()), 1):
            names = spec["images"]
            require(len(names) == 3 and uid == sha("".join(names).encode())[:16])
            path = dest/(uid+".json")
            if path.exists():
                require(json.loads(path.read_bytes())["images"] == names)
                continue
            imgs = []
            for h in names:
                require(re.fullmatch("[a-f0-9]{64}", h))
                raw = z.read(h+".png")
                require(sha(raw) == h)
                imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            mode = "hand" if spec["generate"] else "binary"
            binary = [call(engine, imgs, mode, rev) for rev in (False, True)]
            gate = [scope(engine, imgs, rev) for rev in (False, True)]
            write(path, dict(images=names, binary=binary, scope=gate))
            if i % 10 == 0 or i == len(plan):
                print(i, len(plan), flush=True)
    with zipfile.ZipFile(dest.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(dest.glob("*.json")):
            z.write(path, path.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for var in ("model", "archive", "dest"):
        cli.add_argument(var, type=Path)
    a = cli.parse_args()
    infer(a.model, a.archive, a.dest)
