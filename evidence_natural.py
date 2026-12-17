"""Two same-dialogue checks: a fixed schedule or a cyclic donor. No labels."""
import argparse
import io
import json
from pathlib import Path
import re
import zipfile

from PIL import Image

from evidence_glm import Engine, SHAPE, SMALL, sha, write
from evidence_replay import compatible, generate
from evidence_chinese import decode, prompt


def prefix(pair):
    return "我将调用 inspect_pair 函数，参数 before 为 %d，after 为 %d。" % tuple(pair)


def run(engine, archive, previous, original, dest):
    dest.mkdir(parents=True, exist_ok=True)
    ctx = json.loads((original/"meta.json").read_bytes())
    if any(ctx[k] != engine.meta[k] for k in ("model", "template", "config")):
        raise ValueError("Model changed")
    if ctx["archive"] != sha(archive.read_bytes()):
        raise ValueError("Images changed")
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        tags = sorted(manifest)
        if not all(re.fullmatch("[a-f0-9]{12}", t) for t in tags) or len(tags) < 2:
            raise ValueError("Unexpected manifest")

        def image(clip, i, shape):
            key = f"{clip}-{i}.jpg"
            buf = z.read(key)
            if sha(buf) != manifest[clip][key]:
                raise ValueError("Wrong frame")
            return Image.open(io.BytesIO(buf)).convert("RGB").resize(shape, Image.Resampling.LANCZOS)

        for tag, donor in zip(tags, tags[1:] + tags[:1]):
            name = tag+".json"
            source = (original/name).read_bytes()
            parent = json.loads(source)
            action = (previous/name).read_bytes()
            if not parent.get("complete") or parent["parent"] != sha(action):
                raise ValueError("Stale output")
            if (dest/name).exists():
                if json.loads((dest/name).read_bytes())["source"] != sha(source):
                    raise ValueError("Changed inputs")
                continue
            raw = json.loads(action)["runs"]["choose"]["raw"]
            pair = compatible(raw)
            if raw.partition("<tool_call>")[0].strip() != prefix(pair):
                raise ValueError("Explanation has unexpected information")
            out = dict(source=sha(source), donor=donor)
            low = [image(tag, j, SMALL) for j in range(1, 7)]
            for condition, title, picked in (("substitute", donor, pair), ("delayed", tag, (2, 6))):
                pics = low + [image(title, i, SHAPE) for i in picked]
                calls = []
                for rev, ref in zip((False, True), parent["runs"]["native"]):
                    msg = prompt("native", picked, prefix(picked), rev)
                    row = generate(engine, msg, pics, True)
                    if any(row[k] != ref[k] for k in ("visual", "tokens")):
                        raise ValueError("Wrong budget")
                    if (condition == "substitute" or picked == pair) and row["prompt_sha"] != ref["prompt_sha"]:
                        raise ValueError("Prompt changed")
                    row["decoded"] = decode(row["raw"])
                    calls.append(row)
                out[condition] = calls
            write(dest/name, out)
            print(tag, [[r["decoded"] for r in out[k]] for k in ("substitute", "delayed")], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "archive", "previous", "original", "dest"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    run(Engine(args.model), args.archive, args.previous, args.original, args.dest)
