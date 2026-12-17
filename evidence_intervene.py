"""Replace only the returned images, preserving the real tool history and previews."""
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


def replace(engine, archive, previous, original, dest):
    dest.mkdir(parents=True, exist_ok=True)
    ctx = json.loads((original/"meta.json").read_bytes())
    if any(ctx[k] != engine.meta[k] for k in ("model", "template", "config")):
        raise ValueError("Model changed")
    if ctx["archive"] != sha(archive.read_bytes()):
        raise ValueError("Images changed")
    with zipfile.ZipFile(archive) as z:
        for tag, files in sorted(json.loads(z.read("manifest.json")).items()):
            if not re.fullmatch("[a-f0-9]{12}", tag):
                raise ValueError("Unexpected name")
            name = tag+".json"
            source = (original/name).read_bytes()
            parent = json.loads(source)
            action_data = (previous/name).read_bytes()
            if not parent.get("complete") or parent["parent"] != sha(action_data):
                raise ValueError("Stale output")
            if (dest/name).exists():
                if json.loads((dest/name).read_bytes())["source"] != sha(source):
                    raise ValueError("Parent changed")
                continue
            raw = json.loads(action_data)["runs"]["choose"]["raw"]
            pair, prefix = compatible(raw), raw.partition("<tool_call>")[0].strip()
            low = []
            for i in range(1, 7):
                key = f"{tag}-{i}.jpg"
                buf = z.read(key)
                if sha(buf) != files[key]:
                    raise ValueError("Different preview")
                low.append(Image.open(io.BytesIO(buf)).convert("RGB").resize(SMALL, Image.Resampling.LANCZOS))
            pics = low + [Image.new("RGB", SHAPE, (127,)*3) for _ in range(2)]
            records = []
            for rev, ref in zip((False, True), parent["runs"]["native"]):
                row = generate(engine, prompt("native", pair, prefix, rev), pics, True)
                if any(row[k] != ref[k] for k in ("prompt_sha", "visual", "tokens")):
                    raise ValueError("Prompt mismatch")
                row["decoded"] = decode(row["raw"])
                records.append(row)
            write(dest/name, dict(source=sha(source), records=records))
            print(tag, [r["decoded"] for r in records], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "archive", "previous", "original", "dest"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    replace(Engine(args.model), args.archive, args.previous, args.original, args.dest)
