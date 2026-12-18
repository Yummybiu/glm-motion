"""Second-pass token protocol audit. Preserve first-token results, including failures."""
import argparse
import io
import json
from pathlib import Path
import re
import time
import zipfile
from PIL import Image
from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha
from position_glm import PROMPT, IMAGE_TASK


def strict(raw, names):
    raw = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    m = re.fullmatch(r"(?:([A-F])|<\|begin_of_box\|>\s*([A-F])\s*<\|end_of_box\|>)", raw)
    if m:
        i = ord(m[1] or m[2])-65
        if i < len(names):
            return names[i]


def generate(engine, payload, images, names):
    p, torch = engine.p, engine.t
    options = payload["spec"]
    line = "\n".join(k+". "+options[n] for k, n in zip("ABCDEF", names))
    text = (IMAGE_TASK if images else PROMPT)+line+"\n"+payload["text"]
    msg = [IMAGE for _ in images]+[{"type": "text", "text": text}]
    prompt = p.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)
    require(prompt.count("<|begin_of_image|>") == len(images))
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = (p(text=prompt, images=images, return_tensors="pt") if images else
         p.tokenizer(prompt, return_tensors="pt", add_special_tokens=False))
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    length = int(x.input_ids.shape[-1])
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=12
                                    )[0, length:].tolist()
    torch.cuda.synchronize()
    raw = p.tokenizer.decode(ids, skip_special_tokens=False)
    return dict(options=names, prompt=sha(prompt.encode()), raw=raw, ids=ids, seconds=time.perf_counter()-start,
                visual=int((x.input_ids == p.image_token_id).sum()), intent=strict(raw, names))


def run(model, archive, dest):
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                parent=sha(Path(__file__).with_name("position_glm.py").read_bytes()),
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    out = read(dest) if dest.exists() else dict(meta=meta, model=engine.meta, rows={})
    require(out["meta"] == meta and engine.meta["config"] == out["model"]["config"])
    with zipfile.ZipFile(archive) as z:
        inputs = json.loads(z.read("inputs.json"))
        for i, (key, item) in enumerate(sorted(inputs.items())):
            if key in out["rows"]:
                continue
            images = []
            for ident in item["images"]:
                raw = z.read(ident+".jpg")
                require(sha(raw) == ident)
                with Image.open(io.BytesIO(raw)) as im:
                    images.append(im.convert("RGB").resize((672, 378), Image.Resampling.LANCZOS))
            order = list(item["spec"])
            out["rows"][key] = [generate(engine, item, images, names) for names in (order, order[::-1])]
            save(dest, out)
            if i % 10 == 0:
                print(i+1, len(inputs), flush=True)
        print("completed", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
