"""Exploratory visual output protocol, reusing exactly the anonymous image pairs."""
import argparse
from pathlib import Path
import io
import json
import time
import zipfile
from PIL import Image
from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha
from position_glm import IMAGE_TASK
from position_named import parsed

PREFIX = '{"position":"'


def generate(engine, images, spec, order):
    p, torch = engine.p, engine.t
    text = (IMAGE_TASK.split("只选一个")[0]+"仅返回一个 JSON，position 字段取以下两个英文值之一。\n"
            +"\n".join(k+" 表示"+spec[k] for k in order))
    content = [IMAGE, IMAGE, {"type": "text", "text": text}]
    prompt = p.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)+PREFIX
    require(prompt.count("<|begin_of_image|>") == len(images) == 2)
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = p(text=prompt, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=12
                                    )[0, x.input_ids.shape[1]:].tolist()
    torch.cuda.synchronize()
    raw = PREFIX+p.tokenizer.decode(ids, skip_special_tokens=False)
    return dict(options=order, prompt=sha(prompt.encode()), raw=raw, ids=ids, seconds=time.perf_counter()-start,
                visual=int((x.input_ids == p.image_token_id).sum()),
                intent=parsed(raw.replace('"position"', '"tool"', 1), order))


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
            out["rows"][key] = [generate(engine, images, item["spec"], names)
                                for names in (order, order[::-1])]
            save(dest, out)
            if i % 10 == 0:
                print(i+1, len(inputs), flush=True)
        print("completed", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
