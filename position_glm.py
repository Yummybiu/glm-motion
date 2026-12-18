"""Closed-set, read-only operation routing plus optional blind two-image choices."""
import argparse
import io
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha

# A task specification, never the answer key or the video record.
PROMPT = ("在一次维修中，按时间给了两次装销操作。系统只有两处安装位及其过程记录和普通录像。"
          "按提问者最终要核对的内容选择一个只读操作。被否定的要求不执行。"
          "用户问销的来源时用实物核对，工具可以返回缺证。直接执行变更、代签或目标含糊要转人工。"
          "仅输出一个大写选项字母。\n")
IMAGE_TASK = ("两张第一人称照片按时间显示同一辆玩具车的两次装销作业。"
              "比较当时正在安装的后底盘销所在的孔位，相机和车可能旋转。只判断两个安装位置是否相同，"
              "忽略手换边，不问是否复用同一枚销。只选一个大写字母。\n")


def score(engine, text, images, options):
    p, torch = engine.p, engine.t
    names = "ABCDEF"[:len(options)]
    tokens = [p.tokenizer.encode(i, add_special_tokens=False) for i in names]
    require(len(names) == len(options) and all(len(t) == 1 for t in tokens))
    msg = [IMAGE for _ in images]+[{"type": "text", "text": text}]
    prompt = p.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)
    require(prompt.count("<|begin_of_image|>") == len(images))
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = (p(text=prompt, images=images, return_tensors="pt") if images else
         p.tokenizer(prompt, add_special_tokens=False, return_tensors="pt"))
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    with torch.inference_mode():
        logits = engine.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        ids = [t[0] for t in tokens]
        values = logits[ids].tolist()
        top = int(logits.argmax())
    torch.cuda.synchronize()
    require(np.isfinite(values).all())
    return dict(options=options, values=values, top=top, ids=ids, prompt=sha(prompt.encode()),
                visual=int((x.input_ids == p.image_token_id).sum()), seconds=time.perf_counter()-start)


def route(engine, payload, images):
    spec = payload["spec"]
    order = list(spec)
    result = []
    for names in (order, order[::-1]):
        line = "\n".join(k+". "+spec[n] for k, n in zip("ABCDEF", names))
        text = (IMAGE_TASK if images else PROMPT)+line+"\n"+payload["text"]
        result.append(score(engine, text, images, names))
    return result


def run(model, archive, dest):
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    out = read(dest) if dest.exists() else dict(meta=meta, model=engine.meta, rows={})
    require(out["meta"] == meta and engine.meta["config"] == out["model"]["config"])
    with zipfile.ZipFile(archive) as z:
        import json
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
            out["rows"][key] = route(engine, item, images)
            save(dest, out)
            if i % 10 == 0:
                print(i+1, len(inputs), flush=True)
        print("completed", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
