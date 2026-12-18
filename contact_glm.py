"""Evaluate native tool calls separately from short, unconstrained visual answers."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import time
import zipfile

from PIL import Image
from evidence_glm import Engine, IMAGE, text, sha, write
from contact_requests import PAIRS, TOOL, INSTRUCTION, parse


QUESTIONS = {
    "contact": "手指是否正在接触并操作画面中心附近的目标紧固件？手仅靠近或碰其他位置不算。",
    "exposed": "画面中心附近目标紧固件的连接处是否清楚可辨，且没有被手指或其他物体遮挡？手挡住连接处或看不清算否。",
}
INTRO = "这是一张拼装玩具车的局部图。目标是中心附近的粉红色紧固件，可能已偏离或被挡住。"
ENDING = "只回答一个汉字。可以确认答是，不符合答否，无法判断答疑。"


def visual_word(raw):
    clean = re.sub(r"<\|(?:begin_of_box|end_of_box|user|endoftext|observation)\|>", "", raw)
    matched = re.fullmatch(r"\s*([是否疑])[。.]?\s*", clean)
    return matched[1] if matched else None


def one(engine, message, image=None):
    p, torch = engine.p, engine.t
    tools = TOOL if image is None else None
    prompt = p.apply_chat_template(message, tools=tools, tokenize=False, enable_thinking=False,
                                   add_generation_prompt=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = (p.tokenizer(prompt, return_tensors="pt", add_special_tokens=False) if image is None
         else p(text=prompt, images=[image], return_tensors="pt"))
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    size = x.input_ids.shape[-1]
    n = int((x.input_ids == p.image_token_id).sum())
    if (image is None) != (n == 0):
        raise ValueError("Image count mismatch")
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                    max_new_tokens=48 if image is None else 8)[0, size:].tolist()
        raw = p.tokenizer.decode(ids, skip_special_tokens=False)
    torch.cuda.synchronize()
    return dict(raw=raw, parsed=parse(raw) if image is None else visual_word(raw), prompt=sha(prompt.encode()),
                out=len(ids), tokens=size, visual=n, seconds=time.perf_counter()-start)


def inputs():
    return sorted({sha(s.encode()): s for pair in PAIRS for s, _ in pair}.items())


def run(model, archive, dest):
    engine = Engine(model)
    dest.mkdir(exist_ok=True, parents=True)
    meta = dict(engine.meta, archive=sha(archive.read_bytes()),
                code=sha(Path(__file__).read_bytes()), requests=sha(Path(__file__).with_name("contact_requests.py").read_bytes()),
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    header = dest/"engine.json"
    if header.is_file():
        prev = json.loads(header.read_bytes())
        if not all(prev[k] == v for k, v in meta.items() if k not in ("load_s", "free_mib")):
            raise ValueError("Inputs changed")
    else:
        write(header, meta)
    for h, request in inputs():
        path = dest/("tool_"+h+".json")
        if not path.is_file():
            msg = [{"role": "user", "content": INSTRUCTION+request}]
            write(path, one(engine, msg))
    print("tool calls finished", len(inputs()), flush=True)
    with zipfile.ZipFile(archive) as z:
        for i, name in enumerate(sorted(z.namelist()), 1):
            path = dest/("crop_"+name[:-4]+".json")
            if path.is_file():
                continue
            data = z.read(name)
            if sha(data)+".png" != name:
                raise ValueError("Image hash mismatch")
            image = Image.open(io.BytesIO(data)).convert("RGB")
            results = {}
            for role, question in QUESTIONS.items():
                msg = [{"role": "user", "content": [text(INTRO), IMAGE, text(question+ENDING)]}]
                results[role] = one(engine, msg, image)
            write(path, results)
            if i == 1 or i % 40 == 0:
                print("complete images", i, flush=True)
    with zipfile.ZipFile(dest.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.glob("*.json")):
            z.write(f, f.name)
    print("finished", i, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "archive", "dest"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
