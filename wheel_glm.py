"""Frozen GLM reading of anonymous single-event views. No access to answer metadata."""
import argparse
import io
import json
from pathlib import Path
import re
import time
import zipfile

from PIL import Image
from evidence_glm import Engine, sha, write

PROMPT = ("这是同一辆拼装玩具车的一次车轮装配操作，三幅图按时间顺序排列。"
          "只看操作者当前手中正在安装或调整的轮组。忽略桌上散件、图纸和已装好的另一端。")
ORDER = ("轮轴安装在宽的横向多孔板一端", "轮轴穿过两根狭长的平行带孔梁一端")
PRIMARY = ("full", "center", "hand", "swap", "joint", "joint_center", "hold", "linear", "repeat", "no_hand_region")
FREE = ("full", "hand")


def question(kind, reverse):
    joint = "每幅上半是全景，下半是该时刻局部。" if kind.startswith("joint") else ""
    if kind == "direct":
        return PROMPT + ("这是后轮还是前轮？只回答后或前。" if reverse else "这是前轮还是后轮？只回答前或后。")
    choices = [ORDER[0]+"就回答宽", ORDER[1]+"就回答梁"]
    return PROMPT + joint + "请判断它所连接的车架结构。" + "，".join(choices[::-1] if reverse else choices) + "。只输出对应的一个汉字。"


def responses(raw, labels):
    s = re.sub(r"(?:<\|observation\|>|<\|user\|>|<\|endoftext\|>)\s*$", "", raw).strip()
    m = re.fullmatch(r"<\|begin_of_box\|>\s*(.*?)\s*<\|end_of_box\|>", s)
    if m:
        s = m[1]
    return s if s in labels else None


def call(engine, images, mode, rev):
    p, torch = engine.p, engine.t
    vocab = ("前", "后") if mode == "direct" else ("宽", "梁")
    ids = [p.tokenizer.encode(c, add_special_tokens=False) for c in vocab]
    if any(len(v) != 1 for v in ids):
        raise ValueError("Labels must be single tokens")
    ids = [v[0] for v in ids]
    text = question(mode, rev)
    msg = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]}]
    template = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = "<|begin_of_box|>"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ctx = p(text=template+prefix, images=images, return_tensors="pt")
    ctx.pop("token_type_ids", None)
    count = int((ctx.input_ids == p.image_token_id).sum())
    if count != 432 or ctx.input_ids[0, -1].item() != 151361:
        raise RuntimeError(f"budget or template changed: {count}")
    x = ctx.to("cuda:0")
    with torch.inference_mode():
        logits = engine.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = logits[ids].tolist()
        top = int(logits.argmax())
    torch.cuda.synchronize()
    result = dict(margin=a-b, label_ids=ids, top=top, top_is_label=top in ids, visual=count, tokens=x.input_ids.shape[1],
                  prompt_sha=sha((template+prefix).encode()), seconds=time.perf_counter()-start,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    if mode in FREE:
        tic = time.perf_counter()
        inputs = p(text=template, images=images, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        n = inputs.input_ids.shape[1]
        with torch.inference_mode():
            y = engine.model.generate(**inputs.to("cuda:0"), do_sample=False, num_beams=1,
                                      max_new_tokens=7, use_cache=True)
        out = y[0, n:].tolist()
        raw = p.tokenizer.decode(out, skip_special_tokens=False)
        result.update(raw=raw, out=out, answer=responses(raw, vocab), free_seconds=time.perf_counter()-tic)
    return result


def run(model, archive, output):
    output.mkdir(parents=True, exist_ok=True)
    engine = Engine(model)
    meta = dict(engine.meta, runner=sha(Path(__file__).read_bytes()), archive=sha(archive.read_bytes()))
    dest = output/"engine.json"
    if dest.exists():
        old = json.loads(dest.read_bytes())
        if any(old[k] != meta[k] for k in meta if k not in ("load_s", "free_mib")):
            raise ValueError("Different run")
    else:
        write(dest, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        if len(plan) not in (38, 60) or not all(re.fullmatch("[a-f0-9]{16}", k) for k in plan):
            raise ValueError("Invalid plan")
        for tag, groups in sorted(plan.items()):
            path = output/(tag+".json")
            row = json.loads(path.read_bytes()) if path.exists() else dict(views=groups, results={})
            if row["views"] != groups or set(groups) != set(PRIMARY):
                raise ValueError("Unexpected views")
            for mode in (*PRIMARY, "direct"):
                if mode in row["results"]:
                    continue
                images = []
                for digest in groups["full" if mode == "direct" else mode]:
                    raw = z.read(digest+".png")
                    if sha(raw) != digest:
                        raise ValueError("Image checksum")
                    images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
                if len(images) != 3:
                    raise ValueError("Expected three pictures")
                row["results"][mode] = [call(engine, images, mode, rev) for rev in (False, True)]
                write(path, row)
            row["complete"] = True
            write(path, row)
            print(tag, len(row["results"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "archive", "output"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    run(a.model, a.archive, a.output)
