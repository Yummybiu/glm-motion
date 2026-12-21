"""Offline frozen GLM reader. No access to keys, timestamps or partner photos."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter
import zipfile

from PIL import Image
from evidence_glm import Engine, IMAGE, sha, text, write

BOX = "<|begin_of_box|>"
TASK = ("玩具车后车架上有两枚相邻的横向销，分别固定底座前侧和后侧。"
        "判断当前这一次手正在装的粉色螺母属于哪个销位。前位更靠车头，后位更靠后梁自由端。"
        "识别正在操作的那一枚，留意车身可能旋转。坐标按560×315图左上角为原点，右下为正。")
TRACK = ("手部轨迹图为两次操作之间的17个采样点，按从另一端到当前端排列，"
         "左手橙色、右手青色，越亮越靠近当前端，缺失断开，视角可能移动。"
         "下面每个位置是两手拇食指中点，-表示未观测。")
RULE = ("将黄圈点减去青点，再投影到蓝点指向青点的方向，用孔距计得到d。"
        "底座上d<1.5对应前位，d>1.5对应后位。后梁上相反。")


def check(x):
    if not x:
        raise ValueError("input mismatch")


def xy(x):
    return "-" if x is None else f"({x[0]},{x[1]})"


def describe(job, flip):
    parts = [text(TASK)]
    base = "path" not in job or "point" in job
    if base:
        parts.append(IMAGE)
    if "point" in job:
        parts.append(text("黄圈标出估计的操作中心"+xy(job["point"])+"。"))
    if "axis" in job:
        a = job["axis"]
        if a is None:
            parts.append(text("没有可用的车架参照。"))
        else:
            kind = "底座" if a["side"] == "base" else "后梁"
            parts.append(text(f"{kind}的两个非目标参照孔为蓝点{xy(a['a'])}、青点{xy(a['b'])}，相距"
                              f"{a['pitch']}个孔距。"+RULE))
    if "path" in job:
        parts += [IMAGE, text(TRACK+" ".join(xy(a)+"/"+xy(b) for a, b in job["path"]))]
    if "distance" in job:
        d = job["distance"]
        parts.append(text("几何计算缺证。" if d is None else
                          f"已计算朝前为正的有符号距离为{d:.4f}个孔距，正值选前位，负值选后位。"))
    options = "A=后位，B=前位" if flip else "A=前位，B=后位"
    return parts+[text("仅输出一个选项字母。"+options+"。")]


def score(engine, job, images, flip):
    torch, p = engine.t, engine.p
    msg = [{"role": "user", "content": describe(job, flip)}]
    raw = p.apply_chat_template(msg, tokenize=False, enable_thinking=False, add_generation_prompt=True)+BOX
    check(raw.count("<|begin_of_image|>") == len(images) and "<think></think>" in raw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    x = p(text=raw, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    check(int(x.input_ids[0, -1]) == p.tokenizer.convert_tokens_to_ids(BOX))
    visual = int((x.input_ids == p.image_token_id).sum())
    x = x.to("cuda:0")
    with torch.inference_mode():
        y = engine.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = y[engine.ids].tolist()
        top = int(y.argmax())
    torch.cuda.synchronize()
    check(math.isfinite(a-b))
    return dict(ab=a-b, flip=flip, top=top, top_ab=top in engine.ids, prompt=sha(raw.encode()),
                tokens=x.input_ids.shape[1], visual=visual, seconds=perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def run(model, archive, root):
    root.mkdir(parents=True, exist_ok=True)
    meta = dict(script=sha(Path(__file__).read_bytes()), engine=sha(Path(__file__).with_name(
        "evidence_glm.py").read_bytes()), archive=sha(archive.read_bytes()))
    engine = Engine(model)
    meta.update(config=engine.meta["config"], template=engine.meta["template"])
    with zipfile.ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
        for i, (h, pack) in enumerate(sorted(jobs.items())):
            check(h == sha(json.dumps(pack, sort_keys=True).encode()))
            dest = root/(h+".json")
            if dest.exists():
                old = json.loads(dest.read_bytes())
                check(old["meta"] == meta and set(old["out"]) == set(pack))
                continue
            out = {}
            for name, job in sorted(pack.items()):
                images = []
                for k in job["images"]:
                    data = z.read(k+".png")
                    check(sha(data) == k)
                    images.append(Image.open(BytesIO(data)).convert("RGB"))
                out[name] = [score(engine, job, images, v) for v in (False, True)]
            write(dest, dict(id=h, out=out, meta=meta, model=engine.meta))
            print("done", i+1, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "root"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.model, a.archive, a.root)
