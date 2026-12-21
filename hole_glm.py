"""Frozen GLM. The preview tool never sees audit schedules, label keys or file names."""
import argparse
from io import BytesIO
from pathlib import Path
import json
import math
from time import perf_counter
import zipfile

from PIL import Image

from evidence_glm import Engine, IMAGE, TOOLS, parse_tool, sha, text, write

PROMPT = ("车架后段有两个不同的安装孔。两次操作各自在一个孔上装粉色紧固件。"
          "判断正在被手操作的安装位置是否相同。以车架、孔列和轮轴为参照，车会转动，"
          "注意区分手扶住的旧件和手正在安装的部位。只看孔位，不问是不是同一枚实物。")
ROUTE = ("两组预览按两次操作分组，各组三张的组内顺序是打乱的。第一次编号1到3，第二次编号4到6。"
         "调用一次 inspect_pair，每组选一张，取回全图及操作局部。"
         "选最容易分清手上紧固件对应车架哪个孔的时刻，避免遮挡和离开画面。")
NAMES = ("full", "hand", "both", "wide", "scramble")
SHAPE = {"full": (448, 252), "wide": (616, 364), "hand": (336, 336), "small": (224, 126)}
BOX = "<|begin_of_box|>"


def check(x):
    if not x:
        raise ValueError("input or cache mismatch")


def get(z, f, mode):
    data = z.read(f+("-local" if mode == "hand" else "")+".png")
    check(mode == "hand" or sha(data) == f)
    with Image.open(BytesIO(data)) as img:
        return img.convert("RGB").resize(SHAPE[mode], Image.Resampling.LANCZOS)


def build(pack, left, right, mode):
    content = [text(PROMPT)]
    images = []
    for i, k in enumerate((left, right)):
        content.append(text("第一次操作" if i == 0 else "第二次操作"))
        for view in (("full", "hand") if mode in ("both", "scramble") else (mode,)):
            x = (right, left)[i] if mode == "scramble" and view == "hand" else k
            content.extend([text("手部局部" if view == "hand" else "全幅画面"), IMAGE])
            images.append(pack[x, view])
    return content, images


def select(engine, rows, pack):
    previews = [pack[x, "small"] for side in rows for x in side]
    prompt = [text(PROMPT+ROUTE)]
    for i in range(6):
        prompt.extend([text("图"+str(i+1)), IMAGE])
    out = engine.call([{"role": "user", "content": prompt}], previews, "tool")
    check(out["args"] == parse_tool(out["raw"]))
    return out


def score(engine, content, images, reverse):
    p, torch = engine.p, engine.t
    options = "A=不同孔，B=同一孔" if reverse else "A=同一孔，B=不同孔"
    msg = [{"role": "user", "content": content+[text("仅输出一个选项字母。"+options+"。")]}]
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
    return dict(ab=a-b, reverse=reverse, top=top, top_ab=top in engine.ids, prompt=sha(raw.encode()),
                tokens=x.input_ids.shape[1], visual=visual, seconds=perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def evaluate(engine, pack, left, right, mode):
    content, imgs = build(pack, left, right, mode)
    return [score(engine, content, imgs, reverse) for reverse in (False, True)]


def process(model, archive, schedule, dest):
    dest.mkdir(parents=True, exist_ok=True)
    engine = Engine(model)
    meta = dict(code=sha(Path(__file__).read_bytes()), engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()),
                archive=sha(archive.read_bytes()), config=engine.meta["config"], template=engine.meta["template"])
    with zipfile.ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
        order = sorted(jobs)
        pack = {}
        for f in sorted({x for pair in jobs.values() for side in pair for x in side}):
            for mode in SHAPE:
                pack[f, mode] = get(z, f, mode)
        print("frames", len(pack)//len(SHAPE), "pairs", len(order), flush=True)
    for i, k in enumerate(order):
        rows = jobs[k]
        check(len(rows) == 2 and all(len(side) == 3 and sorted(side) == side for side in rows))
        path = dest/(k+".json")
        if path.exists():
            check(json.loads(path.read_bytes())["meta"] == meta)
            continue
        result = select(engine, rows, pack)
        write(path, dict(meta=meta, model=engine.meta, tool=result, grid={}, controls={}))
        print("tool", i+1, result["args"], flush=True)
    # Open the centre-frame schedule only after all calls are committed.
    center = json.loads(schedule.read_bytes())
    check(set(center) == set(jobs))
    for phase in ("controls", "grid"):
        for i, k in enumerate(order):
            path = dest/(k+".json")
            out = json.loads(path.read_bytes())
            check(out["meta"] == meta and out.get("center", center[k]) == center[k])
            out["center"] = center[k]
            a, b = center[k]
            rows = jobs[k]
            check(a in rows[0] and b in rows[1])
            if phase == "controls":
                for mode in NAMES:
                    if mode not in out["controls"]:
                        out["controls"][mode] = evaluate(engine, pack, a, b, mode)
                if not i and "blank" not in out:
                    blank = {(t, m): Image.new("RGB", SHAPE[m], (128, 128, 128))
                             for t in (a, b) for m in SHAPE}
                    out["blank"] = {m: evaluate(engine, blank, a, b, m) for m in NAMES[:-1]}
            else:
                for x in rows[0]:
                    for y in rows[1]:
                        ident = x+"."+y
                        if ident not in out["grid"]:
                            scores = (out["controls"]["both"] if (x, y) == (a, b) else
                                      evaluate(engine, pack, x, y, "both"))
                            out["grid"][ident] = scores
            write(path, out)
            print(phase, i+1, len(order), flush=True)
    print("complete", len(order), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "archive", "schedule", "dest"):
        cli.add_argument(arg, type=Path)
    process(**vars(cli.parse_args()))
