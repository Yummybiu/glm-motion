"""Frozen two-way visual readout. Standalone runner consumes only an anonymous input zip."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, text, sha

BOX = "<|begin_of_box|>"
PROMPT = {
    "nut": "两个候选都可能是粉色紧固件。找出手指正在旋拧的那颗螺母，排除只是扶着、已经装好或旁边没动的零件。",
    "role": "找出手指正在旋拧螺母的一端，区分另一只手扶住的销头、支架或其他零件。注意手指相对车架的运动。",
    "color": "只比较两个标记中心的颜色。找出更像粉色螺母的一处，不考虑是否在操作。",
    "brace": "找出手指只在扶稳或固定的那处，排除正在被旋拧的螺母。注意手指相对车架的运动。"
}


def unpack(archive):
    with ZipFile(archive) as z:
        tasks = json.loads(z.read("jobs.json"))
        pics = {}
        for k, row in tasks.items():
            require(set(row) == {"kind", "frames", "points"} and row["kind"] in PROMPT)
            require(len(row["frames"]) == 3 and len(row["points"]) == 2)
            require(row["points"][0] != row["points"][1])
            for x, y in row["points"]:
                require(0 <= x < 560 and 0 <= y < 315)
            for h in row["frames"]:
                if h not in pics:
                    data = z.read(h+".png")
                    require(sha(data) == h)
                    pics[h] = Image.open(BytesIO(data)).convert("RGB")
                    require(pics[h].size == (560, 315))
        require(len(z.namelist()) == len(pics)+1)
    return tasks, pics


def render(frames, points, swap=False, still=False):
    """Fixed crop for a pair, independent of its order. Only letters swap."""
    a, b = points
    side = max(158, max(abs(a[i]-b[i]) for i in range(2))+88)
    x, y = (round((a[i]+b[i]-side)/2) for i in range(2))
    full = frames[1].resize((448, 252), Image.Resampling.LANCZOS)
    local = [im.crop((x,y,x+side,y+side)).resize((336,336),Image.Resampling.LANCZOS) for im in frames]
    if still:
        local = [local[1].copy() for _ in frames]
    draw = ImageDraw.Draw(local[1])
    font = ImageFont.load_default(size=22)
    for i, p in enumerate(points):
        u, v = (round((p[j]-(x, y)[j]+.5)*336/side-.5) for j in range(2))
        draw.ellipse((u-13,v-13,u+13,v+13), outline="#00ffff", width=2)
        other = points[1-i]
        sign = 1 if tuple(p) > tuple(other) else -1
        tx, ty = u+27*sign, v
        draw.rectangle((tx-10,ty-14,tx+10,ty+14), fill="black")
        draw.text((tx,ty),"AB"[i ^ int(swap)],fill="#00ffff",font=font,anchor="mm")
    return [full, *local]


def prompt(proc, kind):
    items = [text("第一视角装配录像。中间时刻全景："), IMAGE, text("同一区域的三个采样画面，按时间排列："),
             IMAGE, IMAGE, IMAGE, text("中间一张局部图里，A、B 对应两个青色圆圈的中心。"
                                      +PROMPT[kind]+"只选 A 或 B，不作解释。")]
    return proc.apply_chat_template([{"role":"user","content":items}], tokenize=False,
                                    enable_thinking=False, add_generation_prompt=True)+BOX


def run(model, archive, dest, batch):
    tasks, pics = unpack(archive)
    engine = Engine(model)
    e, torch = engine, engine.t
    texts = {s:prompt(e.p, s) for s in set(r["kind"] for r in tasks.values())}
    for raw in texts.values():
        require(raw.count("<|begin_of_image|>") == 4 and "<think></think>" in raw)
        for c, i in zip("AB",e.ids):
            require(e.p.tokenizer.encode(raw+c,add_special_tokens=False) ==
                    e.p.tokenizer.encode(raw,add_special_tokens=False)+[i])
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                prompts={k:sha(s.encode()) for k,s in texts.items()},
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    store = read(dest) if dest.exists() else dict(meta=meta, model=e.meta, rows={}, logs=[])
    require(store["meta"] == meta)
    for name in ("labels", "template", "config", "transformers", "torch", "gpu", "attention"):
        require(store["model"][name] == e.meta[name])
    start = perf_counter()
    with torch.inference_mode():
        for mode in ("movie","still"):
            for kind in sorted(texts):
                keys = [k for k,r in sorted(tasks.items()) if r["kind"] == kind
                        and mode not in store["rows"].get(k,{})]
                for i in range(0,len(keys),batch):
                    block = keys[i:i+batch]
                    images = []
                    for k in block:
                        r = tasks[k]
                        for swap in (False, True):
                            images.extend(render([pics[h] for h in r["frames"]],r["points"],swap,mode=="still"))
                    torch.cuda.synchronize()
                    then = perf_counter()
                    x = e.p(text=[texts[kind]]*(2*len(block)),images=images,return_tensors="pt")
                    x.pop("token_type_ids",None)
                    require(x.image_grid_thw.tolist() == [[1,18,32],[1,24,24],[1,24,24],[1,24,24]]*(2*len(block)))
                    n = int(x.input_ids.shape[-1])
                    visual = int((x.input_ids[0] == e.p.image_token_id).sum())
                    x = x.to("cuda:0")
                    y = e.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                    ab = y[:, e.ids].tolist()
                    top = y.argmax(-1).tolist()
                    torch.cuda.synchronize()
                    store["logs"].append(dict(n=len(block),seconds=perf_counter()-then,
                                              tokens=n,visual=visual,mode=mode,kind=kind))
                    for j,k in enumerate(block):
                        store["rows"].setdefault(k, {})[mode] = dict(
                            gap=[a-b for a,b in ab[2*j:2*j+2]], top=top[2*j:2*j+2])
                    store["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
                    if (i//batch)%5 == 0 or i+batch >= len(keys):
                        save(dest,store)
                        print(mode,kind,i+len(block),len(keys),round(perf_counter()-start,1),store["peak_mib"],flush=True)
    require(set(store["rows"]) == set(tasks))
    print("done",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "dest"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--batch",type=int,default=2)
    run(**vars(parser.parse_args()))
