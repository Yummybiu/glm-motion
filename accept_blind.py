"""Exploratory comparison on disagreements. Reverse color and letter assignment independently."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from accept_glm import PREFIX, Engine, IMAGE, sha, text, save, read, require

MODES = ("paired", "blank", "pixels")
ORDERS = ((0,0), (0,1), (1,0), (1,1))
TOOLS = [
    dict(type="function", function=dict(name="inspect", description="观察同一段的两种肩腕候选",
         parameters=dict(type="object", properties={}))),
    dict(type="function", function=dict(name="act", description="选择较准确的一组关节",
         parameters=dict(type="object", properties={"choice": dict(type="string", enum=list("AB"))},
                         required=["choice"], additionalProperties=False)))
]


def unpack(path):
    with ZipFile(path) as z:
        jobs = json.loads(z.read("jobs.json"))
        images = {}
        for key, job in jobs.items():
            require(key == sha(json.dumps(job, sort_keys=True, allow_nan=False).encode()))
            require(set(job) == {"facts","pics"} and len(job["pics"]) == 8)
            require(set(job["facts"]) == {"conf","side","dy","n","hold","flow","linear","length"})
            for h in job["pics"]:
                if h not in images:
                    b = z.read(h+".png")
                    require(sha(b) == h)
                    images[h] = Image.open(BytesIO(b)).convert("RGB")
                    require(images[h].size == (168,224))
        require(len(z.namelist()) == len(images)+1)
    return jobs, images


def describe(f, flip, pixels):
    side = "左" if f["side"] == "left" else "右"
    obs = (f"人物自己的{side}肩和腕。按时间给出四图。黄圈标肘。"
           "中间两图的白圈是参考肩腕，首末两图青圈和粉圈代表两套候选。")
    if pixels:
        return obs
    def pair(x):
        return "无" if x is None else "/".join(f"{x[i]:.4f}" for i in (flip, 1-flip))
    return (obs + "以下每对数值依次为青圈/粉圈，距离已按人体框高归一化。"
            f"最低关节分越大越好{pair(f['conf'])}。"
            f"误差越小越好，光流残差{pair(f['flow'])}（有效点{f['n']}/4），"
            f"臂长变化{pair(f['length'])}，邻帧残差{pair(f['hold'])}，匀速残差{pair(f['linear'])}。"
            f"手腕相对画面位移{pair([t[0] for t in f['dy']])}，相对肩位移{pair([t[1] for t in f['dy']])}。")


def messages(f, flip, order, mode):
    mapping = ("A 青圈，B 粉圈。", "A 粉圈，B 青圈。")[order]
    return [
        dict(role="user", content="判断同一人手腕相对画面和肩膀的运动方向。先调用 inspect 再调用 act。"),
        dict(role="assistant", content="", tool_calls=[dict(function=dict(name="inspect", arguments={}))]),
        dict(role="tool", content=[IMAGE, IMAGE, IMAGE, IMAGE, text(describe(f, flip, mode == "pixels"))]),
        dict(role="user", content="检查首尾两帧哪个颜色更准确地标记指定人物的肩腕，"
             "结合手臂姿态和前后位置选出更可信的一组。"+mapping+"只调用 act，选择当前映射的一个字母。")]


def scores(raw):
    require(len(raw) == 4 and all(len(v) == 2 and all(math.isfinite(x) for x in v) for v in raw))
    # With flip=0 and order=0, the second measurement is B. Each swap reverses this.
    m = [(b-a)*(1 if flip == order else -1) for (a,b),(flip,order) in zip(raw, ORDERS)]
    c = [(m[0]+m[1])/2, (m[2]+m[3])/2]
    return dict(margin=sum(m)/4, by_color=c, stable=c[0]*c[1] > 0,
                unanimous=min(m) > 0 or max(m) < 0)


def signature(archive):
    return dict(archive=sha(archive.read_bytes()), code={k:sha(Path(__file__).with_name(k+".py").read_bytes())
                for k in ("accept_blind", "accept_glm", "evidence_glm")})


def run(model, archive, output):
    jobs, bank = unpack(archive)
    e = Engine(model)
    p, t = e.p, e.t
    p.tokenizer.padding_side = "left"
    meta = signature(archive)
    data = read(output) if output.is_file() else dict(meta=meta, rows={}, logs=[], engine=e.meta)
    require(data["meta"] == meta)
    for k in ("model", "gpu", "attention", "template", "config", "torch", "transformers"):
        require(data["engine"][k] == e.meta[k])
    for mode in MODES:
        for i, key in enumerate(sorted(jobs)):
            row = data["rows"].setdefault(key, {})
            if mode in row:
                continue
            frames, lines = [], []
            job = jobs[key]
            for flip, order in ORDERS:
                views = [bank[h] for h in job["pics"][4*flip:4*flip+4]]
                frames.extend([Image.new("RGB", (168,224), (127,)*3)]*4 if mode == "blank" else views)
                msg = messages(job["facts"], flip, order, mode)
                raw = p.apply_chat_template(msg, tools=TOOLS, tokenize=False,
                                            enable_thinking=False, add_generation_prompt=True)
                require(raw.count("<|begin_of_image|>") == 4 and "<tool_response>" in raw
                        and "<tool_call>inspect" in raw and "<think></think>" in raw)
                lines.append(raw+PREFIX)
            t.cuda.synchronize()
            start = perf_counter()
            x = p(text=lines, images=frames, padding=True, return_tensors="pt")
            x.pop("token_type_ids", None)
            require(x.image_grid_thw.tolist() == [[1,16,12]]*16)
            require(((x.input_ids == p.image_token_id).sum(1) == 192).all().item())
            with t.inference_mode():
                y = e.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[:, -1].float()
                raw = y[:, e.ids].tolist()
            t.cuda.synchronize()
            data["logs"].append(dict(mode=mode, i=i, seconds=round(perf_counter()-start,6)))
            row[mode] = dict(raw=raw, scores=scores(raw), prompts=[sha(s.encode()) for s in lines])
            data["peak_mib"] = round(t.cuda.max_memory_allocated()/2**20)
            if (i+1)%10 == 0 or i+1 == len(jobs):
                save(output, data)
                print(mode, i+1, data["peak_mib"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("model","archive","output"):
        p.add_argument(f, type=Path)
    run(**vars(p.parse_args()))
