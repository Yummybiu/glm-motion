"""Frozen action scoring on pre-measurement data. Input contains no answers or clip IDs."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha, text


MODES = ("real", "gray", "donor")
ACTIONS = ("keep", "swap", "zoom")
ORDERS = [ACTIONS[i:]+ACTIONS[:i] for i in range(3)]
NAMES = dict(keep="保留原人物和原关节", swap="更换为末帧备选人物再测", zoom="保留人物，放大首末帧上身重新测肩腕")
PREFIX = "\n<tool_call>act\n<arg_key>choice</arg_key>\n<arg_value>"
TOOLS = [
    dict(type="function", function=dict(name="inspect", description="返回人物跟踪原图和姿态检测信号",
         parameters=dict(type="object", properties={}))),
    dict(type="function", function=dict(name="act", description="选择一种动作，接受原结果或重新取证",
         parameters=dict(type="object", properties={"choice": dict(type="string", enum=list("ABC"))},
                         required=["choice"], additionalProperties=False)))
]


def unpack(archive):
    with ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
        require(len(jobs) > 1)
        bank = {}
        for key, job in jobs.items():
            require(sha(json.dumps(job, sort_keys=True, allow_nan=False).encode()) == key)
            require(set(job) == {"pics", "facts"} and len(job["pics"]) == 3)
            f = job["facts"]
            require(set(f) == {"side", "flow", "confidence", "cut", "points", "support",
                    "dy", "color", "resnet", "alternative"})
            for h in job["pics"]:
                if h not in bank:
                    b = z.read(h+".png")
                    require(sha(b) == h)
                    im = Image.open(BytesIO(b)).convert("RGB")
                    require(im.size == (224, 336))
                    bank[h] = im
        require(len(z.namelist()) == 1+len(bank))
    return jobs, bank


def images_for(jobs, bank, key, mode):
    require(mode in MODES)
    if mode == "gray":
        return [Image.new("RGB", (224,336), (127,127,127)) for _ in range(3)]
    if mode == "donor":
        keys = sorted(jobs)
        key = keys[(keys.index(key)+1) % len(keys)]
    return [bank[h] for h in jobs[key]["pics"]]


def observation(f):
    side = "左" if f["side"] == "left" else "右"
    name = "检测到末帧备选。" if f["alternative"] else "未找到其他人，禁用换人。"
    details = ""
    if f["alternative"]:
        c, r = f["color"], f["resnet"]
        details = (f"末段光流有效点{f['points']}，原末框支持率{f['support']:.3f}，"
                   f"连续性{'中断' if f['cut'] else '正常'}。"
                   f"原框与备选框对首图的颜色相似度依次为{c[0]:.4f}和{c[1]:.4f}，"
                   f"外观相似度{r[0]:.4f}和{r[1]:.4f}，越大越相似。")
    return (f"测量人物自己的{side}手。前两图中青圈为肩，黄圈为肘，红圈为腕，第三图为备选。"
            f"原手腕相对画面、相对肩膀的竖直位移占人框高度分别为{f['dy'][0]:+.4f}和{f['dy'][1]:+.4f}，"
            f"向下为正。最低关节原始分{f['confidence']:.3f}，跟踪风险{f['flow']:.3f}（越高越异常）。"
            + name + details)


def messages(f, order):
    actions = "。".join(letter+" "+NAMES[act] for letter, act in zip("ABC", order))
    return [
      dict(role="user", content="核验这段录像中同一人手腕相对画面和肩膀的运动方向。先调用 inspect，再调用 act。"),
      dict(role="assistant", content="", tool_calls=[dict(function=dict(name="inspect", arguments={}))]),
      dict(role="tool", content=[text("起始目标"), IMAGE, text("原末帧人物"), IMAGE,
                               text("末帧备选人物"), IMAGE, text(observation(f))]),
      dict(role="user", content="请选择最有可能让两个方向都正确的动作。确认跟错人且备选更像原人才换人。"
           "人物正确但肩腕位置不可靠、误差可能改变位移符号时考虑局部重测。否则保留，避免破坏正确测量。"
           +actions+"。只调用 act，选择当前映射的一个字母。")]


def scores(readouts):
    require(len(readouts) == len(ORDERS))
    out = {name: [] for name in ACTIONS}
    for order, values in zip(ORDERS, readouts):
        require(len(values) == 3 and all(math.isfinite(v) for v in values))
        for name, v in zip(order, values):
            out[name].append(v)
    return {name: sum(v)/3 for name, v in out.items()}


def signature(archive):
    return dict(archive=sha(archive.read_bytes()), code={k:sha(Path(__file__).with_name(k+".py").read_bytes())
                for k in ("joint_glm", "evidence_glm")})


def run(model, archive, output, modes, batch=1):
    jobs, bank = unpack(archive)
    e = Engine(model)
    p, t = e.p, e.t
    p.tokenizer.padding_side = "left"
    ids = p.tokenizer.encode
    labels = [ids(letter, add_special_tokens=False) for letter in "ABC"]
    require(all(len(v) == 1 for v in labels))
    choices = [v[0] for v in labels]
    meta = dict(**signature(archive), labels=choices, batch=batch)
    result = read(output) if output.is_file() else dict(meta=meta, rows={}, logs=[], engine=e.meta)
    require(result["meta"] == meta and batch > 0)
    for key in ("model", "gpu", "attention", "template", "config", "torch", "transformers"):
        require(result["engine"][key] == e.meta[key])
    prompts = {}
    for key in sorted(jobs):
        prompts[key] = []
        for order in ORDERS:
            raw = p.apply_chat_template(messages(jobs[key]["facts"], order), tools=TOOLS,
                                        tokenize=False, enable_thinking=False, add_generation_prompt=True)
            require(raw.count("<|begin_of_image|>") == 3 and "<tool_response>" in raw and
                    "<tool_call>inspect" in raw and "<think></think>" in raw)
            prompt = raw + PREFIX
            prompts[key].append(prompt)
    test = next(iter(prompts.values()))[0]
    require(all(ids(test+c, add_special_tokens=False) == ids(test, add_special_tokens=False)+[v]
                for c, v in zip("ABC", choices)))
    for mode in modes:
        keys = sorted(jobs)
        for start in range(0, len(keys), batch):
            part = keys[start:start+batch]
            if all(mode in result["rows"].get(k, {}) for k in part):
                continue
            require(not any(mode in result["rows"].get(k, {}) for k in part))
            frames, lines = [], []
            for k in part:
                views = images_for(jobs, bank, k, mode)
                for prompt in prompts[k]:
                    frames.extend(views)
                    lines.append(prompt)
            t.cuda.synchronize()
            begin = perf_counter()
            x = p(text=lines, images=frames, padding=True, return_tensors="pt")
            x.pop("token_type_ids", None)
            require(x.image_grid_thw.tolist() == [[1,24,16]] * len(frames))
            require(((x.input_ids == p.image_token_id).sum(1) == 288).all().item())
            length = int(x.input_ids.shape[1])
            with t.inference_mode():
                y = e.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[:, -1].float()
                logits, top = y[:, choices].tolist(), y.argmax(-1).tolist()
            t.cuda.synchronize()
            secs = round(perf_counter()-begin, 6)
            for i, k in enumerate(part):
                block = slice(3*i, 3*i+3)
                vals = logits[block]
                result["rows"].setdefault(k, {})[mode] = dict(raw=vals, scores=scores(vals),
                     top=top[block], prompts=[sha(s.encode()) for s in prompts[k]])
            result["logs"].append(dict(mode=mode, start=start, tasks=len(part), seconds=secs,
                    visual=288, length=length))
            result["peak_mib"] = round(t.cuda.max_memory_allocated()/2**20)
            if start % (8*batch) == 0 or start+batch >= len(keys):
                save(output, result)
                print(mode, start+len(part), len(keys), result["peak_mib"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--batch", type=int, default=1)
    run(**vars(p.parse_args()))
