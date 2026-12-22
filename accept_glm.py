"""Compare paired shoulder and wrist measurements, with two reversed letter mappings."""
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


MODES = ("real", "gray")
ORDERS = (("保留青圈原测", "采纳粉圈复测"), ("采纳粉圈复测", "保留青圈原测"))
PREFIX = "\n<tool_call>act\n<arg_key>choice</arg_key>\n<arg_value>"
TOOLS = [
    dict(type="function", function=dict(name="inspect", description="返回四帧原人物和肩腕复测信号",
         parameters=dict(type="object", properties={}))),
    dict(type="function", function=dict(name="act", description="在同一组已测量的首尾肩腕中选一组",
         parameters=dict(type="object", properties={"choice": dict(type="string", enum=list("AB"))},
                         required=["choice"], additionalProperties=False)))
]


def unpack(archive):
    with ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
        require(len(jobs) > 1)
        bank = {}
        for key, job in jobs.items():
            require(sha(json.dumps(job, sort_keys=True, allow_nan=False).encode()) == key)
            require(set(job) == {"pics", "facts"} and len(job["pics"]) == 4)
            f = job["facts"]
            require(set(f) == {"side", "conf", "dy", "flow", "n", "hold", "linear", "length"})
            for h in job["pics"]:
                if h not in bank:
                    b = z.read(h+".png")
                    require(sha(b) == h)
                    im = Image.open(BytesIO(b)).convert("RGB")
                    require(im.size == (168, 224))
                    bank[h] = im
        require(len(z.namelist()) == 1+len(bank))
    return jobs, bank


def images_for(jobs, bank, key, mode):
    require(mode in MODES)
    if mode == "gray":
        return [Image.new("RGB", (168, 224), (127,127,127)) for _ in range(4)]
    return [bank[h] for h in jobs[key]["pics"]]


def observation(f):
    side = "左" if f["side"] == "left" else "右"
    def pair(x):
        return "无" if x is None else "/".join(f"{v:+.4f}" for v in x)
    return (f"关注人物自己的{side}手。四图按时序排列。青圈为原肩和腕，粉圈为首末帧复测肩和腕，黄圈为原肘。"
            "以下数值每对依次为原测/复测，距离单位为人框高。"
            f"最低原始分{pair(f['conf'])}，越大越好。"
            f"邻帧光流残差{pair(f['flow'])}（通过往返检验{f['n']}/4点），"
            f"臂段长度变化{pair(f['length'])}，邻帧位置残差{pair(f['hold'])}，"
            f"匀速外推残差{pair(f['linear'])}，以上残差越小越好。"
            f"腕相对画面与肩膀的竖直位移（向下为正）原测{pair(f['dy'][0])}，复测{pair(f['dy'][1])}。")


def messages(f, order):
    return [
        dict(role="user", content="核验同一人的手腕相对画面和肩膀的移动方向。先调用 inspect，再调用 act。"),
        dict(role="assistant", content="", tool_calls=[dict(function=dict(name="inspect", arguments={}))]),
        dict(role="tool", content=[IMAGE, IMAGE, IMAGE, IMAGE, text(observation(f))]),
        dict(role="user", content="检查首尾肩腕是否落在正确人物的对应关节上，结合前后帧和数值选择更可靠的一组。"
             "两个方向都要判断正确，首末同时保留或同时采纳。证据不足时保留原测。"
             f"A {order[0]}。B {order[1]}。只调用 act，填当前映射的一个字母。")]


def scores(values):
    require(len(values) == 2 and all(len(v) == 2 and all(math.isfinite(x) for x in v) for v in values))
    (a, b), (c, d) = values
    return dict(margin=((b-a)+(c-d))/2, both_new=b > a and c > d, both_old=a > b and d > c)


def signature(archive):
    return dict(archive=sha(archive.read_bytes()), code={k:sha(Path(__file__).with_name(k+".py").read_bytes())
                for k in ("accept_glm", "evidence_glm")})


def run(model, archive, output, modes, batch=1):
    jobs, bank = unpack(archive)
    e = Engine(model)
    p, t = e.p, e.t
    p.tokenizer.padding_side = "left"
    ids = p.tokenizer.encode
    labels = [ids(letter, add_special_tokens=False) for letter in "AB"]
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
            require(raw.count("<|begin_of_image|>") == 4 and "<tool_response>" in raw and
                    "<tool_call>inspect" in raw and "<think></think>" in raw)
            prompt = raw + PREFIX
            prompts[key].append(prompt)
    test = next(iter(prompts.values()))[0]
    require(all(ids(test+c, add_special_tokens=False) == ids(test, add_special_tokens=False)+[v]
                for c, v in zip("AB", choices)))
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
            require(x.image_grid_thw.tolist() == [[1,16,12]] * len(frames))
            require(((x.input_ids == p.image_token_id).sum(1) == 192).all().item())
            length = int(x.input_ids.shape[1])
            with t.inference_mode():
                y = e.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[:, -1].float()
                logits, top = y[:, choices].tolist(), y.argmax(-1).tolist()
            t.cuda.synchronize()
            secs = round(perf_counter()-begin, 6)
            for i, k in enumerate(part):
                block = slice(2*i, 2*i+2)
                vals = logits[block]
                result["rows"].setdefault(k, {})[mode] = dict(raw=vals, scores=scores(vals),
                     top=top[block], prompts=[sha(s.encode()) for s in prompts[k]])
            result["logs"].append(dict(mode=mode, start=start, tasks=len(part), seconds=secs,
                    visual=192, length=length))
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
