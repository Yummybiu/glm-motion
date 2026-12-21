"""Frozen GLM-4.6V-Flash next-window routing. This process never receives the key or HD options."""
import argparse
import math
from pathlib import Path
import re
from time import perf_counter

from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha, text
from relay_inputs import unpack

TOOLS = [
    {"type": "function", "function": {
        "name": "inspect_source", "description": "回看指定的拆卸操作，返回手正在松螺母时的图。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "review_window", "description": "回看同一台车后续的一段回装录像。只能选一个候选。",
        "parameters": {"type": "object", "properties": {"window": {
            "type": "string", "enum": ["A", "B"], "description": "要回看的候选编号"}},
            "required": ["window"], "additionalProperties": False}}}
]
QUESTION = ("维修这台玩具车时，操作者要拆下后车架上的两枚相邻横销，之后分别回装。"
            "一处靠车头，另一处靠车尾自由端。车会转动。下面是两次回装操作的预览，顺序任意。"
            "请先调用 inspect_source 查看指定的拆卸动作，再调用 review_window，"
            "回看与该次拆卸属于同一个孔位的回装片段。关注手正在拧的螺母与白色车架的相对位置，"
            "不用判断两枚销的实物身份。只输出函数调用。")
PREFIX = "\n<tool_call>review_window\n<arg_key>window</arg_key>\n<arg_value>"


def messages():
    return [
        {"role": "user", "content": [text(QUESTION), text("候选 A"), IMAGE, text("候选 B"), IMAGE]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "inspect_source", "arguments": {}}}]},
        {"role": "tool", "content": [text("指定拆卸操作的回看结果"), IMAGE]},
        {"role": "user", "content": "现在调用一次 review_window 选择对应的回装片段。"}]


def parse(raw):
    clean = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    m = re.fullmatch(r'<tool_call>\s*review_window\s*<arg_key>\s*window\s*</arg_key>\s*'
                     r'<arg_value>\s*(?:"([AB])"|([AB]))\s*</arg_value>\s*</tool_call>', clean)
    return "AB".index(m[1] or m[2]) if m else None


def call(engine, pictures, flip, free):
    p, torch = engine.p, engine.t
    raw = p.apply_chat_template(messages(), tools=TOOLS, tokenize=False, enable_thinking=False,
                                add_generation_prompt=True)
    require(raw.count("<|begin_of_image|>") == 3 and "<think></think>" in raw)
    require("<tool_response>" in raw and "<tool_call>inspect_source" in raw)
    if not free:
        raw += PREFIX
        require(all(p.tokenizer.encode(raw+v, add_special_tokens=False) ==
                    p.tokenizer.encode(raw, add_special_tokens=False)+[t]
                    for v, t in zip("AB", engine.ids)))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    x = p(text=raw, images=pictures, return_tensors="pt")
    x.pop("token_type_ids", None)
    n = int(x.input_ids.shape[1])
    r = dict(flip=flip, prompt=sha(raw.encode()), tokens=n,
             visual=int((x.input_ids == p.image_token_id).sum()))
    x = x.to("cuda:0")
    with torch.inference_mode():
        if free:
            ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                        max_new_tokens=40)[0, n:].tolist()
            raw_out = p.tokenizer.decode(ids, skip_special_tokens=False)
            r.update(raw=raw_out, choice=parse(raw_out), out=len(ids))
        else:
            y = engine.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            a, b = y[engine.ids].tolist()
            require(math.isfinite(a-b))
            r.update(ab=a-b, top=int(y.argmax()), top_ab=int(y.argmax()) in engine.ids)
    torch.cuda.synchronize()
    r.update(seconds=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return r


def run(model, archive, root):
    jobs, images = unpack(archive)
    root.mkdir(exist_ok=True, parents=True)
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), config=engine.meta["config"], template=engine.meta["template"])
    for name in ("relay_glm", "relay_inputs", "evidence_glm"):
        meta[name] = sha(Path(__file__).with_name(name+".py").read_bytes())
    for free in (False, True):
        kind = "free" if free else "score"
        dest = root/(kind+".json")
        rec = read(dest) if dest.exists() else dict(meta=meta, model=engine.meta, rows={})
        require(meta == rec["meta"])
        for i, (h, job) in enumerate(sorted(jobs.items())):
            if h in rec["rows"]:
                continue
            out = []
            for flip in (False, True):
                a, b = job["options"][::-1] if flip else job["options"]
                out.append(call(engine, [images[a], images[b], images[job["receipt"]]], flip, free))
            rec["rows"][h] = out
            save(dest, rec)
            if i % 8 == 0 or i == len(jobs)-1:
                print(kind, i+1, len(jobs), round(out[-1]["seconds"], 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "archive", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
