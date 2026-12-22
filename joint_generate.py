"""Supplementary, unconstrained greedy output with semantic argument names."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
from time import perf_counter

from contact_track import require, read, save
from evidence_glm import Engine, IMAGE, sha, text
from joint_glm import ACTIONS, NAMES, TOOLS, images_for, observation, unpack


def parse(raw, relax=False):
    s = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    if relax and "<" in s:
        s = s[s.index("<"):]
    result = re.fullmatch(r'<tool_call>\s*act\s*<arg_key>\s*choice\s*</arg_key>\s*'
                          r'<arg_value>\s*("?)((?:keep|swap|zoom))\1\s*</arg_value>\s*</tool_call>', s)
    return result[2] if result else None


def instruction(f, order):
    tools = deepcopy(TOOLS)
    tools[1]["function"]["parameters"]["properties"]["choice"]["enum"] = list(order)
    choices = "。".join(a+" "+NAMES[a] for a in order)
    msgs = [
      dict(role="user", content="核验这段录像中同一人手腕相对画面和肩膀的运动方向。先调用 inspect，再调用 act。"),
      dict(role="assistant", content="", tool_calls=[dict(function=dict(name="inspect", arguments={}))]),
      dict(role="tool", content=[text("起始目标"), IMAGE, text("原末帧人物"), IMAGE,
                               text("末帧备选人物"), IMAGE, text(observation(f))]),
      dict(role="user", content="请选择最有可能让两个方向都正确的动作。确认跟错人且备选更像原人才换人。"
           "人物正确但肩腕位置不可靠、误差可能改变位移符号时考虑局部重测。否则保留，避免破坏正确测量。"
           +choices+"。只调用 act，选择一个动作名。")]
    return tools, msgs


def run(model, archive, selection, output):
    jobs, bank = unpack(archive)
    keys = read(selection)
    require(len(set(keys)) == len(keys) and set(keys) <= set(jobs))
    engine = Engine(model)
    p, t = engine.p, engine.t
    p.tokenizer.padding_side = "left"
    meta = {n:sha(path.read_bytes()) for n,path in
            [("script",Path(__file__)), ("archive",archive), ("selection",selection),
             ("prompt",Path(__file__).with_name("joint_glm.py"))]}
    result = read(output) if output.exists() else dict(meta=meta, engine=engine.meta, rows={})
    require(result["meta"] == meta)
    for name in ("torch", "transformers", "config", "template", "model", "gpu", "attention"):
        require(engine.meta[name] == result["engine"][name])
    for i,k in enumerate(keys):
        if k in result["rows"]:
            continue
        views = images_for(jobs,bank,k,"real")
        lines = []
        for order in (ACTIONS, ACTIONS[::-1]):
            tools, msgs = instruction(jobs[k]["facts"], order)
            raw = p.apply_chat_template(msgs, tools=tools, tokenize=False, enable_thinking=False,
                                        add_generation_prompt=True)
            require("<tool_response>" in raw and "<think></think>" in raw)
            lines.append(raw)
        t.cuda.synchronize()
        begin = perf_counter()
        x = p(text=lines, images=views+views, padding=True, return_tensors="pt")
        x.pop("token_type_ids",None)
        require(((x.input_ids==p.image_token_id).sum(1)==288).all().item())
        length = int(x.input_ids.shape[1])
        with t.inference_mode():
            seq = engine.model.generate(**x.to("cuda:0"), do_sample=False, num_beams=1,
                                        max_new_tokens=80, use_cache=True)[:,length:].tolist()
        cfg = engine.model.generation_config
        endings = cfg.eos_token_id
        stops = {endings} if isinstance(endings,int) else set(endings or [])
        rows = []
        for item in seq:
            n = next((j+1 for j,v in enumerate(item) if v in stops), len(item))
            raw = p.tokenizer.decode(item[:n],skip_special_tokens=False)
            rows.append(dict(raw=raw, tokens=n, strict=parse(raw), compatible=parse(raw, True)))
        t.cuda.synchronize()
        result["rows"][k] = dict(generations=rows, seconds=round(perf_counter()-begin,5),
                                 visual=576, hashes=[sha(line.encode()) for line in lines])
        save(output,result)
        if i%5==0 or i+1==len(keys):
            print(i+1, len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model","archive","selection","output"):
        p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
