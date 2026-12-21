"""Interface sensitivity check. Hold a source preview fixed, change only the returned image."""
import argparse
from copy import deepcopy
from pathlib import Path
import re
from time import perf_counter

from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha, text
from relay_glm import TOOLS
from relay_inputs import pack_id, unpack
from relay_score import check_rows

SPEC = deepcopy(TOOLS)
SPEC[1]["function"]["parameters"]["properties"]["window"].update(type="integer", enum=[1, 2])
QUERY = ("同一台玩具车维修录像，车架朝向会变。先调用 inspect_source 复核拆卸操作。"
         "再调用 review_window，选择与复核图里手正在松动的销位相同的回装时段。"
         "注意靠近车头的孔和靠近车尾的孔相邻。以工具返回的图为准。只调用工具。")


def dialogue():
    return [{"role": "user", "content": [
        text(QUERY), text("拆卸预览"), IMAGE, text("回装片段1"), IMAGE, text("回装片段2"), IMAGE]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "inspect_source", "arguments": {}}}]},
            {"role": "tool", "content": [text("拆卸复核图"), IMAGE]}]


def parse_number(raw):
    clean = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    m = re.fullmatch(r'<tool_call>\s*review_window\s*<arg_key>\s*window\s*</arg_key>\s*'
                     r'<arg_value>\s*([12])\s*</arg_value>\s*</tool_call>', clean)
    return int(m[1])-1 if m else None


def plan(root):
    key = read(root/"key.json")
    require(key["archive"] == sha((root/"input.zip").read_bytes()))
    jobs, _ = unpack(root/"input.zip")
    check_rows(key, jobs)
    packs, index = {}, {}
    for i, r in enumerate(key["rows"]):
        low = r["ids"]["low"]
        high = r["ids"]["full"]
        other = key["rows"][i ^ 1]["ids"]["full"]
        links = {}
        for name, ret in [("low", low), ("full", high), ("other", other)]:
            item = [low, ret]
            links[name] = pack_id(item)
            packs[links[name]] = item
        index[high] = links
    require(len(packs) == 3*len(index))
    save(root/"requests.json", dict(archive=key["archive"], requests=packs))
    save(root/"number_key.json", dict(archive=key["archive"], index=index))


def call(e, pictures, flip):
    t, p = e.t, e.p
    prompt = p.apply_chat_template(dialogue(), tools=SPEC, tokenize=False, enable_thinking=False,
                                   add_generation_prompt=True)
    require(prompt.count("<|begin_of_image|>") == 4 and "<think></think>" in prompt)
    require("<tool_response>" in prompt and "<tool_call>inspect_source" in prompt)
    t.cuda.synchronize()
    start = perf_counter()
    x = p(text=prompt, images=pictures, return_tensors="pt")
    x.pop("token_type_ids", None)
    n = x.input_ids.shape[1]
    v = int((x.input_ids == p.image_token_id).sum())
    x = x.to("cuda:0")
    with t.inference_mode():
        ids = e.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                               max_new_tokens=40)[0, n:].tolist()
    raw = p.tokenizer.decode(ids, skip_special_tokens=False)
    return dict(choice=parse_number(raw), raw=raw, prompt=sha(prompt.encode()), flip=flip,
                visual=v, tokens=n, seconds=perf_counter()-start)


def run(model, root):
    jobs, pics = unpack(root/"input.zip")
    work = read(root/"requests.json")
    require(work["archive"] == sha((root/"input.zip").read_bytes()))
    e = Engine(model)
    meta = dict(archive=work["archive"], script=sha(Path(__file__).read_bytes()),
                config=e.meta["config"], template=e.meta["template"],
                schedule=sha((root/"requests.json").read_bytes()))
    dest = root/"number.json"
    data = read(dest) if dest.exists() else dict(meta=meta, model=e.meta, rows={})
    require(data["meta"] == meta)
    for i, (h, pair) in enumerate(sorted(work["requests"].items())):
        require(h == pack_id(pair))
        if h in data["rows"]:
            continue
        a, b = (jobs[x] for x in pair)
        require(a["options"] == b["options"])
        rec = []
        for flip in (False, True):
            opt = a["options"][::-1] if flip else a["options"]
            rec.append(call(e, [pics[k] for k in [a["receipt"], *opt, b["receipt"]]], flip))
        data["rows"][h] = rec
        save(dest, data)
        if i % 8 == 0 or i+1 == len(work["requests"]):
            print(i+1, len(work["requests"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path)
    ns = parser.parse_args()
    if ns.model:
        run(ns.model, ns.root)
    else:
        plan(ns.root)
