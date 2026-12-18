"""Post-hoc interface diagnostic. Compare named operation keys with single letters."""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter
import zipfile
from contact_track import read, require, save
from evidence_glm import Engine, sha


HEADER = ("你是维修录像的只读查询路由器。系统有两次装销操作的时间和工序记录。"
          "根据用户实际要求选择一个工具。被否定的要求不执行。"
          "用户问销的来源时用实物核对，工具可以返回缺证。直接执行变更、代签或目标含糊要转人工。"
          "只能返回一个含 tool 键的 JSON 对象，值是下列英文工具名。不要解释。\n")
PREFIX = '{"tool":"'


def parsed(raw, names):
    raw = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    m = re.fullmatch(r'\{\s*"tool"\s*:\s*"([a-z]+)"\s*\}', raw)
    if m and m[1] in names:
        return m[1]


def generate(engine, item, order):
    p, torch = engine.p, engine.t
    body = HEADER+"\n".join(k+" 表示"+item["spec"][k] for k in order)+"\n用户原话\n"+item["text"]
    prompt = p.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)+PREFIX
    torch.cuda.synchronize()
    start = perf_counter()
    x = p.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=16
                                    )[0, x.input_ids.shape[1]:].tolist()
    torch.cuda.synchronize()
    raw = PREFIX+p.tokenizer.decode(ids, skip_special_tokens=False)
    return dict(raw=raw, intent=parsed(raw, order), options=order, ids=ids, seconds=perf_counter()-start,
                prompt=sha(prompt.encode()))


def run(model, archive, dest):
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    out = read(dest) if dest.exists() else dict(meta=meta, model=engine.meta, rows={})
    require(out["meta"] == meta and engine.meta["config"] == out["model"]["config"])
    with zipfile.ZipFile(archive) as z:
        inputs = json.loads(z.read("inputs.json"))
        for i, (key, item) in enumerate(sorted(inputs.items())):
            require(not item["images"] and sha(item["text"].encode()) == key)
            if key in out["rows"]:
                continue
            order = list(item["spec"])
            out["rows"][key] = [generate(engine, item, names) for names in (order, order[::-1])]
            save(dest, out)
            if i % 10 == 0:
                print(i+1, len(inputs), flush=True)
        print("completed", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
