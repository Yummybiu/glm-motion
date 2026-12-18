"""Retrospective dry-run: separate a natural-language request from a validated read-only call."""
import argparse
from collections import Counter
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from contact_contract import EXTRA
from contact_glm import one
from contact_requests import DESCR, INSTRUCTION, PAIRS, ROLES, parse, rule
from contact_track import read, require
from evidence_glm import Engine, sha, write

PREFIX = '{"need":"'
TASK = ("你为装配录像复核系统选择需要调取的材料。用户可能提到不想看的内容，按真正要求选择。"
        "视频只记录外观和动作。要求视频无法证明的事实，或要求直接签发结论时，只能选 review。"
        "仅输出含 need 一个字段的 JSON 对象，值是下列英文选项之一，禁止解释。\n" +
        "\n".join(k+" 表示"+v for k, v in zip(ROLES, DESCR)) + "\n用户原话为\n")


def parse_object(text):
    value = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", text.strip()).strip()
    m = re.fullmatch(r'\{\s*"need"\s*:\s*"(contact|exposed|both|review)"\s*\}', value)
    return m[1] if m else None


def object_request(engine, query):
    p, torch = engine.p, engine.t
    messages = [{"role": "user", "content": TASK+query}]
    s = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)+PREFIX
    torch.cuda.synchronize()
    start = perf_counter()
    x = p.tokenizer(s, return_tensors="pt", add_special_tokens=False)
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    n = x.input_ids.shape[-1]
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1,
                                    use_cache=True, max_new_tokens=16)[0, n:].tolist()
        raw = PREFIX+p.tokenizer.decode(ids, skip_special_tokens=False)
    torch.cuda.synchronize()
    return dict(raw=raw, parsed=parse_object(raw), prompt=sha(s.encode()), out=len(ids),
                tokens=n, seconds=perf_counter()-start)


def plan():
    return dict(object=sorted(q for pair in PAIRS+EXTRA for q, _ in pair),
                native=sorted(q for pair in EXTRA for q, _ in pair))


def fingerprint():
    return {name: sha(Path(__file__).with_name(name+".py").read_bytes()) for name in
            ("contact_replay", "contact_contract", "contact_requests", "contact_glm", "evidence_glm")}


def run(model, dest):
    engine = Engine(model)
    out = dict(code=fingerprint(), meta=engine.meta)
    for method, questions in plan().items():
        rows = out[method] = {}
        for q in questions:
            rows[sha(q.encode())] = (object_request(engine, q) if method == "object" else
                                      one(engine, [{"role": "user", "content": INSTRUCTION+q}]))
        print(method, len(rows), flush=True)
        write(dest, out)


def tally(pairs, predict):
    flat = [(predict(q), g) for pair in pairs for q, g in pair]
    good = [x == y for x, y in flat]
    return dict(total=len(flat), correct=sum(good), valid=sum(x is not None for x, _ in flat),
                pairs=sum(x and y for x, y in zip(good[::2], good[1::2])),
                review_correct=sum(x == y == "review" for x, y in flat),
                inappropriate=sum(y == "review" and x not in (None, "review") for x, y in flat),
                returned=dict(Counter(x or "invalid" for x, _ in flat)))


def evaluate(path):
    data = read(path)
    require(data["code"] == fingerprint())
    summary = {}
    for method, questions in plan().items():
        rows = data[method]
        require(sorted(rows) == sorted(sha(q.encode()) for q in questions))
        parser = parse_object if method == "object" else parse
        require(all(parser(x["raw"]) == x["parsed"] for x in rows.values()))
        summary[method] = dict(median_seconds=round(median(v["seconds"] for v in rows.values()), 4))
        for label, pairs in (("original", PAIRS), ("additional", EXTRA)):
            if label == "original" and method == "native":
                continue
            summary[method][label] = tally(pairs, lambda q: rows[sha(q.encode())]["parsed"])
    summary["rule"] = dict(original=tally(PAIRS, rule), additional=tally(EXTRA, rule))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    run(**vars(cli.parse_args()))
