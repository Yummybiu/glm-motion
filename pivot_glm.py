"""Frozen GLM. Receives anonymous text only. Record greedy tool calls AND a separate constrained score."""
import argparse
import re
from pathlib import Path
from time import perf_counter
from contact_track import read, require, save
from evidence_glm import Engine, sha

PREFIX = "\n<tool_call>review_window\n<arg_key>window</arg_key>\n<arg_value>"
TOOLS = [{"type": "function", "function": {
    "name": "review_window", "description": "选择复核窗口或检索范围。严格按本题定义填写单个字母。",
    "parameters": {"type": "object", "properties": {"window": {
        "type": "string", "enum": ["A", "B", "C"]}},
        "required": ["window"], "additionalProperties": False}}}]


def parse(raw):
    clean = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    m = re.fullmatch(r'<tool_call>\s*review_window\s*<arg_key>\s*window\s*</arg_key>\s*'
                     r'<arg_value>\s*(?:"([ABC])"|([ABC]))\s*</arg_value>\s*</tool_call>', clean)
    return (m[1] or m[2]) if m else None


def run(model, jobs, dest):
    prompts = read(jobs)
    require(all(sha(v.encode()) == k for k, v in prompts.items()))
    e = Engine(model)
    torch, tok = e.t, e.p.tokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = [tok.encode(a, add_special_tokens=False) for a in "ABC"]
    require(all(len(x) == 1 for x in ids))
    ids = [x[0] for x in ids]
    meta = dict(code=sha(Path(__file__).read_bytes()), tasks=sha(jobs.read_bytes()),
                config=e.meta["config"], template=e.meta["template"], ids=ids)
    out = read(dest) if dest.exists() else dict(meta=meta, engine=e.meta, rows={})
    require(meta == out["meta"])

    def tokens(prompt):
        x = tok(prompt, add_special_tokens=False, return_tensors="pt")
        x.pop("token_type_ids", None)
        return x.to("cuda:0")

    with torch.inference_mode():
        for i, (k, prompt) in enumerate(sorted(prompts.items())):
            if k in out["rows"]:
                continue
            raw = e.p.apply_chat_template([{"role": "user", "content": prompt}],
                                          tools=TOOLS, tokenize=False,
                                          enable_thinking=False, add_generation_prompt=True)
            x, y = tokens(raw), tokens(raw+PREFIX)
            for a, ident in zip("ABC", ids):
                require(tok.encode(raw+PREFIX+a, add_special_tokens=False) ==
                        y.input_ids[0].tolist()+[ident])
            start = perf_counter()
            n = int(x.input_ids.shape[1])
            z = e.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                 max_new_tokens=40)[0, n:].tolist()
            decoded = tok.decode(z, skip_special_tokens=False)
            logits = e.model(**y, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            scores = logits[ids].tolist()
            out["rows"][k] = dict(greedy=parse(decoded), raw=decoded, top=int(logits.argmax()),
                                  constrained="ABC"[scores.index(max(scores))], scores=scores,
                                  tokens=n, generated=len(z), seconds=perf_counter()-start)
            if i % 10 == 0:
                print(i+1, len(prompts), flush=True)
                save(dest, out)
    save(dest, out)
    print("done", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "jobs", "dest"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
