"""Same tool names and task texts, serialized with a JSON prefix. No execution or writes."""
import argparse
from pathlib import Path
import re
from contact_track import read, require, save
from evidence_glm import Engine, sha

PREFIX = '{"tool":"'


def parse(raw, names):
    raw = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    m = re.fullmatch(r'\{\s*"tool"\s*:\s*"([a-z_]+)"\s*\}', raw)
    if m and m[1] in names:
        return m[1]


def run(model, jobs, dest, spec):
    prompts = read(jobs)
    require(all(sha(v.encode()) == k for k, v in prompts.items()))
    e = Engine(model)
    e.t.backends.cuda.matmul.allow_tf32 = False
    opts = read(spec)
    meta = dict(code=sha(Path(__file__).read_bytes()), tasks=sha(jobs.read_bytes()),
                spec=sha(spec.read_bytes()), config=e.meta["config"], template=e.meta["template"])
    out = read(dest) if dest.exists() else dict(meta=meta, engine=e.meta, rows={})
    require(meta == out["meta"])
    with e.t.inference_mode():
        for i, (k, q) in enumerate(sorted(prompts.items())):
            if k in out["rows"]:
                continue
            choices = []
            for flip in (False, True):
                tools = opts[:]
                if flip:
                    tools[:2] = tools[:2][::-1]
                body = q+"\n"+"\n".join(n+" 表示"+d for n, d in tools)
                body += '\n只返回一个含 tool 键的 JSON 对象，值为上面的英文工具名。不要解释。'
                raw = e.p.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                              enable_thinking=False, add_generation_prompt=True)+PREFIX
                x = e.p.tokenizer(raw, add_special_tokens=False, return_tensors="pt")
                x.pop("token_type_ids", None)
                x = x.to("cuda:0")
                n = int(x.input_ids.shape[1])
                ids = e.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                       max_new_tokens=20)[0, n:].tolist()
                decoded = PREFIX+e.p.tokenizer.decode(ids, skip_special_tokens=False)
                choices.append(dict(raw=decoded, name=parse(decoded, dict(opts)), generated=len(ids), tokens=n))
            out["rows"][k] = choices
            save(dest, out)
            if i % 5 == 0:
                print(i+1, len(prompts), flush=True)
    print("done", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "jobs", "dest", "spec"):
        cli.add_argument(n, type=Path)
    run(**vars(cli.parse_args()))
