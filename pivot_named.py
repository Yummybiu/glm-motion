"""Post-hoc control for arbitrary letter codes. Minimal named, read-only tools."""
from pathlib import Path
import argparse
import re
from time import perf_counter
from contact_track import read, require, save
from evidence_glm import Engine, sha

TOOLS = {
    "first_attempt": "检索已指定孔位最早一次装配尝试，装错或返工也保留。",
    "first_accepted": "找该孔首次通过检查的正确回装，排除装错。",
    "clarify_scope": "请求澄清。工单没有明确要首个尝试还是首个合格，或指令超出这两种检索条件。"}
EXTRA = {
    "attempt": (
        "过程追责，麻烦从第一次试着往回上螺帽那儿给我看，哪怕没拧到位。",
        "想看师傅第一回碰这儿的回装过程，先别拿质检单筛。",
        "我只查从哪一回开始动手装的。返修之前的也留着。",
        "帮我倒回装配刚开始的那一回，过没过关都放。",
        "第一回试装正好是我要找的，瑕疵品算数。",
        "回放首次装配录像，质检结论是啥我都要看。"),
    "accepted": (
        "我要的是头一条达标记录，不合规的都拿掉。",
        "现场查验，只调第一条质检放行的回装。",
        "请定位最先装妥而且确认无误的那段。",
        "只查最初过关那次，前面几回不算。",
        "按时间排，挑第一条有检验放行记录的回装片。",
        "我要最早一次装配无误的凭证，试装失败的不要。"),
    "clarify": (
        "把前两次并排给我。",
        "这颗销子最后有返工吗？",
        "看这里的首次拆卸。",
        "给我第二次过检的录像。",
        "想看看装这颗螺母的过程。",
        "帮忙查一下为什么没装对。")}


def task(question):
    return "你是录像检索助手，孔位已指定。只根据原文调用一个工具，不能自行增加检索条件。工单原文「"+question+"」"


def parse(raw):
    clean = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>\s*)+$", "", raw.strip()).strip()
    if clean.count("<tool_call>") != 1:
        return None
    m = re.fullmatch(r"<tool_call>\s*([a-z_]+)\s*</tool_call>", clean[clean.index("<tool_call>"):])
    return m[1] if m and m[1] in TOOLS else None


def prepare(path):
    from pivot_tasks import LANG
    data = {sha(task(q).encode()): task(q) for g in (LANG, EXTRA) for qs in g.values() for q in qs}
    require(len(data) == 36)
    save(path, data)


def run(model, jobs, dest):
    prompts = read(jobs)
    require(all(sha(v.encode()) == k for k, v in prompts.items()))
    e = Engine(model)
    e.t.backends.cuda.matmul.allow_tf32 = False
    meta = dict(code=sha(Path(__file__).read_bytes()), tasks=sha(jobs.read_bytes()),
                config=e.meta["config"], template=e.meta["template"])
    out = read(dest) if dest.exists() else dict(meta=meta, engine=e.meta, rows={})
    require(meta == out["meta"])
    with e.t.inference_mode():
        for i, (k, q) in enumerate(sorted(prompts.items())):
            if k in out["rows"]:
                continue
            choices = []
            for flip in (False, True):
                tools = [{"type": "function", "function": {"name": n, "description": d,
                          "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
                         for n, d in TOOLS.items()]
                if flip:
                    tools[:2] = tools[:2][::-1]
                raw = e.p.apply_chat_template([{"role": "user", "content": q}], tools=tools,
                                              tokenize=False, enable_thinking=False,
                                              add_generation_prompt=True)
                x = e.p.tokenizer(raw, add_special_tokens=False, return_tensors="pt")
                x.pop("token_type_ids", None)
                x = x.to("cuda:0")
                start = perf_counter()
                n = int(x.input_ids.shape[1])
                ids = e.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                       max_new_tokens=64)[0, n:].tolist()
                decoded = e.p.tokenizer.decode(ids, skip_special_tokens=False)
                choices.append(dict(raw=decoded, name=parse(decoded), seconds=perf_counter()-start,
                                    generated=len(ids), tokens=n))
            out["rows"][k] = choices
            save(dest, out)
            if i % 5 == 0:
                print(i+1, len(prompts), flush=True)
    print("done", len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--dest", type=Path)
    args = cli.parse_args()
    if args.model is not None:
        require(args.dest is not None)
        run(**vars(args))
    else:
        prepare(args.jobs)
