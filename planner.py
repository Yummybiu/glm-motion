"""GLM tool call for bounded motion search. Batch input must not contain labels."""

import re
from time import perf_counter

from agent import sha

DOMAIN = {"screen": ("U", "D", "any"), "body": ("U", "D", "any"), "side": ("left", "right", "any")}
DESCS = {
    "screen": "手腕在原画面中，相对画面上边缘的首尾纵向位移方向。",
    "body": "手腕相对同侧肩膀的首尾纵向位移方向。",
    "side": "人物自己的左手或右手，一条索引只对应一只手。",
}
TOOLS = [
    dict(
        type="function",
        function=dict(
            name="search_motion",
            description="按给定条件的交集检索。U 是上移，D 是下移。any 表示此项没有限制。至少指定一个位移方向。",
            parameters=dict(
                type="object",
                properties={
                    k: dict(type="string", description=DESCS[k], enum=list(vals))
                    for k, vals in DOMAIN.items()
                },
                required=list(DOMAIN),
            ),
        ),
    )
]
INSTRUCTION = (
    "把用户的检索请求转换成一次 search_motion 工具调用，三个参数都必须填。只输出调用，不解释。"
    "只支持单只手腕相对画面或同侧肩的首尾净位移方向，以及这些条件的交集。"
    "没有要求的字段填 any，不要推断用户没要求的条件。不能完整表达、参照不明或不属于此任务时只输出 REJECT。"
)
CAP = 128


def valid(fields):
    return (
        isinstance(fields, dict)
        and set(fields) == set(DOMAIN)
        and all(fields[k] in opts for k, opts in DOMAIN.items())
        and (fields["screen"] != "any" or fields["body"] != "any")
    )


def parse_plan(s):
    s = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>)\s*$", "", s).strip()
    if s in ("REJECT", "<|begin_of_box|>REJECT<|end_of_box|>"):
        return "reject", None
    m = re.fullmatch(r"\s*<tool_call>\s*search_motion\s*(.*?)\s*</tool_call>", s, flags=re.S)
    if not m:
        return "invalid", None
    part = m[1]
    opts = {}
    while part:
        item = re.match(
            r'\s*<arg_key>\s*(\w+)\s*</arg_key>\s*<arg_value>\s*("[a-zUD]+"|[a-zUD]+)\s*</arg_value>\s*',
            part,
        )
        if not item or item[1] in opts:
            return "invalid", None
        opts[item[1]] = item[2].strip('"')
        part = part[item.end() :]
    return ("search", opts) if valid(opts) else ("invalid", None)


def plan(engine, q):
    if not isinstance(q, str) or not q.strip() or len(q) > 512 or "<|" in q:
        raise ValueError("Expected a short plain text query")
    p, t = engine.p, engine.t
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    messages = [{"role": "user", "content": INSTRUCTION + "\n用户请求\n" + q}]
    prompt = p.apply_chat_template(
        messages, tokenize=False, tools=TOOLS, enable_thinking=False, add_generation_prompt=True
    )
    x = p(text=prompt, return_tensors="pt")
    x.pop("token_type_ids", None)
    if "image_grid_thw" in x or "pixel_values" in x or "<think></think>" not in prompt:
        raise ValueError("Expected text-only prompt, thinking disabled")
    length = x.input_ids.shape[1]
    h = sha(x.input_ids[0].numpy().tobytes())
    with t.inference_mode():
        y = engine.model.generate(
            **x.to("cuda:0"), max_new_tokens=CAP, use_cache=True, do_sample=False, num_beams=1
        )
        ids = y[0, length:].tolist()
    raw = p.tokenizer.decode(ids, skip_special_tokens=False)
    state, fields = parse_plan(raw)
    t.cuda.synchronize()
    return dict(
        question=q,
        raw=raw,
        status=state,
        fields=fields,
        prompt=prompt,
        input_sha=h,
        n_in=length,
        n_out=len(ids),
        emitted=ids,
        hit_cap=len(ids) == CAP,
        peak_mib=t.cuda.max_memory_allocated() / 2**20,
        wall_s=perf_counter() - t0,
    )
