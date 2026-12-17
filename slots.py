"""Constrained per-field readout. No access to labels or videos."""

from time import perf_counter

from agent import sha
from planner import valid

RULES = """你在做视频数据库查询的语义分析。库中每条记录只跟踪一只手腕，只存手侧以及下面两种首尾净位移方向：
画面方向按原始图像中手腕高度的变化，参考边框。相对方向先把自己的同侧肩膀对齐再看手腕的变化。这是两个独立字段，一个向上时另一个可能向下。
只提取用户明确要求的条件。未提及、被忽略、怎样都行的条件都填无，不要用另一种方向补全。"""
SPECS = {
    "support": (
        "仅判断能否完整执行。可执行的查询指定了至少一种明确参照下的手腕方向，允许不限手侧或指定左或右，多个条件取交集。须拒绝参照含糊、其他部位或参照、两手同时、静态位置、轨迹过程、排序、计数或多条件取并集。选可或拒。",
        {"可": "yes", "拒": "no"},
    ),
    "screen": (
        "只问用户是否要求手腕在原始画面本身上移或下移？忽略所有相对肩部的条件。选上、下、无。若只要求相对肩的移动，选无。",
        {"上": "U", "下": "D", "无": "any"},
    ),
    "body": (
        "只问用户是否要求手腕相对于同侧肩部上移或下移？忽略所有画面条件。选上、下、无。若只要求相对原片的移动，选无。",
        {"上": "U", "下": "D", "无": "any"},
    ),
    "side": (
        "用户明确限定了哪一侧的手腕？选左、右、无。未限制哪一只手时选无。",
        {"左": "left", "右": "right", "无": "any"},
    ),
}


def prompts(p, q):
    if not isinstance(q, str) or not q.strip() or len(q) > 512 or "<|" in q:
        raise ValueError("Expected short plain text query")
    out = []
    for spec, opts in SPECS.values():
        msg = RULES + "\n用户的原始请求：「" + q + "」\n" + spec + " 只输出一个汉字。"
        out.append(
            p.apply_chat_template(
                [dict(role="user", content=msg)],
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            + "<|begin_of_box|>"
        )
    return out


def combine(labels):
    f = {k: labels[k] for k in ("screen", "body", "side")}
    if labels["support"] == "no" or not valid(f):
        return "reject", None
    return "search", f


def predict(engine, q):
    p, t = engine.p, engine.t
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = perf_counter()
    texts = prompts(p, q)
    tk = p.tokenizer
    old = tk.padding_side
    tk.padding_side = "left"
    try:
        x = tk(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    finally:
        tk.padding_side = old
    x.pop("token_type_ids", None)
    end = tk.convert_tokens_to_ids("<|begin_of_box|>")
    if not (x["input_ids"][:, -1] == end).all() or not (x["attention_mask"][:, -1] == 1).all():
        raise ValueError("Expected all four rows to end in GLM's answer prefix")
    digest = sha(x["input_ids"].numpy().tobytes() + x["attention_mask"].numpy().tobytes())
    lengths = x["attention_mask"].sum(1).tolist()
    with t.inference_mode():
        values = (
            engine.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        )
    detail = {}
    for i, (k, (_, options)) in enumerate(SPECS.items()):
        ids = [tk.encode(s, add_special_tokens=False) for s in options]
        if not all(len(row) == 1 for row in ids):
            raise ValueError("Candidate is not a single token")
        scores = values[i, [row[0] for row in ids]].tolist()
        ordered = sorted(scores, reverse=True)
        chosen = list(options)[scores.index(ordered[0])]
        idx = int(values[i].argmax())
        detail[k] = dict(
            choice=options[chosen],
            logits=dict(zip(options, scores)),
            margin=ordered[0] - ordered[1],
            top=tk.decode([idx]),
            top_id=idx,
        )
    status, fields = combine({k: d["choice"] for k, d in detail.items()})
    t.cuda.synchronize()
    return dict(
        question=q,
        status=status,
        fields=fields,
        decisions=detail,
        input_sha=digest,
        prompt=texts,
        lengths=lengths,
        n_in=sum(lengths),
        n_padded=len(texts) * max(lengths),
        n_out=4,
        wall_s=perf_counter() - start,
        peak_mib=t.cuda.max_memory_allocated() / 2**20,
    )
