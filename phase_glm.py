"""Frozen GLM readout from PIL images. No labels, candidate IDs or source times required.

The caller owns model loading and caching. Use the native processor, a left-padded
tokenizer and an eval-mode Glm4vForConditionalGeneration model on a single device.
"""

from hashlib import sha256

from relations import undo_positions

QUESTIONS = (
    "找出保龄球出手的过程。开头手还贴着球，随后手与球分开，球被送上球道。",
    "找出保龄球出手后的收势。开头球就已离手，随后沿球道滚远，球员仍前倾保持投球后的姿势。",
)
STATES = (
    "手中仍有球，或手正贴着真实的球。",
    "真实的球已脱手，在前方球道上。",
    "看不清真实的球或手球关系，无法判断。",
)
BOX = "<|begin_of_box|>"


def prompts(question=None):
    """Two yes/no rotations for a phase query, three state rotations otherwise."""
    if question is not None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a non-empty retrieval question")
        return [
            (
                "下面是同一个保龄球片段的四帧画面，按给出的顺序判断。",
                "检索要求：“"
                + question
                + "”判断这段画面本身是否符合该要求。"
                + choice
                + "只输出 A 或 B。",
            )
            for choice in ("A=符合，B=不符合。", "A=不符合，B=符合。")
        ]
    rows = []
    for i in range(3):
        labels = STATES[i:] + STATES[:i]
        rows.append(
            (
                "只检查运动员正在投的那一颗保龄球。",
                "忽略画面上的广告、示意球、商标和倒影。就这张照片能确认什么？"
                + "".join(letter + "=" + text for letter, text in zip("ABC", labels))
                + "只输出 A、B 或 C。",
            )
        )
    return rows


def prepare(processor, images, question=None):
    """Return inputs and provenance. Same question type requires the same image count."""
    from PIL import Image

    expected = 1 if question is None else 4
    if len(images) != expected:
        raise ValueError("Use one frame for states or four ordered frames for a phase query")
    inputs = [im.convert("RGB").resize((280, 168), Image.Resampling.BICUBIC) for im in images]
    strings = []
    for prefix, suffix in prompts(question):
        content = (
            [dict(type="text", text=prefix)]
            + [dict(type="image") for _ in inputs]
            + [dict(type="text", text=suffix)]
        )
        header = processor.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        strings.append(header + BOX)
    batch = processor(
        text=strings, images=inputs * len(strings), padding=True, return_tensors="pt"
    )
    batch.pop("token_type_ids", None)
    enc = lambda s: processor.tokenizer.encode(s, add_special_tokens=False)
    letters = [enc(s) for s in "ABC"[: len(strings)]]
    box = enc(BOX)
    if any(len(x) != 1 for x in [box, *letters]) or len(set(x[0] for x in letters)) != len(
        letters
    ):
        raise ValueError("Expected distinct single-token answer letters and a single box prefix")
    tokens = (batch.input_ids == processor.image_token_id).sum(1).tolist()
    if not (batch.input_ids[:, -1] == box[0]).all() or tokens != [expected * 60] * len(strings):
        raise ValueError("Unexpected box location or image token budget")
    meta = dict(
        ids=[x[0] for x in letters],
        box=box[0],
        visual=tokens,
        text_and_image=batch.attention_mask.sum(1).tolist(),
        prompts=[sha256(s.encode()).hexdigest()[:16] for s in strings],
    )
    return batch, meta


def read_options(model, processor, images, question=None):
    """Return raw rotated logits and readout diagnostics. No free generation or optimization."""
    import torch

    if model.training:
        raise ValueError("Call model.eval() first")
    batch, meta = prepare(processor, images, question)
    with torch.inference_mode():
        logits = model(**batch.to(model.device), use_cache=False, logits_to_keep=2).logits.float()
        raw = logits[:, -1, meta["ids"]].tolist()
        meta["natural_first"] = logits[:, -2].argmax(-1).tolist()
        meta["next"] = logits[:, -1].argmax(-1).tolist()
    if len(raw) != len(meta["ids"]):
        raise ValueError("Incomplete answer rotations")
    decoded = undo_positions(raw)
    return dict(raw=raw, decoded=decoded, margin=decoded[0] - decoded[1], meta=meta)
