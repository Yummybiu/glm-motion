"""Generate the image-independent part of the prompts used for release retrieval.
Use RGB frames in display order resized to 280 x 168; see phase_glm for model input.
"""

from phase_glm import prompts, BOX
from relations import undo_positions


def rotations(prefix, question, options):
    n = len(options)
    if n not in (3, 6):
        raise ValueError("Expected three or six options")
    instruction = "只输出 A、B 或 C。" if n == 3 else "只输出 A、B、C、D、E 或 F。"
    return [
        (
            prefix,
            question
            + "".join(c + "=" + s for c, s in zip("ABCDEF", options[r:] + options[:r]))
            + instruction,
        )
        for r in range(n)
    ]


def state(domain):
    if domain == "bowling":
        return prompts()
    if domain != "object":
        raise ValueError("Unsupported subject")
    return rotations(
        "只检查人正在操作的那件物品。",
        "忽略画面里的其他物体、图标和倒影。就这张照片能确认什么？",
        [
            "物品仍在手中，或手正贴着这件物品。",
            "物品已脱手，在空中或落在别处。",
            "看不清物品或手与物品的关系，无法判断。",
        ],
    )


def pick(domain, frames):
    if (
        frames not in (4, 7)
        or (domain == "object" and frames != 4)
        or domain not in ("bowling", "object")
    ):
        raise ValueError("Expected four or seven initial bowling views or four object views")
    subject = "正在投的保龄球" if domain == "bowling" else "手中的物品"
    return rotations(
        "以下是同一录像按时间顺序等间隔抽取的画面。",
        "只允许补看一段。要核实"
        + subject
        + "究竟有没有离手，应优先回看哪两个相邻画面之间的过程？找最可能出现从握住到放开的间隙。按从左到右、从早到晚给画面编号。",
        [f"第{j+1}张到第{j+2}张。" for j in range(frames - 1)],
    )


def event(domain):
    if domain == "object":
        return rotations(
            "以下画面来自同一段视频，已按先后顺序排列。",
            "判断原来拿着或要抛掷的物品是否真的脱手。投出或落下后物品能独立运动算脱手。假投后还握着不算脱手。仅仅被挡住、模糊或移出画面不能证明脱手。看手与同一件物品的关系。",
            ["有证据表明物品已脱手。", "没有脱手，仍拿着或假投后又拿回来。", "画面不足以判定。"],
        )
    if domain == "bowling":
        return rotations(
            "同一次保龄球录像的一小段，画面从左到右按时间顺序排列。",
            "只问这段时间内有没有发生从手还握着球到球脱手并独立滚动的转变。如果一直持球，或第一张球就已经脱手，都不能算本段发生出手。不要凭摆臂、遮挡或球出画猜测。忽略旁人和其他球。",
            ["这段内发生了从持球到脱手。", "这段内没有发生此转变。", "画面不足以判定。"],
        )
    raise ValueError("Unsupported subject")


def body_control():
    return rotations(
        "只检查正在投球的运动员的身体姿势。",
        "忽略球的位置、其他人和广告。就这张照片能确认什么？",
        [
            "运动员身体基本直立。",
            "运动员身体明显前倾或弯腰。",
            "看不清运动员的身体姿势，无法判断。",
        ],
    )


def read_rotations(model, processor, images, templates):
    """Return semantic logits for one multi-image task or one frame."""
    return _read_batch(model, processor, [images], templates)[0]


def read_states(model, processor, photos, domain="bowling"):
    """One independent frame per task. Match the pilot's 4 tasks x 3 rotations."""
    if not 1 <= len(photos) <= 4:
        raise ValueError("Supply one to four images per batch")
    return _read_batch(model, processor, [[im] for im in photos], state(domain))


def _read_batch(model, processor, groups, templates):
    """Equal-size independent inputs. Do not mix frames between task rotations."""
    import torch
    from PIL import Image

    if (
        model.training
        or not groups
        or not groups[0]
        or len(templates) not in (3, 6)
        or any(len(g) != len(groups[0]) for g in groups)
    ):
        raise ValueError("Use an eval-mode model, non-empty image list and all option rotations")
    photos = [
        [im.convert("RGB").resize((280, 168), Image.Resampling.BICUBIC) for im in group]
        for group in groups
    ]
    enc = lambda s: processor.tokenizer.encode(s, add_special_tokens=False)
    letters = [enc(c) for c in "ABCDEF"[: len(templates)]]
    box = enc(BOX)
    if any(len(x) != 1 for x in [box, *letters]) or len({x[0] for x in letters}) != len(letters):
        raise ValueError("Expected single-token letters and answer prefix")
    ids = [x[0] for x in letters]
    prompts0 = []
    for prefix, suffix in templates:
        content = (
            [dict(type="text", text=prefix)]
            + [dict(type="image") for _ in photos[0]]
            + [dict(type="text", text=suffix)]
        )
        prompts0.append(
            processor.apply_chat_template(
                [dict(role="user", content=content)],
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            + BOX
        )
    raw = [[] for _ in photos]
    with torch.inference_mode():
        for start in range(0, len(prompts0), 3):
            chunk = prompts0[start : start + 3]
            inputs = processor(
                text=chunk * len(photos),
                images=[img for group in photos for _ in chunk for img in group],
                padding=True,
                return_tensors="pt",
            )
            inputs.pop("token_type_ids", None)
            tokens = (inputs.input_ids == processor.image_token_id).sum(1).tolist()
            if (
                tokens != [60 * len(photos[0])] * (len(photos) * len(chunk))
                or not (inputs.input_ids[:, -1] == box[0]).all()
            ):
                raise ValueError("Check template and visual token budget")
            scores = model(
                **inputs.to(model.device), use_cache=False, logits_to_keep=2
            ).logits.float()
            rows = scores[:, -1, ids].tolist()
            for i, part in enumerate(raw):
                part.extend(rows[i * len(chunk) : (i + 1) * len(chunk)])
    return [undo_positions(part) for part in raw]
