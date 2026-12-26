"""One pass per frame or one six-image pass for two competing objects and an abstention."""
from math import isfinite
from transfer_prompts import rotations
from release_paths import read_votes


def prompt(kind, pair):
    a, b = pair
    if not a or not b or a == b:
        raise ValueError("Two distinct noun phrases required")
    if kind == "holding":
        return rotations("只判断这一张画面。", "画面中的手明确拿着哪件物品？",
                         [a, b, "两件都没有、都拿着或无法确认。"])
    if kind == "actor":
        return rotations("六张照片按时间顺序排列。",
                         "手主要拿着或移动过哪件物品？仅判断操作对象，无需判断是否离手。",
                         [a, b, "没有或无法确认。"])
    if kind != "contest":
        raise ValueError("Unrecognized query")
    return rotations("六张照片按时间顺序排列。",
                     "哪件物品先被手拿着，随后看得见它离开手独自下落或落到别处？"
                     "只拿着、被遮挡、从一开始就在桌上都不算。只在看清前后两种状态时选物品。",
                     [a, b, "两件都没有明确证据。"])


def decode(abc, swapped=False):
    votes = read_votes(abc)
    a, b, none = votes["scores"]
    chosen = votes["logits"]
    if swapped:
        a, b = b, a
    return dict(choice=(chosen ^ int(swapped)) if chosen in (0, 1) else None,
                margins=[a-max(b, none), b-max(a, none)], preference=a-b)


def assign(early, tail_score, cutoff):
    """Four one-image judgements plus the frozen two-image release gate."""
    if len(early) != 4 or not isfinite(tail_score) or not isfinite(cutoff):
        raise ValueError("Four early observations and a finite gate required")
    if any(len(r["margins"]) != 2 or not all(isfinite(x) for x in r["margins"]) for r in early):
        raise ValueError("Expected two finite margins for each frame")
    a, b = (max(row["margins"][j] for row in early) for j in (0, 1))
    if tail_score < cutoff or max(a, b) <= 0 or a == b:
        return None
    return int(b > a)
