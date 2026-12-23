"""Readout and intervention tests for six sampled images of a hand-held object.

All indices refer to the six samples in their original order. Use the same
image inputs and frozen model in each condition. No video metadata is needed.
"""
from math import isfinite

from relations import undo_positions
from temporal_veto import margin
from transfer_prompts import rotations


ORDERS = {
    "parts": ((0, 1), (2, 3), (4, 5)),
    "swap": ((1, 0), (3, 2), (5, 4)),
    "split": ((0, 3), (1, 4), (2, 5)),
    "split_back": ((3, 0), (4, 1), (5, 2)),
    "witness": ((0, 1, 2, 3, 4, 5),),
    "middle": ((0, 4, 3, 2, 1, 5),),
    "lastcopy": ((5, 5, 5, 5, 5, 5),),
}


def question(method):
    if len(ORDERS[method]) == 1:
        return rotations(
            "六张画面按给定顺序展示。",
            "检查手里原先操作的同一件物品。能否指出一幅手确实持有，随后至少一幅物体清楚可见并独立飞行、滚动或坠落？被遮住、消失、换手或放到桌上不算。离手后接住也算。",
            [
                "有，先持有，后明确独立运动。",
                "没有，一直持有，或从开始就已经离手。",
                "缺少证据或无法确认是同一物体。",
            ],
        )
    return rotations(
        "只比较两幅图中手里原先操作的同一件物品。",
        "按给出的次序，第一张手还拿着它，第二张同一物体已经脱离手并清晰可见吗？物体消失、被遮挡或仅仅挥手都不能当作离手。",
        ["第一张拿着，第二张可见且脱手。", "两张没有这种变化。", "无法核实同一物体或接触状态。"],
    )


def read(method, raw):
    """One 3x3 array of A/B/C logits per group in ORDERS[method]."""
    if len(raw) != len(ORDERS[method]) or any(len(m) != 3 for m in raw):
        raise ValueError("One three-rotation matrix per group required")
    return tuple(margin(undo_positions(m)) for m in raw)


def summed_margins(method, raw):
    """Sensitivity check only. Work at 3x scale to avoid dividing before subtraction.

    Recompute calibration in the same units. Do not mix with read() outputs.
    """
    read(method, raw)
    totals = []
    for a, b, c in raw:
        yes = a[0] + b[2] + c[1]
        no = a[1] + b[0] + c[2]
        unknown = a[2] + b[1] + c[0]
        totals.append(yes - max(no, unknown))
    return tuple(totals)


def scores(groups):
    """Only the primary seven scores are single-budget. Contrast costs twice as much."""
    if not groups:
        raise ValueError("No observations")
    for key, xs in groups.items():
        if len(xs) != len(ORDERS[key]) or not all(isfinite(x) for x in xs):
            raise ValueError("Check group count and numeric scores")
    result = {k: max(v) for k, v in groups.items()}
    for fwd, back in (("parts", "swap"), ("split", "split_back"), ("witness", "middle")):
        if fwd in groups and back in groups:
            result[fwd + "_diff"] = result[fwd] - result[back]
            result[fwd + "_peakdiff"] = max(x - y for x, y in zip(groups[fwd], groups[back]))
            result[fwd + "_mean"] = (result[fwd] + result[back]) / 2
    return result


def calibrate(positive_scores, keep=43):
    """Pass scores >= the keep-th largest. Ties may retain more than keep."""
    if type(keep) is not int or not 1 <= keep <= len(positive_scores):
        raise ValueError("Check the number of calibration positives to retain")
    if not all(isfinite(v) for v in positive_scores):
        raise ValueError("Non-finite calibration score")
    return sorted(positive_scores, reverse=True)[keep - 1]


def compare(base, target, cut, target_cut=None):
    """Aligned scalar scores from one class. A gain on negatives is a new false alarm."""
    if target_cut is None:
        target_cut = cut
    if not base or base.keys() != target.keys():
        raise ValueError("Expected exactly the same nonempty set of item IDs")
    if not all(isfinite(x) for x in (cut, target_cut, *base.values(), *target.values())):
        raise ValueError("Finite scores and cutoffs required")
    old = {k for k, v in base.items() if v >= cut}
    new = {k for k, v in target.items() if v >= target_cut}
    return dict(n=len(base), base=len(old), target=len(new), gain=len(new - old),
                loss=len(old - new), stronger=sum(target[k] > v + 1e-6 for k, v in base.items()))
