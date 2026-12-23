"""Six observations per window. Keep visual readout and temporal aggregation separate."""

from math import ceil, isfinite
from transfer_prompts import rotations
from relations import contact_margins


def strict_question(domain):
    subject = {"object": "人正在操作的同一件物品", "bowling": "运动员正在投的同一颗保龄球"}[domain]
    return rotations(
        "六张图按时间先后排列，请追踪" + subject + "。",
        "这段中间发生过一次放手吗？按顺序查两条证据：较早一张手确实拿着它，较晚一张它已离开手独立飞行、滚动或掉落。抛起后接住也算发生。第一张就已离手且没有新一次释放不算。别把摆臂、遮挡、消失或其他物体误认成放手。",
        [
            "先拿着，后来明确离手。",
            "没有这个转变，例如一直拿着或一直已离手。",
            "证据不足，无法核实。",
        ],
    )


def margin(y):
    if len(y) != 3 or not all(isfinite(t) for t in y):
        raise ValueError("Expected Y,N,U")
    return y[0] - max(y[1:])


def strongest(a, b):
    """Best ordered pair, weakest of two witnesses. First pair wins exact ties."""
    if len(a) != len(b) or len(a) < 2 or not all(isfinite(t) for v in (a, b) for t in v):
        raise ValueError("Two aligned sequences required")
    best = None
    peak = 0
    for j in range(1, len(a)):
        v = min(a[peak], b[j])
        if best is None or v > best[0]:
            best = v, peak, j
        if a[j] > a[peak]:
            peak = j
    return best


def evidence(logits):
    if len(logits) != 6:
        raise ValueError("Six observations required")
    c, f = zip(*(contact_margins(row) for row in logits))
    m = [row[0] - row[1] for row in logits]
    ordered = strongest(c, f)[0]
    backward = strongest(f, c)[0]
    return dict(
        last=f[-1],
        ends=min(c[0], f[-1]),
        peak=max(f),
        unordered=max(ordered, backward),
        reverse=backward,
        ordered=ordered,
        drop=max(m[i] - m[j] for i in range(6) for j in range(i + 1, 6)),
    )


def threshold(positive_scores, recall):
    if not positive_scores or not 0 < recall <= 1 or not all(isfinite(x) for x in positive_scores):
        raise ValueError("Finite calibration positives and recall in (0,1] required")
    return sorted(positive_scores, reverse=True)[ceil(len(positive_scores) * recall) - 1]
