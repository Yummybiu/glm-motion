"""Offline phase retrieval from cached logits. Read JSONL on stdin or run the toy check."""

import argparse
import json
import sys
from math import isfinite

from phase_eval import evidence, paired_retrieval, phase_counts
from progression import transition_score
from relations import undo_positions, frame_interventions


def candidate_scores(rotations, method, order="normal"):
    """Each time point has three ABC logit triples, ordered CFU, FUC, UCF."""
    if len(rotations) != 4 or any(len(grid) != 3 for grid in rotations):
        raise ValueError("Expect four frames with all three answer mappings")
    margins = []
    for grid in rotations:
        contact, separate, _ = undo_positions(grid)
        margins.append(contact - separate)
    return transition_score(frame_interventions(margins)[order], method)


def ball_low(first, second):
    """Fixed camera prior. Image x increases to the right, y downwards."""
    for center in (first, second):
        if center is not None and (
            len(center) < 2 or not all(isfinite(x) and x >= 0 for x in center[:2])
        ):
            raise ValueError("Supply pixel centers or None for an undetected ball")
    if first is None or second is None:
        return None
    if first[0] < second[0] and first[1] > second[1]:
        return first[1]
    return None


def replay(item, method="middle", order="normal", strict=False, common_follow=False):
    """Only the evaluator sees frame numbers. No target or time enters a candidate scorer."""
    ids = item["windows"]
    if common_follow and set(item["follow_scores"]) != set(ids):
        raise ValueError("Supply the same follow-through score for every candidate")
    if method == "ball" and (not common_follow or order != "normal"):
        raise ValueError("Ball baseline requires shared follow scores and original frame order")
    scores = {}
    available = False
    for key, frames in ids.items():
        if method == "ball":
            center = item["centers"]
            value = ball_low(center[str(frames[1])], center[str(frames[2])])
            available = available or value is not None
            release = -1e6 if value is None else value
        else:
            cache = item["observations"]
            release, follow = candidate_scores([cache[str(i)] for i in frames], method, order)
            available = True
        scores[key] = release, item["follow_scores"][key] if common_follow else follow
    ref = item["reference"]
    labels = {
        key: evidence(frames, ref["last"], ref["gap"], ref["follow"], strict)
        for key, frames in ids.items()
    }
    result = paired_retrieval(scores, labels)
    if not available:
        for key in (
            "release",
            "both",
            "stable",
            "top2",
            "prefer",
            "changed",
            "wrong_change",
            "rank0",
        ):
            result[key] = 0
        result["pick0"] = None
    return result


def toy():
    """Synthetic fixture. All frames prefer 'separate', including before the release."""

    def rotations(x):
        logits = [x, 0, -10]
        return [logits[i:] + logits[:i] for i in range(3)]

    return {
        "windows": {"b": [0, 4, 8, 12], "a": [4, 8, 12, 16], "c": [16, 20, 24, 28]},
        "observations": {
            str(i * 4): rotations(x) for i, x in enumerate([-2, -1, -2, -7, -8, -8, -9, -9])
        },
        "centers": {
            str(i * 4): v
            for i, v in enumerate(
                [None, [30, 35], [31, 70], [45, 55], [49, 44], [57, 36], [62, 32], None]
            )
        },
        "follow_scores": {"b": -1, "a": 0, "c": 2},
        "reference": {"last": 9, "gap": 10, "follow": [13, 32]},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stdin", action="store_true", help="One complete round per JSON line")
    p.add_argument(
        "--strict", action="store_true", help="Middle observations must bracket the transition"
    )
    p.add_argument("--method", choices=("ends", "middle", "contrast", "ball"), default="middle")
    p.add_argument(
        "--common-follow",
        action="store_true",
        help="Use supplied follow scores for both baselines",
    )
    p.add_argument("--order", choices=("normal", "reverse", "still"), default="normal")
    args = p.parse_args()
    events = (json.loads(x) for x in sys.stdin if x.strip()) if args.stdin else [toy()]
    runs = [
        replay(item, args.method, args.order, args.strict, args.common_follow) for item in events
    ]
    if not runs:
        p.error("Empty evaluation file")
    print(
        json.dumps(
            dict(source="stdin" if args.stdin else "synthetic", n=len(runs), **phase_counts(runs))
        )
    )
