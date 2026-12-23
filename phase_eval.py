"""Label-blind score matrices are evaluated against separately acquired frame evidence."""

import math


def evidence(frames, last, gap, follow, strict=False, relaxed=False):
    """Two independent predicates. The unknown contact interval does not count as proof."""
    if (
        len(frames) != 4
        or len(follow) != 2
        or any(type(i) is not int for i in (*frames, last, gap, *follow))
        or frames[0] < 0
        or any(b <= a for a, b in zip(frames, frames[1:]))
        or not 0 <= last < gap <= follow[0] <= follow[1]
    ):
        raise ValueError("Invalid evidence or non-monotone source frames")
    a, b = (1, 2) if strict else (0, 3)
    start, end = (gap, follow[1] + 4) if relaxed else follow
    return frames[a] <= last and frames[b] >= gap, frames[0] >= start and frames[-1] <= end


def paired_retrieval(scores, labels):
    """All top ties must be acceptable. Stable lexical order is a separate diagnostic."""
    if not scores or set(scores) != set(labels):
        raise ValueError("Both queries require identical complete candidates")
    for k, v in scores.items():
        if (
            len(v) != 2
            or not all(math.isfinite(x) for x in v)
            or len(labels[k]) != 2
            or all(labels[k])
        ):
            raise ValueError("Expected finite paired scores and mutually exclusive targets")
    picks = []
    correct = []
    stable = []
    second = []
    pair = []
    ties = []
    possible = []
    ranks = []
    for j in range(2):
        ordered = sorted(scores, key=lambda i: (-scores[i][j], i))
        best = ordered[0]
        tied = [i for i in ordered if scores[i][j] == scores[best][j]]
        good = [i for i in ordered if labels[i][j]]
        other = [i for i in ordered if labels[i][1 - j]]
        possible.append(bool(good))
        correct.append(all(labels[i][j] for i in tied))
        ties.append(len(tied) > 1)
        stable.append(labels[best][j])
        ranks.append(next((r for r, i in enumerate(ordered, 1) if labels[i][j]), 0))
        # Worst-case placement within ties, including those at the top-two cut.
        second.append(
            bool(good)
            and sum(not labels[i][j] and scores[i][j] >= scores[good[0]][j] for i in ordered) < 2
        )
        pair.append(bool(good and other and scores[good[0]][j] > scores[other[0]][j]))
        picks.append(best)
    return dict(
        release=int(correct[0]),
        follow=int(correct[1]),
        both=int(all(correct)),
        stable=int(all(stable)),
        possible=int(all(possible)),
        top2=int(all(second)),
        changed=int(picks[0] != picks[1]),
        wrong_change=int(picks[0] != picks[1] and not all(correct)),
        prefer=int(all(pair)),
        ties=sum(ties),
        pick0=picks[0],
        pick1=picks[1],
        rank0=ranks[0],
        rank1=ranks[1],
    )


def paired_delta(trials, reference):
    if set(trials) != set(reference) or not trials:
        raise ValueError("Only paired comparisons")
    return {
        k: sorted(u for u in trials if trials[u]["both"] == a and reference[u]["both"] == b)
        for k, a, b in [("won", 1, 0), ("lost", 0, 1), ("both", 1, 1), ("neither", 0, 0)]
    }


def rotation_readout(rows, candidates):
    """Undo four cyclic rotations before averaging option logits for the same clip."""
    if len(set(candidates)) != 4 or len(rows) != 4:
        raise ValueError("Four views and rotations required")
    by_id = {i: [] for i in candidates}
    for j, (ids, values) in enumerate(rows):
        if (
            list(ids) != list(candidates[j:]) + list(candidates[:j])
            or len(values) != 4
            or not all(math.isfinite(x) for x in values)
        ):
            raise ValueError("Missing, reordered or malformed rotation")
        for uid, s in zip(ids, values):
            by_id[uid].append(s)
    return {u: sum(values) / 4 for u, values in by_id.items()}


def phase_counts(rows):
    keys = (
        "release",
        "follow",
        "both",
        "top2",
        "changed",
        "wrong_change",
        "prefer",
        "ties",
        "stable",
        "possible",
    )
    return {k: sum(int(r[k]) for r in rows) for k in keys}
