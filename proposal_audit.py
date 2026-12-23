"""Separate proposal coverage, reranking and boundary refinement on an ordered clip.

The reader consumes precomputed triples (held, separated, unknown). References
only enter scoring. Returned frame numbers are inclusive, starting from zero.
"""
from math import isfinite

from release_location import locate
from temporal_veto import evidence
from transfer_replay import best_gap, combine, contact_drop, evidence as timing


def proposals(wrist_height):
    """Three peaks of normalized wrist minus hip y. Missing measurements are None."""
    n = len(wrist_height)
    if n < 40 or any(v is not None and not isfinite(v) for v in wrist_height):
        raise ValueError("Need at least 40 finite or missing wrist samples")
    candidates = range(6, n - 6)
    order = sorted(
        (i for i in candidates if wrist_height[i] is not None),
        key=lambda i: (-wrist_height[i], i),
    )
    centers = []
    for t in order + sorted(candidates, key=lambda i: (abs(2 * i - n + 1), i)):
        if all(abs(t - p) >= 9 for p in centers):
            centers.append(t)
        if len(centers) == 3:
            break
    if len(centers) < 3:
        raise ValueError("Suppression left fewer than three proposals")
    return centers


def indices(centers):
    if (
        len(centers) != 3
        or any(type(t) is not int or t < 6 for t in centers)
        or any(abs(t - p) < 9 for j, t in enumerate(centers) for p in centers[:j])
    ):
        raise ValueError("Expected three centers, at least 9 frames apart")
    return [[t + j for j in (-6, -3, -1, 1, 3, 6)] for t in centers]


def rank(centers, read):
    """Look up each distinct requested image once. Ties preserve the proposal order."""
    views = indices(centers)
    seen = {i: tuple(read(i)) for i in sorted(set(sum(views, [])))}
    sequences = [[seen[t] for t in frames] for frames in views]
    locations = [locate(ix, s) for ix, s in zip(views, sequences)]
    scores = {
        "cv": [3, 2, 1],
        "direction": [x["score"] for x in locations],
        "last": [evidence(s)["last"] for s in sequences],
    }
    contrast = [[c - f for c, f, _ in s] for s in sequences]
    scores["range"] = [max(x) - min(x) for x in contrast]
    scores["fusion"] = combine(scores["cv"], scores["direction"])
    results = {}
    for method, values in scores.items():
        j = max(range(len(values)), key=values.__getitem__)
        t = centers[j]
        results[method] = dict(
            candidate=j,
            scores=values,
            interval=[t - 3, t + 3],
            adjacent=locations[j]["pair"] if method != "cv" else None,
        )
    return dict(methods=results, unique=len(seen), frames=views)


def audit(centers, reference):
    """Measure the best possible rerank of the three unmodified peak intervals."""
    indices(centers)
    outcomes = [timing([t - 3, t + 3], reference)["bracket"] for t in centers]
    return dict(
        first=outcomes[0],
        covered=any(outcomes),
        recoverable=not outcomes[0] and any(outcomes),
        missed=not any(outcomes),
    )


def reread(frames, read, choose_gap):
    """4+2 lookups on one 28-frame window. The selector sees only the first four states."""
    if (
        len(frames) != 4
        or any(type(i) is not int or i < 0 for i in frames)
        or any(y - x != 9 for x, y in zip(frames, frames[1:]))
    ):
        raise ValueError("Four display frames with stride 9 required")
    values = {i: tuple(read(i)) for i in frames}
    j = choose_gap(tuple(values.values()))
    if type(j) is not int or j not in range(3):
        raise ValueError("Select exactly one of the three intervals")
    for offset in (3, 6):
        i = frames[j] + offset
        values[i] = tuple(read(i))
    ix = sorted(values)
    return dict(frames=ix, selected=j, **locate(ix, [values[t] for t in ix]))


def relation_gap(states):
    """Spend the two extra reads where held minus separated drops most."""
    return best_gap(contact_drop(states))


def search(n, read, choose_gap=relation_gap):
    """Search a clip at stride 9, sharing single-image observations across windows.

    read(i) must return the same independent observation across contexts. A hit
    in the cache does not reveal any scores to the selector ahead of its turn.
    """
    if type(n) is not int or n < 28:
        raise ValueError("Need at least one complete 28-frame window")
    starts = list(range(0, n - 27, 9))
    if starts[-1] != n - 28:
        starts.append(n - 28)
    cache = {}

    def lookup(i):
        if i not in cache:
            cache[i] = tuple(read(i))
        return cache[i]

    windows = []
    for start in starts:
        frames = [start + offset for offset in (0, 9, 18, 27)]
        result = reread(frames, lookup, choose_gap)
        windows.append(dict(start=start, **result))
    winner = max(windows, key=lambda row: row["score"])
    i, j = winner["pair"]
    c, f, u = cache[i]
    x, y, z = cache[j]
    return dict(
        winner=winner,
        windows=windows,
        reads=6 * len(windows),
        unique=len(cache),
        state_support=c > max(f, u) and y > max(x, z),
    )


def assess_search(result, reference):
    """Report width sensitivity separately from the predeclared 8-frame limit."""
    pair = result["winner"]["pair"]
    return dict(
        **timing(pair, reference),
        span=pair[1] - pair[0],
        bracket_at_nine=timing(pair, reference, span=9)["bracket"],
        reachable=any(
            timing([a, b], reference)["bracket"]
            for row in result["windows"]
            for a, b in zip(row["frames"], row["frames"][1:])
        ),
    )
