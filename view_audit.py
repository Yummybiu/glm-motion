"""Reference-aligned diagnostics on cached single-frame scores, not blind retrieval."""
from math import isfinite

from directional_readout import phased_windows, leave_group_threshold
from release_location import locate
from transfer_replay import evidence


def probe(states, reference):
    """Evaluate five placements of one boundary against two shared negative windows."""
    if any(len(v) != 3 or not all(isfinite(z) for z in v) for v in states):
        raise ValueError("Expected finite contact, separated and unknown scores")
    left, right = reference
    pre, positive, post = phased_windows(left, right, len(states))

    def inspect(frames):
        result = locate(frames, [states[i] for i in frames])
        return result["score"], result["pair"]

    negatives = [inspect(frames)[0] for frames in (pre, post)]
    placements = []
    for frames in positive:
        score, pair = inspect(frames)
        win = score > max(negatives)
        inside = evidence(pair, reference)["bracket"]
        placements.append(dict(frames=frames, pair=pair, score=score, win=win,
                               bracket=inside, joint=win and inside))
    return dict(n=len(states), reference=list(reference), negatives=negatives,
                placements=placements)


def calibrate(probes):
    """One middle placement per source in the calibration batch only."""
    return {source: p["placements"][2]["score"] for source, p in probes.items()}


def apply_cut(p, calibration, source):
    """Compare to the second-lowest calibration score after excluding this source."""
    cut = leave_group_threshold(calibration, source)
    return dict(cut=cut, false_positives=[s >= cut for s in p["negatives"]],
                accepted=[z["joint"] and z["score"] >= cut for z in p["placements"]])


def paired(a, b):
    """Report paired changes at the placement level and direction per recording."""
    if not a or a.keys() != b.keys():
        raise ValueError("Two nonempty sets of identical source keys required")
    gained = lost = better = worse = 0
    for key, u in a.items():
        v = b[key]
        if u["n"] != v["n"] or u["reference"] != v["reference"]:
            raise ValueError("Different lengths or references")
        x, y = u["placements"], v["placements"]
        if len(x) != 5 or len(y) != 5 or any(p["frames"] != q["frames"] for p, q in zip(x, y)):
            raise ValueError("Need the same five placements in both views")
        g = sum(q["joint"] and not p["joint"] for p, q in zip(x, y))
        l = sum(p["joint"] and not q["joint"] for p, q in zip(x, y))
        gained += g
        lost += l
        better += g > l
        worse += g < l
    return dict(gained=gained, lost=lost, better=better, worse=worse,
                unchanged=len(a) - better - worse)


def order_votes(forward, reverse):
    """Count model preferences for aligned order interventions without event labels."""
    if not forward or len(forward) != len(reverse):
        raise ValueError("Provide matching nonempty sequences of margins")
    if any(not isfinite(x) for s in (forward, reverse) for x in s):
        raise ValueError("Expected finite affirmative margins")
    return dict(pairs=len(forward), forward=sum(x > 0 for x in forward),
                reverse=sum(x > 0 for x in reverse),
                both=sum(x > 0 and y > 0 for x, y in zip(forward, reverse)))
