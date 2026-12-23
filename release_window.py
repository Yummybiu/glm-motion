"""Read a six-picture object window. Load the local GLM model in the caller.
The default thresholds reproduce a small pilot and need recalibration for other data.
"""

from temporal_veto import evidence, margin
from rescue_readout import rescue_scores
from transfer_prompts import event, read_rotations, read_states
from relations import contact_margins

# The exact floating point values are the fourth-lowest old positive scores.
TAIL = -2.229166666666668
ORDERED = -4.833333333333332
PEAK = -3.333333333333332
END = -7.0
DIRECT = 2.1666666666666643


def summarize(states, direct=None):
    """Expose both candidate frames and their scores, even for rejected windows."""
    e = evidence(states)
    z = rescue_scores(states, TAIL, ORDERED, PEAK, direct)
    c, f = zip(*(contact_margins(v) for v in states))
    pair = next((i, j) for j in range(1, 6) for i in range(j) if min(c[i], f[j]) == e["ordered"])
    flags = {m: v >= 0 for m, v in z.items()}
    flags.update(last=e["last"] >= END, ordered=e["ordered"] >= ORDERED, peak=e["peak"] >= PEAK)
    if direct is not None:
        flags.update(direct_raw=margin(direct) > 0, direct=margin(direct) >= DIRECT)
    return dict(
        states=states,
        direct=direct,
        ordered_pair=pair,
        contact=c,
        free=f,
        evidence=e,
        relative_to_cut=z,
        recommend=flags,
    )


def read_window(model, processor, frames, *, double_read=False):
    """Six PIL images in chronological order. No filenames or other task labels.
    For indexing at scale, cache state logits across overlapping windows.
    """
    if len(frames) != 6:
        raise ValueError("Six chronological images required")
    states = read_states(model, processor, frames[:4], "object") + read_states(
        model, processor, frames[4:], "object"
    )
    direct = read_rotations(model, processor, frames, event("object")) if double_read else None
    out = summarize(states, direct)
    out["visual_tokens"] = 2160 if double_read else 1080
    return out
