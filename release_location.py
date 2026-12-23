"""Location readout on cached GLM scores. No reference times enter the predictor."""

from directional_readout import state_contrast
from transfer_replay import contact_drop, best_gap


def locate(frames, states):
    if (
        len(frames) != 6
        or any(type(x) is not int or x < 0 for x in frames)
        or any(a >= b for a, b in zip(frames, frames[1:]))
    ):
        raise ValueError("Supply six increasing, nonnegative display frame numbers")
    scores = state_contrast(states)
    fall = contact_drop(states)
    j = best_gap(fall)
    i = best_gap(list(map(abs, fall)))
    return dict(
        score=scores["contrast_drop"],
        gap=j,
        pair=list(frames[j : j + 2]),
        change=fall[j],
        abs_gap=i,
        abs_pair=list(frames[i : i + 2]),
        midpoint=(frames[j] + frames[j + 1]) / 2,
    )
