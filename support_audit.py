"""Post-hoc checks. These are model-side diagnostics, never human-verified evidence."""

from release_window import ORDERED, END, summarize
from temporal_veto import margin


def audit_window(states, direct):
    """Recover semantic-support flags and compare policies on the same raw scores.
    All policies here are diagnostics. Paired displays should also count missed positives.
    """
    result = summarize(states, direct)
    stats = result["evidence"]
    keep = result["recommend"]
    joint = margin(direct) >= 1.0

    def alternate(value, cut=ORDERED):
        return keep["last_two"] or (joint and value >= cut)

    tie_or_top = lambda row: row[2] >= max(row[0], row[1])
    return dict(
        checked=keep["checked"],
        checked_any_order=alternate(stats["unordered"]),
        checked_opposite=alternate(stats["reverse"]),
        checked_last=alternate(stats["last"], END),
        tail_union_last=keep["last_two"] or keep["last"],
        unknown_all=all(tie_or_top(row) for row in states),
        positive_ordered=stats["ordered"] > 0,
        positive_free=stats["peak"] > 0,
        checked_positive_ordered=keep["checked"] and stats["ordered"] > 0,
        checked_positive_free=keep["checked"] and stats["peak"] > 0,
    )
