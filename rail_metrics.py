"""Pair-level metrics. Ties or missing results fail the decision, even if the other end is right."""
from statistics import mean
from contact_track import require
from rail_cv import decide, gallery


def margin(rows):
    require(len(rows) == 2 and [r["flip"] for r in rows] == [False, True])
    return (rows[0]["ab"]-rows[1]["ab"])/2


def auc(a, b):
    return mean(int(x > y)+.5*int(x == y) for x in a for y in b)


def both(guesses, labels, i):
    return all(y == guesses[k] for k, y in enumerate(labels[2*i:2*i+2], 2*i))


def stats(guesses, labels, ids):
    keep = [2*i+j for i in ids for j in (0, 1)]
    require(len(guesses) == len(labels) and all(0 <= i < len(labels)//2 for i in ids))
    return dict(n=len(ids), joint=sum(both(guesses, labels, i) for i in ids),
                first=sum(guesses[2*i] == labels[2*i] for i in ids),
                second=sum(guesses[2*i+1] == labels[2*i+1] for i in ids),
                unknown=sum(guesses[k] is None for k in keep),
                front=sum(guesses[k] == 5 for k in keep),
                covered=sum(None not in guesses[2*i:2*i+2] for i in ids),
                opposite=sum(all(guesses[k] == 11-labels[k] for k in (2*i, 2*i+1)) for i in ids))


def full_groups(pred, y, n):
    return sum(all(both(pred, y, 2*j+a) for a in [0, 1]) for j in range(n))


def summaries(pred, y, n, repeats, complete):
    main = list(range(n*2))
    out = stats(pred, y, main)
    out.update(forward=stats(pred, y, main[::2])["joint"], reverse=stats(pred, y, main[1::2])["joint"],
               groups=full_groups(pred, y, n), complete=stats(pred, y, complete)["joint"])
    if repeats:
        out.update(repeat=stats(pred, y, range(n*2, n*2+repeats)),
                   other=stats(pred, y, range(n*2+repeats, len(y)//2)))
    return out


def paired(old, new, y, events, n):
    delta = [int(both(new, y, i))-int(both(old, y, i)) for i in range(2*n)]
    people = {e["person"] for e in events[:4*n]}
    # Drop both recordings in every affected block, including non-query partners.
    removed = [sum(d for i, d in enumerate(delta)
                   if person not in {v["person"] for v in events[4*(i//2):4*(i//2)+4]})
               for person in people]
    return dict(wins=delta.count(1), losses=delta.count(-1), net=sum(delta),
                drop_subject_range=[min(removed), max(removed)])


def calibrated(rows, scores, n, reference=None):
    """Post hoc with external labelled support. Exclude the test person and test block."""
    require(len(rows) == len(scores) and (reference is None or len(reference) == len(rows)))
    table = {r["job"]: v for r, v in zip(rows, scores if reference is None else reference)}
    results = []
    for r, v in zip(rows, scores):
        groups = gallery(rows, r, n)
        cut = mean(mean(table[k] for k in g) for g in groups.values())
        results.append(decide(v-cut))
    return results


def rank_pairs(scores):
    """Invalid for deployment. Force one prediction of each type to illustrate the shortcut."""
    out = []
    for x, y in zip(scores[::2], scores[1::2]):
        out.extend([decide(x-y), decide(y-x)])
    return out
