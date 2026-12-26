"""Frame requests for a fixed five-anchor scan and one extra observation."""
def anchors(n):
    if n < 10:
        raise ValueError("At least ten frames required")
    return [round(q * (n - 1) / 4) for q in range(5)]


def spend(base, target):
    seq = sorted([*base, target])
    if len(set(seq)) != 6 or not 0 < target < base[-1]:
        raise ValueError("Must add one unique interior frame")
    return seq


def shift_slots(last, held, pivot, after):
    """Diagnostic only. Vary a real evidence frame's slot, keeping order and endpoints."""
    if not (3 <= held < pivot < after <= last-3):
        raise ValueError("Need four earlier and four later context frames")
    left = [0, held, round(held/3), round(2*held/3)]
    right = [last, after, round((2*after+last)/3), round((after+2*last)/3)]
    return [sorted(left[:i] + [pivot] + right[:5-i]) for i in range(1, 5)]


def sparse(n, distances):
    """Four consecutive L1 distances from the five anchors only."""
    from math import isfinite
    if len(distances) != 4 or not all(isfinite(x) and x >= 0 for x in distances):
        raise ValueError("Expected four nonnegative distances")
    a = anchors(n)
    d = list(distances)
    mid = [round((i+j) / 2) for i, j in zip(a, a[1:])]
    jump = [x - .5 * (d[max(0,i-1)] + d[min(3,i+1)]) for i,x in enumerate(d)]
    def pick(vals):
        return spend(a, mid[max(range(4), key=lambda i: vals[i])])
    return dict(fixed=spend(a, mid[1]), diff=pick(d), surprise=pick(jump))


def indexed(changes, forecasts):
    """Dense prepass shared by both forecasters. Fallback uses the same peak image change."""
    from math import isfinite
    a = anchors(len(changes))
    candidates = [i for i in range(len(changes)) if i not in a]
    if not all(isfinite(x) and x >= 0 for x in changes):
        raise ValueError("Invalid dense change")
    peak = max(candidates, key=lambda i: changes[i])
    bytime = {}
    for row in forecasts:
        t = row["t"]
        if (t != row["origin"] + 2 or not 0 <= row["origin"] < t < len(changes)
                or t in bytime or not all(isfinite(row[k]) and row[k] >= 0 for k in ("linear","e2d"))):
            raise ValueError("Only paired two-step predictions are allowed")
        bytime[t] = row
    eligible = [i for i in candidates if i in bytime]
    result = {"dense": spend(a, peak)}
    for method in ("linear","e2d"):
        target = max(eligible, key=lambda i: bytime[i][method]) if eligible else peak
        result[method] = spend(a, target)
    return result, len(eligible)
