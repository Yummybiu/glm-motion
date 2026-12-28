"""One cached visual verification for multiple queries on the same ordered list."""
from math import log

from selective_index import (combine, distribution, plan, pose_choice, pose_prior,
                             transition, utility)


def common_groups(neighbours, link):
    """Optional heuristic. Same ordered vote signature does not prove identity."""
    groups = []
    for i, v in enumerate(neighbours):
        if link and len(set(v)) > 1:
            for g in groups:
                if tuple(neighbours[g[0]]) == tuple(v):
                    g.append(i)
                    break
            else:
                groups.append([i])
        else:
            groups.append([i])
    return tuple(tuple(g) for g in groups)


def edge_law(prob, groups):
    """The two target transitions are disjoint; tied endpoints cannot transition."""
    p = tuple(prob)
    if sorted(i for g in groups for i in g) != [0, 1, 2] or any(not g for g in groups):
        raise ValueError("Expected a partition of the candidate list")
    if any(len({p[i] for i in g}) != 1 for g in groups):
        raise ValueError("A shared variable needs one common probability")
    base = distribution(p)
    edges = [0. if any(j in g and j+1 in g for g in groups) else base[j] for j in (0, 1)]
    return (*edges, max(0., 1. - sum(edges)))


def shared_gain(prob, groups):
    before = edge_law(prob, groups)
    results = [None]*3
    for g in groups:
        p = prob[g[0]]
        branches = [edge_law([bit if i in g else x for i,x in enumerate(prob)], groups)
                    for bit in (0, 1)]
        gain = (1-p)*max(branches[0]) + p*max(branches[1]) - max(before)
        delta = p*(1-p)*sum(abs(a-b) for a,b in zip(*branches))
        for i in g:
            results[i] = (round(max(0., gain), 12), round(delta, 12))
    return tuple(results)


def select_shared(neighbours, classes=6, link=False, gate=False, policy="value", target=None):
    if len(neighbours) != 3:
        raise ValueError("Three ordered, pre-segmented candidates required")
    prior = [pose_prior(v,classes) for v in neighbours]
    if target is not None and (type(target) is not int or not 0 <= target < classes):
        raise ValueError("Unknown target")
    groups = common_groups(neighbours,link)
    tasks = range(classes) if target is None else [target]
    scores = []
    for t in tasks:
        p = [x[t] for x in prior]
        scores.append(shared_gain(p,groups) if link else utility(p))
    totals = [tuple(round(sum(s[i][j] for s in scores),10) for j in (0,1))
              for i in range(3)]
    entropy = [round(-sum(p*log(p) for p in row),12) for row in prior]
    valid = [i for i,v in enumerate(neighbours) if not gate or len(set(v))>1]
    if not valid:
        return None, (), totals
    if policy == "value":
        chosen = max(valid,key=lambda i: (*totals[i], entropy[i]))
    elif policy == "entropy":
        chosen = max(valid,key=entropy.__getitem__)
    elif type(policy) is int and policy in valid:
        chosen = policy
    else:
        raise ValueError("Unsupported policy or fixed clip unavailable")
    return chosen, next(g for g in groups if chosen in g), totals


def build(clips, read_visual, classes=6, *, link=False, propagate=False,
          gate=False, policy="value", target=None):
    """Build a list index. The visual callback is only reached after scheduling.

    Optional propagation is a diagnostic assumption about equal pose ambiguities.
    In the returned evidence those labels are marked as indirect observations.
    """
    if len(clips)!=3 or len({x.key for x in clips})!=3:
        raise ValueError("Three distinct source clips required")
    for clip in clips:
        clip.validate(classes)
    neighbours = [c.neighbours for c in clips]
    i, group, gains = select_shared(neighbours,classes,link,gate,policy,target)
    labels = [pose_choice(v,classes) for v in neighbours]
    provenance = ["pose"]*3
    if i is not None:
        c = clips[i]
        logits = read_visual(c.key,c.frames)
        labels[i] = combine(neighbours[i],logits,classes)
        provenance[i] = "visual+pose"
        if propagate:
            group = next(g for g in common_groups(neighbours,True) if i in g)
            for j in group:
                if j != i:
                    labels[j] = labels[i]
                    provenance[j] = "indirect"
    return dict(keys=tuple(c.key for c in clips), spans=tuple((c.start,c.end) for c in clips),
                observations=tuple(c.frames for c in clips), labels=tuple(labels),
                source=tuple(provenance), selected=i, gains=tuple(gains),
                classes=classes, selected_for=target)


def lookup(index, target):
    if type(target) is not int or not 0 <= target < index["classes"]:
        raise ValueError("Unknown target")
    i = transition(index["labels"],target)
    rows = range(i,i+2) if i<2 else ()
    return dict(choice=i,segments=tuple((index["keys"][j],*index["spans"][j]) for j in rows),
                verified=index["keys"][index["selected"]] if index["selected"] is not None else None,
                provenance=index["source"], frames=index["observations"])
