"""Label-aware replay after blind selection. Scores point towards same. Ties count half in ranking."""
from collections import Counter, defaultdict
from itertools import product
from statistics import mean, median

import numpy as np

from contact_track import require
from evidence_glm import parse_tool


def block(raw):
    """Only parse one terminal call. A prose prefix is ignored, never executed."""
    head, sep, tail = raw.partition("<tool_call>")
    if not sep or "<" in head or ">" in head or "<tool_call>" in tail:
        return None
    return parse_tool(sep+tail)


def logit(pair):
    require([v["reverse"] for v in pair] == [False, True])
    a, b = [float(v["ab"]) for v in pair]
    require(np.isfinite([a, b]).all())
    return (a-b)/2


def choices(rows, meta, agent):
    norms = {}
    for action in ("strict", "agent"):
        args = parse_tool(agent) if action == "strict" else block(agent)
        indices = [1, 1] if not args else [r.index(sorted(r)[j]) for r, j in
                                         zip(rows, (args[0]-1, args[1]-4))]
        norms[action] = tuple(indices)
    norms["rule"] = tuple(max((1, 0, 2), key=lambda i: meta[r[i]]["quality"]) for r in rows)
    norms.update(early=(0, 0), center=(1, 1), late=(2, 2))
    return norms


def gold(row):
    return row["mounts"][0] == row["mounts"][1]


def comparisons(rows):
    """Same recording, same anchor event, one positive and one negative."""
    groups = defaultdict(list)
    for k, r in rows.items():
        for t in r["times"]:
            groups[r["rec"], t].append(k)
    return [(p, n) for ids in groups.values() for p in ids for n in ids if gold(rows[p]) and not gold(rows[n])]


def better(left, right):
    return (1. if left > right else .5 if left == right else 0.)


def stats(rows, scores):
    p = [k for k in rows if gold(rows[k])]
    n = [k for k in rows if not gold(rows[k])]
    require(p and n and np.isfinite([scores[k] for k in rows]).all())
    hp = sum(int(scores[k] > 0) for k in p)
    hn = sum(int(scores[k] <= 0) for k in n)
    paired = comparisons(rows)
    ties = sum(scores[i] == scores[j] for i, j in paired)
    return dict(n=len(rows), positive=len(p), same_hit=hp, different_hit=hn, correct=hp+hn,
                balanced=round((hp/len(p)+hn/len(n))/2, 5),
                auc=round(mean(better(scores[i], scores[j]) for i in p for j in n), 5),
                paired=len(paired), paired_wins=sum(int(scores[i] > scores[j]) for i, j in paired),
                paired_ties=int(ties),
                paired_both=sum(int(scores[i] > 0 >= scores[j]) for i, j in paired))


def delta(rows, a, b):
    hits = lambda x, k: (x[k] > 0) == gold(rows[k])
    return {name: sum(int(hits(x, k) and not hits(y, k)) for k in rows)
            for name, x, y in (("gain", a, b), ("loss", b, a))}


def gallery(cases, vectors, mode):
    """Labelled examples from other participants only. No parameter updates."""
    centered, people = {}, {}
    for row in cases.values():
        person = row["rec"].split("_")[0]
        for f, j in zip(row["frames"], row["mounts"]):
            require(centered.setdefault(f[1], j) == j)
            for t in f:
                require(people.setdefault(t, person) == person)
    def embedding(t):
        if mode == "both":
            return np.concatenate([vectors[t+"hand"], vectors[t+"full"]])/np.sqrt(2.)
        return vectors[t+mode]
    bank = {t: embedding(t) for t in people}
    scores = {}
    for t in people:
        vals = []
        for place in (5, 6):
            sims = [float(bank[t]@bank[s]) for s in centered if centered[s] == place and people[s] != people[t]]
            require(len(sims) >= 3)
            vals.append(mean(sorted(sims)[-3:]))
        scores[t] = vals[0]-vals[1]
    return scores


def cv_grid(data, vectors, links):
    frames = data["cases"]
    galleries = {mode: gallery(frames, vectors, mode) for mode in ("full", "hand", "both")}
    tables = {}
    for k, row in frames.items():
        tables[k] = {}
        for i, j in product(range(3), repeat=2):
            x, y = row["frames"][0][i], row["frames"][1][j]
            g = links[x+"."+y]
            d = g["distance"]
            a, b = [float(vectors[x+m]@vectors[y+m]) for m in ("full", "hand")]
            tables[k][i, j] = dict(sift=12.-d if d is not None else -1000., valid=d is not None,
                                  cosine_full=a, cosine_hand=b, cosine_both=(a+b)/2,
                                  **{"gallery_"+m: g[x]*g[y] for m, g in galleries.items()})
    return tables


def uniform(rows, grid):
    """Equal probability over all nine actions, including the event-centre action."""
    hits, availability = [], Counter()
    for k, r in rows.items():
        ok = sum(int((v > 0) == gold(r)) for v in grid[k].values())
        require(len(grid[k]) == 9)
        availability["no_correct" if not ok else "always_correct" if ok == 9 else "depends"] += 1
        hits.append(ok/9)
    return dict(expected_correct=round(sum(hits), 4), **dict(availability))


def consistency(rows, answers):
    raw = list(answers.values())
    return dict(order_agree=sum((v[0]["ab"] > 0) == (v[1]["ab"] < 0) for v in raw),
                a_choices=sum(i["ab"] > 0 for v in raw for i in v),
                vocab_top_ab=sum(i["top_ab"] for v in raw for i in v),
                forward_correct=sum((answers[k][0]["ab"] > 0) == gold(r) for k, r in rows.items()),
                reverse_correct=sum((answers[k][1]["ab"] < 0) == gold(r) for k, r in rows.items()),
                tokens=sorted(set(i["visual"] for v in raw for i in v)),
                median_s=round(median(sum(i["seconds"] for i in v) for v in raw), 4),
                peak_mib=round(max(i["peak_mib"] for v in raw for i in v), 1))
