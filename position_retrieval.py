"""Post-hoc text controls. Fixed basic requests are the only retrieval index."""
from collections import Counter
from math import log, sqrt
import re

from position_queries import BASIC, EXTRA, OPERATIONS, keyword, pairs


def grams(text):
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())
    return Counter(s[i:i+n] for s in tokens for n in (1, 2) for i in range(len(s)-n+1))


def closest(query, examples):
    """1-NN with smoothed TF-IDF cosine, deterministic first-example ties. No answer at zero overlap."""
    samples = [(op, grams(q)) for op, q in examples]
    df = Counter(t for _, words in samples for t in words)

    def unit(words):
        vector = {k: v*(1+log((1+len(samples))/(1+df[k]))) for k, v in words.items() if k in df}
        norm = sqrt(sum(v*v for v in vector.values()))
        return {k: v/norm for k, v in vector.items()}

    target = unit(grams(query))
    best, result = 0.0, "review"
    for op, words in samples:
        score = sum(target.get(k, 0)*v for k, v in unit(words).items())
        if score > best:
            best, result = score, op
    return result


def last_clause(q):
    """Give the existing keyword rules the final clause, skipping negated preambles."""
    parts = [p.strip() for p in re.split("[，,。？！；]", q) if p.strip()]
    return keyword(parts[-1]) if parts else "review"


def compare(routes):
    examples = [x for pair in pairs(BASIC) for x in pair]
    assert len(examples) == 24 and not set(q for _, q in examples).intersection(
        q for pair in pairs(EXTRA) for _, q in pair)
    controls = {"tfidf_1nn": lambda q: closest(q, examples), "last_clause_keyword": last_clause,
                "keyword": keyword, "named": lambda q: routes[q]["named"],
                "agree_or_review": lambda q: routes[q]["agree_or_review"]}
    out = {}
    for name, method in controls.items():
        groups = [[(op, method(q), routes[q]["named"]) for op, q in pair] for pair in pairs(EXTRA)]
        flat = [row for group in groups for row in group]
        out[name] = dict(n=len(flat), correct=sum(t == a for t, a, _ in flat),
                         both=sum(all(t == a for t, a, _ in group) for group in groups),
                         only_named=sum(t == b and t != a for t, a, b in flat),
                         only_control=sum(t == a and t != b for t, a, b in flat),
                         missed_handoff=sum(t == "review" and a != t for t, a, _ in flat),
                         by_type={op: sum(t == a == op for t, a, _ in flat) for op in OPERATIONS})
    return out
