"""Score read-only video search requests independently of model or storage.

A review is different from a known unsupported request. Matching the result
by accident is different from having parsed the user's intent correctly.
All outcomes refer to a single fixed version of the index and retrieval policy.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Result:
    """Use None only for abstentions, 'reject' for explicit unsupported intent.

    Other intent keys must completely specify the action and all its arguments.
    The two tuples contain unique IDs for automatic and manual review results.
    """

    intent: Optional[str]
    accepted: Tuple[str, ...] = ()
    review: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.intent is not None and not _key(self.intent):
            raise ValueError("Invalid intent key")
        for seq in (self.accepted, self.review):
            if not isinstance(seq, tuple) or not all(_key(i) for i in seq):
                raise ValueError("Use a tuple of nonempty keys")
        ids = self.accepted + self.review
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate or conflicting key")
        if self.intent in (None, "reject") and ids:
            raise ValueError("A non-execution cannot return evidence")

    def sets(self):
        return frozenset(self.accepted), frozenset(self.review)


def _key(s):
    return isinstance(s, str) and s.strip() == s and bool(s)


def assess(records):
    """Aggregate (unique ID, family, reference Result, observed Result).

    Families and ID strings must be scoped across the whole input. An
    all-correct family requires every request in it to be correct. Group
    numbers only include families that have at least two requests.
    """
    counts = Counter()
    groups = defaultdict(list)
    seen = set()
    for uid, family, ref, actual in records:
        if not _key(uid) or not _key(family) or uid in seen:
            raise ValueError("Expected a unique request ID and a family")
        seen.add(uid)
        if not isinstance(ref, Result) or not isinstance(actual, Result):
            raise ValueError("Expected two Result objects")
        if ref.intent is None:
            raise ValueError("Unlabeled request")
        same = ref.intent == actual.intent
        supported = ref.intent != "reject"
        executed = actual.intent not in (None, "reject")
        expected_auto, expected_review = ref.sets()
        got_auto, got_review = actual.sets()
        sets_ok = expected_auto == got_auto and expected_review == got_review
        groups[family].append(same)
        counts.update(n=1, exact=int(same), unsupported=int(not supported),
                      abstentions=int(actual.intent is None),
                      explicit_rejections=int(actual.intent == "reject"),
                      accepted_wrong_intent=int(supported and executed and not same),
                      false_execution=int(not supported and executed),
                      false_display=int(not supported and bool(got_auto)),
                      all_keys=int(sets_ok), accidental_keys=int(not same and sets_ok),
                      exact_and_keys=int(same and sets_ok),
                      returned=len(got_auto), extras=len(got_auto - expected_auto),
                      missed=len(expected_auto - got_auto), pending=len(got_review))
    if not seen:
        raise ValueError("Empty request set")
    multi = [v for v in groups.values() if len(v) > 1]
    counts.update(families=len(multi), perfect=sum(map(all, multi)))
    return dict(counts)
