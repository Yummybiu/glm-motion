"""Offline audit of the residual language task given trusted evidence metadata. No writes."""
from collections import Counter
from hashlib import sha256

from contact_contract import EXTRA
from contact_replay import parse_object, tally
from contact_requests import PAIRS, ROLES, rule
from contact_track import read, require

# Each fixture is (requested part, target during work, target after release).
# The part id is a trusted input for this diagnostic, never inferred from the role labels.
FIXTURES = {
    "complete": ("a", "a", "a"),
    "other_end": ("a", "a", "b"),
    "wrong_action": ("a", "b", "a"),
    "hidden": ("a", "a", None),
    "unknown": ("a", None, None),
}


def decision(need, target, during, after):
    """Return a read-only action and only the requested slots. Fail closed if unbound."""
    if not target or need not in ROLES or need == "review":
        return "review", ()
    required = ("contact", "exposed") if need == "both" else (need,)
    seen = {"contact": during, "exposed": after}
    missing = tuple(s for s in required if seen[s] != target)
    if missing:
        return "request", missing
    return "show", required


def oracle(need, case):
    """Explicit expected actions. No model and no call to decision()."""
    if need == "review":
        return "review", ()
    if need == "contact":
        return ("request" if case in ("wrong_action", "unknown") else "show"), ("contact",)
    if need == "exposed":
        return ("show" if case in ("complete", "wrong_action") else "request"), ("exposed",)
    require(need == "both")
    if case == "complete":
        return "show", ("contact", "exposed")
    if case == "wrong_action":
        return "request", ("contact",)
    if case in ("other_end", "hidden"):
        return "request", ("exposed",)
    require(case == "unknown")
    return "request", ("contact", "exposed")


def stress(pairs, predict):
    calls = [(predict(q), need) for pair in pairs for q, need in pair]
    rows = {}
    joint = [True]*len(calls)
    evidence_changes = 0
    for case, args in FIXTURES.items():
        answers = [decision(x, *args) for x, _ in calls]
        gold = [oracle(y, case) for _, y in calls]
        ok = [v == ref for v, ref in zip(answers, gold)]
        joint = [left and right for left, right in zip(joint, ok)]
        rows[case] = dict(exact=sum(ok),
                          wrong_show=sum(v[0] == "show" and v != ref for v, ref in zip(answers, gold)),
                          wrong_review=sum(v[0] == "review" and ref[0] != "review" for v, ref in zip(answers, gold)),
                          wrong_request=sum(v[0] == "request" and ref[0] == "review" for v, ref in zip(answers, gold)))
        if case == "other_end":
            evidence_changes = sum(y in ("both", "exposed") and got == ref and
                                   decision(x, *FIXTURES["complete"]) == oracle(y, "complete")
                                   for (x, y), got, ref in zip(calls, answers, gold))
    return dict(cases=rows, total=len(calls), all_states=sum(joint),
                correct_on_switch=evidence_changes, expected_to_switch=sum(y in ("both", "exposed") for _, y in calls))


def evaluate(folder):
    data = read(folder/"replay.json")["object"]

    def glm(q):
        return parse_object(data[sha256(q.encode()).hexdigest()]["raw"])

    # Post-hoc check for a fixed rule with a language fallback. No production use.
    def fallback(q):
        key = rule(q)
        return glm(q) if key == "review" else key

    report = {}
    for name, group in (("original", PAIRS), ("additional", EXTRA)):
        qlist = [q for pair in group for q, need in pair]
        labels = Counter(need for pair in group for q, need in pair)
        require(set(labels) == set(ROLES) and len(set(labels.values())) == 1)
        rows = {label: stress(group, method) for label, method in
                (("fixed_both", lambda _: "both"), ("rule", rule), ("glm", glm), ("fallback", fallback))}
        rows["fallback_need"] = tally(group, fallback)
        rows["fallback_calls"] = sum(rule(q) == "review" for q in qlist)
        # Baseline if a reviewer directly selects the desired role via a drop-down.
        rows["buttons"] = stress(group, dict(item for pair in group for item in pair).__getitem__)
        report[name] = rows
    return report
