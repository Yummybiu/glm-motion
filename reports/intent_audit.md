# A correct empty result can hide a wrong tool call

Consider three requests over a video index. One asks for a duration strictly below one second. Another asks about an unsupported object. A third times out before a plan can be read. They can all yield two empty lists. Only one is a valid search. This example scores intent separately from the sets of returned and pending evidence.

```python
from intent_audit import Result, assess

gt = Result("duration:gt:20", ("clip-1",))
ge = Result("duration:ge:20", ("clip-1",))
bad = Result("reject")
print(assess([("a", "elapsed", gt, ge), ("b", "elapsed", ge, ge),
              ("c", "scope", bad, Result(None))]))
# 1 exact intent, 3 matching sets, 2 accidental matches, 1 abstention.
```

## Small offline check

80 author-constructed Chinese requests on a fixed read-only motion index. 40 duration comparisons in eight groups, 12 pairs of supported and unsupported requests, 16 other unsupported requests. 52 in scope and 28 out of scope. A family counts as correct when **every** intent is right. Singletons are excluded from the 20 family checks.

| Planner | Exact intent / 80 | False execution / 28 | Abstention / 80 | All correct / 20 families | Identical result sets / 80 | Accidental |
|---|---:|---:|---:|---:|---:|---:|
| Fixed parser | 40 | 3 | 0 | 3 | 40 | 0 |
| GLM-4.6V-Flash tool generation with compatible parsing | 38 | 21 | 13 | 3 | 46 | 8 |
| Candidate scoring, three option orders | 51 | 19 | 1 | 5 | 52 | 1 |
| Candidate scoring with deterministic scope checks | 64 | 6 | 1 | 12 | 65 | 1 |
| Same with comparison cross-check | 52 | 4 | 19 | 9 | 54 | 2 |
| Cross-check and parser must agree | 32 | 0 | 47 | 2 | 40 | 8 |

The frozen model generated a single tool call or scored a bounded set of choices. The compatibility decoder tolerates a short preamble before a uniquely validated call. A stricter decoder rejected all 80 generations. Scope checks are hand-written. With them, the candidate approach recovered many more supported requests, yet accepted 6 unsupported ones, twice the count of the parser. The last row withheld 47 requests. Never report its zero observed false executions without that denominator.

These are offline development checks. Wording, scope, rule quality and unequal inference costs matter. The 80 requests were separated from an earlier set before model inference but have the same authorship. No user traffic or generalization claim. Identical sets concern one fixed index with the same retrieval policy on both sides. This metric cannot establish whether video boundaries are correct.

Run `python -m unittest test_intent_audit` for synthetic regression tests. This public check contains the evaluator and aggregates only.
