# When two more observations change the answer

**“Find the interval when the person has put down the dumbbells and does not pick them up for at least ten seconds.”**

Both endpoints are uncertain. Give them ranges instead of a single timestamp. Reconsider the interval with new observations, retaining every contradictory or ambiguous reading.

```sh
python episode_check.py
python episode_check.py --seconds 11 --op ge
python episode_check.py --seconds 11 --op gt
```

The example uses synthetic integer seconds. Initially the release is in [0, 3] and the pickup in [12, 16]. Duration lies in [9, 16], so the first answer needs review. Observations of a hold at second 1 and empty hands at second 14 narrow the brackets to [1, 3] and [14, 16]. The updated duration [11, 15] meets “at least 11”. It cannot resolve “more than 11”. In the third case a positive reading at second 7 conflicts with the proposed continuous interval. The original bounds and the conflicting observation remain available for review.

Use original frame indices in real data, with thresholds in the same units. The checker requires all available observations in the proposed interval and validates order and duplicate timestamps. It cannot detect observations deliberately omitted by the caller, fill visibility gaps or prove what happened between frames. It does not run a model.

## Matched development replay

The [original development index](episode_proof.md) contains 105 excerpts from 21 recordings, with repeated participants and overlapping excerpts. A fixed wrist-view reader supplies observations. The query below applies a **10-second inclusive minimum**. There are 90 qualifying complete negative intervals under the project's weak reference brackets. Both ends must match the same reference in order, once, allowing a one-second margin on each bracket. The strict column removes the margin. A review is withheld from automatic delivery. An unmatched return can reflect incomplete annotations, duplicate output or a real false positive.

| Handling of a proposal | Extra time slots | Matched / 90 | Unmatched | Sent to review | Strict / 90 |
|---|---:|---:|---:|---:|---:|
| Compare midpoints | 0 | 83 | 20 | 0 | 53 |
| Compare bounds | 0 | 78 | 16 | 14 | 50 |
| Check original contradictions as well | 0 | 76 | 13 | 19 | 48 |
| Revisit boundaries, up to two per proposal | 226 | 82 | 10 | 16 | 78 |
| Revisit boundaries, up to four per proposal | 447 | 81 | 9 | 18 | 77 |

Replaying up to two extra observations kept the original 76 matched references and recovered six. Five gains were concentrated in one participant. One recovery depended on the tolerance despite a mistaken visual reading. Additional observations can also quarantine a good candidate. At four, a hand near a chair triggered one such error. Ranking by matched count alone would hide the cost of shipping unmatched returns. The original midpoint rule still has more matches than the two-read policy.

Time slots are **incremental reads from a stored one-second grid**, not measured online inference speed. Each read uses two wrist crops. These are exploratory estimates from the same finite development set, with no independent contact annotations. No claim of model superiority or proof of physical continuity follows.

The checker agreed with an independent research implementation on start and end bounds and status in 5,379 comparisons across 163 proposals, eleven applicable duration conditions per proposal and three read schedules. Those comparisons reuse the same data. This repository contains the generic checker and synthetic tests. Source footage, model outputs and private indexes are excluded.

[Code](../episode_check.py) · [Tests](../test_episode_check.py) · [Interval evidence](episode_proof.md) · [Time inequalities](duration_bounds.md)
