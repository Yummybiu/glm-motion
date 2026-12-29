# A continuous video interval needs more than two plausible endpoints

A user wants every interval when both hands are free of training dumbbells after release and before the next pickup. A smoothed trajectory can ignore a short reversal. This audit preserves the observations that disagree, including those on either side of a transition. It only checks the supplied data.

```python
from episode_proof import Reading, trace_path

raw  = [1, -1,  1, -1, 1]
path = [1, -1, -1, -1, 1]
rows = [Reading(90*i, x, y) for i, (x, y) in enumerate(zip(raw, path))]
fall, interval, rise = trace_path(rows)
print(interval.conflicts)             # (180,)
print(interval.bounds)                # Span(lo=180, hi=360)
print(interval.review_reasons())      # ('review', ('observations_disagree',))
print(interval.review_reasons("ge", 300))
# ('review', ('observations_disagree', 'threshold_uncertain'))
```

Each call handles one contiguous excerpt and one binary relation. A positive sign denotes presence, a negative sign absence, zero an unknown raw observation. Each transition retains the previous and next observation as its bracket. Adjacent opposite transitions delimit a complete positive or negative interval. There is no invented onset at the beginning of a partial recording. Use source frame numbers for all timestamps, gap limits and duration predicates. A result outside a requested duration is excluded conditional on the supplied brackets. A review item can have multiple reasons.

## Development check

A private development index drawn from [MM-Fit](https://mmfit.github.io/) covers 105 excerpts from 21 recordings of ten participants. Some excerpts overlap in source time. A pose-based schedule selects 4,143 of 12,117 one-second slots. A frozen GLM-4.6V-Flash readout tests dumbbell visibility in two wrist crops at each selected time. A binary sequence decoder proposes changes of state. Visibility is an imperfect proxy for holding. The following numbers use assistant-generated weak references for this project. They are not official contact annotations. Multiple excerpts come from the same participants, and this is not an independent test set.

| Complete episode | Reference | Returned matches | Unmatched returns | Review | Total matches including review |
|---|---:|---:|---:|---:|---:|
| Empty, unfiltered | 105 | 92 | 22 | 0 | 92 |
| Empty, flag raw disagreements | 105 | 90 | 17 | 7 | 92 |
| Held, unfiltered | 43 | 32 | 17 | 0 | 32 |
| Held, flag raw disagreements | 43 | 31 | 11 | 7 | 32 |

Evaluation requires both endpoints to match in chronological order, at most one second outside each weak bracket, with one-to-one matching. Unmatched returns include ambiguous intervals. Summed over these two tasks the flag moves eleven unmatched and three matched returns into review. Some wrong intervals contain no raw disagreement at a sampled instant. Neither an empty review list nor two agreeing endpoints prove an uninterrupted physical state. The optional gap limit is a product constraint and does not fix occlusion.

[Implementation](../episode_proof.py) · [Tests on synthetic paths](../test_episode_proof.py) · [Duration arithmetic](../duration_bounds.py)
