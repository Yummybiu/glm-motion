# Different questions on the same frame

Can a model tell whether a weight is held and whether a weight rests on a support without a hand on it? Both can be true, for instance when an athlete has set one weight down and still holds the other. A rule that always negates the first answer can do surprisingly well on easy images.

[Scoring utility](../relation_pairs.py) · [Tests](../test_relation_pairs.py)

## Scoring

Each frame receives two separate yes/no questions. Positive margins mean yes. Negative margins mean no. Ties are counted as unresolved and never receive credit. Unknown reference pairs are excluded and counted. The matching utility checks one or more single-relation changes with respect to an anchor. It rejects reused rows, hidden unknowns and invalid comparisons. One correct group requires every answer at every endpoint to be right.

```python
from relation_pairs import joint, matched

labels = ["++", "-+", "+-", None]
scores = [(2, 1), (-1, 1), (3, -1), (0, 0)]
assert joint(labels, scores)["correct"] == 3
assert matched(labels, scores, [[0, 1, 2]])["correct"] == 1
```

## Development check

Frozen GLM-4.6V-Flash, single images, 224 × 224. No time, filenames or pose were provided to the model. On a diagnostic sample drawn mainly around changes and from steady periods in [MM-Fit](https://mmfit.github.io/), 677 of 939 shuffled images had usable provisional references for both questions. These are project annotations from a single assistant review, with earlier exposure to some source clips. They are neither official labels nor an independent evaluation. Near-duplicates within an activity can occur. Counts below are image counts, not independent trials.

| Two questions correct | Neither (6) | Supported only (413) | Held only (209) | Both (49) | All (677) |
|---|---:|---:|---:|---:|---:|
| Separate questions, yes first | 6 | 321 | 181 | 41 | 549 |
| Separate questions, no first | 6 | 289 | 198 | 11 | 504 |
| Correct in both orders | 6 | 262 | 177 | 11 | 456 |
| Repeat first answer with sign reversed for second | 0 | 376 | 204 | 0 | 580 |

The reversal rule wins on this unbalanced distribution. It fixes 78 images and loses 47 relative to asking both questions with yes first. All 55 cases where the two correct answers coincide defeat the rule by construction.

For a harder check, match an image with both relations to two other frames from the same recording, one per single-relation change. Match with normalized body pose without reusing images. There are 44 complete groups, from just three participants (15, 25 and 4 groups). With yes first the model answers all six decisions correctly in 28 groups, versus 8 with no first and 6 with both orders required. Using nearest time within the same recording gives 28, 8 and 5. The sign-reversal rule gets zero by construction. Position, scene and posture can still change between natural images. This is a diagnostic of output sensitivity. It does not establish temporal localization, causal grounding or generalization to new people.

Run `python -m unittest -q test_relation_pairs` for offline tests on synthetic examples. Original images, private annotations, model outputs and training assets are not included.
