"""Prioritize ambiguous clips from a *labelled support set*, without GLM scores."""
from math import isfinite

from selective_index import pose_prior


def priority_key(clip, nearest_sq, different_sq, classes=6):
    """Sort ascending. The last field must be a stable, opaque tie-breaker.

    Both distances are squared. 'Different' means a different support class
    from the closest neighbour, not different from the unknown true label.
    """
    pose_prior(clip.neighbours, classes)
    if (not isfinite(nearest_sq) or not isfinite(different_sq)
            or not 0 <= nearest_sq <= different_sq):
        raise ValueError("Invalid support distances")
    unanimous = len(set(clip.neighbours)) == 1
    if nearest_sq == 0:
        ratio = 1. if different_sq == 0 else float("inf")
    else:
        ratio = different_sq / nearest_sq
    return unanimous, ratio, clip.key


def recommend(clips, distances, budget, rows_per_clip=2, classes=6):
    """Distances map opaque IDs to (nearest_sq, nearest_other_class_sq)."""
    clips = tuple(clips)
    if (type(budget) is not int or budget < 0 or type(rows_per_clip) is not int
            or not 1 <= rows_per_clip <= classes):
        raise ValueError("Invalid row budget")
    if len({c.key for c in clips}) != len(clips):
        raise ValueError("Duplicate clip")
    for c in clips:
        c.validate(classes)
    queue = sorted(priority_key(c, *distances[c.key], classes=classes) for c in clips)
    return tuple(key for _, _, key in queue[:budget // rows_per_clip])
