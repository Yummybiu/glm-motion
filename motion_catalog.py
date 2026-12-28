"""Reusable, immutable evidence catalog for a closed vocabulary of motion clips."""
from dataclasses import asdict, dataclass
from math import comb
from itertools import product
from types import MappingProxyType

from selective_index import Clip, combine, pose_choice, transition


@dataclass(frozen=True)
class Evidence:
    key: str
    bounds: tuple
    frames: tuple
    votes: tuple
    scores: tuple
    label: int

    method: str


def disputed(clips):
    """Which clip IDs need a GLM call? No oracle labels or GLM outputs used."""
    return frozenset(c.key for c in clips if len(set(c.neighbours)) > 1)


class Catalog:
    def __init__(self, clips, read_visual, classes=6, *, verify=None, fusion=True,
                 revision="local"):
        candidates = tuple(clips)
        if (type(classes) is not int or classes < 2 or not candidates
                or not isinstance(revision, str) or not revision.strip() or type(fusion) is not bool):
            raise ValueError("Empty catalog, invalid class count or missing version")
        keys = set()
        for c in candidates:
            c.validate(classes)
            if c.key in keys:
                raise ValueError("Duplicate source key")
            keys.add(c.key)
        verify = disputed(candidates) if verify is None else frozenset(verify)
        if not verify <= keys:
            raise ValueError("Unknown source to verify")
        records = {}
        for c in candidates:
            votes = tuple(c.neighbours)
            frames = tuple(c.frames)
            if c.key in verify:
                scores = tuple(read_visual(c.key, frames))
                label = combine(votes, scores, classes, fusion)
            else:
                scores = ()
                label = pose_choice(votes, classes)
            method = ("glm_pose" if fusion else "glm") if scores else "pose"
            records[c.key] = Evidence(c.key, (c.start, c.end), frames, votes, scores, label, method)
        self.records = MappingProxyType(records)
        self.revision = revision
        self.classes = classes
        self.fusion = bool(fusion)
        self.verified = verify

    def export(self):
        return dict(version=1, revision=self.revision, classes=self.classes, fusion=self.fusion,
                    records=[asdict(x) for x in self.records.values()])

    @classmethod
    def restore(cls, snapshot):
        """Validate and recompute labels from the evidence. Verify file hashes separately."""
        if snapshot["version"] != 1:
            raise ValueError("Unknown snapshot version")
        rows = snapshot["records"]
        clips = [Clip(r["key"], *r["bounds"], tuple(r["frames"]), tuple(r["votes"])) for r in rows]
        scores = {r["key"]: tuple(r["scores"]) for r in rows if r["scores"]}
        result = cls(clips, lambda k, _: scores[k], snapshot["classes"], verify=scores,
                     fusion=snapshot["fusion"], revision=snapshot["revision"])
        for r in rows:
            item = result.records[r["key"]]
            if (item.label, item.method) != (r["label"], r["method"]):
                raise ValueError("Inconsistent evidence")
        return result

    def lookup(self, keys, target):
        """Match a transition. A missing source does not establish no match."""
        keys = tuple(keys)
        if len(keys) != 3 or len(set(keys)) != 3:
            raise ValueError("Need three distinct ordered sources")
        if type(target) is not int or not 0 <= target < self.classes:
            raise ValueError("Invalid target")
        rows = tuple(self.records[k] for k in keys)
        pred = transition([r.label for r in rows], target)
        found = rows[pred:pred+2] if pred != 2 else ()
        return dict(revision=self.revision, target=target, choice=pred, records=rows,
                    segments=tuple((r.key, *r.bounds) for r in found))


def random_masks(n, budget):
    """Exact mask distribution on any triple when verifying budget of n clips."""
    if type(n) is not int or type(budget) is not int or n < 3 or not 0 <= budget <= n:
        raise ValueError("Invalid catalog budget")
    masks = {}
    denom = comb(n, budget)
    for mask in product((False, True), repeat=3):
        left = budget - sum(mask)
        masks[mask] = comb(n-3, left)/denom if 0 <= left <= n-3 else 0.
    return masks
