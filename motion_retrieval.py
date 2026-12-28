"""Build and query an offline, evidence-linked motion index.

The query specifies a known target class in a list of three provided clips.
Raw keys should be opaque. No class labels or queries enter the bank builder.
"""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from balanced_options import assign, batches, beliefs, corrections, observe
from motion_support import coverage_matrix, distances, greedy, transfer
from rotation_reader import canonical, conditional
from selective_index import transition


@dataclass(frozen=True)
class Segment:
    key: str
    session: str
    bounds: tuple
    frames: tuple

    def validate(self):
        if (not isinstance(self.key, str) or not self.key or not isinstance(self.session, str)
                or not self.session or len(self.bounds) != 2 or len(self.frames) != 3
                or not all(type(i) is int for i in (*self.bounds, *self.frames))):
            raise ValueError("Invalid segment or observations")
        lo, hi = self.bounds
        if (lo < 0 or lo > hi or tuple(sorted(self.frames)) != tuple(self.frames)
                or not all(lo <= i <= hi for i in self.frames)):
            raise ValueError("Invalid interval or out-of-segment frames")


def build_index(segments, poses, support_sessions, classes, read_row, count,
                *, model, revision, scheme, calibration="fixed", seed=0, shift=0):
    """Construct a JSON-serializable index, reading exactly one row per representative.

    Supply segments in a deterministic order independent of ground truth. Pass
    already-normalized poses [clips, 3, 12, 2]. read_row(key, frames, offset)
    returns the GLM letter logits in displayed order. Non-support segments
    cannot influence scheduling. The same-session exclusion also applies to
    predictions for the representatives themselves.
    """
    segments = tuple(segments)
    names = tuple(classes)
    pool = frozenset(support_sessions)
    if (not segments or len({s.key for s in segments}) != len(segments)
            or len(set(names)) != len(names) or not 2 <= len(names) <= 26
            or any(not isinstance(x, str) or not x.strip() for x in (*names, model, revision, scheme))
            or not pool <= {s.session for s in segments} or not pool
            or calibration not in ("fixed", "raw", "mean", "median", "position")
            or type(count) is not int or count < 3 or len(poses) != len(segments)
            or type(shift) is not int or not 0 <= shift < len(names)):
        raise ValueError("Invalid index request")
    for segment in segments:
        segment.validate()
    idx = [i for i, s in enumerate(segments) if s.session in pool]
    if (count > len(idx) or (calibration != "fixed"
            and (count < 2 * len(names) or count % len(names)))):
        raise ValueError("Cannot satisfy requested support budget")
    # The reference implementation uses square matrices. Scheduling only sees
    # the support submatrix. Other clips are scored after selection.
    poses = np.asarray(poses, dtype=float)
    matrix = distances(poses, [s.session for s in segments])
    bank = matrix[idx][:, :, idx]
    selected = greedy(coverage_matrix(bank), count)
    chosen = [idx[j] for j in selected]
    all_dist = matrix[:, :, chosen]
    if np.any(np.isfinite(all_dist).sum(2) < 3):
        raise ValueError("Insufficient other-session support")
    calls = {}

    def fetch(j, off):
        s = segments[chosen[j]]
        if j in calls:
            raise ValueError("Only one observation allowed per selected support")
        raw = tuple(float(x) for x in read_row(s.key, tuple(s.frames), off))
        if len(raw) != len(names):
            raise ValueError("Wrong number of GLM logits")
        calls[j] = dict(key=s.key, frames=tuple(s.frames), offset=off, logits=raw)
        return raw

    schedule = None
    if calibration == "fixed":
        p = [conditional(canonical(fetch(j, shift), shift)) for j in range(count)]
    else:
        schedule = assign(batches(all_dist[chosen], len(names)), seed, shift)
        aligned = observe(schedule, fetch)
        p = beliefs(schedule, aligned, corrections(aligned)[calibration])
    y, ref = transfer(all_dist, p)
    records = []
    for i, s in enumerate(segments):
        refs = [[segments[chosen[j]].key for j in row] for row in ref[i]]
        records.append(dict(key=s.key, bounds=tuple(s.bounds), frames=tuple(s.frames),
                            refs=refs, label=int(y[i].argmax())))
    return dict(version=1, model=model, revision=revision, scheme=scheme,
                classes=names, calibration=calibration, groups=schedule,
                supports=[calls[i] for i in range(count)], records=records)


def replay(snapshot, sessions):
    """Reconstruct each class from raw scores and stored cross-session references.

    Check stored frame consistency and session IDs against the caller's manifest.
    Snapshot signatures and nearest-neighbour distances need separate verification.
    """
    if snapshot["version"] != 1 or not snapshot["revision"] or not snapshot["model"]:
        raise ValueError("Unknown index version or model")
    n = len(snapshot["classes"])
    sources = snapshot["supports"]
    keys = [x["key"] for x in sources]
    if (not 2 <= n <= 26 or len(set(snapshot["classes"])) != n or not sources
            or len(keys) != len(set(keys)) or any(len(x["logits"]) != n for x in sources)):
        raise ValueError("Missing or incompatible sources")
    mode = snapshot["calibration"]
    groups = snapshot["groups"]
    if mode == "fixed":
        if groups is not None or len({x["offset"] for x in sources}) != 1:
            raise ValueError("Unexpected offset schedule")
        p = [conditional(canonical(x["logits"], x["offset"])) for x in sources]
    else:
        if mode not in ("mean", "median", "raw", "position") or not groups:
            raise ValueError("Unknown calibration")

        def fetch(j, off):
            if sources[j]["offset"] != off:
                raise ValueError("Wrong rotation metadata")
            return sources[j]["logits"]
        a = observe(groups, fetch)
        p = beliefs(groups, a, corrections(a)[mode])
    support = dict(zip(keys, p))
    records = {}
    for x in snapshot["records"]:
        k = x["key"]
        seg = Segment(k, sessions[k], tuple(x["bounds"]), tuple(x["frames"]))
        seg.validate()
        if k in records or len(x["refs"]) != 3:
            raise ValueError("Missing or duplicate records")
        for row in x["refs"]:
            if (len(row) != 3 or len(set(row)) != 3 or any(
                    a not in support or sessions[a] == seg.session for a in row)):
                raise ValueError("Missing, duplicated or same-session support")
        score = np.mean([support[a] for row in x["refs"] for a in row], axis=0)
        label = int(score.argmax())
        if x["label"] != label:
            raise ValueError("Stored label is inconsistent with support scores")
        records[k] = seg, label, tuple(tuple(row) for row in x["refs"]), tuple(map(float, score))
    for s in sources:
        if s["key"] not in records or records[s["key"]][0].frames != tuple(s["frames"]):
            raise ValueError("Source frames do not match the index")
    return MappingProxyType(records)


def locate(index, keys, target):
    """Return two ordered source intervals, plus evidence for all three candidates."""
    keys = tuple(keys)
    if len(keys) != 3 or len(set(keys)) != 3:
        raise ValueError("Three distinct ordered candidates required")
    rows = [index[k] for k in keys]
    if type(target) is not int or not 0 <= target < len(rows[0][3]):
        raise ValueError("Unknown target")
    edge = transition([r[1] for r in rows], target)
    pair = rows[edge:edge+2] if edge != 2 else []
    return dict(choice=edge, segments=tuple((r[0].key, *r[0].bounds) for r in pair),
                evidence=tuple(dict(key=s.key, frames=s.frames, label=label, references=refs,
                                    support_scores=score, source="cross_session")
                               for s, label, refs, score in rows))
