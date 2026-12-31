"""Opt-in track recovery after an exit in a known single-person recording.

This module does not infer identity or fill observations during an absence.
Boxes are clipped detections on one fixed-size proxy. Supply one set per tick.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from vision import pick


@dataclass(frozen=True)
class Decision:
    box: Optional[Tuple[float, ...]]
    state: str
    candidates: int


def needs_review(rows, *, limit=10):
    """Trigger a second pass only for interior or trailing gaps after a wrist."""
    if type(limit) is not int or limit < 1:
        raise ValueError('bad gap limit')
    found = False
    gap = 0
    for row in rows:
        if row['hands']:
            found = True
            gap = 0
        elif found:
            gap += 1
            if gap >= limit:
                return True
    return False


class ReturnTrack:
    """Same initial click as the baseline, with a conservative restart branch."""

    def __init__(self, click, *, known_solo):
        if known_solo is not True:
            raise ValueError('explicit single-person scope required')
        start = np.asarray(click, dtype=float)
        if start.shape != (2,) or not np.isfinite(start).all() or (start < 0).any():
            raise ValueError('expected click in proxy pixels')
        self.point = start.copy()
        self.prev = self.pending = None
        self.gap = 0

    def step(self, boxes):
        b = np.asarray(boxes, dtype=float)
        if b.shape == (0,):
            b = b.reshape(0, 4)
        if (b.ndim != 2 or b.shape[1] != 4 or not np.isfinite(b).all()
                or (b < 0).any() or (b[:, 2:] - b[:, :2] <= 8).any()):
            raise ValueError('expected valid proxy boxes')

        def take(box, state):
            self.prev = box.copy()
            self.gap, self.pending = 0, None
            return Decision(tuple(map(float, box)), state, len(b))

        # A long loss disables even an accidental match to the stale box.
        lost = self.prev is not None and self.gap >= 3
        matched = None if lost else pick(b, self.point, self.prev)
        if matched is not None:
            return take(matched, 'start' if self.prev is None else 'follow')
        self.gap += 1
        if self.prev is not None and self.gap >= 3 and len(b) == 1:
            if self.pending is not None:
                forward = pick(b, self.point, self.pending)
                backward = pick(self.pending[None, :], self.point, b[0])
                if forward is not None and backward is not None:
                    return take(b[0], 'return')
            self.pending = b[0].copy()
            return Decision(None, 'pending', 1)
        self.pending = None
        return Decision(None, 'missing' if len(b) < 2 else 'ambiguous', len(b))


def recover(video, original, output, estimator, *, known_solo):
    """Rebuild a sparse wrist archive with the same pixels, detector and PTS.

    Returns the full-size joint sequence and a per-tick audit. The caller must
    store these locally if needed. No prediction is added to an invisible tick.
    """
    import cv2
    from pathlib import Path
    from episode_video import Archive, digest, wrist_views, write_archive
    from region_index import _track
    import vision

    before = Archive(original)
    if Path(output).exists():
        raise FileExistsError(output)
    source = before.info['source']
    meta = before.info['pose']
    model_sha = digest(vision.__file__)
    if (known_solo is not True or meta.get('tracker') != model_sha
            or 'recovery' in meta or estimator.info != meta['estimator']
            or source != digest(video)):
        raise ValueError('solo recording, detector or tracking provenance mismatch')
    width, height = meta['scale']
    point = np.asarray(meta['click']) * [width, height]
    ratio = [before.info['width']/width, before.info['height']/height, 1.]
    tracker = ReturnTrack(point, known_solo=known_solo)
    trail, poses = [], []

    def samples():
        prev = None
        for i, image in enumerate(_track(video, before)):
            row = before.rows[i]
            proxy = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            boxes = np.asarray(estimator.det(proxy)).reshape(-1, 4)
            boxes = boxes.clip([0, 0, 0, 0], [width, height, width, height])
            boxes = boxes[(boxes[:, 2:] - boxes[:, :2]).min(axis=1) > 8]
            prev_box = pick(boxes, point, prev)
            original_box = None
            if prev_box is not None:
                prev = prev_box
                original_box = tuple(map(float, prev_box))
            choice = tracker.step(boxes)

            def measure(box):
                if box is None:
                    return None
                coords, score = estimator.pose(proxy, bboxes=[list(box)])
                return np.asarray(np.c_[coords[0], score[0]], dtype=float) * ratio

            old_pose = measure(original_box)
            old_wrist = wrist_views(image, old_pose)
            if {str(side): v[0] for side, v in old_wrist.items()} != row['hands']:
                raise ValueError('old wrist views did not replay')
            same = original_box == choice.box
            pose = old_pose if same else measure(choice.box)
            views = old_wrist if same else wrist_views(image, pose)
            poses.append(pose)
            trail.append(dict(before=original_box, after=choice.box, count=choice.candidates,
                              state=choice.state, old_hands=len(old_wrist), hands=len(views)))
            yield row['frame'], row['pts'], row['tick'], views
        if source != digest(video) or len(poses) != len(before.rows):
            raise ValueError('changed recording')

    info = dict(before.info, pose=dict(meta, recovery=digest(__file__)))
    result = write_archive(output, info, samples())
    return result, poses, trail
