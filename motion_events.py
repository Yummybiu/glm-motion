"""Time-grounded evidence for a library of single-person videos.

A start or end is bracketed, never silently replaced by its midpoint.
One candidate belongs to exactly one asset and one ordered five-point interval.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import re

from break_plan import Goal
from candidate_review import Candidate
from duration_bounds import Span, compare
from request_journal import signature


SCHEMA = 'motion-reel-v1'
PATH_SCHEMA = 'motion-reel-path-v1'
ROLES = ('before', 'released', 'action', 'last_free', 'after')
TARGETS = ('head', 'phone')
METHOD = 'consecutive-anchors-v1'


def _uint(n):
    return type(n) is int and n >= 0


def _digest(s):
    return type(s) is str and re.fullmatch('[a-f0-9]{64}', s) is not None


def _name(s):
    return type(s) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', s) is not None


@dataclass(frozen=True)
class Sample:
    frame: int
    pts: int
    held: int
    head: float
    phone: float

    def __post_init__(self):
        if not (_uint(self.frame) and type(self.pts) is int and
                type(self.held) is int and self.held in (-1, 0, 1)):
            raise ValueError('invalid observation')
        if not all(type(v) in (float, int) and math.isfinite(v)
                   for v in (self.head, self.phone)):
            raise ValueError('invalid relation score')

    def score(self, target):
        if target not in TARGETS:
            raise ValueError('unsupported target')
        return self.head if target == 'head' else self.phone


@dataclass(frozen=True)
class Reel:
    # video is a portable basename. source is the hash of that exact media file.
    clip: str
    video: str
    source: str
    revision: str
    clock: int
    step: int
    origin: int
    offset: int
    first: int
    rows: tuple[Sample, ...]
    # Optional smoothed path. Raw per-frame signs in rows are never overwritten.
    path: tuple[bool, ...] = ()

    def __post_init__(self):
        if (not _name(self.clip) or not _digest(self.source) or not _digest(self.revision)
                or type(self.video) is not str or self.video in ('', '.', '..')
                or Path(self.video).name != self.video or re.search(r'[\\/:*?"<>|\x00-\x1f]', self.video)
                or self.video.strip() != self.video or self.video.endswith('.')):
            raise ValueError('invalid media reference')
        if not (all(_uint(i) for i in (self.clock, self.step, self.offset, self.first))
                and self.clock and self.step and type(self.origin) is int
                and type(self.rows) is tuple and len(self.rows) >= 2
                and all(isinstance(s, Sample) for s in self.rows)):
            raise ValueError('invalid presentation timeline')
        if (type(self.path) is not tuple or
                (self.path and (len(self.path) != len(self.rows) or
                                any(type(v) is not bool for v in self.path)))):
            raise ValueError('invalid inferred state path')
        if (self.rows[0].frame < self.first or self.rows[0].pts < self.origin or
                any(a.frame >= b.frame or a.pts >= b.pts for a, b in zip(self.rows, self.rows[1:]))):
            raise ValueError('expected strictly increasing source frame and time stamps')
        # A frame numbered first is the first displayed image of this media segment.
        if (self.rows[0].frame == self.first) != (self.rows[0].pts == self.origin):
            raise ValueError('inconsistent presentation origin')

    def body(self):
        record = dict(schema=SCHEMA, clip=self.clip, video=self.video,
                    source=self.source, revision=self.revision, clock=self.clock,
                    step=self.step, origin=self.origin, offset=self.offset, first=self.first,
                    rows=[[r.frame, r.pts, r.held, r.head, r.phone] for r in self.rows])
        if self.path:
            record.update(schema=PATH_SCHEMA, path=list(self.path))
        return record

    def record(self):
        value = self.body()
        return dict(reel=value, checksum=signature(value))

    @classmethod
    def load(cls, record):
        if type(record) is not dict or set(record) != {'reel', 'checksum'}:
            raise ValueError('invalid reel envelope')
        obj = record['reel']
        if type(obj) is not dict or obj.get('schema') not in (SCHEMA, PATH_SCHEMA):
            raise ValueError('unknown reel schema')
        has_path = obj.get('schema') == PATH_SCHEMA
        if ((has_path and (type(obj.get('path')) is not list or not obj['path'])) or
                set(obj) != {'schema', 'clip', 'video', 'source', 'revision', 'clock',
                             'step', 'origin', 'offset', 'first', 'rows'} | ({'path'} if has_path else set()) or
                type(obj['rows']) is not list or
                any(type(r) is not list or len(r) != 5 for r in obj['rows']) or
                signature(obj) != record['checksum']):
            raise ValueError('reel checksum or format mismatch')
        fields = {k: v for k, v in obj.items() if k not in ('rows', 'schema', 'path')}
        if has_path:
            fields['path'] = tuple(obj['path'])
        return cls(**fields, rows=tuple(Sample(*r) for r in obj['rows']))

    def tick(self, i):
        return self.offset + (self.rows[i].pts - self.origin) * self.step

    def location(self, i):
        row = self.rows[i]
        t = self.tick(i)
        return dict(frame=row.frame, media_frame=row.frame - self.first,
                    pts=row.pts, tick=t, clock=self.clock, step=self.step,
                    seconds=t / self.clock, playback=(t-self.offset)/self.clock, held=row.held)


@dataclass(frozen=True)
class Window:
    positions: tuple[int, int, int, int]
    unknown_edges: tuple[int, ...]
    bounds: Span
    gap: int
    key: str
    disputed: tuple[int, ...] = ()


@dataclass(frozen=True)
class Proposal:
    clip: Reel
    window: Window
    at: int
    target: str

    def __post_init__(self):
        a, b, c, d = self.window.positions
        if not (_uint(self.at) and b <= self.at <= c and self.target in TARGETS):
            raise ValueError('action outside window')
        if not (0 <= a < b <= c < d < len(self.clip.rows)):
            raise ValueError('invalid anchors')
        if self.window != _bind(self.clip, a, b, c, d):
            raise ValueError('window does not belong to this evidence')

    @property
    def score(self):
        return self.clip.rows[self.at].score(self.target)

    @property
    def points(self):
        a, b, c, d = self.window.positions
        return (a, b, self.at, c, d)

    @property
    def candidate(self):
        return Candidate(*(self.clip.rows[i].frame for i in self.points), self.score)

    def test(self, goal):
        if not isinstance(goal, Goal) or goal.target != self.target:
            raise ValueError('wrong question for this witness')
        if self.window.disputed and goal.comparison != 'any':
            return 'review'
        return compare(self.window.bounds, goal.comparison, goal.seconds*self.clip.clock)

    def as_dict(self):
        reel, win = self.clip, self.window
        loc = {key: reel.location(i) for key, i in zip(ROLES, self.points)}
        result = dict(clip=reel.clip, video=reel.video, source=reel.source, revision=reel.revision,
                    interval=win.key, target=self.target, score=self.score, evidence=loc,
                    unknown_edge_frames=[reel.rows[i].frame for i in win.unknown_edges],
                    duration_ticks=[win.bounds.lo, win.bounds.hi], clock=reel.clock,
                    max_sample_gap_ticks=win.gap, status='sampled_candidate')
        if reel.path:
            result['disputed_grips'] = [reel.location(i) for i in win.disputed]
            if win.disputed:
                result['status'] = 'review_grip_conflict'
        return result


def _bind(reel, a, b, c, d):
    states = [s.held for s in reel.rows[a:d+1]]
    disputed = ()
    if reel.path:
        # A predicted positive endpoint needs direct signed support. The
        # free sub-interval spans all observed negatives. A missing internal
        # observation cannot be converted into a negative by smoothing.
        if (reel.path[a:d+1] != (True,) + (False,)*(d-a-1) + (True,) or
                states[0] != 1 or states[-1] != 1 or
                reel.rows[b].held != -1 or reel.rows[c].held != -1 or
                any(reel.rows[i].held < 0 for i in (*range(a+1, b), *range(c+1, d))) or
                any(reel.rows[i].held == 0 for i in range(b,c+1))):
            raise ValueError('unsupported inferred boundaries')
        disputed = tuple(i for i in range(a+1, d) if reel.rows[i].held > 0)
    elif states != [1] + [0]*(b-a-1) + [-1]*(c-b+1) + [0]*(d-c-1) + [1]:
        raise ValueError('mixed episodes or uncertain interior')
    unknown = tuple(i for i in range(a+1, d) if not reel.rows[i].held)
    bounds = Span(reel.tick(c)-reel.tick(b), reel.tick(d)-reel.tick(a))
    gap = max(reel.tick(i+1)-reel.tick(i) for i in range(a, d))
    key = signature([METHOD, reel.clip, reel.source, reel.revision,
                     reel.first, reel.origin, reel.offset, reel.step, reel.clock,
                     [[r.frame, r.pts, r.held] for r in reel.rows[a:d+1]]])
    if reel.path:
        key = signature([PATH_SCHEMA, key, list(reel.path[a:d+1])])
    return Window((a, b, c, d), unknown, bounds, gap, key, disputed)


def windows(reel, *, max_gap=4):
    """H+ / unknown* / free+ / unknown* / H+. Never bridge an unknown internal observation."""
    if not isinstance(reel, Reel) or not _uint(max_gap) or not max_gap:
        raise ValueError('expected reel and positive maximum gap in seconds')
    found, blocked = [], []
    held = ([i for i, state in enumerate(reel.path) if state] if reel.path else
            [i for i, row in enumerate(reel.rows) if row.held == 1])
    for a, d in zip(held, held[1:]):
        if d == a+1:
            continue
        free = [i for i in range(a+1, d) if reel.rows[i].held == -1]
        reason = None
        if reel.rows[a].held != 1 or reel.rows[d].held != 1:
            reason = 'inferred_endpoint'
        elif not free:
            reason = 'no_visible_free_hand_interval'
        elif any(reel.rows[i].held == 0 for i in range(free[0], free[-1]+1)):
            reason = 'unknown_inside'
        else:
            win = _bind(reel, a, free[0], free[-1], d)
            _, b, c, _ = win.positions
            if max(win.gap, reel.tick(b)-reel.tick(a), reel.tick(d)-reel.tick(c)) > reel.clock*max_gap:
                reason = 'clock_gap'
            else:
                found.append(win)
        if reason:
            blocked.append((reel.rows[a].frame, reel.rows[d].frame, reason))
    return tuple(found), tuple(blocked)


def leaders(reel, allowed, target):
    """One or more tied leaders per eligible interval, in temporal order."""
    for win in allowed:
        _, b, c, _ = win.positions
        best = max(reel.rows[i].score(target) for i in range(b, c+1))
        if best > 0:
            yield tuple(Proposal(reel, win, j, target)
                        for j in range(b, c+1) if reel.rows[j].score(target) == best)
