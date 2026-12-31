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
        if (self.rows[0].frame < self.first or self.rows[0].pts < self.origin or
                any(a.frame >= b.frame or a.pts >= b.pts for a, b in zip(self.rows, self.rows[1:]))):
            raise ValueError('expected strictly increasing source frame and time stamps')
        # A frame numbered first is the first displayed image of this media segment.
        if (self.rows[0].frame == self.first) != (self.rows[0].pts == self.origin):
            raise ValueError('inconsistent presentation origin')

    def body(self):
        return dict(schema=SCHEMA, clip=self.clip, video=self.video,
                    source=self.source, revision=self.revision, clock=self.clock,
                    step=self.step, origin=self.origin, offset=self.offset, first=self.first,
                    rows=[[r.frame, r.pts, r.held, r.head, r.phone] for r in self.rows])

    def record(self):
        value = self.body()
        return dict(reel=value, checksum=signature(value))

    @classmethod
    def load(cls, record):
        if type(record) is not dict or set(record) != {'reel', 'checksum'}:
            raise ValueError('invalid reel envelope')
        obj = record['reel']
        if (type(obj) is not dict or obj.get('schema') != SCHEMA or
                set(obj) != {'schema', 'clip', 'video', 'source', 'revision', 'clock',
                             'step', 'origin', 'offset', 'first', 'rows'} or
                type(obj['rows']) is not list or
                any(type(r) is not list or len(r) != 5 for r in obj['rows']) or
                signature(obj) != record['checksum']):
            raise ValueError('reel checksum or format mismatch')
        fields = {k: v for k, v in obj.items() if k not in ('rows', 'schema')}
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
        return compare(self.window.bounds, goal.comparison, goal.seconds*self.clip.clock)

    def as_dict(self):
        reel, win = self.clip, self.window
        loc = {key: reel.location(i) for key, i in zip(ROLES, self.points)}
        return dict(clip=reel.clip, video=reel.video, source=reel.source, revision=reel.revision,
                    interval=win.key, target=self.target, score=self.score, evidence=loc,
                    unknown_edge_frames=[reel.rows[i].frame for i in win.unknown_edges],
                    duration_ticks=[win.bounds.lo, win.bounds.hi], clock=reel.clock,
                    max_sample_gap_ticks=win.gap, status='sampled_candidate')


def _bind(reel, a, b, c, d):
    states = [s.held for s in reel.rows[a:d+1]]
    if states != [1] + [0]*(b-a-1) + [-1]*(c-b+1) + [0]*(d-c-1) + [1]:
        raise ValueError('mixed episodes or uncertain interior')
    unknown = tuple(i for i in range(a+1, d) if not reel.rows[i].held)
    bounds = Span(reel.tick(c)-reel.tick(b), reel.tick(d)-reel.tick(a))
    gap = max(reel.tick(i+1)-reel.tick(i) for i in range(a, d))
    key = signature([METHOD, reel.clip, reel.source, reel.revision,
                     reel.first, reel.origin, reel.offset, reel.step, reel.clock,
                     [[r.frame, r.pts, r.held] for r in reel.rows[a:d+1]]])
    return Window((a, b, c, d), unknown, bounds, gap, key)


def windows(reel, *, max_gap=4):
    """H+ / unknown* / free+ / unknown* / H+. Never bridge an unknown internal observation."""
    if not isinstance(reel, Reel) or not _uint(max_gap) or not max_gap:
        raise ValueError('expected reel and positive maximum gap in seconds')
    found, blocked = [], []
    held = [i for i, row in enumerate(reel.rows) if row.held == 1]
    for a, d in zip(held, held[1:]):
        if d == a+1:
            continue
        free = [i for i in range(a+1, d) if reel.rows[i].held == -1]
        reason = None
        if not free:
            reason = 'no_visible_free_hand_interval'
        elif len(free) != free[-1]-free[0]+1:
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
