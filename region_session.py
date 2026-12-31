"""Query fine contact evidence in the *same* single-person video timeline.

The small grammar preserves four disjunctions. For example evidence for
"ear OR temple" cannot confirm "ear". Unknown or missing observations
never count as support. A contact match is a candidate for visual review.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
from unicodedata import normalize

from break_plan import Goal, clean
from motion_events import Proposal, Reel
from motion_session import (Session, Library, load_reels, parse, human, END,
                            PREFIX, REL, GRIP, PREV, clock_text)
from motion_continuity import support
from request_journal import signature, dumps


AREAS = {
    'A': '额头、头顶、头发或后脑',
    'B': '嘴、下巴或下颌',
    'C': '眉眼、鼻子或面颊',
    'D': '耳朵或太阳穴',
}
ALLOWED = {
    'A': ('额头头顶头发或后脑', '额头头顶头发或后脑勺', '额头头发头顶或后脑'),
    'B': ('嘴下巴或下颌', '嘴巴下巴或下颌'),
    'C': ('眉眼鼻子或面颊', '眼睛眉毛鼻子或面颊', '眼睛眉毛鼻子或脸颊'),
    'D': ('耳朵或太阳穴', '耳廓或太阳穴', '太阳穴或耳朵', '太阳穴或耳廓'),
}
SCHEMA = 'motion-areas-v1'
HIT = r'(?:用)?手(?:指|掌)?(?:碰|摸|接触|触碰|触)(?:到|了|过|着)?(?:自己的?)?'


def fine_request(text):
    """Return a region only if the complete query is understood."""
    s = re.sub(r'[\s?。、,!]', '', normalize('NFKC', clean(text)))
    for code, alternatives in ALLOWED.items():
        name = '(?:' + '|'.join(map(re.escape, alternatives)) + ')'
        if re.fullmatch('(?:' + PREFIX + ')?' + REL + GRIP + HIT + name + END, s):
            return 'search', code
        if re.fullmatch(PREV + HIT + name + END, s):
            return 'previous', code
        if re.fullmatch(r'(?:那)?这(?:一次|一段|次|段|个间歇)(?:也|有没有|是否|还|期间)?'
                        + HIT + name + r'(?:吗|了吗|没有)?', s):
            return 'inside', code
    return None


@dataclass(frozen=True)
class Scores:
    """Five-way scores relative to no contact. None means no valid read."""
    reel: Reel
    revision: str
    crops: tuple[str | None, ...]
    scores: tuple[tuple[float, ...] | None, ...]

    def __post_init__(self):
        def valid(s):
            return type(s) is str and re.fullmatch('[a-f0-9]{64}', s)
        if (not isinstance(self.reel, Reel) or not valid(self.revision) or
                type(self.crops) is not tuple or type(self.scores) is not tuple or
                not len(self.scores) == len(self.crops) == len(self.reel.rows)):
            raise ValueError('bad area index')
        for crop, val in zip(self.crops, self.scores):
            if crop is not None and not valid(crop):
                raise ValueError('invalid crop identity')
            if val is not None and (crop is None or type(val) is not tuple or len(val) != 4 or
                    not all(type(v) in (float, int) and math.isfinite(v) for v in val)):
                raise ValueError('invalid visual evidence')

    def record(self):
        rows = [[r.frame, r.pts, h, list(v) if v is not None else None]
                for r, h, v in zip(self.reel.rows, self.crops, self.scores)]
        body = dict(schema=SCHEMA, reel=self.reel.record()['checksum'], code=self.revision,
                    labels=AREAS, rows=rows)
        return dict(body=body, checksum=signature(body))

    @classmethod
    def load(cls, reel, record):
        try:
            body = record['body']
            obj = cls(reel, body['code'], tuple(v[2] for v in body['rows']),
                      tuple(None if v[3] is None else tuple(v[3]) for v in body['rows']))
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('bad area record') from exc
        if not isinstance(record, dict) or dumps(obj.record()) != dumps(record):
            raise ValueError('stale or foreign area evidence')
        return obj

    def project(self, area):
        """One strictly winning contact class per frame, above background."""
        j = tuple(AREAS).index(area)
        def value(v):
            if v is None or v[j] <= 0 or v[j] != max(v) or v.count(v[j]) != 1:
                return 0.
            return v[j]
        rows = tuple(replace(x, head=value(v)) for x, v in zip(self.reel.rows, self.scores))
        rev = signature([SCHEMA, self.reel.revision, self.revision, area, 'strict-winner'])
        return replace(self.reel, revision=rev, rows=rows)


class AreaIndex:
    def __init__(self, scores, *, max_gap=4):
        scores = tuple(scores)
        if not scores or not all(isinstance(s, Scores) for s in scores):
            raise ValueError('empty or invalid area index')
        if len(set(s.revision for s in scores)) != 1:
            raise ValueError('mixed area readers')
        self.base = Library((s.reel for s in scores), max_gap=max_gap)
        self.scores = {s.reel.clip: s for s in scores}
        self.by_area = {None: self.base}
        for area in AREAS:
            self.by_area[area] = Library((s.project(area) for s in scores), max_gap=max_gap)
        self.key = signature([SCHEMA, self.base.key, sorted(s.record()['checksum'] for s in scores)])

    @classmethod
    def open(cls, library, sidecars):
        def read(reel):
            path = Path(sidecars) / (reel.clip+'.areas.json')
            return Scores.load(reel, json.loads(path.read_bytes()))
        return cls(map(read, load_reels(library)))

    def area(self, proposal):
        for code, lib in self.by_area.items():
            if proposal.clip.revision == lib.revision:
                lib.validate(proposal)
                return code
        raise ValueError('event outside the index')

    def event(self, proposal):
        code = self.area(proposal)
        obj = self.scores[proposal.clip.clip]
        row = proposal.as_dict()
        row['catalog'] = self.key
        if code is not None:
            row.update(area=code, scope_label=AREAS[code], crop=obj.crops[proposal.at],
                       margins=list(obj.scores[proposal.at]), evidence_kind='candidate_only')
        return row


class AreaSession:
    """Switch relations while keeping the same clip and the bracket of interest."""
    def __init__(self, index, *, clip=None, k=5):
        if not isinstance(index, AreaIndex):
            raise ValueError('expected AreaIndex')
        self.index = index
        self.session = Session(index.base, clip=clip, k=k)

    @property
    def current(self):
        return self.session.current

    def _values(self, reply, candidates):
        reply.update(catalog=self.index.key)
        if 'event' in reply:
            reply['event'] = self.index.event(self.current)
        if 'matches' in reply:
            reply['matches'] = [self.index.event(p) for p in candidates]
        return reply

    def _ancestor(self, kind, area, goal):
        focus = self.current
        if focus is None:
            raise ValueError('select_one_first')
        self.index.area(focus)
        k = focus.clip.clip
        lib = self.index.by_area[area]
        groups = lib.events[k, goal.target]
        # All projections come from the same raw reel. Their revisions are
        # deliberately distinct, so join by the four immutable row indices.
        a = focus.points[0]
        if kind == 'inside':
            seq = [g for g in groups if g[0].window.positions == focus.window.positions]
        else:
            seq = [g for g in groups if g[0].points[-1] <= a]
        items = seq[-1] if seq else ()
        reply = dict(kind=kind, scope=k, catalog=self.index.key, plan=goal.record(),
                     requested_area=area, based_on=focus.window.key, coverage='sampled_only',
                     matches=[], review=[], focused=focus.window.key)
        if kind == 'previous':
            reply['earlier_than'] = focus.window.key
        if kind == 'previous' and items:
            issues = {key: list(support(p, max_gap=lib.max_gap).issues)
                      for key, p in [('current', focus), ('previous', items[0])]}
            if any(issues.values()):
                self.session.options = ()
                return dict(reply, issues=issues, status='insufficient_support',
                            withheld=[self.index.event(p) for p in items])
        if not items:
            self.session.options = ()
            return dict(reply, status='no_supported_candidate')
        result = Session(lib, clip=self.session.clip, k=self.session.k)
        result.options = items
        if len(items) == 1:
            result.current = items[0]
        self.session = result
        reply.update(status='selected' if self.current else 'select_one_first',
                     focused=self.current.window.key if self.current else None)
        return self._values(reply, items)

    def ask(self, query):
        fine = fine_request(query)
        if fine:
            kind, area = fine
            goal = Goal('head')
        else:
            kind, goal, strict = parse(query)
            if kind == 'duration':
                return self._values(self.session.duration(*goal, continuous=strict), ())
            if kind == 'select':
                return self._values(self.session.select(goal), ())
            area = None
        if kind in ('previous', 'inside'):
            return self._ancestor(kind, area, goal)
        new = Session(self.index.by_area[area], clip=self.session.clip, k=self.session.k)
        reply = new.locate(goal)
        self.session = new
        return self._values(dict(reply, requested_area=area), new.options)

    def respond(self, query):
        try:
            return self.ask(query)
        except ValueError as exc:
            if str(exc) not in ('select_one_first', 'invalid_selection', 'unsupported_request', 'invalid_input'):
                raise
            status = 'unsupported_request' if str(exc) == 'invalid_input' else str(exc)
            return dict(kind='clarify', status=status, options=len(self.session.options),
                        focused=self.current.window.key if self.current else None)


def render(reply):
    if reply.get('status') == 'unsupported_request':
        return '暂不支持这组限定，保留原结果。可查手碰头脸、手持手机，或以下任一完整分组。\n' + '\n'.join(AREAS.values())
    if reply.get('requested_area') and not reply.get('matches') and not reply.get('withheld'):
        return '采样画面缺少足够证据确认手碰' + AREAS[reply['requested_area']] + '。'
    values = human(reply)
    row = reply.get('event') or next(iter(reply.get('matches', ())), {})
    if 'area' in row:
        values = values.replace('碰头脸候选', '碰' + row['scope_label'] + '候选')
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library')
    p.add_argument('areas')
    p.add_argument('queries', nargs='+')
    p.add_argument('--clip')
    p.add_argument('--top', type=int, default=5)
    p.add_argument('--json', action='store_true')
    p.add_argument('--media')
    p.add_argument('--export')
    a = p.parse_args()
    if bool(a.media) != bool(a.export):
        p.error('supply --media and --export together')
    s = AreaSession(AreaIndex.open(a.library, a.areas), clip=a.clip, k=a.top)
    if a.export:
        from motion_replay import export_clip
        folder = Path(a.export)
        folder.mkdir(parents=True, exist_ok=False)
    seen = {}
    for q in a.queries:
        r = s.respond(q)
        if (a.export and s.current and
                (r['kind'] in ('selected', 'duration') or r.get('status') == 'selected')):
            row = s.current
            tag = s.index.area(row) or row.target
            name = f'{row.clip.clip}_{tag}_{row.clip.rows[row.at].frame}.mp4'
            if name not in seen:
                report = export_clip(row, a.media, folder / name)['review']
                seen[name] = dict(file=name, at=report['review']['action']['seconds'], sha256=report['sha256'])
            r['replay'] = seen[name]
        if a.json:
            print(dumps(r))
        else:
            print(render(r))
            if 'replay' in r:
                print('  回放', r['replay']['file'], clock_text(r['replay']['at']))


if __name__ == '__main__':
    main()
