"""One local replay per physical interval, several question-specific observations.

Use an immutable source-and-clock identity across projections. The session keeps
its native prediction IDs, claims, disputes and revisions in the audit trail.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile

from contact_check import CheckedSession, describe
from motion_events import Proposal
from motion_replay import digest, export_clip
from motion_session import clock_text
from region_session import AreaSession
from request_journal import signature, dumps


def identity(p):
    """Fingerprint a *place*, not a claim about whether it is correct."""
    if not isinstance(p, Proposal):
        raise ValueError('proposal required')
    r = p.clip
    return signature(['motion-place-v1', r.source,
                      r.first, r.origin, r.offset, r.clock, r.step,
                      [[r.rows[i].frame, r.rows[i].pts] for i in p.window.positions]])


def marker(p, area):
    location = p.clip.location(p.at)
    return dict(place=identity(p), relation=area or p.target,
                prediction=p.window.key, revision=p.clip.revision, anchor=location)


def resolve_clip(p, document):
    """Join additional observations only when both the media and clocks match."""
    body = document['review']
    if document.get('checksum') != signature(body):
        raise ValueError('damaged delivery')
    row = body['proposal']
    if row['source'] != p.clip.source:
        raise ValueError('changed source')
    edges = ('before', 'released', 'last_free', 'after')
    for role, pos in zip(edges, p.window.positions):
        left = row['evidence'][role]
        right = p.clip.location(pos)
        if any(left[k] != right[k] for k in ('frame','media_frame','pts','tick','step','clock')):
            raise ValueError('changed place')
    ticks = body['original_pts']
    if (len(ticks) != body['frames'] or
            any(type(n) is not int for n in ticks) or
            any(a >= b for a,b in zip(ticks,ticks[1:]))):
        raise ValueError('bad replay clock')
    i = body['review']['before']['frame']
    start = p.clip.rows[p.points[0]].frame
    for j in range(p.points[0], p.points[-1]+1):
        src = p.clip.rows[j]
        frame = src.frame - start + i
        if not (0 <= frame < len(ticks) and ticks[frame] == src.pts):
            raise ValueError('changed observation clock')
    frame = p.clip.rows[p.at].frame - start + i
    return dict(video=body['video'], frame=frame, pts=ticks[frame],
                seconds=float(Fraction((ticks[frame]-ticks[0])*p.clip.step, p.clip.clock)))


@dataclass(frozen=True)
class Turn:
    question: str
    receipt: str
    ref: Proposal | None
    observation: Proposal | None
    area: str | None


class EvidenceThread:
    """One user, one index. Rejections never create a new supported observation."""

    def __init__(self, session):
        if not isinstance(session, AreaSession) or session.current is not None or session.session.options:
            raise ValueError('need a new empty area session')
        self.reader = session
        self.turns = []
        self._active = None

    def ask(self, query):
        if type(query) is not str:
            raise ValueError('expected query text')
        if self.reader.current is not self._active:
            raise ValueError('session modified outside the thread')
        prior = self._active
        reply = self.reader.respond(query)
        cur = self.reader.current
        selected = reply.get('status') == 'selected' or reply['kind'] == 'selected'
        new = cur if selected else None
        if new is not None and reply['kind'] == 'inside' and identity(prior) != identity(new):
            raise RuntimeError('same-interval follow-up moved the anchor')
        if new is not None and reply['kind'] == 'previous':
            if (prior is None or prior.clip.source != new.clip.source or
                    new.clip.tick(new.points[-1]) > prior.clip.tick(prior.points[0])):
                raise RuntimeError('invalid earlier event')
        if cur is not None and new is None and cur != prior:
            raise RuntimeError('focus changed without selection')
        area = self.reader.index.area(new) if new is not None else None
        focus = identity(cur) if cur is not None else None
        support = marker(new, area) if new is not None else None
        record = dict(answer=reply, place=focus,
                      before=identity(prior) if prior is not None else None,
                      observation=support, question=query, number=len(self.turns)+1)
        self._active = cur
        self.turns.append(Turn(query, dumps(record), cur, new, area))
        return json.loads(self.turns[-1].receipt)

    def transcript(self):
        rows = [json.loads(turn.receipt) for turn in self.turns]
        return dict(schema='motion-conversation-v1', reader=getattr(
            self.reader, 'reader', self.reader.index.key), history=rows)

    def export(self, media, destination, *, pad=1):
        """Create a new bundle atomically. Failed and duration turns emit no extra movie."""
        if type(pad) is not int or not 0 <= pad <= 10:
            raise ValueError('invalid time padding')
        dest = Path(destination).absolute()
        if dest.exists() or dest.is_symlink() or not self.turns:
            raise ValueError('expected a new directory and a nonempty thread')
        dest.parent.mkdir(parents=True, exist_ok=True)
        record = self.transcript()
        clips, links = {}, {}
        # Stage privately. Never replace a file from an earlier delivery.
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            directory = Path(tmp)/'bundle'
            directory.mkdir()
            for item, row in zip(self.turns, record['history']):
                p = item.observation
                if p is None:
                    continue
                self.reader.index.area(p)
                key = identity(p)
                if key not in clips:
                    path = directory/(key+'.mp4')
                    clips[key] = export_clip(p, media, path, pad=pad)
                row['play'] = resolve_clip(p, clips[key])
                links.setdefault(key, []).append(row['number'])
            record['media'] = {k:dict(turns=links[k], video=v['review']['video'],
                frames=v['review']['frames'], sha256=v['review']['sha256'], review=v['checksum'])
                for k,v in clips.items()}
            manifest = dict(record=record, checksum=signature(record))
            (directory/'conversation.json').write_text(
                json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
            self.verify(directory)
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            os.rename(directory, dest)
        return manifest

    def verify(self, directory):
        """Replay the manifest against this session, the sidecars, and exported bytes."""
        folder = Path(directory)
        doc = json.loads((folder/'conversation.json').read_bytes())
        expected = self.transcript()
        records = {}
        for turn, row in zip(self.turns, expected['history']):
            p = turn.observation
            if p is None:
                continue
            key = identity(p)
            if key not in records:
                side = json.loads((folder/(key+'.review.json')).read_bytes())
                review = side['review']
                if (review['video'] != key+'.mp4' or review['sha256'] != digest(folder/review['video'])
                        or review['proposal'] != p.as_dict()
                        or review['reel'] != p.clip.record()['checksum']):
                    raise ValueError('review file changed')
                records[key] = (side, [])
            side, visits = records[key]
            row['play'] = resolve_clip(p, side)
            visits.append(row['number'])
        expected['media'] = {k:dict(turns=visits,video=k+'.mp4',frames=d['review']['frames'],
            sha256=d['review']['sha256'],review=d['checksum'])for k,(d,visits)in records.items()}
        required = {'conversation.json'} | {k+s for k in records for s in ('.mp4','.review.json')}
        if ({p.name for p in folder.iterdir()} != required or
                dumps(doc) != dumps(dict(record=expected, checksum=signature(expected)))):
            raise ValueError('conversation does not match the query history')
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('sidecars', type=Path)
    parser.add_argument('questions', nargs='+')
    parser.add_argument('--clip')
    parser.add_argument('--policy', choices=['mean','both','margin'], default='mean')
    parser.add_argument('--cutoff', type=float)
    parser.add_argument('--media', type=Path)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    if (args.media is None) != (args.export is None):
        parser.error('specify --media and --export together')
    session = CheckedSession.open(args.library, args.sidecars, clip=args.clip,
                                  policy=args.policy, cutoff=args.cutoff)
    runner = EvidenceThread(session)
    for query in args.questions:
        row = runner.ask(query)
        if not args.json:
            print(query)
            print(describe(row['answer']))
            if row['place']:
                print('当前间歇', row['place'][:12])
    manifest = runner.export(args.media, args.export) if args.export else None
    if args.json:
        print(dumps(manifest or runner.transcript()))
    elif manifest:
        print('已保存', len(manifest['record']['media']), '段回放')
        for row in manifest['record']['history']:
            if 'play' in row:
                print('第', row['number'], '问', row['play']['video'], clock_text(row['play']['seconds']))


if __name__ == '__main__':
    main()
