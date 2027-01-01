"""Bind a two-picture search to a one-person local media collection.

Trusted input: the caller groups recordings of one person, pins each plan to an
index manifest, and supplies an independent observation source for verification.
The two pictures are a query allowance, not a limit on keyframe decoding.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy

from action_or_edge import Plan
from evidence_origin import Binding
from motion_events import Reel
from personal_reader import key, unpack
from personal_search import PersonalSearch
from request_journal import signature, dumps
from review_seek import Video
from wrist_index import decode


QUESTIONS = {
    'phone': '在我的录像里，找一次放下哑铃后再拿起前，手里拿着手机的间歇。',
    'head': '在我的录像里，找一次放下哑铃后再拿起前，手碰到头或脸的间歇。',
}


@dataclass(frozen=True)
class Recording:
    """One trusted catalog entry. Pin plan and binding together when indexing."""
    reel: Reel
    binding: Binding
    plan_key: str

    @classmethod
    def from_index(cls, reel, binding, plan):
        if not isinstance(plan, Plan):
            raise ValueError('need a search plan')
        item = cls(reel, binding, plan.contract())
        item.check(plan)
        return item

    def check(self, plan):
        r, b = self.reel, self.binding
        if not isinstance(r, Reel) or not isinstance(b, Binding) or not isinstance(plan, Plan):
            raise ValueError('missing recording, binding or plan')
        idx = plan.search.index
        if (b.reel != r.record()['checksum'] or b.video != r.source or idx.key != r.clip
                or self.plan_key != plan.contract() or len(r.rows) != len(idx.grip)):
            raise ValueError('another plan or media revision')
        for i, x in enumerate(r.rows):
            if (r.tick(i) != r.tick(0) + r.clock * i
                    or x.held != int(idx.grip[i] > 0) - int(idx.grip[i] < 0)
                    or x.score(plan.q.claim) != plan.q.score[i]):
                raise ValueError('index scores or one-second grid differ')
        if r.path and r.path != decode(list(idx.grip), list(idx.lock),
                                       list(range(len(r.rows))), 1, idx.tracking):
            raise ValueError('different inferred path')
        return signature([b.fingerprint, self.plan_key])

    def check_media(self, video, plan):
        if not isinstance(video, Video):
            raise ValueError('need a local video handle')
        r, b = self.reel, self.binding
        b.require(r, video.archive)
        if (video.source != b.video or video.name != b.grid or
                video.archive.clock != r.clock or len(video.entries) != len(r.rows) or
                video.archive.info['pose'].get('pts_step', 1) != r.step):
            raise ValueError('wrong recording, grid or timeline')
        selected = set(plan.search.index.valid)
        for i, row in enumerate(video.archive.rows):
            point = r.location(i)
            if ((point['media_frame'], point['pts'], point['tick'] - r.offset)
                    != (row['frame'], row['pts'], row['tick']) or
                    (i in selected and set(row['hands']) != {'0', '1'})):
                raise ValueError('mismatched timeline or incomplete wrist slot')


def _scope(service, records, question, revision):
    if (not isinstance(service, PersonalSearch) or type(records) is not dict
            or set(records) != set(service.items) or not records
            or any(not isinstance(item, Recording) for item in records.values())
            or type(question) is not str or question != QUESTIONS.get(service.claim)
            or type(revision) is not str or not revision.strip()):
        raise ValueError('check the recording set, question and reader revision')
    marks = {}
    seen = set()
    for name, plan in service.items.items():
        rec = records[name]
        if (name != rec.reel.clip or rec.reel.source in seen or
                plan.q.claim != service.claim):
            raise ValueError('duplicate media or inconsistent claim')
        seen.add(rec.reel.source)
        marks[name] = rec.check(plan)
    return signature([service.seal(), marks, question, revision])


def _decision(service, records, body, tape):
    picked = body['choice']
    if picked is None:
        return {'status': 'unresolved', 'continuous': False, 'reason': 'no_unique_supported_candidate'}
    name, i = picked['file'], picked['tick']
    rec = records[name]
    r = rec.reel
    reviews = [j for j, entry in enumerate(tape)
               if entry['clip'] == name and entry['index'] == i and entry['task'] == 'action']
    if len(reviews) != 1 or not picked['confirmed_action'] or picked['continuity']:
        raise ValueError('missing action evidence')
    j = reviews[0]
    a, b, c, d = picked['span']
    if not (a < b <= i <= c < d < len(r.rows)):
        raise ValueError('action outside the proposed interval')
    # A signed grip vote is a model observation. Do not infer continuity,
    # an exact contact frame or object identity from the four index samples.
    def ref(i):
        hit = next((h for h, row in enumerate(tape)
                    if row['clip'] == name and row['index'] == i), None)
        return dict(index=i, location=r.location(i), review=hit,
                    new_vote=None if hit is None else body['reviews'][hit]['vote']['held'])
    return dict(status='candidate', clip=name, video=r.video, source=r.source,
                action=service.claim, sample=ref(i), evidence=tape[j]['photo']['rgb'],
                left=[ref(a), ref(b)], right=[ref(c), ref(d)], continuous=False,
                conflicts=list(picked['conflicts']))


def inspect(service, records, question, attach, observe, revision):
    """Attach only the files visited by the search. Return a replayable receipt.

    attach(recording) opens a Video from a trusted clock. observe(rgb,claim,task)
    returns a personal_reader record. A missing record never triggers a guess.
    """
    if not callable(attach) or not callable(observe):
        raise ValueError('missing media or observation provider')
    stamp = _scope(service, records, question, revision)
    media, pixels, tape = {}, [], []

    def read(name, i, claim, task):
        rec = records[name]
        if name not in media:
            v = attach(rec)
            rec.check_media(v, service.items[name])
            media[name] = v
        v = media[name]
        photo, rgb = v.read(i)
        at = rec.reel.location(i)
        code = key(rgb)
        if (photo['index'] != i or photo['rgb'] != code or
                photo['archive'] != rec.binding.archive or photo['source'] != rec.reel.source
                or photo['clock'] != at['clock'] or photo['frame'] != at['media_frame']
                or photo['pts'] != at['pts']):
            raise ValueError('picture belongs to a different position')
        observation = deepcopy(observe(rgb, claim, task))
        rows = unpack(revision, code, claim, task, observation)
        if key(rgb) != code:
            raise ValueError('picture changed during inference')
        tape.append(dict(clip=name, index=i, task=task, location=at, photo=photo,
                         model=observation))
        pixels.append(rgb)
        return rows

    trace = service.inspect(read)
    body = trace['body']
    for name, video in media.items():
        records[name].check_media(video, service.items[name])
        video._check()
    if (stamp != _scope(service, records, question, revision) or
            len(tape) != body['images'] or len(tape) > 2 or
            any(key(pic) != row['photo']['rgb'] for row, pic in zip(tape, pixels))):
        raise ValueError('evidence changed during the request')
    result = _decision(service, records, body, tape)
    output = dict(schema='personal-session-v1', question=question, catalog=stamp,
                  revision=revision, evidence=tape, search=trace, result=result,
                  cost=dict(images=len(tape), rows=4*len(tape), visual_tokens=100*len(tape)))
    return dict(body=output, checksum=signature(output))


def verify(service, records, question, attach, lookup, revision, receipt):
    """Seek again and require independent, exact observations for this request."""
    if type(receipt) is not dict:
        raise ValueError('missing receipt')
    try:
        actual = inspect(service, records, question, attach, lookup, revision)
    except KeyError as exc:
        raise ValueError('missing trusted input') from exc
    if dumps(actual) != dumps(receipt):
        raise ValueError('session did not reproduce')
    return actual['body']['result']
