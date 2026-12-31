"""Audit a minimum rest duration against fresh wrist evidence.

A detected grip can split the candidate. A few negative observations cannot
establish continuity. Bounds are conditional on the predicted endpoint grips
and on the positive observations explicitly listed in the result.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from break_plan import Goal, GRIP
from contact_check import CheckedSession
from episode_video import Archive, SIZE, SCHEMA
from evidence_thread import EvidenceThread, identity
from motion_events import Proposal
from motion_replay import digest
from request_journal import signature, dumps
from wrist_index import aligned, reduce_hands


@dataclass(frozen=True)
class Schedule:
    """A second sampling phase. No hand boxes, labels or model scores."""
    source: str
    clock: int
    step: int
    # (display number relative to the file, native PTS), beginning at frame zero
    slots: tuple[tuple[int, int], ...]

    @classmethod
    def from_archive(cls, archive):
        return cls(archive.info['source'], archive.clock, archive.info['pose'].get('pts_step', 1),
                   tuple((r['frame'], r['pts']) for r in archive.rows))

    def eligible(self, p):
        r = p.clip
        if (self.source != r.source or type(self.clock) is not int or type(self.step) is not int
                or (self.clock,self.step) != (r.clock,r.step)):
            raise ValueError('different video or time base')
        if (type(self.slots) is not tuple or not self.slots or
                any(type(z) is not tuple or len(z) != 2 or any(type(i) is not int for i in z)
                    for z in self.slots) or self.slots[0] != (0,r.origin) or
                any(a >= c or b >= d for (a,b),(c,d) in zip(self.slots,self.slots[1:]))):
            raise ValueError('invalid sampling clock')
        seen = {row.frame-r.first:row.pts for row in r.rows}
        merged = dict(seen)
        for f,t in self.slots:
            if merged.setdefault(f,t) != t:
                raise ValueError('frame timestamp changed')
        timeline = sorted(merged.items())
        if any(a[1] >= b[1] for a,b in zip(timeline,timeline[1:])):
            raise ValueError('clocks cross')
        _,b,c,_ = p.window.positions
        return {i:r.offset+(t-r.origin)*r.step for i,(f,t) in enumerate(self.slots)
                if f not in seen and r.rows[b].pts < t < r.rows[c].pts}

    def where(self, r, i):
        f,t = self.slots[i]
        u = r.offset+(t-r.origin)*r.step
        return dict(index=i, frame=r.first+f, media_frame=f, pts=t, tick=u, step=r.step,
                    clock=r.clock, seconds=u/r.clock, playback=(u-r.offset)/r.clock)


def _bounds(cuts, anchor):
    pos = bisect_left(cuts,anchor)
    return dict(around_action=0 if cuts[pos]==anchor else cuts[pos]-cuts[pos-1],
                anywhere=max(y-x for x,y in zip(cuts,cuts[1:])))


def _excluded(hi, op, threshold):
    return hi < threshold or (op=='gt' and hi==threshold)


def _state(votes):
    if type(votes) not in (tuple,list) or len(votes)!=2:
        raise ValueError('two wrist slots required')
    left,right = map(aligned,votes)
    _,positive,negative = reduce_hands(left,right)
    return 1 if positive>0 else -1 if negative else 0


POLICIES = ('action','even','split','dispute')


def probe(p, goal, schedule, observe, *, budget=2, policy='action'):
    """observe(location) is called only for charged reads. One call = at most two wrists."""
    if (not isinstance(p,Proposal) or not isinstance(goal,Goal) or
            goal.target!=p.target or goal.comparison not in ('ge','gt') or
            type(budget) is not int or not 0 <= budget <= 32 or policy not in POLICIES or
            not isinstance(schedule,Schedule) or not callable(observe)):
        raise ValueError('expected a minimum-duration plan and a bounded wrist reader')
    r = p.clip
    pool = schedule.eligible(p)
    a,b,c,d = p.window.positions
    origin,limit = r.tick(a),r.tick(d)
    current = r.tick(p.at)
    cuts = [origin,limit]
    start = _bounds(cuts,current)
    threshold = goal.seconds*r.clock
    op = goal.comparison
    logs,checked = [],set()
    conflicts = [r.tick(i) for i in p.window.disputed if b < i < c]
    while len(logs)<budget and pool:
        prev = _bounds(cuts,current)
        if _excluded(prev['anywhere'],op,threshold):
            break
        idx = len(logs)+1
        def priority(i):
            t = pool[i]
            future = _bounds(sorted(cuts+[t]),current)
            lo = max(x for x in cuts if x<t)
            hi = min(x for x in cuts if x>t)
            margin = min(t-lo,hi-t)
            if policy=='even':
                return -abs((t-r.tick(b))*(budget+1)-idx*(r.tick(c)-r.tick(b))),-t
            if policy=='split':
                return margin,-t
            if policy=='dispute' and any(x not in checked for x in conflicts):
                return -min(abs(x-t) for x in conflicts if x not in checked),-t
            return (int(_excluded(future['around_action'],op,threshold)),
                    -future['around_action'], -future['anywhere'], margin, -t)
        i = max(pool,key=priority)
        t = pool.pop(i)
        where = schedule.where(r,i)
        if conflicts and policy=='dispute':
            left = [x for x in conflicts if x not in checked]
            if left:
                checked.add(min(left,key=lambda x:(abs(t-x),x)))
        hypothetical = _bounds(sorted(cuts+[t]),current)
        votes = observe(dict(where))
        state = _state(votes)
        if state>0:
            cuts.append(t)
            cuts.sort()
        logs.append(dict(at=where, prediction=state, before=prev, if_grip=hypothetical,
                         votes=json.loads(dumps(votes)), after=_bounds(cuts,current)))
    end = _bounds(cuts,current)
    statuses = {k:'exclude' if _excluded(v,op,threshold) else 'review'
                for k,v in end.items()}
    cost = sum(pair is not None for x in logs for pair in x['votes'])
    return dict(schema='motion-minimum-v1', place=identity(p), source=r.source,
                interval=p.window.key, at=r.location(p.at), goal=goal.record(), clock=r.clock,
                policy=policy, budget=budget, reads=len(logs), crops=cost, decoder_rows=2*cost,
                remaining_positions=len(pool), disputed=[r.location(i) for i in p.window.disputed],
                prior_upper_ticks=start, upper_ticks=end, conditional=statuses, observations=logs,
                continuity_verified=False, possible_interruption=bool(len(cuts)>2),
                assumptions='predicted_endpoints_and_reported_positive_grips')


def check_turn(thread, schedule, observe, **kwargs):
    if not isinstance(thread,EvidenceThread) or not thread.turns:
        raise ValueError('expected an active conversation')
    turn = thread.turns[-1]
    row = json.loads(turn.receipt)
    q = row['answer']
    if (turn.ref is None or thread.reader.current is not turn.ref or
            q['kind']!='duration' or q['continuous'] is not True or
            row['place']!=identity(turn.ref) or q['event']['interval']!=turn.ref.window.key):
        raise ValueError('ask about continuity of the current selection first')
    value = probe(turn.ref, Goal(**q['plan']), schedule, observe, **kwargs)
    value.update(turn=row['number'], request=signature(row), sampled=q['sampled'])
    return value


def validate_pixels(p, archive, media, observations):
    """Independently verify charged crops against displayed frames. Decoding cost is separate."""
    import av
    import cv2
    r = p.clip
    grid = Schedule.from_archive(archive)
    valid = grid.eligible(p)
    if signature(dict(schema=SCHEMA,info=archive.info,timeline=archive.rows)) != archive.version:
        raise ValueError('changed archive content')
    root = Path(media).resolve(strict=True)
    file = (root/r.video).resolve(strict=True)
    if file.parent!=root or not file.is_file() or digest(file)!=r.source:
        raise ValueError('changed recording')
    look,records = {},{}
    for obs in observations:
        j = obs['at']['index']
        if (type(j) is not int or j not in valid or
                dumps(obs['at'])!=dumps(grid.where(r,j))):
            raise ValueError('unknown read')
        hands = archive.rows[j]['hands']
        if {str(h) for h,row in enumerate(obs['votes']) if row is not None} != set(hands):
            raise ValueError('votes for wrong wrist slots')
        look[obs['at']['media_frame']] = j
    timeline = {s.frame-r.first:s.pts for s in r.rows[p.points[0]:p.points[-1]+1]}
    timeline.update({f:archive.rows[j]['pts'] for f,j in look.items()})
    stop = max(timeline)
    with av.open(str(file)) as src:
        base = Fraction(r.step,r.clock)
        if len(src.streams.video)!=1 or src.streams.video[0].time_base!=base:
            raise ValueError('different media clock')
        stream = src.streams.video[0]
        stream.thread_count = 1
        previous = None
        for f,pic in enumerate(src.decode(stream)):
            if (pic.time_base!=base or pic.pts is None or (not f and pic.pts!=r.origin)
                    or (previous is not None and pic.pts<=previous)
                    or timeline.pop(f,pic.pts)!=pic.pts):
                raise ValueError('decoded clock mismatch')
            previous = pic.pts
            if f in look:
                j = look[f]
                bgr = pic.to_ndarray(format='bgr24')
                if (bgr.shape[:2]!=(archive.info['height'],archive.info['width'])):
                    raise ValueError('image dimensions changed')
                row = archive.rows[j]
                for box in row['hands'].values():
                    x,y,x1,y1 = box['box']
                    method = cv2.INTER_AREA if x1-x>=SIZE else cv2.INTER_LINEAR
                    raw = cv2.resize(bgr[y:y1,x:x1,::-1],(SIZE,SIZE),interpolation=method)
                    if next(archive.pixels([box['rgb']]))!=raw.tobytes():
                        raise ValueError('wrist pixels do not match')
                records[str(j)] = dict(hands=row['hands'],pts=pic.pts,
                                        bgr=sha256(bgr.tobytes()).hexdigest())
            if f>=stop:
                break
    if timeline or len(records)!=len(look) or digest(file)!=r.source:
        raise ValueError('incomplete or changed recording')
    return dict(archive=archive.version, frames=records, decoded=stop+1)


class WristReader:
    """Local GLM inference. Only the selected positions enter the model."""
    def __init__(self, archive, load):
        self.archive,self.load = archive,load
        self.model = None
        self.inputs = 0

    def __call__(self, loc):
        from PIL import Image
        j = loc['index']
        row = self.archive.rows[j]
        if (row['frame'],row['pts'])!=(loc['media_frame'],loc['pts']):
            raise ValueError('read shifted')
        ids = sorted(row['hands'])
        votes = [None,None]
        if not ids:
            return votes
        photos = [Image.frombytes('RGB',(SIZE,SIZE),buf)
                  for buf in self.archive.pixels([row['hands'][k]['rgb'] for k in ids])]
        if self.model is None:
            self.model = self.load()
        m = self.model
        with m.torch.inference_mode():
            layout,tokens = m.encode(photos,SIZE)
            for k in ids:
                votes[int(k)] = []
            for flip in (False,True):
                q = m.prepare(GRIP,flip,SIZE,len(ids))
                out = m.forward(layout,tokens,q)
                if not m.torch.isfinite(out).all().item():
                    raise ValueError('invalid grip logits')
                for k,a,b,c in zip(ids,out[:,32].tolist(),out[:,33].tolist(),out.argmax(1).tolist(),strict=True):
                    votes[int(k)].append([a,b,int(c)])
                self.inputs += int(q.input_ids.numel())
        return votes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('library','sidecars','media','archive','model'):
        parser.add_argument(name,type=Path)
    parser.add_argument('questions',nargs='+')
    parser.add_argument('--clip')
    parser.add_argument('--budget',type=int,default=2)
    parser.add_argument('--policy',choices=POLICIES,default='action')
    args = parser.parse_args()
    from bank_query import local_reader
    thread = EvidenceThread(CheckedSession.open(args.library,args.sidecars,clip=args.clip))
    for q in args.questions:
        thread.ask(q)
    archive = Archive(args.archive)
    reader = WristReader(archive,lambda:local_reader(args.model))
    result = check_turn(thread,Schedule.from_archive(archive),reader,
                        budget=args.budget,policy=args.policy)
    result['pixels'] = validate_pixels(thread.reader.current,archive,args.media,result['observations'])
    result['input_tokens'] = reader.inputs
    result['producer'] = reader.model.producer if reader.model else None
    body = dict(conversation=thread.transcript(),supplement=result)
    print(dumps(dict(record=body,checksum=signature(body))))


if __name__=='__main__':
    main()
