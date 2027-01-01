"""A user may explicitly ask for a previous phone *instant*, without a rest claim.

This read-only response neither creates a rest nor moves the conversation focus.
Its source must be the same indexed file as the currently selected interval.
"""
from __future__ import annotations

from dataclasses import asdict,replace

from claim_reader import key, require
from claim_revisit import prepare, run as inspect_claim, Slot
from evidence_thread import EvidenceThread, identity
from evidence_origin import Binding
from library_session import CollectionSession
from request_journal import signature, dumps
from review_seek import Video
from review_session import verify_clock


QUESTION='只看同一录像这次间歇之前手持手机的一帧，不要求确认哪次间歇。'


def _origin(thread):
    if (not isinstance(thread,EvidenceThread) or not isinstance(thread.reader,CollectionSession)
            or not thread.turns or thread.reader.current is None):
        raise ValueError('select a rest in a collection first')
    p=thread.reader.current
    if (p is not thread.turns[-1].ref or thread.transcript()['history'][-1]['place']!=identity(p)):
        raise ValueError('inconsistent focus')
    k=p.clip.clip
    r=thread.reader.collection.books[k].reel
    if (len(r.rows)!=len(p.clip.rows) or
            replace(p.clip,revision=r.revision,rows=tuple(replace(x,head=y.head)
                for x,y in zip(p.clip.rows,r.rows)))!=r):
        raise ValueError('focus did not come from this source index')
    return p,r


def plan(thread,video,binding,question):
    if type(question) is not str or question!=QUESTION:
        raise ValueError('the request must explicitly specify a moment')
    if not isinstance(video,Video) or not isinstance(binding,Binding):
        raise ValueError('a bound source is required')
    p,reel=_origin(thread)
    verify_clock(p,video.archive)
    binding.require(reel,video.archive)
    if video.source!=binding.video or video.name!=binding.grid:
        raise ValueError('wrong recording or wrist archive')
    end=p.window.positions[0]
    slots=[]
    for i,x in enumerate(reel.rows[:end]):
        if i and reel.tick(i)-reel.tick(i-1)!=reel.clock:
            raise ValueError('use a one-second grid for this policy')
        if set(video.archive.rows[i]['hands'])=={'0','1'}:
            slots.append(Slot(i,x.phone,0.,0.,0.,0.))
    return prepare(reel.clip,'phone',slots),p,reel,len(slots)


def inspect(thread,video,binding,question,reader,revision,*,budget=2):
    if not callable(reader) or type(revision) is not str or not revision.strip():
        raise ValueError('provide the reader and its immutable revision')
    proposal,p,reel,n=plan(thread,video,binding,question)
    start=signature(thread.transcript())
    views={}
    trace=[]
    end=p.window.positions[0]
    def visit(i,claim,mode):
        if not (0<=i<end and claim=='phone' and mode=='binary'):
            raise ValueError('invalid follow-up address')
        photo,rgb=video.read(i)
        at=reel.location(i)
        if (rgb is None or photo['rgb']!=key(rgb) or photo['index']!=i or
                photo['frame']!=at['media_frame'] or photo['pts']!=at['pts'] or
                photo['source']!=reel.source or photo['archive']!=binding.archive):
            raise ValueError('unverified instant')
        item=reader(rgb,claim,mode)
        obs=require(i,revision,photo['rgb'],claim,mode,item)
        trace.append(dict(index=i,location=at,photo=photo,readout=item))
        views[i]=rgb
        return obs
    answer=inspect_claim(proposal,visit,limit=budget,reader='binary',route='repeat')
    video._check()
    if any(key(views[m['index']])!=m['photo']['rgb']for m in trace):
        raise ValueError('changed image')
    if (thread.reader.current is not p or start!=signature(thread.transcript())
            or plan(thread,video,binding,question)[0]!=proposal):
        raise ValueError('conversation or recording changed')
    if answer.pick:
        i=answer.pick.tick
        hit=dict(index=i,location=reel.location(i),clip=reel.clip,video=reel.video,
                 source=reel.source,pixels=key(views[i]))
    else:hit=None
    body=dict(schema='earlier-instant-v1',question=question,scope='earlier_in_same_file',
              relation='holding_phone',earlier_than=dict(index=end,location=reel.location(end)),
              anchor=identity(p),context=start,binding=binding.fingerprint,reader=revision,
              index_slots=n,plan=asdict(proposal),budget=budget,images=len(trace),rows=answer.rows,
              visits=trace,status='instant_supported' if hit else 'unconfirmed',
              reason=answer.reason,hit=hit,interval_confirmed=False,continuity_confirmed=False)
    return dict(body=body,checksum=signature(body)),views


def verify(thread,video,binding,question,lookup,revision,receipt,*,budget=2):
    """Use a separate trusted inference log and re-seek the original media."""
    if type(receipt) is not dict or not callable(lookup):
        raise ValueError('need the record and a trusted lookup')
    def reader(rgb,claim,mode):
        try:return lookup(key(rgb),claim,mode)
        except KeyError as e:raise ValueError('missing independent record') from e
    actual,views=inspect(thread,video,binding,question,reader,revision,budget=budget)
    if dumps(actual)!=dumps(receipt):raise ValueError('mismatched result or path')
    return views
