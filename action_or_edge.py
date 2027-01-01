"""Two charged questions on a single indexed exercise video.

The first candidate is checked for its action and current grip. If it survives,
we can spend the second photo on a potential boundary repair. Otherwise look
for another action. No unrequested photograph can become a verified action.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
from math import isfinite

from boundary_arm import Boundaries,decide
from event_dispute import Index,Query,Read,Search
from request_journal import signature,dumps


def binary(rows):
    """Align A=yes, then B=yes. A non-option winner abstains."""
    if type(rows) not in (tuple,list) or len(rows)!=2:
        raise ValueError('two answer orders required')
    scores=[]
    for j,row in enumerate(rows):
        if (type(row) not in (list,tuple) or len(row)!=3 or
            not all(type(v) in (float,int) and isfinite(v) and abs(v)<=1e6 for v in row)):
            raise ValueError('invalid score')
        a,b,word=row
        if word!=int(word) or word<0 or (word==32 and a<b) or (word==33 and b<a):
            raise ValueError('invalid winning token')
        scores.append((a-b if j==0 else b-a) if word in (32,33) else None)
    if None in scores:return None
    d=sum(scores)/2
    if abs(d)>1e6:raise ValueError('scores outside supported range')
    return d


@dataclass(frozen=True)
class Request:
    tick: int
    claim: str
    task: str
    predicted: int=0
    effect: str='other'

    def __post_init__(self):
        if (type(self.tick) is not int or self.tick<0 or self.claim not in ('phone','head')
                or self.task not in ('action','grip') or type(self.predicted) is not int
                or self.predicted not in (-1,0,1)
                or self.effect not in ('other','restore','trim','extend','remove')
                or bool(self.predicted)!=(self.effect!='other')
                or self.task=='action' and self.predicted):
            raise ValueError('invalid visual question')

    def accept(self,rows):
        """For both requests supply the paid grip pair first.

        The other two rows ask either for the action or for positive evidence
        of two empty hands. A negative answer to grip alone need not mean empty.
        """
        if type(rows) not in (list,tuple) or len(rows)!=4:
            raise ValueError('expected four rows')
        h,v=binary(rows[:2]),binary(rows[2:])
        if self.task=='action':
            cue=0 if h is None else int(h>0)-int(h<0)
            return Read(self.tick,self.claim,v,cue)
        cue=0 if h is None or v is None else int(h>0)-int(v>0)
        return Read(self.tick,self.claim,None,cue)


class Plan:
    def __init__(self,index,question,motion,*,strategy='repair'):
        if (not isinstance(index,Index) or not isinstance(question,Query)
                or len(question.score)!=len(index.grip) or question.end!=len(index.grip)
                or type(motion) is not tuple or len(motion)!=question.end
                or any(type(u) not in (float,int) or not isfinite(u) or abs(u)>1 for u in motion)
                or strategy not in ('repair','edge','alternative','no_motion')):
            raise ValueError('provide one complete recording and matching motion hints')
        self.search=Search(index)
        self.boundaries=Boundaries(index,self.search)
        self.motion=motion
        self.q=question
        self.strategy=strategy

    def contract(self):
        return signature(dict(index=asdict(self.search.index),query=asdict(self.q),
                              prior=self.motion,strategy=self.strategy))

    def first(self):
        i=self.search.nominate(self.q)
        return Request(i,self.q.claim,'action') if i is not None else None

    def second(self,first):
        r=self.first()
        if (not isinstance(first,Read) or r is None or
                (first.tick,first.claim)!=(r.tick,r.claim)):
            raise ValueError('unbound first read')
        s=self.search
        q=self.q
        def another():
            i=s.alternative(q,first,pose=self.strategy!='no_motion')
            return None if i is None else Request(i,q.claim,'action')
        if not first.support or first.held>0 or self.strategy=='alternative':return another()
        pool=[i for i in s.index.valid if i!=first.tick]
        if not pool:return None
        coin=s._order(q)
        if self.strategy=='edge':
            edits=() if not first.held else ((first.tick,first.held),)
            positions=next((x[1:3] for x in s.route(edits) if x[1]<=first.tick<=x[2]),
                           (0,q.end-1))
            candidates=[i for i in pool if positions[0]<=i<=positions[1]] or pool
            def rank(i):
                return (-min(abs(i-t) for t in positions),-abs(s.index.grip[i]),coin[i])
            return Request(max(candidates,key=rank),q.claim,'grip')
        cases=self.boundaries.cases(q,first)
        m='none' if self.strategy=='no_motion' else 'full'
        best=decide(cases,self.motion,coin,mode=m)
        if best is None:return another()
        return Request(best.tick,q.claim,'grip',best.direction,best.kind)

    def inspect(self,read,*,limit=2):
        """The callback gets only (index, action name, task), never the expected sign."""
        if not callable(read) or type(limit) is not int or limit not in (1,2):
            raise ValueError('supply a reader and one or two observations')
        stamp=self.contract()
        request=self.first()
        log=[]
        for _ in range(limit):
            if request is None:break
            if any(row['question']['tick']==request.tick for row in log):
                raise ValueError('repeated photo')
            x=read(request.tick,request.claim,request.task)
            item=request.accept(x)
            log.append(dict(question=asdict(request),scores=[list(v) for v in x],vote=asdict(item)))
            if len(log)<limit:request=self.second(item)
        if self.contract()!=stamp:raise ValueError('planning context changed')
        answer=self.search.resolve(self.q,[Read(**r['vote']) for r in log])
        if answer and (answer['continuity'] or not answer['confirmed_action'] or
                all(x['question']['task']!='action' or x['vote']['tick']!=answer['tick'] for x in log)):
            raise ValueError('unobserved action')
        body=dict(schema='verified-span-v1',plan=stamp,review=log,choice=answer,limit=limit,
                  images=len(log),rows=4*len(log))
        return dict(body=body,checksum=signature(body))

    def verify(self,lookup,receipt,*,limit=2):
        """Re-run from an independent readout store, including the second request."""
        if type(receipt) is not dict or not callable(lookup):
            raise ValueError('require a copy and a trusted lookup')
        try:actual=self.inspect(lookup,limit=limit)
        except KeyError as exc:raise ValueError('unavailable evidence') from exc
        if dumps(receipt)!=dumps(actual):raise ValueError('different observations or plan')
        return actual['body']['choice']
