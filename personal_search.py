"""Allocate at most two new pictures across a person's whole recording list.

No actual pictures, reader outputs or labels are part of the controller.
Scores from different clips must share a scale before calling this module.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
from hashlib import sha256
from action_or_edge import Plan, Request
from event_dispute import Read
from request_journal import signature,dumps


@dataclass(frozen=True)
class Visit:
    key: str
    task: Request

    def __post_init__(self):
        if type(self.key) is not str or not self.key.strip() or not isinstance(self.task,Request):
            raise ValueError('bad video or visual check')


class PersonalSearch:
    """The caller supplies files for one person. One action question at a time."""
    def __init__(self,plans,*,policy='edge'):
        self.items={}
        self.policy=policy
        if policy not in ('edge','compare','other_file','same_file','action','single'):
            raise ValueError('unknown request policy')
        for p in plans:
            if not isinstance(p,Plan):
                raise ValueError('use a full-file plan')
            k=p.search.index.key
            if k in self.items:
                raise ValueError('duplicate file')
            self.items[k]=p
        if not self.items or len({p.q.claim for p in self.items.values()})!=1:
            raise ValueError('all clips need the same claim')
        self.claim=next(iter(self.items.values())).q.claim

    def seal(self):
        return signature(dict(policy=self.policy,
                         clips={k:p.contract() for k,p in self.items.items()}))

    @staticmethod
    def _legal(p,updates):
        return {i for a,b,c,d in p.search.route(updates) for i in range(b,c+1)}

    def _best(self,prior=None,*,different=False):
        pool=[]
        for k,p in self.items.items():
            local=prior is not None and prior[0]==k
            if local and different:continue
            r=prior[1] if local else None
            edits=() if r is None or not r.held else ((r.tick,r.held),)
            legal=self._legal(p,edits)
            for i in p.search.index.valid:
                if r is not None and r.tick==i or p.q.score[i]<=0:continue
                clip=sha256(dumps([self.claim,k]).encode('utf-8')).digest()
                coin=p.search._order(p.q)[i]
                pool.append(((i in legal,p.q.score[i],clip,coin),k,i))
        if not pool:return None
        _,name,tick=max(pool)
        return Visit(name,Request(tick,self.claim,'action'))

    def first(self):
        return self._best()

    def second(self,visit,result):
        if (not isinstance(visit,Visit) or visit!=self.first() or not isinstance(result,Read)
            or (result.tick,result.claim)!=(visit.task.tick,visit.task.claim)):
            raise ValueError('unknown first visit')
        if self.policy=='single':return None
        key=visit.key
        p=self.items[key]
        if self.policy=='other_file':
            return self._best((key,result),different=True)
        if self.policy=='action':
            return self._best((key,result))
        if self.policy=='same_file':
            if p.first()!=visit.task:raise ValueError('inconsistent initial ranking')
            local=p.second(result)
            return Visit(key,local) if local else None
        if result.support and result.held<=0:
            s=p.search
            edits=() if not result.held else ((result.tick,result.held),)
            span=next((x for x in s.route(edits) if x[1]<=result.tick<=x[2]),None)
            if self.policy=='compare':
                from boundary_arm import decide
                b=decide(p.boundaries.cases(p.q,result),p.motion,s._order(p.q))
                if b:
                    return Visit(key,Request(b.tick,self.claim,'grip',b.direction,b.kind))
            elif span:
                candidates=[i for i in s.index.valid if i!=result.tick and span[1]<=i<=span[2]]
                if candidates:
                    def rank(i):
                        return (-min(abs(span[1]-i),abs(span[2]-i)),
                                -abs(s.index.grip[i]),s._order(p.q)[i])
                    return Visit(key,Request(max(candidates,key=rank),self.claim,'grip'))
        return self._best((key,result))

    def resolve(self,observations):
        observations=tuple(observations)
        if len(observations)>2:raise ValueError('two visits maximum')
        by_key={}
        used=set()
        for v,r in observations:
            if (not isinstance(v,Visit) or v.key not in self.items or not isinstance(r,Read)
                or v.task.claim!=self.claim or r.claim!=self.claim or r.tick!=v.task.tick
                or v.task.task=='grip' and r.action is not None
                or (v.key,v.task.tick) in used):
                raise ValueError('invalid observation')
            by_key.setdefault(v.key,[]).append(r)
            used.add((v.key,v.task.tick))
        results=[]
        for key,reads in by_key.items():
            p=self.items[key]
            choice=p.search.resolve(p.q,reads)
            if choice:results.append(dict(file=key,**choice))
        if not results:return None
        results.sort(key=lambda t:-t['score'])
        if len(results)>1 and results[0]['score']==results[1]['score']:return None
        return results[0]

    def inspect(self,read):
        if not callable(read):raise ValueError('require a trusted reader')
        stamp=self.seal()
        observations=[]
        evidence=[]
        visit=self.first()
        for j in range(2):
            if visit is None:break
            req=visit.task
            scores=read(visit.key,req.tick,req.claim,req.task)
            item=req.accept(scores)
            observations.append((visit,item))
            evidence.append(dict(visit=asdict(visit),scores=[list(x)for x in scores],vote=asdict(item)))
            if j==0:visit=self.second(visit,item)
        choice=self.resolve(observations)
        if self.seal()!=stamp:raise ValueError('recordings changed during search')
        body=dict(schema='personal-action-v1',plan=stamp,reviews=evidence,choice=choice,
                  images=len(observations),rows=4*len(observations))
        return dict(body=body,checksum=signature(body))

    def verify(self,lookup,receipt):
        if type(receipt) is not dict:raise ValueError('expected a receipt')
        try:r=self.inspect(lookup)
        except KeyError as exc:raise ValueError('no matching observation') from exc
        if dumps(receipt)!=dumps(r):raise ValueError('receipts differ')
        return r['body']['choice']
