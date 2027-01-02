"""Question-specific low-res reads and up to two follow-up pictures.

The caller supplies the cheap index and ordered, local pixel lookups. Each
round is issued as one list of positions. A callback may batch the two
wrist images per position or stream them as long as it preserves order.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np

from action_or_edge import Plan
from event_dispute import Index, Query, Search
from personal_search import PersonalSearch
from request_journal import signature,dumps
from sparse_review import Point,Route
from wrist_index import aligned,reduce_hands


@dataclass(frozen=True)
class Source:
    index: Index
    # Each row follows index.valid. Columns are phone and head, respectively.
    visual: tuple
    predicted: tuple

    def __post_init__(self):
        if not isinstance(self.index,Index):
            raise ValueError('missing recording')
        for field,items in [('visual',self.visual),('predicted',self.predicted)]:
            if type(items) is not tuple or len(items)!=len(self.index.valid):
                raise ValueError('one row per valid time required')
            for x in items:
                if type(x) is not tuple or len(x)!=2 or not all(
                        (field=='predicted' and z is None) or
                        (type(z) in (float,int) and isfinite(z)) for z in x):
                    raise ValueError('expected two role scores per row')


def signed_wrist(rows):
    """Both answer orders on each hand must support an affirmative."""
    if type(rows) not in (tuple,list) or len(rows)!=2:
        raise ValueError('two wrist readings required')
    left,right=rows
    if left is None or right is None:
        raise ValueError('missing wrist observation')
    signed,strong,_=reduce_hands(aligned(left),aligned(right))
    return max(0.,strong)+min(0.,signed)


class BudgetSearch:
    """One local library. Descriptor order is source order, then valid time.

    revision binds the image and model source. The signature covers all
    query-independent routing inputs once at construction. For validation
    reconstruct the service using trusted data, not a received manifest.
    """
    def __init__(self,sources,descriptors,revision):
        self.sources=tuple(sources)
        if (not self.sources or not all(isinstance(s,Source)for s in self.sources)
                or len({s.index.key for s in self.sources})!=len(self.sources)
                or not isinstance(revision,str) or not revision.strip()):
            raise ValueError('one set of unique recordings and a revision required')
        z=np.asarray(descriptors)
        if (z.ndim!=2 or len(z)!=sum(len(s.index.valid)for s in self.sources) or
                z.dtype.kind not in 'fiu' or not z.shape[1] or not len(z)):
            raise ValueError('missing or misaligned descriptors')
        self._features=np.ascontiguousarray(z,dtype='<f4').copy()
        norms=np.linalg.norm(self._features,axis=1)
        if not np.isfinite(norms).all() or np.any(norms<=0):
            raise ValueError('invalid visual features')
        self._features.flags.writeable=False
        self._starts=[]
        for s in self.sources:
            self._starts.append({i:b for _,b,c,_ in Search(s.index).original
                                 for i in range(b,c+1)})
        self.revision=signature(dict(source=revision,
            files=[dict(record=vars(s.index),v=s.visual,r=s.predicted)for s in self.sources],
            shape=list(z.shape),descriptors=sha256(self._features.tobytes()).hexdigest()))

    def _router(self,claim,mode):
        j=('phone','head').index(claim)
        points=[Point(s.index.key,t,g.get(t),v[j],p[j])
                for s,g in zip(self.sources,self._starts)
                for t,v,p in zip(s.index.valid,s.visual,s.predicted)]
        return Route(points,self._features,prior='visual' if mode=='visual' else 'both')

    def _plan(self,claim,seen):
        out=[]
        for f in self.sources:
            k=f.index.key
            n=len(f.index.grip)
            scores=tuple(seen.get((k,t),0.) for t in range(n))
            q=Query(claim,scores,(0.,)*n,(0.,)*n,(None,)*n,n)
            out.append(Plan(f.index,q,(0.,)*n,strategy='edge'))
        return PersonalSearch(out)

    def inspect(self,claim,limit,low,high,*,mode='active'):
        """'static' uses the same prior without adapting the second round.
        'visual' disables pose cues and language feedback for address selection.
        Neither ablation changes the language reader at selected addresses.
        """
        if (claim not in ('phone','head') or type(limit) is not int or limit<0 or
                mode not in ('active','static','visual') or
                not callable(low) or not callable(high)):
            raise ValueError('invalid retrieval request')
        route=self._router(claim,mode)
        n=min(limit,len(route.items))
        first=route.first((n+1)//2)
        log=[]
        observations={}
        def batch(ix):
            if not ix:
                return ()
            keys=tuple(route.items[i].key for i in ix)
            answers=tuple(low(keys,claim))
            if len(answers)!=len(ix):
                raise ValueError('reader changed the number of pictures')
            votes=[]
            for key,answer in zip(keys,answers):
                if type(answer) not in (tuple,list) or len(answer)!=3:
                    raise ValueError('supply file, time and both wrist answers')
                k,t,rows=answer
                if type(k) is not str or type(t) is not int or key!=(k,t) or key in observations:
                    raise ValueError('incorrect or repeated read address')
                value=signed_wrist(rows)
                observations[key]=value
                log.append(dict(file=k,time=t,rows=[[list(v)for v in p]for p in rows],score=value))
                votes.append(int(value>0)-int(value<0))
            return tuple(votes)
        if mode=='active':
            flags=batch(first)
            batch(route.next(first,flags,n-len(first)))
        else:
            tail=route.next(first,(0,)*len(first),n-len(first))
            batch(first+tail)
        planner=self._plan(claim,observations)
        def checked(key,t,role,task):
            if role!=claim or task=='action' and observations.get((key,t),0)<=0:
                raise ValueError('action evidence not paid for')
            return high(key,t,role,task)
        result=planner.inspect(checked)
        body=dict(schema='budget-search-v1',revision=self.revision,claim=claim,limit=limit,
                  mode=mode,split=len(first),low=log,high=result,low_rows=4*len(log),
                  high_rows=result['body']['rows'])
        return dict(body=body,checksum=signature(body))

    def verify(self,claim,limit,low,high,receipt,*,mode='active'):
        """Verify against independent, trusted readouts on the same ledger."""
        try:
            expected=self.inspect(claim,limit,low,high,mode=mode)
        except KeyError as exc:
            raise ValueError('unavailable observation') from exc
        if type(receipt) is not dict or dumps(receipt)!=dumps(expected):
            raise ValueError('replay mismatch')
        return expected['body']['high']['body']['choice']
