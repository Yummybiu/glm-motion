"""Reconsider whether a *specific action* lies inside one supported rest.

The input is a one-second index. The expensive callback sees only the address
paid for. A suggested correction to a grip sign is kept separately from the
immutable original. Even a successful search cannot certify continuity.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from statistics import median

from wrist_index import decode


def _real(x):
    return type(x) in (float,int) and isfinite(x) and abs(x)<=1.e6


def _seq(x,n):
    return type(x) is tuple and len(x)==n and all(_real(v) for v in x)


@dataclass(frozen=True)
class Index:
    """One file, one person. Signed observed grip and a visual comparison."""
    key: str
    grip: tuple[float,...]
    lock: tuple[bool,...]
    visual: tuple[float,...]
    valid: tuple[int,...]
    tracking: str='protected'

    def __post_init__(self):
        if (type(self.key) is not str or not self.key.strip() or
                self.tracking not in ('protected','median') or type(self.grip) is not tuple):
            raise ValueError('invalid recording')
        n=len(self.grip)
        if (not n or not _seq(self.grip,n) or not _seq(self.visual,n) or
                type(self.lock) is not tuple or len(self.lock)!=n or
                any(type(l) is not bool or l and g<=0 for l,g in zip(self.lock,self.grip)) or
                type(self.valid) is not tuple or any(type(i) is not int or not 0<=i<n for i in self.valid) or
                tuple(sorted(set(self.valid)))!=self.valid):
            raise ValueError('malformed one-second index')

    def after(self,edits):
        """Apply changes to the *original* scale. Do not iterate a new scale."""
        edits=tuple(edits)
        g=list(self.grip)
        locks=list(self.lock)
        touched=set()
        scale=max(.001,median(map(abs,g)))
        for i,v in edits:
            if type(i) is not int or i not in self.valid or i in touched or type(v) is not int or abs(v)>1:
                raise ValueError('missing or duplicate grip reading')
            touched.add(i)
            if v:
                g[i]=v*(abs(g[i]) if g[i] else scale)
                locks[i]=v>0
        return g,locks


def spans(index,edits=()):
    """Preserve unknown holes and the four-second transition limit."""
    if not isinstance(index,Index):
        raise ValueError('expected an index')
    g,locks=index.after(edits)
    path=decode(g,locks,list(range(len(g))),1,index.tracking)
    held=[j for j,active in enumerate(path) if active]
    out=[]
    for a,d in zip(held,held[1:]):
        if d<=a+1 or g[a]<=0 or g[d]<=0:
            continue
        free=[j for j in range(a+1,d) if g[j]<0]
        if not free:
            continue
        b,c=free[0],free[-1]
        if max(b-a,d-c)<=4 and all(g[j]!=0 for j in range(b,c+1)):
            out.append((a,b,c,d))
    return tuple(out)


@dataclass(frozen=True)
class Query:
    claim: str
    score: tuple[float,...]
    alternative: tuple[float,...]
    geometry: tuple[float,...]
    prediction: tuple[float|None,...]
    end: int

    def __post_init__(self):
        if self.claim not in ('phone','head') or type(self.score) is not tuple:
            raise ValueError('unsupported claim')
        n=len(self.score)
        if (not n or not all(_seq(v,n) for v in (self.score,self.alternative,self.geometry))
                or type(self.prediction) is not tuple or len(self.prediction)!=n
                or any(x is not None and not _real(x) for x in self.prediction)
                or type(self.end) is not int or not 0<=self.end<=n):
            raise ValueError('mismatched action index or horizon')


@dataclass(frozen=True)
class Read:
    tick: int
    claim: str
    action: float|None
    held: int

    def __post_init__(self):
        if (type(self.tick) is not int or self.tick<0 or self.claim not in ('head','phone')
                or self.action is not None and not _real(self.action)
                or type(self.held) is not int or abs(self.held)>1):
            raise ValueError('bad reading')

    @property
    def support(self):
        return self.action is not None and self.action>0


def _within(wins,end):
    return {i:w for w in wins if w[3]<=end for i in range(w[1],w[2]+1)}


def _sign(z):
    return (z>0)-(z<0)


def _edits(reads):
    return tuple((r.tick,r.held) for r in reads if r.held)


def _rank(pool,vec):
    """Average percentile with ties. Missing pose has no effect."""
    known=sorted((vec[i],i) for i in pool if vec[i] is not None)
    rank=dict.fromkeys(pool,.5)
    n=len(known)
    lo=0
    while lo<n:
        hi=lo+1
        while hi<n and known[hi][0]==known[lo][0]:
            hi+=1
        for j in range(lo,hi):
            rank[known[j][1]]=(lo+hi)/(2*n)
        lo=hi
    return rank


class Search:
    """Reusable counterfactual grip paths for read-only queries on one file."""
    def __init__(self,index):
        if not isinstance(index,Index):
            raise ValueError('need one recording')
        self.index=index
        self.original=spans(index)
        self._stored={():self.original}
        self._coins={}
        self._visual_scale=max(1.e-6,median(map(abs,index.visual)))
        self._grip_scale=max(1.e-6,median(map(abs,index.grip)))

    def route(self,edits):
        key=tuple(sorted(edits))
        if key not in self._stored:
            new=spans(self.index,key)
            if len(key)<=1:self._stored[key]=new
            return new
        return self._stored[key]

    def _order(self,q):
        if not isinstance(q,Query) or len(self.index.grip)!=len(q.score):
            raise ValueError('wrong recording length')
        if q.claim not in self._coins:
            prefix=(self.index.key+'|'+q.claim+'|').encode()
            self._coins[q.claim]={i:sha256(prefix+str(i).encode()).digest() for i in self.index.valid}
        return self._coins[q.claim]

    def nominate(self,q,seen=(),*,source='indexed'):
        coins=self._order(q)
        known={x.tick for x in seen}
        eligible=[i for i in self.index.valid if i<q.end and i not in known]
        active=[i for i in eligible if q.score[i]>0]
        if source=='all':
            pool=active
        elif source in ('indexed','old'):
            current=_within(self.route(_edits(seen) if source=='indexed' else ()),q.end)
            pool=[i for i in active if i in current]
            if not pool and source=='indexed':pool=active
        elif source=='alternative':
            return max(eligible,key=lambda i:(q.alternative[i],coins[i]),default=None)
        else:
            raise ValueError('unknown action pool')
        return max(pool,key=lambda i:(q.score[i],coins[i]),default=None)

    def alternative(self,q,anchor,*,old=False,pose=True):
        """Rank a different action when the original one is contradicted."""
        coins=self._order(q)
        legal=_within(self.route(() if old else _edits((anchor,))),q.end)
        pool=[i for i in self.index.valid if i<q.end and q.score[i]>0 and i!=anchor.tick]
        if not pool:return None
        raw=_rank(pool,q.score)
        aux=_rank(pool,q.alternative)
        motion=_rank(pool,q.prediction)
        return max(pool,key=lambda i:(i in legal,
            raw[i]+.5*aux[i]+(.25*motion[i] if pose else 0.),q.score[i],coins[i]))

    def dispute(self,q,anchor,*,pose=True,conflicts_only=False):
        """What if one still changed grip sign or confirmed an uncertain grip?

        Only the action at anchor.tick is considered. Unseen images cannot
        enter this calculation. A large inferred shift alone is insufficient.
        """
        coin=self._order(q)
        t=anchor.tick
        first=_edits((anchor,))
        old=_within(self.route(first),q.end).get(t)
        x=self.index
        g,v=x.grip,x.visual
        proposal={}
        for i in x.valid:
            if i>=q.end or i==t:continue
            u=_sign(g[i]);visual=_sign(v[i])
            if not visual:continue
            if u==visual and (visual<0 or x.lock[i]):continue
            if conflicts_only and u==visual:continue
            new=_within(self.route(first+((i,visual),)),q.end).get(t)
            if new==old:continue
            if old is None and new is None:continue
            if old is None:
                level=4
            elif new is None:
                level=1
            else:
                level=3 if u!=visual else 2
            # A visual vote to remove an isolated internal grip can reconnect
            # both sides. A vote to add grip can invalidate the anchor.
            change=0 if old is None or new is None else max(abs(a-b) for a,b in zip(old,new))
            proximity=sum(_sign(g[j])==visual for j in range(max(0,i-2),min(len(g),i+3)) if j!=i)
            proposal[i]=(level,proximity/4+min(abs(v[i])/self._visual_scale,2.)*.5+
                         .5*min(change/4,1.)-.25*min(abs(g[i])/self._grip_scale,1.))
        if not proposal:return None
        motion=_rank(proposal,q.prediction)
        return max(proposal,key=lambda i:(proposal[i][0],proposal[i][1]+(.25*motion[i]if pose else 0.),coin[i]))

    def next(self,q,first,*,policy='feedback',use_pose=True):
        if (not isinstance(first,Read) or first.claim!=q.claim or first.tick not in self.index.valid
                or first.tick>=q.end or type(use_pose) is not bool):
            raise ValueError('out-of-scope first reading')
        c=self._order(q)
        t=first.tick
        options=[i for i in self.index.valid if i<q.end and i!=t]
        if not options:return None
        if policy=='feedback' or policy=='conflicts':
            if first.support and first.held<0:
                d=self.dispute(q,first,pose=use_pose,conflicts_only=policy=='conflicts')
                if d is not None:return d
            return self.alternative(q,first,pose=use_pose)
        if policy in ('assume','invert'):
            held=-1 if policy=='assume' else -first.held
            hypothetical=Read(t,q.claim,1. if policy=='assume' or not first.support else -1.,held)
            return self.next(q,hypothetical,use_pose=use_pose)
        if policy=='score':return self.nominate(q,(first,),source='all')
        if policy=='old':return self.nominate(q,(first,),source='old')
        if policy=='geometry':return max(options,key=lambda i:(q.geometry[i],c[i]))
        if policy=='external':return self.nominate(q,(first,),source='alternative')
        if policy=='forecast':
            possible=[i for i in options if q.prediction[i] is not None]
            return max(possible,key=lambda i:(q.prediction[i],c[i]),default=None)
        if policy=='hash':return max(options,key=c.__getitem__)
        if policy=='near':return max(options,key=lambda i:(-abs(i-t),q.score[i],c[i]))
        if policy in ('change','uncertain','edge'):
            a=_within(self.original,q.end).get(t)
            edges=set(a or ())
            if policy=='edge' and any(i in edges for i in options):
                return max((i for i in options if i in edges),key=lambda i:(-abs(self.index.grip[i]),c[i]))
            if policy=='change':
                return max(options,key=lambda i:(_sign(self.index.grip[i])!=_sign(self.index.visual[i]),
                           abs(self.index.visual[i]),-abs(self.index.grip[i]),c[i]))
            return max(options,key=lambda i:(-abs(self.index.grip[i]),c[i]))
        raise ValueError('unknown second request')

    def run(self,q,read,*,policy='feedback',limit=2,use_pose=True,source='indexed',stop=False):
        if (type(limit) is not int or limit not in (1,2) or not callable(read) or
                type(stop) is not bool or type(use_pose) is not bool):
            raise ValueError('two reads at most')
        def check(i):
            v=read(i,q.claim)
            if not isinstance(v,Read) or v.tick!=i or v.claim!=q.claim:
                raise ValueError('unbound review')
            return v
        i=self.nominate(q,source=source)
        if i is None:return ()
        r=check(i)
        if limit==1 or (stop and r.support and r.held<0):return (r,)
        j=self.next(q,r,policy=policy,use_pose=use_pose)
        if j==i:raise ValueError('duplicate evidence')
        return (r,)if j is None else (r,check(j))

    def resolve(self,q,readings,*,update_grip=True,update_action=True,require_action=True):
        """Only issue a verified action if a paid picture also supports it."""
        self._order(q)
        readings=tuple(readings)
        if (len(readings)>2 or not all(isinstance(s,Read) and s.tick in self.index.valid
            and s.tick<q.end and s.claim==q.claim for s in readings)
                or len({v.tick for v in readings})!=len(readings)
                or any(type(b)is not bool for b in (update_grip,update_action,require_action))
                or require_action and not update_action):
            raise ValueError('inconsistent review')
        use=_edits(readings) if update_grip else ()
        eligible=_within(self.route(use),q.end)
        paid={r.tick:r for r in readings}
        pool=[i for i in self.index.valid if i in eligible]
        positive=[i for i in pool if i in paid and paid[i].support] if update_action else []
        if positive:
            best=max(paid[i].action for i in positive)
            tied=[i for i in positive if paid[i].action==best]
        elif require_action:
            return None
        else:
            candidates=[i for i in pool if q.score[i]>0 and (i not in paid or not update_action)]
            if not candidates:return None
            best=max(q.score[i]for i in candidates)
            tied=[i for i in candidates if q.score[i]==best]
        if len(tied)!=1:return None
        i=tied[0]
        return dict(tick=i,span=list(eligible[i]),score=best,confirmed_action=bool(positive),
                    conflicts=[j for j in range(eligible[i][1],eligible[i][2]+1)
                      if self.index.grip[j]>0],continuity=False)
