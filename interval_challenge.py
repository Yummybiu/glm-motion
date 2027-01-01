"""Review lost positive observations without silently upgrading sparse samples to continuity.

A planning unit is a single position (up to two wrists). Reuse of the indexed
clock is explicit. No evidence is shared between different questions or sources
unless an identical receipt can be replayed. A positive is a *proposed* cut.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import json
from math import isfinite

from break_plan import Goal
from continuity_check import _bounds
from evidence_thread import EvidenceThread, identity
from motion_events import Proposal
from request_journal import signature, dumps

OPTIONS = ('certificate','even','strong','groups','spacing','low')
LIMIT = 512


def _check(x):
    return type(x) in (float,int) and isfinite(x) and abs(x)<=1e6


@dataclass(frozen=True)
class Read:
    """One signed yes/no or unresolved decision and a content-bound receipt ID."""
    state: int
    ref: str

    def __post_init__(self):
        if (type(self.state) is not int or self.state not in (-1,0,1)
                or type(self.ref) is not str or len(self.ref)!=64
                or any(c not in '0123456789abcdef' for c in self.ref)):
            raise ValueError('invalid observation')


def _score(cuts, proposals, tick):
    ticks=sorted(cuts+[tick[i] for i in proposals])
    return max(b-a for a,b in zip(ticks,ticks[1:]))


def _can_we_split(cuts, count, gap):
    # A necessary condition even with freely placed time points on an integer clock.
    return gap>0 and sum((b-a-1)//gap for a,b in zip(cuts,cuts[1:]))<=count


def plan(pool, support, tick, cuts, left, limit):
    """Minimum positive set first, strength of its weakest link second.

    Exhaustive for at most two rereads. For longer grids the caller must
    split by *observed* grips or choose a separate streaming policy.
    """
    if max(b-a for a,b in zip(cuts,cuts[1:]))<=limit or not _can_we_split(cuts,left,limit):
        return ()
    pool=tuple(i for i in pool if support[i]>0)
    for count in range(1,min(left,len(pool))+1):
        if not _can_we_split(cuts,count,limit):
            continue
        def feasible():
            for it in combinations(pool,count):
                upper=_score(cuts,it,tick)
                if upper<=limit:
                    s=[support[i] for i in it]
                    yield (-min(s),-sum(s),upper,it)
        answer=min(feasible(),default=None)
        if answer:
            return answer[-1]
    return ()


def _groups(slots,s):
    group={}
    for i in slots:
        if s[i]>0:
            group[i]=group.get(i-1,i)
    return group


def _choose(pool, support, tick, cuts, left, limit, slots, seen, policy, budget):
    def leader(xs):
        return max(xs,key=lambda i:(support[i],-tick[i]))
    if policy=='even':
        lo,hi=tick[slots[0]-1],tick[slots[-1]+1]
        def offset(i):
            return abs((tick[i]-lo)*(budget+1)-(len(seen)+1)*(hi-lo)),tick[i]
        return min(pool,key=offset),(),'even'
    if policy in ('low','strong'):
        return leader(pool),(),policy
    if policy=='spacing':
        span=min((_score(cuts,p,tick),p) for p in combinations(pool,min(left,len(pool))))
        picked=max(span[1],key=lambda i:(min(abs(tick[i]-t)for t in cuts),-tick[i]))
        return picked,span[1],'spacing'
    if policy=='certificate':
        proposed=plan(pool,support,tick,cuts,left,limit)
        if proposed:
            return leader(proposed),proposed,'bounded'
    group=_groups(slots,support)
    checked={group[i]for i in seen if i in group}
    unseen=[i for i in pool if i in group and group[i] not in checked]
    return (leader(unseen),(),'another_run') if unseen else (leader(pool),(),'best_remaining')


def _status(cuts,action,limit):
    x=sorted(set(cuts))
    if (len(x)<2 or not x[0]<action<x[-1] or type(limit) is not int
            or limit<0 or any(type(t) is not int for t in x)):
        raise ValueError('invalid bound')
    bounds=_bounds(x,action)
    spans=[[a,b] for a,b in zip(x,x[1:]) if b-a>limit]
    return dict(upper=bounds,conditional={k:'exclude' if v<=limit else 'open' for k,v in bounds.items()},
            spans=spans,adjacent=[[a,b]for a,b in zip(x,x[1:])if a<action<b])


def review(proposal,goal,support,observe,*,policy='certificate',budget=2):
    """Call observe(location) only on charged points. Scores use original grid indices.

    support and actions must refer to the same fixed grid. No interpolation
    or nearest-neighbor map is attempted. A veto remains conditional on all
    proposed positive observations and both original endpoint grips.
    """
    p=proposal
    if (not isinstance(p,Proposal) or not isinstance(goal,Goal) or goal.comparison not in ('ge','gt')
            or goal.target!=p.target or type(budget) is not int or not 0<=budget<=2
            or policy not in OPTIONS or not callable(observe)):
        raise ValueError('expected a minimum-duration plan and up to two reads')
    r=p.clip
    a,b,c,d=p.window.positions
    slots=tuple(range(b+1,c))
    if len(slots)>LIMIT:
        raise ValueError('too many indexed positions for exact paired review')
    if not isinstance(support,(tuple,list)) or len(support)!=len(r.rows):
        raise ValueError('full clock-aligned support required')
    scores={i:support[i]for i in slots}
    if not all(_check(x) for x in scores.values()):
        raise ValueError('invalid internal scores')
    tick={i:r.tick(i)for i in {a,b,c,d,*slots}}
    limit=goal.seconds*r.clock-int(goal.comparison=='ge')
    cuts=[tick[a],tick[d]]
    at=r.tick(p.at)
    initial=_status(cuts,at,limit)
    state=initial
    history=[]
    seen=set()
    # If already too short there is no duration case to disprove. Still allow
    # a search for a counterexample to the separate uninterrupted claim.
    while len(seen)<min(budget,len(slots)):
        if len(cuts)>2 and state['conditional']['anywhere']=='exclude':
            break
        pool=tuple(i for i in slots if i not in seen)
        j,possible,kind=_choose(pool,scores,tick,cuts,budget-len(seen),limit,slots,seen,policy,budget)
        loc=dict(r.location(j),index=j)
        old=state
        hypothetical=_status(cuts+[tick[j]],at,limit)
        val=observe(dict(loc))
        if not isinstance(val,Read):
            raise ValueError('reader must return a signed, bound Read')
        seen.add(j)
        if val.state==1:
            cuts.append(tick[j])
            cuts.sort()
            state=hypothetical
        history.append(dict(at=loc,why=kind,considered=list(possible),vote=val.state,ref=val.ref,
                        support=scores[j],before=old,if_grip=hypothetical,after=state))
    return dict(schema='motion-index-review-v1',goal=goal.record(),place=identity(p),
        source=r.source,revision=r.revision,interval=p.window.key,action=r.location(p.at),clock=r.clock,
        grid='same_index',budget=budget,paid=len(seen),available=len(slots),policy=policy,
        index_signature=signature([[i,tick[i],scores[i]]for i in slots]),observations=history,
        conflicts=[i for i in p.window.disputed if i in scores],endpoints=[r.location(a),r.location(d)],
        start=initial,end=state,conditional_cuts=cuts,interruption='review_grip' if len(cuts)>2 else 'not_found',
        assumptions='predicted_endpoints_and_positive_reads',continuity_verified=False)


def replay(proposal,goal,support,receipt,lookup):
    """Verify that a deterministic policy made exactly these bound reads in order.

    lookup(location,ref) must be backed by trusted stored evidence. A valid
    replay does not certify the underlying model predictions.
    """
    if type(receipt) is not dict or not callable(lookup):
        raise ValueError('require an evidence store and receipt')
    try:
        log=iter(receipt['observations'])
        def read(location):
            rec=next(log)
            if dumps(rec['at'])!=dumps(location):
                raise ValueError('changed frame')
            return lookup(location,rec['ref'])
        new=review(proposal,goal,support,read,policy=receipt['policy'],budget=receipt['budget'])
        if dumps(receipt)!=dumps(new):
            raise ValueError('review differs')
    except (StopIteration,KeyError,TypeError) as exc:
        raise ValueError('incomplete review') from exc
    return new


def follow(thread, support, observe, **kwargs):
    """Attach a review to a continuity question without mutating previous answers."""
    if not isinstance(thread,EvidenceThread) or not thread.turns:
        raise ValueError('active evidence thread required')
    turn=thread.turns[-1]
    row=json.loads(turn.receipt)
    q=row['answer']
    p=turn.ref
    if (p is None or thread.reader.current is not p or q['kind']!='duration'
            or q['continuous'] is not True or row['place']!=identity(p)
            or q['event']['interval']!=p.window.key):
        raise ValueError('review requires the current continuous-duration question')
    return dict(turn=row['number'],request=signature(row),sampled=q['sampled'],
                review=review(p,Goal(**q['plan']),support,observe,**kwargs))
