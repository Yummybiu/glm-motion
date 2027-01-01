"""Verify a localized action and its two proposed changes of grip.

The search space consists of pairs of *brackets*. A supporter may be
inspected once per timestamp, even if it fills two roles. Reader feedback
can change the next picture but cannot turn an observation into a fact.
A receipt never certifies continuous inactivity.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, hypot, tanh
from statistics import median

from action_support import Support, supplement, transitions
from interval_challenge import Read
from motion_events import Proposal
from request_journal import signature, dumps


SEEDS = ('original', 'one', 'far', 'signal', 'weakest')
POLICIES = ('feedback', 'opposite', 'top', 'near')
EXPECTED = (1, -1, -1, 1)


def _signed(x, n):
    if (type(x) not in (tuple,list) or len(x) != n or
            not all(type(v) in (float,int) and isfinite(v) and abs(v)<=1e6 for v in x)):
        raise ValueError('require signed scores aligned to indexed ticks')
    return tuple(x)


def visibility(pose, width=640, height=360):
    """Geometric screening cue, not a probability or an object detector.

    Accept one forecast in COCO-17 pixel coordinates. Do not mix forecast
    and original media sizes. Missing joints yield no extra preference.
    """
    if any(type(n) is not int or n<2 or n>100000 for n in (width,height)):
        raise ValueError('invalid forecast dimensions')
    if pose is None:
        return 0.
    if type(pose) not in (tuple,list) or len(pose)!=17:
        raise ValueError('expected a pose with 17 joint positions')
    joints=[_signed(z,2) for z in pose]
    a,b,w,v,h,k=[joints[i] for i in (5,6,9,10,11,12)]
    sx,sy=(a[0]+b[0])/2,(a[1]+b[1])/2
    hx,hy=(h[0]+k[0])/2,(h[1]+k[1])/2
    scale=hypot(sx-hx,sy-hy)
    if scale<1.:
        return 0.

    def exposure(x,y):
        edge=min(1.,max(0.,min(x,y,width-x,height-y)/(.35*scale)))
        # Distance to the trunk's center segment, independent of body tilt.
        t=max(0.,min(1.,((x-sx)*(hx-sx)+(y-sy)*(hy-sy))/scale**2))
        radial=hypot(x-sx-t*(hx-sx),y-sy-t*(hy-sy))/scale
        return edge*min(1.,radial)

    separation=min(1.,hypot(w[0]-v[0],w[1]-v[1])/scale)
    return (exposure(*w)+exposure(*v))/2*(.5+.5*separation)


@dataclass(frozen=True)
class Space:
    """A fixed evidence space. No high-resolution readings occur here."""
    proposal: Proposal
    first: tuple
    second: tuple
    cue: tuple
    mode: str = 'blend'

    def __post_init__(self):
        if not isinstance(self.proposal, Proposal) or self.mode not in ('blend','pose','cv'):
            raise ValueError('invalid proposal or cue')
        n=len(self.proposal.clip.rows)
        for k in ('first','second','cue'):
            object.__setattr__(self,k,_signed(getattr(self,k),n))
        if not all(0<=x<=1 for x in self.cue):
            raise ValueError('invalid visibility cue')
        if n>4096:
            raise ValueError('use a short list of indexed points per clip')
        left,right=transitions(self.proposal)
        if max(len(left),len(right))>100 or len(left)*len(right)>1000:
            raise ValueError('too many adjacent proposals on this clock')
        choices=tuple((a,b,c,d) for a,b in left for d,c in right)
        need={}
        for case in choices:
            for i,sign in zip(case,EXPECTED):
                if need.setdefault(i,sign)!=sign:
                    raise ValueError('ambiguous role in a single timestamp')
        sx,sy=(max(1e-6,median(map(abs,v))) for v in (self.first,self.second))
        def strength(i):
            base=min(tanh(need[i]*self.first[i]/sx),tanh(need[i]*self.second[i]/sy))
            if self.mode=='cv':
                return base
            if self.mode=='pose':
                return self.cue[i]
            return base+.5*self.cue[i]
        object.__setattr__(self,'choices',choices)
        object.__setattr__(self,'need',tuple(sorted(need.items())))
        object.__setattr__(self,'value',tuple((j,strength(j)) for j in sorted(need)))

    def start(self, seed='one'):
        if seed not in SEEDS:
            raise ValueError('unknown initial evidence rule')
        if seed=='weakest':
            val=dict(self.value)
            return max(self.choices,key=lambda r:self.quality(r,val))
        source=None
        if seed=='signal':
            source=[(x+y)*.5 for x,y in zip(self.first,self.second)]
        a,b,_,c,d=supplement(self.proposal,seed,signal=source).points
        return (a,b,c,d)

    @staticmethod
    def quality(row,val):
        scores=[val[i] for i in row]
        return min(scores),sum(scores),-(row[1]-row[0]+row[3]-row[2])

    def best(self, seen, left, *, decide):
        needed=dict(self.need)
        val=dict(self.value)
        def rank(row):
            unseen=set(row)-seen.keys()
            ok=tuple(i in seen and seen[i]==s for i,s in zip(row,EXPECTED))
            wrong=tuple(i in seen and seen[i]!=s for i,s in zip(row,EXPECTED))
            done=int(all(ok[:2]))+int(all(ok[2:]))
            if not decide:
                return all(ok),sum(ok),done,-len(unseen),self.quality(row,val)
            possible=not any(wrong) and len(unseen)<=left
            return (possible,-len(unseen) if possible else -sum(wrong),
                    done,sum(ok),-len(unseen),self.quality(row,val))
        candidates=self.choices
        if decide:
            filled=max(sum(i in seen and seen[i]==needed[i] for i in r)for r in candidates)
            def improve(row):
                targets=set(row)-seen.keys()
                if not targets:
                    return False
                potential=sum(i in seen and seen[i]==needed[i] for i in row)
                potential+=sum(sorted((row.count(i)for i in targets),reverse=True)[:left])
                return potential>filled
            candidates=tuple(r for r in candidates if improve(r))
        return max(candidates,key=rank,default=None)

    def plan(self, initial, seen, left, policy):
        val=dict(self.value)
        if policy in ('near','top'):
            pool=set(val)-seen.keys()
            if not pool:
                return None
            if policy=='near':
                return min(pool,key=lambda i:(min(abs(i-j)for j in initial),i))
            return min(pool,key=lambda i:(-val[i],i))
        row=self.best(seen,left,decide=True)
        if row is None:
            return None
        return min(set(row)-seen.keys(),key=lambda i:(-row.count(i),-val[i],i))


def _digest(space):
    p=space.proposal
    return signature([p.clip.source,p.clip.revision,p.window.key,p.target,p.at,
                      space.first,space.second,space.cue,space.mode,space.choices])


def review(space, observe, *, seed='one', policy='feedback', extra=2):
    if (not isinstance(space,Space) or not callable(observe) or policy not in POLICIES
            or type(extra) is not int or not 0<=extra<=2):
        raise ValueError('expected a fixed search space and a budget of zero to two extra observations')
    primary=space.proposal
    initial=space.start(seed)
    roles=dict(space.need)
    reel=primary.clip
    log=[]
    seen={}

    def charge(i,stage):
        if i not in roles or i in seen:
            raise AssertionError('outside bracket or double charged')
        loc=dict(reel.location(i),index=i)
        response=observe(dict(loc))
        if not isinstance(response,Read):
            raise ValueError('expected a bound grip observation')
        seen[i]=response.state
        log.append(dict(at=loc,stage=stage,state=response.state,ref=response.ref,expected=roles[i]))
    for i in dict.fromkeys(initial):
        charge(i,'initial')
    view={i:(-s if policy=='opposite' else s)for i,s in seen.items()}
    for left in range(extra,0,-1):
        next_id=space.plan(initial,view,left,policy)
        if next_id is None:
            break
        charge(next_id,'additional')
        view[next_id]=seen[next_id]
    return _assemble(space,initial,log,seed,policy,extra)


def _assemble(space, initial, log, seed, policy, extra):
    """Evaluate only the paid positions. A receipt still requires replay."""
    primary=space.proposal
    a,b,_,c,d=primary.points
    actions=(a,b,c,d)
    seen={t['at']['index']:t['state']for t in log}
    if not (len(seen)==len(log)<=len(set(initial))+extra and set(initial)<=seen.keys()
            and seen.keys()<=dict(space.need).keys()):
        raise ValueError('bad observation count or scope')
    row=space.best(seen,0,decide=False)
    confirmed=all(seen.get(i)==v for i,v in zip(row,EXPECTED))
    against=sorted(i for i,s in space.need if i in seen and seen[i]==-s)
    issues=list(primary.window.disputed)
    frames=None
    if confirmed:
        a,b,c,d=row
        frames=Support(primary,(a,b,primary.at,c,d),4).as_dict()['corroborating']
    clean=confirmed and not issues
    return dict(schema='motion-action-evidence-v1',source=primary.clip.source,
                revision=primary.clip.revision,interval=primary.window.key,
                goal=primary.target,action=primary.clip.location(primary.at),
                scope=_digest(space),seed=seed,policy=policy,extra=extra,initial=list(initial),
                paid=len(seen),observations=log,selected=list(row) if confirmed else None,
                views=frames,used_other_positions=confirmed and row!=actions,
                index_conflicts=issues,reader_disagreements=against,
                supported=clean,uncontested=clean and not against,
                continuity_verified=False,retimed=False)


def replay(space, receipt, lookup):
    """Resolve references in a trusted frame store and regenerate the whole plan."""
    if type(receipt) is not dict or not callable(lookup):
        raise ValueError('a receipt and a trusted store are required')
    try:
        log=iter(receipt['observations'])
        def read(location):
            rec=next(log)
            if dumps(location)!=dumps(rec['at']):
                raise ValueError('unbound location')
            return lookup(location,rec['ref'])
        fresh=review(space,read,seed=receipt['seed'],policy=receipt['policy'],extra=receipt['extra'])
        if dumps(fresh)!=dumps(receipt):
            raise ValueError('review differs')
    except (StopIteration,KeyError,TypeError) as error:
        raise ValueError('incomplete receipt') from error
    return fresh
