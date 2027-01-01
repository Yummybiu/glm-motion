"""Question-directed searches on a frozen wrist index.

Only locations returned by the motion index can be visited. Ranking reads
and verification reads are separate. A failed look costs a visit. Multiple
questions in one request use a single pool. This module does not load GLM.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json
import re
import numpy as np

from action_support import supplement
from contact_check import Checks, CheckedSession
from evidence_thread import EvidenceThread, identity
from four_views import question_ids
from joint_look import Schedule, select, REGIONS
from motion_events import Reel, Proposal, windows
from motion_index import _write
from motion_session import Session, Library, parse
from motion_continuity import support
from phone_session import PhoneSession
from region_session import Scores, AreaIndex, AreaSession, fine_request, AREAS
from request_journal import signature, dumps


def _digest(v):
    return isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v)


def _sites(reel):
    return {i:w for w in windows(reel)[0] for i in range(w.positions[1],w.positions[2]+1)}


def _clock(reel, ids):
    return np.array([(reel.tick(i)-reel.tick(0))/reel.clock for i in ids])


def _part(schedule, sub):
    ix = np.ix_(sub,sub)
    order = np.asarray(schedule.tie)[sub]
    return Schedule(schedule.expected[sub], schedule.seed[sub], schedule.similar[ix],
                    schedule.affinity[ix], schedule.seconds[sub],
                    tuple(schedule.episode[i] for i in sub),
                    tuple(map(int,order.argsort().argsort())))


@dataclass(frozen=True)
class Timeline:
    """One position per allowed action sample, with a binding to the original PTS."""
    reel: Reel
    schedule: Schedule | None
    producer: str

    def __post_init__(self):
        if not isinstance(self.reel, Reel) or not _digest(self.producer):
            raise ValueError('invalid motion inputs')
        active = _sites(self.reel)
        z = self.schedule
        if not active and z is None:
            return
        if (not active or not isinstance(z, Schedule) or
                z.episode != tuple(w.positions[0] for w in active.values()) or
                not np.allclose(z.seconds,_clock(self.reel,active),rtol=0.,atol=1.e-9)):
            raise ValueError('schedule, intervals and source clock disagree')

    @classmethod
    def from_poses(cls,reel,hold,linear,forecasts,producer,*,tie=None,missing=()):
        """All arrays must use the corresponding wrist-index grid."""
        n = len(reel.rows)
        inputs = [np.asarray(t) for t in (hold,linear,*forecasts)]
        if len(inputs)<3 or any(t.shape!=(n,17,2) for t in inputs):
            raise ValueError('expected full per-site predictions')
        if tie is None:
            tie = tuple(range(n))
        missing = tuple(missing)
        if (len(tie)!=n or any(type(i) is not int or not 0<=i<n for i in (*tie,*missing))
                or sorted(tie)!=list(range(n))):
            raise ValueError('invalid forecast ordering or missing index')
        sites = _sites(reel)
        if not sites:
            return cls(reel,None,producer)
        ids = list(sites)
        a,b,*branches = [v[ids] for v in inputs]
        rank = np.asarray(tie)[ids].argsort().argsort()
        prior = Schedule.from_poses(a,b,branches,_clock(reel,ids),
                [w.positions[0] for w in sites.values()],tie=tuple(map(int,rank)),
                missing=tuple(j for j,i in enumerate(ids) if i in missing))
        return cls(reel,prior,producer)

    def record(self):
        z = self.schedule
        state = None if z is None else {k:v.tolist() if isinstance(v,np.ndarray)
                    else list(v) for k,v in vars(z).items()}
        body = dict(schema='motion-look-clock-v1',reel=self.reel.record()['checksum'],
                    producer=self.producer,forecast=state)
        return dict(body=body,checksum=signature(body))

    def write(self,path):
        _write(path,lambda fp:fp.write(dumps(self.record()).encode('utf-8')))

    @classmethod
    def load(cls,reel,document):
        try:
            b = document['body']
            u = b['forecast']
            if u is not None:
                u = Schedule(**dict(u,tie=tuple(u['tie']),episode=tuple(u['episode'])))
            obj = cls(reel,u,b['producer'])
        except (AttributeError,KeyError,IndexError,TypeError) as e:
            raise ValueError('invalid forecast document') from e
        if dumps(obj.record())!=dumps(document):
            raise ValueError('timeline changed')
        return obj

    @classmethod
    def open(cls,reel,path):
        return cls.load(reel,json.loads(Path(path).read_bytes()))


class Saved:
    """An explicit offline replay of readouts. Its cost counters describe logical requests."""
    def __init__(self, checks):
        if not isinstance(checks,Checks):
            raise ValueError('need aligned ranking and binary evidence')
        self.reel = checks.scores.reel
        self.crops = checks.scores.crops
        self.revision = checks.record()['checksum']
        self._data = checks

    def rank(self,i):
        return self._data.scores.scores[i]

    def check(self,i,c):
        row = self._data.values[i]
        return None if row is None else row[REGIONS.index(c)]


class Look:
    """One reel, no implicit retry, no dependence on unseen visual readouts."""

    def __init__(self, timeline, source, *, budget=4, fallback=False, feedback=True,
                 learn=True, first_shared=True):
        if (not isinstance(timeline,Timeline) or timeline.reel != source.reel
                or not _digest(source.revision) or len(source.crops)!=len(source.reel.rows)
                or any(c is not None and not _digest(c) for c in source.crops)
                or not callable(source.rank) or not callable(source.check)
                or type(budget) is not int or not 1<=budget<=4
                or any(type(v) is not bool for v in (fallback,feedback,learn,first_shared))):
            raise ValueError('incompatible recording, reader or budget')
        self.timeline, self.source = timeline, source
        self.reel = timeline.reel
        self.sites = _sites(self.reel)
        self._options = dict(budget=budget,fallback=fallback,feedback=feedback,learn=learn,
                             first_shared=first_shared)
        self.reader = signature(['motion-look-v1',timeline.record()['checksum'],
                                 source.revision,list(source.crops),self._options])

    def search(self,*questions):
        return self.find(question_ids(questions))

    def find(self,codes,*,interval=None):
        """Return answers as original indices. All visits also carry their own PTS and pixel key."""
        codes = tuple(codes)
        if (len(codes) not in (1,2) or not all(type(c) is str and c in REGIONS for c in codes)
                or len(set(codes))!=len(codes)):
            raise ValueError('expected one or two different regions')
        sub = [j for j,w in enumerate(self.sites.values()) if interval is None or w.positions==interval]
        if interval is not None and (type(interval) is not tuple or len(interval)!=4 or
                any(type(i) is not int for i in interval) or not sub):
            raise ValueError('invalid or unknown interval')
        counter = dict(positions=len(sub),attempts=0,images=0,ranks=0,checks=0,language_rows=0)
        if not sub:
            return dict(reader=self.reader,budget=self._options['budget'],cost=counter,
                        answers={c:dict(index=None,reason='no_interval') for c in codes},
                        visits=[],checks=[])
        all_ids = tuple(self.sites)
        ids = [all_ids[j] for j in sub]
        z = self.timeline.schedule
        if len(sub)!=len(all_ids):
            z = _part(z,sub)
        def read(j):
            i = ids[j]
            if self.source.crops[i] is None:
                return None
            counter['images']+=1
            return self.source.rank(i)
        def check(j,c):
            return self.source.check(ids[j],c)
        raw = select(z,codes,read,check,**self._options)
        counter.update(attempts=raw['used'],ranks=counter['images'],checks=raw['binary_calls'],
                       language_rows=5*counter['images']+2*raw['binary_calls'])
        for row in raw['visits']+raw['checks']:
            i = ids[row['index']]
            row.update(index=i,location=self.reel.location(i),rgb=self.source.crops[i])
        for item in raw['answers'].values():
            for field in ('index','proposed'):
                j = item.get(field)
                if j is not None:
                    item[field] = ids[j]
        return dict(reader=self.reader,budget=raw['budget'],cost=counter,
                    answers=raw['answers'],visits=raw['visits'],checks=raw['checks'])


class _Catalog(AreaIndex):
    """Retain the evidence of every selected place, including after a new question."""
    def __init__(self,base,reader):
        self.__dict__.update(vars(base))
        self.key = signature(['motion-look-catalog-v1',base.key,reader])
        self._issued = {}

    def add(self,p,event):
        self._issued[p.clip.revision] = (p,dumps(event))

    def area(self,p):
        if p.clip.revision in self._issued:
            ref,doc = self._issued[p.clip.revision]
            if p==ref:
                return json.loads(doc)['area']
            raise ValueError('altered paid action')
        return super().area(p)

    def event(self,p):
        if p.clip.revision in self._issued:
            self.area(p)
            return json.loads(self._issued[p.clip.revision][1])
        return super().event(p)


class LookSession(AreaSession):
    """Delegate phone or duration follow-ups to the original guarded session.

    A fine follow-up inside an episode cannot switch to another. For an
    earlier region we only inspect the immediately preceding eligible rest.
    """
    def __init__(self,look,*,phone=None,review_previous=False):
        if not isinstance(look,Look) or type(review_previous) is not bool:
            raise ValueError('expected a single-file active reader')
        reel = look.reel
        blank = (None,)*len(reel.rows)
        stub = Scores(reel,signature('no stored region readouts'),blank,blank)
        idx = self.index = _Catalog(AreaIndex([stub]),look.reader)
        base = CheckedSession(idx,clip=reel.clip,policy='margin',cutoff=0.)
        if phone is None and review_previous:
            raise ValueError('phone revision required for provisional phone results')
        self._base = base if phone is None else PhoneSession(
            base,{reel.clip:phone},review_previous=review_previous,coarse=True)
        self._look = look
        self.reader = signature(['motion-look-session-v1',look.reader,self._base.reader])

    @property
    def session(self):
        return self._base.session

    def _project(self,trace,c):
        row = trace['answers'][c]
        i,r = row['index'],self._look.reel
        visit = next(v for v in trace['visits'] if v['index']==i)
        # One witnessed action; never propagate a positive to adjacent images.
        clip = replace(r,revision=signature([self._look.reader,trace,c]),rows=tuple(
            replace(t,head=row['margin'] if j==i else 0.) for j,t in enumerate(r.rows)))
        lib = Library([clip])
        p = next(g[0] for g in lib.events[clip.clip,'head'] if g[0].at==i)
        if p.window.positions != self._look.sites[i].positions:
            raise ValueError('witness changed interval')
        event = dict(p.as_dict(),catalog=self.index.key,area=c,scope_label=AREAS[c],
                     crop=visit['rgb'],margins=visit['margins'],evidence_kind='candidate_only',
                     support=supplement(p).as_dict()['corroborating'])
        return lib,p,event

    def ask(self,query):
        fine = fine_request(query)
        if not fine:
            if parse(query)[0]=='select':
                raise ValueError('invalid_selection')
            prior = self.session
            result = self._base.ask(query)
            if result.get('matches') and (self.current is None or len(result['matches'])!=1):
                self._base.session = prior
                result.update(matches=[],status='review_required',check=dict(reason='tie'),
                              focused=self.current.window.key if self.current else None)
            return result
        kind,c = fine
        prior = self.current
        if kind!='search' and prior is None:
            raise ValueError('select_one_first')
        reply = dict(kind=kind,requested_area=c,matches=[],coverage='sampled_only',
                     reader=self.reader,catalog=self.index.key,scope=self._look.reel.clip,
                     focused=prior.window.key if prior else None)
        interval = None
        if kind=='inside':
            interval = prior.window.positions
        if kind=='previous':
            options = [w for w in self.index.base.by_clip[prior.clip.clip][0]
                       if w.positions[-1]<=prior.points[0]]
            reply['coverage'] = 'immediately_preceding_eligible_rest_only'
            if not options:
                return dict(reply,status='no_supported_candidate')
            interval = options[-1].positions
        trace = self._look.find((c,),interval=interval)
        item = trace['answers'][c]
        reply.update(look=trace,check=item)
        if item['index'] is None:
            status = ('no_supported_candidate' if item['reason'] in ('no_interval','no_support')
                      else 'review_required')
            return dict(reply,status=status)
        lib,p,event = self._project(trace,c)
        if kind=='previous':
            issues = dict(current=list(support(prior).issues),previous=list(support(p).issues))
            if any(issues.values()):
                return dict(reply,status='insufficient_support',issues=issues,withheld=[event])
        tentative = getattr(self._base,'tentative',{})
        if identity(p) in tentative:
            reply.update(provisional=True,issues=json.loads(tentative[identity(p)]))
        result = Session(lib,clip=p.clip.clip,k=1)
        result.current = p
        self.index.add(p,event)
        self._base.session = result
        return dict(reply,status='selected',matches=[event],focused=p.window.key)
