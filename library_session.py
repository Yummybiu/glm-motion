"""One person's known recordings. Share a finite budget across files.

The caller supplies the library scope. The service neither identifies a person
nor infers that recordings with matching clothes show the same person.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
from unicodedata import normalize

import numpy as np

from break_plan import Goal, clean
from break_terms import terms
from duration_bounds import compare
from library_look import Directory, Rule, search
from look_reader import OnDemand
from look_session import Look, LookSession, Saved
from motion_events import Proposal
from motion_session import Session, Library, parse, PREFIX, REL, GRIP, END
from region_session import AreaSession, fine_request, HIT, ALLOWED, AREAS
from request_journal import signature


@dataclass(frozen=True)
class Request:
    code: str
    op: str = 'any'
    seconds: int = 0

    def __post_init__(self):
        if type(self.code) is not str or self.code not in AREAS:
            raise ValueError('unsupported_request')
        Goal('head',self.op,self.seconds)

    def test(self, reel, window):
        if self.op == 'any':
            return 'match'
        if window.disputed:
            return 'review'
        return compare(window.bounds,self.op,self.seconds*reel.clock)


def text(request):
    field = dict(gt='超过',ge='至少',lt='少于',le='不超过',eq='恰好')
    limit = ('' if request.op == 'any' else
             '间歇'+field[request.op]+str(request.seconds)+'秒并且')
    return '找出我放下哑铃后、再拿起来之前，'+limit+'手碰到'+AREAS[request.code]+'的那次。'


def request(query):
    """Recognize one unconditional region query or a limit on the entire rest."""
    first = fine_request(query)
    if first:
        return Request(first[1]) if first[0]=='search' else None
    s = normalize('NFKC',clean(query))
    if re.search(r'\d[\s?。、,!]+\d', s) or '§' in s:
        return None
    v = terms(s)
    if not v.seconds or v.op in ('any',None):
        return None
    name = {'gt':'超过|大于','ge':'至少|最少','eq':'恰好|刚好|等于',
            'lt':'小于|少于|不满','le':'不超过|至多'}
    op = '(?:'+name[v.op]+')'
    shape = re.sub(r'[\s?。、,!]', '', v.masked)
    for code,choices in ALLOWED.items():
        hit = HIT+'(?:'+'|'.join(map(re.escape,choices))+')'
        limit = '(?:整段)?(?:间歇|休息|停歇)(?:时长)?(?:了)?'+op+'§'
        left = '(?:'+PREFIX+')?'+REL+GRIP
        if re.fullmatch(left+limit+'(?:并且|且|期间|并)?'+hit+END,shape):
            return Request(code,v.op,v.seconds)
    return None


def _version(source):
    if isinstance(source, Saved):
        return 'saved',source._data.scores.revision,source._data.revision
    if isinstance(source, OnDemand):
        return 'on_demand',source.cache.decoder.revision
    raise ValueError('a saved or on-demand readout is required')


class Collection:
    """Immutable selection scope, shared between otherwise independent requests."""
    def __init__(self, looks, *, budget=4, rule=Rule()):
        films = tuple(looks)
        if (type(budget) is not int or not 1<=budget<=4 or not isinstance(rule,Rule)
                or not films or any(not isinstance(x,Look)for x in films)):
            raise ValueError('expected indexed films and a visual budget of 1 to 4')
        self.library = Library(x.reel for x in films)
        versions = {_version(x.source) for x in films}
        if len(versions)!=1:
            raise ValueError('mixed scoring paths')
        if any(x._options['budget']!=budget for x in films):
            raise ValueError('use one budget for initial and follow-up requests')
        if any(x._options['feedback']!=rule.feedback for x in films):
            raise ValueError('use one feedback mode for initial and follow-up requests')
        if any(x._options['fallback'] for x in films):
            raise ValueError('library search has no implicit retry')
        checksums = {x.reel.clip:x.reel.record()['checksum'] for x in films}
        aims = sorted(films,key=lambda x: signature(('film',checksums[x.reel.clip],x.reel.clip)))
        self.books = {x.reel.clip:x for x in aims}
        self.rule,self.budget = rule,budget
        self.key = signature(['motion-shelf-v1',budget,asdict(rule),[x.reader for x in aims]])
        self.mode = next(iter(versions))[0]
        self.keys = tuple(self.books)
        self._catalog = {}
        widths = set()
        for x in aims:
            z = x.timeline.schedule
            if z is None:
                continue
            widths.add(z.expected.shape[1])
            for j,(i,w) in enumerate(x.sites.items()):
                r = x.reel
                self._catalog[r.clip,i] = (w,z.expected[j],
                      signature(['slot',checksums[r.clip],r.rows[i].frame]))
        if len(widths)>1:
            raise ValueError('incompatible motion hypotheses')
        self._cached = {}

    def scope(self,op,seconds):
        """Keep all films in the audit even when no eligible interval remains."""
        query = Request('A',op,seconds)
        key = (op,seconds)
        if key in self._cached:
            return self._cached[key]
        options = {}
        stats = Counter()
        for k,r in self.library.reels.items():
            windows,blocked = self.library.by_clip[k]
            stats.update(reels=1,brackets=len(windows),blocked=len(blocked))
            for w in windows:
                s = query.test(r,w)
                options[k,w.positions] = s
                stats[s]+=1
        sites = tuple((k,i) for (k,i),(w,_,_) in self._catalog.items()
                      if options[k,w.positions]=='match')
        index = None
        if sites:
            table = [self._catalog[key]for key in sites]
            ranks = np.argsort([z[2]for z in table]).argsort()
            index = Directory(tuple(self.keys.index(k)for k,i in sites),
                        tuple(w.positions[0]for w,_,_ in table),
                        tuple(i for k,i in sites),tuple(map(int,ranks)),
                        np.stack([x for _,x,_ in table]))
        if len(self._cached)>=16:
            del self._cached[next(iter(self._cached))]
        self._cached[key] = (index,sites,tuple(sorted(stats.items())))
        return self._cached[key]

    def search(self,*questions):
        return self.find(*(request(query) for query in questions))

    def find(self,*queries):
        if (len(queries) not in (1,2) or not all(isinstance(q,Request)for q in queries)
                or len({q.code for q in queries})!=len(queries)
                or len({(q.op,q.seconds)for q in queries})!=1):
            raise ValueError('one or two distinct regions with the same duration filter expected')
        first = queries[0]
        index,places,limits = self.scope(first.op,first.seconds)
        charges = Counter(attempts=0,images=0,checks=0,language_rows=0,files=0)
        seen = set()
        def locate(j):
            k,i = places[j]
            x = self.books[k]
            return x,i
        def read(j):
            x,i = locate(j)
            charges['attempts']+=1
            seen.add(x.reel.clip)
            if x.source.crops[i] is None:
                return None
            charges.update(images=1,language_rows=5)
            val = x.source.rank(i)
            return list(val) if val is not None else None
        def check(j,c):
            x,i = locate(j)
            charges.update(checks=1,language_rows=2)
            pair = x.source.check(i,c)
            return list(pair) if pair is not None else None
        codes = tuple(v.code for v in queries)
        if index is None:
            output = dict(budget=self.budget,visits=[],checks=[],
                 answers={c:dict(reason='no_candidates',site=None)for c in codes})
        else:
            output = search(index,codes,read,check,budget=self.budget,rule=self.rule)
        charges['files'] = len(seen)
        for row in output['visits']+output['checks']:
            x,i = locate(row['site'])
            r = x.reel
            row.update(clip=r.clip,source=r.source,index=i,location=r.location(i),rgb=x.source.crops[i])
        for item in output['answers'].values():
            at = item['site']
            item['clip'],item['index'] = (None,None) if at is None else places[at]
        output.update(source=self.mode,reader=self.key,cost=dict(charges),positions=len(places),
              scope=dict(limits),questions=[asdict(v)for v in queries])
        return output


class _Registry:
    def __init__(self,readers,key):
        self.readers,self.key = readers,key

    def area(self,p):
        if not isinstance(p,Proposal) or p.clip.clip not in self.readers:
            raise ValueError('unrecognized film')
        return self.readers[p.clip.clip].index.area(p)

    def event(self,p):
        self.area(p)
        return self.readers[p.clip.clip].index.event(p)


class CollectionSession(AreaSession):
    """A search may switch videos. Inside and earlier questions remain file-local."""
    def __init__(self,collection,*,phones=None):
        if not isinstance(collection,Collection):
            raise ValueError('no collection')
        if phones is not None and (not isinstance(phones,dict) or set(phones)!=set(collection.keys)):
            raise ValueError('missing or extra phone ledgers')
        self.collection = collection
        self._phones = phones is not None
        self._by = {k:LookSession(x,phone=None if phones is None else phones[k])
                    for k,x in collection.books.items()}
        self.reader = signature(['motion-shelf-thread-v1',collection.key,[s.reader for s in self._by.values()]])
        self.index = _Registry(self._by,self.reader)
        self._empty = Session(collection.library,k=1)
        self._active = None

    @property
    def session(self):
        return self._empty if self._active is None else self._active.session

    def ask(self,query):
        q = request(query)
        before = self.current.window.key if self.current else None
        if q is None:
            fine = fine_request(query)
            kind = fine[0] if fine else parse(query)[0]
            if kind not in ('duration','previous','inside'):
                raise ValueError('unsupported_request')
            if self._active is None:
                raise ValueError('select_one_first')
            if kind=='previous' and not fine and parse(query)[1].target=='phone' and not self._phones:
                return dict(kind=kind,status='missing_phone_evidence',matches=[],focused=before,
                            scope=self.current.clip.clip)
            return self._active.ask(query)
        trace = self.collection.find(q)
        hit = trace['answers'][q.code]
        reply = dict(kind='search',requested_area=q.code,constraint=asdict(q),matches=[],
                     reader=self.reader,coverage='sampled_only',catalog=self.index.key,look=trace,
                     check=hit,focused=before,scope=list(self.collection.keys))
        if hit['index'] is None:
            status = ('review_required' if hit['reason'] in ('missing','rejected','tie') or
                     trace['scope'].get('review',0) else 'no_supported_candidate')
            return dict(reply,status=status)
        k = hit['clip']
        row = self._by[k]
        local = dict(reader=self.reader,bound=signature(trace),answers={q.code:hit},
                     visits=[v for v in trace['visits'] if v['clip']==k])
        lib,p,record = row._project(local,q.code)
        if p.at!=hit['index'] or p.clip.clip!=k or q.test(p.clip,p.window)!='match':
            raise RuntimeError('unbound search result')
        session = Session(lib,clip=k,k=1)
        session.current = p
        row.index.add(p,record)
        row._base.session = session
        self._active = row
        return dict(reply,status='selected',matches=[record],focused=p.window.key,
                    continuity_verified=False,selected_clip=k)
