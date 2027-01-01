"""Find two different rests in the same recording without moving a locked follow-up.

For a new search the phone index is available before the first head read.
A standard previous-event question still binds to the last selected rest.
All observations on which the earlier relation depends are pre-indexed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from unicodedata import normalize

from evidence_thread import EvidenceThread, identity
from joint_look import select
from look_session import LookSession, Look, _part
from motion_continuity import support
from motion_session import Session
from region_session import AREAS, ALLOWED, HIT
from request_journal import signature, dumps


def request(code):
    if type(code) is not str or code not in AREAS:
        raise ValueError('unsupported group')
    return '重新找放下哑铃到再拿起之间手碰到'+AREAS[code]+'的那次，更早的另一次间歇拿过手机。'


def parse_pair(text):
    """A closed, inspectable contract. An exact ear alone is not a disjunction."""
    if type(text) is not str or not 1<=len(text)<=512:
        return None
    s = re.sub(r'[\s?。、,!]','',normalize('NFKC',text))
    for c,choices in ALLOWED.items():
        hit = HIT+'(?:'+'|'.join(map(re.escape,choices))+')'
        if re.fullmatch(r'(?:重新)?找(?:出)?(?:我)?放下哑铃(?:后)?到(?:再|重新)拿起(?:来)?之间'+hit+
                        r'的那次(?:并且|且)?更早的另一次间歇(?:手里)?拿过手机',s):
            return c
        if re.fullmatch(r'(?:重新)?找(?:出)?(?:我)?在同一段录像里先在一次间歇拿过手机后来在另一次间歇'+hit+
                        r'的片段',s):
            return c
    return None


def scoped(look,c,allowed):
    """Run the same visual policy on a subset of whole intervals only."""
    if not isinstance(look,Look) or type(c) is not str or c not in AREAS:
        raise ValueError('bad contact search')
    possible = {w.positions for w in look.sites.values()}
    if type(allowed) not in (set,frozenset) or any(
        type(q) is not tuple or len(q)!=4 or any(type(i) is not int for i in q) or q not in possible
        for q in allowed):
        raise ValueError('expected complete intervals on this clock')
    if possible==allowed and possible:
        return look.find((c,))
    sub = [j for j,w in enumerate(look.sites.values()) if w.positions in allowed]
    ids = [i for i,w in look.sites.items() if w.positions in allowed]
    cost = dict(positions=len(ids),attempts=0,images=0,ranks=0,checks=0,language_rows=0)
    out = dict(reader=look.reader,budget=look._options['budget'],cost=cost,
               answers={c:dict(index=None,reason='no_earlier_support')},visits=[],checks=[])
    if not ids:
        return out
    def read(j):
        if look.source.crops[ids[j]] is not None:
            cost['images']+=1
            return look.source.rank(ids[j])
    def check(j,code):
        return look.source.check(ids[j],code)
    z = select(_part(look.timeline.schedule,sub),(c,),read,check,**look._options)
    cost.update(attempts=z['used'],ranks=cost['images'],checks=z['binary_calls'],
                language_rows=5*cost['images']+2*z['binary_calls'])
    for row in z['visits']+z['checks']:
        i = ids[row['index']]
        row.update(index=i,location=look.reel.location(i),rgb=look.source.crops[i])
    for key in ('index','proposed'):
        j = z['answers'][c].get(key)
        if j is not None:
            z['answers'][c][key]=ids[j]
    out.update(answers=z['answers'],visits=z['visits'],checks=z['checks'])
    return out


class RelatedRest(LookSession):
    """An atomic compound search. A rejection never moves the current focus."""
    def __init__(self,look,phone,*,review_previous=False):
        if phone is None:
            raise ValueError('a verified phone index is required')
        super().__init__(look,phone=phone,review_previous=review_previous)
        self.reader = signature(['motion-two-rests-v1',self.reader])
        self._joins,self._ledger = self._join()

    def _join(self):
        k = self._look.reel.clip
        rests = self.index.base.by_clip[k][0]
        events = self.index.base.events[k,'phone']
        table = {}
        stats = Counter(rests=len(rests),phone_groups=len(events),stored_views=0,stored_rows=0)
        # Unique precomputed leaders are billed at library construction.
        for group in events:
            for p in group:
                h = json.loads(self._base._bank[k,p.at])
                if h['view']['rgb'] is not None:
                    stats.update(stored_views=1,stored_rows=h['rows'])
        for w in rests:
            groups = [g for g in events if g[0].points[-1]<=w.positions[0]]
            if not groups:
                stats.update(no_prior=1)
                continue
            if len(groups[-1])!=1:
                stats.update(tie=1)
                continue
            a = groups[-1][0]
            check = json.loads(self._base._bank[k,a.at])
            if not check['eligible']:
                stats.update(unverified=1)
                continue
            table[w.positions]=a
            stats.update(allowed=1)
        return table,dict(stats)

    @property
    def eligible(self):
        return frozenset(self._joins)

    def ask(self,query):
        c = parse_pair(query)
        if not c:
            return super().ask(query)
        trace = scoped(self._look,c,self.eligible)
        hit = trace['answers'][c]
        before = self.current
        reply = dict(kind='search',operation='phone_before_contact',requested_area=c,matches=[],
                     reader=self.reader,catalog=self.index.key,scope=self._look.reel.clip,
                     coverage='sampled_only',order='earlier_different_rest',look=trace,
                     check=hit,phone_index=dict(self._ledger),
                     focused=before.window.key if before else None)
        if hit['index'] is None:
            status = ('no_supported_candidate' if hit['reason'] in ('no_support','no_earlier_support')
                      else 'review_required')
            return dict(reply,status=status)
        lib,p,event = self._project(trace,c)
        a = self._joins[p.window.positions]
        witness = json.loads(self._base._bank[a.clip.clip,a.at])
        if (p.clip.source!=a.clip.source or a.clip.tick(a.points[-1])>p.clip.tick(p.points[0])
                or not witness['eligible'] or a.at!=witness['view']['index']):
            raise RuntimeError('invalid two-event association')
        issues = dict(current=list(support(p).issues),previous=list(support(a).issues))
        prior = dict(event=self.index.event(a),check=witness,place=identity(a))
        if any(issues.values()):
            if not self._base.review_previous:
                return dict(reply,status='insufficient_support',issues=issues,
                            withheld=[event],withheld_prior=prior)
            self._base.tentative[identity(p)] = dumps(issues)
            reply.update(provisional=True,issues=issues)
        result = Session(lib,clip=p.clip.clip,k=1)
        result.current = p
        self.index.add(p,event)
        self._base.session = result
        return dict(reply,status='selected',matches=[event],earlier=prior,focused=p.window.key)


def conversation(look,phone,questions,*,review_previous=False):
    """On explicit compound requests return the later focus plus an earlier reference.

    Asking for the earlier phone next selects that rest for replay. A compound
    search by itself retains focus on the later contact, including for duration.
    """
    if type(questions) not in (list,tuple) or not questions:
        raise ValueError('please give at least one question')
    t = EvidenceThread(RelatedRest(look,phone,review_previous=review_previous))
    for q in questions:
        t.ask(q)
    return t


def main():
    from look_cli import load_clock,saved_source
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path)
    p.add_argument('questions',nargs='+')
    p.add_argument('--clip',required=True)
    p.add_argument('--phones',type=Path,required=True)
    p.add_argument('--schedules',type=Path)
    p.add_argument('--review-previous',action='store_true')
    p.add_argument('--media',type=Path)
    p.add_argument('--export',type=Path)
    a = p.parse_args()
    if (a.media is None)!=(a.export is None):
        p.error('supply both --media and --export')
    clock = load_clock(a.library,a.clip,a.schedules)
    phone = json.loads((a.phones/(a.clip+'.phone.json')).read_bytes())
    thread = conversation(Look(clock,saved_source(clock.reel,a.library)),phone,a.questions,
                          review_previous=a.review_previous)
    if a.media is not None:
        thread.export(a.media,a.export)
        thread.verify(a.export)
    print(dumps(thread.transcript()))


if __name__=='__main__':
    main()
