"""Chinese phone, contact and duration queries with a bound same-frame receipt.

Use previously verified files. No model loads during a query. An unsuccessful
check does not promote a different time, clip or earlier event.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path

from contact_check import CheckedSession, describe as render
from evidence_thread import EvidenceThread
from hand_audit import verified
from motion_session import Session, load_reels, parse
from region_session import AreaIndex, Scores, fine_request
from request_journal import signature, dumps


class PhoneSession(CheckedSession):
    """Top-one only. Default previous-event guard remains on.

    review_previous=True lets the user inspect the nearest *tentative*
    earlier candidate, with every original continuity issue attached.
    """
    def __init__(self, base, receipts, *, review_previous=False, coarse=False):
        if (not isinstance(base,CheckedSession) or isinstance(base,PhoneSession)
                or base.current is not None or base.session.options
                or type(coarse) is not bool or type(review_previous) is not bool):
            raise ValueError('need an empty contact session and explicit flags')
        super().__init__(base.index, base.checks.values(), clip=base.session.clip,
                         policy=base.policy,cutoff=base.cutoff)
        if set(receipts)!=set(self.index.base.reels):
            raise ValueError('supply phone evidence for each film')
        self._bank = {}
        versions, proofs = set(), []
        for k,r in sorted(self.index.base.reels.items()):
            doc = verified(r,receipts[k])
            d = doc['body']
            versions.add(d['revision'])
            proofs.append(doc['checksum'])
            for row,check in zip(d['views'],d['checks']):
                self._bank[k,row['index']] = dumps(dict(
                    **check, view=row, receipt=doc['checksum'], revision=d['revision']))
        if len(versions)!=1:
            raise ValueError('mixed phone evidence revisions')
        self.review_previous = review_previous
        self.coarse = coarse
        self.reader = signature(['motion-phone-session-v1',base.reader,proofs,review_previous,coarse])
        self.tentative = {}

    @classmethod
    def open(cls, library, phones, *, areas=None, checks=None, clip=None, review_previous=False):
        if areas is None:
            if checks is not None:
                raise ValueError('checks require a contact index')
            def stub(r):
                blank = (None,)*len(r.rows)
                return Scores(r,signature('no contact index'),blank,blank)
            idx = AreaIndex(map(stub,load_reels(library)))
            base = CheckedSession(idx,clip=clip,policy='margin',cutoff=0.)
        else:
            base = CheckedSession.open(library,areas,checks=checks,clip=clip)
        entries = {k:json.loads((Path(phones)/(k+'.phone.json')).read_bytes())
                   for k in base.index.base.reels}
        return cls(base,entries,coarse=areas is None,review_previous=review_previous)

    def _ancestor(self, kind, area, goal):
        prior = self.current
        reply = super()._ancestor(kind, area, goal)
        if kind!='previous' or not self.review_previous or reply['status']!='insufficient_support':
            return reply
        lib = self.index.by_area[area]
        group = [v for v in lib.events[prior.clip.clip, goal.target]
                 if v[0].points[-1]<=prior.points[0]][-1]
        if len(group)!=1:
            return reply
        p = group[0]
        if [self.index.event(p)]!=reply['withheld']:
            raise ValueError('earlier candidate changed')
        self.session = Session(lib,clip=self.session.clip,k=1)
        self.session.current, self.session.options = p, group
        reply.update(focused=p.window.key,status='selected',matches=reply.pop('withheld'),
                     provisional=True)
        return reply

    def _reject(self, before, out, decision):
        self.session = before
        self.session.options = ()
        held = out.pop('matches',[])
        out.update(matches=[],withheld=held,status='review_required',
                   focused=self.current.window.key if self.current else None,check=decision)
        out.pop('provisional',None)
        return out

    def ask(self, query):
        area = fine_request(query)
        if self.coarse and area:
            raise ValueError('unsupported_request')
        before = copy(self.session)
        if not area and parse(query)[0]=='select':
            raise ValueError('invalid_selection')
        try:
            out = super().ask(query)
            kind = out['kind']
            if out.get('status')=='review_required':
                self.session = before
                self.session.options = ()
                out['focused'] = self.current.window.key if self.current else None
                out.pop('provisional',None)
                return out
            if out.get('matches') and (self.current is None or len(out['matches'])!=1):
                return self._reject(before,out,dict(eligible=False,reason='tie'))
            if kind in ('previous','inside') and out.get('status')!='selected':
                self.session = before
                self.session.options = ()
                out['focused'] = self.current.window.key if self.current else None
                out.pop('provisional',None)
                return out
            p = self.current
            if out.get('matches') and p is not None and p.target=='phone':
                self.index.area(p)
                item = json.loads(self._bank[p.clip.clip,p.at])
                if not item['eligible']:
                    return self._reject(before,out,item)
                out['check'] = item
            if p is not None:
                from evidence_thread import identity
                key = identity(p)
                if out.get('provisional'):
                    self.tentative[key] = dumps(out['issues'])
                elif kind=='search' and out.get('status')=='selected':
                    self.tentative.pop(key,None)
                if key in self.tentative:
                    out.update(provisional=True,issues=json.loads(self.tentative[key]))
                    if kind=='duration':
                        out['result'] = 'review'
            self.session.options = ()
            return out
        except Exception:
            self.session = before
            raise


def describe(out):
    msg = render(out)
    check = out.get('check',{})
    if 'view' in check:
        msg += {'supported':' 同一时刻的手部画面支持手持手机。',
                'unconfirmed':' 手部画面未能确认手持手机。',
                'possible_grip':' 仍有握住哑铃把手的迹象。',
                'invalid_verdict':' 复核没有给出有效选项。',
                'missing_crop':' 该时刻缺少手部画面。'}[check['reason']]
    if out.get('provisional'):
        msg += ' 仅供复看，前后间歇的边界证据仍有缺口。'
    return msg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    parser.add_argument('phones',type=Path)
    parser.add_argument('questions',nargs='+')
    parser.add_argument('--areas',type=Path)
    parser.add_argument('--checks',type=Path)
    parser.add_argument('--clip')
    parser.add_argument('--review-previous',action='store_true')
    parser.add_argument('--media',type=Path)
    parser.add_argument('--export',type=Path)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    if (args.media is None)!=(args.export is None):
        parser.error('specify --media and --export together')
    s = PhoneSession.open(args.library,args.phones,areas=args.areas,checks=args.checks,
                          clip=args.clip,review_previous=args.review_previous)
    thread = EvidenceThread(s)
    for question in args.questions:
        row = thread.ask(question)
        if not args.json:
            print(question)
            print(describe(row['answer']))
    doc = thread.export(args.media,args.export) if args.export else None
    if args.json:
        print(dumps(doc or thread.transcript()))
    elif doc is not None:
        print('已写入',len(doc['record']['media']),'个回放片段。')


if __name__=='__main__':
    main()
