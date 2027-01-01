"""Local multi-file action search, duration challenge and earlier phone review.

Inputs are a trusted one-person library, index receipts, media and either local
weights or recorded observations. No remote services or model downloads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import claim_reader as claims
import earlier_instant
import prior_candidate as earlier
import review_session as duration
import seek_followup as seek
import witness_gap as gap
from episode_video import Archive
from evidence_origin import Binding
from evidence_thread import EvidenceThread, identity
from library_cli import load
from library_session import CollectionSession, request, AREAS
from request_journal import signature, dumps


PREVIOUS='那找前一次拿手机的间歇。'


def _read(file):
    return json.loads(Path(file).read_bytes())


def _stored(table):
    if (type(table) is not dict or set(table)!={'duration','phone','gap','action_id','gap_id'}
            or any(type(table[k]) is not dict for k in ('duration','phone','gap'))):
        raise ValueError('incomplete recorded readouts')
    def vote(rgb):
        return table['duration'][claims.key(rgb)]
    def see(rgb,claim,mode):
        if (claim,mode)!=('phone','binary'):raise ValueError('unrequested visual question')
        return table['phone'][claims.key(rgb)]
    def extra(rgb):
        return table['gap'][claims.key(rgb)]
    return vote,see,table['action_id'],extra,table['gap_id']


def _native(root):
    from bank_query import local_reader
    decoder=local_reader(root)
    m,p=decoder.model,decoder.processor
    return (duration.HandleReader(lambda:decoder),
            claims.Reader(m,p,decoder.producer),decoder.producer,
            gap.Reader(m,p,decoder.producer),decoder.producer)


def _forecasts(data,binding):
    if type(data) is not dict or set(data)!={'revision','locations'} or type(data['locations']) is not list:
        raise ValueError('incomplete forecast table')
    version=gap._revision(data['revision'])
    by={}
    for row in data['locations']:
        if (type(row) is not dict or set(row)!={'binding','revision','frame','past','index','points'}
                or type(row['points']) is not list or not all(type(p) is list for p in row['points'])):
            raise ValueError('incorrect locator shape')
        f=gap.Forecast(**dict(row,points=tuple(map(tuple,row['points']))))
        if f.binding!=binding.fingerprint or f.revision!=version or f.index in by:
            raise ValueError('index or version mismatch, or duplicate forecast')
        by[f.index]=f
    return by.get,version


def run(library,phones,search,length,attach,readers,*,previous=None,extra=None):
    """Ask the explicit questions in order and preserve the original event.

    attach(reel) opens a trusted source handle only after a successful search.
    readers() returns the duration, phone and gap readers with their revisions.
    A failed earlier-interval query does not authorize an instant instead.
    """
    if (not callable(attach) or not callable(readers) or type(search) is not str
            or request(search) is None or type(length) is not str
            or previous not in (PREVIOUS,None)
            or extra not in (None,earlier.QUESTION,earlier_instant.QUESTION)):
        raise ValueError('specify the requested search and supported follow-ups')
    t=EvidenceThread(CollectionSession(library,phones=phones))
    row=t.ask(search)
    p=t.reader.current
    look=row['answer']['look']
    cost=dict(search=look['cost'],duration=dict(images=0,rows=0),earlier=dict(images=0,rows=0))
    origin=None
    log=None
    supplement=None
    visits=[]
    status='no_anchor'
    if p is not None:
        spot=identity(p)
        turn=t.ask(length)
        if (turn['answer']['kind']!='duration' or not turn['answer'].get('continuous')
                or turn['place']!=spot or t.reader.current is not p):
            raise ValueError('expected a continuity question about the selected result')
        reel=library.books[p.clip.clip].reel
        vid,binding,locator,version=attach(reel)
        binding.require(reel,vid.archive)
        if vid.source!=binding.video or vid.name!=binding.grid:raise ValueError('incorrect evidence source')
        address=len(vid.history)
        # Re-seek the winning display frame even when its model readout was cached.
        marker,_=vid.read(p.at)
        at=reel.location(p.at)
        if (marker['frame']!=at['media_frame'] or marker['pts']!=at['pts'] or
                marker['source']!=reel.source or row['observation']['anchor']!=at):
            raise ValueError('search anchor at another timestamp')
        origin=dict(clip=reel.clip,video=reel.video,location=at,place=spot,
                    relation=AREAS[request(search).code],source=marker['source'],
                    replay_frame=marker['frame'],archive=marker['archive'],
                    selected_grid=binding.grid,clock=vid.expected)
        vote,action,aid,gaps,gid=readers()
        log,_=seek.run(t,vid,vote)
        if (log['body']['transcript']!=signature(t.transcript()) or t.reader.current is not p
                or log['body']['result']['review']['action']['media_frame']!=marker['frame']):
            raise ValueError('duration moved the action anchor')
        used=sum(o['observation'] is not None for o in log['body']['receipts'])
        cost['duration']=dict(images=used,rows=2*used)
        status='reviewed'
        if previous is not None:
            earlier_row=t.ask(previous)
            if earlier_row['answer']['kind']!='previous':raise ValueError('unexpected question')
            if earlier_row['observation'] is not None:
                status='earlier_selected'
                if extra is not None:raise ValueError('previous search changed focus, ask separately')
            else:
                status='earlier_unconfirmed'
        if extra is not None:
            if t.reader.current is not p:raise ValueError('lost the original anchor')
            if extra==earlier.QUESTION:
                supplement,_=earlier.inspect(t,vid,binding,extra,action,aid,locator,version,gaps,gid)
            else:
                plan=earlier_instant.plan(t,vid,binding,extra)[0]
                supplement,_=earlier_instant.inspect(t,vid,binding,extra,action,aid,
                                                       budget=2 if plan.rival is not None else 1)
            item=supplement['body']
            if t.reader.current is not p or item['context']!=signature(t.transcript()):
                raise ValueError('supplement changed context')
            cost['earlier']=dict(images=item['images'],rows=item['rows'])
        vid._check()
        visits=vid.history[address:]
    doc=dict(schema='review-walk-v1',status=status,search_source=library.mode,anchor=origin,
             conversation=t.transcript(),duration=log,supplement=supplement,logical=cost,
             seek_count=len(visits),decoded=sum(x['decoded'] for x in visits),positions=visits)
    return dict(doc,checksum=signature(doc))


def describe(log):
    if log['checksum']!=signature({k:v for k,v in log.items() if k!='checksum'}):
        raise ValueError('changed walk')
    x=log['anchor']
    if x is None:
        yield '未选出可复核的候选。没有执行时长和向前查找。'
        return
    yield f'检索到 {x["video"]}，候选部位为{x["relation"]}。'
    yield from duration.describe(log['duration'])
    if log['status']=='earlier_selected':
        u=log['conversation']['history'][-1]['observation']['anchor']
        yield f'前一段候选在文件内 {u["playback"]:.3f} 秒，第 {u["media_frame"]} 帧。'
    if log['status']=='earlier_unconfirmed':
        yield '无法确认紧邻的前一次间歇中有手持手机。'
    if log['supplement']:
        z=log['supplement']['body']
        if z['schema']=='prior-candidate-v1':
            yield from earlier.describe(log['supplement'])
        elif z['hit']:
            u=z['hit']['location']
            yield f'更早的手机画面在文件内 {u["playback"]:.3f} 秒，第 {u["media_frame"]} 帧。未确认对应间歇。'
        else:yield '抽查的更早画面未能确认手持手机。'


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('library',type=Path)
    a.add_argument('search')
    a.add_argument('duration')
    a.add_argument('--clip',action='append')
    for s in ('schedules','phones','media','archives','clocks','sources','forecasts'):
        a.add_argument('--'+s,type=Path,required=s in ('media','archives','clocks','sources'))
    a.add_argument('--previous',choices=[PREVIOUS])
    a.add_argument('--extra',choices=[earlier.QUESTION,earlier_instant.QUESTION])
    a.add_argument('--json',action='store_true')
    readers=a.add_mutually_exclusive_group(required=True)
    readers.add_argument('--model',type=Path)
    readers.add_argument('--recorded',type=Path)
    x=a.parse_args(argv)
    group=load(x.library,x.clip,schedules=x.schedules)
    phones={k:_read(x.phones/(k+'.phone.json')) for k in group.keys} if x.phones else None
    stamps=_read(x.sources)
    def attach(reel):
        k=reel.clip
        data=stamps[k]
        bind=Binding.load(data['binding'],data['stamp'])
        v=bind.open(reel,Archive(x.archives/(k+'.sqlite')),x.media/reel.video,
                    x.clocks/(k+'.clock.json'),data['clock'])
        forecasts=_read(x.forecasts/(k+'.json')) if x.forecasts else dict(revision='none',locations=[])
        return (v,bind,*_forecasts(forecasts,bind))
    def engine():
        return _native(x.model) if x.model else _stored(_read(x.recorded))
    try:
        log=run(group,phones,x.search,x.duration,attach,engine,previous=x.previous,extra=x.extra)
    except KeyError as exc:
        raise ValueError('missing media binding or trusted visual readout') from exc
    mode='local_model' if x.model else 'recorded'
    if x.json:print(dumps(dict(readout=mode,result=log)))
    else:
        print('首轮用已有索引。'+('复查使用本地模型。' if x.model else '复查使用已存判读。'))
        print('\n'.join(describe(log)))


if __name__=='__main__':main()
