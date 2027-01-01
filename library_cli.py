"""Search a known person's videos with one visual budget across the library."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from evidence_thread import EvidenceThread
from library_look import Rule
from library_session import Collection, CollectionSession, request
from look_cli import load_clock, saved_source, _sync
from look_reader import OnDemand, ReadCache, Decoder
from look_session import Look
from motion_events import _name
from motion_session import clock_text
from request_journal import dumps


def load(library, clips=None, *, schedules=None, saved=None, views=None, cache=None,
         budget=4, feedback=True):
    """Given an already scoped list of solo recordings. No automatic subject linking."""
    if (views is None)!=(cache is None) or (saved is not None and views is not None):
        raise ValueError('choose saved readouts or views and a reader')
    if clips is None:
        clips = sorted(x.name[:-len('.reel.json')] for x in Path(library).glob('*.reel.json'))
    if (not isinstance(clips,(list,tuple)) or not clips or not all(_name(s) for s in clips)
            or len(set(k.casefold() for k in clips))!=len(clips)):
        raise ValueError('expected a nonempty collection of distinct clip IDs')
    films = []
    for k in clips:
        t = load_clock(library,k,schedules)
        data = (saved_source(t.reel,saved or library) if cache is None else
                OnDemand(t.reel,Path(views)/(k+'.npz'),cache))
        films.append(Look(t,data,budget=budget,feedback=feedback))
    return Collection(films,budget=budget,rule=Rule(feedback=feedback))


def run(collection, questions, *, shared=False, phones=None, media=None, export=None):
    if (not isinstance(collection,Collection) or type(shared) is not bool or
            not isinstance(questions,(list,tuple)) or not questions or
            any(type(s) is not str or not s.strip()for s in questions)
            or (media is None)!=(export is None) or
            shared and (len(questions)!=2 or export is not None or phones is not None)):
        raise ValueError('invalid session arguments')
    out = dict(schema='motion-shelf-query-v1',keys=list(collection.keys),reader=collection.key,
               source=collection.mode,additional_crops_only=True,ledger=[])
    cache = None
    if collection.mode=='on_demand':
        caches = [look.source.cache for look in collection.books.values()]
        cache = caches[0]
        if any(c is not cache for c in caches):
            raise ValueError('one shared cache required for accounting')
        out.update(decoder=cache.decoder.revision,mode=cache.decoder.mode)
    def pay(thunk):
        if cache:
            old,before = cache.decoder.cost.copy(),cache.cost.copy()
        t = _sync(cache)
        ans = thunk()
        entry = dict(seconds=_sync(cache)-t)
        log = ans if shared else ans['answer'].get('look')
        entry['logical'] = log['cost'] if log else {}
        if cache:
            entry.update(actual=dict(cache.decoder.cost-old),cache=dict(cache.cost-before))
        out['ledger'].append(entry)
        return ans
    if shared:
        out['questions'] = list(questions)
        out['shared'] = pay(lambda:collection.search(*questions))
    else:
        started = perf_counter()
        thread = EvidenceThread(CollectionSession(collection,phones=phones))
        out['open_seconds'] = perf_counter()-started
        for query in questions:
            pay(lambda:thread.ask(query))
        out['conversation'] = thread.transcript()
        if media is not None:
            t = perf_counter()
            thread.export(media,export)
            thread.verify(export)
            out.update(playback=str(Path(export)/'conversation.json'),export_seconds=perf_counter()-t)
    return out


def _say(reel,loc):
    return (reel+'  原片 '+clock_text(loc['seconds'])+
            '  文件内 '+clock_text(loc['playback'])+'  原帧 '+str(loc['frame']))


def summary(doc):
    yield '录像数 '+str(len(doc['keys']))+'，每次新查共享图量。命中仅供回放核查。'
    if 'shared' in doc:
        g = doc['shared']
        for q in doc['questions']:
            a = g['answers'][request(q).code]
            yield q
            if a['index'] is None:
                yield '没有确认的候选，原因 '+a['reason']
            else:
                r = next(v for v in g['visits'] if v['site']==a['site'])
                yield _say(r['clip'],r['location'])
    else:
        for t in doc['conversation']['history']:
            yield t['question']
            a = t['answer']
            if t['observation']:
                event = a['matches'][0]
                yield _say(event['video'],t['observation']['anchor'])
                lo,hi = event['duration_ticks']
                yield ('采样时长范围 %.3f 到 %.3f 秒，未验证全程连续。'%
                       (lo/event['clock'],hi/event['clock']))
                if event.get('disputed_grips'):
                    yield '有握持冲突，需复核。'
            elif a['kind']=='duration':
                yield {'match':'按采样范围符合','exclude':'按采样范围不符合',
                       'review':'信息不足，需复核。'}[a['result']]
            else:
                yield {'clarify':'暂不支持此问法或缺少前文。'}.get(a['kind'],'未找到确认的证据。')+' '+a['status']
                if t['place']:
                    yield '保留原结果。'
    logical,actual = Counter(),Counter()
    for row in doc['ledger']:
        logical.update(row['logical'])
        actual.update(row.get('actual',{}))
    yield '新增部位取证尝试 %d 次，逻辑判读 %d 行。'%(logical['attempts'],logical['language_rows'])
    if doc['source']=='on_demand':
        yield '模型实际编码 %d 张，处理 %d 行。'%(actual['images'],actual['rows'])
    else:
        yield '本次使用已存读数。'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path)
    p.add_argument('questions',nargs='+')
    p.add_argument('--clip',action='append',help='repeat per film or supply one person per directory')
    for name in ('schedules','saved','model','views','phones','media','export'):
        p.add_argument('--'+name,type=Path)
    for name in ('json','share','no-feedback'):
        p.add_argument('--'+name,action='store_true')
    p.add_argument('--mode',choices=('single','grouped','prefix'))
    p.add_argument('--budget',type=int,choices=range(1,5),default=4)
    a = p.parse_args(argv)
    if ((a.model is None)!=(a.views is None) or a.saved and a.model or a.mode and not a.model):
        p.error('supply --model and --views together, separately from --saved')
    if (a.media is None)!=(a.export is None) or a.share and (len(a.questions)!=2 or a.phones or a.export):
        p.error('pair --media with --export and use --share only with two standalone searches')
    t = perf_counter()
    cache = None
    if a.model:
        from bank_query import local_reader
        native = local_reader(a.model)
        cache = ReadCache(Decoder(native.model,native.processor,native.producer,mode=a.mode or 'single'))
    c = load(a.library,a.clip,schedules=a.schedules,saved=a.saved,views=a.views,cache=cache,
             budget=a.budget,feedback=not a.no_feedback)
    phones = ({k:json.loads((a.phones/(k+'.phone.json')).read_bytes())for k in c.keys}
              if a.phones else None)
    elapsed = _sync(cache)-t
    doc = run(c,a.questions,phones=phones,shared=a.share,media=a.media,export=a.export)
    doc['prepare_seconds'] = elapsed
    print(dumps(doc) if a.json else '\n'.join(summary(doc)))


if __name__ == '__main__':
    main()
