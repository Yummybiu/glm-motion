"""Ask about hand contact on a local exercise recording. No model downloads.

An offline replay and an on-demand model run are distinct modes. The library
and optional replay bundles should be kept in the user's private directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from contact_check import Checks, describe as describe_check
from evidence_thread import EvidenceThread
from look_reader import Decoder, OnDemand, ReadCache
from look_session import Look, LookSession, Saved, Timeline
from motion_events import Reel, _name
from motion_session import describe, clock_text
from phone_session import describe as describe_phone
from region_session import Scores, AREAS
from request_journal import dumps


def _read(path):
    return json.loads(Path(path).read_bytes())


def load_clock(library, clip, schedules=None):
    if not _name(clip):
        raise ValueError('invalid clip id')
    reel = Reel.load(_read(Path(library)/(clip+'.reel.json')))
    if reel.clip != clip:
        raise ValueError('incorrect clip')
    return Timeline.open(reel, Path(schedules or library)/(clip+'.schedule.json'))


def saved_source(reel, library):
    directory = Path(library)
    s = Scores.load(reel, _read(directory/(reel.clip+'.areas.json')))
    return Saved(Checks.load(s, _read(directory/(reel.clip+'.checks.json'))))


def _sync(cache):
    if cache is not None:
        cache.decoder.torch.cuda.synchronize(cache.decoder.device)
    return perf_counter()


def run(look, questions, *, shared=False, phone=None, review_previous=False,
        media=None, export=None):
    """Report source-aligned observations and separate logical and physical ledgers."""
    if (type(questions) not in (tuple,list) or not questions or
            not all(type(q) is str and q.strip() for q in questions)
            or (media is None)!=(export is None)
            or type(shared) is not bool or type(review_previous) is not bool):
        raise ValueError('expected questions and paired media/export options')
    if shared and (len(questions)!=2 or phone is not None or review_previous or export):
        raise ValueError('shared mode expects two searches and no follow-up options')
    cache = look.source.cache if isinstance(look.source,OnDemand) else None
    if cache is None and not isinstance(look.source,Saved):
        raise ValueError('choose on-demand or explicitly saved evidence')
    out = dict(schema='motion-look-run-v1', clip=look.reel.clip, reader=look.reader,
               source='on_demand' if cache else 'saved_readouts',
               additional_crops_only=True, ledger=[])
    if cache:
        out.update(decoder=cache.decoder.revision, mode=cache.decoder.mode)

    def pay(thunk):
        if cache:
            old, before = cache.decoder.cost.copy(), cache.cost.copy()
        t = _sync(cache)
        receipt = thunk()
        row = dict(seconds=_sync(cache)-t)
        trace = receipt if shared else receipt['answer'].get('look')
        row['logical'] = trace['cost'] if trace else {}
        if cache:
            row.update(compute=dict(cache.decoder.cost-old), cache=dict(cache.cost-before))
        out['ledger'].append(row)
        return receipt

    if shared:
        out.update(questions=list(questions), shared=pay(lambda:look.search(*questions)))
    else:
        session = EvidenceThread(LookSession(look,phone=phone,review_previous=review_previous))
        for question in questions:
            pay(lambda:session.ask(question))
        out['conversation'] = session.transcript()
        if export is not None:
            media_ledger = session.export(media,export)
            session.verify(export)
            out['export'] = dict(checksum=media_ledger['checksum'],
                                 clips=len(media_ledger['record']['media']))
    return out


def _description(z):
    if z.get('requested_area') and z.get('matches'):
        p = z['matches'][0]
        msg = describe(p).replace('碰头脸候选','碰'+AREAS[z['requested_area']]+'候选')
        if z.get('provisional'):
            msg += '\n当前间歇的边界证据有缺口，仅供复核。'
        return msg
    if z.get('coverage')=='immediately_preceding_eligible_rest_only' and not z.get('matches'):
        return '相邻的上一个候选间歇缺少支持，保留原结果。'
    if 'view' in z.get('check',{}) or z.get('provisional'):
        return describe_phone(z)
    return describe_check(z)


def output(result):
    yield ('使用预存判读，计数表示逻辑请求。' if result['source']=='saved_readouts'
           else '按需读取局部图，新增计算单列。')
    if 'shared' in result:
        z = result['shared']
        for c, a in z['answers'].items():
            text = '未确认'
            if a['index'] is not None:
                v = next(r for r in z['visits'] if r['index']==a['index'])['location']
                text = (f"候选在原片 {clock_text(v['seconds'])} 第 {v['frame']} 帧，"
                        f"片内 {clock_text(v['playback'])}")
            yield '手碰'+AREAS[c]+'  '+text
    else:
        for t in result['conversation']['history']:
            yield t['question']
            yield _description(t['answer'])
            if t['place']:
                yield '当前间歇 '+t['place'][:12]
    tally,compute = Counter(), Counter()
    for v in result['ledger']:
        tally.update(v['logical'])
        compute.update(v.get('compute',{}))
    yield f"局部取图 {tally['attempts']} 次，逻辑提示 {tally['language_rows']} 行。"
    if result['source']=='on_demand':
        yield f"实际编码 {compute['images']} 张，语言模型新处理 {compute['prefill']} 个位置。"
    if 'export' in result:
        yield f"已保存并校验 {result['export']['clips']} 段回放。"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=Path)
    p.add_argument('questions', nargs='+')
    p.add_argument('--clip',required=True)
    for name in ('schedules','saved','model','views','phones','media','export'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--mode',choices=('single','grouped','prefix'))
    p.add_argument('--budget',type=int,choices=range(1,5),default=4)
    for name in ('share','review-previous','no-feedback','fallback','json'):
        p.add_argument('--'+name,action='store_true')
    a = p.parse_args(argv)
    if a.model is None and (a.views or a.mode) or a.model and (a.saved or not a.views):
        p.error('supply --model and --views together, separately from --saved')
    if (a.media is None)!=(a.export is None) or a.review_previous and not a.phones:
        p.error('pair --media with --export and --review-previous with --phones')
    if a.share and (len(a.questions)!=2 or a.phones or a.export):
        p.error('--share is only for two region searches')
    t = perf_counter()
    timeline = load_clock(a.library,a.clip,a.schedules)
    phone = _read(a.phones/(a.clip+'.phone.json')) if a.phones else None
    if a.model:
        from bank_query import local_reader
        native = local_reader(a.model)
        cache = ReadCache(Decoder(native.model,native.processor,native.producer,
                                  mode=a.mode or 'single'))
        source = OnDemand(timeline.reel,a.views,cache)
        _sync(cache)
    else:
        source = saved_source(timeline.reel,a.saved or a.library)
    look = Look(timeline,source,budget=a.budget,feedback=not a.no_feedback,fallback=a.fallback)
    prep = perf_counter()-t
    doc = run(look,a.questions,shared=a.share,phone=phone,review_previous=a.review_previous,
              media=a.media,export=a.export)
    doc['prepare_seconds'] = prep
    print(dumps(doc) if a.json else '\n'.join(output(doc)))


if __name__ == '__main__':
    main()
