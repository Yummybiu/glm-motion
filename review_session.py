"""Follow a duration question with a bounded search for a disqualifying grip.

The positional index is already paid for. A charged read re-decodes a frame
from the actual video and tests the handle using a larger wrist context.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from break_plan import Goal
from evidence_thread import EvidenceThread
from episode_video import Archive
import hand_evidence as he
import hand_reader
import interval_challenge as ic
from motion_events import Proposal
from request_journal import signature, dumps
from wrist_index import aligned

ASK = tuple(hand_reader.select(('grip0','grip1')))
SCHEMA = 'motion-recheck-v1'


def verify_clock(p, archive):
    if not isinstance(archive,Archive) or not isinstance(p,Proposal):
        raise ValueError('require the original wrist archive and prediction')
    r=p.clip
    info=archive.info
    if (r.source!=info['source'] or r.clock!=archive.clock or
            r.step!=info['pose'].get('pts_step',1) or len(r.rows)!=len(archive.rows)):
        raise ValueError('wrong recording, grid or clock')
    for i,x in enumerate(archive.rows):
        loc=r.location(i)
        if ((loc['media_frame'],loc['pts'],loc['tick']-r.offset)!=
                (x['frame'],x['pts'],x['tick'])):
            raise ValueError('wrist archive does not match the source timestamps')


def predicate(rows):
    """Two original answer-letter orders. A missing side cannot prove absence."""
    if type(rows) is not list or len(rows)!=2:
        raise ValueError('expected two handle questions')
    pair=[]
    for row in rows:
        if type(row) is not list or len(row)!=6:
            raise ValueError('expected five logits plus token')
        token=he._valid(row)
        if token>=2**31 or max(map(abs,row[:5]))>1.e6:
            raise ValueError('unexpected logit or token')
        pair.append([row[0],row[1],token])
    val=aligned(pair)
    return 0 if val is None else int(val[1])-int(val[2])


def receipt(at, photo, observation):
    if type(photo) is not dict or photo.get('kind') not in ('missing','single','apart','together'):
        raise ValueError('missing image descriptor')
    if (at['index'],at['media_frame'],at['pts'],at['clock'])!=(
            photo['index'],photo['frame'],photo['pts'],photo['clock']):
        raise ValueError('read at another point')
    missing=photo['kind']=='missing'
    if missing!=(photo['rgb'] is None) or missing!=(observation is None):
        raise ValueError('missing photo and record differ')
    if not missing:
        if (type(observation) is not dict or set(observation)!={'producer','rows','prompts'} or
                observation['prompts']!=signature(ASK) or type(observation['producer']) is not str or
                not observation['producer'].strip()):
            raise ValueError('unbound answer')
        state=predicate(observation['rows'])
        if state<0 and photo['kind']=='single':
            state=0
    else:
        state=0
    record=dict(at=at,photo=photo,observation=observation,state=state)
    return record,ic.Read(state,signature(record))


def _settings(thread, support, budget, even_if_short):
    if (not isinstance(thread,EvidenceThread) or not thread.turns or
            type(budget) is not int or not 0<=budget<=2 or type(even_if_short) is not bool):
        raise ValueError('expected a current duration question and up to two reads')
    p=thread.reader.current
    if p is None or thread.turns[-1].ref is not p:
        raise ValueError('no active event')
    r=p.clip
    if support is None:
        cue=[x.held for x in r.rows]
        source='raw_index_sign'
    else:
        if (type(support) is not dict or set(support)!={'source','values','producer','grid'} or
                support['source']!=r.source or support['grid']!=grid(r)
                or type(support['producer']) is not str or not support['producer'].strip()
                or type(support['values']) is not list or len(support['values'])!=len(r.rows)
                or not all(ic._check(x) for x in support['values'])):
            raise ValueError('support must match the full index')
        cue=support['values']
        source=support['producer']
    _,b,c,_=p.window.positions
    rule='certificate' if max(cue[b+1:c],default=0)>0 else 'spacing'
    start=ic.follow(thread,cue,lambda _:None,budget=0,policy=rule)
    redundant=start['review']['start']['conditional']['anywhere']=='exclude'
    return p,cue,dict(source=source,support=signature(support),rule=rule,grid=grid(r),
                 requested=budget,even_if_short=even_if_short,
                 budget=0 if redundant and not even_if_short else budget,
                 already_excluded=redundant)


def grid(r):
    return signature([r.source,r.step,r.origin,r.clock,r.first,r.offset,
                      [[x.frame,x.pts]for x in r.rows]])


def _envelope(thread, config, result, reviews):
    body=dict(schema=SCHEMA,transcript=signature(thread.transcript()),config=config,
              result=result,receipts=reviews)
    return dict(body=body,sha=signature(body))


def inspect(thread, archive, video, reader, *, support=None, budget=2, even_if_short=False):
    """reader is given the pixels, never the truth, source, time or proposed state."""
    p,cue,cfg=_settings(thread,support,budget,even_if_short)
    verify_clock(p,archive)
    if not callable(reader):
        raise ValueError('expected a reader')
    reviews=[]
    start=signature(thread.transcript())
    def observe(at):
        i=at['index']
        photo,rgb=he.decode(video,archive,[i])[i]
        out=None if rgb is None else reader(rgb)
        if rgb is not None and sha256(rgb.tobytes()).hexdigest()!=photo['rgb']:
            raise ValueError('modified visual evidence')
        record,vote=receipt(at,photo,out)
        reviews.append(record)
        return vote
    result=ic.follow(thread,cue,observe,budget=cfg['budget'],policy=cfg['rule'])
    if thread.reader.current is not p or start!=signature(thread.transcript()):
        raise ValueError('question changed during review')
    return _envelope(thread,cfg,result,reviews)


def validate(thread, archive, video, log, *, support=None, lookup=None):
    """Check policy, scope, source picture bytes and scores; optionally bind to a trusted log.

    A digest alone cannot authenticate a model call. lookup(photo_sha) must
    resolve to the original record when checking an untrusted export.
    """
    if (type(log) is not dict or set(log)!={'body','sha'} or type(log['body']) is not dict
            or signature(log['body'])!=log['sha'] or lookup is not None and not callable(lookup)):
        raise ValueError('receipt mismatch')
    try:
        body=log['body']
        cfg=body['config']
        p,cue,resolved=_settings(thread,support,cfg['requested'],cfg['even_if_short'])
        if dumps(cfg)!=dumps(resolved) or body['transcript']!=signature(thread.transcript()):
            raise ValueError('different scope, policy or input')
        verify_clock(p,archive)
        items=body['receipts']
        if type(items) is not list or len(items)>cfg['budget']:
            raise ValueError('budget exceeded')
        pics=he.decode(video,archive,[x['at']['index'] for x in items])
        new=[]
        def check(at):
            i=at['index']
            if i not in pics or len(new)>=len(items):
                raise ValueError('missing picture')
            photo,_=pics[i]
            seen=items[len(new)]
            value=seen['observation']
            if lookup is not None and photo['rgb'] is not None:
                if dumps(value)!=dumps(lookup(photo['rgb'])):
                    raise ValueError('untrusted answer')
            record,vote=receipt(at,photo,value)
            new.append(record)
            return vote
        replay=ic.follow(thread,cue,check,budget=cfg['budget'],policy=cfg['rule'])
        if dumps(log)!=dumps(_envelope(thread,resolved,replay,new)):
            raise ValueError('replay differs')
    except (KeyError,TypeError,IndexError) as e:
        raise ValueError('incomplete receipt') from e
    return {i:rgb for i,(_,rgb) in pics.items()}


def describe(log):
    v=log['body']['result']['review']
    r=v['action']
    g=Goal(**v['goal'])
    rows=[f"原动作在文件内 {r['playback']:.3f} 秒，第 {r['media_frame']} 帧。"
          f"核查连续{'至少' if g.comparison=='ge' else '超过'} {g.seconds} 秒，另取了 {v['paid']} 处。"]
    for a in v['observations']:
        t=a['at']
        label=('未见明确环握','待核对','疑似握住手柄')[a['vote']+1]
        rows.append(f"文件内 {t['playback']:.3f} 秒，第 {t['media_frame']} 帧，{label}。")
    def span(state):
        return tuple(v[state]['upper'][k]/v['clock'] for k in ('anywhere','around_action'))
    old,now=span('start'),span('end')
    if log['body']['config']['already_excluded']:
        rows.append('按原预测边界，整段本来就不够长。')
    if v['interruption']=='review_grip':
        rows.append('发现需要核对的握把画面，暂缓原推荐。')
    else:
        rows.append('未取得新的握把证据，仍不能确认连续空手。')
    rows.append(f'假定原握持边界和新增握把判断都成立，全段最长空手上界从 {old[0]:.3f} 秒变为 {now[0]:.3f} 秒，'
                f'包含原动作的上界从 {old[1]:.3f} 秒变为 {now[1]:.3f} 秒。')
    return rows



class HandleReader:
    def __init__(self,loader):
        self.loader=loader
        self.decoder=None
        self.counts=[]

    def __call__(self,rgb):
        if self.decoder is None:
            self.decoder=self.loader()
        m=self.decoder
        rows,stats=hand_reader.read(m.model,m.processor,rgb[None],batch=1,
                                     only=tuple(k for k,_ in ASK),check=False)
        if stats['prompts']!=signature(ASK):
            raise ValueError('prompt mismatch')
        self.counts.append(stats)
        return dict(producer=m.producer,rows=rows[0],prompts=stats['prompts'])


def run(thread,media,archives,reader,*,budget=2,support=None,even_if_short=False):
    """Stop when the initial retrieval failed. Never jump to another recording."""
    p=thread.reader.current
    if p is None:
        raise ValueError('no search result to inspect')
    archive=Archive(Path(archives)/(p.clip.clip+'.sqlite'))
    video=Path(media)/p.clip.video
    log=inspect(thread,archive,video,reader,budget=budget,support=support,even_if_short=even_if_short)
    pictures=validate(thread,archive,video,log,support=support)
    return log,pictures


def save_local(dst,thread,log,pictures):
    """Use a new private directory. Store the receipt last, after exact crop checks."""
    from PIL import Image
    if (signature(log['body'])!=log['sha'] or
            log['body']['transcript']!=signature(thread.transcript())):
        raise ValueError('mismatched conversation or receipt')
    path=Path(dst)
    needed={s['at']['index']:s['photo']['rgb']for s in log['body']['receipts']}
    if set(needed)!=set(pictures):
        raise ValueError('missing or surplus photo')
    path.mkdir(parents=True,exist_ok=False)
    for i,img in pictures.items():
        if img is None and needed[i] is None:
            continue
        if img is None or sha256(img.tobytes()).hexdigest()!=needed[i]:
            raise ValueError('wrong image')
        f=path/('wrist_'+str(i)+'.png')
        Image.fromarray(img).save(f)
        with Image.open(f)as photo:
            if photo.mode!='RGB' or sha256(photo.tobytes()).hexdigest()!=needed[i]:
                raise ValueError('photo mismatch')
    obj=dict(conversation=thread.transcript(),supplement=log)
    (path/'review.json').write_bytes((dumps(obj)+'\n').encode())


def main(argv=None):
    """Run on a prepared library. Explicitly distinguish saved votes and a live GLM."""
    from library_cli import load
    from library_session import CollectionSession
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    parser.add_argument('search')
    parser.add_argument('duration')
    parser.add_argument('--clip',action='append')
    parser.add_argument('--media',required=True,type=Path)
    parser.add_argument('--archives',required=True,type=Path)
    parser.add_argument('--schedules',type=Path)
    parser.add_argument('--support',type=Path)
    parser.add_argument('--budget',type=int,default=2)
    parser.add_argument('--export',type=Path)
    parser.add_argument('--even-if-short',action='store_true')
    parser.add_argument('--json',action='store_true')
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--model',type=Path)
    modes.add_argument('--recorded',type=Path,help='private trusted RGB hash to observations mapping')
    args=parser.parse_args(argv)
    library=load(args.library,args.clip,schedules=args.schedules)
    thread=EvidenceThread(CollectionSession(library))
    q=thread.ask(args.search)
    if q['answer'].get('status')!='selected' or q['answer']['kind']!='search':
        raise ValueError('the search did not select a supported candidate')
    thread.ask(args.duration)
    support=json.loads(args.support.read_bytes()) if args.support else None
    if args.model is not None:
        from bank_query import local_reader
        reader=HandleReader(lambda:local_reader(args.model))
    else:
        bank=json.loads(args.recorded.read_bytes())
        def reader(rgb):
            key=sha256(rgb.tobytes()).hexdigest()
            if key not in bank:
                raise ValueError('chosen picture has no recorded model vote')
            return bank[key]
    log,pics=run(thread,args.media,args.archives,reader,budget=args.budget,
                 support=support,even_if_short=args.even_if_short)
    if args.export:
        save_local(args.export,thread,log,pics)
    kind='local_reader' if args.model else 'recorded'
    if args.json:
        print(dumps(dict(mode=kind,conversation=thread.transcript(),supplement=log,
                         model_cost=reader.counts if args.model else [])))
    else:
        print('文件',thread.reader.current.clip.video,'·',
              '现场读取腕图' if args.model else '重放历史腕图判读')
        print('\n'.join(describe(log)))


if __name__=='__main__':
    main()
