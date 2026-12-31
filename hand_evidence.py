"""A local verification view for the nominated instant, with object controls.

The cropper never receives the question or an answer. One contact or
possession at a particular instant cannot establish a continuous interval.
"""
from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from episode_video import Archive, SIZE, digest
from request_journal import signature

SIDE = 280
CHOICES = {
    'phone': '手里正拿着手机',
    'head': '用手触碰头脸、头发或耳侧设备',
    'grip': '手握着哑铃中间的握把',
    'other': '手里是其他东西或手在整理衣服',
    'unclear': '没有上述关系或看不清',
}
ASK = {
    'phone': '能否清楚看到至少一只手正在拿着手机？手表、耳机、手靠近脸或手机只在旁边都不算。',
    'head': '能否清楚看到手触碰自己的头发、脸、额头或耳部？拨弄耳侧设备也算。仅仅靠近或拿着手机不算。',
    'grip': '能否看清至少一只手的手指环握训练哑铃中间的握把？只碰到了配重片或靠近哑铃都不算。',
    'visible': '图中能否看见手机？有人拿着或放在一旁都算。',
    'ear': '能否看清手指接触耳朵或调整耳侧的设备？',
}
INTRO = '观察图中这个人的双手。若有两个小图，它们来自同一时刻。'


def prompts():
    labels = tuple(CHOICES)
    for i in range(len(labels)):
        order = labels[i:]+labels[:i]
        parts = ['ABCDE'[j]+'='+CHOICES[k] for j,k in enumerate(order)]
        yield 'rank'+str(i),INTRO+'选择最明确的一项。'+'。'.join(parts)+'。只输出一个选项字母。'
    for k,q in ASK.items():
        for j,s in enumerate(('A=是。B=否。','A=否。B=是。')):
            yield k+str(j),INTRO+q+s+'只输出一个选项字母。'


def _box(x, y, side, w, h):
    n = min(w,h,side)
    left = min(w-n,max(0,round(x-n/2)))
    top = min(h-n,max(0,round(y-n/2)))
    return (left,top,left+n,top+n)


def layout(hands, width, height):
    if (type(width) is not int or type(height) is not int or min(width,height)<32
            or type(hands) is not dict or set(hands)-{'0','1'}):
        raise ValueError('invalid wrist layout')
    if not hands:
        return 'missing',()
    boxes = []
    for row in hands.values():
        b = row.get('box') if type(row) is dict else None
        if not isinstance(b,(tuple,list)) or len(b)!=4 or not all(type(v) is int for v in b):
            raise ValueError('invalid box')
        a,t,c,d = b
        if not(0<=a<c<=width and 0<=t<d<=height and c-a==d-t):
            raise ValueError('invalid square crop')
        boxes.append(tuple(b))
    left,top = min(b[0] for b in boxes),min(b[1] for b in boxes)
    right,end = max(b[2] for b in boxes),max(b[3] for b in boxes)
    need = max(right-left,end-top)
    n = max(SIDE,math.ceil(need*11/10))
    if (n<=420 and n<=min(width,height)) or len(boxes)==1:
        return ('single' if len(boxes)==1 else 'together',
                (_box((left+right)/2,(top+end)/2,n,width,height),))
    boxes.sort(key=lambda b:(b[0]+b[2],b[1]+b[3],b))
    return 'apart',tuple(_box((a+c)/2,(t+d)/2,math.ceil(5*(c-a)/4),width,height)
                         for a,t,c,d in boxes)


def _tile(bgr, box, side):
    import cv2
    a,t,c,d = box
    op = cv2.INTER_AREA if c-a>=side else cv2.INTER_LINEAR
    return cv2.resize(bgr[t:d,a:c,::-1],(side,side),interpolation=op)


def picture(bgr, hands):
    if (not isinstance(bgr,np.ndarray) or bgr.ndim!=3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8):
        raise ValueError('expected a uint8 BGR frame')
    height,width = bgr.shape[:2]
    kind,boxes = layout(hands,width,height)
    rgb = None
    if kind=='apart':
        rgb = np.full((SIDE,SIDE,3),127,np.uint8)
        m = SIDE//2
        for j,box in enumerate(boxes):
            rgb[m//2:m//2+m,j*m:(j+1)*m] = _tile(bgr,box,m)
    elif boxes:
        rgb = _tile(bgr,boxes[0],SIDE)
    return dict(kind=kind,boxes=[list(q) for q in boxes],
                rgb=sha256(rgb.tobytes()).hexdigest() if rgb is not None else None),rgb


def verify_frame(bgr, archive, index, frame, pts):
    if not isinstance(archive,Archive) or type(index) is not int or not 0<=index<len(archive.rows):
        raise ValueError('expected archive and sample index')
    row = archive.rows[index]
    if (type(frame) is not int or type(pts) is not int or
            (row['frame'],row['pts'])!=(frame,pts) or
            not isinstance(bgr,np.ndarray) or bgr.dtype!=np.uint8 or
            bgr.shape!=(archive.info['height'],archive.info['width'],3)):
        raise ValueError('frame or clock mismatch')
    for hand in row['hands'].values():
        if _tile(bgr,hand['box'],SIZE).tobytes()!=next(archive.pixels([hand['rgb']])):
            raise ValueError('existing wrist image changed')
    desc,rgb = picture(bgr,row['hands'])
    desc.update(archive=archive.version,index=index,frame=frame,pts=pts,
                clock=archive.clock,source=archive.info['source'])
    return desc,rgb


def decode(video, archive, indices):
    """Select by display index, verify media, clock and archived wrist bytes."""
    from fractions import Fraction
    import av
    src = Path(video).resolve(strict=True)
    if not isinstance(archive,Archive) or digest(src)!=archive.info['source']:
        raise ValueError('recording mismatch')
    targets = tuple(indices)
    if (any(type(i) is not int or i<0 or i>=len(archive.rows) for i in targets)
            or len(set(targets))!=len(targets)):
        raise ValueError('bad or repeated selection')
    pending = {archive.rows[i]['frame']:i for i in targets}
    answer = {}
    if not pending:
        return answer
    base = Fraction(archive.info['pose'].get('pts_step',1),archive.clock)
    with av.open(str(src)) as c:
        if len(c.streams.video)!=1 or c.streams.video[0].time_base!=base:
            raise ValueError('different clock')
        v = c.streams.video[0]
        v.thread_count = 1
        v.thread_type = 'SLICE'
        last = None
        for frame,pic in enumerate(c.decode(v)):
            if (pic.time_base!=base or pic.pts is None or last is not None and pic.pts<=last):
                raise ValueError('unstable presentation timestamps')
            last = pic.pts
            if frame in pending:
                i = pending.pop(frame)
                answer[i] = verify_frame(pic.to_ndarray(format='bgr24'),archive,i,frame,pic.pts)
            if not pending:
                break
    if pending or digest(src)!=archive.info['source']:
        raise ValueError('incomplete or changed recording')
    return answer


def _valid(row):
    if len(row)!=6 or not all(type(v) in (float,int) and math.isfinite(v) for v in row):
        raise ValueError('invalid option scores')
    t = row[-1]
    if (t!=int(t) or t<0 or 32<=t<=36 and row[int(t)-32]!=max(row[:5])):
        raise ValueError('invalid option winner')
    return int(t)


def align(rows):
    """Return scores relative to no clear match and two signed margins per claim."""
    if len(rows)!=len(CHOICES)+2*len(ASK):
        raise ValueError('incomplete hand verification')
    tokens = list(map(_valid,rows))
    rank = None
    keys = tuple(CHOICES)
    if all(32<=v<=36 for v in tokens[:5]):
        rank = dict.fromkeys(keys[:-1],0.)
        for k,r in enumerate(rows[:5]):
            order = keys[k:]+keys[:k]
            for label in rank:
                rank[label] += (r[order.index(label)]-r[order.index('unclear')])/5
        if not all(math.isfinite(z) for z in rank.values()):
            raise ValueError('overflow')
    checks = {}
    for j,key in enumerate(ASK):
        a,b = 5+2*j,6+2*j
        checks[key] = None
        if all(tokens[i] in (32,33) for i in (a,b)):
            pair = [rows[a][0]-rows[a][1],rows[b][1]-rows[b][0]]
            if not all(math.isfinite(x) for x in pair):
                raise ValueError('overflow')
            checks[key] = pair
    return dict(rank=rank,questions=checks,order=signature(list(prompts())))


def decision(info, target, *, gate='mean'):
    if target not in ('head','phone') or gate not in ('mean','both','rank'):
        raise ValueError('expected one supported relation and policy')
    if info is None:
        return dict(eligible=False,reason='missing_crop')
    if info['order']!=signature(list(prompts())):
        raise ValueError('different or reordered questions')
    questions = info['questions']
    g = questions['grip']
    pair = questions[target]
    if g is None or gate!='rank' and pair is None or gate=='rank' and info['rank'] is None:
        return dict(eligible=False,reason='invalid_verdict')
    if min(g)>0:
        return dict(eligible=False,reason='possible_grip')
    if gate=='rank':
        values = info['rank']
        ok = values[target]>max(0.,*(v for k,v in values.items() if k!=target))
    elif gate=='both':
        ok = min(pair)>0
    else:
        ok = pair[0]*.5+pair[1]*.5>0
    return dict(eligible=bool(ok),reason='supported' if ok else 'unconfirmed')
