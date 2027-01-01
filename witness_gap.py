"""Evidence on a missing hand observation, kept separate from interval labels.

An old pose forecast may locate an extra crop. A forecast alone has no vote.
A model reading on a predicted crop is a cue to review the video, not proof
that two wrists were really visible.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from claim_reader import key
from episode_video import wrist_views
from hand_evidence import picture
from request_journal import signature, dumps
from wrist_pair import INTRO, BINARY, REQUESTS


CHECKS = (
    ('hold', REQUESTS['hold']),
    ('empty', '能清楚看见两只手都没有抓着训练哑铃或哑铃杆。拿手机或碰头也要看清另一只手。任一只手的握持情况无法确认，就不能说成立。'),
    ('clear', '只凭本图就能判定是否有手抓住哑铃或杆。只要看到一手抓住就能判定，若要排除持有则需要看清两手。被裁掉、遮挡或看不清时不得猜测。'),
)
QUESTIONS = tuple(
    (k+'0'+str(j), INTRO+'只判断这张照片。以下说法成立吗？'+q+opt+'看不清选否。只输出一个字母。')
    for k,q in CHECKS for j,opt in enumerate(BINARY)
)


def _revision(u):
    if type(u) is not str or not u.strip() or len(u)>512:
        raise ValueError('missing or oversized revision')
    return u


def _digest(u):
    if type(u) is not str or len(u)!=64 or any(c not in '0123456789abcdef' for c in u):
        raise ValueError('invalid fingerprint')
    return u


@dataclass(frozen=True)
class Forecast:
    """Immutable COCO-17 centers in full-frame pixel coordinates.

    Frames are media display ordinals, not grid indices or dataset offsets.
    The immutable locator revision must cover history, algorithm and parameters.
    """
    binding: str
    revision: str
    index: int
    frame: int
    past: int
    points: tuple[tuple[float,float], ...]

    def __post_init__(self):
        _digest(self.binding)
        _revision(self.revision)
        if (any(type(i) is not int or i<0 for i in (self.index,self.frame,self.past))
                or self.past>=self.frame or type(self.points) is not tuple
                or len(self.points)!=17 or not all(type(p) is tuple and len(p)==2 and
                all(type(c) in (float,int) and isfinite(c) and abs(c)<1e7 for c in p)
                for p in self.points)):
            raise ValueError('bad pose or look-ahead')

    def require(self,binding,revision,index,frame):
        if (self.binding,self.revision,self.index,self.frame)!=(binding,revision,index,frame):
            raise ValueError('forecast belongs to a different source, time or revision')


def crop(bgr,forecast):
    if not isinstance(forecast,Forecast):
        raise ValueError('expected a pose prediction')
    centers=np.column_stack((forecast.points,np.ones(17)))
    hands={str(i):v[0] for i,v in wrist_views(bgr,centers).items()}
    item,rgb=picture(bgr,hands)
    return dict(item,sides=sorted(hands)),rgb


def _mean(pair):
    scores=[]
    for j,row in enumerate(pair):
        if (type(row) is not list or len(row)!=3 or
                not all(type(v) in (int,float) and isfinite(v) and abs(v)<=1e6 for v in row)):
            raise ValueError('invalid two-option readout')
        a,b,t=row
        if t!=int(t) or t<0 or (t==32 and a<b) or (t==33 and b<a):
            raise ValueError('invalid winning token')
        scores.append((b-a if j else a-b) if t in (32,33) else None)
    if None in scores:return None
    return sum(scores)/2


def receipt(revision,pixels,rows):
    _revision(revision)
    _digest(pixels)
    if type(rows) is not list or len(rows)!=len(QUESTIONS):
        raise ValueError('need three questions in both letter orders')
    h,e,c=(_mean(rows[j:j+2]) for j in (0,2,4))
    signed=0 if h is None or e is None else int(h>0)-int(e>0)
    vote=signed if c is not None and c>0 else 0
    body=dict(schema='wrist-gap-v1',reader=revision,pixels=pixels,prompts=signature(QUESTIONS),
              rows=[r.copy() for r in rows],hold=h,empty=e,clear=c,exclusive=signed,vote=vote)
    return dict(body,checksum=signature(body))


def require(revision,pixels,record,sides):
    if type(record) is not dict or type(sides) is not list or sides not in (['0'],['1'],['0','1']):
        raise ValueError('missing result or hand layout')
    wanted=receipt(revision,pixels,record.get('rows'))
    if dumps(wanted)!=dumps(record):
        raise ValueError('mismatched answer, prompt, picture or model')
    return 0 if len(sides)<2 and wanted['vote']<0 else wanted['vote']


class Reader:
    """Run on a single paid image with a frozen local GLM."""
    def __init__(self,model,processor,revision,*,check=False):
        if type(check) is not bool:raise ValueError('expected a check flag')
        self.model=model
        self.processor=processor
        self.revision=_revision(revision)
        self.check=check
        self.cost=[]

    def __call__(self,rgb):
        from relation_choice import ask
        pixels=key(rgb)
        rows,cost=ask(self.model,self.processor,rgb,QUESTIONS,check=self.check)
        if pixels!=key(rgb):raise ValueError('pixels changed')
        result=receipt(self.revision,pixels,rows)
        self.cost.append(dict(cost,checksum=result['checksum']))
        return result
