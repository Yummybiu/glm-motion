"""Question-conditioned comparison of two wrist-context views.

A picture shows one instant. If two hand tiles are present they are from
the same timestamp. The other picture supplies context, never the label.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


REQUESTS = {
    'hold': '至少一只手明确抓着训练哑铃或哑铃的杆。只有触碰配重片、推滚或扶椅子不算。',
    'visible': '能看见哑铃或哑铃的杆。没有被手拿住也算。',
    'contact': '手正在接触哑铃的任意部分。仅摸配重片或推滚也算。',
    'handle': '能看清手指环握哑铃中间的握把。只摸到了配重片不算。',
    'phone': '能清楚看见至少一只手正在拿着手机。手机只在身旁不算。',
    'whole': '至少一只手已经把带有配重片的整只训练哑铃提起来了。端片仍在支撑面上不算。'
}
DUAL = ('hold','visible')
BINARY = ('A=是。B=否。','A=否。B=是。')
INTRO = '每张照片各代表一个时刻，照片内若有两个小图，它们是同一时刻的两只手。'


def prompts(two=False):
    if type(two) is not bool:
        raise ValueError('unsupported image count')
    for role in DUAL if two else REQUESTS:
        for i in (0,1) if two else (0,):
            where = ('有两张照片。只判断第'+('一','二')[i]+'张。另一张仅供参照，不能沿用其结论。'
                     if two else '只判断这张照片。')
            for j,opt in enumerate(BINARY):
                text = INTRO+where+'以下说法成立吗？'+REQUESTS[role]+opt+'看不清选否。只输出一个字母。'
                yield role+str(i)+str(j),text


@dataclass(frozen=True)
class Decision:
    first: float
    second: float

    def __post_init__(self):
        if not all(type(v) in (float,int) and isfinite(v) and abs(v)<=1.e6
                   for v in (self.first,self.second)):
            raise ValueError('expected two finite order-corrected margins')

    @property
    def support(self):
        return (self.first+self.second)*.5

    @property
    def stable(self):
        return 1 if min(self.first,self.second)>0 else -1 if max(self.first,self.second)<0 else 0


def unpack(rows,two=False):
    """Align the two letter orders for each target, keeping invalid reads missing."""
    keys = [k for k,_ in prompts(two)]
    if not isinstance(rows,(list,tuple)) or len(rows)!=len(keys):
        raise ValueError('wrong question count')
    answer = {}
    for i in range(0,len(keys),2):
        a,b = rows[i:i+2]
        for x in (a,b):
            if (not isinstance(x,(list,tuple)) or len(x)!=3 or
                    not all(type(v) in (int,float) and isfinite(v) and abs(v)<=1.e6 for v in x)
                    or int(x[2])!=x[2] or x[2]<0):
                raise ValueError('expected A and B scores and full vocabulary winner')
        valid = all(x[2] in (32,33) for x in (a,b))
        answer[keys[i][:-1]] = Decision(a[0]-a[1],b[1]-b[0]) if valid else None
    return answer


def align(forward,backward,role):
    """Return agreement per physical image across both display orders."""
    if type(role) is not str or role not in DUAL:
        raise ValueError('unsupported relation')
    a = unpack(forward,two=True)
    b = unpack(backward,two=True)
    return tuple((a[role+str(i)],b[role+str(1-i)]) for i in (0,1))


def summarize(pair):
    if not isinstance(pair,(tuple,list)) or len(pair)!=2:
        raise ValueError('need two physical orders')
    if not all(v is None or isinstance(v,Decision) for v in pair):
        raise ValueError('bad comparison')
    a,b = pair
    if a is None or b is None:
        return None
    return dict(mean=(a.support+b.support)/2,agreements=(a.support>0)==(b.support>0),
                both=1 if min(a.support,b.support)>0 else -1 if max(a.support,b.support)<0 else 0,
                all=a.stable if a.stable==b.stable else 0)
