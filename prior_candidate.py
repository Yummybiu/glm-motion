"""Read-only follow-up on an earlier *candidate*, separate from a confirmed rest.

Start with an independently reproducible phone observation. A previous candidate
can contain an unresolved gap or a sign removed by smoothing. Keep both. Never
replace a failed request for a definite or nearest interval with this weaker task.
"""
from __future__ import annotations

from dataclasses import asdict

import earlier_instant as instant
import witness_gap as gap
from claim_reader import key
from request_journal import signature, dumps


QUESTION='找同一录像这次间歇之前手持手机的一段候选，标出没看清和可能重新握住的时刻。'


def bracket(reel,tick,end):
    """Both exterior boundaries need actual positive observations in scope.

    The saved index may have smoothed signs offline. It cannot certify continuous
    action or the absence of a match between two samples.
    """
    from motion_events import Reel
    if (not isinstance(reel,Reel) or type(tick) is not int or type(end) is not int
            or not 0<=tick<end<len(reel.rows)
            or any(reel.tick(i)-reel.tick(i-1)!=reel.clock for i in range(1,end+1))):
        raise ValueError('invalid prefix or nonuniform one-second clock')
    signs=[x.held for x in reel.rows[:end+1]]
    state=reel.path[:end+1] if reel.path else tuple(v>0 for v in signs)
    if state[tick] or signs[tick]>0:return None,'conflicting_action'
    a=next((i for i in range(tick-1,-1,-1) if state[i]),None)
    d=next((i for i in range(tick+1,end+1) if state[i]),None)
    if a is None or d is None:return None,'open_end'
    if signs[a]!=1 or signs[d]!=1:return None,'unobserved_edge'
    free=[i for i in range(a+1,d) if signs[i]==-1]
    if not free or tick<free[0] or tick>free[-1]:return None,'outside_free_samples'
    b,c=free[0],free[-1]
    def where(ids):return [dict(index=i,location=reel.location(i)) for i in ids]
    def seconds(i,j):return (reel.tick(j)-reel.tick(i))/reel.clock
    missing=[i for i in range(a+1,d) if not signs[i]]
    weak=[i for i in range(a+1,d) if signs[i]>0]
    return dict(boundaries=where([a,b,c,d]),unread=where(missing),possible_grip=where(weak),
                if_one_unbroken_event=dict(min_seconds=seconds(b,c),max_seconds=seconds(a,d)),
                path='offline' if reel.path else 'raw'),'candidate'


def _valid(thread,video,binding,question,phone,revision,locator,pose_version,reader,reader_version,budget):
    if type(question) is not str or question!=QUESTION:
        raise ValueError('a request for a provisional interval is required')
    if not all(callable(a) for a in (phone,locator,reader)):
        raise ValueError('supply readers and a historical wrist locator')
    if type(budget) is not int or not 0<=budget<=2:raise ValueError('choose zero to two gap checks')
    for s in (revision,pose_version,reader_version):gap._revision(s)
    return instant.plan(thread,video,binding,instant.QUESTION)


def inspect(thread,video,binding,question,phone,revision,locator,pose_version,reader,
            reader_version,*,budget=2):
    """The planner never gets new image pixels. A trusted locator returns a prior only.

    phone(rgb,claim,mode) and reader(rgb) return versioned records. locator(i)
    returns a Forecast or None. Suppressed positive signs are unresolved even
    when both missing views look clear.
    """
    args=(thread,video,binding,question,phone,revision,locator,pose_version,reader,reader_version,budget)
    plan,p,reel,n=_valid(*args)
    stamp=signature(thread.transcript())
    limit=2 if plan.rival is not None else 1
    proof,phones=instant.inspect(thread,video,binding,instant.QUESTION,phone,revision,budget=limit)
    item=proof['body']
    end=item['earlier_than']['index']
    hit=item['hit']
    interval=None
    status='no_instant'
    visits=[]
    images={}
    unresolved=[]
    conflict=None
    if hit:
        tick=hit['index']
        interval,status=bracket(reel,tick,end)
    if interval:
        ids=[t['index'] for t in interval['unread']]
        unresolved=list(ids)
        for i in sorted(ids,key=lambda x:(abs(x-tick),x)):
            if len(visits)>=budget:break
            pred=locator(i)
            if pred is None:continue
            if not isinstance(pred,gap.Forecast):raise ValueError('missing forecast record')
            loc=reel.location(i)
            pred.require(binding.fingerprint,pose_version,i,loc['media_frame'])
            photo,_,bgr=video.read(i,whole=True)
            if (photo['index']!=i or photo['pts']!=loc['pts'] or photo['frame']!=loc['media_frame']
                    or photo['source']!=binding.video or photo['archive']!=binding.archive):
                raise ValueError('wrong recording, frame or track')
            view,rgb=gap.crop(bgr,pred)
            raw=None
            vote=0
            if rgb is not None:
                images[i]=rgb
                raw=reader(rgb)
                vote=gap.require(reader_version,view['rgb'],raw,view['sides'])
            step=dict(index=i,location=loc,forecast=asdict(pred),base=photo,picture=view,
                      result=raw,vote=vote)
            visits.append(step)
            if vote==1:
                conflict=i
                break
            if vote<0:unresolved.remove(i)
        if conflict is not None:
            status='possible_interruption'
            unresolved.remove(conflict)
            interval['if_one_unbroken_event']=None
        elif unresolved or interval['possible_grip']:
            status='needs_review'
        else:status='sampled_candidate'
    video._check()
    if any(v['photo']['rgb']!=key(phones[v['index']]) for v in item['visits']):
        raise ValueError('altered action image')
    if any(v['picture']['rgb']!=key(images[v['index']]) for v in visits if v['result'] is not None):
        raise ValueError('altered review image')
    if (thread.reader.current is not p or signature(thread.transcript())!=stamp
            or _valid(*args)!=(plan,p,reel,n)):
        raise ValueError('conversation or recording changed')
    record=dict(schema='prior-candidate-v1',question=question,context=stamp,binding=binding.fingerprint,
                event=interval,instant=proof,still_unknown=unresolved,interruption=conflict,
                review=visits,pose_revision=pose_version,gap_revision=reader_version,
                budget=budget,addresses=len(visits)+item['images'],images=len(images)+item['images'],
                rows=len(images)*len(gap.QUESTIONS)+item['rows'],status=status,
                nearest_confirmed=False,interval_confirmed=False,continuity_confirmed=False)
    return dict(body=record,checksum=signature(record)),dict(phone=phones,gap=images)


def verify(thread,video,binding,question,lookup,revision,locator,pose_version,lookup_gap,
           reader_version,receipt,*,budget=2):
    """Independently seek the media and get both the forecast and votes from trusted stores."""
    if type(receipt) is not dict or not callable(lookup) or not callable(lookup_gap):
        raise ValueError('need a complete receipt and both lookups')
    def vote(img,claim,kind):
        return lookup(key(img),claim,kind)
    def revisit(img):
        return lookup_gap(key(img))
    try:
        actual,photos=inspect(thread,video,binding,question,vote,revision,locator,
                              pose_version,revisit,reader_version,budget=budget)
    except KeyError as e:
        raise ValueError('missing independent record') from e
    if dumps(actual)!=dumps(receipt):raise ValueError('mismatched candidate, context or evidence')
    return photos


def describe(verified):
    """Use only with a freshly inspected or independently verified result."""
    b=verified['body']
    if (verified.get('checksum')!=signature(b) or b['schema']!='prior-candidate-v1'
            or any(b[k] is not False for k in ('continuity_confirmed','interval_confirmed','nearest_confirmed'))):
        raise ValueError('unsupported result')
    h=b['instant']['body']['hit']
    if not h:return ['检查的画面未能确认手持手机。更早的录像仍可能有匹配。']
    def clock(loc):
        m,s=divmod(loc['playback'],60)
        return f'{int(m):02d}:{s:04.1f}'
    loc=h['location']
    ans=[f'在 {h["video"]} 的 {clock(loc)} 看到手持手机，文件帧号 {loc["media_frame"]}。']
    rec=b['event']
    if rec:
        a,_,_,d=rec['boundaries']
        ans.append('建议复看 '+clock(a['location'])+' 至 '+clock(d['location'])+'。')
        def times(z):
            return '、'.join(clock(i['location']) for i in z)
        uncertain=[u for u in rec['unread'] if u['index'] in b['still_unknown']]
        if uncertain:ans.append('未看清握持情况的时刻有 '+times(uncertain)+'。')
        if rec['possible_grip']:
            ans.append('原始腕图提示可能重新握住器械的时刻有 '+times(rec['possible_grip'])+'。')
        if b['interruption'] is not None:
            t=next(i for i in b['review'] if i['index']==b['interruption'])
            ans.append(clock(t['location'])+' 补图提示可能中断，请先核对。')
    ans.append('未确认这是连续的一次休息，也未确认这是最近一次。')
    return ans
