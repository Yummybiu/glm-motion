"""Build a question-independent schedule from past pose observations.

For a 30 fps recording with a one-second wrist clock the samples are at
.1, .3, .5, .7, .9, ... seconds. No frame on the wrist clock may be used.
A motion model can supply its own hypotheses through a batched callback.
The wrist windows are already known: this is offline search.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import math
import numpy as np

from episode_video import digest
from look_session import Timeline
from motion_events import Reel, _digest
from motion_index import _write
from request_journal import signature, dumps


@dataclass(frozen=True)
class History:
    index: int
    times: np.ndarray    # seconds from last observation, oldest first
    poses: np.ndarray    # at most 16 observations x 17 joints x (x, y, score)
    ahead: float         # seconds from last observation to desired frame


def _positive_clock(values):
    return (len(values)>0 and all(type(i) is int for i in values)
            and all(a<b for a,b in zip(values,values[1:])))


def past_grid(times, targets, clock):
    """Integer timestamps. Use the latest frame not later than each past tick.

    The timestamps in targets must be members of times. No requests after
    the final target, repeated frames, or samples older than an extra 100 ms.
    """
    if (type(clock) is not int or clock<=0 or not _positive_clock(times)
            or not _positive_clock(targets) or not set(targets).issubset(times)):
        raise ValueError('invalid timestamps')
    from bisect import bisect_right
    excluded = set(targets)
    result = set()
    for t in targets:
        for delta in (1,3,5,7,9):
            goal = 10*t-clock*delta
            j = bisect_right(times,goal//10)-1
            if j<0 or times[j] in excluded or goal-10*times[j]>clock:
                continue
            result.add(j)
    return tuple(sorted(result))


def _fixed(data):
    v = np.array(data,dtype=np.float64,copy=True)
    v.setflags(write=False)
    return v


def histories(reel, pts, poses):
    """Input PTS uses the original media units, without the absolute file offset."""
    if not isinstance(reel,Reel):
        raise ValueError('expected a reel')
    ticks = [r.pts for r in reel.rows]
    if (len(pts) != len(poses) or (len(pts) and
            (not _positive_clock(pts) or pts[0]<reel.origin or pts[-1]>=ticks[-1]
             or set(ticks).intersection(pts)))):
        raise ValueError('invalid history, or one of the target frames was supplied')
    valid=[]
    for i,pose in enumerate(poses):
        if pose is None:
            continue
        p = _fixed(pose)
        if p.shape!=(17,3) or not np.isfinite(p).all():
            raise ValueError('expected COCO17 observations')
        valid.append((pts[i],p))
    j=0
    for i,t in enumerate(ticks):
        while j<len(valid) and (t-valid[j][0])*reel.step*10>=reel.clock:
            j+=1
        # Tracking gaps cannot be bridged by stale or scattered samples.
        if not j or (t-valid[j-1][0])*reel.step*4>reel.clock:
            yield None
            continue
        start=j-1
        while (start>max(0,j-16) and
               (valid[start][0]-valid[start-1][0])*reel.step*2<=reel.clock):
            start-=1
        end=valid[j-1][0]
        times=_fixed([(v-end)*reel.step/reel.clock for v,_ in valid[start:j]])
        observations=_fixed([z for _,z in valid[start:j]])
        yield History(i,times,observations,(t-end)*reel.step/reel.clock)


def _extend(face,body):
    moved=face[:5]+(body[:2]-face[5:7]).mean(0)[None]
    return np.concatenate([moved,body],axis=0)


def baseline(record):
    """Hold the last pose or extrapolate limbs. Let the face follow the shoulders."""
    current=record.poses[-1,:,:2]
    if len(record.poses)==1:
        return current,current
    # Compute in a common integer grid for regularly sampled 30 Hz recordings.
    d=record.ahead
    dt=-record.times[-2]
    prior=record.poses[-2,5:,:2]
    if abs(dt-.2)<1e-12 and abs(d-.1)<1e-12:
        proposal=current[5:]+(current[5:]-prior)/6*3
    else:
        proposal=current[5:]+(current[5:]-prior)*(d/dt)
    return current,_extend(current,proposal)


def build(reel,pts,poses,source,*,method='both',predict=None,version=None):
    """A trusted callback consumes a tuple of complete histories, with no labels.

    It must return [number of histories, number of experts, 12, 2] for COCO
    shoulders through ankles, or a full 17-joint prediction. All coordinates
    are in the same 640x360 reference frame. Supply an implementation and
    weight revision digest. The callback must not share samples across rows.
    """
    if (not _digest(source) or method not in ('hold','linear','both','custom')
            or (method=='custom' and (not callable(predict) or not _digest(version)))
            or (method!='custom' and (predict is not None or version is not None))):
        raise ValueError('invalid forecast configuration')
    data=tuple(histories(reel,pts,poses))
    last=np.zeros((len(data),17,2))
    velocity=last.copy()
    missing,ready=[],[]
    for i,v in enumerate(data):
        if v is None:
            missing.append(i)
        else:
            last[i],velocity[i]=baseline(v)
            if len(v.poses)>1:
                ready.append(v)
    if method=='custom' and ready:
        predicted=np.asarray(predict(tuple(ready)))
        if (predicted.ndim!=4 or predicted.shape[0]!=len(ready)
                or not 1<=predicted.shape[1]<=32 or predicted.shape[2:] not in ((17,2),(12,2))
                or predicted.dtype.kind not in 'iuf' or not np.isfinite(predicted).all()):
            raise ValueError('invalid custom forecast')
        forecasts=[last.copy() for _ in range(predicted.shape[1])]
        for v,rows in zip(ready,predicted,strict=True):
            for dest,part in zip(forecasts,rows,strict=True):
                dest[v.index]=_extend(last[v.index],part) if len(part)==12 else part
    else:
        forecasts=[last,velocity] if method=='both' else [velocity if method=='linear' else last]
    labels=[None if p is None else np.asarray(p,dtype=float).tolist() for p in poses]
    producer=signature(['motion-history-v1',digest(__file__),source,method,version,list(pts),labels])
    order=sorted(range(len(data)),key=lambda i:signature(
        ['interval-prior',reel.clip,reel.rows[i].frame]))
    return Timeline.from_poses(reel,last,velocity,forecasts,producer,
                       missing=missing,tie=tuple(map(int,np.argsort(order))))


def _decode(path,reel):
    import av
    with av.open(str(path)) as video:
        if len(video.streams.video)!=1:
            raise ValueError('need one video stream')
        stream=video.streams.video[0]
        stream.thread_count=1
        stream.thread_type='SLICE'
        if stream.time_base!=Fraction(reel.step,reel.clock):
            raise ValueError('mismatched media time base')
        for i,frame in enumerate(video.decode(stream)):
            if (frame.pts is None or frame.time_base!=stream.time_base
                    or min(frame.height,frame.width)<32 or
                    (frame.width,frame.height)!=(stream.width,stream.height)):
                raise ValueError('missing timestamp or changed format')
            yield i,frame
            if i==reel.rows[-1].frame-reel.first:
                break


def extract(video,reel,estimator,*,click=(.5,.5)):
    """Two bounded sequential decodes. Run person and joint detection only off-grid."""
    import cv2
    from vision import pick
    if (not isinstance(reel,Reel) or digest(video)!=reel.source or len(click)!=2
           or not all(type(u) in (float,int) and math.isfinite(u) and 0<=u<=1 for u in click)):
        raise ValueError('expected matching media and a normalized target')
    times=[x.pts for _,x in _decode(video,reel)]
    if (not times or times[0]!=reel.origin or len(times)!=reel.rows[-1].frame-reel.first+1
            or any(times[m.frame-reel.first]!=m.pts for m in reel.rows)):
        raise ValueError('frame identities disagree')
    sites=past_grid([t*reel.step for t in times],[v.pts*reel.step for v in reel.rows],reel.clock)
    chosen=set(sites)
    result=[]
    prev=None
    for i,f in _decode(video,reel):
        if times[i]!=f.pts:
            raise ValueError('media changed between passes')
        if i not in chosen:
            continue
        # Keep the raster aspect during estimation, map poses into the common grid afterwards.
        w,h=f.width,f.height
        scale=min(640/w,360/h,1.)
        width,height=max(1,round(w*scale)),max(1,round(h*scale))
        thumb=cv2.resize(f.to_ndarray(format='bgr24'),(width,height),interpolation=cv2.INTER_AREA)
        boxes=np.asarray(estimator.det(thumb)).reshape(-1,4).clip([0,0,0,0],[width,height,width,height])
        boxes=boxes[(boxes[:,2:]-boxes[:,:2]).min(axis=1)>8]
        box=pick(boxes,np.asarray(click)*[width,height],prev)
        if box is None:
            result.append(None)
            continue
        prev=box
        xy,confidence=estimator.pose(thumb,bboxes=[box.tolist()])
        result.append((np.c_[xy[0],confidence[0]]*[640/width,360/height,1.]).tolist())
    if len(result)!=len(sites) or digest(video)!=reel.source:
        raise ValueError('recording changed')
    source=signature(['off-grid-pose-v1',reel.source,estimator.info,list(click),list(sites)])
    return dict(schema='motion-history-v1',source=source,reel=reel.record()['checksum'],
                pts=[times[i] for i in sites],poses=result,frames=[i+reel.first for i in sites])


def write(history,output):
    data=dict(history=history,checksum=signature(history))
    _write(output,lambda stream:stream.write(dumps(data).encode('utf-8')))


def read(reel,path):
    record=json.loads(Path(path).read_bytes())
    h=record['history']
    if (set(record)!={'history','checksum'} or signature(h)!=record['checksum']
            or h['schema']!='motion-history-v1' or h['reel']!=reel.record()['checksum']
            or not _digest(h['source']) or len(h['pts'])!=len(h['frames']) or
            (h['frames'] and (not _positive_clock(h['frames']) or h['frames'][0]<reel.first
                  or h['frames'][-1]>=reel.rows[-1].frame
                  or set(h['frames']).intersection(v.frame for v in reel.rows)))):
        raise ValueError('invalid history document')
    list(histories(reel,h['pts'],h['poses']))
    return h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reel',type=Path)
    parser.add_argument('history',type=Path)
    parser.add_argument('schedule',type=Path)
    parser.add_argument('--method',choices=('hold','linear','both'),default='both')
    parser.add_argument('--video',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--center',type=float,nargs=2,default=(.5,.5))
    a=parser.parse_args()
    if (a.video is None)!=(a.weights is None):
        parser.error('specify --video and --weights together for a new history')
    if a.schedule.exists() or (a.video and a.history.exists()):
        parser.error('refusing to overwrite a file')
    reel=Reel.load(json.loads(a.reel.read_bytes()))
    if a.video:
        from vision import Estimator
        write(extract(a.video,reel,Estimator(a.weights),click=a.center),a.history)
    d=read(reel,a.history)
    schedule=build(reel,d['pts'],d['poses'],d['source'],method=a.method)
    schedule.write(a.schedule)
    print(dumps(dict(positions=len(reel.rows),off_grid=len(d['pts']),
                     available=sum(v is not None for v in d['poses']),
                     sites=0 if schedule.schedule is None else len(schedule.schedule.episode),
                     file=digest(a.schedule))))


if __name__=='__main__':
    main()
