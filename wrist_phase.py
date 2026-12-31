"""Build a second, time-offset wrist archive for single-person recordings.

Use the original presentation origin and store the native PTS. Target
observations are on the first frame at/after each half-second offset.
The origin initializes tracking and is never a new interior observation.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

from episode_video import digest, wrist_views, write_archive
from request_journal import dumps


def grid(stamps, clock):
    """stamps contains integer PTS scaled by the numerator of the time base."""
    if type(clock) is not int or clock <= 0:
        raise ValueError('bad clock')
    previous = None
    for i,t in enumerate(stamps):
        if type(t) is not int or previous is not None and t<=previous:
            raise ValueError('presentation times must increase strictly')
        previous = t
        if not i:
            origin = t
            due = clock
            yield i,t,0
        elif 2*(t-origin)>=due:
            tick = t-origin
            yield i,t,tick
            due += ((2*tick-due)//(2*clock)+1)*2*clock


def selected(video, *, max_seconds=600):
    """Yield the origin and subsequent offset samples, in display order."""
    import av
    if type(max_seconds) is not int or not 1<=max_seconds<=3600:
        raise ValueError('duration limit must be 1 to 3600 seconds')
    with av.open(str(Path(video).resolve(strict=True))) as c:
        if len(c.streams.video)!=1:
            raise ValueError('expected one video stream')
        stream = c.streams.video[0]
        stream.thread_count = 1
        stream.thread_type = 'SLICE'
        timebase = Fraction(stream.time_base)
        if timebase<=0:
            raise ValueError('bad time base')
        frame = None
        def stamps():
            nonlocal frame
            for frame in c.decode(stream):
                if (frame.pts is None or frame.time_base!=timebase
                        or frame.width!=stream.width or frame.height!=stream.height):
                    raise ValueError('unstable stream or missing PTS')
                yield int(frame.pts)*timebase.numerator
        for i,_,tick in grid(stamps(),timebase.denominator):
            if tick>max_seconds*timebase.denominator:
                raise ValueError('recording too long')
            yield i,int(frame.pts),tick,timebase,frame.to_ndarray(format='bgr24')


def build(video, destination, points, *, max_seconds=600):
    """points(frame, pts, BGR) returns one COCO-17 pose in original pixels or None.

    Supply a fresh callable with a serializable .info dictionary. With an
    external tracker, the caller must check subject identity and recording.
    """
    src = Path(video).resolve(strict=True)
    if not src.is_file() or Path(destination).exists() or not callable(points):
        raise ValueError('expected a source file, a new archive and a pose reader')
    fingerprint = digest(src)
    info = {}
    def samples():
        for i,pts,tick,base,im in selected(src,max_seconds=max_seconds):
            y,x = im.shape[:2]
            if not i:
                info.update(source=fingerprint,width=x,height=y,clock=base.denominator,
                    pose=dict(pts_step=base.numerator,offset='half_second',code=digest(__file__)))
            im.setflags(write=False)
            pose = points(i,pts,im)
            yield i,pts,tick,wrist_views(im,pose)
        if not info or digest(src)!=fingerprint or not isinstance(getattr(points,'info',None),dict):
            raise ValueError('empty or changed source or missing tracker provenance')
        info['pose']['tracker'] = points.info
    return write_archive(destination,info,samples())


class Solo:
    """Conservative baseline. Decline an ambiguous first frame, do not switch on a miss."""
    def __init__(self, estimator, *, known_solo):
        if known_solo is not True:
            raise ValueError('confirm a single-person recording')
        self.model = estimator
        self.prev = self.click = None
        self.info = dict(kind='single_person',estimator=estimator.info,
                         click_code=digest(Path(__file__).with_name('subject_anchor.py')),
                         code=digest(Path(__file__).with_name('vision.py')))

    def __call__(self,i,pts,im):
        from subject_anchor import solo
        from vision import pick
        import cv2
        import numpy as np
        height,width = im.shape[:2]
        zoom = min(1.,512/max(height,width))
        w,h = round(width*zoom),round(height*zoom)
        frame = cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
        boxes = np.asarray(self.model.det(frame),dtype=float).reshape(-1,4)
        if not np.isfinite(boxes).all():
            raise ValueError('invalid detections')
        boxes = boxes.clip([0,0,0,0],[w,h,w,h])
        boxes = boxes[(boxes[:,2:]-boxes[:,:2]).min(axis=1)>8]
        if i==0:
            if self.click is not None:
                raise ValueError('supply a clean tracker')
            click = solo(boxes,w,h)
            self.click = np.array(click)*[w,h]
            self.info.update(click=list(click),scale=[w,h])
        if self.click is None:
            raise ValueError('missing origin')
        box = pick(boxes,self.click,self.prev)
        if box is None:
            return None
        self.prev = box
        xy,score = self.model.pose(frame,bboxes=[box.tolist()])
        return np.c_[xy[0],score[0]]*[width/w,height/h,1.]


def main():
    from vision import Estimator
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--solo',action='store_true',required=True)
    parser.add_argument('--max-seconds',type=int,default=600)
    args = parser.parse_args()
    tracker = Solo(Estimator(args.weights),known_solo=args.solo)
    print(dumps(build(args.source,args.archive,tracker,max_seconds=args.max_seconds)))


if __name__=='__main__':
    main()
