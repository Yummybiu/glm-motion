"""Replay a duration question at verified display timestamps, with the original receipt format."""
from hashlib import sha256

from request_journal import signature, dumps
import interval_challenge as ic
import review_session as rv
from review_seek import Video


def run(thread, video, reader, *, budget=2, support=None, even_if_short=False):
    """Match the standard duration review. Never reuse a verdict for another frame."""
    p,cue,cfg=rv._settings(thread,support,budget,even_if_short)
    if not isinstance(video,Video) or not callable(reader):
        raise ValueError('need committed input and a reader')
    rv.verify_clock(p,video.archive)
    start=signature(thread.transcript())
    reviews=[]
    pictures={}
    def observe(at):
        i=at['index']
        photo,rgb=video.read(i)
        out=None if rgb is None else reader(rgb)
        if rgb is not None and sha256(rgb.tobytes()).hexdigest()!=photo['rgb']:
            raise ValueError('modified pixels')
        record,vote=rv.receipt(at,photo,out)
        reviews.append(record)
        pictures[i]=rgb
        return vote
    result=ic.follow(thread,cue,observe,budget=cfg['budget'],policy=cfg['rule'])
    video._check()
    if thread.reader.current is not p or start!=signature(thread.transcript()):
        raise ValueError('question changed during review')
    if any(img is not None and sha256(img.tobytes()).hexdigest()!=r['photo']['rgb']
           for r,img in zip(reviews,pictures.values(),strict=True)):
        raise ValueError('a previous picture changed')
    return rv._envelope(thread,cfg,result,reviews),pictures


def check(thread, video, log, lookup, *, support=None, budget=2, even_if_short=False):
    """Reconstruct RGB from disk, look up each trusted answer and rerun routing."""
    if type(log) is not dict or not callable(lookup):
        raise ValueError('expect a receipt and independent model log')
    def reader(rgb):
        try:
            out=lookup(sha256(rgb.tobytes()).hexdigest())
        except KeyError as exc:
            raise ValueError('answer unavailable') from exc
        if type(out) is not dict:
            raise ValueError('invalid stored observation')
        return out
    actual,pictures=run(thread,video,reader,budget=budget,support=support,even_if_short=even_if_short)
    if dumps(log)!=dumps(actual):
        raise ValueError('different observations or decisions')
    return pictures
