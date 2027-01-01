"""Exact local picture access for a pre-indexed single-person recording.

Build once, from decoded display order. A table is trusted only if its digest is
obtained independently, e.g. from the local index builder. Verify full display
pixels before selecting wrist crops. Not all containers support keyframe seek.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json

from episode_video import Archive, digest
from hand_evidence import verify_frame
from request_journal import signature, dumps


SCHEMA='motion-display-clock-v1'


def _grid(a):
    if not isinstance(a,Archive):
        raise ValueError('need the wrist archive')
    return signature([a.version,a.clock,a.info,a.rows])


def _stream(c,a):
    base=Fraction(a.info['pose'].get('pts_step',1),a.clock)
    streams=c.streams.video
    if len(streams)!=1 or streams[0].time_base!=base:
        raise ValueError('unexpected video clock')
    v=streams[0]
    v.thread_type='SLICE'
    v.thread_count=1
    return v


def _pts(pic,v,previous):
    t=pic.pts
    if (type(t) is not int or pic.time_base!=v.time_base or
            previous is not None and t<=previous):
        raise ValueError('non-monotone display clock')
    return t


def _pixels(pic,a):
    if (pic.width,pic.height)!=(a.info['width'],a.info['height']):
        raise ValueError('different video dimensions')
    bgr=pic.to_ndarray(format='bgr24')
    return bgr,sha256(bgr.tobytes()).hexdigest()


def build(video,archive):
    """Keep only index entries, hashes and timestamps. No image data in the clock."""
    import av
    src=Path(video).resolve(strict=True)
    name=_grid(archive)
    if digest(src)!=archive.info['source']:
        raise ValueError('input recording changed')
    j=0
    values=[]
    previous=last_key=None
    frames=0
    with av.open(str(src))as c:
        v=_stream(c,archive)
        for f,pic in enumerate(c.decode(v)):
            t=previous=_pts(pic,v,previous)
            if pic.key_frame:
                last_key=t
            frames+=1
            if j<len(archive.rows) and archive.rows[j]['frame']==f:
                if t!=archive.rows[j]['pts']:
                    raise ValueError('incorrect display-frame mapping')
                bgr,key=_pixels(pic,archive)
                verify_frame(bgr,archive,j,f,t)
                values.append([f,t,last_key,key])
                j+=1
    if j!=len(archive.rows) or _grid(archive)!=name or digest(src)!=archive.info['source']:
        raise ValueError('incomplete or changed source')
    return dict(schema=SCHEMA,archive=name,source=archive.info['source'],
                frames=frames,rows=values)


def save(path,doc):
    data=(dumps(doc)+'\n').encode()
    with Path(path).open('xb')as f:
        f.write(data)
    return signature(doc)


@dataclass(frozen=True)
class Snapshot:
    frame:int
    pts:int
    key:int|None
    pixels:str


class _SeekFailed(Exception):
    pass


class Video:
    """A read-only local handle. Hash the entire source before and after each request.

    Supplying a digest from the same untrusted file does not establish provenance.
    On a miss or decode error, fall back to counting frames from the beginning.
    """
    def __init__(self, path, archive, clock, expected):
        self.src=Path(path).resolve(strict=True)
        self.archive=archive
        self.name=_grid(archive)
        if isinstance(clock,(str,Path)):
            clock=json.loads(Path(clock).read_bytes())
        if (type(clock) is not dict or set(clock)!={'archive','schema','source','frames','rows'} or
                clock['archive']!=self.name or clock['schema']!=SCHEMA or signature(clock)!=expected or
                clock['source']!=archive.info['source'] or type(clock['frames']) is not int or
                clock['frames']<=archive.rows[-1]['frame'] or type(clock['rows']) is not list or
                len(clock['rows'])!=len(archive.rows)):
            raise ValueError('clock reference mismatch')
        entries=[]
        for row,x in zip(archive.rows,clock['rows']):
            if (type(x) is not list or len(x)!=4 or type(x[0]) is not int or type(x[1]) is not int or
                    x[:2]!=[row['frame'],row['pts']] or x[2] is not None and (
                        type(x[2]) is not int or x[2]>x[1]) or type(x[3]) is not str or len(x[3])!=64 or
                    any(c not in '0123456789abcdef'for c in x[3])):
                raise ValueError('clock row does not match archive')
            entries.append(Snapshot(*x))
        self.expected=expected
        self.entries=tuple(entries)
        self.source=clock['source']
        self.history=[]
        self._check()

    def _check(self):
        if self.name!=_grid(self.archive) or digest(self.src)!=self.source:
            raise ValueError('source or grid changed')

    def _get(self,i,count,fast):
        import av
        a=self.archive
        r=self.entries[i]
        with av.open(str(self.src))as c:
            v=_stream(c,a)
            if fast:
                if r.key is None:
                    raise _SeekFailed()
                c.seek(r.key,stream=v,backward=True,any_frame=False)
            last=None
            for f,pic in enumerate(c.decode(v)):
                count[0]+=1
                t=last=_pts(pic,v,last)
                if fast:
                    if t<r.pts:
                        continue
                    if t>r.pts:
                        raise _SeekFailed()
                elif f!=r.frame:
                    continue
                bgr,key=_pixels(pic,a)
                if key!=r.pixels or t!=r.pts:
                    if fast:
                        raise _SeekFailed()
                    raise ValueError('display frame differs from index')
                return bgr
        raise _SeekFailed()

    def read(self,index,*,whole=False):
        """One logical position. Decoder frame count includes keyframe dependencies."""
        import av
        if type(index) is not int or not 0<=index<len(self.entries) or type(whole) is not bool:
            raise ValueError('bad index')
        self._check()
        r=self.entries[index]
        count=[0]
        fallback=False
        try:
            bgr=self._get(index,count,True)
        except (_SeekFailed,av.error.FFmpegError,OSError,OverflowError):
            fallback=True
            try:
                bgr=self._get(index,count,False)
            except _SeekFailed as err:
                raise ValueError('frame unavailable') from err
        record,pixels=verify_frame(bgr,self.archive,index,r.frame,r.pts)
        self._check()
        self.history.append(dict(index=index,pts=r.pts,frame=r.frame,seek=r.key,fallback=fallback,
                                 decoded=count[0],display=r.pixels,rgb=record['rgb']))
        return (record,pixels,bgr) if whole else (record,pixels)
