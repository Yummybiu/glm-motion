"""Bind an existing scored reel to the exact wrist crops used at indexing time.

An archive may be regenerated for the same recording with a different person
seed. Equal frame numbers, timestamps and source video hashes then suffice to
seek, but cannot establish which observation a cached decision came from.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json

from episode_video import Archive, SIZE
from motion_events import Reel
from motion_index import read_views
from request_journal import signature
from wrist_index import assemble, ASK
from review_seek import Video, _grid


def _id(t):
    return type(t) is str and len(t)==64 and all(c in '0123456789abcdef' for c in t)


@dataclass(frozen=True)
class Binding:
    """Persist the fingerprint with the trusted index, separate from the media."""
    reel:str
    video:str
    archive:str
    grid:str
    input:str
    audit:str
    reader:str
    crops:int

    def __post_init__(self):
        if (not all(_id(x) for x in (self.reel,self.video,self.archive,self.grid,self.input,self.audit))
                or type(self.reader) is not str or not self.reader.strip()
                or type(self.crops) is not int or self.crops<0):
            raise ValueError('malformed index binding')

    def body(self):
        return dict(schema='motion-binding-v1',**vars(self))

    @property
    def fingerprint(self):
        return signature(self.body())

    @classmethod
    def load(cls,body,expected):
        if (type(body) is not dict or set(body)!={'schema',*cls.__dataclass_fields__}
                or body['schema']!='motion-binding-v1' or not _id(expected)):
            raise ValueError('invalid binding record')
        out=cls(**{k:body[k]for k in cls.__dataclass_fields__})
        if out.fingerprint!=expected:
            raise ValueError('unexpected index binding')
        return out

    def require(self,reel,archive):
        if (not isinstance(reel,Reel) or not isinstance(archive,Archive)
                or self.reel!=reel.record()['checksum'] or self.video!=reel.source
                or self.video!=archive.info['source'] or self.archive!=archive.version
                or self.grid!=_grid(archive)):
            raise ValueError('evidence belongs to another index or track')

    def open(self,reel,archive,path,clock,expected_clock):
        self.require(reel,archive)
        video=Video(path,archive,clock,expected_clock)
        if video.source!=self.video or video.name!=self.grid:
            raise ValueError('unexpected seek binding')
        return video


def bind(reel,archive,views,audit):
    """Build once from trusted indexing outputs, validating side, crop and vote provenance.

    A session can rebase absolute frame and clock offsets; this may not change
    any media coordinate, vote or decision. The model outputs themselves must
    come from a trusted run. A digest is not a third-party attestation.
    """
    if not isinstance(reel,Reel) or not isinstance(archive,Archive):
        raise ValueError('need a scored reel and its source wrist archive')
    if isinstance(audit,(str,Path)):
        audit=json.loads(Path(audit).read_bytes())
    if (type(audit) is not dict or set(audit)!={'input','mode','stats','cost','producer',
            'votes','revision','checksum'} or type(audit['cost']) is not dict
            or type(audit['votes']) is not dict or set(audit['votes'])!=set(ASK)):
        raise ValueError('missing wrist readout record')
    meta,pictures=read_views(views)
    if (signature(meta)!=audit['input'] or meta['archive']!=archive.version
            or meta['clock']!=archive.clock or meta['source']!=archive.info['source']
            or meta['step']!=archive.info['pose'].get('pts_step',1)
            or len(meta['frames'])!=len(archive.rows)):
        raise ValueError('index was prepared from a different archive')
    votes=audit['votes'];cost=audit['cost']
    base,stats=assemble(meta,votes,audit['producer'],mode=audit['mode'],batch=cost.get('batch'))
    if (stats!=audit['stats'] or base.record()['checksum']!=audit['checksum']
            or base.revision!=audit['revision'] or base.first!=0 or base.offset!=0):
        raise ValueError('cannot reproduce wrist scores')
    rebased=replace(base,first=reel.first,offset=reel.offset,
                    rows=tuple(replace(x,frame=x.frame+reel.first)for x in base.rows))
    if rebased.record()!=reel.record():
        raise ValueError('clock, answer or candidate sequence changed')
    count=0
    hashes=[]
    for i,(frame,pts,arms) in enumerate(meta['frames']):
        a=archive.rows[i]
        if (a['frame'],a['pts'],len(a['hands']))!=(frame,pts,arms):
            raise ValueError('observation is at another grid position')
        for side in range(2):
            hand=a['hands'].get(str(side))
            tile=pictures[i,SIZE*side:SIZE*(side+1),224:]
            if any((v[i][side] is None)!=(hand is None) for v in votes.values()):
                raise ValueError('missing input on the wrong side')
            if hand is None:
                if not (tile==127).all():
                    raise ValueError('unexpected pixels on an unavailable side')
            else:
                if sha256(tile.tobytes()).hexdigest()!=hand['rgb']:
                    raise ValueError('indexed pixels changed')
                hashes.append(hand['rgb'])
                count+=1
    # Verifies the actual blobs, including repeated crops.
    if sum(1 for _ in archive.pixels(hashes))!=count:
        raise ValueError('incomplete archive')
    if (cost.get('crops')!=count or cost.get('decoder_rows')!=2*len(ASK)*count
            or cost.get('encoded_visual_tokens')!=16*count):
        raise ValueError('reported visual budget changed')
    return Binding(reel.record()['checksum'],reel.source,archive.version,_grid(archive),
                   signature(meta),signature(audit),audit['producer'],count)
