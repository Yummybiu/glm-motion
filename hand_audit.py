"""Prepare and cache evidence only at phone leaders, never override their interval.

Keep all files private. A digest identifies an exact run, not the identity of
an observer or a signature from a trusted third party.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from episode_video import Archive, digest
import hand_evidence as he
import hand_reader
from motion_events import leaders, windows, Reel
from motion_index import _write, read_views
from request_journal import signature, dumps
import phone_claim as claim
import wrist_index


SCHEMA = 'motion-phone-check-v1'


def anchors(reel):
    """Include every tied leader to make the bank independent of future queries."""
    return tuple(p.at for group in leaders(reel, windows(reel)[0], 'phone') for p in group)


def verify_inputs(reel, archive, views, audit):
    """Trace the scored reel back through its original wrist views to this archive."""
    if not isinstance(reel, Reel) or not isinstance(archive, Archive):
        raise ValueError('reel and wrist archive required')
    if not isinstance(audit, dict):
        raise ValueError('wrist scoring audit required')
    info, rgb = read_views(views)
    if (reel.source != archive.info['source'] or archive.version != info['archive']
            or info['clock'] != archive.clock or info['step'] != archive.info['pose'].get('pts_step', 1)
            or len(archive.rows) != len(reel.rows) or signature(info) != audit['input']):
        raise ValueError('wrist producer or clock changed')
    old, stats = wrist_index.assemble(info, audit['votes'], audit['producer'],
                    mode=audit['mode'], batch=audit['cost']['batch'])
    shifted = replace(old, first=reel.first, offset=reel.offset, rows=tuple(
        replace(v, frame=v.frame+reel.first) for v in old.rows))
    if (shifted != reel or old.record()['checksum'] != audit['checksum']
            or old.revision != audit['revision'] or stats != audit['stats']):
        raise ValueError('incompatible wrist scores')
    for i, row in enumerate(archive.rows):
        if [row['frame'], row['pts'], len(row['hands'])] != info['frames'][i]:
            raise ValueError('wrist timeline changed')
        for side in range(2):
            hand = row['hands'].get(str(side))
            pixels = rgb[i,112*side:112*(side+1),224:]
            if any((audit['votes'][key][i][side] is None) != (hand is None)
                   for key in wrist_index.ASK):
                raise ValueError('hand slot changed')
            if hand is not None:
                if sha256(pixels.tobytes()).hexdigest() != hand['rgb']:
                    raise ValueError('different wrist pixels')
            elif not (pixels == 127).all():
                raise ValueError('invalid missing wrist')
    return dict(reel=reel.record()['checksum'], archive=archive.version,
                views=signature(info), scores=signature(audit))


def _digest(s):
    return type(s) is str and len(s)==64 and all(t in '0123456789abcdef' for t in s)


def _cost(x):
    return type(x) is int and x>=0


def _validate_position(r, item, archive, i):
    row = r.rows[i]
    if (set(item) != {'index','frame','pts','clock','source','archive','kind','boxes','rgb'}
            or any(type(item[k]) is not int for k in ('index','frame','pts','clock'))
            or (item['frame'],item['pts'],item['clock'],item['index']) !=
                (row.frame-r.first, row.pts, r.clock, i)
            or item['source'] != r.source or item['archive'] != archive):
        raise ValueError('phone observation moved')
    count = {'together':1, 'single':1, 'apart':2, 'missing':0}.get(item['kind'])
    boxes = item['boxes']
    if (type(boxes) is not list or count != len(boxes)
            or any(type(b) is not list or len(b)!=4 or not all(_cost(n) for n in b)
                   or not (b[2]-b[0]==b[3]-b[1]>0) for b in boxes)
            or not (_digest(item['rgb']) if count else item['rgb'] is None)):
        raise ValueError('invalid phone crop')


def _version(mode, producer, batch):
    return signature([SCHEMA,producer,batch,claim.instructions(mode),
                      digest(__file__),digest(he.__file__),digest(hand_reader.__file__),
                      digest(claim.__file__),digest(claim.margins.__code__.co_filename)])


def seal(reel, binding, views, raw, cost, producer, mode):
    """Bind the raw argmax and option logits for each selected picture to the reel."""
    n = len(claim.instructions(mode))
    if (set(binding) != {'reel','archive','views','scores'} or
            not all(_digest(t) for t in binding.values()) or binding['reel']!=reel.record()['checksum']
            or not _digest(producer) or type(cost) is not dict or not _cost(cost.get('batch'))
            or not 1<=cost['batch']<=16):
        raise ValueError('incompatible scoring source')
    picks = anchors(reel)
    if type(views) is not list or len(views)!=len(picks):
        raise ValueError('unexpected number of phone locations')
    for v,i in zip(views,picks):
        _validate_position(reel,v,binding['archive'],i)
    photos = [x['rgb'] for x in views if x['rgb'] is not None]
    m = len(photos)
    if (type(raw) is not list or len(raw)!=m or any(type(row) is not list or len(row)!=n for row in raw)
            or set(cost) != {'batch','native_rows','native_inputs','input_tokens','vision','images','rows','prompts'}
            or not all(_cost(v) for k,v in cost.items() if k!='prompts')
            or cost['prompts']!=signature(claim.instructions(mode))
            or cost['images']!=m or cost['rows']!=n*m or cost['vision']!=100*m
            or cost['input_tokens']<100*n*m or cost['native_inputs']>cost['input_tokens']
            or cost['native_rows'] not in (0, n*min(m,cost['batch']))
            or cost['native_inputs']<100*cost['native_rows']
            or bool(cost['native_rows'])!=bool(cost['native_inputs'])
            or bool(cost['input_tokens'])!=bool(m)):
        raise ValueError('different hand observation budget')
    it = iter(raw)
    checks = [claim.evidence(next(it)) if v['rgb'] is not None else
              dict(eligible=False, reason='missing_crop', rows=0) for v in views]
    body = dict(schema=SCHEMA, source=binding, mode=mode, views=views, raw=raw, cost=cost,
                producer=producer, checks=checks, revision=_version(mode,producer,cost['batch']))
    return dict(body=body, checksum=signature(body))


def verified(reel, document):
    try:
        body = document['body']
        fresh = seal(reel, *(body[f] for f in ('source','views','raw','cost','producer','mode')))
        if dumps(fresh)!=dumps(document):
            raise ValueError('damaged object verification record')
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError('malformed phone record') from exc
    return json.loads(dumps(fresh))


def extract(reel, archive, video, views, audit):
    binding = verify_inputs(reel, archive, views, audit)
    picks = anchors(reel)
    result = he.decode(video, archive, picks)
    replays = [result[i][0] for i in picks]
    images = [result[i][1] for i in picks if result[i][1] is not None]
    return binding, replays, images


def build(reel, archive, video, views, audit, reader, *, mode='short', batch=1):
    binding, descriptions, images = extract(reel,archive,video,views,audit)
    if images:
        raw, _, cost = claim.score(reader.model,reader.processor,np.stack(images),mode=mode,batch=batch)
    else:
        raw = []
        cost = dict(images=0, rows=0, input_tokens=0, vision=0, native_rows=0, native_inputs=0,
                    batch=batch,prompts=signature(claim.instructions(mode)))
    return seal(reel,binding,descriptions,raw,cost,reader.producer,mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reel','archive','views','video','model','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--mode',choices=('short','full'),default='short')
    parser.add_argument('--batch',type=int,choices=range(1,17),default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('provide a new output file')
    from bank_query import local_reader
    r = Reel.load(json.loads(args.reel.read_bytes()))
    audit = json.loads((args.audit or args.reel.with_suffix('.audit')).read_bytes())
    doc = build(r,Archive(args.archive),args.video,args.views,audit,
                local_reader(args.model),mode=args.mode,batch=args.batch)
    _write(args.output,lambda f:f.write(dumps(doc).encode('utf-8')))
    print(dumps(dict(clip=r.clip,checksum=doc['checksum'],cost=doc['body']['cost'])))


if __name__=='__main__':
    main()
