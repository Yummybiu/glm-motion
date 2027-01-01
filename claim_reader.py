"""Score precisely the requested claim. Require typed, versioned model receipts."""
from __future__ import annotations

from hashlib import sha256
import math
import numpy as np

from claim_revisit import Reading
from hand_evidence import CHOICES, SIDE
from hand_reader import read, select
from request_journal import signature


def template(claim,kind):
    if claim not in ('phone','head') or kind not in ('binary','rank'):
        raise ValueError('unsupported claim or reader')
    keys=([claim+str(i) for i in range(2)] if kind=='binary' else
          ['rank'+str(i) for i in range(len(CHOICES))])
    return select(keys)


def response(tick,claim,kind,rows):
    """Use one binary pair or all rotations. No score padding from other questions."""
    instructions=template(claim,kind)
    if type(rows) is not list or len(rows)!=len(instructions):
        raise ValueError('incomplete readout')
    valid=True
    for r in rows:
        if (type(r) is not list or len(r)!=6 or
                not all(type(v) in (float,int) and math.isfinite(v) and abs(v)<=1.e6 for v in r)):
            raise ValueError('unexpected logits')
        if r[-1]!=int(r[-1]) or r[-1]<0:
            raise ValueError('invalid winning token')
        token=int(r[-1])-32
        if 0<=token<5 and r[token]!=max(r[:-1]):
            raise ValueError('inconsistent argmax')
        if token not in range(len(instructions)):valid=False
    if not valid:return Reading(tick,claim,kind,None,False)
    if kind=='binary':
        return Reading.binary(tick,claim,rows[0][0]-rows[0][1],rows[1][1]-rows[1][0])
    keys=tuple(CHOICES)
    scores=dict.fromkeys(keys[:-1],0.)
    for j,r in enumerate(rows):
        rotation=keys[j:]+keys[:j]
        for k in scores:
            scores[k]+=(r[rotation.index(k)]-r[rotation.index('unclear')])/len(keys)
    return Reading.rank(tick,claim,scores[claim],max(v for k,v in scores.items() if k!=claim))


def key(image):
    if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or
            image.shape!=(SIDE,SIDE,3)):
        raise ValueError('expected a single RGB observation')
    return sha256(image.tobytes()).hexdigest()


def receipt(revision,pixels,claim,kind,rows):
    if (type(revision) is not str or not revision.strip() or type(pixels) is not str or
            len(pixels)!=64 or not all(c in '0123456789abcdef'for c in pixels)):
        raise ValueError('invalid observation identity')
    response(0,claim,kind,rows)
    body=dict(schema='claim-rows-v1',revision=revision,pixels=pixels,claim=claim,
              kind=kind,prompts=signature(template(claim,kind)),rows=[list(r)for r in rows])
    return dict(body,checksum=signature(body))


def require(tick,revision,pixels,claim,kind,item):
    if type(item) is not dict:
        raise ValueError('expected a readout receipt')
    rows=item.get('rows')
    expected=receipt(revision,pixels,claim,kind,rows)
    if signature(item)!=signature(expected):
        raise ValueError('wrong image, question, scores or model')
    return response(tick,claim,kind,rows)


class Reader:
    """One local model prefill per answer order. Use the actual model revision."""
    def __init__(self,model,processor,revision,*,check=False):
        if type(revision) is not str or not revision.strip() or type(check) is not bool:
            raise ValueError('model revision and explicit check flag required')
        self.model=model
        self.processor=processor
        self.revision=revision
        self.check=check
        self.cost=[]

    def __call__(self,rgb,claim,kind):
        initial=key(rgb)
        prompts=template(claim,kind)
        out,cost=read(self.model,self.processor,rgb[None],batch=1,check=self.check,
                      only=[k for k,_ in prompts])
        if (key(rgb)!=initial or len(out)!=1 or cost['images']!=1
                or cost['rows']!=len(prompts) or cost['prompts']!=signature(prompts)):
            raise ValueError('unexpected single-image cost, order or observation')
        r=receipt(self.revision,initial,claim,kind,out[0])
        self.cost.append(dict(cost,checksum=r['checksum']))
        return r
