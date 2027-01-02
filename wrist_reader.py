"""Low-resolution GLM reader for budget_search.BudgetSearch.

Handles two wrists per time and two option orders. Frozen BF16 forward
passes only. A and B are read at the first answer position inside the box.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wrist_index import ASK
from glm_visual_bank import BankReader


@dataclass(frozen=True)
class Bill:
    addresses: int
    images: int
    rows: int
    prefill: int
    vision: int
    native_rows: int
    native_prefill: int
    invalid: int
    tied: int


class WristReader:
    """Trusted lookup returns exactly two 112x112 uint8 RGB wrist crops.

    Keep a single instance per inference worker. Reuses empty prompt layouts
    across jobs. Reading a new question always recomputes language states.
    """
    def __init__(self,model,processor,revision,lookup,*,check=False):
        if type(check) is not bool or not callable(lookup):
            raise ValueError('bad lookup or verification flag')
        self.reader=BankReader(model,processor,revision)
        self.lookup=lookup
        self.check=check
        self.cost=[]
        self._empty={}

    def _chunk(self,keys,claim):
        from PIL import Image
        torch=self.reader.torch
        photos=[]
        for key in keys:
            rgb=self.lookup(*key)
            if (not isinstance(rgb,(tuple,list)) or len(rgb)!=2 or
                    not all(isinstance(z,np.ndarray) and z.dtype==np.uint8
                            and z.shape==(112,112,3)for z in rgb)):
                raise ValueError('two RGB wrists required at each low-res address')
            photos.extend(Image.fromarray(z)for z in rgb)
        n=len(photos)
        layout,tokens=self.reader.encode(photos,112)
        if tuple(tokens.shape)!=(n,16,4096):
            raise ValueError('incompatible vision token layout')
        rows=[[]for _ in range(n)]
        prefill=invalid=tie=0
        for flip in (False,True):
            tag=(claim,flip,n)
            if tag not in self._empty:
                self._empty[tag]=self.reader.prepare(ASK[claim],flip,112,n)
            prep=self._empty[tag]
            logits=self.reader.forward(layout,tokens,prep)
            if self.check:
                raw=self.reader.full(photos,prep)
                if (not torch.equal(logits[:,32:34],raw[:,32:34])
                        or not torch.equal(logits.argmax(-1),raw.argmax(-1))):
                    raise ValueError('native read differs from visual reuse')
            if not torch.isfinite(logits).all():
                raise ValueError('nonfinite model output')
            prefill+=int(prep.input_ids.numel())
            for j,((a,b),word) in enumerate(zip(logits[:,32:34].tolist(),
                                                logits.argmax(-1).tolist())):
                rows[j].append([a,b,word])
                invalid+=int(word not in (32,33))
                tie+=int(a==b)
        self.cost.append(Bill(len(keys),n,2*n,prefill,n*16,
                              2*n if self.check else 0,prefill if self.check else 0,invalid,tie))
        return [(k,t,rows[2*i:2*i+2])for i,(k,t)in enumerate(keys)]

    def __call__(self,keys,claim):
        keys=tuple(keys)
        if (claim not in ('phone','head') or not keys or any(
                type(k) is not tuple or len(k)!=2 or type(k[0]) is not str
                or not k[0].strip() or type(k[1]) is not int or k[1]<0 for k in keys)
                or len(set(keys))!=len(keys)):
            raise ValueError('distinct valid times and one question required')
        return [row for i in range(0,len(keys),8)for row in self._chunk(keys[i:i+8],claim)]
