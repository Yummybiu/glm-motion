"""Question-specific access to the four anatomical regions of a 280 px crop.

Maps encode *where the question points*, never whether contact is present.
The 100 image locations refer to the tested GLM-4.6V-Flash merger order.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import math
import numpy as np


REGIONS = "ABCD"
ROUTES = ("native", "causal", "target", "rival", "average", "pose",
          "suppress", "late", "all")
SIDE = 10
COUNT = SIDE**2
WIDTH = 280
CELL = WIDTH // SIDE


def patch_centers():
    """Each image marker represents a 2 by 2 block of 14 px vision patches."""
    y,x = np.indices((SIDE,SIDE))
    return (np.stack([x,y],-1).reshape(COUNT,2)+.5)*CELL


def region_map(groups):
    """Proximity in image pixels, one vector per non-exclusive body region."""
    if type(groups) not in (tuple,list) or len(groups)!=4:
        raise ValueError("four groups expected")
    centers = patch_centers()
    score = []
    for group in groups:
        points = np.asarray(group)
        if (points.ndim!=2 or points.shape[1]!=2 or not 1<=len(points)<=128 or
                points.dtype.kind not in "iuf" or not np.isfinite(points).all() or
                np.max(np.abs(points.astype(float)))>WIDTH*16):
            raise ValueError("invalid xy anchors")
        d = (centers[:,None,:]-points[None,:,:])/CELL
        score.append(np.exp(-.5*np.square(d).sum(2).min(1)))
    return np.stack(score)


def location_bias(maps):
    """Maximum multiplier ratio 4; uniform attention has unit mean multiplier."""
    a = np.asarray(maps)
    if (a.ndim<1 or a.shape[-1]!=COUNT or not a.size or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all() or a.min()<0. or a.max()>1.):
        raise ValueError("expected finite spatial weights in [0,1]")
    v = math.log(4.)*a.astype(float)
    return (v-np.log(np.exp(v).mean(-1,keepdims=True))).astype(np.float32)


def contact_bias(mesh, pose, region, mode):
    """Return one per-image correction for an already-issued region question."""
    if (not isinstance(region,str) or len(region)!=1 or region not in REGIONS
            or mode not in ROUTES):
        raise ValueError("invalid region or route")
    arrays = [np.asarray(u) for u in (mesh,pose)]
    a,b = arrays
    if (a.ndim!=3 or not len(a) or a.shape[1:]!=(4,COUNT) or b.shape!=a.shape or
            any(z.dtype.kind not in "iuf" or not np.isfinite(z).all() or
                (z<0).any() or (z>1).any() for z in arrays)):
        raise ValueError("expected two aligned batches of four region maps")
    j = REGIONS.index(region)
    selected = a[:,j,:]
    if mode in ("native","causal"):
        selected = np.zeros_like(selected)
    elif mode=="rival":
        selected = a[:,(j+1)%4,:]
    elif mode=="average":
        selected = a.astype(float).mean(1)
    elif mode=="pose":
        selected = b[:,j,:]
    elif mode=="suppress":
        selected = 1.-selected.astype(float)
    return location_bias(selected)


@dataclass(frozen=True)
class Picture:
    length: int
    start: int
    text: int

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.length,self.start,self.text))
                or not 1<=self.start<self.start+COUNT<self.text<self.length<=1024):
            raise ValueError("expected one visual block, an end marker and text")

    @classmethod
    def parse(cls, tokens, image_id, end_id):
        if (type(tokens) not in (list,tuple) or any(type(t) is not int or t<0 for t in tokens)
                or type(image_id) is not int or type(end_id) is not int or image_id==end_id
                or not tokens or tokens[-1]!=151361):
            raise ValueError("unexpected template")
        idx = [j for j,t in enumerate(tokens) if t==image_id]
        if (len(idx)!=COUNT or idx!=list(range(idx[0],idx[0]+COUNT))
                or tokens[idx[-1]+1:idx[-1]+2] not in ([end_id],(end_id,))
                or tokens.count(end_id)!=1):
            raise ValueError("invalid merger span")
        return cls(len(tokens),idx[0],idx[-1]+2)

    def matrices(self, beta):
        """Keep all image rows and all text-to-text pairs exactly causal."""
        v = np.asarray(beta)
        if (v.ndim!=2 or not 0<len(v)<=256 or v.shape[1]!=COUNT or v.dtype.kind!="f"
                or not np.isfinite(v).all() or (np.abs(v)>1.387).any()
                or not np.allclose(np.exp(v.astype(float)).mean(1),1.,atol=2.e-6,rtol=0.)):
            raise ValueError("expected normalized log multipliers")
        ref = np.triu(np.full((self.length,self.length),-np.inf,dtype=np.float32),1)
        edit = np.broadcast_to(ref,(len(v),*ref.shape)).copy()
        edit[:,self.text:,self.start:self.start+COUNT] = v[:,None,:]
        return ref[None,None],edit[:,None]


def window(name):
    if name not in ROUTES or name=="native":
        raise ValueError("native route has no explicit mask")
    if name=="late":
        return range(30,40)
    if name in ("all","causal"):
        return range(40)
    return range(30)


@contextmanager
def apply_bias(layers, masks, name):
    """One full prefill on a private decoder. Do not mix with KV-cache decoding."""
    chosen = window(name)
    if len(layers)!=40 or len({id(t) for t in layers})!=40 or len(masks)!=2:
        raise ValueError("requires forty distinct decoder blocks and two masks")
    fired, hooks = [],[]
    def hook(i):
        def set_mask(_layer, args, kwargs):
            matrix = masks[int(i in chosen)]
            if (not args or args[0].ndim!=3 or matrix.ndim!=4
                    or tuple(matrix.shape[-2:])!=(args[0].shape[1],)*2
                    or matrix.shape[0] not in (1,args[0].shape[0]) or matrix.shape[1]!=1
                    or matrix.dtype!=args[0].dtype or matrix.device!=args[0].device
                    or kwargs.get("past_key_values") is not None
                    or kwargs.get("use_cache") or i!=len(fired)):
                raise ValueError("expected a full, cache-free, ordered prefill")
            fired.append(i)
            return args,dict(kwargs,attention_mask=matrix)
        return set_mask
    try:
        for i,layer in enumerate(layers):
            hooks.append(layer.register_forward_pre_hook(hook(i),with_kwargs=True))
        yield
        if fired!=list(range(40)):
            raise ValueError("missing decoder block")
    finally:
        for handle in reversed(hooks):
            handle.remove()
