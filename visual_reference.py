"""Cross-fit visual-neighbour scores and calibrate a nested question pair.

Rows index historical and evaluation pictures. Columns index historical
pictures only, in their original order. Similarities must not encode labels.
Signs for any evaluation picture must be zero. Higher similarity means closer.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from contrast_visit import Vote, _check_roles
from predicate_reference import Reference, Example


@dataclass(frozen=True)
class Fold:
    owner: str
    lookup: tuple[int, ...]
    targets: tuple[int, ...]
    template: Reference
    local_fallbacks: int
    target_fallback: bool


def _targets(owners, target, labels, keys, valid):
    if (target.ndim != 1 or target.dtype.kind!='b' or valid.shape!=target.shape
            or valid.dtype.kind!='b' or not target.any() or target.all()):
        raise ValueError('expected distinct reference and evaluation masks')
    n=len(target)
    if (labels.shape!=(n,2) or labels.dtype.kind not in 'iu'
            or not np.isin(labels,(-1,0,1)).all() or labels[target].any()):
        raise ValueError('use signs for reference pictures only')
    for axis in (owners,keys):
        if len(axis)!=n or any(type(x) is not str or not x.strip() or len(x)>256 for x in axis):
            raise ValueError('one non-empty string per observation')
    if len(set(keys))!=n:
        raise ValueError('picture identity collision')


def _axis_score(grid, rows, gallery, signs, source, conditional, k):
    source_ids=source[gallery]
    pos=signs[source_ids,1]==1
    neg=signs[source_ids,1]==-1
    support=signs[source_ids,0]==1
    backup=conditional and min(np.count_nonzero(pos&support),np.count_nonzero(neg&support))<k
    use=support if conditional and not backup else np.ones(len(gallery),bool)
    masks=((signs[source_ids,0]>0,signs[source_ids,0]<0),(pos&use,neg&use))
    out=np.full((len(rows),2),np.nan)
    for channel,both in enumerate(masks):
        if min(np.count_nonzero(mask) for mask in both)<k:
            continue
        def nearest(mask):
            part=grid[channel][np.ix_(rows,gallery[mask])]
            best=np.partition(part,-k,axis=-1)[:,-k:]
            return np.sort(best,axis=-1).mean(-1,dtype=float)
        out[:,channel]=nearest(both[0])-nearest(both[1])
    return out,bool(backup)


def calibrate(grids, owners, keys, labels, target, valid, weak, strong, *,
              conditioned=False, k=3):
    """Return evaluation margins before and after scaling, plus fold receipts.

    Each component is a pair of finite similarity matrices, one per question.
    Average margins across components, not their reference cutoffs. The cutoff
    for an actor is estimated without that actor even in other people's lookups.
    In conditioned mode, compute the second lookup among examples known to
    satisfy the first property if both bins have at least k items.
    """
    _check_roles(weak,strong)
    if type(k) is not int or k<=0 or type(conditioned) is not bool:
        raise ValueError('invalid neighbour rule')
    target,labels,valid=map(np.asarray,(target,labels,valid))
    owners,keys=tuple(owners),tuple(keys)
    _targets(owners,target,labels,keys,valid)
    n=len(target)
    source=np.flatnonzero(~target)
    grids=tuple(tuple(np.asarray(x) for x in component) for component in grids)
    if not grids or any(len(c)!=2 or any(
            x.shape!=(n,len(source)) or x.dtype.kind!='f' or not np.isfinite(x).all()
            or np.max(np.abs(x))>1.e5 for x in c) for c in grids):
        raise ValueError('expected finite similarities against the reference pictures')
    ids=np.asarray(owners)
    raw=np.full((n,2),np.nan)
    scaled=raw.copy()
    folds=[]
    def pair(values):
        return Vote(*(float(x) if np.isfinite(x) else None for x in values))
    def query(positions,candidates):
        bundles=[_axis_score(grid,positions,candidates,labels,source,conditioned,k)
                 for grid in grids]
        return np.mean([b[0] for b in bundles],axis=0),bundles[0][1]
    for owner in sorted(set(ids[target].tolist())):
        allowed=valid & (ids!=owner) & ~target
        reference=np.flatnonzero(allowed)
        lookup=np.flatnonzero(allowed[source])
        old=[]
        fallbacks=0
        for other in sorted(set(ids[reference].tolist())):
            at=reference[ids[reference]==other]
            u=lookup[ids[source[lookup]]!=other]
            margin,fallback=query(at,u)
            fallbacks+=int(fallback)*len(at)
            old.extend(Example(other,keys[i],pair(score),int(labels[i,0]),int(labels[i,1]))
                       for i,score in zip(at,margin))
        ref=Reference.from_history(weak,strong,owner,old,conditioned=True)
        pos=np.flatnonzero(target & (ids==owner) & valid)
        raw[pos],backup=query(pos,lookup)
        for i in pos:
            signed=ref.convert(owner,weak,strong,pair(raw[i]))
            scaled[i]=[signed.weak,signed.strong]
        folds.append(Fold(owner,tuple(map(int,reference)),tuple(map(int,pos)),ref,
                          fallbacks,backup))
    return raw,scaled,tuple(folds)
