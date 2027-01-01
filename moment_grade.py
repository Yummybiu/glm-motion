"""Factor the effects of acquiring, reading and retrieving evidence from four pictures.

Rows have a fixed physical order (a,c), (a,d), (b,c), (b,d). The reader is never
given these indices. An evaluation unit is one real candidate, not four trials.
"""
import numpy as np
from moment_pair import ORDER, STATES, superpose

CELLS = ((0,2),(0,3),(1,2),(1,3))
SWITCHES = ((0,1),(2,3),(0,2),(1,3))
REMAP = (0,1,3,2,4)


def pair_rows(pictures, scores, *, direction='both', drop=None):
    """Align cache keys sorted by content to physical earlier/later roles.

    scores[(first,second)][mode,reverse] is already decoded into *key* order.
    Dropping one physical role needs opposite slot masks on reversed displays.
    """
    if len(pictures)!=4 or len(set(pictures))!=4:
        raise ValueError('four different picture keys required')
    if direction not in ('both','early','late') or drop not in (None,'early','late'):
        raise ValueError('unknown orientation or missing role')
    dirs=(0,1) if direction=='both' else (int(direction=='late'),)
    def row(mode, i,j):
        a,b=pictures[i],pictures[j]
        key=(min(a,b),max(a,b))
        reverse=int(a>b)
        reads=[]
        for d in dirs:
            name=mode if drop is None else 'drop'+str(1+((drop=='late')^d))
            v=np.asarray(scores[key][name,d^reverse],dtype=float)
            if v.shape!=(5,) or np.isinf(v).any():
                raise ValueError('invalid joint scores')
            reads.append(v[list(REMAP)] if reverse else v)
        return np.mean(reads,axis=0)
    def ordered(mode):
        return np.stack([row(mode,i,j) for i,j in CELLS])
    return ordered


def independent(values, *, total=False):
    """Exactly-one and four target scores without using any LLM pair call."""
    if len(values)!=4 or type(total) is not bool:
        raise ValueError('need four finite signed observations')
    out=[]
    for i,j in CELLS:
        a,b=values[i],values[j]
        xor,z=superpose(a,b)
        if total:
            z=tuple(a*u+b*v for u,v in STATES)
        out.append((xor,*z))
    return np.array(out,dtype=float)


def unique(a):
    """One independent choice per row, requiring a *complete* comparison."""
    valid=np.isfinite(a).all(1)&((a==np.max(a,axis=1,keepdims=True)).sum(1)==1)
    return np.where(valid,np.argmax(a,axis=1),-1)


def grade(labels, rows):
    """Unknown labels never count as right. Return per-cell evidence for pairing."""
    y=np.asarray(labels)
    t=np.asarray(rows)
    if (y.shape!=(4,) or y.dtype.kind not in 'if' or not np.isin(y,(-1,0,1)).all()
            or t.shape!=(4,5) or t.dtype.kind not in 'fiu' or np.isinf(t).any()):
        raise ValueError('expected four ternary labels and four complete decisions')
    keys=[(int(y[i]),int(y[j])) for i,j in CELLS]
    truth=np.array([STATES.index(x) if x in STATES else -1 for x in keys])
    answer=np.where(np.isnan(t[:,0]),0,np.sign(t[:,0])).astype(int)
    target=np.array([-a*b for a,b in keys])
    known=truth>=0
    right=known&(answer==target)
    read=unique(t[:,1:])
    got=known&(read==truth)
    pick=unique(t[:,1:].T)
    value=np.where(pick<0,-1,truth[pick])
    correct=value==np.arange(4)
    can=np.array([j in truth for j in range(4)])
    switch=np.array([target[i]*target[j]==-1 for i,j in SWITCHES])
    two=switch&np.array([right[i] and right[j] for i,j in SWITCHES])
    return dict(truth=truth.tolist(),known=known.tolist(),target=target.tolist(),
            answer=answer.tolist(),right=right.tolist(),read=read.tolist(),got=got.tolist(),
            switch=switch.tolist(),two=two.tolist(),pick=pick.tolist(),value=value.tolist(),
            can=can.tolist(),correct=correct.tolist(),xor4=bool(right.all()),
            class4=bool(got.all()),find4=bool(correct.all()),find2=bool(correct[1:3].all()),
            possible4=bool(can.all()),possible2=bool(can[1:3].all()))
