"""Two visible states vs their conjunction. No fitted calibration on test questions."""
import numpy as np
from moment_pair import STATES
from moment_grade import CELLS, SWITCHES, grade

BASIS = np.asarray([(1.,a,b,a*b) for a,b in STATES])
if not np.array_equal(BASIS.T @ BASIS,4*np.eye(4)):
    raise RuntimeError('invalid state basis')


def decompose(matrix):
    """The columns are HH, HF, FH, FF; H means held, F means free.

    Each row can be reconstructed by multiplying its coefficients by BASIS.T.
    A swap of the images swaps the two individual coefficients only.
    """
    t=np.asarray(matrix)
    if t.ndim!=2 or t.shape[1]!=4 or t.dtype.kind not in 'fiu' or np.isinf(t).any():
        raise ValueError('expected rows of four contrasts')
    if np.max(np.abs(t[np.isfinite(t)]),initial=0)>1.e7:
        raise ValueError('unstable margin')
    return (t.astype(float) @ BASIS)*.25


def separate(matrix):
    """Decode the two physical sides, without a prior on the other pairs."""
    d=decompose(matrix)
    return d[:,1:3].copy()


def contrast_rows(matrix):
    """Return exact-one and four status scores using only those two main effects."""
    u=separate(matrix)
    x,y=u[:,0],u[:,1]
    xor=np.abs(x-y)-np.abs(x+y)
    return np.column_stack((xor,u@BASIS[:,1:3].T))


def residual(rows):
    """Diagnostic only. Removing option offsets can encode test set balance."""
    t=np.asarray(rows)
    if (t.shape!=(4,5) or t.dtype.kind not in 'fiu' or np.isinf(t).any()
            or np.max(np.abs(t[np.isfinite(t)]),initial=0)>1.e7):
        raise ValueError('four complete or explicitly missing rows required')
    return t-t.mean(0)


def examine(labels,rows):
    """Count flips of the intended decision and changes to an unrelated side.

    Opportunities need both labels on the changed side to be known, unique
    and different. Exact-one also requires the other side to be known.
    """
    # Reuse the evaluation contract. Missing labels cannot count as hits.
    base=grade(labels,rows)
    t=np.asarray(rows,dtype=float)
    u=decompose(t[:,1:])
    y=np.asarray(labels)
    r=contrast_rows(t[:,1:])
    x=np.stack((t[:,0],-u[:,3],r[:,0]),1)
    target=base['target']
    out={}
    for col,name in enumerate(('binary','interaction','separate')):
        z=x[:,col]
        seen=np.isfinite(z)
        ok=(np.sign(z)==target)&(np.asarray(target)!=0)&seen
        cond=[s for s,(i,j) in enumerate(SWITCHES) if target[i]*target[j]==-1]
        higher={s:(z[j]-z[i])*target[j] for s,(i,j) in enumerate(SWITCHES) if s in cond}
        success=[s for s,v in higher.items()if v>0]
        out[name]=dict(positive=int((z>0).sum()),negative=int((z<0).sum()),
            hits=int(ok.sum()),all=int(ok.all()),switches=len(cond),
            tied=sum(int(v==0) for v in higher.values()),better=len(success),
            better_early=sum(s>=2 for s in success),better_late=sum(s<2 for s in success),
            direction4=int(len(success)==4),h=sum(target[i]>0 and bool(ok[i])for i in range(4)),
            f=sum(target[i]<0 and bool(ok[i])for i in range(4)))
    for k,name in enumerate(('early','late')):
        real=y[np.asarray(CELLS)[:,k]]
        score=u[:,1+k]
        hit=(np.sign(score)==real)&(real!=0)
        fixed=SWITCHES[:2] if k==0 else SWITCHES[2:]
        swapped=SWITCHES[2:] if k==0 else SWITCHES[:2]
        s=[(i,j)for i,j in swapped if real[i]*real[j]==-1]
        p=[(i,j)for i,j in fixed if real[i]!=0]
        out[name]=dict(known=int((real!=0).sum()),correct=int(hit.sum()),
            trials=len(s),moves=sum(int((score[j]-score[i])*real[j]>0)for i,j in s),
            tie=sum(int(score[j]==score[i]) for i,j in s),
            fixed=len(p),reverses=sum(int(score[i]*score[j]<0)for i,j in p))
    for k,v in (('native',t),('linear',r),('center',residual(t))):
        score=grade(labels,v)
        out[k]=dict(xor=sum(score['right']),xor4=int(score['xor4']),cat=sum(score['got']),
                    class4=int(score['class4']),find4=int(score['find4']),find2=int(score['find2']),
                    abstain=sum(a<0 for a in score['pick']),offers=sum(a>=0 for a in score['pick']),
                    right=sum(score['correct']))
    return out


def _label(pair):
    return STATES.index(tuple(pair)) if tuple(pair) in STATES else -1


def _bounds(rows,labels):
    pos=rows[labels>0]
    neg=rows[labels<0]
    if min(len(pos),len(neg))==0:
        raise ValueError('incomplete historical reference')
    high=np.median(pos)
    low=np.median(neg)
    return (high+low)*.5,high-low


class PairReference:
    """Summarize a fixed out-of-person reference for one frozen readout.

    Each prior has four known states, once each, and a consistent reader.
    Inference accepts a single observed pair or an arbitrary number of them.
    Image IDs refer to the unmodified contents, not a row number.
    """
    def __init__(self, examples, *, exclude, target_ids):
        if not isinstance(exclude,str) or not exclude:
            raise ValueError('identify the person being evaluated')
        blocked=set(target_ids)
        if not blocked or any(type(k) is not str or not k for k in blocked):
            raise ValueError('supply the held-out image set')
        used=set()
        data=[]
        keys=[]
        people=set()
        for person,ids,labels,scores in examples:
            if type(person) is not str or not person:
                raise ValueError('invalid owner')
            if person==exclude:
                continue
            if (len(ids)!=4 or any(type(i) is not str or not i for i in ids) or
                    len(set(ids))!=4 or set(ids)&blocked):
                raise ValueError('missing or shared reference picture')
            a=np.asarray(scores)
            y=np.asarray(labels)
            if (a.shape!=(4,5) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or
                    np.abs(a.astype(float)).max()>1.e7 or y.shape!=(4,) or y.dtype.kind not in 'iuf'):
                raise ValueError('expected complete grouped references')
            ordered=[_label((y[i],y[j])) for i,j in CELLS]
            if sorted(ordered)!=list(range(4)) or tuple(ids) in used:
                raise ValueError('need distinct complete contrasts')
            used.add(tuple(ids))
            people.add(person)
            data.append(a.astype(float))
            keys.extend(ordered)
        if not data:
            raise ValueError('empty history')
        x=np.concatenate(data)
        k=np.asarray(keys)
        q=BASIS[k]
        self.groups=len(data)
        self.people=tuple(sorted(people))
        self.every=x.mean(0)
        self.center,self.scale=np.array([_bounds(x[:,0],-q[:,3])]+[
            _bounds(x[:,i+1],np.where(k==i,1,-1)) for i in range(4)]).T
        raw=separate(x[:,1:])
        self.individual,self.gap=np.array([_bounds(raw[:,i],q[:,i+1]) for i in (0,1)]).T

    def apply(self,rows,*,mode='center'):
        t=np.asarray(rows)
        if (t.ndim!=2 or t.shape[1]!=5 or t.dtype.kind not in 'iuf' or np.isinf(t).any()
                or np.max(np.abs(t.astype(float)[np.isfinite(t)]),initial=0)>1.e7):
            raise ValueError('bad pair scores')
        if mode=='mean':
            return t-self.every
        if mode=='independent':
            u=separate(t[:,1:])-self.individual
            u[:,self.gap<=0]=np.nan
            r=u@BASIS[:,1:3].T
            return contrast_rows(r)
        if mode not in ('center','scale'):
            raise ValueError('unknown calibration')
        z=t-self.center
        z[:,self.scale<=0]=np.nan
        if mode=='scale':
            z=z/np.where(self.scale>0,self.scale,1.)
        return z


def submit(labels,rows):
    """Rank the four pairs for each target, then require confirmation at the winner."""
    v=grade(labels,rows)
    pick=np.array(v['pick'])
    actual=np.array(v['truth'])
    cls=np.array(v['read'])
    wanted=np.arange(len(pick))
    issued=(pick>=0)&(cls[pick]==wanted)
    hit=issued&(actual[pick]==wanted)
    missed=issued&(actual[pick]<0)
    if not np.all(~hit|np.array(v['correct'])):
        raise AssertionError('confirmation cannot improve a fixed rank')
    return dict(selected=np.where(issued,pick,-1).tolist(),n=int(issued.sum()),
                hit=int(hit.sum()),unknown=int(missed.sum()),
                wrong=int(issued.sum()-hit.sum()-missed.sum()),both=bool(hit[1:3].all()),
                full=bool(hit.all()))
