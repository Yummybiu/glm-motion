"""Independent tests of two observed instants, without inferring the time in between."""
from dataclasses import dataclass
from contextlib import contextmanager
import math
import numpy as np
from wrist_routes import Layout
from wrist_pair import BINARY, INTRO, REQUESTS

STATES = ((1,1),(1,-1),(-1,1),(-1,-1))
ORDER = (0,2,1,3)
MODES = ('bare','pad','causal','split','local','relay','drop1','drop2')
BRIEF = '请先判断这一张的握持状态。握持指'+REQUESTS['hold']+'\n\n'
LETTERS = 'ABCD'


def options(version):
    if type(version) is not int or version not in range(6):
        raise ValueError('expected two binary then four joint versions')
    if version < 2:
        return (0,1) if version==0 else (1,0)  # yes: exactly one
    return tuple((j+version-2)%4 for j in range(4))


def content(padded,version):
    if type(padded) is not bool:
        raise ValueError('specify the local prompts')
    opts=options(version)
    prefix=INTRO+'握持指'+REQUESTS['hold']
    if version<2:
        question='两张照片中，是否恰好只有一张显示握持，另一张没有握持？'+BINARY[version]
    else:
        def state(sign):
            return '握持' if sign==1 else '未握持'
        answers=''.join(LETTERS[j]+'=第一张'+state(STATES[k][0])+'，第二张'+state(STATES[k][1])+'。'
                        for j,k in enumerate(opts))
        question='哪一项分别描述两张照片的握持状态？'+answers
    body=prefix+question+'看不清的那张按未握持判断。只输出一个字母。'
    items=[]
    for _ in range(2):
        items.append(dict(type='image'))
        if padded:
            items.append(dict(type='text',text=BRIEF))
    return items+[dict(type='text',text=body)]


@dataclass(frozen=True)
class Blocks:
    images: Layout
    end: int

    def __post_init__(self):
        g=self.images
        if not isinstance(g,Layout) or type(self.end) is not int or not g.right+g.span<self.end<g.length-1:
            raise ValueError('question boundary must follow both visual blocks')

    @classmethod
    def locate(cls,ids,image_id,delimiter):
        g=Layout.parse(ids,image_id)
        if not isinstance(delimiter,(tuple,list)) or not delimiter:
            raise ValueError('require the two matching local text runs')
        ends=[]
        for i in (g.left,g.right):
            first=i+g.span
            match=[j+len(delimiter) for j in range(first,first+5) if ids[j:j+len(delimiter)]==list(delimiter)]
            if len(match)!=1:
                raise ValueError('the local prompt changed tokenization')
            ends.append(match[0])
        if ends[0]!=g.right-1:
            raise ValueError('second image must start immediately after the first caption')
        return cls(g,ends[1])

    def matrices(self,mode):
        if mode not in MODES[2:]:
            raise ValueError('native modes use native masks')
        g=self.images
        ref=np.triu(np.full((g.length,g.length),-np.inf,dtype=np.float32),k=1)
        edit=ref.copy()
        if mode in ('split','relay'):
            edit[g.right-1:self.end,g.left:g.right-1]=-np.inf
        if mode in ('local','relay'):
            for start in (g.left,g.right):
                edit[self.end:,start:start+g.span]=-np.inf
        if mode in ('drop1','drop2'):
            start=g.left if mode=='drop1' else g.right
            edit[start+g.span:,start:start+g.span]=-np.inf
        return ref,edit


@contextmanager
def restrict(layers,masks,mode):
    """Exclusive unbatched-template prefill on a private 40-layer decoder."""
    if len(layers)!=40 or len({id(t) for t in layers})!=40 or mode not in MODES[2:] or len(masks)!=2:
        raise ValueError('unexpected model, mask pair or mode')
    limit=40 if mode in ('drop1','drop2') else 30
    fired=[]
    handles=[]
    def attach(i):
        def edit(_layer,args,kwargs):
            m=masks[int(i<limit)]
            if (not args or args[0].ndim!=3 or tuple(m.shape)!=(1,1,args[0].shape[1],args[0].shape[1])
                    or m.dtype!=args[0].dtype or m.device!=args[0].device
                    or kwargs.get('past_key_values') is not None or kwargs.get('use_cache') or i!=len(fired)):
                raise ValueError('incompatible prefill')
            fired.append(i)
            return args,dict(kwargs,attention_mask=m)
        return edit
    try:
        for i,layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(attach(i),with_kwargs=True))
        yield
        if len(fired)!=40:
            raise ValueError('incomplete read')
    finally:
        for handle in handles:
            handle.remove()


def align(votes,*,swap=False):
    """Map two binary and four cyclic options back to the same physical pair.

    Last column is the highest-scoring token ID in the full vocabulary.
    All answer versions must have legal top tokens. Returns a signed
    exactly-one margin and four centered assignment scores.
    """
    z=np.asarray(votes)
    if type(swap) is not bool or z.ndim!=3 or z.shape[1:]!=(6,5) or z.dtype.kind not in 'fiu' or not np.isfinite(z).all():
        raise ValueError('expected six complete rows per pair')
    z=z.astype(float)
    if (np.max(np.abs(z[:,:,:4]),initial=0.)>1.e6 or (z[:,:,4]<0).any() or
            (z[:,:,4]!=np.floor(z[:,:,4])).any() or (z[:,:,4]>=2**31).any()):
        raise ValueError('invalid token ID or extreme score')
    binary=np.zeros(len(z))
    vector=np.zeros((len(z),4))
    for k in range(6):
        opts=options(k)
        n=len(opts)
        col=z[:,k,4].astype(np.int64)-32
        a=z[:,k,:n]
        good=(col>=0)&(col<n)
        if np.any(a[good,col[good]]!=a[good].max(1)):
            raise ValueError('top token inconsistent with scores')
        if k<2:
            binary+=.5*(a[:,opts.index(0)]-a[:,opts.index(1)])
            binary[~good]=np.nan
        else:
            vector[:,opts]+= .25*(a-a.mean(1,keepdims=True))
            vector[~good,:]=np.nan
    return binary,vector[:,ORDER] if swap else vector


def superpose(first,second):
    """Combine two separate signed observations for the same two questions."""
    if any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>1e6 for x in (first,second)):
        raise ValueError('expected finite signed readings')
    yes=max(min(first,-second),min(-first,second))
    no=max(min(first,second),min(-first,-second))
    return yes-no,tuple(min(a*first,b*second)for a,b in STATES)
