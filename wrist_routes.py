"""Trace image identity in a two-view GLM-4.6V-Flash decision.

The original, unmasked prompt and a causal reference use identical IDs.
Each intervention edits only visibility between specific sequence positions.
Single-owner offline experiments only. No weights or global settings change.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import numpy as np

from wrist_pair import BINARY, INTRO, REQUESTS, prompts

NATIVE = ('base', 'numbered', 'marked', 'reversed_mark')
ROUTES = ('causal', 'no_other', 'no_target', 'after', 'last', 'early',
          'middle', 'late', 'quarter', 'sixteenth')


def question(style, target, order):
    """Return user content with the two placeholders in presentation order."""
    if (style not in NATIVE or type(target) is not int or target not in (0, 1)
            or type(order) is not int or order not in (0, 1)):
        raise ValueError('bad prompt parameters')
    body = dict(prompts(True))['hold'+str(target)+str(order)]
    if style == 'base':
        return [dict(type='image'), dict(type='image'), dict(type='text', text=body)]
    content = []
    for i, index in enumerate(('一', '二')):
        note = '第'+index+'张照片。'
        if style != 'numbered':
            active = (i == target) == (style == 'marked')
            note += '这是要判断的目标。' if active else '这是对照。'
        content.extend([dict(type='text',text=note), dict(type='image')])
    if style != 'numbered':
        body = (INTRO + '只判断注明为目标的照片。对照不能替代目标。以下说法成立吗？'
                + REQUESTS['hold'] + BINARY[order] + '看不清选否。只输出一个字母。')
    content.append(dict(type='text',text=body))
    return content


@dataclass(frozen=True)
class Layout:
    length: int
    left: int
    right: int
    span: int = 100

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.length,self.left,self.right,self.span))
                or self.span != 100 or not 1 <= self.left < self.left+self.span < self.right
                or not self.right+self.span < self.length <= 2048):
            raise ValueError('expected two separate GLM image blocks before the question')

    @classmethod
    def parse(cls, seq, image_id):
        if type(image_id) is not int or not isinstance(seq,(tuple,list)):
            raise ValueError('expected literal token IDs')
        if any(type(x) is not int or x < 0 for x in seq):
            raise ValueError('invalid token ID')
        pos = [i for i,x in enumerate(seq) if x==image_id]
        if len(pos)!=200 or seq[-1]!=151361:
            raise ValueError('check template or visual resolution')
        a,b = pos[0],pos[100]
        if pos != [*range(a,a+100), *range(b,b+100)]:
            raise ValueError('expected two contiguous blocks')
        return cls(len(seq),a,b)

    def cut(self, target, mode):
        if type(target) is not int or target not in (0,1) or mode not in ROUTES:
            raise ValueError('bad target or route')
        start = (self.left,self.right)[target if mode == 'no_target' else 1-target]
        end = start + self.span
        query = self.right+self.span if mode=='after' else self.length-1 if mode=='last' else end
        penalty = {'quarter':-math.log(4.), 'sixteenth':-math.log(16.)}.get(mode,-math.inf)
        return query,start,end,penalty

    def matrices(self, target, mode):
        """Standard lower triangle and the exact edited additive attention bias."""
        q,a,b,penalty = self.cut(target,mode)
        ref = np.triu(np.full((self.length,self.length), -np.inf, dtype=np.float32), k=1)
        edit = ref.copy()
        if mode!='causal':
            edit[q:,a:b] += penalty
        return ref,edit


def window(mode):
    if mode not in ROUTES:
        raise ValueError('unknown intervention')
    return {'early':range(10), 'middle':range(10,30), 'late':range(30,40)}.get(mode,range(40))


@contextmanager
def route(layers, original, edited, mode):
    """Set explicit masks on GLM decoder layers for exactly one full prefill."""
    if len(layers)!=40 or len({id(v) for v in layers})!=40:
        raise ValueError('GLM-4.6V-Flash decoder required')
    apply = window(mode)
    handles = []
    fired = []
    def hook(i):
        def set_mask(_layer, args, kwargs):
            tensor = original if i not in apply else edited
            if (not args or args[0].ndim!=3 or tensor.ndim!=4
                    or tuple(tensor.shape[-2:])!=(args[0].shape[1],)*2
                    or tensor.shape[0] not in (1,args[0].shape[0]) or tensor.shape[1]!=1
                    or tensor.dtype!=args[0].dtype or tensor.device!=args[0].device
                    or kwargs.get('past_key_values') is not None
                    or kwargs.get('use_cache') or i!=len(fired)):
                raise ValueError('unbatched, packed, reused, or incompatible forward')
            fired.append(i)
            return args, dict(kwargs,attention_mask=tensor)
        return set_mask
    try:
        for i,layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(hook(i), with_kwargs=True))
        yield
        if fired!=list(range(40)):
            raise ValueError('missing decoder layer')
    finally:
        for handle in reversed(handles):
            handle.remove()
