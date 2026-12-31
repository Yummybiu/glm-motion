"""Score many candidate continuations with shared causal prefixes.

A node represents one input token at one path, not its vocabulary ID alone.
No dependency on GLM internals or a particular source of text.
"""
from dataclasses import dataclass
import math
from typing import Hashable


@dataclass(frozen=True)
class Leaf:
    # Positions used to predict the scored suffix, and the corresponding targets.
    rows: tuple[int, ...]
    labels: tuple[int, ...]
    path: tuple[int, ...]


@dataclass(frozen=True)
class Layout:
    ids: tuple[int, ...]
    parents: tuple[int, ...]
    leaves: dict[Hashable, Leaf]
    # Each physical token gets its RoPE coordinates from an independent run.
    axes: tuple[tuple[int, ...], ...]

    def ancestors(self, j):
        if type(j) is not int or not 0 <= j < len(self.ids):
            raise IndexError('bad row')
        out = []
        while j != -1:
            out.append(j)
            j = self.parents[j]
        return out[::-1]

    def visible(self):
        """Dense Boolean SDPA mask. True permits attention, including the diagonal."""
        n = len(self.ids)
        allowed = [[False] * n for _ in range(n)]
        for i in range(n):
            for k in self.ancestors(i):
                allowed[i][k] = True
        return allowed

    def query_rows(self):
        """Project only the last hidden state of each parent of a scored token."""
        return tuple(sorted(set(j for leaf in self.leaves.values() for j in leaf.rows)))

    def bill(self):
        independent = sum(len(v.path) for v in self.leaves.values())
        packed = len(self.ids)
        # These are dot products for dense kernels, not hardware measurements.
        return dict(independent=independent, packed=packed,
                    projected=len(self.query_rows()),
                    labels=sum(len(v.labels) for v in self.leaves.values()),
                    independent_square=sum(len(v.path)**2 for v in self.leaves.values()),
                    packed_square=packed**2,
                    allowed=sum(len(self.ancestors(i)) for i in range(packed)))


def compile_paths(items, *, limit=2048):
    """Each item is (key, prefix + target IDs, number of target IDs, position axes).

    Axes cover all *input* IDs, including teacher-forced answer prefixes but
    excluding the final predicted token. All sequences must share a root. Callers
    must also ensure equal embeddings for each merged token, in particular the
    same visual features at placeholder positions.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('invalid token capacity')
    children, leaves = {}, {}
    ids, parents, axes = [], [], []
    for key, sequence, count, grids in items:
        if key in leaves:
            raise ValueError('duplicate candidate')
        tokens = tuple(sequence)
        if (type(count) is not int or not 1 <= count < len(tokens) or
                any(type(t) is not int or t < 0 for t in tokens)):
            raise ValueError('need a context and nonempty target')
        positional = tuple(tuple(a) for a in grids)
        if (not positional or any(len(a) != len(tokens)-1 or
                any(type(s) is not int or s < 0 for s in a) for a in positional)):
            raise ValueError('invalid position IDs')
        if not axes:
            axes = [[] for _ in positional]
        if len(positional) != len(axes):
            raise ValueError('position rank changed')
        history, prev = [], -1
        for i, word in enumerate(tokens[:-1]):
            edge = (prev, word)
            if edge not in children:
                if i == 0 and ids:
                    raise ValueError('unrelated roots')
                if len(ids) >= limit:
                    raise ValueError('split the workload into smaller trees')
                children[edge] = len(ids)
                ids.append(word)
                parents.append(prev)
                for j, a in enumerate(positional):
                    axes[j].append(a[i])
            prev = children[edge]
            if any(axes[j][prev] != a[i] for j, a in enumerate(positional)):
                raise ValueError('shared prefix changed position')
            history.append(prev)
        leaves[key] = Leaf(tuple(history[-count:]), tokens[-count:], tuple(history))
    if not leaves:
        raise ValueError('empty tree')
    return Layout(tuple(ids), tuple(parents), leaves, tuple(tuple(a) for a in axes))


def targets(layout):
    """Unique projected row indices for each scored suffix, in autoregressive order."""
    loc = {v: i for i, v in enumerate(layout.query_rows())}
    return {k: (tuple(loc[j] for j in v.rows), v.labels) for k, v in layout.leaves.items()}


def log_likelihoods(logits, layout):
    """Gather teacher-forced scores. logits has shape [batch, projected rows, vocabulary]."""
    import torch
    if (logits.ndim != 3 or len(layout.query_rows()) != logits.shape[1] or
            logits.shape[0] == 0 or logits.shape[2] == 0 or not logits.is_floating_point()):
        raise ValueError('unexpected projected logits')
    picks = targets(layout)
    rows, ids, widths = [], [], []
    for r, v in picks.values():
        rows.extend(r)
        ids.extend(v)
        widths.append(len(r))
    if max(ids) >= logits.shape[-1]:
        raise ValueError('token is outside the vocabulary')
    z = logits.float()
    normalizer = torch.logsumexp(z, dim=-1)
    wanted = z[:, rows, ids] - normalizer[:, rows]
    if not torch.isfinite(wanted).all():
        raise ValueError('non-finite probability')
    return dict(zip(picks, torch.split(wanted, widths, dim=-1)))


def difference(left, right, *, reduction='mean'):
    """A log ratio or a length-normalized ranking score. Neither is a probability."""
    calc = {'sum': math.fsum, 'mean': lambda s: math.fsum(s)/len(s), 'first': lambda s: s[0]}
    if reduction not in calc:
        raise ValueError('bad reduction')
    a, b = list(left), list(right)
    if not a or not b or any(type(v) not in (float, int) or not math.isfinite(v) for v in a+b):
        raise ValueError('invalid token scores')
    return calc[reduction](a) - calc[reduction](b)
