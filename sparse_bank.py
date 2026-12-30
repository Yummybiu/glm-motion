"""Read selected rows without changing the source batch shape.

This is a planner, not an image classifier. Callers supply a shortlist of
global, zero-based view indices. Source batches may have different sizes.
Within each size class the final group is padded by repeating its own last
view; padded outputs must never enter the returned result set.
"""
from dataclasses import dataclass
from collections import defaultdict
from visual_bank import Layout


@dataclass(frozen=True)
class Group:
    # Offsets refer to the ordered stream of images, never to display frames.
    indices: tuple
    useful: int

    def __post_init__(self):
        if (type(self.indices) is not tuple or not 1 <= len(self.indices) <= 16 or
                type(self.useful) is not int or not 1 <= self.useful <= len(self.indices) or
                any(type(i) is not int or i < 0 for i in self.indices) or
                tuple(sorted(set(self.indices))) != self.indices[:self.useful] or
                any(i != self.indices[self.useful-1] for i in self.indices[self.useful:])):
            raise ValueError('invalid group or padding')

    @property
    def selected(self):
        return self.indices[:self.useful]


def plan(layouts, requested):
    """Validate the entire request before reading any block. Accept no duplicate indices."""
    layouts = tuple(layouts)
    keys = tuple(requested)
    if any(not isinstance(x, Layout) for x in layouts):
        raise ValueError('expected a sequence of visual layouts')
    if len({(x.producer, x.side) for x in layouts}) > 1:
        raise ValueError('one producer and one image size per plan')
    total = sum(len(x.pixels) for x in layouts)
    if (any(type(i) is not int or not 0 <= i < total for i in keys) or
            len(set(keys)) != len(keys)):
        raise ValueError('expected unique in-range integer view indices')
    selected = set(keys)
    by_count = defaultdict(list)
    offset = 0
    blocks = []
    for j, layout in enumerate(layouts):
        n = len(layout.pixels)
        positions = [i for i in range(offset, offset+n) if i in selected]
        if positions:
            blocks.append(j)
            by_count[n].extend(positions)
        offset += n
    groups = []
    for n, items in by_count.items():
        for i in range(0, len(items), n):
            raw = items[i:i+n]
            groups.append(Group(tuple(raw + [raw[-1]] * (n-len(raw))), len(raw)))
    return tuple(blocks), tuple(groups)


def cost(layouts, requested):
    layouts = tuple(layouts)
    blocks, groups = plan(layouts, requested)
    n = sum(g.useful for g in groups)
    rows = sum(len(layouts[j].pixels) for j in blocks)
    charged = sum(len(g.indices) for g in groups)
    return dict(requested=n, source_blocks=len(blocks), rows_read=rows,
                batches=len(groups), model_rows=charged, padding=charged-n)


def stream(layouts, requested, load):
    """Yield (group, new layout, row tuple). Validate the binding of every loaded block.

    load receives (block number, original layout), returns (observed layout,
    sequence of checked rows). Only the final output rows of each group may
    be padding. At most one partial group per size class remains buffered.
    """
    layouts = tuple(layouts)
    keys = tuple(requested)
    blocks, groups = plan(layouts, keys)
    if not groups:
        return
    offsets = []
    first = 0
    for layout in layouts:
        offsets.append(first)
        first += len(layout.pixels)
    left = set(keys)
    by_first = {g.indices[0]: g for g in groups}
    pending = defaultdict(list)
    for j in blocks:
        original = layouts[j]
        n = len(original.pixels)
        actual, values = load(j, original)
        if actual != original or len(values) != n:
            raise ValueError('incomplete or reordered source block')
        carry = pending[n]
        for t, digest in enumerate(original.pixels):
            i = t + offsets[j]
            if i not in left:
                continue
            left.remove(i)
            carry.append((i, digest, values[t]))
            group = by_first[carry[0][0]]
            if len(carry) == group.useful:
                if tuple(v[0] for v in carry) != group.selected:
                    raise ValueError('stream order changed')
                padded = carry + [carry[-1]] * (n-len(carry))
                layout = Layout(original.producer, original.side, tuple(v[1] for v in padded))
                yield group, layout, tuple(v[2] for v in padded)
                carry.clear()
    if left or any(pending.values()):
        raise ValueError('incomplete selection')
