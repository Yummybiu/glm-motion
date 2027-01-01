"""Verify two simultaneous head contacts on exactly one already paid image.

Four statements allow overlap. Rotate output letters independently of the
semantic order. These margins are scores, not calibrated probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import exp, fsum, isfinite, log1p
from region_index import QUESTIONS


CODES = 'ABCD'
# Bits are indexed by the two region names in canonical alphabetical order.
STATES = ('10', '01', '11', '00')
CHOICES = ('仅甲能看清', '仅乙能看清', '甲乙都能看清', '两处都不能确认')


def key(a, b):
    if (type(a) is not str or type(b) is not str or len(a) != 1 or len(b) != 1
            or a == b or a not in CODES or b not in CODES):
        raise ValueError('expected two distinct region codes')
    return ''.join(sorted((a, b)))


def prompts(a, b):
    """The same eight prompts, even if the caller exchanges its targets."""
    pair = key(a, b)
    for order, names in enumerate((pair, pair[::-1])):
        x, y = [QUESTIONS[CODES.index(c)] for c in names]
        head = ('同一只手可以同时接触两处，也可能两只手各碰一处。'
                '只根据这张图判断能看清哪些真实接触，靠近或挡住不能确认。'
                f'甲：{x}。乙：{y}。')
        for shift in range(4):
            ix = tuple((shift + i) % 4 for i in range(4))
            labels = tuple(STATES[j][::-1] if order else STATES[j] for j in ix)
            text = '。'.join(c+'='+CHOICES[j] for c, j in zip(CODES, ix))
            yield pair+str(order)+str(shift), labels, head+text+'。只输出一个选项字母。'


def independent(code):
    """A two-order, non-exclusive control without naming a competing region."""
    if type(code) is not str or len(code) != 1 or code not in CODES:
        raise ValueError('invalid region')
    question = ('只判断指定的接触。即使同时碰到别处也算。仅靠近、遮住或不清楚算否。'
                '能否从这张图看清'+QUESTIONS[CODES.index(code)]+'？')
    for i, labels in enumerate(('A=是。B=否。', 'A=否。B=是。')):
        yield code+str(i), question+labels+'只输出一个选项字母。'


def plan():
    for a, b in combinations(CODES, 2):
        for label, _, q in prompts(a, b):
            yield label, q
    for code in CODES:
        yield from independent(code)


def _joint(a, b):
    return max(a, b)+log1p(exp(-abs(a-b)))


@dataclass(frozen=True)
class Comparison:
    names: str
    scores: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if (type(self.names) is not str or len(self.names) != 2 or
                self.names != key(*self.names) or type(self.scores) is not tuple
                or len(self.scores) != 2 or any(type(row) is not tuple or
                len(row) != 4 or any(type(v) not in (int, float) or
                not -1.e6 <= v <= 1.e6 for v in row) for row in self.scores)):
            raise ValueError('invalid comparison')

    def margins(self, code):
        if type(code) is not str or len(code) != 1 or code not in self.names:
            raise ValueError('contact was not queried')
        j = self.names.index(code)
        return tuple(_joint(t[j], t[2])-_joint(t[1-j], t[3]) for t in self.scores)

    def supports(self, code):
        return min(self.margins(code)) > 0.

    def both(self):
        return all(self.supports(c) for c in self.names) and all(
            t[2] > max(t[0], t[1], t[3]) for t in self.scores)


def decode(a, b, raw, *, shifts=(0, 1, 2, 3)):
    """Input rows contain logits A-E and the index of the vocabulary maximum.

    A row whose top token is outside A-D is unusable, even if all four
    retained logits happen to favor the desired contact.
    """
    if (type(shifts) is not tuple or not shifts or
            not all(type(j) is int and 0 <= j < 4 for j in shifts) or
            tuple(sorted(set(shifts))) != shifts or type(raw) not in (tuple, list)
            or len(raw) != 2*len(shifts)):
        raise ValueError('incomplete or misordered rotation group')
    labels = [states for i, states, _ in prompts(a, b) if int(i[-1]) in shifts]
    rows = []
    valid = True
    for states, row in zip(labels, raw, strict=True):
        if (type(row) not in (list, tuple) or len(row) != 6 or
                any(type(v) not in (float, int) or not -1.e6 <= v <= 1.e6 for v in row)
                or row[-1] < 0 or int(row[-1]) != row[-1]):
            raise ValueError('invalid logit record')
        token = int(row[-1])
        if not 32 <= token < 36:
            valid = False
        elif row[token-32] != max(row[:5]):
            raise ValueError('inconsistent full vocabulary winner')
        rows.append(tuple(row[states.index(s)] for s in STATES))
    n = len(shifts)
    return (Comparison(key(a, b), tuple(
        tuple(fsum(column)/n for column in zip(*rows[j:j+n])) for j in (0, n)))
        if valid else None)


def first_conflict(readings, code):
    """Return one visually plausible runner-up only if the primary never won.

    Mapping keys are already visited integer indices. Nonpositive targets
    never trigger a probe. No change to a tie or a rejected primary.
    """
    if type(code) is not str or len(code) != 1 or code not in CODES:
        raise ValueError('invalid goal')
    j = CODES.index(code)
    candidates = []
    won = False
    for i, row in readings.items():
        if type(i) is not int or i < 0:
            raise ValueError('unexpected image ID')
        if row is None:
            continue
        if (type(row) not in (list, tuple) or len(row) != 4 or
                any(type(v) not in (float, int) or not isfinite(v) for v in row)):
            raise ValueError('invalid rank output')
        rival = max(v for k, v in enumerate(row) if k != j)
        if row[j] > max(0., rival):
            won = True
        if row[j] > 0:
            other = [k for k, v in enumerate(row) if k != j and v == rival]
            candidates.append((row[j], i, other, rival))
    if not candidates or won:
        return None
    best, i, others, rival = max(candidates)
    if (len(others) != 1 or best >= rival or
            sum(t[0] == best for t in candidates) != 1):
        return None
    return i, CODES[others[0]]
