from itertools import product
from random import Random
import unittest

from anchor_envelope import bound_anchor, Envelope, Probe


def brute(h, tick, action, clock, proposal, tolerance, minimum):
    slots = [j for j, v in enumerate(h) if not v] + ([-1] if not action else [])
    marks = {}
    durations = []
    for bits in product((-1, 1), repeat=len(slots)):
        fill = dict(zip(slots, bits))
        states = [fill.get(j, v) for j, v in enumerate(h)]
        marks[bits] = False
        if fill.get(-1, action) < 0 or states[tick] > 0:
            continue
        left = [j for j in range(tick) if states[j] > 0]
        right = [j for j in range(tick+1, len(h)) if states[j] > 0]
        if not left or not right:
            continue
        a, b = max(left), min(right)
        if proposal is not None:
            u, v, w, x = proposal
            if 1 in states[v:w+1]:
                continue
            l, r = (clock[u]+clock[v])/2, (clock[w]+clock[x])/2
            if not (clock[a]-tolerance <= l <= clock[a+1]+tolerance and
                    clock[b-1]-tolerance <= r <= clock[b]+tolerance):
                continue
        durations.append(clock[b-1]-clock[a+1])
        marks[bits] = durations[-1] >= minimum

    def verdict(values):
        subset = set(values)
        return 'maybe' if len(subset) == 2 else ('sure' if True in subset else 'no')

    probes = []
    for i, j in enumerate(slots):
        if any(marks[bits] != marks[bits[:i]+(-bits[i],)+bits[i+1:]] for bits in marks):
            neg, pos = (verdict(ok for bits, ok in marks.items() if bits[i] == v)
                        for v in (-1, 1))
            probes.append(Probe('action' if j == -1 else 'grip', tick if j == -1 else j, neg, pos))
    span = (min(durations), max(durations)) if durations else None
    return verdict(marks.values()), span, set(probes)


class TestAnchorEnvelope(unittest.TestCase):
    def compare(self, h, tick, action, clock, proposal, tolerance, minimum):
        out = bound_anchor(h, tick, action, clock=clock, proposal=proposal, tolerance=tolerance, minimum=minimum)
        self.assertEqual(len(set(out.probes)), len(out.probes))
        self.assertEqual((out.verdict, out.sampled_span, set(out.probes)),
                         brute(h, tick, action, clock, proposal, tolerance, minimum),
                         (h, tick, action, clock, proposal, tolerance, minimum))

    def test_examples(self):
        h = [1, -1, 0, -1, -1, 1]
        self.assertEqual(bound_anchor(h, 3), Envelope('sure', (1, 3), ()))
        self.assertEqual(bound_anchor(h, 3, minimum=2),
                         Envelope('maybe', (1, 3), (Probe('grip', 2, 'sure', 'no'),)))
        self.assertEqual(bound_anchor(h, 3, proposal=(0, 1, 4, 5), tolerance=5).verdict, 'maybe')
        self.assertEqual(bound_anchor(h, 3, action=0).probes, (Probe('action', 3, 'no', 'sure'),))
        self.assertEqual(bound_anchor([1, 0, 1], 1, action=0).probes,
                         (Probe('grip', 1, 'maybe', 'no'), Probe('action', 1, 'no', 'maybe')))
        self.assertEqual(bound_anchor([1, -1, -1], 1).verdict, 'no')
        self.assertEqual(bound_anchor([1, -1, 1], 1, minimum=1), Envelope('no', (0, 0), ()))
        self.assertEqual(bound_anchor(h, 0, 1).verdict, 'no')

    def test_exhaustive_five(self):
        for h in product((-1, 0, 1), repeat=5):
            for mask, act, limit in product((None, (0, 1, 3, 4), (1, 2, 2, 3)), (0, 1), (0, 6)):
                self.compare(h, 2, act, [0, 2, 7, 9, 18], mask, 1, limit)

    def test_irregular(self):
        rng = Random(541)
        for _ in range(600):
            n = rng.randrange(3, 12)
            h = rng.choices([-1, 0, 0, 1], k=n)
            clock = sorted(rng.sample(range(43), n))
            t = rng.randrange(1, n-1)
            lo, hi = rng.randint(1, t), rng.randint(t, n-2)
            mask = (rng.randrange(lo), lo, hi, rng.randrange(hi+1, n))
            self.compare(h, t, rng.choice((-1, 0, 1, 1)), clock, rng.choice([None, mask]),
                         rng.randrange(10), rng.randrange(23))

    def test_long_uncertain_gap(self):
        h = [1] + [0]*20000 + [-1] + [0]*12000 + [1]
        out = bound_anchor(h, 20001, minimum=3)
        self.assertEqual((out.verdict, out.sampled_span), ('maybe', (0, 32000)))
        self.assertEqual(len(out.probes), 6)

    def test_reject(self):
        for kwargs in (dict(clock=[1, 1, 2]), dict(clock=[1]), dict(tolerance=-1),
                       dict(proposal=(0, 2, 2, 3)), dict(action=True), dict(minimum=1.5)):
            with self.assertRaises(ValueError):
                bound_anchor([1, -1, 1], 1, **kwargs)
        with self.assertRaises(ValueError):
            bound_anchor([1, False, -1], 0)
        with self.assertRaises(ValueError):
            bound_anchor([0], 1)
