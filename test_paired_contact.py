from unittest import TestCase
from itertools import combinations
from math import log, exp
import paired_contact as p


def rows_for(a, b, values):
    out = []
    for label, states, _ in p.prompts(a, b):
        value = values[int(label[2])]
        u = [value[p.STATES.index(k)] for k in states]
        out.append([*u, -10., 32+u.index(max(u))])
    return out


class ContactClaims(TestCase):
    def test_orders(self):
        order = list(p.plan())
        self.assertEqual(len(order), 56)
        self.assertEqual(len({t for t, _ in order}), 56)
        self.assertEqual(len({q for _, q in order}), 56)
        for a,b in combinations(p.CODES, 2):
            prompts = list(p.prompts(a,b))
            self.assertEqual(prompts, list(p.prompts(b,a)))
            for turn in (0,1):
                for i in range(4):
                    self.assertEqual({q[1][i] for q in prompts[turn*4:turn*4+4]}, set(p.STATES))

    def test_joint(self):
        scores = [(0., 1., 9., 2.)]*2
        a = p.decode('B','A',rows_for('B','A',scores))
        self.assertEqual(a.scores, tuple(scores))
        self.assertTrue(a.both())
        for c in 'AB':
            self.assertTrue(a.supports(c))
        with self.assertRaises(ValueError):
            a.margins('D')

    def test_two_distinct_answers(self):
        values = [(9., 0., 0., 0.)]*2
        raw = rows_for('D','C',values)
        a = p.decode('C','D',raw)
        self.assertTrue(a.supports('C'))
        self.assertFalse(a.supports('D'))
        self.assertAlmostEqual(a.margins('C')[0], log((1+exp(9))/2))
        self.assertFalse(a.both())
        self.assertEqual(a,p.decode('D','C',[raw[j]for j in (0,2,4,6)],shifts=(0,2)))

    def test_no_contact(self):
        for v in [(0.,0.,0.,8.),(1.,1.,1.,1.)]:
            a = p.decode('A','D',rows_for('A','D',[v]*2))
            self.assertFalse(a.supports('A') or a.supports('D') or a.both())

    def test_two_physical_orders(self):
        values = [(0., 0., 8., 1.),(8., 1., 0., 2.)]
        a = p.decode('C','D',rows_for('C','D',values))
        self.assertFalse(a.both())
        self.assertTrue(a.supports('C'))
        self.assertFalse(a.supports('D'))

    def test_invalid_rows(self):
        v = rows_for('A','C',[(1.,2.,3.,4.)]*2)
        for b in (v[:-1], [[0.,0.,0.,0.,0.]]+v[1:], [[1.,1.,0.,3.,0.,33]]+v[1:],
                  [[0.,0.,0.,0.,float('nan'),32]]+v[1:]):
            with self.assertRaises(ValueError):
                p.decode('A','C',b)
        v[0][-1] = 100
        self.assertIsNone(p.decode('A','C',v))
        with self.assertRaises(ValueError):
            p.decode('A','D',v,shifts=(0,1,1,3))
        with self.assertRaises(ValueError):
            list(p.prompts('B','B'))

    def test_conflict(self):
        d = {3:None, 5:[3.,6.,2.,4.], 8:[1.,0.,3.,-4.]}
        self.assertEqual(p.first_conflict(d,'A'), (5,'B'))
        self.assertIsNone(p.first_conflict(d,'B'))
        self.assertIsNone(p.first_conflict(d,'C'))
        self.assertEqual(p.first_conflict(d,'D'), (5,'B'))
        d[9] = [.5,0.,0.,0.]
        self.assertIsNone(p.first_conflict(d,'A'))

    def test_conflict_abstains(self):
        for v in ({1:[-2.,3.,0.,-2.]}, {1:[4.,4.,0.,0.]}, {1:[2.,4.,4.,0.]},
                  {1:[1.,4.,2.,1.],2:[1.,3.,2.,1.]}, {}, {9:None}):
            self.assertIsNone(p.first_conflict(v,'A'))
        with self.assertRaises(ValueError):
            p.first_conflict({-1:None},'B')
        with self.assertRaises(ValueError):
            p.first_conflict({0:[2.,1.,float('inf'),0.]},'A')
