import unittest

import numpy as np

import question_state as state

try:
    import torch
except ImportError:
    torch = None


def inputs():
    x = np.zeros((4, 4, 2, 9), dtype=int)
    x[..., 0] = np.arange(4)[:, None, None]+40
    x[..., 3] = np.arange(4)[None, :, None]+100
    x[..., 5] = 9
    x[:, :, 0, 7] = 32
    x[:, :, 1, 7] = 33
    return x


def records(toggle=True):
    names = ('base', 'repeat', 'before', 'mark', 'last', 'all')
    z = np.zeros((2, 4, 4, 2, len(names), 4))
    for r in range(4):
        for j in range(4):
            for o in range(2):
                win = (r+j+o) % 2 if toggle else o
                for i, site in enumerate(names):
                    use = 1-win if toggle and site in ('last', 'all') else win
                    z[:, r, j, o, i, :] = [1-use, use, 32+use, 1.]
    return z.reshape(2, 32, len(names), 4), names


class LayoutTest(unittest.TestCase):
    def test_prompts(self):
        q = dict(state.questions())
        self.assertEqual(len(q), 32)
        self.assertEqual(len(set(q.values())), 32)
        for r in range(4):
            self.assertEqual(q[r, 0, 0].split('只问')[0], q[r, 3, 1].split('只问')[0])
            self.assertEqual(q[r, 2, 0].split('？')[0], q[r, 2, 1].split('？')[0])
            self.assertIn('A=否。B=是', q[r, 2, 1])
            self.assertIn('只问第三组', q[r, 2, 0])

    def test_ids(self):
        self.assertEqual(state.validate_ids(inputs(), 9), state.Sites(3, 5, 8))

    def test_bad_ids(self):
        x = inputs()
        for change in [(1, 1, 0, 0), (0, 2, 1, 5), (0, 2, 0, 3), (2, 0, 1, 4)]:
            y = x.copy()
            y[change] = 7
            with self.assertRaises(ValueError):
                state.validate_ids(y, 9)
        for sample in (x[:, :3], x.astype(float), x[:, :, ::2], x[..., :6]):
            with self.assertRaises(ValueError):
                state.validate_ids(sample, 9)

    def test_duplicate_order(self):
        x = inputs()
        x[:, :, 1] = x[:, :, 0]
        with self.assertRaises(ValueError):
            state.validate_ids(x, 9)

    def test_duplicate_ordinal(self):
        x = inputs()
        x[:, 2] = x[:, 3]
        with self.assertRaises(ValueError):
            state.validate_ids(x, 9)

    def test_positions(self):
        for t in ((1, 4, 4), (0, 3, 4), (True, 4, 5), (3, 2, 5)):
            with self.assertRaises(ValueError):
                state.Sites(*t)


class ScoresTest(unittest.TestCase):
    def test_layout_and_order(self):
        z, names = records()
        report = state.evaluate(z, names)
        self.assertEqual(report['rows'], 384)
        self.assertEqual(report['images'], 2)
        r = report['effects']
        self.assertEqual(r['last'], r['all'])
        self.assertEqual(r['last']['adopt'], 8)
        self.assertEqual(r['last']['slope'], 1.)
        self.assertEqual(r['mark']['adopt'], 0)
        self.assertEqual(r['mark']['stay'], 8)
        self.assertEqual(r['mark']['slope'], 0.)

    def test_constant(self):
        z, names = records(False)
        s = state.evaluate(z, names)['effects']['all']
        self.assertEqual(s['disagree'], 0)
        self.assertIsNone(s['slope'])

    def test_invalid_letter_and_tie(self):
        z, names = records()
        z[:, :, 3] = [1., 1., 32, 1.]
        z[:, :, 4] = [2., 1., 43, 3.]
        report = state.evaluate(z, names)
        self.assertEqual(report['invalid'], 64)
        self.assertEqual(report['ties'], 64)
        for key in ('mark', 'last'):
            r = report['effects'][key]
            self.assertEqual(r['undecided'], 8)
            self.assertEqual(r['adopt'], 0)
            self.assertEqual(r['stay'], 0)

    def test_require_controls(self):
        z, names = records()
        for site in ('base', 'repeat', 'before', 'all'):
            i = names.index(site)
            with self.assertRaises(ValueError):
                state.evaluate(np.delete(z, i, axis=2), names[:i]+names[i+1:])
            v = z.copy()
            v[0, 0, i, :] = [2., 0., 32., 2.]
            with self.assertRaises(ValueError):
                state.evaluate(v, names)

    def test_bad_table(self):
        z, names = records()
        for a in (z[:, :31], z[:, :, :2], z[..., :3], z[:0]):
            with self.assertRaises(ValueError):
                state.evaluate(a, names)
        for values in ([3, 1, 33, 3], [1, 0, 32, 0], [1, 1, -1, 1],
                       [0, 0, 1.5, 2], [np.nan, 0, 32, 1]):
            v = z.copy()
            v[0, 0, 3] = values
            with self.assertRaises(ValueError):
                state.evaluate(v, names)


@unittest.skipIf(torch is None, 'PyTorch unavailable')
class ResidualTest(unittest.TestCase):
    def setUp(self):
        self.loc = state.Sites(3, 5, 8)
        self.x = [torch.zeros(2, 9, 3) for _ in range(4)]
        for i, t in enumerate(self.x):
            t[0, 3:] = i
            t[1, 3:] = 10*i

    def test_ranges(self):
        for site, cols in (
            ('base', []), ('repeat', []), ('before', []), ('id', [3]), ('last', [8]),
            ('mark', [5]), ('query', [3, 4, 5]), ('after', [6, 7, 8]),
            ('except_mark', [3, 4, 6, 7, 8]), ('except_last', [3, 4, 5, 6, 7]),
            ('all', list(range(3, 9)))):
            y = state.splice(self.x, 3, site, self.loc)
            self.assertEqual(torch.where(y[0, :, 0] == 3)[0].tolist(),
                             [i for i in range(3, 9) if i not in cols])
            self.assertEqual(self.x[3][0, 8, 0], 3.)

    def test_other_image(self):
        for tag, idx in (('mark', 5), ('last', 8)):
            for mode, value in (('cross', [11., 11.]), ('local', [-8., 19.]), ('mean', [1.5, 15.])):
                y = state.splice(self.x, 1, tag+'_'+mode, self.loc)
                self.assertEqual(y[:, idx, 0].tolist(), value)
                self.assertTrue(torch.equal(y[:, :idx], self.x[1][:, :idx]))

    def test_prefix_and_unknown(self):
        for site in ('invalid', 'id_local', 'before_cross'):
            with self.assertRaises(ValueError):
                state.splice(self.x, 0, site, self.loc)
        self.x[1][1, 1, 2] = 2.
        with self.assertRaises(ValueError):
            state.splice(self.x, 0, 'all', self.loc)

    def test_mismatch(self):
        for seq in ([t[:1] for t in self.x], self.x[:3], [t[:, :7] for t in self.x],
                    [t.int() for t in self.x]):
            with self.assertRaises(ValueError):
                state.splice(seq, 1, 'last_cross', self.loc)


if __name__ == '__main__':
    unittest.main()
