from copy import deepcopy
import unittest

from disputed_action import Review, Index


def clip(k='file', g=(1, 1, -1, -1, -1, -1, 1, 1)):
    return Index(k, g, (False,) * len(g), g, tuple(range(len(g))), 'median')


def pairs(a, b):
    return [[a, 0, 32 if a >= 0 else 33], [0, b, 33 if b >= 0 else 32]]


class DisagreementTest(unittest.TestCase):
    def setUp(self):
        self.paid = {('file', 3): 2., ('file', 4): 1.}
        self.calls = []
        self.table = {3: (6, -2, -1e-5), 4: (3, -1, -2e-6)}

    def model(self, **kw):
        return Review([clip()], 'head', self.paid, 'gallery-v0', **kw)

    def read(self, k, i, c, task):
        self.calls.append((k, i, c, task))
        if task == 'grip':
            return pairs(-2, -1) + pairs(1, 2), None
        a, b, v = self.table[i]
        return pairs(-1, -2) + pairs(a, b), v

    def test_second_check_preserves_first_score(self):
        r = self.model()
        receipt = r.inspect(self.read)
        b = receipt['body']
        self.assertEqual(self.calls, [('file', 3, 'head', 'action'), ('file', 4, 'head', 'action')])
        self.assertEqual((b['images'], b['rows'], b['reason']), (2, 8, 'dispute'))
        self.assertTrue(b['shared'])
        self.assertEqual([x['vote']['action'] for x in b['reviews']], [2, 1])
        self.assertEqual(b['choice']['tick'], 3)
        self.assertFalse(b['choice']['continuity'])
        self.assertEqual(r.verify(self.read, receipt), b['choice'])
        for mode in ('without_pair', 'veto'):
            self.assertIsNone(self.model(mode=mode).inspect(self.read)['body']['choice'])

    def test_same_address_veto_and_rescue(self):
        self.table[4] = (5, -2, .002)
        for adaptive in (False, True):
            b = self.model(mode='veto', adaptive=adaptive).inspect(self.read)['body']
            self.assertFalse(b['reviews'][0]['accepted'])
            if adaptive:
                self.assertEqual(b['choice']['tick'], 4)
            else:
                self.assertEqual(b['reason'], 'boundary')
                self.assertIsNone(b['choice'])

    def test_both_orders_agree(self):
        self.table[3] = (5, 1, 0)
        self.table[4] = (-2, -4, .004)
        self.assertEqual(self.model().inspect(self.read)['body']['choice']['tick'], 3)
        self.assertIsNone(self.model(mode='without_order').inspect(self.read)['body']['choice'])

    def test_no_invented_confirmation(self):
        self.table[4] = (-2, -4, 1)
        for mode in ('mean', 'keep', 'corroborate', 'veto'):
            b = self.model(mode=mode).inspect(self.read)['body']
            self.assertEqual(b['choice'] is None, mode in ('corroborate', 'veto'))
            self.assertFalse(b['shared'])
        self.table[3] = (0, 0, 1)
        self.assertIsNone(self.model().inspect(self.read)['body']['choice'])

    def test_two_files_cannot_corroborate_each_other(self):
        r = Review([clip(), clip('next')], 'head', {('file', 3): 3, ('next', 4): 2}, 'x')
        b = r.inspect(self.read)['body']
        self.assertEqual([x[0] for x in self.calls], ['file', 'next'])
        self.assertFalse(b['shared'])
        self.assertIsNone(b['choice'])

    def test_two_gaps_cannot_corroborate_each_other(self):
        g = (1, 1, -1, -1, -1, 1, 1, -1, -1, -1, 1, 1)
        self.table[8] = self.table[4]
        r = Review([clip(g=g)], 'head', {('file', 3): 3, ('file', 8): 2}, 'x')
        b = r.inspect(self.read)['body']
        self.assertEqual([x[1] for x in self.calls], [3, 8])
        self.assertFalse(b['shared'])
        self.assertIsNone(b['choice'])

    def test_equal_candidates_abstain(self):
        self.table[4] = self.table[3]
        b = self.model().inspect(self.read)['body']
        self.assertTrue(b['shared'])
        self.assertIsNone(b['choice'])

    def test_only_paid_actions_and_grip_may_be_outside(self):
        self.paid = {}
        self.assertFalse(self.model().inspect(self.read)['body']['reviews'])
        self.paid[('file', 3)] = -2
        b = self.model().inspect(self.read)['body']
        self.assertEqual(b['images'], 1)
        self.assertIsNone(b['choice'])
        self.table[3] = (7, -1, 1e-5)
        b = self.model().inspect(self.read)['body']
        self.assertEqual(b['images'], 2)
        self.assertEqual(self.calls[-1][-1], 'grip')
        self.assertEqual(b['choice']['tick'], 3)

    def test_bad_rows_do_not_count(self):
        def unclear(*args):
            return pairs(-1, -1) + [[2, 0, 4012], [0, 1, 33]], 1
        b = self.model().inspect(unclear)['body']
        self.assertIsNone(b['choice'])
        self.assertFalse(any(x['agrees'] or x['accepted'] for x in b['reviews']))

    def test_invalid_claim_or_addresses(self):
        for addr in [(), ('file', True), ('file', 8), ('x', 5), (1, 3)]:
            with self.assertRaises(ValueError):
                Review([clip()], 'head', {addr: 2}, 'x')
        for bad in (True, float('nan'), float('inf'), '1'):
            with self.assertRaises(ValueError):
                Review([clip()], 'head', {('file', 3): bad}, 'x')
            with self.assertRaises(ValueError):
                self.model().inspect(lambda *_: (pairs(-1, -1) + pairs(1, 1), bad))
        with self.assertRaises(ValueError):
            Review([clip()], 'other', {}, 'x')
        with self.assertRaises(ValueError):
            self.model(mode='guess')
        with self.assertRaises(ValueError):
            self.model().inspect(lambda *_: (pairs(1, 2), None))

    def test_grip_cannot_qualify_as_action(self):
        def ask(*args):
            return pairs(-2, -1) + pairs(1, 2), .1
        with self.assertRaises(ValueError):
            self.model().inspect(ask)

    def test_receipt_requires_same_decision_and_version(self):
        p = self.model()
        r = p.inspect(self.read)
        bad = deepcopy(r)
        bad['body']['reviews'][0]['margin'] = .13
        with self.assertRaises(ValueError):
            p.verify(self.read, bad)
        with self.assertRaises(ValueError):
            Review([clip()], 'head', self.paid, 'gallery-v1').verify(self.read, r)
        with self.assertRaises(ValueError):
            self.model(adaptive=False).verify(self.read, r)
        self.table[4] = (1, 2, 3)
        with self.assertRaises(ValueError):
            p.verify(self.read, r)

    def test_locked_grasp_cannot_verify_a_pair(self):
        def ask(k, i, claim, task):
            grip = 1 if i == 3 else -1
            return pairs(grip, grip) + pairs(4, -1), -.1
        b = self.model().inspect(ask)['body']
        self.assertFalse(b['shared'])
        self.assertIsNone(b['choice'])


if __name__ == '__main__':
    unittest.main()
