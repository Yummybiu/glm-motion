import unittest
from copy import deepcopy
from types import SimpleNamespace

import break_slots as bs
from break_terms import terms, baseline
from break_plan import Goal

Q = '放下哑铃到再拿起，找手摸头脸的一个时刻'
P = '哑铃搁下至重新握住，找手持手机的时刻'
TIMED = Q + '，整个休息至少九秒。'


def mock_rows(rows, **replace):
    picks = dict(target='head', capability='allow', scope='outer', op='ge', single='head')
    out = []
    for r in rows:
        x = r['key'][:-1]
        use = replace.get(r['key'], replace.get(x, picks[x]))
        i = r['labels'].index(use)
        v = [0.] * len(r['labels'])
        v[i] = 2.
        out.append(dict(key=r['key'], labels=r['labels'][:], logits=v, first=32+i))
    return out


class TermsTest(unittest.TestCase):
    def test_read(self):
        for phrase, n in [('哪一秒', 0), ('哪个时刻', 0), ('1分35秒', 95), ('三分钟', 180),
                          ('半分钟', 30), ('一分半', 90), ('两分十二秒', 132), ('六十分钟', 3600),
                          ('一百零一秒', 101), ('５５秒钟', 55), ('10s', 10), ('满一秒', 1)]:
            self.assertEqual(terms(Q + '，整个间歇'+phrase).seconds, n, phrase)

    def test_review(self):
        for phrase in ('0秒', '零秒', '3601秒', '半秒', '两秒半', '5秒到9秒', '3.5秒',
                       '5至9秒', '五至九秒', '十二点三秒', '五点五秒', '几秒', '毫秒',
                       '不能超过负两秒', '约莫8秒', '1分60秒', '1:13', '§', '2小时', '5-7秒',
                       '3分', '12.0s', '1/3秒', '001秒', '十五秒和十秒', '三十秒半', '一分十秒半',
                       '一分半秒', '零零五秒', '一二三秒', '大约半分钟', '一分六十秒', '8秒10秒',
                       '0.5分钟', '5分钟和5分钟', '1分30秒到2分半'):
            self.assertIsNone(terms(Q + '，整个休息'+phrase).seconds, phrase)
        for bad in (None, 'x' * 257, '<tool_call>', 'a\nb', '  '):
            with self.assertRaises(ValueError):
                terms(bad)

    def test_literal(self):
        for phrase, op in [('至少10秒', 'ge'), ('至多10秒', 'le'), ('不超过10秒', 'le'),
                           ('比10秒短', 'lt'), ('不到10秒', 'lt'), ('超过10秒', 'gt'),
                           ('排除不足10秒', 'ge'), ('10秒以上', 'ge'), ('多于10秒', 'gt'),
                           ('10秒以内但不含10秒', 'lt'), ('10秒以内含10秒', 'le'),
                           ('大于等于10秒', 'ge'), ('去掉不超过10秒', 'gt'), ('恰好10秒', 'eq')]:
            self.assertEqual(baseline(P + '，整个间隔'+phrase), Goal('phone', op, 10), phrase)
        self.assertEqual(baseline(Q), Goal('head'))
        self.assertIsNone(baseline(Q.replace('手摸', '左手摸')))
        self.assertFalse(terms(TIMED).inner)
        self.assertTrue(terms('放下哑铃到再次拿起之间找手触头脸最少九秒的位置').inner)


class DecisionTest(unittest.TestCase):
    def decide(self, q=TIMED, method='fields', **picks):
        rows = bs.questions(q, direct=(method == 'single'))
        return bs.decide(q, mock_rows(rows, **picks), method)[0]

    def test_plan(self):
        for method in bs.VARIANTS:
            self.assertEqual(self.decide(method=method), Goal('head', 'ge', 9), method)
        self.assertEqual(self.decide(P, target='phone'), Goal('phone'))
        self.assertEqual(self.decide(Q, op='lt'), Goal('head'))
        self.assertEqual(self.decide(TIMED, op='lt'), Goal('head', 'ge', 9))
        self.assertIsNone(self.decide(TIMED, method='cautious', op='lt'))
        self.assertIsNone(self.decide(capability='reject'))
        self.assertIsNone(self.decide(scope='inner'))
        self.assertIsNone(self.decide(target='other'))
        self.assertIsNone(self.decide(Q.replace('手摸', '左手摸')))
        self.assertIsNone(self.decide(Q + '，全程大约8秒'))
        self.assertIsNone(self.decide(Q.replace('手摸头脸', '手摸头脸超过9秒')))
        self.assertEqual(self.decide(method='no_scope', scope='inner'), Goal('head', 'ge', 9))

    def test_order(self):
        r = bs.questions(TIMED)
        self.assertEqual(len(r), 8)
        a = mock_rows(r, target0='phone', target1='head')
        self.assertEqual(bs.combine(r, a)['target'], 'tied')
        self.assertEqual(bs.combine(r, a, 'first')['target'], 'phone')
        self.assertEqual(bs.combine(r, a, 'second')['target'], 'head')
        self.assertIsNone(bs.decide(TIMED, a)[0])
        a[1]['logits'][1] = 2.5
        self.assertEqual(bs.combine(r, a)['target'], 'head')
        self.assertIsNone(bs.decide(TIMED, a, 'agree')[0])
        self.assertEqual(bs.decide(TIMED, a)[0], Goal('head', 'ge', 9))
        self.assertEqual(len(bs.questions(Q)), 4)
        self.assertEqual(len(bs.questions(Q, direct=True)), 1)

    def test_replay(self):
        r = bs.questions(TIMED)
        v = mock_rows(r)
        for key, x in [('first', 1537), ('logits', [0., 0., 0.])]:
            a = deepcopy(v)
            a[0][key] = x
            if key == 'logits':
                # A single tied order contributes no preference, the second still can.
                self.assertIsNotNone(bs.decide(TIMED, a)[0])
                self.assertIsNone(bs.decide(TIMED, a, 'agree')[0])
                a[1][key] = x
            self.assertIsNone(bs.decide(TIMED, a)[0])
        for key, x in [('first', 32), ('key', 'scope1'), ('labels', ['other']),
                       ('logits', [0., 1., float('nan')])]:
            a = deepcopy(v)
            a[0][key] = x
            with self.assertRaises(ValueError):
                bs.decide(TIMED, a)
        with self.assertRaises(ValueError):
            bs.decide(TIMED, v[:-1])

    def test_adapter(self):
        reader = SimpleNamespace(producer='z')
        goal, row = bs.plan(TIMED, reader, _score=lambda r, a: dict(values=mock_rows(a)))
        self.assertEqual(row['model'], 'z')
        self.assertEqual(goal.record(), row['goal'])
        self.assertEqual(row['seconds'], 9)
        self.assertEqual(bs.score(reader, [])['padded'], 0)
        with self.assertRaises(ValueError):
            bs.decide(Q, [], 'missing')


if __name__ == '__main__':
    unittest.main()
