from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from action_or_edge import Plan, Request
from event_dispute import Index, Query
from evidence_origin import Binding
from personal_search import PersonalSearch
from request_journal import signature
from test_personal_search import vote
from wrist_index import decode
import hand_evidence
import personal_reader as pr
import personal_session as ps
import review_seek as seek
import test_review_session as fixture


class TestRequest(TestCase):
    def setUp(self):
        self.rgb = np.zeros((280, 280, 3), dtype=np.uint8)
        self.rows = vote(-1) + vote(2)
        self.code = pr.key(self.rgb)
        self.record = pr.capture('a', self.code, 'phone', 'action', self.rows)

    def test_prompts(self):
        for claim, j in [('phone', 5), ('head', 7)]:
            p = pr.questions(claim, 'action')
            self.assertEqual(len(set(a for a, _ in p)), 4)
            self.assertEqual(p[:2], pr.questions(claim, 'grip')[:2])
            self.assertEqual(list(p[2:]), list(hand_evidence.prompts())[j:j+2])
        self.assertNotEqual(pr.questions('phone', 'action'), pr.questions('head', 'action'))
        self.assertEqual(pr.questions('phone', 'grip'), pr.questions('head', 'grip'))

    def test_bound(self):
        z = pr.unpack('a', self.code, 'phone', 'action', self.record)
        self.assertEqual(z, [list(i) for i in self.rows])
        for args in [('b', self.code, 'phone', 'action'), ('a', 'f'*64, 'phone', 'action'),
                     ('a', self.code, 'head', 'action'), ('a', self.code, 'phone', 'grip')]:
            with self.assertRaises(ValueError):
                pr.unpack(*args, self.record)
        x = deepcopy(self.record)
        x['body']['rows'][0][0] -= 1
        with self.assertRaises(ValueError):
            pr.unpack('a', self.code, 'phone', 'action', x)

    def test_invalid(self):
        for rows in [None, [], self.rows[:2], self.rows + self.rows, [(0, 3, 32)]*4,
                     [(float('nan'), 0, 33)]*4]:
            with self.assertRaises(ValueError):
                pr.capture('a', self.code, 'phone', 'action', rows)
        with self.assertRaises(ValueError):
            pr.Reader(None, None, '')
        with self.assertRaises(ValueError):
            pr.capture('a', 'short', 'phone', 'action', self.rows)
        with self.assertRaises(ValueError):
            pr.unpack('a', self.code, 'phone', 'action', None)

    def test_shared_reader(self):
        for mutate in [False, True]:
            def fake(m, p, pic, prompts, *, check):
                self.assertIs(check, True)
                if mutate:
                    pic[0, 0, 0] += 1
                return self.rows, dict(prompts=signature(prompts), rows=len(prompts))
            with patch.object(pr, 'ask', fake):
                reader = pr.Reader(None, None, 'a', check=True)
                if mutate:
                    with self.assertRaises(ValueError):
                        reader(self.rgb, 'phone', 'action')
                    self.assertFalse(reader.cost)
                else:
                    self.assertEqual(reader(self.rgb, 'phone', 'action'), self.record)
                    self.assertEqual(reader.cost[0]['checksum'], self.record['checksum'])

    def test_ambiguous_orders_on_a_real_failure_pattern(self):
        # Both winning letters are A. They mean opposite things on the two forms.
        # A small balanced-margin change is sufficient to move an inferred edge.
        a = Request(1, 'phone', 'action')
        b = Request(1, 'phone', 'grip')
        u = [(3.25, 0, 32), (3, 0, 32)]
        v = [(3, 0, 32), (3.25, 0, 32)]
        self.assertEqual(a.accept(u + vote(4)).held, 1)
        self.assertEqual(a.accept(v + vote(4)).held, -1)
        self.assertEqual(b.accept(u + vote(2)).held, 0)
        self.assertIsNone(b.accept(u + vote(2)).action)


@skipUnless(find_spec('av') and find_spec('cv2'), 'video packages required')
class TestSession(TestCase):
    def setUp(self):
        self.fixture = fixture.Replay()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        ar = self.fixture.ar
        r = self.fixture.p.clip
        n = len(r.rows)
        self.assertGreaterEqual(n, 9)
        g = tuple(1. if i < 2 or i >= n-2 else -1. for i in range(n))
        a = Index(r.clip, g, tuple(x > 0 for x in g), g, tuple(range(n)))
        s = tuple(5. if i == 3 else 3. if i == 4 else -1. for i in range(n))
        q = Query('phone', s, s, s, (None,)*n, n)
        self.p = Plan(a, q, (0.,)*n, strategy='edge')
        self.search = PersonalSearch([self.p])
        self.question = ps.QUESTIONS['phone']
        self.r = replace(r,
            rows=tuple(replace(x, held=int(g[i]), phone=s[i]) for i, x in enumerate(r.rows)),
            path=decode(g, a.lock, list(range(n)), 1, 'protected'))
        self.table = seek.build(self.fixture.video, ar)
        # Controlled fixture with a test-only trust anchor. Production uses evidence_origin.bind.
        b = Binding(self.r.record()['checksum'], self.r.source, ar.version, seek._grid(ar),
                    '0'*64, '1'*64, 'fixture', n*2)
        self.rec = ps.Recording.from_index(self.r, b, self.p)
        self.book = {r.clip: self.rec}
        self.k = r.clip

    def attach(self, rec):
        return rec.binding.open(rec.reel, self.fixture.ar, self.fixture.video,
                                self.table, signature(self.table))

    def observe(self, rgb, claim, task):
        return pr.capture('fixed', pr.key(rgb), claim, task, vote(-3) + vote(3))

    def inputs(self):
        return [self.search, self.book, self.question, self.attach, self.observe, 'fixed']

    def test_positions(self):
        doc = ps.inspect(*self.inputs())
        result = ps.verify(*self.inputs(), doc)
        self.assertEqual(result['sample']['location'], self.r.location(3))
        self.assertEqual(result['sample']['location']['media_frame'], 9)
        self.assertFalse(result['continuous'])
        self.assertEqual(doc['body']['cost'], dict(rows=8, images=2, visual_tokens=200))
        self.assertEqual(result['left'][0]['index'], 1)
        self.assertEqual(result['right'][1]['index'], len(self.r.rows)-2)
        self.assertEqual(result['sample']['review'], 0)
        self.assertEqual(result['evidence'], doc['body']['evidence'][0]['photo']['rgb'])

    def test_empty_and_uncertain(self):
        q = replace(self.p.q, score=(-2.,)*len(self.r.rows))
        p = Plan(self.p.search.index, q, self.p.motion)
        r = replace(self.r, rows=tuple(replace(x, phone=-2.) for x in self.r.rows))
        b = replace(self.rec.binding, reel=r.record()['checksum'])
        record = ps.Recording.from_index(r, b, p)
        doc = ps.inspect(PersonalSearch([p]), {self.k: record}, self.question, self.fail, self.fail, 'v')
        self.assertEqual(doc['body']['cost']['images'], 0)
        self.assertEqual(doc['body']['result']['status'], 'unresolved')
        args = self.inputs()
        args[4] = lambda x, c, t: pr.capture('fixed', pr.key(x), c, t, vote(-1) + vote(-1))
        self.assertEqual(ps.inspect(*args)['body']['result']['status'], 'unresolved')

    def test_relabeling(self):
        doc = ps.inspect(*self.inputs())
        wrong = deepcopy(doc)
        wrong['body']['result']['sample']['location']['frame'] += 3
        wrong['checksum'] = signature(wrong['body'])
        with self.assertRaises(ValueError):
            ps.verify(*self.inputs(), wrong)
        a = self.inputs()
        a[4] = lambda *k: {}['missing']
        with self.assertRaises(ValueError):
            ps.verify(*a, doc)
        for i, v in [(1, {}), (2, ps.QUESTIONS['head']), (3, lambda rec: None), (5, 'updated')]:
            a = self.inputs()
            a[i] = v
            with self.assertRaises(ValueError):
                ps.inspect(*a)

    def test_index_integrity(self):
        b = self.rec.binding
        for r in [replace(self.r, path=tuple(not i for i in self.r.path)),
                  replace(self.r, rows=tuple(replace(x, phone=7.) for x in self.r.rows)),
                  replace(self.r, rows=tuple(replace(x, pts=x.pts+i) for i,x in enumerate(self.r.rows)))]:
            with self.assertRaises(ValueError):
                ps.Recording.from_index(r, replace(b, reel=r.record()['checksum']), self.p)
        plan = Plan(self.p.search.index, self.p.q, (1.,)*len(self.r.rows))
        with self.assertRaises(ValueError):
            self.rec.check(plan)
        with self.assertRaises(ValueError):
            self.rec.check_media('unbound', self.p)

    def test_change_during_inference(self):
        a = self.inputs()
        images = []
        def change(rgb, claim, task):
            result = self.observe(rgb, claim, task)
            if images:
                images[0][0, 0, 0] ^= 1
            images.append(rgb)
            return result
        a[4] = change
        with self.assertRaises(ValueError):
            ps.inspect(*a)
        a[4] = lambda rgb, claim, task: self.observe(rgb, 'head', task)
        with self.assertRaises(ValueError):
            ps.inspect(*a)
