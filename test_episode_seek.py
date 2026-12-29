from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import tempfile
import unittest

from episode_seek import (Archive, Journal, Goal, VersionedIndex, SIZE, combine, parse,
                          primary, synthetic, write_archive)
from episode_video import on_clock
from request_journal import Conflict


def make_row(k, value):
    return dict(key=k, yes=value, no=-value, argmax=32 if value > 0 else 33)


class Reader:
    task = 'holding'
    version = 'v1'

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def __call__(self, views):
        self.calls.append([k for k, raw in views])
        if len(self.calls) == self.fail:
            raise ConnectionError('interrupted')
        return [make_row(k, v[2] - 1) for k, v in views]


class VideoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.db = root / 'clock.sqlite'
        self.journal = Journal(root / 'cost.sqlite')
        self.goal = parse('找出没拿哑铃至少10秒的片段')
        self.sample = [1, 1] + [-1] * 12 + [1, 1]

    def make(self, states=None, ticks=None, miss=(), reader=None, pts_step=1, rate=1, move=None):
        src = states or self.sample
        stamps = ticks if ticks is not None else range(len(src))
        def generate():
            for pos, (v, t) in enumerate(zip(src, stamps)):
                pairs = {}
                for side in range(2):
                    if (pos, side) in miss:
                        continue
                    raw = bytes([pos, side, v + 1]) * SIZE**2
                    x = (move or {}).get((pos, side), 5)
                    pairs[side] = (dict(rgb=sha256(raw).hexdigest(), box=[x, 5, x+56, 61]), raw)
                yield 30 * pos, t - 37, t * pts_step, pairs
        info = dict(source='demo', width=120, height=68, clock=rate, pose=dict(pts_step=pts_step))
        write_archive(self.db, info, generate())
        r = reader or Reader()
        return VersionedIndex(Archive(self.db), self.journal, r.version, r.task, r)

    def test_demo(self):
        rows = synthetic()
        self.assertEqual([v['decision'] for v in rows], ['review', 'match', 'review'])
        self.assertEqual([v['images'] for v in rows], [12, 8, 0])

    def test_pts_holes(self):
        ticks = list(on_clock([(t, None) for t in (-2, 1, 4, 5, 22, 23, 28)], 6))
        self.assertEqual([t[:3] for t in ticks], [(0, -2, 0), (2, 4, 6), (4, 22, 24), (6, 28, 30)])

    def test_discontinuous_stream(self):
        for stamps in [[0, 3, 3], [0, -2], [0, None], [1, 4.2]]:
            with self.assertRaises(ValueError):
                list(on_clock([(i, None) for i in stamps], 30))

    def test_pts_fraction(self):
        idx = self.make(pts_step=1001, rate=1000)
        item = idx.search(self.goal, 'initial', max_images=12)['intervals'][0]
        self.assertEqual(item['current']['start']['pts'], [-37, -34])
        self.assertEqual(item['current']['duration_s'], [9.009, 15.015])

    def test_strict_text(self):
        self.assertEqual(parse('找出拿着哑铃超过15秒的片段。'), Goal(1, 'gt', 15))
        self.assertEqual(parse('找出没拿哑铃不超过15秒的片段'), Goal(-1, 'le', 15))
        for q in ['找出没拿哑铃少于05秒的片段', '左手拿哑铃1秒', '找出拿着哑铃至少10秒的片段但不限握持',
                  '找出拿着哑铃至少0秒的片段', '找出没拿哑铃至少3601秒的片段', None]:
            with self.assertRaises(ValueError):
                parse(q)

    def test_initial_price(self):
        s = self.make()
        buy = s.search(self.goal, 'initial', dry=True)
        self.assertEqual(buy['cost']['new_images'], 12)
        self.assertFalse(buy['cost']['affordable'])
        self.assertEqual(buy['initial_frames'], [0, 90, 180, 270, 360, 450])
        with self.assertRaises(ValueError):
            s.search(self.goal, 'initial', max_images=11)
        self.assertEqual(s.read.calls, [])
        self.assertEqual(primary(5, 3), [0, 3, 4])

    def test_same_key_cost(self):
        s = self.make()
        r = s.search(self.goal, 'base', max_images=12)
        self.assertEqual(r['intervals'][0]['status'], 'review')
        self.assertEqual(r['cost']['visual_tokens_now'], 192)
        again = s.search(self.goal, 'base', max_images=12)
        self.assertEqual(again['cost']['paid_now'], 0)
        self.assertEqual(again['observations'], r['observations'])
        with self.assertRaises(Conflict):
            s.search(Goal(-1, 'gt', 10), 'base', max_images=12)
        self.assertEqual(len(s.read.calls), 1)

    def test_release_and_reuse(self):
        s = self.make()
        s.search(self.goal, 'base', max_images=12)
        update = s.search(self.goal, 'supplement', max_images=8, limit=4, phase='follow')
        self.assertEqual(update['intervals'][0]['status'], 'match')
        self.assertEqual(len(update['follow_frames']), 4)
        self.assertEqual(update['cost']['paid_now'], 8)
        offline = VersionedIndex(Archive(self.db), self.journal, 'v1', 'holding')
        req = offline.search(Goal(-1, 'gt', 11), 'swap', limit=4, phase='follow')
        self.assertEqual(req['cost']['paid_now'], 0)
        self.assertEqual(req['intervals'][0]['status'], 'review')

    def test_short_interruption(self):
        self.sample[4] = 1
        s = self.make()
        hit = s.search(Goal(-1, 'ge', 8), 'initial', max_images=12)
        self.assertEqual(hit['intervals'][0]['status'], 'match')
        review = s.search(Goal(-1, 'ge', 8), 'inspect', max_images=4, phase='follow', target='all')
        r = review['intervals'][0]
        self.assertEqual(r['status'], 'review')
        self.assertIn('interior_disagreement', r['reasons'])
        self.assertEqual(r['original'], r['current'])

    def test_no_join_across_gap(self):
        s = self.make(ticks=[0, 1, 2, 3] + list(range(9, 21)))
        result = s.search(self.goal, 'gap', stride=1, max_images=32)
        self.assertEqual(result['elapsed_holes_s'], [[3.0, 9.0]])
        self.assertEqual(result['intervals'], [])
        self.assertEqual(result['outcome'], 'incomplete')

    def test_missing_one_hand(self):
        s = self.make(miss={(6, 1), (9, 0), (9, 1), (0, 0)})
        result = s.search(self.goal, 'partial', max_images=12)
        self.assertEqual(result['unknown_frames'], [180, 270])
        self.assertEqual(result['observations'][0]['state'], 1)
        self.assertEqual(result['cost']['paid_now'], 8)
        self.assertIn('interior_unknown', result['intervals'][0]['reasons'])

    def test_missing_both(self):
        s = self.make(miss={(i, q) for i in range(16) for q in (0, 1)})
        r = s.search(self.goal, 'empty')
        self.assertEqual(r['cost']['paid_now'], 0)
        self.assertEqual(r['outcome'], 'incomplete')
        self.assertEqual(len(r['unknown_frames']), 16)

    def test_evidence_survives_another_question(self):
        self.sample[4] = 1
        s = self.make()
        goal = Goal(-1, 'ge', 8)
        initial = s.search(goal, 'base', max_images=12)
        s.search(goal, 'look', phase='follow', max_images=4, target='all')
        self.assertFalse(initial['historical'])
        for mode in ('initial', 'follow'):
            new = s.search(Goal(-1, 'gt', 7), mode, phase=mode)
            self.assertEqual(new['cost']['paid_now'], 0)
            self.assertIn(120, new['inherited_frames'])
            self.assertEqual(new['intervals'][0]['status'], 'review')
            self.assertIn('interior_disagreement', new['intervals'][0]['reasons'])
            self.assertFalse(new['historical'])
        again = s.search(goal, 'base', max_images=12)
        self.assertEqual(again['observations'], initial['observations'])
        self.assertTrue(again['historical'])
        self.assertEqual(again['newer_images'], 4)
        self.assertTrue(again['replayed_selection'])
        self.assertEqual(again['snapshot_sha256'], initial['snapshot_sha256'])
        preview = s.search(goal, 'base', dry=True, max_images=12)
        self.assertTrue(preview['historical'])
        self.assertEqual(preview['cost']['input_images'], 12)

    def test_cumulative_limit_and_preview(self):
        s = self.make()
        s.search(self.goal, 'first', max_images=12)
        s.search(self.goal, 'add', phase='follow', limit=2, max_images=4, target='all')
        again = s.search(self.goal, 'again', phase='follow', limit=2, target='all')
        self.assertEqual(again['follow_frames'], [])
        before = s.search(self.goal, 'more', phase='follow', limit=4, target='all', dry=True)
        self.assertEqual(before['cost']['new_images'], 4)
        self.assertFalse(before['cost']['affordable'])
        self.assertFalse(s.j.history('view', 'more'))
        after = s.search(self.goal, 'more', phase='follow', limit=4, target='all', max_images=4)
        self.assertEqual(after['cost']['paid_now'], 4)
        self.assertEqual(before['follow_frames'], after['follow_frames'])
        self.assertEqual(after['follow_frames'], sorted(set(after['follow_frames']) -
                                                         set(after['inherited_frames'])))

    def test_no_hands_is_a_known_gap(self):
        s = self.make(miss={(5, 0), (5, 1)})
        out = s.search(Goal(-1, 'ge', 8), 'new', max_images=12)
        self.assertIn(150, out['unknown_frames'])
        self.assertEqual(out['intervals'][0]['status'], 'review')

    def test_partial_visibility_is_not_negative(self):
        s = self.make()
        s.search(self.goal, 'first', max_images=12)
        key = s.a.rows[4]['hands']['0']['rgb']
        s.acquire([key], max_images=1, request='partial', spec={}, dry=False)
        out = s.search(Goal(-1, 'ge', 8), 'other')
        self.assertEqual(out['unknown_frames'], [120])
        self.assertEqual(out['intervals'][0]['status'], 'review')
        self.assertEqual(out['cost']['paid_now'], 0)

    def test_nonletter_and_ties(self):
        row = dict(hands={'0': dict(rgb='left'), '1': dict(rgb='right')})
        for left in [dict(yes=1, no=0, argmax=42), dict(yes=1, no=1, argmax=32)]:
            self.assertEqual(combine(row, {'left': left, 'right': make_row('right', -1)}), 0)

    def test_manifest(self):
        s = self.make()
        with closing(sqlite3.connect(self.db)) as db, db:
            entry = json.loads(db.execute('SELECT body FROM manifest').fetchone()[0])
            entry['info']['clock'] = 2
            db.execute('UPDATE manifest SET body=?', (json.dumps(entry),))
        with self.assertRaises(ValueError):
            Archive(self.db)
        with self.assertRaises(FileExistsError):
            self.make()

    def test_modified_pixel(self):
        s = self.make()
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE pixels SET rgb=X'0000'")
        with self.assertRaises(ValueError):
            s.search(self.goal, 'bad', max_images=16)
        self.assertEqual(s.read.calls, [])

    def test_switch_model(self):
        s = self.make()
        s.search(self.goal, 'sample', max_images=12)
        for version, kind in [('v2', 'holding'), ('v1', 'visible')]:
            idx = VersionedIndex(Archive(self.db), self.journal, version, kind)
            self.assertEqual(idx.search(self.goal, 'test', dry=True)['cost']['new_images'], 12)
            with self.assertRaises(ValueError):
                idx.search(self.goal, 'test', max_images=12)

    def test_replay_partial(self):
        s = self.make(reader=Reader(fail=2))
        with self.assertRaises(ConnectionError):
            s.search(self.goal, 'recover', stride=1, max_images=32)
        fresh = Reader()
        idx = VersionedIndex(Archive(self.db), self.journal, 'v1', fresh.task, fresh)
        value = idx.search(self.goal, 'recover', stride=1, max_images=32)
        self.assertEqual([len(v) for v in fresh.calls], [12, 8])
        self.assertEqual(value['cost']['paid_now'], 20)
        self.assertEqual(value['cost']['restored_images'], 12)
        self.assertFalse(set(fresh.calls[0]) & set(s.read.calls[0]))

    def test_wrong_key(self):
        class Shuffle(Reader):
            def __call__(self, views):
                return super().__call__(views)[::-1]
        s = self.make(reader=Shuffle())
        with self.assertRaises(ValueError):
            s.search(self.goal, 'swapped', max_images=16)
        self.assertEqual(s._cached(s.valid), {})

    def test_corrupt_answer(self):
        s = self.make()
        s.search(self.goal, 'initial', max_images=16)
        with closing(sqlite3.connect(self.journal.path)) as db, db:
            db.execute('UPDATE tasks SET result=? WHERE namespace=?',
                       (json.dumps({'sum': 'bad', 'score': {}}), s.ns))
        with self.assertRaises(ValueError):
            s.search(self.goal, 'changed')

    def test_no_free_follow(self):
        s = self.make()
        with self.assertRaises(ValueError):
            s.search(self.goal, 'follow', phase='follow', max_images=100)
        self.assertEqual(s.read.calls, [])

    def test_budgeted_interruption(self):
        self.sample[8] = 1
        s = self.make(move={(8, 0): 54})
        goal = Goal(-1, 'ge', 8)
        one = s.search(goal, 'first', max_images=12)
        self.assertEqual(one['intervals'][0]['status'], 'match')
        args = dict(phase='follow', max_images=2, limit=1, target='all')
        early = s.search(goal, 'clock', dry=True, **args)
        plan = s.search(goal, 'probe', policy='motion', dry=True, **args)
        self.assertEqual(early['follow_frames'], [120])
        self.assertEqual(plan['follow_frames'], [240])
        self.assertEqual(len(s.read.calls), 1)
        self.assertEqual(plan['selection_trace'][0]['deviation_px'], 49)
        checked = s.search(goal, 'probe', policy='motion', **args)
        self.assertEqual(checked['selection_trace'], plan['selection_trace'])
        self.assertEqual(checked['cost']['paid_now'], 2)
        self.assertEqual(checked['intervals'][0]['status'], 'review')
        self.assertIn('interior_disagreement', checked['intervals'][0]['reasons'])
        self.assertEqual([r['status'] for r in checked['rebuilt']], ['review', 'exclude'])
        repeated = s.search(goal, 'first', max_images=12)
        self.assertTrue(repeated['historical'])
        self.assertEqual(repeated['rebuilt'], one['rebuilt'])
        now = s.search(goal, 'current')
        self.assertEqual(now['rebuilt'], checked['rebuilt'])
        with self.assertRaises(Conflict):
            s.search(goal, 'probe', **args)

    def test_motion_not_truth(self):
        s = self.make(move={(8, 0): 40})
        s.search(self.goal, 'base', max_images=12)
        kwargs = dict(phase='follow', policy='motion', target='all', limit=1, max_images=2)
        checked = s.search(Goal(-1, 'ge', 8), 'more', **kwargs)
        self.assertEqual(checked['follow_frames'], [240])
        self.assertEqual(checked['intervals'][0]['status'], 'match')
        self.assertEqual(len(checked['rebuilt']), 1)
        self.assertEqual(checked['rebuilt'][0]['status'], 'match')
        with self.assertRaises(ValueError):
            s.search(self.goal, 'nonsense', policy='pose_as_answer')

    def test_motion_uses_pts_and_common_hands(self):
        from episode_seek import wrist_deviation
        def row(t, x):
            return dict(tick=t, hands={'1': dict(box=[x, 5, x+5, 10])})
        rows = [row(10, 0), row(11, 2), row(15, 10)]
        self.assertEqual(wrist_deviation(rows, 1, [0, 2]), 0)
        rows[1] = row(11, 5)
        self.assertEqual(wrist_deviation(rows, 1, [0, 2]), 3)
        rows[0]['hands'] = {}
        self.assertEqual(wrist_deviation(rows, 1, [0, 2]), 0)
        self.assertEqual(wrist_deviation(rows, 1, [2]), 0)

    def test_rebuilt_never_joins_through_unknown(self):
        s = self.make(miss=((8, 0),))
        s.search(self.goal, 'base', max_images=12)
        full = s.search(Goal(-1, 'ge', 8), 'all', stride=1, max_images=20)
        self.assertEqual([r['status'] for r in full['rebuilt']], ['review'])
        self.assertIn('interior_unknown', full['rebuilt'][0]['reasons'])

    def test_threshold_precedes_motion(self):
        s = self.make(move={(8, 0): 53})
        s.search(self.goal, 'first', max_images=12)
        r = s.search(self.goal, 'question', phase='follow', max_images=2, policy='motion', limit=1)
        self.assertEqual(r['selection_trace'][0]['objective'], 'threshold')
        self.assertFalse(r['selection_trace'][0]['interior'])
        self.assertNotIn(240, r['follow_frames'])


if __name__ == '__main__':
    unittest.main()
