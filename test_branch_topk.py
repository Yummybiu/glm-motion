import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ask_instant import EXAMPLES
from branch_topk import shortlist, search, main
from instant_store import Store
from test_ask_instant import temporary
from test_guarded_branches import rows
from test_instant_search import Toy
from instant_search import build


def value(x):
    return rows([x, -10, -10, -10, -10, -10])


def reference(table, k):
    live = []
    for key,(a,b) in table.items():
        scores = [min(x[0]-x[1], y[1]-y[0]) for x,y in zip(a,b)]
        best = max(scores)
        if best>0 and scores.count(best)==1:
            live.append((-best, key))
    live.sort()
    return tuple(key for x,key in live if len(live)<=k or x<=live[k-1][0])


class Check(unittest.TestCase):
    def test_equality_cannot_stop(self):
        est = {k:value(x) for k,x in zip('abcde',[3,2,1.5,1,-1])}
        truth = {k:value(x) for k,x in zip('abcde',[3,2,2,1,-1])}
        r = shortlist(est,truth.__getitem__,top=2,radius=.5)
        self.assertEqual(r.keys, ('a','b','c'))
        self.assertEqual(r.checked, r.keys)
        self.assertEqual((r.cutoff, r.bound),(2.,1.5))
        self.assertFalse(r.complete_scan)

    def test_throw_out_internal_tie_and_recheck_apparent_ties(self):
        low = value(-.5)
        est = dict(c=value(2), d=low)
        truth = dict(b=rows([3,3,0,0,0,0]), c=value(2), d=low)
        est['a'] = rows([4.,4.,-10,-10,-10,-10])
        truth['a'] = rows([4.,3.75,-10,-10,-10,-10])
        est['b'] = rows([3.,2.5,0,0,0,0])
        r = shortlist(est,truth.__getitem__,radius=.5)
        self.assertEqual(r.keys, ('a','c'))
        self.assertEqual(r.checked, ('a','b','c'))
        self.assertEqual(r.bound,0.)
        self.assertIsNone(r.cutoff)

    def test_observed_breach_and_hidden_breach(self):
        est = dict(a=value(4), b=value(2), c=value(1), d=value(-2))
        truth = dict(est,d=value(8))
        r = shortlist(est,truth.__getitem__,radius=.5,top=1)
        self.assertEqual(r.keys, ('a',))
        self.assertEqual(reference(truth,1),('d',))
        self.assertFalse(r.complete_scan)
        truth['a'] = value(5)
        r = shortlist(est,truth.__getitem__,radius=.5,top=1)
        self.assertTrue(r.complete_scan)
        self.assertEqual(r.exceeded,('a','d'))
        self.assertEqual(r.keys, ('d',))
        unguarded = shortlist(est,truth.__getitem__,radius=.5,top=1,fallback=False)
        self.assertEqual(unguarded.keys, ('a',))

    def test_under_bounded_perturbation(self):
        rng = random.Random(90)
        for i in range(180):
            n = rng.randint(1,16)
            truth, est = {}, {}
            for j in range(n):
                a = [[rng.randint(-6,6)/2 for _ in range(6)]for _ in range(2)]
                truth[str(j)] = rows(*a)
                est[str(j)] = rows(*[[v+rng.choice([-.5,0,.5])for v in s]for s in a])
            for k in [1,3,5,20]:
                r = shortlist(est,truth.__getitem__,radius=.5,top=k)
                self.assertEqual(r.keys,reference(truth,k))
                self.assertFalse(r.exceeded)
                self.assertEqual(len(set(r.checked)),len(r.checked))

    def test_errors_and_empty_answer(self):
        est = {'t':value(-1)}
        for k in [True,0,-1,2.5]:
            with self.assertRaises(ValueError):
                shortlist(est,est.__getitem__,top=k,radius=0)
        for v in [-1, True, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                shortlist(est,est.__getitem__,radius=v)
        for data in [{}, {'':value(1)}, {'a':[]}, {0:value(1)}]:
            with self.assertRaises(ValueError):
                shortlist(data,est.__getitem__,radius=.5)
        r = shortlist(est,est.__getitem__,radius=.75)
        self.assertEqual(r.keys,())
        self.assertEqual(r.checked,())
        self.assertFalse(r.complete_scan)

    def test_reader_and_budget(self):
        class FakeBatch:
            def __init__(self,runner,qs,kind):
                self.ids = [EXAMPLES.index(q) for q in qs]
                self.identity = kind
                self.cost = {'inputs':10*len(qs)}
            def read(self,block):
                return [value((block[0] if j==0 else 4-block[0]))for j in self.ids]
        with TemporaryDirectory() as td:
            reader = Toy()
            f = Path(td)/'lib.db'
            clips = [temporary(Path(td),i)for i in (1,2,3)]
            with Store(f,reader.revision)as db:
                build(db,clips,reader)
            with Store(f,readonly=True)as db,patch('branch_topk.Batch', FakeBatch):
                for opts in [dict(radius=.25,rows=143),dict(rows=120),
                             dict(rows=180,exhaustive=True,radius=0)]:
                    with self.assertRaises(ValueError):
                        search(db,reader,EXAMPLES[:2],**opts)
                fast = search(db,reader,EXAMPLES[:2],top=1,radius=.25,rows=144)
                slow = search(db,reader,EXAMPLES[:2],top=1,rows=72,exhaustive=True)
                self.assertEqual([d['ranked']for d in fast['answers']],[d['ranked']for d in slow['answers']])
                self.assertTrue(fast['approximate'])
                self.assertFalse(slow['approximate'])
                self.assertEqual([a['ranked'][0]['sheet']for a in fast['answers']],
                                 [clips[2].key, clips[0].key])
                self.assertEqual((fast['logical_rows'],slow['logical_rows']),(96,72))
                self.assertEqual((fast['positions'],slow['positions']),(80,60))
            with patch('bank_query.local_reader')as load,patch('sys.stderr'):
                with self.assertRaises(SystemExit):
                    main([str(f),'--model','w','--radius','.5','--rows','71','-q',EXAMPLES[0]])
                load.assert_not_called()


if __name__=='__main__':
    unittest.main()
