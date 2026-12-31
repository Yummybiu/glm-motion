import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ask_instant import EXAMPLES
from bounded_topk import main, reduce_top, search
from instant_search import build
from instant_store import Store
from test_ask_instant import temporary
from test_branch_topk import reference, value
from test_guarded_branches import rows
from test_instant_search import Toy


def check(table,top):
    return reduce_top({k:p[1] for k,p in table.items()},lambda k:table[k][0],top)


class Bounded(unittest.TestCase):
    def test_strict_cut_and_within_clip_tie(self):
        items=dict(a=rows([1,1,-1,-1,-1,-1],[9,9,-1,-1,-1,-1]),
                   b=value(3),c=value(2),d=value(2),e=value(1))
        keep,checked,bound,cut=check(items,2)
        self.assertEqual(checked,list('abcd'))
        self.assertEqual(keep,[(3.,'b',0),(2.,'c',0),(2.,'d',0)])
        self.assertEqual((bound,cut),(1.,2.))

    def test_zero_refuses_and_one_order_can_be_wrong(self):
        self.assertEqual(check(dict(t=value(0)),1),([],[],0.,None))
        table=dict(a=rows([-1.]*6,[9.]*6), b=value(1))
        self.assertEqual(check(table,1),([(1.,'b',0)],['a','b'],None,1.))

    def test_reference(self):
        rng=random.Random(107)
        for _ in range(120):
            table={str(i):rows(*[[rng.randrange(-5,12)/2 for _ in range(6)]for _ in range(2)])
                   for i in range(rng.randrange(1,21))}
            for k in [1,3,5,50]:
                got,used,upper,cut=check(table,k)
                self.assertEqual(tuple(t[1]for t in got),reference(table,k))
                for score,key,i in got:
                    a,b=table[key]
                    self.assertEqual(score,min(a[i][0]-a[i][1],b[i][1]-b[i][0]))
                self.assertEqual(len(set(used)),len(used))
                if upper is not None:
                    self.assertTrue(upper<=0 or (cut is not None and upper<cut))

    def test_invalid(self):
        for k in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                check({'a':value(1)},k)
        for bad in [{},{'k':[]},{'k':value(float('nan'))[1]}]:
            with self.assertRaises(ValueError):
                reduce_top(bad,lambda k:[],1)

    def test_private_store(self):
        class FakeBatch:
            cost={'inputs':100}
            def __init__(self,r,qs,mode,orders):
                self.flip=orders[0]
                self.identity='order'+str(self.flip)
                assert mode=='serial' and len(orders)==1
            def read(self,tensor):
                v=tensor[0]
                scores=value(v)
                return [[scores[int(self.flip)]]]
        with TemporaryDirectory()as d:
            root=Path(d)
            f=root/'clips.db'
            reader=Toy()
            items=[temporary(root,i)for i in [3,1,2]]
            with Store(f,reader.revision)as db:
                build(db,items,reader)
            with Store(f,readonly=True)as db,patch('bounded_topk.Batch',FakeBatch):
                with self.assertRaises(ValueError):
                    search(db,reader,EXAMPLES[:2],rows=71)
                result=search(db,reader,EXAMPLES[:2],rows=72,top=1)
                self.assertEqual(result['logical_rows'],48)
                self.assertEqual(result['positions'],800)
                for answer in result['answers']:
                    self.assertEqual(answer['ranked'][0]['sheet'],items[0].key)
                    self.assertEqual(answer['ranked'][0]['selected_site'],0)
                    self.assertEqual(answer['max_unread'],2.)
            with patch('bank_query.local_reader')as read,patch('sys.stderr'):
                with self.assertRaises(SystemExit):
                    main([str(f),'--rows','35','--model','model','-q',EXAMPLES[0]])
                read.assert_not_called()


if __name__=='__main__':
    unittest.main()
