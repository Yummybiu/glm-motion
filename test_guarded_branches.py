import itertools
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

from guarded_branches import Guard, Review, inspect, replay, tolerance, main


def rows(v, u=None):
    return [[[x,0.,32] for x in v], [[1.,x+1,33] for x in (v if u is None else u)]]


class Gate(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(inspect(rows([2,1,0,0,0,0]),.5),Guard(0,1,2,('rival',)))
        self.assertEqual(inspect(rows([1,1,0,0,0,0]),.5).reasons,('tie',))
        a=inspect(rows([-.75,-3,-3,-3,-3,-3]),.75)
        self.assertEqual(a.reasons,('threshold',))
        self.assertFalse(inspect(rows([-1,-4,-6,-6,-6,-6]),.75).repeat)
        self.assertEqual(inspect(rows([1]*6,[0]*6),0).reasons,('tie','threshold'))
        self.assertEqual(inspect(rows([5,4,2,2,2,2],[1,5,3,3,3,3]),.5),Guard(1,2,4,()))
        self.assertEqual(inspect(rows([0,0,0,-2,-3,-4]),.5).winner,None)

    def test_no_silent_changes_within_radius(self):
        eps=.75
        checked=0
        for x,y in itertools.product([-3,-1,0,.25,1,1.5,3,4], repeat=2):
            orig=[x,y,-10.,-7,-5,-6]
            flag=inspect(rows(orig),eps)
            if flag.repeat:
                continue
            # min of two independently perturbed margins is always in this interval.
            for offset in itertools.product([-eps,eps],repeat=6):
                a=inspect(rows([u+v for u,v in zip(orig,offset)]),0)
                self.assertEqual((flag.winner,flag.maximum>0),(a.winner,a.maximum>0))
                checked+=1
        self.assertGreater(checked,1000)

    def test_invalid(self):
        for bad in [True,-.01,float('inf'),float('nan'),'0',None]:
            with self.assertRaises(ValueError):
                tolerance(bad)
        for bad in [[],rows([1]*5),rows([1]*6,[1]*5),rows([float('nan')]*6),
                    [[[0,0,True]]*6]*2, [[[1e308,-1e308,32]]*6]*2]:
            with self.assertRaises(ValueError):
                inspect(bad,0)

    def test_ask(self):
        stable=rows([4,1,1,1,1,1])
        tie=rows([2]*6)
        replies=[]
        def lookup(i):
            replies.append(i)
            return stable
        values, flags=replay([stable,tie,stable,tie],lookup,.75)
        self.assertEqual(replies,[1,3])
        self.assertEqual(values,[stable]*4)
        self.assertEqual([v.repeat for v in flags],[False,True,False,True])
        with self.assertRaises(ValueError):
            replay([tie],lambda _:[],.01)
        with patch('guarded_branches.Batch') as plan:
            plan.side_effect=lambda r,q,m:NS(identity=m,cost={'inputs':8},
                read=lambda _: [stable,tie] if m=='tree' else [stable])
            api=Review(NS(revision='w'),['合掌','拿手机'],.5)
            with self.assertRaises(ValueError):
                api.ask(NS(revision='old'))
            with self.assertRaises(ValueError):
                api.ask(NS(revision='w',clips=lambda:{}))
            db=NS(revision='w',clips=lambda:{'a':'data'},block=lambda key:b'xyz')
            with patch('guarded_branches.result'),patch('guarded_branches.locate',side_effect=lambda *a:{}):
                doc=api.ask(db)
            self.assertEqual([v['reader']for v in doc['answers']],['tree','serial'])
            self.assertEqual(doc['positions'],16)
            self.assertEqual(doc['serial_rechecks'],1)
            self.assertEqual(doc['logical_rows'],36)
            self.assertTrue(doc['approximate'])

    def test_no_load_below_budget(self):
        with patch('instant_store.Store')as cls,patch('bank_query.local_reader')as reader,patch('sys.stderr'):
            cls.return_value.__enter__.return_value.clips.return_value={'a':'data'}
            with self.assertRaises(SystemExit):
                main(['path','--model','w','--rows','23','--radius','.5','-q','合掌'])
            reader.assert_not_called()


if __name__=='__main__':
    unittest.main()
