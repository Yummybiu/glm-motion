from unittest import TestCase
from itertools import permutations
import contrast_visit as c


def proposal(j):
    return c.Proposal('obs'+str(j),10+5*j,j/6,1-j/6,.5)


def run(answers,feedback='active',budget=4,group=('visible','contact')):
    pool = tuple(proposal(j) for j in range(7))
    calls = []
    def observe(k):
        calls.append(k)
        return answers[len(calls)-1]
    result = c.visit(pool,*group,observe,budget=budget,feedback=feedback)
    assert calls == [r.point.key for r in result]
    return result


class Counterexamples(TestCase):
    def test_pairs(self):
        y = c.Vote(2.,3.)
        n = c.Vote(-1.,3.)
        x = c.Vote(5.,-4.)
        self.assertEqual(y.margins,(2.,-3.))
        self.assertEqual(n.margins,(-1.,-3.))
        self.assertEqual(x.margins,(-4.,4.))
        self.assertEqual(c.Vote(None,1).margins,(None,None))
        items = run([y,x,n,None])
        self.assertEqual(c.select(items,positive=True),items[:2])
        self.assertEqual(c.select(items,distinct=True),items[:2])

    def test_exhaustion(self):
        self.assertEqual(run([],budget=0),())
        self.assertEqual(c.select(()),(None,None))
        a = run([None]*7,budget=11)
        self.assertEqual(len(a),7)
        self.assertEqual(len({t.point.key for t in a}),7)
        self.assertEqual(c.select(a,distinct=True),(None,None))

    def test_order_and_tie(self):
        a,b = proposal(1),proposal(2)
        r = [c.Look(p,0,c.Vote(1,0),1.) for p in (a,b)]
        for t in permutations(r):
            self.assertEqual(c.select(t),(r[0],r[0]))
            self.assertEqual(c.select(t,distinct=True),tuple(r))
            self.assertEqual(c.select(t,positive=True),(None,None))
        self.assertEqual(c.select(r[:1],distinct=True),(None,None))

    def test_only_one_side(self):
        r = run([c.Vote(1,3)]*4)
        self.assertEqual([q.goal for q in r],[0,1,1,1])
        self.assertIsNone(c.select(r,positive=True)[1])
        self.assertEqual(c.select(r,distinct=True,positive=True),(None,None))
        w = run([c.Vote(1,-2)]*4)
        self.assertEqual([q.goal for q in w],[0,1,0,0])

    def test_precommit(self):
        a,b = c.Vote(2,1),c.Vote(3,-2)
        f = lambda rs:[q.point.key for q in rs]
        x,y = run([a]*4),run([b]*4)
        self.assertEqual(f(x[:2]),f(y[:2]))
        self.assertNotEqual(f(x[2:]),f(y[2:]))
        self.assertEqual(f(x),f(run([b]*4,'inverted')))
        self.assertEqual(f(run([a]*4,'fixed')),f(run([b]*4,'fixed')))
        self.assertEqual(f(x[:3]),f(run([a,a,b,b])[:3]))

    def test_determinism(self):
        a,b = c.Vote(1.,2.),c.Vote(1.,-1.)
        data = tuple(proposal(j)for j in range(4))
        for mode in ('active','inverted','fixed'):
            for weak,strong in [('visible','hold'),('visible','whole'),('hold','whole'),('contact','whole')]:
                def read(k):
                    return a if k in ('obs0','obs1') else b
                views = {c.visit(pool,weak,strong,read,feedback=mode)for pool in permutations(data)}
                self.assertEqual(len(views),1)
                result = c.select(views.pop())
                self.assertEqual([z.vote for z in result],[a,b])

    def test_no_implicit_retry(self):
        pool = tuple(proposal(j)for j in range(3))
        seen = []
        def read(k):
            seen.append(k)
            raise RuntimeError('interrupted')
        with self.assertRaises(RuntimeError):
            c.visit(pool,'visible','contact',read)
        self.assertEqual(len(seen),1)

    def test_validation(self):
        bad = (False,'yes',float('inf'),float('nan'),1.1e9)
        for val in bad:
            with self.assertRaises(ValueError):
                c.Vote(val,None)
            with self.assertRaises(ValueError):
                c.Proposal('x',1,1,0,val)
        with self.assertRaises(ValueError):
            c.Proposal('x',1,2,0,.2)
        for opts in (dict(feedback='model'),dict(budget=True),dict(budget=-1)):
            with self.assertRaises(ValueError):
                c.visit((),'visible','whole',lambda k:None,**opts)
        p = proposal(2)
        for other in (p, c.Proposal('y',p.time,.5,.5,.5),c.Proposal(p.key,2,.5,.5,.5)):
            with self.assertRaises(ValueError):
                c.visit((p,other),'visible','whole',lambda k:None)
        for pair in (('contact','visible'),('hold','hold'),('hold','phone')):
            with self.assertRaises(ValueError):
                c.visit((),*pair,lambda k:None)
        with self.assertRaises(ValueError):
            c.visit((p,),'hold','whole',lambda k:(1,1))
        with self.assertRaises(ValueError):
            c.select((p,))
