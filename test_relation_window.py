import itertools
import math
import random
import unittest

from relation_window import Decision, cyclic_margins, ordered


def enumerate_all(rows, limit, cut, secondary, before, contrast):
    candidates = []
    possible = False
    for (i,t,a,b),(j,u,c,d) in itertools.combinations(rows,2):
        if u-t > limit:
            continue
        possible = True
        passes = (a>cut[0], d>cut[1])
        if before and not all(passes):
            continue
        scores = (a-b,d-c) if contrast else (a,d)
        key = tuple(sorted(scores)) if secondary else (min(scores),)
        candidates.append(((i,j),(t,u),scores,key,passes))
    if not candidates:
        return Decision('no_eligible_pair' if possible else 'no_pair')
    top = max(x[3] for x in candidates)
    choices = [x for x in candidates if x[3]==top]
    if len(choices)>1:
        return Decision('tie', priority=top)
    x = choices[0]
    if contrast and min(x[2])<=0:
        return Decision('no_contrast',*x)
    return Decision('review' if all(x[-1]) else 'below_cut',*x)


class Relations(unittest.TestCase):
    def test_alignment(self):
        rows = [[3,5,11,7,2], [6,12,8,3,4], [13,9,4,5,7], [10,5,6,8,14], [6,7,9,15,11]]
        self.assertEqual(cyclic_margins(rows),(1,3,9,5))
        rows[1][0] -= 5
        self.assertEqual(cyclic_margins(rows),(1,2,9,5))
        for bad in ([],[[1],[2]],[[0]*2]*3,[[0,0,float('nan')]]*3):
            with self.assertRaises(ValueError):
                cyclic_margins(bad)

    def test_tied_ends_and_boundary(self):
        rows = [[2,-1,5,1],[9,73,0,9],[10,149,0,12]]
        a = ordered(rows, max_ticks=150, cut=[1,1])
        self.assertEqual(a, Decision('tie',priority=(4,)))
        b = ordered(rows, max_ticks=150, cut=[1,1], secondary=True)
        self.assertEqual((b.status,b.frames,b.clock),('review',(2,10),(-1,149)))
        self.assertEqual(ordered(rows, max_ticks=149, cut=[1,1]).frames,(2,9))
        rows[-1][-1]=9
        self.assertEqual(ordered(rows, max_ticks=150, cut=[1,1], secondary=True).status,'tie')

    def test_saturated_right_needs_runner_up_left(self):
        rows = [[0,0,10,0],[1,1,7,0],[2,2,0,3]]
        self.assertEqual(ordered(rows, max_ticks=2, cut=[1,1]).status,'tie')
        self.assertEqual(ordered(rows, max_ticks=2, cut=[1,1],secondary=True).frames,(0,2))

    def test_gates_order_reversal_and_no_support(self):
        rows=[[0,0,2,0],[1,1,0,8]]
        forward=ordered(rows, max_ticks=1, cut=(2,0))
        self.assertEqual((forward.status,forward.passes),('below_cut',(False,True)))
        self.assertEqual(ordered(rows,max_ticks=1,cut=[2,0],prefilter=True).status,'no_eligible_pair')
        self.assertEqual(ordered([[i,t,b,a]for i,t,a,b in rows],max_ticks=1,cut=[0,0]).status,'no_contrast')
        self.assertEqual(ordered([[0,0,2,2],rows[1]],max_ticks=1,cut=[0,0]).status,'no_contrast')
        self.assertEqual(ordered([],max_ticks=1,cut=[0,0]),Decision('no_pair'))
        self.assertEqual(ordered([[0,0,4,0],[3,12,0,5]],max_ticks=11,cut=[0,0]),Decision('no_pair'))

    def test_checks(self):
        good=[1,2,3,4]
        for x in ([2,2,5,6],[1,6,5,1],[3,4,math.inf,1],[4,5,True,0],[4,9,1e308,-1e308]):
            with self.assertRaises(ValueError):
                ordered([good,x],max_ticks=12,cut=[1,2])
        for arg in ({'cut':[1]}, {'cut':[math.nan,0]}, {'max_ticks':0}, {'secondary':1}):
            with self.assertRaises(ValueError):
                ordered([good], **dict({'cut':[0,0],'max_ticks':5},**arg))

    def test_equivalent_to_exhaustive(self):
        rng=random.Random(3105)
        for _ in range(500):
            n=rng.randrange(26)
            rows=[[i,t,rng.randint(-6,7),rng.randint(-5,9)]for i,t in
                  enumerate(sorted(rng.sample(range(100),n)))]
            w=rng.randint(1,110)
            cut=[rng.randint(-5,6),rng.randint(-5,6)]
            for s,p,c in itertools.product((False, True),repeat=3):
                actual=ordered(iter(rows),max_ticks=w,cut=cut,secondary=s,prefilter=p,contrast=c)
                self.assertEqual(actual, enumerate_all(rows,w,cut,s,p,c))


if __name__ == '__main__':
    unittest.main()
