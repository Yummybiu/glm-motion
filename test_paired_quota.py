import itertools
import random
import unittest

from paired_quota import Ranked, bounds, truncate


def brute(rows,quota):
    all_sets=[]
    for group in itertools.combinations(rows,min(quota,len(rows))):
        all_sets.append((sum(x.score for x in group),{x.clip for x in group if x.correct}))
    best=max(s for s,_ in all_sets)
    return [s for q,s in all_sets if q==best]


class QuotaTests(unittest.TestCase):
    def test_joint_random(self):
        rng=random.Random(9843)
        for _ in range(750):
            a,b=([Ranked(str(i),rng.choice([-1,0,1]),rng.random()<.7)
                  for i in range(7) if rng.random()<.91]for _ in range(2))
            u,v=rng.randrange(9),rng.randrange(9)
            x,y=brute(a,u),brute(b,v)
            actual=bounds(a,b,u,v)
            for name,values in (('first',list(map(len,x))),('second',list(map(len,y))),
                                ('paired',[len(i&j)for i in x for j in y])):
                self.assertEqual(actual[name],(min(values),max(values)))

    def test_shared_slots(self):
        a,b=[Ranked('0',1,True),Ranked('1',1,True)],[Ranked('0',1,True),Ranked('1',1,True)]
        self.assertEqual(bounds(a,b,1,1)['paired'],(0,1))
        self.assertEqual(bounds(a,b,1,2)['paired'],(1,1))

    def test_short(self):
        x=bounds([],[],3,4)
        self.assertEqual(x['missing'],(3,4))
        self.assertEqual(x['paired'],(0,0))

    def test_invalid(self):
        row=Ranked('a',1,True)
        with self.assertRaises(ValueError):truncate([row,row],1)
        with self.assertRaises(ValueError):truncate([row],-1)
        with self.assertRaises(ValueError):Ranked('k',float('nan'),True)
        with self.assertRaises(ValueError):Ranked('',1,False)


if __name__=='__main__':
    unittest.main()
