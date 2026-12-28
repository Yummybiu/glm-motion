import itertools
import math
import unittest
from unittest.mock import Mock

from selective_index import (Clip, aligned_logits, combine, distribution, plan, pose_choice,
                             pose_prior, retrieve, transition, utility)


def joint(p, bits):
    return math.prod(x if b else 1-x for x, b in zip(p, bits))


class SelectiveIndexTests(unittest.TestCase):
    def setUp(self):
        self.votes = [(0,0,0), (1,2,1), (0,1,2)]
        self.clips = [Clip("XYZ"[i], i*10, i*10+9, (i*10+1,i*10+4,i*10+7), v)
                      for i,v in enumerate(self.votes)]

    def test_exact_gain_by_enumeration(self):
        for p in itertools.product((0, .1, .3, .5, .9, 1), repeat=3):
            worlds = [(bits, joint(p, bits), transition(bits, 1))
                      for bits in itertools.product((0,1), repeat=3)]
            masses = [sum(w for _,w,c in worlds if c==z) for z in range(3)]
            for x,y in zip(distribution(p), masses):
                self.assertAlmostEqual(x,y)
            for i, (gain, movement) in enumerate(utility(p)):
                after = sum(max(sum(w for bits,w,c in worlds if c==z and bits[i]==b)
                                for z in range(3)) for b in (0,1))
                self.assertAlmostEqual(gain, after - max(masses))
                self.assertGreaterEqual(movement, 0)

    def test_one_request(self):
        reader = Mock(return_value=(0.,15.,2.))
        result = retrieve(self.clips,1,reader,classes=3)
        k = result["picked"]
        reader.assert_called_once_with(self.clips[k].key, self.clips[k].frames)
        self.assertEqual(result["verified"], self.clips[k].key)
        self.assertEqual(sum(a!=b for a,b in zip(result["prior_labels"], result["labels"])), 0
                         if result["prior_labels"][k] == 1 else 1)

    def test_query_can_change_choice(self):
        triples = [(0,0,0), (1,1,0), (2,2,0)]
        self.assertNotEqual(plan(triples,1,3)[0],plan(triples,2,3)[0])

    def test_provenance_and_no_match(self):
        response = lambda *_: (15.,0.,0.)
        rep = retrieve(self.clips,1,response,3,policy=0)
        self.assertEqual(rep["segments"], (("X",0,9),("Y",10,19)))
        self.assertEqual(retrieve(self.clips,1,response,3,policy=1)["segments"], ())
        rev = retrieve(self.clips[::-1],1,response,3,policy=0)
        self.assertEqual(rev["segments"], (("Z",20,29),("Y",10,19)))

    def test_missing_input_never_becomes_negative(self):
        for clip in [Clip("?",0,9,(1,2,10),(1,2,2)),Clip("?",0,9,(1,3,2),(1,1,1)),
                     Clip("?",0,9,(1,2,3),(1,2)),self.clips[0]]:
            reader = Mock()
            with self.assertRaises(ValueError):
                retrieve(self.clips[:2]+[clip],0,reader,3)
            reader.assert_not_called()
        with self.assertRaises(ValueError):
            retrieve(self.clips,0,lambda *_: (0.,float("nan"),0.),3)
        with self.assertRaises(ValueError):
            transition([0,None,1],1)

    def test_fusion_and_ties(self):
        self.assertEqual(pose_choice((2,1,0),3),2)
        self.assertAlmostEqual(sum(pose_prior((0,0,1),3)),1)
        self.assertEqual(combine((0,0,0),(0.,1.,0.),3),0)
        self.assertEqual(combine((0,0,0),(0.,1.,0.),3,False),1)
        self.assertEqual(combine((0,0,0),(0.,11.,0.),3),1)
        self.assertEqual(aligned_logits([[3,1,0],[1,0,3],[0,3,1]]),(3.,1.,0.))

    def test_invalid_inputs(self):
        for p in [(.1,.2),(-.01,1,0), (1,float("nan"),.2)]:
            with self.assertRaises(ValueError):
                utility(p)
        for policy in [3,False,"oracle"]:
            with self.assertRaises(ValueError):
                plan(self.votes,1,3,policy)
        with self.assertRaises(ValueError):
            plan(self.votes,3,3)
        with self.assertRaises(ValueError):
            aligned_logits([[0.,1.]])


if __name__=="__main__":
    unittest.main()
