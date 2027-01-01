import unittest
from contrast_visit import Vote
from predicate_reference import Example,Reference,Axis

class HistoricalTests(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for i in range(4):
            self.rows.extend((
                Example('a','pos'+str(i),Vote(8,-1),1,1),
                Example('b','hard'+str(i),Vote(8,-3),1,-1),
                Example('c','neg'+str(i),Vote(-4,-9),-1,-1),
                Example('d','neg'+str(i)+'b',Vote(-4,-9),-1,-1),
                Example('e','unsure'+str(i),Vote(9,-10),0,0),
                Example('f','blank'+str(i),Vote(None,None),1,-1),
                Example('z','leak'+str(i),Vote(-12,-55),1,1)))
        self.ref=Reference.from_history('hold','whole','z',self.rows)

    def test_histories(self):
        self.assertEqual(self.ref.first,Axis(8,8,2,6,False))
        self.assertEqual(self.ref.second,Axis(4,4,-2,1,False))
        uncond=Reference.from_history('hold','whole','z',self.rows,conditioned=False)
        self.assertEqual(uncond.second,Axis(12,4,-5,4,False))

    def test_owner(self):
        stripped=[r for r in self.rows if r.owner!='z']
        self.assertEqual(Reference.from_history('hold','whole','z',stripped),self.ref)
        with self.assertRaises(ValueError):
            self.ref.convert('b','hold','whole',Vote(8,-1))
        with self.assertRaises(ValueError):
            self.ref.convert('z','contact','whole',Vote(8,-1))

    def test_signed(self):
        def read(x,y,m='both'):
            return self.ref.convert('z','hold','whole',Vote(x,y),mode=m)
        self.assertEqual(read(8,-1),Vote(1,1))
        self.assertEqual(read(8,-3),Vote(1,-1))
        self.assertEqual(read(8,-1,'raw'),Vote(8,-1))
        self.assertEqual(read(8,-1,'strong'),Vote(8,1))
        self.assertEqual(read(8,-1,'unit'),Vote(8/6,-1))
        self.assertEqual(read(8,-1,'center'),Vote(6,1))
        self.assertEqual(read(8,-1,'misplaced'),Vote(1,-.5))
        self.assertEqual(read(8,None),Vote(1,None))
        self.assertEqual(read(None,-2),Vote(None,0))
        self.assertEqual(read(8,-1).margins,(1,-1))

    def test_fallback(self):
        rows=[Example(r.owner,r.key,Vote(0,0),r.weak,r.strong)for r in self.rows]
        for x in (rows,self.rows[:7],[]):
            t=Reference.from_history('hold','whole','z',x)
            self.assertTrue(t.first.fallback and t.second.fallback)
            self.assertEqual(t.convert('z','hold','whole',Vote(-2,7)),Vote(-2,7))

    def test_bad_history(self):
        for key in ('',' ',None):
            with self.assertRaises(ValueError):
                Example('a',key,Vote(0,0),0,0)
        with self.assertRaises(ValueError):
            Example('a','r',Vote(0,0),True,0)
        with self.assertRaises(ValueError):
            Reference.from_history('hold','whole','z',self.rows+self.rows[:1])
        with self.assertRaises(ValueError):
            Reference.from_history('whole','hold','z',self.rows)
        with self.assertRaises(ValueError):
            Axis(0,1,1,0,False)
        with self.assertRaises(ValueError):
            self.ref.convert('z','hold','whole',Vote(1,0),mode='max')
