from unittest import TestCase
from fractions import Fraction
from negative_scores import Gate,Negative


def data(n=12):
    return [Negative('dev','clip'+str(j//4),'ABCD'[j%4],float(j))for j in range(n)]


class NegativeBank(TestCase):
    def test_strict_on_ties(self):
        g=Gate.exclude('other','v1',data(9))
        r=g.evaluate('other','v1','A',8.)
        self.assertEqual((r.n,r.count,r.ties,r.numerator,r.denominator),(9,1,1,1,5))
        self.assertFalse(r.accepted)
        self.assertTrue(g.evaluate('other','v1','A',8.01).accepted)
        self.assertTrue(g.evaluate('other','v1','A',8.,limit=Fraction(1,5)).accepted)

    def test_empty(self):
        g=Gate.exclude('dev','v1',data())
        self.assertFalse(g.rows)
        self.assertEqual(g.evaluate('dev','v1','A',1.).reason,'insufficient')
        self.assertEqual(g.evaluate('dev','v1','A',None).reason,'missing')
        h=Gate.exclude('other','v1',data(8))
        self.assertEqual(h.evaluate('other','v1','D',12.).reason,'insufficient')

    def test_reference_units(self):
        def read(mode):
            g=Gate.exclude('other','v1',data(),mode=mode)
            return g.evaluate('other','v1','B',7.)
        self.assertEqual(read('role').n,3)
        self.assertEqual(read('worst').n,3)
        self.assertEqual(read('worst').count,2)
        r=read('balanced')
        self.assertEqual(Fraction(r.numerator,r.denominator),Fraction(9,16))
        self.assertNotEqual(read('pooled'),r)

    def test_group_order(self):
        d=data(27)
        for mode in ('role','pooled','worst','balanced'):
            a=Gate.exclude('other','x',d,mode=mode)
            b=Gate.exclude('other','x',d[::-1],mode=mode)
            r=[a.evaluate('other','x','A',s)for s in range(-1,30)]
            self.assertEqual(r,[b.evaluate('other','x','A',s)for s in range(-1,30)])
            self.assertEqual([x.accepted for x in r],sorted(x.accepted for x in r))

    def test_binding(self):
        g=Gate.exclude('other','v1',data())
        for user,rev,role in [('dev','v1','A'),('other','v2','A'),('other','v1','?')]:
            with self.assertRaises(ValueError):
                g.evaluate(user,rev,role,7.)
        for score in [True,float('inf'),float('nan'),'',-1.e9]:
            with self.assertRaises(ValueError):
                g.evaluate('other','v1','C',score)
        for cap in (.1,Fraction(0),Fraction(1)):
            with self.assertRaises(ValueError):
                g.evaluate('other','v1','A',7.,limit=cap)

    def test_malformed_reference(self):
        with self.assertRaises(ValueError):
            Gate('dev','a',tuple(data()))
        for rows in [data()+data(),data()+[Negative('x','clip0','A',-1.)],
                     data()+[False],data(2)+[Negative('x','clip0','C',1.)]]:
            with self.assertRaises(ValueError):
                Gate.exclude('other','v1',rows)
        with self.assertRaises(ValueError):
            Gate.exclude('other','v1',data(),mode='all')
