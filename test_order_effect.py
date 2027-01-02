from unittest import TestCase
from itertools import product
from order_effect import balance, opposite, recommend

def from_contrasts(a,b,c,d,gate=False):
    out=[]
    for i,j in product((1,-1),repeat=2):
        aligned=a+b*i+c*j+d*i*j
        raw=aligned*j*(1 if gate else i)
        out.append((raw+9,9,32 if raw>=0 else 33))
    return out


class OrderEffects(TestCase):
    def test_invert(self):
        for x in product(range(-1,2),repeat=4):
            for gate in (True,False):
                z=balance(from_contrasts(*x,gate),existence=gate)
                self.assertEqual((z.evidence,z.display,z.mapping,z.interaction),x)
                self.assertEqual(z.displays,(x[0]+x[1],x[0]-x[1]))
                self.assertEqual(z.mappings,(x[0]+x[2],x[0]-x[2]))
                self.assertEqual(z.letter_a,x[2 if gate else 3])

    def test_image_order_and_letter(self):
        raw=from_contrasts(-2,1,-2,7)
        a=balance(raw)
        b=balance(raw[2:]+raw[:2])
        self.assertEqual(a.answer,-b.answer)
        self.assertEqual(b.letter_a,7)
        self.assertEqual(a.display,b.display)
        self.assertEqual(a.stable,0)
        self.assertEqual(a.answer,-1)
        self.assertEqual(balance([raw[1],raw[0],raw[3],raw[2]]).answer,1)
        self.assertEqual(balance(from_contrasts(5,1,1,1)).stable,1)
        self.assertEqual(balance(from_contrasts(-4,1,1,1)).stable,-1)
        self.assertEqual(balance(from_contrasts(3,-1,-1,-1)).stable,0)

    def test_abstain(self):
        raw=from_contrasts(5,0,1,-2)
        bad=raw[:3]+[(1,0,84)]
        self.assertIsNone(balance(bad))
        self.assertEqual(recommend(balance(bad),balance(raw,existence=True)),0)
        self.assertEqual(recommend(balance(raw),balance(bad,existence=True)),0)
        self.assertEqual(opposite(None,None),0)
        self.assertEqual(balance([(2,1,1)]*4,ids=(1,3)).answer,0)

    def test_gating(self):
        for a,b in product((-1,0,1),repeat=2):
            z=balance(from_contrasts(a,0,0,0))
            yes=balance(from_contrasts(b,0,0,0,True),existence=True)
            self.assertEqual(recommend(z,yes),a if b>0 else 0)
            self.assertEqual(opposite(z,balance(from_contrasts(b,0,0,0))),int(a>b)-int(a<b))
            with self.assertRaises(ValueError):opposite(z,yes)
            with self.assertRaises(ValueError):recommend(yes,z)

    def test_bad_rows(self):
        for row in ((float('nan'),0,32),(False,0,32),(4,5,32),(11,6,33),(1,2,True),
                    (4,3,-1),(7,1,32.),(2,3),'abc',(float('inf'),0,32)):
            with self.assertRaises(ValueError):balance([row]*4)
        for kwargs in (dict(ids=(32,32)),dict(ids=(32,)),dict(ids=(32,False)),dict(existence=1)):
            with self.assertRaises(ValueError):balance([(1,0,32)]*4,**kwargs)
        with self.assertRaises(ValueError):balance([(1,0,32)]*3)


if __name__=='__main__':
    import unittest
    unittest.main()
