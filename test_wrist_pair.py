import unittest

import wrist_pair as wp


def question(value):
    return [[value, 0, 32 if value > 0 else 33], [0, value, 33 if value > 0 else 32]]


class Ordering(unittest.TestCase):
    def test_questions_are_exhaustive(self):
        for count, dual in ((12, False), (8, True)):
            q = list(wp.prompts(dual))
            self.assertEqual(len(q), count)
            self.assertEqual(len(dict(q)), count)
            self.assertEqual(len(set(t for _, t in q)), count)
            for tag, text in q:
                self.assertIn(wp.REQUESTS[tag[:-2]], text)
                self.assertIn(wp.BINARY[int(tag[-1])], text)
                if dual:
                    self.assertIn("只判断第" + "一二"[int(tag[-2])] + "张", text)

    def test_exchange_keeps_identity(self):
        ab = question(5) + question(-2) + question(3) + question(4)
        ba = question(-4) + question(1) + question(4) + question(3)
        a,b = wp.align(ab, ba, "hold")
        self.assertEqual([wp.summarize(x)["mean"] for x in (a,b)], [3., -3.])
        self.assertEqual([wp.summarize(x)["both"] for x in (a,b)], [1, -1])
        self.assertEqual(wp.align(ba, ab, "hold"), (b[::-1], a[::-1]))
        self.assertEqual([wp.summarize(x)["mean"] for x in wp.align(ab, ba, "visible")], [3, 4])

    def test_duplicating_front_does_not_confirm(self):
        ab = question(5) + question(-2) + question(3) + question(4)
        for t in wp.align(ab, ab, "hold"):
            self.assertFalse(wp.summarize(t)["agreements"])
            self.assertEqual(wp.summarize(t)["both"], 0)

    def test_semantic_order_vs_letter_order(self):
        a,b = wp.Decision(3., -1.),wp.Decision(2., 1.)
        self.assertEqual(wp.summarize((a,b)), dict(mean=1.25, agreements=True, both=1, all=0))
        self.assertEqual(wp.Decision(2.,0.).stable, 0)
        self.assertEqual(wp.summarize((wp.Decision(-2.,-3.),wp.Decision(-1.,0.)))['all'], 0)

    def test_unknown_prediction_is_never_negative(self):
        a = question(5) + question(-2) + question(3) + question(4)
        b = question(6) + question(-1) + question(2) + question(5)
        b[2][-1] = 128
        first,second = wp.align(a,b,"hold")
        self.assertIsNone(first[1])
        self.assertIsNone(wp.summarize(first))
        self.assertEqual(wp.summarize(second)["both"], 0)

    def test_invalid_floats_shapes_roles(self):
        for v in [float("inf"), float("nan"), True, -2.e6, None, "1"]:
            with self.assertRaises(ValueError):
                wp.Decision(v, 1)
        for bad in ((), [[0,0,32]]*4, [[0,0,32.5]]*12, [[1,0,-1]]*12, [[True,0,32]]*12):
            with self.assertRaises(ValueError):
                wp.unpack(bad)
        with self.assertRaises(ValueError):
            wp.align([], [], "phone")
        with self.assertRaises(ValueError):
            wp.summarize([0,1])
        with self.assertRaises(ValueError):
            list(wp.prompts(2))

    def test_single_occurrence_order(self):
        rec = wp.unpack(sum((question(i+1) for i in range(len(wp.REQUESTS))), []))
        self.assertEqual([rec[k+"0"].support for k in wp.REQUESTS], [1,2,3,4,5,6])


if __name__ == "__main__":
    unittest.main()
