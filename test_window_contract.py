"""Small offline tests. No videos, inference, labels from the development set or network."""
import random
import unittest
from window_contract import (SECOND, us, validate_time, width, four, make_slots,
                             validate_run, plan_query, audit_reach, check_decision,
                             evaluate, paired, miss_capacity)


def spans(offset=0):
    return tuple((us(offset), us(offset+w)) for w in (.75, 1.5, 3, 6, 12, 24, 48, 96))


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.t = tuple(range(0, us(120)+1, us(.25)))
        self.a = spans()
        self.f = ('u', 'v', 'w', 'x')
        self.times = dict.fromkeys(self.f, self.t)
        self.b = dict.fromkeys(self.f, self.a)
        self.z = dict.fromkeys(self.f, (0.,)*len(self.t))

    def test_precision_and_monotone(self):
        self.assertEqual(us(107.273833), 107273833)
        for x in [1e-8, float("nan"), float("inf"), True]:
            with self.assertRaises(ValueError):
                us(x)
        for a in [(), (1, 1), (1, 0), (-1, 2), (0., 2.)]:
            with self.assertRaises(ValueError):
                validate_time(a)

    def test_ties_repeats(self):
        self.assertEqual(four((0, us(.5), us(1)), (0, us(1))), (0, 1, 1, 2))
        self.assertEqual(four((0, 2, 4, 6, 8), (0, 8)), (0, 1, 2, 3))

    def test_original_slot_order(self):
        rev = self.a[::-1]
        z = make_slots(self.t[-1], rev)
        self.assertEqual([r.role for r in z], ['keep','local','keep','global']*2)
        self.assertEqual(z[-3].starts[-1], us(3))
        self.assertEqual(z[-1].starts[-1], us(119.25))
        validate_run(z, rev)
        with self.assertRaises(ValueError):
            validate_run(z, [(us(24),us(120)), *rev[1:]])

    def test_end_is_not_rounded_up(self):
        z = make_slots(us(120)-1, self.a, "free4")
        self.assertEqual(z[0].starts[-1], us(119))
        self.assertEqual(z[-1].starts, (0,))

    def test_width_grid_and_count(self):
        slots = make_slots(self.t[-1], self.a, "free4")
        for changes in ([*self.a[1:]], [(0, us(.5)), *self.a[1:]],
                        [(1, us(.75)+1), *self.a[1:]],
                        [s.place(s.starts[-1]) for s in slots]):
            with self.assertRaises(ValueError):
                validate_run(slots, changes)
        with self.assertRaises(ValueError):
            make_slots(us(120), [(us(.1), us(.85)), *self.a[1:]])
        with self.assertRaises(ValueError):
            make_slots(us(120), self.a, "unlimited")

    def test_duplicate_scale_conflict(self):
        anchors = [(0,us(.75)),(us(3),us(3.75)),*self.a[2:]]
        slots = make_slots(us(120), anchors, "free4")
        self.assertNotIn(us(2.75), slots[0].starts)
        self.assertIn(us(2.5), slots[0].starts)
        with self.assertRaises(ValueError):
            validate_run(slots, [slots[0].place(us(1)), slots[1].place(us(1.25)), *anchors[2:]])

    def test_geometry_half_intersection(self):
        x = make_slots(us(120), self.a)
        self.assertEqual(audit_reach(x, (0, us(.375))), (0,))
        self.assertEqual(audit_reach(x, (0, us(.375)-1)), ())
        self.assertEqual(audit_reach(x, (us(60), us(62))), ())
        self.assertTrue(audit_reach(make_slots(us(120),self.a,'free4'), (us(60),us(62))))

    def test_misses_compete_for_a_slot(self):
        anchors = make_slots(us(120), self.a, "free4")
        events = [(us(i), us(i+.5)) for i in range(75, 83)]
        self.assertTrue(all(audit_reach(anchors, g) == (0,) for g in events))
        self.assertEqual(miss_capacity(anchors, events), 1)
        self.assertEqual(miss_capacity(anchors, [(us(100),us(101))]), 1)
        self.assertEqual(miss_capacity(anchors, []), 0)
        with self.assertRaises(ValueError):
            miss_capacity(anchors, [self.a[0]])

    def test_four_move_limit_with_five_widths(self):
        anchors = make_slots(us(120), self.a, "free4")
        events = [(us(72),us(72+w)) for w in (.75, 1.5, 3, 6, 12)]
        self.assertTrue(all(audit_reach(anchors, g) for g in events))
        self.assertEqual(miss_capacity(anchors,events),4)

    def test_reach_vs_exhaustive_checked_label_only(self):
        gen = random.Random(73531)
        for policy in ('fixed4','free4'):
            slots = make_slots(us(120), self.a, policy)
            for i in range(110):
                a = gen.randrange(0, us(120))
                b = a + gen.randrange(us(.2), us(10))
                def ok(s, t):
                    x,y = s.place(t)
                    return 2 * max(0,min(y,b)-max(x,a)) >= max(b,y)-min(a,x)
                ids = tuple(j for j, s in enumerate(slots) if any(ok(s,t) for t in s.starts))
                self.assertEqual(audit_reach(slots,(a,b)), ids)

    def test_complete_signals(self):
        few = {self.f[0]: self.z[self.f[0]]}
        for old, delta in [(few,None), (self.z,few), (self.z,{}),
                           (dict(self.z,u=(0.,)),None),
                           (dict(self.z,u=(float('nan'),)*len(self.t)),None)]:
            with self.assertRaises(ValueError):
                plan_query(self.f,self.times,self.b,old,delta)
        with self.assertRaises(ValueError):
            plan_query(self.f, self.times, dict(self.b, y=self.a), self.z)

    def test_constant_is_neutral(self):
        for policy in ('fixed4','free4'):
            self.assertEqual(plan_query(self.f, self.times, self.b, self.z, self.z, policy),self.b)
        g = random.Random(9344)
        scores = {u: [g.random() for _ in self.t] for u in self.f}
        a = plan_query(self.f, self.times, self.b, scores)
        b = plan_query(self.f, self.times, self.b, scores, self.z)
        self.assertEqual(a,b)

    def test_motion_can_move_only_four(self):
        impulse = [float(t == us(70)) for t in self.t]
        for policy in ("free4","fixed4"):
            v = plan_query(self.f,self.times,self.b,self.z,dict.fromkeys(self.f,impulse), policy)
            for u, data in v.items():
                self.assertTrue(0 < sum(i!=j for i,j in zip(data,self.b[u])) <= 4)
                self.assertEqual(list(map(width,data)),list(map(width,self.a)))
                self.assertGreater(data[0][0],0)
                validate_run(make_slots(self.t[-1], self.b[u], policy),data)

    def test_anticipation_cutoff_and_latency(self):
        t = (0, us(.5), us(1), us(1.25), us(1.5))
        check_decision(t,[0,2],2,3,SECOND,"anticipate",us(.249))
        check_decision(t,[0,2,4],4,3,us(1.5),"revisit")
        for read,last,now,mode,dt in [([0,2],2,SECOND,"anticipate",us(.25)),
                ([0,2,3],3,us(1.25),"anticipate",0), ([0,2,4],2,SECOND,"anticipate",0),
                ([0,2],2,SECOND,"revisit",0), ([0,2,4],4,us(1.5),"anticipate",0),
                ([0,2],2,us(.5),"anticipate",0), ([0,2],2,SECOND,"anticipate",-1)]:
            with self.assertRaises(ValueError):
                check_decision(t,read,last,3,now,mode,dt)

    def test_paired_score_and_file_binding(self):
        scores = [0.]*32
        # Independent file w supplies a fifth distractor after suppression on u.
        scores[16] = .5
        labels = {u:[] for u in self.f}
        labels['v'] = [(0,us(.375))]
        miss = evaluate(self.f,self.b,labels,scores)
        self.assertTrue(miss.covered)
        self.assertFalse(miss.five)
        self.assertEqual(miss.order, (16,0,2,4,6))
        scores[8]=1.
        hit = evaluate(self.f,self.b,labels,scores)
        self.assertTrue(hit.first and hit.five)
        self.assertEqual(hit.order[0],8)
        self.assertNotIn(9,hit.order)
        self.assertIn(0,hit.order)
        m = paired({'q':miss,'r':hit},{'q':hit,'r':miss})
        self.assertEqual(m['five']['gained'],['q'])
        self.assertEqual(m['five']['lost'],['r'])
        with self.assertRaises(ValueError):
            paired({'q':miss},{'r':hit})
        with self.assertRaises(ValueError):
            evaluate(self.f,self.b,labels,scores[:-1])

    def test_disjoint_instances_not_joined(self):
        gt = dict.fromkeys(self.f,[(0,us(.25)),(us(.5),us(.75))])
        self.assertFalse(evaluate(self.f,self.b,gt,[0.]*32).covered)


if __name__ == "__main__":
    unittest.main()
