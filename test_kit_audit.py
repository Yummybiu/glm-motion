"""Synthetic checks, plus a full recount if KIT_LABELS points at both ZIP files."""
import os
from pathlib import Path
import unittest

from kit_audit import BASIC, Event, candidate, events, pour_audit, report_for, shared


def record(*actions):
    seq = sorted(Event(*x) for x in actions)
    return seq, [x._replace(code=BASIC[x.code]) for x in seq]


BASE = [(1, 3, "r", 12), (4, 6, "l", 0), (6, 8, "r", 4), (8, 10, "r", 6)]


class KitAudit(unittest.TestCase):
    def test_pixel_change_uses_signed_values(self):
        import numpy as np
        from kit_frames import changed, count
        dark = np.zeros((2, 2, 3), dtype=np.uint8)
        light = dark.copy()
        light[1, 1] = 255
        self.assertEqual(changed(dark, light), .25)
        self.assertEqual(changed(light, dark), .25)
        self.assertEqual(count({174: [(True, .03), (False, .05)]})["correct"], [1, 2, 1])

    def test_half_open_and_null(self):
        self.assertEqual(events({"right_hand": [0, None, 4, 3, 9], "left_hand": [0, None, 9]}),
                         [Event(4, 9, "r", 3)])
        with self.assertRaises(ValueError):
            events({"right_hand": [0, 0, 0], "left_hand": [0, 1, 3]})
        self.assertFalse(shared([Event(4, 6, "l", 0)], Event(1, 4, "r", 0)))

    def test_lift_not_hold(self):
        x = candidate(*record(*BASE))
        self.assertTrue(x["exact"] and x["separate"] and not x["shared_target"])
        self.assertEqual(x["same"].name, "knife")
        self.assertEqual(x["other"].name, "board")
        v = record(BASE[0], (4, 6, "l", 11), *BASE[2:])
        self.assertEqual(candidate(*v)["reason"], "missing_other")

    def test_shared_board_is_not_unique(self):
        v = record((1, 4, "l", 0), (2, 4, "r", 0), (5, 6, "r", 2), *BASE[2:])
        x = candidate(*v)
        self.assertTrue(x["separate"] and x["exact"] and x["shared_target"])
        v = record((1, 4, "l", 0), (2, 4, "r", 0), *BASE[2:])
        self.assertEqual(candidate(*v)["reason"], "same_object_board")

    def test_boundary_and_verb(self):
        ev, basic = record(*BASE)
        for update in [dict(code=5), dict(start=2), dict(hand="l")]:
            other = [basic[0]._replace(**update), *basic[1:]]
            self.assertFalse(candidate(ev, other)["exact"])
        self.assertEqual(candidate(*record(BASE[0], (5, 7, "l", 0), *BASE[2:]))["reason"],
                         "crosses_anchor")
        self.assertFalse(candidate(*record(BASE[0], (2, 5, "l", 0), *BASE[2:]))["separate"])

    def test_ambiguous_or_released_anchor(self):
        self.assertEqual(candidate(*record(*BASE, (11, 14, "r", 6)))["reason"], "ambiguous_action")
        self.assertEqual(candidate(*record(*BASE[:2], (6, 7, "r", 4), (7, 8, "r", 5), BASE[3]))["reason"],
                         "released_before_action")

    def test_quartet_uses_distinct_takes_and_one_person(self):
        rows = {}
        for i, (h, k) in enumerate(["rr", "rr", "rl", "lr", "ll"]):
            rows[1, i] = record((0, 1, h, 4), (1, 2, h, 6), (3, 4, k, 2), (4, 6, k, 9))
        self.assertEqual(pour_audit(rows)["full_cross"]["n"], 4)
        rows[2, 4] = rows.pop((1, 4))
        self.assertEqual(pour_audit(rows)["full_cross"]["n"], 0)

    @unittest.skipUnless(os.getenv("KIT_LABELS"), "set KIT_LABELS to the official annotation directory")
    def test_full_data(self):
        result = report_for(Path(os.environ["KIT_LABELS"]))
        m = result["milk"]
        self.assertEqual([m[x]["n"] for x in ("wide", "separate", "exact", "single")], [21, 20, 17, 6])
        self.assertEqual(m["single"]["matched_opposite_pairs"], 0)
        self.assertEqual(m["single"]["hits"]["posthoc_first_if_knife"], 6)
        self.assertEqual(m["single"]["hits"]["shorter"], 5)
        self.assertEqual(result["distinct_single"], 10)
        self.assertEqual(result["different_boundary_vectors"], 5)
        others = list(result["other_tasks"].values())
        self.assertEqual(sum(x["recordings"] for x in others), 480)
        self.assertEqual(sum(x["prior_pair"] for x in others), 78)
        self.assertEqual(sum(x["subsequent_action"] for x in others), 6)
        p = result["exploratory_pours"]
        self.assertEqual([p[k]["n"] for k in ("full", "matched_actor_order",
                                               "matched_actor_order_first_hand", "full_cross")],
                         [50, 20, 12, 8])


if __name__ == "__main__":
    unittest.main()
