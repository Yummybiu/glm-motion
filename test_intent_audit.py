import unittest
from intent_audit import Result, assess


class TestIntentAudit(unittest.TestCase):
    empty = Result("elapsed:lt:1")
    no = Result("reject")
    wait = Result(None)

    def test_empty_does_not_repair_language(self):
        m = assess([("q1", "a", self.empty, self.wait),
                    ("q2", "a", self.no, self.empty),
                    ("q3", "a", self.empty, self.no)])
        self.assertEqual(m["accidental_keys"], 3)
        self.assertEqual((m["exact"], m["abstentions"], m["false_execution"]), (0, 1, 1))
        self.assertEqual((m["false_display"], m["families"], m["perfect"]), (0, 1, 0))

    def test_predicate_includes_equality(self):
        a = Result("elapsed:gt:20", ("a", "b"))
        b = Result("elapsed:ge:20", ("b", "a"))
        m = assess([("1", "d", a, b), ("2", "d", b, b)])
        self.assertEqual((m["accepted_wrong_intent"], m["exact"], m["all_keys"]), (1, 1, 2))
        self.assertEqual((m["extras"], m["missed"]), (0, 0))

    def test_pending_is_separate(self):
        a = Result("pickup", ("x",), ("y",))
        b = Result("pickup", ("y",), ("x",))
        m = assess([("1", "d", a, b), ("2", "d", b, b)])
        self.assertEqual((m["perfect"], m["exact_and_keys"]), (1, 1))
        self.assertEqual((m["extras"], m["missed"], m["pending"]), (1, 1, 2))

    def test_assisted_is_not_unsupported(self):
        m = assess([("x", "a", self.no, self.wait), ("y", "b", self.no, self.no)])
        self.assertEqual((m["exact"], m["abstentions"], m["false_execution"]), (1, 1, 0))
        self.assertEqual((m["unsupported"], m["families"]), (2, 0))

    def test_no_evidence_on_rejection(self):
        for intent in (None, "reject"):
            with self.assertRaises(ValueError):
                Result(intent, review=("w",))

    def test_bad_keys(self):
        for args in [("x", ("d", "d")), ("x", ("a",), ("a",)), ("x", "a"),
                     ("x", (" ",)), ("",), (False,)]:
            with self.assertRaises(ValueError):
                Result(*args)

    def test_require_coverage(self):
        q = ("1", "d", self.empty, self.no)
        for rows in ([], [q, q], [("1", "d", self.wait, self.no)], [("1", "d", self.no, None)]):
            with self.assertRaises(ValueError):
                assess(rows)


if __name__ == "__main__":
    unittest.main()
