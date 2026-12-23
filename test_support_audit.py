import unittest
from support_audit import audit_window

H = (8, 0, 0)
F = (0, 8, 0)
U = (0, 0, 10)


class SupportAuditTests(unittest.TestCase):
    def test_unobservable_but_passes(self):
        row = audit_window([U] * 6, U)
        self.assertTrue(row["checked"])
        self.assertTrue(row["unknown_all"])
        self.assertFalse(row["positive_free"])
        self.assertFalse(row["positive_ordered"])

    def test_catch(self):
        row = audit_window([H, F, H, H, H, H], H)
        self.assertTrue(row["checked_positive_ordered"])
        self.assertFalse(row["tail_union_last"])
        self.assertFalse(row["checked_last"])

    def test_free_before_hold(self):
        row = audit_window([F, H, H, H, H, H], H)
        self.assertTrue(row["positive_free"])
        self.assertFalse(row["positive_ordered"])
        self.assertTrue(row["checked_any_order"])
        self.assertTrue(row["checked_opposite"])
        self.assertFalse(row["checked"])

    def test_unknown_ties(self):
        row = audit_window([(2, 2, 2)] * 6, H)
        self.assertTrue(row["unknown_all"])
        self.assertFalse(row["positive_ordered"])
