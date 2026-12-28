import json
import unittest
from itertools import combinations
from unittest.mock import Mock

from motion_catalog import Catalog, disputed, random_masks
from motion_priority import priority_key, recommend
from selective_index import Clip


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.clips = [Clip(k, i * 4, i * 4 + 3, (i*4, i*4+1, i*4+2), votes)
                      for i, (k, votes) in enumerate(zip("abcd", [(0, 0, 0), (0, 1, 0),
                                                                    (1, 1, 1), (1, 1, 1)]))]
        self.reader = Mock(return_value=(0., 10.))

    def test_overlap_and_cost(self):
        c = Catalog(self.clips, self.reader, 2)
        self.assertEqual(disputed(self.clips), {"b"})
        self.assertEqual(c.lookup("abc", 1)["segments"], (("a", 0, 3), ("b", 4, 7)))
        self.assertEqual(c.lookup("bcd", 1)["segments"], ())
        self.assertIs(c.lookup("abc", 0)["records"][1], c.lookup("bcd", 0)["records"][0])
        self.reader.assert_called_once_with("b", (4, 5, 6))
        with self.assertRaises(TypeError):
            c.records["b"] = 3
        with self.assertRaises(AttributeError):
            c.records["b"].label = 0

    def test_persistence_and_provenance(self):
        c = Catalog(self.clips, self.reader, 2, fusion=False)
        blob = json.loads(json.dumps(c.export()))
        self.assertEqual(Catalog.restore(blob).records, c.records)
        self.assertEqual(c.records["b"].method, "glm")
        self.assertEqual(c.records["c"].method, "pose")
        blob["records"][0]["label"] = 1
        with self.assertRaises(ValueError):
            Catalog.restore(blob)

    def test_validation_before_spending(self):
        for inputs, selected in [(self.clips*2, None), (self.clips, ["?"]), ([], None)]:
            with self.assertRaises(ValueError):
                Catalog(inputs, self.reader, 2, verify=selected)
        self.reader.assert_not_called()
        c = Catalog(self.clips, self.reader, 2, verify=[])
        with self.assertRaises(KeyError):
            c.lookup("abx", 0)
        with self.assertRaises(ValueError):
            c.lookup("aba", 0)
        with self.assertRaises(ValueError):
            c.lookup("abc", 2)
        with self.assertRaises(ValueError):
            Catalog(self.clips, lambda *_: (1., float("nan")), 2)

    def test_exact_random_budget(self):
        for n in range(3, 9):
            for b in range(n+1):
                choices = list(combinations(range(n), b))
                for mask, p in random_masks(n, b).items():
                    expected = sum(tuple(i in q for i in range(3)) == mask for q in choices)
                    self.assertAlmostEqual(p, expected / len(choices))
        with self.assertRaises(ValueError):
            random_masks(2, 1)

    def test_distances(self):
        ds = dict(a=(0, 0), b=(1, 20), c=(2, 4), d=(1, 1.5))
        self.assertEqual(recommend(self.clips, ds, 7, classes=2), ("b", "a", "d"))
        with self.assertRaises(ValueError):
            priority_key(self.clips[0], 1., .9, 2)
        with self.assertRaises(ValueError):
            recommend(self.clips, ds, -1)
