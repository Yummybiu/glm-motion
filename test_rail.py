"""CPU-only checks for the controlled pin experiment. No licensed data or model needed."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from rail_cv import decide, gallery
from rail_color import choose
from rail_gallery import support
from rail_glm import describe
from rail_inputs import (check_mark, signed, sample_hand, hand_rows, bundle, SIZE, ORDER, N, MODES)
from rail_match import description
from rail_metrics import (stats, margin, paired, calibrated, rank_pairs, full_groups, auc)
from rail_pairs import match
from rail_probe import moves
from rail_score import camera_point, missing_control, robust_sign


def row(name, order, gap, stratum=1):
    return dict(name=name, person=name[0], order=order, gap=gap, stratum=stratum)


def synthetic():
    y = [5, 6, 6, 5]*3
    return [dict(person="xyxzuv"[i//2], job=str(i), pair=i//2, target=t, source="digest"+str(i))
            for i, t in enumerate(y)]


def fixture():
    return dict(point=[30, 18], axis=dict(a=[10, 10], b=[20, 10], side="base", pitch=1), mask=None)


class Cohort(unittest.TestCase):
    def test_match_controls(self):
        x = [row("a", "65", 200), row("ax", "56", 200), row("b", "56", 201, 2),
             row("c", "56", 190), row("d", "56", 211)]
        self.assertEqual(match(x), ([[x[3], x[0]]], []))
        self.assertEqual(match(x, 9), ([], [x[0]]))

    def test_unique_partner(self):
        x = [row("a", "65", 100), row("b", "65", 101), row("c", "56", 100)]
        self.assertEqual(match(x), ([[x[2], x[0]]], [x[1]]))

    def test_names_and_missing_rows(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"hands.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                for i in [30, 31, 33, 40, 47, 48]:
                    w.writerow([f"{i:06d}.jpg"]+[160, 80]*26+[0, 0]*26)
            frames, n = sample_hand(path, 30, 48)
            self.assertEqual((len(frames), n), (17, 4))
            self.assertEqual(frames[:2], [[[70, 35], None], [None, None]])
            with path.open("a", newline="") as f:
                csv.writer(f).writerow(["000031.jpg"]+[80, 30]*52)
            with self.assertRaises(ValueError):
                hand_rows(path, [31])

    def test_missing_offscreen(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"hands.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerow(["000060.jpg"]+[-10, 0]*26+[1290, 500]*26)
            self.assertEqual(hand_rows(path, [60]), ([[None, None]], 1))


class Evidence(unittest.TestCase):
    def test_rule_and_flip(self):
        a = fixture()["axis"]
        self.assertEqual([decide(signed([x, 45], a)) for x in (30, 35, 40)], [5, None, 6])
        self.assertEqual(decide(signed([30, 45], dict(a, side="rail"))), 6)
        self.assertEqual(signed(None, a), None)
        self.assertEqual(signed([30, 45], None), None)

    def test_radius(self):
        a = fixture()["axis"]
        self.assertEqual(robust_sign([30, 35], a, 4), 5)
        self.assertIsNone(robust_sign([30, 35], a, 5))

    def test_hand(self):
        a = fixture()["axis"]
        self.assertEqual(camera_point(a, [None, [100, 10]]), [100, 10])
        self.assertIsNone(camera_point(a, [None, None]))
        self.assertEqual(camera_point(a, [[0, 7], [40, 8]]), [40, 8])
        self.assertEqual(signed([30, 10], a, [[[50, 10], None]]), .5)
        self.assertEqual(signed([30, 10], a, [[[42, 10], None]]), -.1)

    def test_perturbation(self):
        a = fixture()["axis"]
        self.assertEqual(moves([44, 13], a), [[30, 13], [40, 13]])
        self.assertEqual(moves(None, a), [])
        self.assertEqual(moves([20, 19], dict(a, a=[535, 10], b=[545, 10])), [])

    def test_masks(self):
        m = fixture()
        check_mark(m)
        for bad in [dict(m, point=[560, 1]), dict(m, axis=dict(m["axis"], a=[20, 10])),
                    dict(m, mask=[0, 0, 300, 100]), dict(m, target=5)]:
            with self.assertRaises(ValueError):
                check_mark(bad)

    def test_automatic_without_geometry_abstains(self):
        self.assertIsNone(choose(Image.new("RGB", SIZE), None))

    def test_no_contact_is_not_a_position(self):
        self.assertIsNone(signed(None, fixture()["axis"], [[[30, 10], None]]))
        self.assertEqual(decide(signed([30, 10], fixture()["axis"], [[None, None]])), 5)

    def test_views(self):
        path = [[[i, i], None] for i in range(N)]
        pack = bundle(Image.new("RGB", SIZE), fixture(), path, lambda im: im.tobytes())
        self.assertEqual(set(pack), set(MODES))
        self.assertEqual(set(pack["rgb"]), {"images"})
        self.assertEqual(pack["path"]["images"][0], pack["axis"]["images"][0])
        self.assertEqual(pack["shuffle"]["path"], [path[i] for i in ORDER])
        self.assertEqual(sorted(ORDER), list(range(N)))
        for v in pack.values():
            self.assertFalse({"person", "time", "order", "target", "pair", "end", "gap"} & v.keys())
            self.assertEqual(sum(z["type"] == "image" for z in describe(v, False)), len(v["images"]))
        self.assertEqual(describe(pack["shuffle"], False)[:-1][:-1],
                         describe(pack["path"], False)[:-1][:-1])


class Control(unittest.TestCase):
    def test_holdout(self):
        e = synthetic()
        refs = gallery(e, e[0], 3)
        self.assertEqual(set(refs[5]+refs[6]), {str(i) for i in range(6, 12)})
        a, b = support(e, 3, e[0])
        self.assertEqual(len(a), 2)
        self.assertEqual(len(set(e[int(t)]["person"] for t in a+b)), 2)
        self.assertFalse({"x", "y"} & {e[int(t)]["person"] for t in a+b})

    def test_gallery_swap(self):
        j = dict(query=["q"], groups=[[["a"], ["b"]], [["c"], ["d"]]])
        x, ids = description(j, False, "axis")
        y, swapped = description(j, True, "axis")
        self.assertEqual(x, y)
        self.assertEqual(swapped, ["c", "d", "a", "b", "q"])
        self.assertEqual(ids[-1], "q")

    def test_score(self):
        self.assertEqual(margin([dict(ab=3, flip=False), dict(ab=1, flip=True)]), 1)
        with self.assertRaises(ValueError):
            margin([dict(ab=3, flip=True), dict(ab=1, flip=False)])
        self.assertEqual(auc([1], [1]), .5)
        self.assertEqual(auc([1], [2]), 0)

    def test_aggregate(self):
        e = synthetic()
        y = [r["target"] for r in e]
        self.assertEqual(full_groups([5, 6]*6, y, 3), 0)
        flip = [6, 5, None, 5]+y[4:]
        s = stats(flip, y, range(6))
        self.assertEqual((s["joint"], s["covered"], s["opposite"]), (4, 5, 1))
        self.assertEqual(paired(flip, y, y, e, 3)["wins"], 2)
        self.assertEqual(stats(rank_pairs([5., 1.]), [5, 5], [0])["joint"], 0)

    def test_held_out_cut(self):
        e = synthetic()
        y = [r["target"] for r in e]
        values = [8. if t == 5 else 2. for t in y]
        self.assertEqual(calibrated(e, values, 3), y)
        values[1] = -100.
        self.assertEqual(calibrated(e, values, 3)[2], 6)

    def test_missing_only(self):
        e = synthetic()
        jobs = {r["job"]: {"scalar": dict(distance=None if r["target"] == 6 else .5)} for r in e}
        self.assertEqual(missing_control(e, jobs, 3, [None]*len(e)), [6]*len(e))
        for v in jobs.values():
            v["scalar"]["distance"] = None
        self.assertEqual(missing_control(e, jobs, 3, [None]*len(e)), [None]*len(e))


if __name__ == "__main__":
    unittest.main()
