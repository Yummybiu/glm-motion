import unittest

from pair_order import question
from release_questions import ask, exploratory
from release_paths import (read_votes, relation_scores, alternatives, layouts, direction_check,
                           prompt_scores, calibration, retrospective_cut, reference_margins, descriptors,
                           collision_floor, state_code, rank_interval)


def rotate(values):
    return [values[i:] + values[:i] for i in range(3)]


C, F, U = [4, 0, 0], [0, 4, 0], [0, 0, 4]


class PathTest(unittest.TestCase):
    def test_questions(self):
        self.assertEqual(ask("original"), question())
        for p, q in zip(ask("original"), ask("neutral")):
            self.assertEqual(p[1].split("A=")[1], q[1].split("A=")[1])
            self.assertNotEqual(p[0], q[0])
        for p, q in zip(ask("neutral"), ask("direction")):
            self.assertEqual(p[0], q[0])
            self.assertEqual(p[1].split("A=")[0], q[1].split("A=")[0])
        for kind in ("single", "direct", "path", "original", "neutral", "direction"):
            self.assertEqual(len(set(ask(kind))), 3)
        with self.assertRaises(ValueError):
            ask("unknown")

    def test_six_views(self):
        self.assertEqual(layouts(range(6)), dict(path=list(range(6)), scramble=[0, 4, 3, 2, 1, 5], copy=[5] * 6))
        with self.assertRaises(ValueError):
            layouts(range(7))

    def test_grounding(self):
        for m in ("ball_hold", "ball_free", "item_hold", "item_free", "locate"):
            self.assertEqual(len(set(exploratory(m))), 3)
        self.assertEqual(exploratory("item_hold")[0][0], exploratory("item_free")[0][0])
        with self.assertRaises(ValueError):
            exploratory("path")

    def test_paired_resampling(self):
        self.assertEqual(rank_interval([[4, 0], [2, 0]], [[1, 1]], draws=25), [1., 1., 1.])
        self.assertEqual(rank_interval([[2, 2]], [[2, 2]], draws=25), [0., 0., 0.])
        with self.assertRaises(ValueError):
            rank_interval([[1, 2]], [], draws=1)

    def test_references(self):
        import numpy as np
        library = np.repeat(np.eye(5)[:, None, :], 6, axis=1)
        labels = ["real", "drop", "catch", "hide", "fake"]
        scores = reference_margins(library, labels, library[[2, 3]], k=1)
        self.assertEqual(scores["raw"].round(6).tolist(), [1., -1.])
        for m in ("delta", "geometry"):
            self.assertEqual(scores[m].tolist(), [0., 0.])
        with self.assertRaises(ValueError):
            reference_margins(library, labels, library, k=2)
        with self.assertRaises(ValueError):
            descriptors(library[:, :5])

    def test_readouts(self):
        g = read_votes(rotate(F))
        self.assertEqual(g["votes"], [1, 1, 1])
        for m in ("logits", "probability", "majority"):
            self.assertEqual(g[m], 1)
        tied = read_votes([[4, 0, 0]] * 3)
        self.assertIsNone(tied["logits"])
        self.assertIsNone(tied["majority"])
        self.assertIsNone(read_votes(rotate([4, 4, 0]))["logits"])
        self.assertEqual(g["yes"], -4)
        self.assertEqual(prompt_scores(rotate(F)), dict(path=4, persistent=0, catch=4))
        self.assertEqual(prompt_scores(rotate([1, 2, 4]))["path"], -2)
        with self.assertRaises(ValueError):
            read_votes(rotate([0, 1, float("inf")]))
        with self.assertRaises(ValueError):
            read_votes([C, F])

    def test_direction(self):
        y, n, u = [read_votes(rotate(x)) for x in (C, F, U)]
        for method in ("logits", "probability", "majority"):
            result = direction_check([y, n, n, n, n, n, u, u], method)
            self.assertTrue(result["exclusive"])
            self.assertTrue(result["beat_controls"])
            self.assertEqual(result["repeat"], 0)
        result = direction_check([y] * 8)
        self.assertTrue(result["yes_both"])
        self.assertFalse(result["positive"])
        self.assertEqual(result["repeat"], 2)
        self.assertEqual(result["noncross"], 4)

    def test_ordered_catch(self):
        x = [C, F, C, U, C, C]
        self.assertEqual(relation_scores(x)["triple_frames"], (0, 1, 2))
        self.assertEqual(alternatives(x, -2), dict(tail=False, dual=True, strict=True, bag=True))
        self.assertEqual(alternatives([F, C, C, U, C, C], -2),
                         dict(tail=False, dual=False, strict=False, bag=True))

    def test_code_collision(self):
        self.assertEqual(state_code([C, C, C, F, U, [1, 1, 0]]), "CCCFU?")
        a = [C] * 6
        b = [[100, 99, 98]] * 6
        c = [C, F, C, C, C, C]
        self.assertEqual(collision_floor([a, b, c], [b, a, b, [U] * 6]),
                         dict(shared_codes=1, catches=2, forced_fp=3))
        with self.assertRaises(ValueError):
            collision_floor([], [b])

    def test_cut_boundary(self):
        self.assertFalse(alternatives([C, [2, 2, 1], C, U, C, C], -2)["dual"])
        self.assertFalse(alternatives([C, [1, 2, 3], C, U, C, C], -2)["dual"])
        self.assertEqual(alternatives([U] * 6, 0), dict(tail=True, dual=True, strict=False, bag=True))
        self.assertEqual(calibration(list(range(46))), 3)
        self.assertEqual(retrospective_cut([1, 4, 5], [2, 3], 2), 2)
        self.assertEqual(retrospective_cut([1, 4, 5], [6, 7], 2), 4)
        with self.assertRaises(ValueError):
            retrospective_cut([1], [], 1)
        with self.assertRaises(ValueError):
            calibration([1])
        with self.assertRaises(ValueError):
            alternatives([C] * 5, 0)
        with self.assertRaises(ValueError):
            alternatives([C] * 6, float("nan"))


if __name__ == "__main__":
    unittest.main()
