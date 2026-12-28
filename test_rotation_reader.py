import itertools
import random
import unittest
from unittest.mock import Mock

from glm_option_reader import GLMOptions, letter_ids, make_prompt
from rotation_reader import allocate, canonical, conditional, decide, paired_order
from selective_index import Clip, aligned_logits, combine


class RotationTests(unittest.TestCase):
    def test_early_exit_with_adversarial_suffixes(self):
        self.assertEqual(paired_order(6), (0, 3, 1, 4, 2, 5))
        for n in (3, 4, 5, 6):
            for votes in ((0, 0, 0), (2, 1, 2), (1, 0, 2)):
                rows = [[100. if (i + j) % n == 0 else -100. for i in range(n)]
                        for j in range(n)]
                out = decide(votes, rows.__getitem__, n)
                self.assertTrue(out.certified)
                rest = tuple(j for j in range(n) if j not in out.rows)
                for winners in itertools.product(range(n), repeat=len(rest)):
                    unseen = {j: [100. if i == winner else -100. for i in range(n)]
                              for j, winner in zip(rest, winners)}
                    full = decide(votes, lambda j: unseen.get(j, rows[j]), n, stop=False)
                    self.assertEqual(full.label, out.label)

    def test_prefix_and_mean(self):
        rng = random.Random(43)
        for n in range(2, 9):
            for _ in range(30):
                rows = [[rng.random() * 30 for _ in range(n)] for _ in range(n)]
                votes = tuple(rng.randrange(n) for _ in range(3))
                quick = decide(votes, rows.__getitem__, n)
                long = decide(votes, rows.__getitem__, n, stop=False)
                self.assertEqual(long.label, quick.label)
                ref = decide(votes, rows.__getitem__, n, mode="mean")
                self.assertEqual(ref.label, combine(votes, aligned_logits(rows), n))
                self.assertEqual(len(ref.rows), n)
        out = decide((0, 1, 1), lambda _: (1., 1.), 2, limit=1, fusion=False)
        self.assertFalse(out.certified)
        self.assertEqual(out.label, 0)
        self.assertEqual(canonical((1., 2., 3.), 1), (3., 1., 2.))
        self.assertAlmostEqual(sum(conditional((1e4, 1e4, 0.))), 1.)

    def test_budget_and_validation(self):
        clips = [Clip(k, 0, 3, (0, 1, 2), (0, 0, 0)) for k in "abcdef"]
        reader = Mock(return_value=(0., 1., 2., 3., 4., 5.))
        outputs, left = allocate(clips, "abcdef", reader, 13, limit=2, mode="mean")
        self.assertEqual((len(outputs), left, reader.call_count), (6, 1, 12))
        reader.reset_mock()
        for order in ("aab", "axy"):
            with self.assertRaises(ValueError):
                allocate(clips, order, reader, 2)
        reader.assert_not_called()
        with self.assertRaises(ValueError):
            decide((0, 1, 1), lambda _: (0., 1.), 2, order=(0, 0))
        with self.assertRaises(ValueError):
            canonical([float("inf"), 0], 0)

    def test_glm_prompt_contract(self):
        p = Mock()
        p.apply_chat_template.return_value = "<|begin_of_image|>"*3 + "<think></think>"
        prompt = make_prompt(p, "动作", ("甲。", "乙。", "丙。"), 1)
        self.assertTrue(prompt.endswith("<|begin_of_box|>"))
        message = p.apply_chat_template.call_args.args[0][0]
        self.assertEqual(message["content"][-1]["text"], "动作A=乙。B=丙。C=甲。只输出一个选项字母。")
        p.tokenizer.encode.side_effect = lambda letter, **kw: [ord(letter)] if len(letter)==1 else [999]
        self.assertEqual(letter_ids(p, 3), (65, 66, 67))
        with self.assertRaises(ValueError):
            GLMOptions(Mock(training=True), p, "q", ("a", "b"), "cpu")
        p.apply_chat_template.return_value = "<think></think>"
        with self.assertRaises(ValueError):
            make_prompt(p, "q", ("a", "b"), 0)
        p.tokenizer.encode.side_effect = lambda *a, **kw: [0, 0]
        with self.assertRaises(ValueError):
            letter_ids(p, 3)
