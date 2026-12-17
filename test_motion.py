"""CPU tests using only the generated demo and the published counts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from agent import load_picture, parse, sha
from demo import examples, QUESTION, toy_clip
from metrics import hindsight, micro_f1, pool
from motion import checked_plan, describe, lookup
from planner import parse_plan
from repair import short_answer
from runtime import route
from slots import SPECS
from vision import windows

ROOT = Path(__file__).resolve().parent


class TracksTest(unittest.TestCase):
    def test_relative_motion(self):
        row = describe(examples()[0])
        self.assertEqual((row["screen"], row["body"]), ("D", "U"))
        self.assertEqual((row["estimate"]["screen"], row["estimate"]["body"]), (30, -40))

    def test_same_displacement_is_not_up_or_down(self):
        row = describe(toy_clip("still", "right", (80, 110), (20, 50)))
        self.assertEqual((row["screen"], row["body"]), ("D", None))

    def test_exclude_missing_and_low_confidence(self):
        *_, missing = examples()
        row = describe(examples()[0], 0.95)
        self.assertEqual(row["status"], "low_score")
        self.assertEqual(describe(missing)["status"], "missing")
        fields = dict(screen="D", body="any", side="any")
        self.assertEqual(lookup([row, describe(missing)], "search", fields), [])

    def test_recompute_saved_motion(self):
        v = examples()[0]
        v["estimate"]["body"] *= -1
        with self.assertRaisesRegex(ValueError, "disagree"):
            describe(v)

    def test_fixed_and_moving_windows(self):
        views = windows(
            [{"box": [0, 0, 20, 40]}, {"box": None}, {"box": [0, 80, 20, 120]}], 120, 160
        )
        self.assertEqual(len(set(map(tuple, views["fixed"]))), 1)
        self.assertEqual(views["follow"][1], views["fixed"][1])
        self.assertEqual(views["follow"][2][1] - views["follow"][0][1], 80)


class SearchTest(unittest.TestCase):
    def test_demo_does_not_call_model(self):
        p = route(QUESTION, lambda _: self.fail("Unexpected model call"))
        self.assertFalse(p["model_used"])
        rows = lookup(list(map(describe, examples())), p["status"], p["fields"])
        self.assertEqual([r["id"] for r in rows], ["demo_1"])

    def test_batch_including_rejection(self):
        records = list(map(describe, examples()))
        lines = (ROOT / "examples" / "search.txt").read_text(encoding="utf-8").splitlines()
        plans = list(map(route, lines))
        results = [lookup(records, p["status"], p["fields"]) for p in plans]
        self.assertEqual(list(map(len, results)), [1, 1, 2, 0])
        self.assertEqual(plans[-1]["status"], "reject")
        self.assertEqual(results[1][0]["side"], "right")

    def test_only_fill_unresolved_direction(self):
        p = route(
            "把肩膀看成不动的零点，手腕最后比之前低了一些。",
            lambda _: ("search", dict(screen="D", body="D", side="any")),
        )
        self.assertTrue(p["model_used"])
        self.assertEqual(p["fields"], dict(screen="any", body="D", side="any"))

    def test_reject_out_of_scope_without_calling_glm(self):
        for q in ("手腕向左移动。", "相对腰部手腕往上抬。", "手腕先上再下。", ""):
            with self.subTest(q=q):
                p = route(q, lambda _: self.fail("Unexpected model call"))
                self.assertEqual((p["status"], p["fields"]), ("reject", None))

    def test_tool_arguments(self):
        fields = dict(screen="U", body="any", side="left")
        args = "".join(
            f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in fields.items()
        )
        self.assertEqual(
            parse_plan(f"<tool_call>search_motion {args}</tool_call>"), ("search", fields)
        )
        self.assertEqual(
            parse_plan(f"<tool_call>search_motion {args}{args}</tool_call>"), ("invalid", None)
        )
        self.assertEqual(parse_plan("REJECT"), ("reject", None))

    def test_replay_slot_choices_and_check_logits(self):
        fields = dict(screen="D", body="U", side="any")
        values = dict(fields, support="yes")
        d = {
            k: {
                "choice": values[k],
                "logits": {label: int(code == values[k]) for label, code in opts.items()},
            }
            for k, (_, opts) in SPECS.items()
        }
        entry = dict(status="search", fields=fields, decisions=d)
        self.assertEqual(checked_plan(entry), ("search", fields))
        d["body"]["choice"] = "D"
        with self.assertRaisesRegex(ValueError, "Logits"):
            checked_plan(entry)


class EvidenceTest(unittest.TestCase):
    def test_tool_call_and_short_answer(self):
        call = "<tool_call>inspect\n<arg_key>view</arg_key>\n<arg_value>fixed</arg_value>\n</tool_call>"
        self.assertEqual(parse(call), ("fixed", None))
        self.assertEqual(parse(call + call), ("invalid", None))
        self.assertEqual(short_answer("<|begin_of_box|>U<|end_of_box|>。"), "U")
        self.assertIsNone(short_answer("U or D"))

    def test_validate_picture_before_reading(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            image = folder / "frame.png"
            Image.new("RGB", (6, 8)).save(image)
            record = {"file": image.name, "sha256": sha(image.read_bytes())}
            self.assertEqual(load_picture(folder, record).size, (6, 8))
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "image mismatch"):
                load_picture(folder, record)
            with self.assertRaisesRegex(ValueError, "Unexpected path"):
                load_picture(folder, dict(record, file="../frame.png"))

    def test_hindsight_control(self):
        data = json.loads((ROOT / "reports" / "counts.json").read_bytes())["motion"]
        rows = data["pair_counts"]
        self.assertEqual(sum(r["count"] for r in rows), data["n"])
        self.assertEqual(hindsight(rows), (47, 23, 45.375))
        for key in ("native", "fixed"):
            count = sum(r["count"] for r in rows if r[key] == r["target"])
            self.assertEqual(count, data["methods"][key]["pairs_correct"])
        constant = [dict(r, native="UU", fixed="DD") for r in rows]
        self.assertEqual(hindsight(constant), (48, 23, 48))

    def test_metrics_from_counts(self):
        data = json.loads((ROOT / "reports" / "counts.json").read_bytes())
        expected = {
            "A": (0.726, 0.773, 0.733),
            "B": (0.561, 0.719, 0.626),
            "C": (0.623, 0.669, 0.777),
        }
        for batch, want in expected.items():
            rows = data["retrieval"]["batches"][batch]["methods"]
            self.assertEqual(
                tuple(
                    round(micro_f1(rows[k]), 3)
                    for k in ("grammar", "hybrid_function", "hybrid_slots")
                ),
                want,
            )
        combined = pool(data["retrieval"]["batches"])
        self.assertEqual(combined["valid"], 48)
        for method, exact, f1 in (
            ("grammar", 36, 0.654),
            ("hybrid_function", 42, 0.728),
            ("hybrid_slots", 42, 0.715),
        ):
            row = combined["methods"][method]
            self.assertEqual(row["fields_exact"], exact)
            self.assertEqual(round(micro_f1(row), 3), f1)
        self.assertIsNone(micro_f1(dict(tp=0, fp=0, fn=0)))


if __name__ == "__main__":
    unittest.main()
