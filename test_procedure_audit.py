"""Small synthetic fixtures. No recordings, network or model required."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import procedure_audit as audit


def event(clip, bad, start, end, key=("turn", "knob")):
    return audit.Event(clip, key, bad, start, end, 0)


class ProcedureTests(unittest.TestCase):
    def test_pair_same_session_and_ordered_key_only(self):
        bad = event("a", True, 2, 3)
        self.assertIsNone(audit.first_pair([bad, event("b", False, 4, 5),
                                             event("a", False, 4, 6, ("knob", "turn")),
                                             event("a", False, 2.5, 7)]))
        good = event("a", False, 3, 4)
        self.assertEqual(audit.first_pair([event("a", False, 5, 7), bad, good]), (bad, good))

    def test_greedy_reuses_neither_side(self):
        events = [event("a", True, 1, 3), event("b", True, 1, 2), event("b", False, 4, 7),
                  event("c", False, 2, 4)]
        pairs = audit.greedy_pairs(events)
        self.assertEqual([(b.clip, g.clip) for b, g in pairs], [("a", "b")])
        self.assertEqual(pairs, audit.greedy_pairs(reversed(events)))
        self.assertEqual(audit.probes(pairs)["good_duration"]["higher"], 1)

    def test_balance_does_not_trade_across_tasks(self):
        def make(k, early, task):
            return (event(k, True, 4, 5, (task,)), event(k, False, early, early+1, (task,)))
        pairs = [make("a", 1, 1), make("b", 2, 1), make("c", 6, 1), make("d", 6, 2)]
        matched = audit.balance_order(pairs)
        self.assertEqual(len(matched), 2)
        self.assertEqual({b.key for b, _ in matched}, {(1,)})
        self.assertEqual(audit.probes(matched)["good_start"], {"higher": 1, "lower": 1, "tie": 0})

    def test_adjacent_repair_and_exclusions(self):
        seq = ("1,2,attach,body,base,mistake,wrong position\n"
               "2,3,detach,body,base,correction,\n3,7,attach,body,base,correct\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("dir/x_y_z_1-t_1.csv", seq)
                z.writestr("dir/x_y_z_2-t_2.csv", seq.replace("1,2", "1,3"))
                z.writestr("dir/x_y_z_3-t_3.csv", seq.replace("1,2", "1,1"))
                z.writestr("dir/x_y_z_4-t_4.csv", seq.replace("wrong position", "wrong order"))
            result = audit.assembly(path)
            self.assertEqual(result["pairs"], 1)
            self.assertEqual(result["adjacent_chains_recordings"], 1)
            self.assertEqual(result["next_detach_correction_AFTER_bad_good"], [1, 0])
            self.assertEqual(result["excluded"], {"nonpositive": 1, "overlap": 1})

    def test_noncausal_instruction_and_explanation_excluded(self):
        def act(t, label):
            return dict(label="Fine grained action", start=t, end=t+1,
                        attributes={"Verb": "tap", "Noun": "switch", "Action Correctness": label})

        def talk(a, b, purpose):
            return dict(label="Conversation", start=a, end=b,
                        attributes={"Conversation Purpose": "instructor-start-conversation_" + purpose})

        high = "describing high-level instruction"
        record = dict(video_name="one", taskType="printer", events=[
            talk(0, 1, high), act(2, audit.RIGHT), act(3, "otherwise"), talk(4, 5, high),
            act(6, "Wrong Action, not corrected"), talk(5, 8, high),
            talk(6, 7, "correct the wrong action"), talk(7, 8, "follow-up instruction")])
        pair, _, cutoff = audit.holo_pair(record)
        self.assertEqual(pair[0].start, 6)
        self.assertEqual(cutoff, 6)
        self.assertEqual(audit.instruction_context(record, pair), ("different_event", False))
        record["events"][3] = talk(4, 5, "follow-up instruction")
        self.assertEqual(audit.instruction_context(record, pair), ("same_event", True))

    def test_splits_are_not_combined(self):
        with tempfile.TemporaryDirectory() as tmp:
            ann, path = Path(tmp) / "data.json", Path(tmp) / "splits.zip"
            ann.write_text(json.dumps([dict(video_name=n, events=[]) for n in ("a", "b", "d")]))
            with zipfile.ZipFile(path, "w") as z:
                for s, name in [("train", "a"), ("val", "c"), ("test", "b")]:
                    z.writestr(s + "-v1_2.txt", name + "\n")
            out = audit.holo(ann, path)
            self.assertEqual(out["train"]["intersection"], 1)
            self.assertEqual(out["val"]["intersection"], 0)
            self.assertEqual(out["test_overlap_excluded"], 1)
            self.assertEqual(out["outside_splits"], 1)

    def test_action_rule_excludes_overlap_and_mismatched_part(self):
        def row(name, a, b):
            return ["a", "", name, str(a) + ".jpg", str(b) + ".jpg"]
        before, after = row("tighten_nut", 0, 1), row("tighten_nut", 6, 7)
        self.assertFalse(audit.action_cycles([before, row("loosen_pin", 2, 3), after]))
        self.assertFalse(audit.action_cycles([before, row("loosen_nut", 1, 3), after]))
        self.assertEqual(audit.action_cycles([after, row("loosen_nut", 2, 3), before]), {"fastener"})
        self.assertEqual(audit.action_cycles([row("plug_pin", 0, 1), row("pull_pin", 2, 3),
                                             row("plug_pin", 4, 5)]), {"other"})

    def test_states_cannot_jump_between_components(self):
        def raw(values):
            return [[str(i)+".jpg", str(a), str(b)] + ["0"]*9
                    for i, (a, b) in enumerate(values)]
        flags = audit.state_flags(raw([(-1, 0), (0, 0), (0, 1)]))
        self.assertEqual(flags, {"has_incorrect"})
        self.assertIsNone(audit.first_repair_frame(raw([(-1, 0), (0, 0), (0, 1)])))
        self.assertEqual(audit.first_repair_frame(raw([(-1, 0), (0, 1), (1, 1)])), 2)
        flags = audit.state_flags(raw([(-1, -1), (0, 0), (0, 0), (1, 1), (1, -1)]))
        self.assertIn("incorrect_unfinished_correct", flags)
        self.assertIn("correct_then_incorrect", flags)
        self.assertIn("ends_with_incorrect", flags)
        with self.assertRaises(ValueError):
            audit.state_flags(raw([(2, 0)]))

    def test_fastener_uses_nearest_preceding_end_and_first_cycle(self):
        actions = [["", "", kind, str(a)+".jpg", str(b)+".jpg"] for kind, a, b in [
            ("tighten_pin", 1, 2), ("tighten_pin", 3, 5), ("loosen_pin", 8, 10),
            ("tighten_pin", 12, 14), ("check_instruction", 7, 8),
            ("loosen_pin", 19, 20), ("tighten_pin", 25, 26)]]
        self.assertEqual(audit.fastener_span(actions[::-1]), (5, 14, 3, 1))
        self.assertIsNone(audit.fastener_span(actions[:3]))

    def test_no_interpolation_over_missing_hand(self):
        def one(t, x, y):
            return [f"{t}.jpg"] + [x, 0] * 26 + [y, 0] * 26
        result = audit.hand_summary([one(0, 1, 6), one(1, 0, 7), one(2, 9, 8)], 0, 2)
        self.assertEqual(result["hand_path"], 2)
        self.assertEqual(result["hand_step"], 1)
        self.assertEqual(result["hand_coverage"], 5 / 6)
        self.assertEqual(result["hand_distance"], 3)

    def test_signed_ranking_with_ties(self):
        samples = [(True, {"a": 1}), (False, {"a": 2}), (False, {"a": 1})]
        self.assertEqual(audit.rank_summary(samples)["a"], {"wins": 0, "ties": 1, "auc": .25})
        with self.assertRaises(ValueError):
            audit.rank_summary(samples[:1])

    def test_exclude_entire_person_from_bank(self):
        from procedure_probes import neighbor
        scores = neighbor([[0], [0], [10], [10]], [1, 1, 2, 2], [0, 0, 1, 1])
        self.assertEqual(scores["hits"], 0)
        self.assertEqual(scores["ties"], 4)

    def test_missing_color_or_hand(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("optional OpenCV controls")
        import numpy as np
        from procedure_probes import color_boxes
        pic = np.zeros((720, 1280, 3), dtype=np.uint8)
        row = ["000000.jpg"] + [0] * 104
        self.assertEqual(color_boxes(pic, row)[0][0], 0)
        pic[10:30, 10:30] = [235, 0, 155]
        row[1:53] = [20, 20] * 26
        boxes, gaps = color_boxes(pic, row)
        self.assertEqual(boxes[0], 1)
        self.assertEqual(gaps, [0, -1])


if __name__ == "__main__":
    unittest.main()
