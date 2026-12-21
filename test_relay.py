"""CPU tests for paired receipt changes, no model weights or external video."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image
import numpy as np

from contact_track import read
from relay_extra import backoff, diff, score_choices, strict
from relay_geometry import relative
from relay_glm import messages, parse
from relay_inputs import build, check_state, cohort, unpack
from relay_number import parse_number, plan as number_plan
from relay_number_score import counter, physical
from relay_probe import known_messages
from relay_replay import replay
from relay_score import check_rows, choice, paired, stats, unpack_pair
from relay_side import partial
from relay_support import mapping, reference


def fake(root):
    folder = root/"01_main_0_1"
    (folder/"rgb").mkdir(parents=True)
    events = [(10, 17), (23, 20), (42, 18), (57, 15)]
    actions = []
    with (folder/"PSR_labels_with_errors.csv").open("w", newline="") as labels:
        for mid, n in events:
            labels.write(f"{mid:06d}.jpg,{n},test\n")
            op = "loosen_nut" if n in (17, 20) else "tighten_nut"
            actions.append(f"{folder.name},0,{op},{mid-3:06d}.jpg,{mid+3:06d}.jpg")
            for t in range(mid-2, mid+3):
                v = mid if mid == 23 else t
                im = Image.new("RGB", (1280, 720), (v*3, 20, 200))
                im.paste((255, 180, 90), (50, 40, 260, 300))
                im.save(folder/"rgb"/f"{t:06d}.jpg")
    with (folder/"PSR_labels_raw.csv").open("w", newline="") as dest:
        w = csv.writer(dest)
        for t, x, y in [(0, 1, 1), (10, 0, 1), (23, 0, 0), (42, 0, 1), (57, 1, 1)]:
            w.writerow([f"{t:06d}.jpg", 1, 1, 1, 1, 1, x, y])
    with zipfile.ZipFile(root/"actions.zip", "w") as arch:
        arch.writestr("test.csv", "\n".join(actions))
    return folder


class RelayTest(unittest.TestCase):
    def test_numeric_window_order(self):
        template = "<tool_call>review_window<arg_key>window</arg_key><arg_value>{}</arg_value></tool_call>"
        a, b = [dict(flip=bool(i), raw=template.format(i+1), choice=i) for i in range(2)]
        self.assertEqual(physical([a, b]), (0, 0, 0))
        self.assertEqual(physical([a, dict(a, flip=True)]), (0, 1, None))
        self.assertIsNone(parse_number(template.format("1.0")))
        self.assertIsNone(parse_number(template.format("A")))
        self.assertIsNone(parse_number(template.format(1)*2))

    def test_flip_is_not_success(self):
        r = [dict(target=0), dict(target=1)]
        self.assertEqual(counter(r, [1, 0], [0, 1]),
                         dict(changed=2, both_correct=0, both_wrong=2, follows_returned=0))
        self.assertEqual(counter(r, [0, 1], [1, 0])["both_correct"], 2)
        self.assertEqual(counter(r, [0, 0], [0, 0])["changed"], 0)

    def test_args(self):
        s = "<tool_call>review_window\n<arg_key>window</arg_key><arg_value>B</arg_value></tool_call>"
        self.assertEqual(parse(s+"<|observation|>"), 1)
        self.assertEqual(parse(s.replace(">B<", '>"A"<')), 0)
        for bad in [s+s, s+" output", s.replace(">B<", ">0<"), s.replace("review_window", "update")]:
            self.assertIsNone(parse(bad))

    def test_label_bias(self):
        records = [dict(ab=2, flip=False), dict(ab=2, flip=True)]
        self.assertEqual(unpack_pair(records), (0, 1))
        self.assertIsNone(choice(diff(records)))
        records[1]["ab"] = -4
        self.assertEqual(unpack_pair(records), (0, 0))
        self.assertEqual(choice(diff(records)), 0)
        with self.assertRaises(ValueError):
            choice(float("nan"))

    def test_pair_metric(self):
        self.assertEqual(stats([[1, 0], [0, 1], [1, 1], [0, 0], [None, 1]]),
                         dict(correct=5, invalid=1, pair=1, inverted=1, same_window=2))
        self.assertEqual(score_choices([dict(target=1), dict(target=0)], [None, 0]), [[None, 1]])
        self.assertIsNone(strict(0, 1))
        self.assertEqual(backoff(0, 1), 0)
        self.assertEqual(backoff(None, 1), 1)

    def test_paired_wins(self):
        r = paired([[1, 1], [0, 1], [1, None]], [[0, 0], [1, 1], [1, 1]])
        self.assertEqual([r[x] for x in ("gained", "lost", "gained_pairs", "lost_pairs")], [2, 2, 2, 1])
        self.assertEqual(paired([[1, 0]]*6, [[1, 1]]*6)["exact_pair_p"], .03125)

    def test_controls_do_not_relabel_the_other_side(self):
        labels = dict(source=1, options=[1, 0])
        source = partial(labels, False, "source")
        opts = partial(labels, True, "options")
        self.assertEqual(messages()[0], source[0])
        self.assertEqual(messages()[2], opts[2])
        self.assertIn("候选 A 经核验为前位", str(opts))
        self.assertIn("后位", str(source[2]))
        self.assertIn("前位", str(known_messages(labels, False, True)[2]))
        self.assertNotIn("核验", str(messages()))

    def test_relative_geometry(self):
        self.assertGreater(relative(2, 2.1, 3), 0)
        self.assertAlmostEqual(relative(2, 3, 2.1), -relative(2, 2.1, 3))
        self.assertIsNone(choice(relative(None, 2, 4)))

    def test_archive_and_replay(self):
        with tempfile.TemporaryDirectory() as td:
            labels = Path(td)
            folder = fake(labels)
            root = labels/"output"
            build(labels, labels/"actions.zip", root)
            key = read(root/"key.json")
            jobs, _ = unpack(root/"input.zip")
            check_rows(key, jobs)
            self.assertEqual(len(jobs), 6)
            a, b = key["rows"]
            self.assertEqual(a["ids"]["blank"], b["ids"]["blank"])
            self.assertEqual(b["ids"]["full"], b["ids"]["near"])
            self.assertNotEqual(a["target"], b["target"])
            number_plan(root)
            ids = read(root/"number_key.json")["index"][a["ids"]["full"]]
            req = read(root/"requests.json")["requests"]
            self.assertEqual(req[ids["low"]], [a["ids"]["low"]]*2)
            self.assertEqual(req[ids["other"]], [a["ids"]["low"], b["ids"]["full"]])
            self.assertEqual(req[ids["full"]], [a["ids"]["low"], a["ids"]["full"]])
            self.assertEqual(len(mapping(key)["rows"]), 2)
            results = dict(archive=key["archive"], rows={row["ids"]["full"]: dict(hit=row["target"], wait=None)
                                                        for row in [a, b]})
            f = root/"choices.json"
            f.write_text(json.dumps(results))
            replay(root, labels, f)
            out = read(root/"recalls.json")
            self.assertEqual(sum(r.get("correct", False) for r in out["requests"]), 2)
            self.assertEqual(len(out["bursts"]), 2)
            self.assertEqual(sum(len(x["frames"]) for x in out["bursts"].values()), 10)
            a["target"] = b["target"]
            with self.assertRaises(ValueError):
                check_rows(key, jobs)
            with (folder/"PSR_labels_with_errors.csv").open("a") as handle:
                handle.write("000059.jpg,17,rework\n")
            self.assertEqual(cohort(labels, labels/"actions.zip"), {})

    def test_state_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            folder = fake(Path(td))
            fn = folder/"PSR_labels_raw.csv"
            row = cohort(Path(td), Path(td)/"actions.zip")["01"][1]
            check_state(fn, row)
            fn.write_text(fn.read_text().replace("000010", "000011"))
            with self.assertRaises(ValueError):
                check_state(fn, row)

    def test_person_isolation(self):
        pool, jobs, points, vectors = [], {}, {}, {}
        for p in ("p", "r", "s"):
            for i in (0, 1):
                k = p+str(i)
                pool.append(dict(person=p, ids=dict(full=k), first=[17, 20][i], target=i))
                if p != "p":
                    jobs[k] = dict(receipt=k, options=[p+"0", p+"1"])
                    points[k] = dict(distance=i+1)
                    vectors[k] = np.array([i, 1-i])
        delta, loc = reference(pool, jobs, points, vectors, "p")
        self.assertEqual(loc, [1, 2])
        np.testing.assert_equal(delta["source"], [-1, 1])


if __name__ == "__main__":
    unittest.main()
