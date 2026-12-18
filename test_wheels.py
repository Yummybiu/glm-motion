"""Small synthetic tests of the evidence path, including candidate/order leakage."""
import json
import io
import csv
from pathlib import Path
import sqlite3
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from review_store import ReviewStore
from wheel_baselines import reference
from wheel_glm import responses
from wheel_review import init_tickets, decision, recommend, gate_stats
from wheel_score import metrics, compare
from wheel_views import points, box, forecast, render
from evidence_glm import sha
from wheel_calibrate import adjust, summary
from wheel_detect import geometry
from wheel_matched import distractor
from wheel_matched_score import report
from wheel_review import verify_frames, query
from wheel_stress import windows, agree, action
from wheel_guard import snapshot, checked
from wheel_audit import diagnostics
from wheel_visibility import FIELDS, prepare, score


def fixture():
    # Recording b deliberately has the opposite chronology.
    data, signals = {}, {}
    for person in ("a", "b", "c"):
        for i, side in enumerate(("front", "rear")):
            tag = person+side
            val = 1-2*i
            data[tag] = dict(clip=person, person=person, side=side, split="train" if person != "c" else "val",
                             slot=i if person != "b" else 1-i)
            signals[tag] = dict(asset=person, candidate=tag, clip=val, local_zero=val,
                                glm=[val, val], frames=[{"frame": 5}])
    return data, signals


class WheelTest(unittest.TestCase):
    def test_visibility_no_gold_and_no_empty_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"review"
            m = {"hidden1": {"side": "rear"}, "hidden2": {"side": "other"}}
            with zipfile.ZipFile(root/"matched.zip", "x") as z:
                for tag in m:
                    frames = [(tag+str(i)).encode() for i in range(1, 4)]
                    m[tag]["views"] = {"hand": [sha(x) for x in frames]}
                    for x in frames:
                        z.writestr(sha(x)+".png", x)
                z.writestr("plan.json", json.dumps({k: v["views"]["hand"] for k, v in m.items()}))
            (root/"matched_key.json").write_text(json.dumps(m))
            prepare(root, out)
            with self.assertRaises(ValueError):
                score(root, out)
            ids = json.loads((out/"mapping.json").read_bytes())
            for person, table in ids.items():
                form = out/person/"复核.csv"
                self.assertNotIn("hidden1", form.read_text(encoding="utf-8-sig"))
                with form.open("w", encoding="utf-8-sig", newline="") as fp:
                    writer = csv.writer(fp)
                    writer.writerow(FIELDS)
                    for key, tag in table.items():
                        writer.writerow([key, "装轮", "双梁", "1", ""] if tag == "hidden1"
                                        else [key, "不清楚", "不适用", "0", "遮挡"])
            counts = score(root, out)
            self.assertEqual(counts["action_agreement"], 2)
            self.assertEqual(counts["same_judgment_matches_event"], 1)
            self.assertEqual(counts["action_unknown_either"], 1)
            (out/"A"/"A001"/"2.png").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "input changed"):
                score(root, out)

    def test_calibration_uses_other_people_only(self):
        meta, signals = fixture()
        scores = {t: [v["clip"]+1, v["clip"]-2] for t, v in signals.items()}
        new, offsets = adjust(meta, scores, meta, scores)
        self.assertEqual(offsets["c"], [1, -2])
        self.assertEqual(summary(meta, scores, new)["hits"], 3)
        scores["afront"] = [91, 85]
        scores["cfront"] = [70, 30]
        _, z = adjust(meta, scores, meta, scores)
        self.assertEqual(z["a"], offsets["a"])
        self.assertEqual(z["c"], [23.25, 19.5])
        meta["bfront"]["side"] = "rear"
        with self.assertRaises(ValueError):
            adjust(meta, scores, meta, scores)

    def test_distractor_keeps_distance_and_omits_removals(self):
        self.assertEqual(distractor([(370, 4), (380, 5), (400, 25), (450, 31), (499, 12)]), 370)
        ts = [5, 20, 35, 180, 195, 230]
        self.assertEqual(list(windows(ts, [(20, 7), (180, 21), (230, 28)])), [(20, ts[:3])])
        self.assertEqual(agree([1, 0]), "uncertain")
        self.assertEqual(action([[0, 1, 2], [0, 1, 2]]), "other")
        self.assertEqual(action([[3, 1, 2], [0, 1, 2]]), "uncertain")
        self.assertEqual(action([[3, 3, 2], [4, 1, 2]]), "uncertain")

    def test_distractor_cannot_be_hidden(self):
        meta, packets = fixture()
        for p in packets.values():
            p.update(scope=[2, 3], clip_scope=.15, three="front", dark=.2)
        for person in ("a", "b", "c"):
            t = person+"extra"
            meta[t] = dict(clip=person, side="other")
            packets[t] = dict(asset=person, candidate=t, clip=-2, glm=[-1, -1], local_zero=-.2, three="rear",
                              scope=[-1, 1], clip_scope=-.4, dark=.1)
        r = report(meta, packets)
        self.assertEqual(r["policies"]["open"]["missing"]["wrong_other"], 3)
        self.assertEqual(r["policies"]["open"]["full"]["abstained"], 3)
        self.assertEqual(r["policies"]["scoped"]["full"]["ok"], 6)
        self.assertEqual(r["policies"]["scoped"]["missing"]["abstained"], 6)
        self.assertEqual(r["scope"]["dark"]["both_higher"], 3)
        self.assertEqual(r["policies"]["scoped"]["clip_at_equal_count"]["gap"], 3)
        for t in meta:
            meta[t]["time"] = 0 if meta[t]["side"] == "other" else 8
        self.assertEqual(diagnostics(meta, packets)["new_wrong_on_deletion"]["open"], 3)
        packets["afront"]["glm"] = []
        with self.assertRaises(ValueError):
            decision([packets["afront"]], "front", "open")

    def test_removing_evidence_never_creates_authority(self):
        _, p = fixture()
        p["ax"] = dict(p["arear"], candidate="ax")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"snapshot.sqlite"
            snapshot(p, path)
            with self.assertRaises(FileExistsError):
                snapshot(p, path)
            store = ReviewStore(path, readonly=True)
            try:
                self.assertEqual(checked(store, p, "a", "rear")["action"], "manual_review")
                del p["arear"]
                self.assertEqual(recommend(store, p, "a", "rear")["evidence"]["candidate"], "ax")
                self.assertIsNone(checked(store, p, "a", "rear", allow_partial=True)["evidence"])
                self.assertIsNone(checked(store, p, "a", "front")["evidence"])
                kept = checked(store, p, "a", "front", allow_partial=True)
                self.assertFalse(kept["verified"])
                self.assertEqual(kept["evidence"]["candidate"], "afront")
                p["afront"]["frames"] = [{"frame": 3}]
                self.assertEqual(checked(store, p, "a", "front", allow_partial=True)["changed"], 1)
                self.assertIsNone(checked(store, p, "a", "front", allow_partial=True)["evidence"])
                self.assertEqual(checked(store, p, "b", "rear")["action"], "inspect")
            finally:
                store.close()

    def test_detection_padding(self):
        a, b = geometry([], [None, None])
        c, d = geometry([[1, 2, 11, 22, .8, 7]], [None, None])
        self.assertEqual((len(a), len(b)), (len(c), len(d)))
        self.assertEqual(c[0], 1)
        self.assertEqual(b[-1], 1)

    def test_readonly_review_and_scope(self):
        _, p = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/"test.sqlite"
            store = ReviewStore(path)
            init_tickets(store, p)
            store.close()
            (folder/"calibrated_index.json").write_text(json.dumps(p), encoding="utf8")
            result = query(folder, path, "a", "前轮", "open", "adjusted")
            self.assertEqual(result["evidence"]["candidate"], "afront")
            self.assertFalse(result["verified"])
            with self.assertRaises(ValueError):
                query(folder, path, "x", "前轮", "open", "adjusted")
            db = ReviewStore(path, readonly=True)
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    db.db.execute("INSERT INTO staff VALUES('tester','agent')")
            finally:
                db.close()

    def test_rebuild_pixel_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            clip = "01_assy_0_1"
            source = folder/clip/"rgb"
            source.mkdir(parents=True)
            (folder/clip/"hands.csv").touch()
            im = Image.new("RGB", (1280, 720), "white")
            im.paste((255, 0, 0), (270, 170, 370, 470))
            buf = io.BytesIO()
            im.save(buf, "JPEG")
            raw = buf.getvalue()
            z = folder/"matched.zip"
            ref = dict(bounds=box(None), image_sha=sha(raw))
            with zipfile.ZipFile(z, "x") as pack:
                for mode, field in [("full", "full_sha"), ("hand", "view_sha")]:
                    b = io.BytesIO()
                    render(Image.open(io.BytesIO(raw)), ref["bounds"], mode).save(b, "PNG")
                    ref[field] = sha(b.getvalue())
                    pack.writestr(ref[field]+".png", b.getvalue())
            packet = dict(asset=clip, frames=[dict(ref, frame=i) for i in (1, 5, 9)])
            for i in (1, 5, 9):
                (source/f"{i:06d}.jpg").write_bytes(raw)
            self.assertEqual(verify_frames(packet, [z], folder), 3)
            packet["frames"][1]["bounds"] = box((0, 0))
            with self.assertRaisesRegex(ValueError, "Pixel mismatch"):
                verify_frames(packet, [z], folder)
            (source/"000001.jpg").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_frames(packet, [z], folder)

    def test_physical_bounds(self):
        invalid = ["f"] + [-9, 17]*26 + [1490, 100]*26
        self.assertEqual(points(invalid), [None, None])
        actual = ["f"] + [155, 189]*13 + [0, 0]*13 + [19, 38]*12 + [0, 0]*14
        self.assertEqual(points(actual), [[155., 189.], None])
        self.assertEqual(box(None), (256, 144, 1024, 576))
        self.assertEqual(box([-99, 10000]), (0, 288, 768, 720))

    def test_no_future(self):
        state = {8: [[35, 10], None], 10: [[50, 6], None], 12: [[888, 888], [200, 250]]}
        self.assertEqual(forecast(state, 12), ([50., 6.], [65., 2.]))
        state.pop(12)
        self.assertEqual(forecast(state, 12), ([50., 6.], [65., 2.]))
        state[10] = [None, None]
        self.assertEqual(forecast(state, 12), (None, None))

    def test_pixels(self):
        im = Image.new("RGB", (1280, 720), (0, 0, 0))
        for mode in ("center", "hand", "full", "swap", "joint", "joint_center", "no_hand_region"):
            v = render(im, box(None), mode)
            self.assertEqual(v.width*v.height, 448*252)
        self.assertEqual(im.getpixel((600, 350)), (0, 0, 0))

    def test_strict_generation(self):
        self.assertEqual(responses("<|begin_of_box|>宽<|end_of_box|><|user|>", ("宽", "梁")), "宽")
        self.assertIsNone(responses("宽或梁", ("宽", "梁")))

    def test_both_scores_and_ties(self):
        meta, packets = fixture()
        good = {k: v["clip"] for k, v in packets.items()}
        group, ok = metrics(meta, good)
        self.assertEqual((group["hits"], group["single_hits"], group["both_independent"]), (3, 6, 3))
        shifted = metrics(meta, {k: v+9 for k, v in good.items()})[0]
        self.assertEqual((shifted["hits"], shifted["both_independent"]), (3, 0))
        group, flat = metrics(meta, {k: 1 for k in packets}, False)
        self.assertEqual((group["hits"], group["ties"]), (0, 3))
        self.assertEqual(compare(ok, flat), dict(fixed=3, broken=0))

    def test_reference_exclusion(self):
        meta, signals = fixture()
        vec = {k: [v["clip"], 0.] for k, v in signals.items()}
        pre = reference(meta, vec, True)
        meta["afront"]["side"] = "rear"
        meta["arear"]["side"] = "front"
        post = reference(meta, vec, True)
        for kind in pre:
            self.assertEqual(pre[kind]["afront"], post[kind]["afront"])
            self.assertGreater(post[kind]["afront"], post[kind]["arear"])

    def test_reject_duplicates_and_cross_vehicle(self):
        _, p = fixture()
        with self.assertRaises(ValueError):
            decision([p["afront"], p["afront"]], "front")
        with self.assertRaises(ValueError):
            decision([p["bfront"], p["arear"]], "front")
        with self.assertRaises(ValueError):
            decision([p["bfront"]], "rear", "clip")
        with self.assertRaises(ValueError):
            decision([p["bfront"]], "unknown", "open")

    def test_missing_wrong_and_conflict(self):
        _, p = fixture()
        x, y = p["afront"], p["arear"]
        self.assertIsNone(decision([y], "front", "open"))
        self.assertEqual(decision([y, x], "front"), x)
        self.assertEqual(decision([x, y], "rear"), y)
        x["glm"][0] = -2
        self.assertIsNone(decision([y, x], "front"))
        self.assertIsNone(decision([y, x], "front", "open"))

    def test_simulated_scope(self):
        meta, packets = fixture()
        self.assertEqual(gate_stats(meta, packets)["agreement"]["correct"], 3)
        store = ReviewStore()
        self.addCleanup(store.close)
        init_tickets(store, packets)
        result = recommend(store, packets, "a", "front")
        self.assertEqual(result["evidence"]["candidate"], "afront")
        self.assertFalse(result["verified"])
        store.propose("assistant", result["ticket"], result)
        self.assertFalse(store.explain("a:front")["scope_satisfied"])
        self.assertEqual(store.explain("a:front")["status_now"], "open")
        for part in ("afront", "arear"):
            packets[part]["clip"] = 0
        self.assertEqual(recommend(store, packets, "a", "front")["action"], "manual_review")


if __name__ == "__main__":
    unittest.main()
