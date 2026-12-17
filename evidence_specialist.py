"""Coverage check on published IndustReal+Synthetic ASD predictions, test intersection only."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from evidence_frames import features, select
from evidence_glm import write
from procedure_audit import ensure, rows


def loose_change(frames):
    """One global error label. No attribution to a component is possible."""
    labels = [int(max(rs, key=lambda r: float(r["bb_conf"]))["bb_class"])
              for _, rs in sorted(frames.items()) if rs]
    return any(v == 23 and any(1 <= w <= 22 for w in labels[i+1:]) for i, v in enumerate(labels))


def run(folder, roots, archive):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    paths = {p.parent.name: p.parent for p in roots.rglob("PSR_labels_raw.csv")}
    results = {}
    with zipfile.ZipFile(archive) as z:
        for tag, item in manifest.items():
            clip = item["clip"]
            paths_in_zip = [k for k in z.namelist() if k.endswith("/"+clip+"_results_pred.csv")]
            if not paths_in_zip:
                continue
            ensure(len(paths_in_zip) == 1, "duplicate files")
            frames = {}
            times = item["times"]
            for row in csv.DictReader(z.read(paths_in_zip[0]).decode("utf-8-sig").splitlines()):
                ensure(row["clip"] == clip and 0 <= int(row["bb_class"]) <= 23, "unknown prediction")
                n = int(row["framenr"])
                if times[0] <= n <= times[-1] and int(row["bb_class"]) > 0:
                    frames.setdefault(n, []).append(row)
            root = paths[clip]
            hands = {int(Path(r[0]).stem): r for r in rows((root/"hands.csv").read_text(encoding="utf-8-sig"))}
            feats = []
            for t in times:
                boxes = []
                for row in frames.get(t, []):
                    # Same center convention as plot_bboxes in the author's PSR code.
                    x, y, w, h, p = (float(row["bb_"+k]) for k in ("x", "y", "w", "h", "conf"))
                    boxes.append([x-w/2, y-h/2, x+w/2, y+h/2, p])
                with Image.open(root/"rgb"/f"{t:06d}.jpg") as im:
                    feats.append(features(np.asarray(im.convert("RGB")), hands[t], boxes))
            groups = [any(f["object_hand"] > 0 for f in feats[i:i+3]) for i in (0, 3)]
            subset = {t: frames.get(t, []) for t in times}
            results[tag] = dict(pair=select(feats, "object_hand"), six_found=sum(map(bool, subset.values())),
                                groups=groups, in_window=len(frames), change_six=loose_change(subset),
                                change_all=loose_change(frames))
    ensure(bool(results), "No predictions for pilot")
    write(folder/"specialist.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("folder", "recordings", "archive"):
        cli.add_argument(flag, type=Path)
    a = cli.parse_args()
    run(a.folder, a.recordings, a.archive)
