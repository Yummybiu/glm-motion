"""Reproduce the separate, untrained RGB difference check on KIT hardware repair."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from kit_audit import ARCHIVES, events

TIMES = (108, 142, 150, 152, 160, 166, 167, 172, 174, 179, 181, 183, 185, 186, 188, 193)
LIMITS = (0.01, 0.03, 0.05)


def decode(raw):
    with Image.open(BytesIO(raw)) as image:
        if image.size != (640, 480):
            raise ValueError("Unexpected frame dimensions")
        scaled = image.convert("RGB").resize((448, 336), Image.Resampling.BICUBIC)
    return np.asarray(scaled, dtype=np.int16)


def changed(a, b):
    # Promote both images before subtraction, even for uint8 callers.
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=2)
    return float((delta > 25.5).mean())


def pair_rows(segments, fetch):
    """For each subject, follow the support hand at 108 and look up the current hold label."""
    rows = {t: [] for t in TIMES[1:]}
    for s in range(1, 7):
        folder = f"subject_{s}/task_6_w_hard_drive/take_8"
        ev = events(json.loads(segments.read(f"bimacs_rgbd_data_ground_truth/{folder}.json")))
        hand, = [e.hand for e in ev if e.start <= TIMES[0] < e.end and e.code == 5]
        if not any(e.hand != hand and e.start <= TIMES[0] < e.end and e.code == 11 for e in ev):
            raise ValueError("Missing screw action at the reference frame")
        for t in TIMES:
            key = f"bimacs_rgbd_data/{folder}/rgb/chunk_1/frame_{t}.png"
            frame = decode(fetch(s, key))
            if t == TIMES[0]:
                first = frame
                continue
            now, = [x.code for x in ev if x.hand == hand and x.start <= t < x.end]
            rows[t].append((now == 5, changed(first, frame)))
    return rows


def count(rows):
    flat = [pair for group in rows.values() for pair in group]
    return dict(n=len(flat), always_hold=sum(held for held, _ in flat),
                correct=[sum((area <= x) == held for held, area in flat) for x in LIMITS])


def evaluate(root):
    gt = root / next(iter(ARCHIVES))
    if hashlib.sha256(gt.read_bytes()).hexdigest() != ARCHIVES[gt.name]:
        raise ValueError("Check annotation file and SHA-256")
    # Accept either extracted RGB folders or the original subject ZIP files.
    with ExitStack() as stack:
        labels = stack.enter_context(ZipFile(gt))
        archives = {}

        def fetch(subject, key):
            if (root / key).is_file():
                return (root / key).read_bytes()
            if subject not in archives:
                name = root / f"bimacs_rgbd_data_subject_{subject}.zip"
                archives[subject] = stack.enter_context(ZipFile(name))
            return archives[subject].read(key)

        rows = pair_rows(labels, fetch)
    return dict(thresholds=LIMITS, frame_174=count({174: rows[174]}), all=count(rows),
                per_time={t: count({t: group}) for t, group in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Original annotation ZIP and RGB folder or ZIPs")
    print(json.dumps(evaluate(parser.parse_args().root), indent=2))
