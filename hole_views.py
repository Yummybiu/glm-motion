"""Prepare aligned local/global views for a blind two-mount comparison. No positions leave the key."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
import json
import zipfile

import numpy as np
from PIL import Image

from contact_track import pink, read, require, save
from contact_anchor import skin, fraction
from position_inputs import trace
from retain_roles import affinity

OFFSETS = (-6, 0, 6)


def digest(b):
    return sha256(b).hexdigest()


def cohort(root, prior):
    """Use all prior pairs and all pairs in records with at least three installation events."""
    old = {row["case"] for row in prior.values()}
    cases = {}
    for path in sorted(root.rglob("PSR_labels_raw.csv")):
        name = path.parent.name
        events = trace(path.parent)[1]
        for (t, u, _), (s, v, _) in combinations(events, 2):
            k = f"{name}.{t}.{s}"
            if k in old or len(events) >= 3:
                require(k not in cases)
                cases[k] = dict(rec=name, times=[t, s], mounts=[u, v], old=k in old, multi=len(events) >= 3)
    require(old <= cases.keys() and cases)
    for r in prior.values():
        a = cases[r["case"]]
        require(r["times"] == a["times"] and r["same"] == (a["mounts"][0] == a["mounts"][1]))
    return cases


def center(im, points):
    """Anchor in 448 x 252 coordinates. Use only the current RGB image."""
    import cv2
    tips = [np.asarray(h)[[4, 8, 12]] for h in points]
    target = np.vstack(tips).mean(0) if tips else np.array([224., 126.])
    n, _, stats, centers = cv2.connectedComponentsWithStats(pink(im).astype("uint8"))
    flesh = skin(im)
    choices = []
    for j in range(1, n):
        _, _, w, h, size = stats[j]
        c = centers[j]
        d = np.linalg.norm(c-target)
        if not (12 <= size <= 720 and max(w, h) <= 44 and d < (115 if tips else 160)):
            continue
        contact = .67*fraction(flesh, c, 3, 14)+.33*fraction(flesh, c, 14, 28)
        pinch = affinity(c, points, (4, 8, 12))
        choices.append((.55*contact+.45*pinch, -float(d), j))
    if choices:
        q, _, j = max(choices)
        xy = centers[j]
    else:
        q, xy = 0., target
    return np.clip(xy, [0, 0], [447, 251]), float(q), len(choices)


def crop_box(xy):
    x, y = np.clip(np.rint(np.asarray(xy)/.35-224), [0, 0], [832, 272]).astype(int).tolist()
    return [x, y, x+448, y+448]


def encode(image):
    buf = BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def build(root, refs, weights, dest):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    cv2.setNumThreads(1)
    dest.mkdir(exist_ok=True, parents=True)
    model = weights.read_bytes()
    args = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        num_hands=2, min_hand_detection_confidence=.35, min_hand_presence_confidence=.35)
    cases = cohort(root, read(refs))
    records = sorted({(r["rec"], t) for r in cases.values() for t in r["times"]})
    entries, packed, tasks, key = {}, {}, {}, {}
    with vision.HandLandmarker.create_from_options(args) as detector:
        for name, t in records:
            row = []
            for delta in OFFSETS:
                raw = (root/name/"rgb"/f"{t+delta:06d}.jpg").read_bytes()
                rgb = Image.open(BytesIO(raw)).convert("RGB")
                require(rgb.size == (1280, 720))
                hit = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(rgb)))
                hands = [[[round(v.x*448, 4), round(v.y*252, 4)] for v in hand] for hand in hit.hand_landmarks]
                thumb = np.array(rgb.resize((448, 252), Image.Resampling.LANCZOS))
                xy, q, count = center(thumb, hands)
                box = crop_box(xy)
                detail = rgb.crop(box)
                blur = float(cv2.Laplacian(np.array(detail.convert("L")), cv2.CV_64F).var())
                full, local = encode(rgb), encode(detail)
                token = digest(full)
                packed[token+".png"] = full
                packed[token+"-local.png"] = local
                require(token not in entries, "duplicated source frame")
                entries[token] = dict(source=digest(raw), box=box, local=digest(local), xy=xy.tolist(),
                                      hands=len(hands), candidates=count, contact=q, sharp=blur,
                                      quality=q+.12*min(1., blur/150))
                row.append(token)
            key[name, t] = row
    hidden = {}
    for case, rec in cases.items():
        matrix = [key[rec["rec"], t] for t in rec["times"]]
        alias = digest("".join(sum(matrix, [])).encode())
        require(alias not in tasks)
        tasks[alias] = [sorted(side) for side in matrix]
        hidden[alias] = dict(case=case, **rec, frames=matrix)
    with zipfile.ZipFile(dest/"frames.zip", "x") as z:
        z.writestr("jobs.json", json.dumps(tasks, sort_keys=True))
        for f, buf in sorted(packed.items()):
            z.writestr(f, buf)
    save(dest/"key.json", dict(cases=hidden, entries=entries,
         meta=dict(archive=digest((dest/"frames.zip").read_bytes()), weights=digest(model),
                   code=digest(Path(__file__).read_bytes()), mediapipe=mp.__version__, opencv=cv2.__version__)))
    print("events", len(records), "frames", len(entries), "pairs", len(tasks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "refs", "weights", "dest"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
