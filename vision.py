"""CPU-only, label-free measurements and reversible view generation."""

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

MODELS = Path.home() / ".cache/rtmlib/hub/checkpoints"
WEIGHTS = (
    "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx",
    "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.onnx",
)
EDGE = 392


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def iou(a, b):
    x, y = np.maximum(a[:2], b[:2])
    X, Y = np.minimum(a[2:], b[2:])
    inter = max(X - x, 0) * max(Y - y, 0)
    return float(
        inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    )


def center(box):
    b = np.asarray(box, dtype=float)
    return (b[:2] + b[2:]) / 2


def pick(boxes, click, prev=None):
    if not len(boxes):
        return None

    def score(b):
        a = np.maximum(1, b[2:] - b[:2])
        if prev is None:
            d = (np.array(click) - center(b)) / a
            return float(np.linalg.norm(d)) + float(np.max(np.abs(d)) > 0.55)
        wh = np.maximum(1, prev[2:] - prev[:2])
        d = np.linalg.norm((center(b) - center(prev)) / wh)
        return float(1 - iou(prev, b) + 0.65 * d + 0.18 * abs(np.log(a / wh)).sum())

    candidate = min(boxes, key=score)
    return candidate if score(candidate) <= (1.02 if prev is None else 1.66) else None


class Estimator:
    def __init__(self, folder=MODELS):
        import cv2
        from rtmlib import RTMPose, YOLOX
        import onnxruntime as ort

        cv2.setNumThreads(1)
        ps = [folder / name for name in WEIGHTS]
        if not all(p.is_file() for p in ps):
            raise FileNotFoundError(ps)
        self.det = YOLOX(str(ps[0]), score_thr=0.45, device="cpu")
        self.pose = RTMPose(str(ps[1]), device="cpu")
        self.info = dict(
            weights={p.name: sha(p.read_bytes()) for p in ps},
            rtmlib=metadata.version("rtmlib"),
            ort=ort.__version__,
            cv=cv2.__version__,
            numpy=np.__version__,
            providers=self.det.session.get_providers(),
        )
        if (
            self.info["providers"] != ["CPUExecutionProvider"]
            or self.pose.session.get_providers() != self.info["providers"]
        ):
            raise RuntimeError("CPUExecutionProvider required")

    def run(self, images, click):
        h, w = images[0].shape[:2]
        point = np.array(click) * [w, h]
        prev = None
        seen = []
        for image in images:
            if image.shape[:2] != (h, w):
                raise ValueError("Mixed frame dimensions")
            start = perf_counter()
            boxes = np.array(self.det(image)).reshape(-1, 4).clip([0, 0, 0, 0], [w, h, w, h])
            boxes = boxes[(boxes[:, 2:] - boxes[:, :2]).min(axis=1) > 8]
            b = pick(boxes, point, prev)
            dt = perf_counter() - start
            rec = dict(count=len(boxes), box=None, joints=None, detection_s=dt, pose_s=0.0)
            if b is not None:
                prev = b
                start = perf_counter()
                xy, scores = self.pose(image, bboxes=[b.tolist()])
                rec.update(
                    box=b.tolist(),
                    joints=np.c_[xy[0], scores[0]].tolist(),
                    pose_s=perf_counter() - start,
                )
            seen.append(rec)
        return seen


def square(box, pad=1.14):
    edge = max(16, int(np.ceil(max(box[2] - box[0], box[3] - box[1]) * pad)))
    x, y = np.floor(center(box) - edge / 2).astype(int)
    return [int(x), int(y), edge]


def windows(seen, w, h):
    raw = square([0, 0, w, h], 1.0)
    valid = [r["box"] for r in seen if r["box"] is not None]
    if valid:
        b = np.asarray(valid)
        fixed = square([*b[:, :2].min(0), *b[:, 2:].max(0)])
    else:
        fixed = raw
    return dict(
        full=[raw] * len(seen),
        fixed=[fixed] * len(seen),
        follow=[square(r["box"]) if r["box"] is not None else fixed for r in seen],
    )


def render(img, box, win, edge=EDGE):
    import cv2

    # Continuous coordinates on pixel edges. Convert to OpenCV pixel-center convention.
    x, y, size = win
    scale = edge / size
    mat = np.array(
        [[scale, 0, (-x + 0.5) * scale - 0.5], [0, scale, (-y + 0.5) * scale - 0.5]], dtype=float
    )
    out = cv2.warpAffine(
        img,
        mat,
        (edge, edge),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(105, 105, 105),
    )
    if box is not None:
        a, b = np.round((np.asarray(box).reshape(2, 2) - [x, y]) * scale).astype(int)
        cv2.rectangle(out, tuple(a), tuple(b), (0, 225, 255), 1, cv2.LINE_AA)
    return out


def measure(seen, side):
    k = {"left": 5, "right": 6}[side]
    ends = [seen[0], seen[-1]]
    if any(r["joints"] is None for r in ends):
        return None
    a = np.asarray([r["joints"] for r in ends], float)[:, [k, k + 4]]
    if not np.isfinite(a).all():
        return None
    s, w = a[:, :, 1].T
    return dict(
        shoulder=s.tolist(),
        wrist=w.tolist(),
        confidence=float(a[:, :, 2].min()),
        screen=float(w[1] - w[0]),
        body=float((w[1] - s[1]) - (w[0] - s[0])),
    )


def write_views(req, images, estimator, out):
    import cv2

    start = perf_counter()
    h, w = images[0].shape[:2]
    seen = estimator.run(images, req["click"])
    win = windows(seen, w, h)
    events = {}
    idx = [0, len(images) - 1]
    target = out / req["id"]
    target.mkdir(parents=True, exist_ok=True)
    for tag, rects in win.items():
        events[tag] = []
        for i in range(len(images)) if tag == "full" else idx:
            view = render(images[i], seen[i]["box"], rects[i])
            ok, buf = cv2.imencode(".png", view)
            if not ok:
                raise ValueError("PNG encode failed")
            file = target / f"{tag}-{i}.png"
            file.write_bytes(buf)
            events[tag].append(
                dict(
                    file=file.relative_to(out).as_posix(),
                    sha256=sha(buf.tobytes()),
                    frame=req["frames"][i],
                )
            )
    item = dict(
        id=req["id"],
        frames=req["frames"],
        click=req["click"],
        side=req["side"],
        width=w,
        height=h,
        input_sha=req["sha256"],
        windows=win,
        tracks=seen,
        images=events,
        estimate=measure(seen, req["side"]),
        prep_s=perf_counter() - start,
    )
    if "seconds" in req:
        item["seconds"] = req["seconds"]
    save(target / "index.json", item)
    return item
