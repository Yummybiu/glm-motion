"""Rank existing clips for review. No annotations required for any feature."""

from time import perf_counter
import cv2
import numpy as np


def consistent(a, b, pts, scale):
    if len(pts) == 0:
        return np.empty((0, 2)), np.zeros(0, dtype=bool)
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    options = dict(
        winSize=(25, 25),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    )
    q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
    back, t, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
    error = np.linalg.norm((back - p).reshape(-1, 2), axis=1)
    ok = s.ravel().astype(bool) & t.ravel().astype(bool) & (error < max(1.5, 0.01 * scale))
    return q.reshape(-1, 2), ok


def step(a, b, r, s, side):
    if r["box"] is None or s["box"] is None:
        return dict(risk=1.0, missing=True)
    left, top, right, bottom = r["box"]
    w, h = right - left, bottom - top
    x, y, u, v = s["box"]
    scale = max(16, (h + v - y) / 2)
    mask = np.zeros_like(a)
    mask[
        int(top + 0.08 * h) : int(bottom - 0.08 * h), int(left + 0.12 * w) : int(right - 0.12 * w)
    ] = 255
    corners = cv2.goodFeaturesToTrack(a, 100, 0.012, max(3, int(0.02 * scale)), mask=mask)
    corners = np.empty((0, 2)) if corners is None else corners.reshape(-1, 2)
    joints = np.asarray(r["joints"])
    nextj = np.asarray(s["joints"])
    nxt, ok = consistent(a, b, np.vstack([corners, joints[:, :2]]), scale)
    n = len(corners)
    tracked = nxt[:n][ok[:n]]
    inside = (tracked[:, 0] >= x) & (tracked[:, 1] >= y) & (tracked[:, 0] < u) & (tracked[:, 1] < v)
    support = float(inside.sum() / max(n, 10))
    residual = np.linalg.norm(nxt[n:] - nextj[:, :2], axis=1) / scale
    maskj = ok[n:] & (joints[:, 2] > 0.3) & (nextj[:, 2] > 0.3)
    median = float(np.median(residual[maskj])) if maskj.sum() >= 3 else None
    k = 5 if side == "left" else 6
    pair = [float(residual[j]) for j in (k, k + 4) if ok[n + j]]
    pose_bad = 0.8 if median is None else min(1.0, median / 0.2)
    arm_bad = 0.55 if not pair else min(1.0, max(pair) / 0.22)
    risk = 0.4 * (1 - support) + 0.3 * pose_bad + 0.3 * arm_bad
    return dict(
        corners=n,
        returned=len(tracked),
        support=support,
        joints=int(maskj.sum()),
        median_joint_error=median,
        arm_error=pair,
        risk=risk,
    )


def review(v, images):
    if v["estimate"] is None:
        return dict(id=v["id"], status="no_answer")
    t0 = perf_counter()
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    tracks = v["tracks"]
    steps = [step(a, b, r, s, v["side"]) for a, b, r, s in zip(gray, gray[1:], tracks, tracks[1:])]
    optical = max(d["risk"] for d in steps)
    confidence = 1 - v["estimate"]["confidence"]
    return dict(
        id=v["id"],
        status="answered",
        steps=steps,
        flow=optical,
        confidence=confidence,
        combined=max(optical, confidence),
        wall_s=perf_counter() - t0,
    )
