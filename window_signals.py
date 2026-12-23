"""Offline baselines on identical real frame positions, no models or file labels."""
import numpy as np
from PIL import Image


def gray_change(images):
    """Archived baseline: mean absolute luminance difference at 48 x 32."""
    values = []
    prev = None
    for image in images:
        if not isinstance(image, Image.Image):
            raise ValueError("Pillow images required")
        frame = np.asarray(image.convert("L").resize((48, 32)), dtype=np.float64)
        values.append(0. if prev is None else float(np.abs(frame - prev).mean()))
        prev = frame
    if not values:
        raise ValueError("empty frame stream")
    return values


def rgb_change(features):
    """One minus consecutive cosine similarity of frozen image embeddings."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected a finite frame x dimension matrix")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 1e-12).any():
        raise ValueError("invalid feature norm")
    x = x / norm
    return [0.] + np.clip(1. - (x[1:] * x[:-1]).sum(axis=1), 0., 2.).tolist()


def query_scores(files, times, images, text, samples, tolerance=1e-6):
    """Validate one query's full semantic stream against archived four-frame means.

    images maps all four IDs to matrices with the same row order as times.
    samples maps those IDs to eight (indices, stored_mean) pairs. Check frame
    timestamps and feature provenance upstream. Never use a missing score as 0.
    """
    if (len(set(files)) != 4 or len(files) != 4 or set(files) != set(images)
            or set(files) != set(samples) or not set(files).issubset(times)
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("incomplete query, sample or image coverage")
    q = np.asarray(text, dtype=np.float32)
    if q.ndim != 1 or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-4:
        raise ValueError("expected a unit query vector")
    semantic = {}
    for uid in files:
        x = np.asarray(images[uid], dtype=np.float32)
        if (x.shape != (len(times[uid]), len(q)) or len(samples[uid]) != 8
                or not np.isfinite(x).all() or np.any(np.abs(np.linalg.norm(x,axis=1)-1) > 1e-4)):
            raise ValueError("unverified image features or original candidate set")
        scores = np.round(x @ q, 6).astype(float)
        for ix, expected in samples[uid]:
            if (len(ix) != 4 or any(type(i) is not int or not 0 <= i < len(scores) for i in ix)
                    or not np.isfinite(expected) or abs(scores[list(ix)].mean()-expected) > tolerance):
                raise ValueError("four-frame means disagree with the archived query")
        semantic[uid] = scores.tolist()
    return semantic
