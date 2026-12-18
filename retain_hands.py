"""Optional frozen image-only hand detections. One independent pass per real frame."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from contact_track import STEPS, index, times, require, save, read


def schedule(rec, step):
    return sorted(set(times(rec, step, "dense")+rec["events"][step]["times"]["A"]))


def run(bank, root, weights, dest):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    raw_model = weights.read_bytes()
    args = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=raw_model),
        num_hands=2, min_hand_detection_confidence=.35, min_hand_presence_confidence=.35)
    meta = dict(model=sha256(raw_model).hexdigest(), code=sha256(Path(__file__).read_bytes()).hexdigest(),
                package=mp.__version__)
    with vision.HandLandmarker.create_from_options(args) as detector:
        for k, rec in index(bank).items():
            path = dest/(k+".json")
            if path.exists():
                require(read(path)["meta"] == meta)
                continue
            rows = {}
            for t in sorted({n for s in STEPS for n in schedule(rec, s)}):
                raw = (root/(k+"_main_0_1")/"rgb"/f"{t:06d}.jpg").read_bytes()
                with Image.open(BytesIO(raw)) as image:
                    require(image.size == (1280, 720))
                    rgb = np.array(image.convert("RGB"))
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                points = [[[round(v.x*448, 4), round(v.y*252, 4)] for v in hand] for hand in result.hand_landmarks]
                rows[str(t)] = dict(points=points, source=sha256(raw).hexdigest())
            save(path, dict(meta=meta, rows=rows))
            print(k, len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("bank", "root", "weights", "dest"):
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
