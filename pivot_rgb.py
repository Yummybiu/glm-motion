"""Post-hoc sensor-free selector. Same RGB score, no hands even in the candidate proposal."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from contact_anchor import candidate, fraction, skin
from contact_track import pink, read, save, require
from pivot_score import ORDER
from retain_roles import sha


def quality(rgb):
    image = np.asarray(rgb.resize((448, 252), Image.Resampling.LANCZOS))
    p = candidate(image, [None, None])
    return fraction(pink(image), p, 0, 13)-fraction(skin(image), p, 3, 17)


def run(root, labels):
    import cv2
    cv2.setNumThreads(1)
    bank = read(root/"selected.json")
    pool = read(root/"plan.json")["pool"]
    result = {}
    for k, z in pool.items():
        if not z["complete"]:
            continue
        group = result[k] = {}
        for s in ORDER:
            scores = {}
            for t in z["events"][s]["views"]:
                f = labels/k/"rgb"/f"{t:06d}.jpg"
                require(sha(f) == bank["rows"][k][s][str(t)]["sha"])
                with Image.open(f) as im:
                    scores[t] = float(quality(im.convert("RGB")))
            group[s] = max(scores, key=lambda t: (scores[t], t))
    save(root/"rgb_only.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    run(**vars(cli.parse_args()))
