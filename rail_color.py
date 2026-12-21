"""Replace only P by a fixed colour/contact proposal. Keep the auxiliary structural marks."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
from contact_track import pink, require, save
from contact_anchor import skin, fraction
from evidence_glm import sha
from rail_inputs import visual
from rail_cv import read_inputs


def choose(image, axis):
    if not axis:
        return None
    import cv2
    b = np.array(axis["b"], float)
    u = (b-axis["a"])/axis["pitch"]
    step = np.linalg.norm(u)
    expected = [b+u, b+2*u]
    im = np.asarray(image)
    skin_mask = skin(im)
    n, _, boxes, centers = cv2.connectedComponentsWithStats(pink(im).astype(np.uint8))
    best = None
    for i in range(1, n):
        _, _, w, h, area = boxes[i]
        if not (12 <= area <= 1600 and max(w, h) <= 56):
            continue
        p = centers[i]
        d = min(np.linalg.norm(p-c) for c in expected)/step
        if d > 2:
            continue
        value = 2*fraction(skin_mask, p, 4, 18)+fraction(skin_mask, p, 18, 35)-.5*d
        if best is None or value > best[0]:
            best = value, np.rint(p).astype(int).tolist()
    return None if best is None else best[1]


def build(root, negative=False):
    key, plan, jobs = read_inputs(root)
    out, guide, frames = {}, {}, {}
    with zipfile.ZipFile(root/"bundle.zip") as z:
        for i, e in enumerate(key["events"][:4*len(plan["blocks"])]):
            h = e["job"]
            base = jobs[h]
            data = z.read(base["rgb"]["images"][0]+".png")
            require(sha(data) == base["rgb"]["images"][0])
            pic = Image.open(BytesIO(data)).convert("RGB")
            axis = base["axis"]["axis"]
            q = choose(pic, axis)
            buf = BytesIO()
            visual(pic, q, axis).save(buf, "PNG")
            im = sha(buf.getvalue())
            frames[im] = buf.getvalue()
            traj = base["path"]["images"][1]
            frames[traj] = z.read(traj+".png")
            a = dict(images=[im], point=q, axis=axis)
            row = dict(axis=a, path=dict(a, images=[im, traj], path=base["path"]["path"]))
            if negative:
                row = {}
                donor = key["events"][i ^ 2]
                require(e["end"] == donor["end"] and e["person"] != donor["person"])
                for m, source in [("swap", jobs[donor["job"]]["path"]), ("shuffle", base["shuffle"])]:
                    ref = source["images"][1]
                    frames[ref] = z.read(ref+".png")
                    row[m] = dict(a, images=[im, ref], path=source["path"])
            k = sha(json.dumps(row, sort_keys=True).encode())
            require(k not in out)
            out[k], guide[k] = row, h
    tag = "negative" if negative else "color"
    path = root/(tag+".zip")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(out, sort_keys=True).encode())
        for k, buf in sorted(frames.items()):
            z.writestr(zipfile.ZipInfo(k+".png"), buf)
    save(root/(tag+"_key.json"), dict(parent=key["archive"], archive=sha(path.read_bytes()), guide=guide))
    print("events", len(guide), "automatic points", sum(next(iter(r.values()))["point"] is not None for r in out.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--negative", action="store_true")
    args = p.parse_args()
    build(args.root, args.negative)
