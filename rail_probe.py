"""Post-hoc checks: move one hypothetical point on a fixed axis, or swap observed paths."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
from contact_track import read, save, require
from evidence_glm import sha
from rail_inputs import signed, point_ok, visual, SIZE
from rail_cv import read_inputs


def moves(point, axis):
    """Points one or two pitches out from B, preserving the original lateral offset."""
    if point is None or axis is None:
        return []
    p = np.array(point, float)
    b = np.array(axis["b"], float)
    u = b-axis["a"]
    orthogonal = p-b-((p-b) @ u)/(u @ u)*u
    points = [np.rint(b+orthogonal+d*u/axis["pitch"]).astype(int).tolist() for d in [1, 2]]
    if not all(point_ok(q) for q in points):
        return []
    require(signed(points[0], axis)*signed(points[1], axis) < 0)
    return points


def build(root):
    key, plan, jobs = read_inputs(root)
    output, guide, frames = {}, {}, {}

    def emit(img):
        buf = BytesIO()
        img.save(buf, "PNG")
        data = buf.getvalue()
        k = sha(data)
        frames[k] = data
        return k

    with zipfile.ZipFile(root/"bundle.zip") as z:
        for i, e in enumerate(key["events"][:4*len(plan["blocks"])]):
            h = e["job"]
            swap = key["events"][i ^ 2]
            require(swap["end"] == e["end"] and swap["pair"]//2 == e["pair"]//2 and
                    swap["target"] != e["target"] and swap["person"] != e["person"])
            pack = jobs[h]
            foreign = jobs[swap["job"]]["path"]
            a = pack["axis"]
            row = dict(swap=dict(a, path=foreign["path"], images=[*a["images"], foreign["images"][1]]))
            for k in row["swap"]["images"]:
                frames[k] = z.read(k+".png")
                require(sha(frames[k]) == k)
            raw = Image.open(BytesIO(z.read(pack["rgb"]["images"][0]+".png"))).convert("RGB")
            for j, q in enumerate(moves(a["point"], a["axis"])):
                for label, base in [("scene", raw), ("bare", Image.new("RGB", SIZE, "#202020"))]:
                    row[label+str(j)] = dict(images=[emit(visual(base, q, a["axis"]))], point=q, axis=a["axis"])
            k = sha(json.dumps(row, sort_keys=True).encode())
            require(k not in output)
            output[k] = row
            guide[k] = dict(original=h, donor=swap["job"])
    path = root/"probe.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("jobs.json"), json.dumps(output, sort_keys=True).encode())
        for k, buf in sorted(frames.items()):
            z.writestr(zipfile.ZipInfo(k+".png"), buf)
    save(root/"probe_key.json", dict(parent=key["archive"], archive=sha(path.read_bytes()), guide=guide))
    print("events", len(guide), "eligible", sum("bare0" in p for p in output.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
