"""Post-hoc alternative. Detect a unique site directly in each independent return."""
import argparse
from pathlib import Path
import numpy as np

from contact_track import read, save, require, pink
from contact_anchor import skin
from couple_cv import blur
from reveal_cv import digest, packet, relative
from rail_inputs import signed
from reveal_plan import SLOTS


def detect(im, ref):
    """Symmetric search. A strong grey spot on either side may still be a distractor."""
    if not ref:
        return []
    import cv2
    high, low = im.max(-1), im.min(-1)
    dark = (high < 145) & (high-low < 37) & (high > 16)
    white = (low > 138) & (high-low < 53)
    flesh = skin(im)
    small, wide = blur(dark, 11), blur(dark, 31)
    peaks = (small == cv2.dilate(small, np.ones((11, 11), np.uint8))) & (small >= .24)
    yy, xx = np.nonzero(peaks & dark & ~flesh & ~pink(im))
    contact, support = blur(flesh, 17), blur(white, 39)
    candidates = {}
    for x,y in zip(xx,yy):
        if contact[y,x] > .34 or support[y,x] < .09 or wide[y,x] > .62:
            continue
        point = [int(x),int(y)]
        a,b = relative(ref,point)
        if not (.45 < a < 2.55 and .30 < abs(b) < 1.37):
            continue
        value = signed(point,ref)
        if not value:
            continue
        d = min(abs(a-1),abs(a-2))
        score = float(small[y,x] - .75*wide[y,x] + .65*support[y,x] -
                      contact[y,x] - .40*d**2 - .72*(abs(b)-.71)**2)
        if score < .34:
            continue
        side = value>0
        if side not in candidates or candidates[side]["score"] < score:
            candidates[side] = dict(point=point,score=score,value=value)
    return list(candidates.values())


def unique(path, slots):
    # One sign must be supported across all accepted peaks. Never consult the action label.
    items = [(m,r) for m in sorted(path) for r in slots[m]]
    if len({r["value"]>0 for m,r in items})!=1:
        return None
    return max(items,key=lambda pair:pair[1]["score"])


def run(root, labels):
    import cv2
    cv2.setNumThreads(1)
    sensors = read(root/"observations.json")
    hashes = read(root/"hashes.json")
    jobs = read(root/"plan.json")["jobs"]
    rows = {}
    for i,(h,j) in enumerate(jobs.items()):
        rows[h] = {}
        for m in SLOTS:
            slot = sensors["rows"][h]["slots"][m]
            if not slot["axis"]:
                rows[h][m] = []
                continue
            im,png = packet(labels,j["k"],j["when"][m],hashes[h][m])
            require(png == slot["png"])
            rows[h][m] = detect(im,slot["axis"])
        if (i+1)%10==0:
            print(i+1,flush=True)
    save(root/"direct.json", dict(source=digest(root/"observations.json"), code=digest(Path(__file__)), rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("labels",type=Path)
    run(**vars(p.parse_args()))
