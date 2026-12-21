"""RGB pin-head localization, directed nut-to-head matching and optional hand support."""
import numpy as np
from contact_track import pink, require
from contact_anchor import skin
from rail_inputs import signed

SIZE = (560, 315)
KINDS = ("rgb", "hands")


def windows(images):
    """Middle -> neighbour motion in both directions, with local rigid translation removed."""
    import cv2
    gs = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    scores = []
    for g in (gs[0], gs[2]):
        flow = cv2.calcOpticalFlowFarneback(gs[1], g, None, .5, 3, 17, 3, 5, 1.2, 0)
        flow = np.clip(flow, -48., 48.)
        delta = flow - cv2.boxFilter(flow, -1, (53, 53))
        scores.append(np.minimum(np.linalg.norm(delta, axis=-1)/6., 1.))
    return .5*(scores[0]+scores[1])


def blur(a, w):
    import cv2
    return cv2.boxFilter(a.astype(np.float32), -1, (w, w), borderType=cv2.BORDER_CONSTANT)


def separate(candidates, field, n, gap):
    selected = []
    for r in sorted(candidates, key=lambda z: -z[field]):
        if all(np.linalg.norm(np.subtract(r["xy"], z["xy"])) >= gap for z in selected):
            selected.append(r)
            if len(selected) == n:
                break
    return selected


def proposals(im, motion):
    import cv2
    high, low = im.max(-1), im.min(-1)
    dark = (high < 145) & (high-low < 37) & (high > 16)
    white = (low > 138) & (high-low < 53)
    masks = dict(p=pink(im), q=dark)
    flesh = skin(im)
    close = blur(flesh, 29)
    far = blur(flesh, 49)
    contact = np.clip(1.1*close+.85*far, 0, 1.3)
    bone = blur(white, 35)
    move = blur(motion, 21)
    result = {}
    for side, mask in masks.items():
        n, _, boxes, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        seeds = []
        for i in range(1, n):
            x, y, w, h, a = boxes[i]
            if not 7 <= a <= 2000 or max(w, h) > 63:
                continue
            seeds.append(tuple(np.rint(centers[i]).astype(int)))
        sm = blur(mask, 11)
        peaks = (sm >= cv2.dilate(sm, np.ones((13, 13), np.uint8))) & (sm > .15)
        ys, xs = np.nonzero(peaks & mask)
        if len(xs):
            ids = np.argsort(-(contact[ys, xs]+sm[ys, xs]*.3+bone[ys, xs]*.4), kind="stable")[:250]
            seeds += [(xs[i], ys[i]) for i in ids]
        rows = []
        if not seeds:
            result[side] = []
            continue
        yy, xx = np.array(sorted(set(seeds))).T[::-1]
        frac = blur(mask, 19)[yy, xx]
        wide = blur(mask, 35)[yy, xx]
        strength = np.minimum(frac/.48, 1.) + .24*sm[yy, xx] - .9*wide
        if side == "q":
            # A head is small and grey. Its score uses no pink or nut detections.
            strength -= .45*np.maximum(0., wide-.22)
        for i, (x, y) in enumerate(zip(xx, yy)):
            if frac[i] < .035:
                continue
            center = 1.-np.hypot((x-280)/280, (y-170)/230)
            score = 1.18*contact[y, x]+.89*strength[i]+.65*bone[y, x]+.38*center+.34*move[y, x]
            rows.append(dict(xy=[int(x), int(y)], score=float(score),
                             shape=float(strength[i]), touch=float(contact[y, x]),
                             white=float(bone[y, x]), motion=float(move[y, x])))
        result[side] = separate(rows, "score", 30, 10)
    return result, white, dark


def axis(im, white, dark):
    """Search for a fixed pink collar, an adjacent grey stud and continuing white strip."""
    import cv2
    mask = pink(im)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    white0, white1 = blur(white, 37), blur(white, 19)
    gray0 = blur(dark, 11)
    gray1 = blur(dark, 25)
    ring = blur(mask, 13)
    gray = gray0-.66*gray1+.65*white0-1.4*ring
    peaks = (gray == cv2.dilate(gray, np.ones((13, 13), np.uint8))) & (gray0 > .2)
    iy, ix = np.nonzero(peaks)
    coords = np.column_stack((ix, iy))
    best = None
    for x, y, w, h, area in stats[1:]:
        r = max(w, h)*.5
        if not (65 <= area <= 1740 and min(w, h) >= 1.05*r and 7 <= r <= 25):
            continue
        a = np.array([x+(w-1)/2, y+(h-1)/2])
        xx, yy = np.rint(a).astype(int)
        if gray0[yy, xx] < .13:
            continue
        radius = np.hypot(*np.ogrid[y-a[1]:y-a[1]+h, x-a[0]:x-a[0]+w])
        patch = mask[y:y+h, x:x+w]
        rim = patch[(radius > .44*r) & (radius < .92*r)].mean()
        if rim < .26:
            continue
        score_a = 1.25*gray0[yy, xx]+1.6*rim+.6*white0[yy, xx]
        radii = np.linalg.norm(coords-a, axis=1)
        for b in coords[(radii > 15) & (radii < 48)]:
            length = np.linalg.norm(b-a)
            if not (15 < length < 48 and 1.26*r < length < 2.75*r):
                continue
            score = score_a+gray[b[1], b[0]]-abs(length/r-1.91)*.65
            for d in (.5, 1.5, 2., 2.5, 3.):
                i, j = np.rint(a+d*(b-a)).astype(int)
                score += .38*white1[j, i] if 0 <= i < SIZE[0] and 0 <= j < SIZE[1] else -.22
            if best is None or score > best[0]:
                best = score, dict(a=a.tolist(), b=b.tolist(), pitch=1, side="base")
    return best[1] if best else None


def handcue(xy, fingers):
    if fingers is None:
        return np.zeros(2)
    distances = np.linalg.norm(np.array(fingers)[:, [5, 10, 15]]-xy, axis=-1)
    close = np.exp(-np.nan_to_num(distances, nan=1e4)**2/(2*22**2))
    return .65*np.sqrt(close[:, 0]*np.maximum(close[:, 1], .68*close[:, 2]))+.35*close.max(1)


def frame_axes(ref):
    if not ref:
        return
    v = np.asarray(ref["b"], float)
    delta = v-ref["a"]
    pitch = np.linalg.norm(delta)
    require(pitch > 0)
    return v, np.array([delta, [-delta[1], delta[0]]])/pitch**2


def pair_points(candidates, white, fingers=None, ref=None):
    surface = blur(white, 21)
    axes = frame_axes(ref)
    def relative(xy):
        return axes[1] @ (np.asarray(xy)-axes[0]) if axes else None
    rank = {}
    for side, rows in candidates.items():
        rank[side] = []
        for r in rows:
            h = handcue(r["xy"], fingers)
            prior = 0.
            if axes:
                along, cross = relative(r["xy"])
                expected = .93 if side == "p" else .71
                dist = min(abs(along-1), abs(along-2))
                prior = max(-3., .94-1.12*dist**2-2.2*(abs(cross)-expected)**2)
            rank[side].append(dict(**r, cue=h.tolist(), prior=prior,
                                   total=float(r["score"]+1.28*h.max()+prior)))
        rank[side].sort(key=lambda r: -r["total"])
    pairs = []
    for a in rank["p"]:
        for b in rank["q"]:
            p, q = map(np.array, (a["xy"], b["xy"]))
            gap = np.linalg.norm(p-q)
            if not 26 <= gap <= 83:
                continue
            crossing = np.rint(p+(q-p)*np.array([.25, .5, .75])[:, None]).astype(int)
            chassis = surface[crossing[:, 1], crossing[:, 0]].mean()
            joint = max(a["cue"][i]+b["cue"][1-i] for i in (0, 1))
            weight = (1.13*a["score"]+.87*b["score"]+.94*joint+1.24*chassis
                      - .95*((gap-49)/29)**2)
            if axes:
                x, y = relative(p)
                u, v = relative(q)
                offset = min(abs((x+u)/2-1), abs((x+u)/2-2))
                weight += .8*(a["prior"]+b["prior"])-min(4.,
                    .74*(x-u)**2+1.8*(abs(y-v)-1.65)**2+1.6*offset**2+1.3*(y+v)**2)
            pairs.append(dict(p=a["xy"], q=b["xy"], score=float(weight), extrapolated=False))
        # Projected hypotheses compete separately, never presented as visual detections.
        if axes:
            p = np.array(a["xy"])
            x, y = relative(p)
            d = .96 if x < 1.46 else 1.91
            if .3 < abs(y) < 1.62 and abs(x-d) < .58:
                dx = axes[0]-ref["a"]
                dy = np.array([-dx[1], dx[0]])
                q = np.rint(axes[0]+dx*(1.65*d-.65*x)-np.sign(y)*.70*dy).astype(int)
                if np.all(q >= 0) and np.all(q < SIZE):
                    hi = handcue(q, fingers)
                    joint = max(a["cue"][i]+hi[1-i] for i in (0, 1))
                    weight = (1.13*a["score"]+.94*joint+.8*a["prior"]+2.12-
                              .95*abs(x-d)-.6*abs(abs(y)-.94))
                    pairs.append(dict(p=a["xy"], q=q.tolist(), score=float(weight), extrapolated=True))
    keep, detected = [], []
    for r in sorted(pairs, key=lambda z: -z["score"]):
        if not r["extrapolated"] and not detected:
            detected.append(r)
        if len(keep) < 2 and all(np.linalg.norm(np.subtract(item["p"], r["p"])) >= 21 for item in keep):
            keep.append(r)
        if len(keep) == 2 and detected:
            break
    return dict(p=rank["p"][0]["xy"] if rank["p"] else None,
                q=rank["q"][0]["xy"] if rank["q"] else None,
                visible=detected[0] if detected else None, candidates=keep)


def predict(images, fingers):
    require(len(images) == 3 and all(x.shape == (315, 560, 3) for x in images))
    motion = windows(images)
    features, white, dark = proposals(images[1], motion)
    ref = axis(images[1], white, dark)
    return dict(axis=ref, rgb=pair_points(features, white, ref=ref),
                hands=pair_points(features, white, fingers, ref))


def location(r, point, ref):
    if not r:
        return None
    xy = np.mean([r["p"], r["q"]], axis=0) if point == "both" else r[point]
    return signed(xy, ref)
