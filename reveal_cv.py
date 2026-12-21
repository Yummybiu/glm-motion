"""Single-frame evidence reader and causal RGB or wrist-based routing features."""
import argparse
from pathlib import Path
from io import BytesIO
import numpy as np

from contact_track import read, require, save, pink
from contact_anchor import skin, fraction
from couple_cv import axis, frame_axes, blur, SIZE
from couple_inputs import hands_by_frame
from evidence_glm import sha
from retain_forecast import forecasts, proximity, risk, HORIZONS
from reveal_plan import FIRST, SLOTS, raw

SENSORS = ("hold", "velocity", "anchored")


def digest(path):
    return sha(path.read_bytes())


def relative(ref, xy):
    origin, basis = frame_axes(ref)
    return basis @ (np.asarray(xy)-origin)


def project(ref, uv):
    origin, basis = frame_axes(ref)
    return origin + np.linalg.solve(basis, uv)


def inside(xy):
    return bool(np.all(np.asarray(xy) >= 0) and np.all(np.asarray(xy) < SIZE))


def rgb_first(images, q):
    # No extra registration input. Estimate local occlusion at each end of the triplet.
    cover = [fraction(skin(im), q, 0, 26) for im in (images[0], images[2])]
    return dict(cover=cover, first=FIRST[int(cover[1] < cover[0])])


def inspect_frame(im, ref, pair):
    """Register using the fixed collar and stud. Never move the original nut."""
    import cv2
    high, low = im.max(-1), im.min(-1)
    dark = (high < 145) & (high-low < 37) & (high > 16)
    white = (low > 138) & (high-low < 53)
    observed = axis(im, white, dark)
    flesh = skin(im)
    target = pair["q"]
    uv = None
    if ref and observed:
        u, v = relative(ref, pair["p"])
        scale = np.linalg.norm(np.subtract(observed["b"], observed["a"])) / np.linalg.norm(
            np.subtract(ref["b"], ref["a"]))
        if .5 <= scale <= 2 and .15 < abs(v) < 1.9 and .16 < u < 2.84:
            uv = np.array([np.clip(u, .65, 2.35), -.71*np.sign(v)])
            aim = project(observed, uv)
            if inside(aim):
                target = aim.tolist()
            else:
                uv = None
    out = dict(axis=observed, aim=target, registered=uv is not None,
               cover=fraction(flesh, target, 0, 20), hit=None)
    if uv is None:
        return out
    # Compact dark peaks on a light beam, away from the nut side and skin.
    small, wide = blur(dark, 11), blur(dark, 31)
    peaks = (small == cv2.dilate(small, np.ones((11, 11), np.uint8))) & (small >= .24)
    yy, xx = np.nonzero(peaks & dark & ~flesh & ~pink(im))
    near = np.hypot(xx-target[0], yy-target[1]) < 50
    if not near.any():
        return out
    contact, support = blur(flesh, 17), blur(white, 39)
    for x, y in zip(xx[near], yy[near]):
        point = [int(x), int(y)]
        a, b = relative(observed, point)
        if not (.45 < a < 2.55 and abs(a-u) < .95 and b*v < 0 and .30 < abs(b) < 1.37):
            continue
        if contact[y,x] > .34 or support[y,x] < .09 or wide[y,x] > .62:
            continue
        back = project(ref, [a,b])
        if not inside(back):
            continue
        score = float(small[y,x] - .75*wide[y,x] + .65*support[y,x] -
                      contact[y,x] - .40*(a-u)**2 - .72*(b-uv[1])**2)
        if score >= .34 and (not out["hit"] or score > out["hit"]["score"]):
            out["hit"] = dict(point=point, q=back.tolist(), score=score)
    return out


def follow(first, observed, policy):
    """Stay only when no accepted candidate yet and same-side occlusion seems low."""
    from reveal_plan import routes
    require(policy in ("cv",) + SENSORS)
    blocked = observed["cover"] >= .40
    if policy != "cv":
        alarm = observed["risks"][policy]
        if alarm is not None:
            blocked = alarm >= .50
    return routes(first)[int(bool(observed["hit"]) or blocked)]


def wrist_features(past, xy, external):
    """History ends at the returned image. The tips share their wrist's translation."""
    require(past.shape == (12,2,26,2))
    paths = forecasts(past[:,:,1], external)
    risks = {}
    for name, traj in paths.items():
        if name in SENSORS:
            distances = proximity(past[-1], np.array(xy)*.8, traj)
            risks[name] = None if all(d is None for d in distances) else risk(distances)
    return risks, {name: traj for name, traj in paths.items() if name in SENSORS}


def errors(paths, truth):
    # Score only. Never passed to follow().
    result = {}
    for name, pred in paths.items():
        result[name] = [[float(np.linalg.norm(p[j]-truth[j,i])) if p is not None
                         and np.isfinite(truth[j,i]).all() else None for j in range(3)]
                        for i,p in enumerate(pred)]
    return result


def validate_external(external, plan_hash, targets, hashes):
    require(external["inputs"] == plan_hash and external["hands"] == hashes)
    require(set(external["rows"]) == set(targets))
    for k, wanted in targets.items():
        require(set(external["rows"][k]) == {str(t) for t in wanted})


def packet(labels, k, t, check):
    code, image = raw(labels,k,t)
    require(code == check)
    buf = BytesIO()
    image.save(buf,"PNG")
    return np.asarray(image), sha(buf.getvalue())


def run(root, labels, forecast=None):
    import cv2
    cv2.setNumThreads(1)
    jobs = read(root/"plan.json")["jobs"]
    hashes = read(root/"hashes.json")
    require(set(hashes) == set(jobs))
    targets = {}
    for j in jobs.values():
        targets.setdefault(j["k"], set()).update(j["when"][m] for m in FIRST)
    files = {k:labels/k/"hands.csv" for k in targets}
    hands = {k:digest(p) for k,p in files.items()}
    external = read(forecast) if forecast else None
    plan_hash = digest(root/"plan.json")
    if external is not None:
        validate_external(external, plan_hash, targets, hands)
    meta = dict(plan=plan_hash, hashes=digest(root/"hashes.json"), hands=hands,
                forecast=digest(forecast) if forecast else None, reader=digest(Path(__file__)),
                cv2=cv2.__version__, numpy=np.__version__)
    rows, metrics = {}, {}
    for k, times in sorted(targets.items()):
        required = {i for t in times for i in range(t-11,t+1)}
        required.update(t+d for t in times for d in HORIZONS)
        sensor = hands_by_frame(files[k],required)
        for a in sensor.values():
            a[((a<0)|(a>=SIZE)).any(-1)] = np.nan
            a *= .8
        for h,j in jobs.items():
            if j["k"] != k:
                continue
            require(set(hashes[h]) == set(SLOTS) and len(j["base"]) == len(j["frames"]) == 3)
            ims, base = zip(*(packet(labels,k,t,d) for t,d in zip(j["base"],j["frames"])))
            row = dict(**rgb_first(ims,j["pair"]["q"]), base=list(base), slots={})
            rows[h], metrics[h] = row, {}
            for m in SLOTS:
                t = j["when"][m]
                im, png = packet(labels,k,t,hashes[h][m])
                obs = inspect_frame(im,j["axis"],j["pair"])
                row["slots"][m] = dict(obs,png=png)
                if m in FIRST:
                    history = np.stack([sensor[u] for u in range(t-11,t+1)])
                    pred = external["rows"][k][str(t)] if external is not None else None
                    alarms, paths = wrist_features(history,obs["aim"],pred)
                    row["slots"][m]["risks"] = alarms
                    truth = np.stack([sensor[t+d][:,1] for d in HORIZONS])
                    metrics[h][m] = errors(paths,truth)
        print(len(rows), "/", len(jobs), flush=True)
    save(root/"observations.json",dict(meta=meta, rows=rows, errors=metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("labels",type=Path)
    p.add_argument("--forecast",type=Path)
    run(**vars(p.parse_args()))
