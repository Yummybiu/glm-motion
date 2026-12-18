"""Wrist-only causal evidence retention. No labels or query-frame predictions in the selector."""
import argparse
from pathlib import Path
import numpy as np
from contact_anchor import skin, fraction
from contact_track import frame, index, pink, read, require, save
from retain_roles import load_hands, TIPS, sha
from retain_tracks import DECISIONS, versions

CUTS = DECISIONS+(20,)
HORIZONS = (1, 2, 4)
FORECAST = ("hold", "velocity", "original", "anchored")
POLICIES = ("first", "fixed8", "last", "quality")+FORECAST


def history(hands, t):
    require(11 <= t < len(hands))
    return hands[t-11:t+1, :, 1, :].copy()


def forecasts(hist, external):
    """external returns absolute predictions at offsets [0,1,2,4], shape (4,2,2)."""
    require(hist.shape == (12, 2, 2))
    now, prev = hist[-1], hist[-2]
    live = np.isfinite(now).all(-1)
    extrap = now+np.asarray(HORIZONS)[:, None, None]*np.where(np.isfinite(prev), now-prev, 0.)
    out = {"hold": np.repeat(now[None], 3, axis=0), "velocity": extrap}
    if external is not None:
        pred = np.asarray(external, float)
        require(pred.shape == (4, 2, 2) and np.isfinite(pred).all())
        out.update(original=pred[1:], anchored=now+(pred[1:]-pred[0]))
    return {name: [p[:, i].tolist() if ok else None for i, ok in enumerate(live)]
            for name, p in out.items()}


def proximity(current, xy, future=None):
    """Per-hand closest valid fingertip in pixels, or None for missing measurements."""
    result = []
    for i, hand in enumerate(current):
        tips = hand[list(TIPS)]
        tips = tips[np.isfinite(tips).all(-1)]
        if (not len(tips) or not np.isfinite(hand[1]).all()
                or (future is not None and future[i] is None)):
            result.append(None)
            continue
        if future is not None:
            tips = tips+(np.asarray(future[i][-1])-hand[1])
        result.append(float(np.linalg.norm(tips-xy, axis=1).min()))
    return result


def risk(distances):
    return max((float(np.exp(-d**2/(2*24**2))) for d in distances if d is not None), default=0.)


def measure(im, xy, sensor, predictions):
    quality = fraction(pink(im), xy, 0, 13)-fraction(skin(im), xy, 3, 17)
    distances = {m: proximity(sensor, xy, v) for m, v in predictions.items()}
    return dict(xy=xy, quality=quality, distances=distances,
                risks={m: risk(v) for m, v in distances.items()})


def pick(views):
    require(tuple(sorted(map(int, views))) == DECISIONS)
    modes = list(views["0"]["risks"])
    result = dict(first=0, fixed8=8, last=16)
    for name in ["quality"]+modes:
        def score(d):
            x = views[str(d)]
            return x["quality"]+.5*(0 if name == "quality" else x["risks"][name]), d
        # A streaming max keeps precisely one frame. Later frames win ties.
        result[name] = max(DECISIONS, key=score)
    return result


def packets(root, roles):
    cache = {}
    for key, role in sorted(roles.items()):
        k = key.split("_")[0]
        if k not in cache:
            path = root/(k+"_main_0_1")/"hands.csv"
            cache[k] = load_hands(path), sha(path)
        hands, digest = cache[k]
        require(role["hand_file"] == digest)
        for d in CUTS:
            yield key, d, history(hands, role["t"]+d)


def run(bank, root, dest, external=None):
    records = index(bank)
    roles = read(dest/"roles.json")
    raw = read(external) if external else None
    if raw is not None:
        require(raw["inputs"] == sha(dest/"roles.json"))
    result = {}
    for key, d, hist in packets(root, roles):
        k, step = key.split("_")
        row = roles[key]
        t = row["t"]+d
        if d == 0:
            batch = read(dest/"retain_raw"/(key+".json"))
            extra = read(dest/"alert_raw"/(key+".json"))
            meta, late = batch["meta"], extra["meta"]
            require(meta["starts"] == row["starts"] == late["starts"])
            require(meta["code"] == versions() and late["code"] == versions()+[
                sha(Path(__file__).with_name("retain_alerts.py"))])
            require(meta["model"] == late["model"] and late["sha"] == meta["sha"][:21])
            require(t == records[k]["spans"][step]["end"]-4)
            require(set(batch["result"]) == set(extra["result"]) ==
                    {n for n, xy in row["starts"].items() if xy is not None})
            samples = load_hands(root/(k+"_main_0_1")/"hands.csv")
            result[key] = dict(pred={}, lanes={name: {} for name in batch["result"]})
        im, digest = frame(root, k, t, records[k])
        require(meta["sha"][d] == digest and meta["frames"][d] == t)
        model = None if raw is None else raw["rows"][key][str(d)]
        pred = forecasts(hist, model)
        result[key]["pred"][str(d)] = pred
        for name, values in result[key]["lanes"].items():
            xy = extra["result"][name] if d == 20 else batch["result"][name]["xy"][str(d)]
            values[str(d)] = measure(im, xy, samples[t], pred)
    for row in result.values():
        row["picks"] = {name: pick({str(d): lane[str(d)] for d in DECISIONS})
                        for name, lane in row["lanes"].items()}
    save(dest/"decisions.json", dict(rows=result, external=raw["model"] if raw else None,
                                    version=sha(Path(__file__)), inputs=sha(dest/"roles.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("bank", "root", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--external", type=Path)
    run(**vars(cli.parse_args()))
