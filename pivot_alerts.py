"""Audit forecasts against wrist, fingertip and visibility measurements AFTER cache selection."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from contact_track import require, read, save
from pivot_tasks import ORDER
from retain_forecast import forecasts, history, proximity
from retain_roles import load_hands, sha


def near(ds):
    return any(d is not None and d <= 24 for d in ds)


def paired(now, later, predicted):
    """Same tracked hands only. A missing tip cannot be a true negative."""
    both = [i for i, (x, y) in enumerate(zip(now, later)) if x is not None and y is not None]
    if not both or near([now[i] for i in both]):
        return None
    return near([later[i] for i in both]), {m: near([ds[i] for i in both]) for m, ds in predicted.items()}


def test(root, labels, external=None):
    bank, pool = read(root/"selected.json"), read(root/"plan.json")["pool"]
    marks, log = read(root/"marks.json"), read(root/"visibility.json")
    ext = read(external) if external else None
    require(bank["plan"] == sha(root/"plan.json"))
    if ext is not None:
        require(ext["inputs"] == bank["plan"] and ext["model"] == bank["model"] and ext["delta"] <= 1.e-4)
    else:
        require(bank["model"] is None)
    used, counts, info = set(), Counter(), []
    policies = list(next(iter(bank["picks"].values()))["17"])
    if (root/"rgb_only.json").exists():
        policies.append("rgb")
        for k, table in read(root/"rgb_only.json").items():
            for s, t in table.items():
                require(str(t) in bank["rows"][k][s])
                bank["picks"][k][s]["rgb"] = t
    methods = [p for p in policies if p in ("original", "anchored", "hold", "velocity")]
    measures = {p: Counter() for p in methods}
    cache = {p: Counter() for p in policies}
    errors = {p: [] for p in methods}
    for k, z in pool.items():
        if not z["complete"]:
            continue
        file = labels/k/"hands.csv"
        require(sha(file) == bank["hands"][k])
        if ext is not None:
            require(sha(file) == ext["hands"][k])
        hs = load_hands(file)
        for s in ORDER:
            e = z["events"][s]
            frames = bank["rows"][k][s]
            chosen = bank["picks"][k][s]

            def clear(t):
                return marks[frames[str(t)]["sha"]]["vis"] == 2

            for p, t in chosen.items():
                base = chosen["quality"]
                cache[p].update(changed=int(t != base), earlier=int(t < base), later=int(t > base),
                                clearer=int(clear(t) and not clear(base)), lost_clear=int(clear(base) and not clear(t)))
            counts["actions"] += 1
            for t in e["views"]:
                u = t+4
                if u > e["y"]:
                    continue
                counts["pairs"] += 1
                row = frames[str(t)]
                now = hs[t]
                later = hs[u]
                pred = forecasts(history(hs, t), ext["rows"][k][str(t)] if ext is not None else None)
                ds = {m: proximity(now, row["xy"], pred[m]) for m in methods}
                require(ds == row["distances"])
                for i in range(2):
                    if np.isfinite(now[i, 1]).all() and np.isfinite(later[i, 1]).all():
                        counts["wrists"] += 1
                        for m in methods:
                            errors[m].append(float(np.linalg.norm(np.asarray(pred[m][i][-1])-later[i, 1])))
                obs = proximity(now, row["xy"])
                truth = proximity(later, row["xy"])
                item = paired(obs, truth, ds)
                if item is not None:
                    flag, result = item
                    counts["outside"] += 1
                    counts["enter"] += int(flag)
                    for m, on in result.items():
                        measures[m]["enter_hit"] += int(on and flag)
                        measures[m]["enter_false"] += int(on and not flag)
                if not clear(t):
                    continue
                counts["clear"] += 1
                h = row["sha"]
                after = sha(labels/k/"rgb"/f"{u:06d}.jpg")
                if str(u) in frames:
                    require(frames[str(u)]["sha"] == after)
                if h in log:
                    require(log[h]["after"] == after)
                    cause = log[h]["reason"]
                    require(cause in ("stable", "hand", "uncertain", "motion"))
                    used.add(h)
                else:
                    require(str(u) in frames and clear(u))
                    cause = "stable"
                if str(u) in frames:
                    require((cause == "stable") == clear(u))
                counts[cause] += 1
                counts["already_near"] += int(near(obs))
                if cause == "hand":
                    counts["hand_near"] += int(near(obs))
                    counts["hand_missing"] += int(all(v is None for v in obs))
                    info.append(dict(k=k, s=s, t=t, u=u, chosen=chosen, obs=obs, forecasts=ds))
                    for p, tf in chosen.items():
                        cache[p]["before"] += int(tf <= t and clear(tf))
                        cache[p]["exact"] += int(tf == t)
                for m in methods:
                    measures[m]["alarm_"+cause] += int(near(ds[m]))
    require(used == set(log))
    for m, err in errors.items():
        measures[m]["median_px"] = round(float(np.median(err)), 3) if err else None
    return dict(counts=counts, predictions=measures, retention=cache), info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    cli.add_argument("--external", type=Path)
    args = cli.parse_args()
    agg, detail = test(**vars(args))
    save(args.root/"alarms.json", agg)
    save(args.root/"hand_cases.json", detail)
