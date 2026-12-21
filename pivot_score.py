"""Scorer only. Never give action IDs, timestamps, future hands, visibility or truth to a selector."""
import argparse
from pathlib import Path
from itertools import product
import numpy as np
from PIL import Image

from contact_track import read, require, save
from pivot_cache import inside, picks
from pivot_tasks import ORDER, mid_order
from rail_inputs import signed, point_ok
from retain_roles import sha

FRONT = (True, False, True, False)


def match(q, a, b, nearest=False):
    if None in (q, a, b):
        return None
    if nearest:
        d = abs(q-a)-abs(q-b)
        return None if abs(d) < 1.e-8 else int(d > 0)
    if 0 in (q, a, b) or (a > 0) == (b > 0):
        return None
    return int((q > 0) != (a > 0))


def grade(values, nearest=False):
    """Canonical order only for scoring. Each match sees a single independent query."""
    q, r, a, b = values
    decisions = [match(x, a, b, nearest) for x in [q, r]]
    require(all(match(x, b, a, nearest) == (None if d is None else 1-d)
                for x, d in zip((q, r), decisions)))
    ok = sum(x == i for i, x in enumerate(decisions))
    missing = decisions.count(None)
    out = dict(hit=ok, wrong=2-ok-missing, abstain=missing, joint=int(ok == 2),
               reverse=int(decisions == [1, 0]), all_present=int(None not in values))
    if not nearest:
        correct = [x not in (0, None) and (x > 0) == y for x, y in zip(values, FRONT)]
        out.update(absolute=sum(correct), four=int(all(correct)),
                   front=correct[0]+correct[2], rear=correct[1]+correct[3])
    return out


def totals(rows):
    return {name: sum(r[name] for r in rows) for name in rows[0]} if rows else {}


def noisy(data, seed=20261221, n=1000):
    """Independent +/- 3 pixel perturbations, no new samples or confidence intervals."""
    rng = np.random.default_rng(seed)
    z = np.zeros((n, len(data), 4))
    for j, ms in enumerate(data):
        for i, m in enumerate(ms):
            a = m["axis"]
            if a is None or m["point"] is None:
                continue
            points = np.array([m["point"], a["a"], a["b"]])
            p, u, v = (points+rng.uniform(-3, 3, (n, 3, 2))).transpose(1, 0, 2)
            d = ((p-v)*(v-u)).sum(1)/((v-u)**2).sum(1)
            z[:, j, i] = np.sign(np.round((1.5-d*a["pitch"])*(1 if a["side"] == "base" else -1), 4))
    ok = (z[:, :, 0]*z[:, :, 2] == 1) & (z[:, :, 1]*z[:, :, 3] == 1) & (z[:, :, 0]*z[:, :, 1] == -1)
    return dict(n=n, seed=seed, mean=float(ok.sum(1).mean()),
                joint_hist=np.bincount(ok.sum(1), minlength=len(data)+1).tolist()), ok.sum(0).tolist()


def bundle(root, labels, color=True, guard=False):
    pool = read(root/"plan.json")["pool"]
    prior = read(root/"existing.json")
    require(set(prior) == set(pool))
    bank = read(root/"selected.json")
    rgb = read(root/"rgb_only.json") if (root/"rgb_only.json").exists() else None
    marks = read(root/"marks.json")
    require(bank["plan"] == sha(root/"plan.json"))
    data = {}
    seen = set()
    if color:
        from rail_color import choose
    for k, z in pool.items():
        if not z["complete"]:
            continue
        e, ro, kept = z["events"], bank["rows"][k], bank["picks"][k]
        seg = {}
        for s in ORDER:
            frames = {int(t): r for t, r in ro[s].items()}
            require(sorted(frames) == e[s]["views"] and kept[s] == picks(frames, e[s]["mid"]))
            if guard:
                kept[s] = picks(frames, e[s]["mid"], guard=True)
            if rgb is not None:
                require(rgb[k][s] in frames)
                kept[s]["rgb"] = rgb[k][s]
            seg[s] = {}
            for t, row in frames.items():
                f = labels/k/"rgb"/f"{t:06d}.jpg"
                h = row["sha"]
                require(sha(f) == h and h not in seen)
                seen.add(h)
                m = marks[h]
                a, p = m["axis"], m["point"]
                require(m["vis"] in (0, 1, 2) and (m["vis"] == 0) == (p is None))
                require(p is None or point_ok(p))
                if a is not None:
                    require(point_ok(a["a"]) and point_ok(a["b"]) and a["pitch"] > 0)
                vals = dict(point=signed(p, a), center=signed(m.get("center"), a),
                            contact=signed(np.asarray(row["xy"])/.8, a),
                            auto=row["geometry"]["distance"])
                if guard and not inside(row["xy"]):
                    vals["contact"] = None
                if color:
                    with Image.open(f) as im:
                        c = choose(im.convert("RGB").resize((560, 315), Image.Resampling.LANCZOS), a)
                    vals["color"] = signed(c, a)
                seg[s][t] = dict(sha=h, mark=m, values=vals)
        data[k] = dict(events=e, person=z["person"], fresh=not prior[k], person_new=not z["old_person"],
                       gap=max(e[s]["gap"] for s in ORDER), saved=sum(e[s]["mid"] in prior[k] for s in ORDER),
                       order=mid_order(z, ro), seg=seg, picks=kept)
    require(set(marks) == seen)
    return data


def group(records, keys):
    return {method: {policy: totals([r[k] for k in keys]) for policy, r in entries.items()}
            for method, entries in records.items()}


def report(data):
    by = {}
    policies = list(next(iter(data.values()))["picks"]["17"])
    audit, detail, mid = {}, {}, []
    views, meetings = 0, 0
    for k, z in data.items():
        e, seg, kept = z["events"], z["seg"], z["picks"]
        views += sum(len(r) for r in seg.values())
        detail[k] = dict(policies={})
        for policy in policies:
            frames = [seg[s][kept[s][policy]] for s in ORDER]
            marks = [f["mark"] for f in frames]
            if policy == "middle":
                mid.append(marks)
            info = detail[k]["policies"][policy] = {}
            for name, source, nearest in (("point", "point", False), ("nearest", "point", True),
                                          ("auto", "auto", True), ("color", "color", False),
                                          ("contact", "contact", False),
                                          ("center", "center", False)):
                if source not in frames[0]["values"] or (name == "center" and policy != "middle"):
                    continue
                vals = [f["values"][source] for f in frames]
                counts = grade(vals, nearest)
                if name == "point":
                    counts.update(visible=sum(m["vis"] == 2 for m in marks),
                                  partial=sum(m["vis"] == 1 for m in marks),
                                  points=sum(m["point"] is not None for m in marks),
                                  usable=sum(x is not None for x in vals))
                info[name] = dict(values=vals, **counts)
                by.setdefault(name, {}).setdefault(policy, {})[k] = counts
        for name in ("earliest", "same", "reverse"):
            a, b = sorted(ORDER[2:], key=lambda s: e[s]["mid"])
            pred = [a, a] if name == "earliest" else [a, b][::1 if (
                (e["17"]["mid"] < e["20"]["mid"]) == (name == "same")) else -1]
            y = sum(x == t for x, t in zip(pred, ORDER[2:]))
            by.setdefault("order", {}).setdefault(name, {})[k] = dict(hit=y, joint=int(y == 2))
        meetings += int(e["15"]["mid"] < e["18"]["mid"])
    for method, entries in by.items():
        if "quality" not in entries:
            continue
        base = entries["quality"]
        audit[method] = {}
        for policy, r in entries.items():
            delta = {k: r[k]["joint"]-base[k]["joint"] for k in data}
            pa = [sum(v for k, v in delta.items() if data[k]["person"] != who)
                  for who in sorted({z["person"] for z in data.values()})]
            audit[method][policy] = dict(gained=sum(v > 0 for v in delta.values()),
                                        lost=sum(v < 0 for v in delta.values()), leave_person=[min(pa), max(pa)])
    noise, freq = noisy(mid)
    for k, n in zip(data, freq):
        detail[k]["joint_jitter"] = n
    groups = dict(all=list(data), fresh=[k for k, z in data.items() if z["fresh"]],
                  partial=[k for k, z in data.items() if not z["fresh"]],
                  within15=[k for k, z in data.items() if z["gap"] <= 15],
                  unseen_mid=[k for k, z in data.items() if not z["saved"]],
                  new_person=[k for k, z in data.items() if z["person_new"]],
                  supplied=[k for k, r in by["point"]["middle"].items() if r["all_present"]])
    agg = {s: dict(n=len(keys), people=len({data[k]["person"] for k in keys}), scores=group(by, keys))
           for s, keys in groups.items()}
    # Retrospective possibility, never a usable selector.
    ceiling = {}
    for source in ("point", "auto", "color"):
        if source not in by:
            continue
        rows = []
        for z in data.values():
            options = [[f["values"][source] for f in z["seg"][s].values()] for s in ORDER]
            counts = [grade(vals, source == "auto") for vals in product(*options)]
            rows.append({name: max(r[name] for r in counts) for name in ("joint", "hit")})
        ceiling[source] = totals(rows)
    return dict(groups=agg, paired=audit, noise=noise, hindsight=ceiling,
                seen_mid=sum(z["saved"] for z in data.values()), views=views,
                front_installed_first=meetings), detail


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    args = cli.parse_args()
    agg, rows = report(bundle(args.root, args.labels))
    save(args.root/"score.json", agg)
    save(args.root/"review.json", rows)
