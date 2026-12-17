"""Annotation-only audit of KIT Bimanual Actions. Python 3.10+, no model fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

ARCHIVES = {
    "bimacs_rgbd_data_ground_truth.zip":
        "0624c16ffe733ad57cea43620545801bba91881ec1e6a10b4118aee37c6ce0e0",
    "bimacs_ttm_rgbd_data_ground_truth.zip":
        "179c99da7b416e2c0780b07fb8620d707dbd3c351dccd2177bc78418a25fd62c",
}
BASIC_ACTIONS = ("idle", "approach", "retreat", "lift", "place", "hold", "pour", "cut",
                 "hammer", "saw", "stir", "screw", "drink", "wipe")
# KIT temporal-task-models, precgraph.py, load_kit_bimacs_dataset.
NAMES = ("lift board", "place board", "lift cereals", "place cereals",
         "lift milk", "place milk", "pour milk", "cut banana", "pour banana",
         "pour cereals", "hold board", "hold bowl", "lift knife", "place knife",
         "hold banana")
LIFT = {0, 2, 4, 12}
BASIC = (3, 4, 3, 4, 3, 4, 6, 7, 6, 6, 5, 5, 3, 4, 5)
ANCHORS = {"milk": (6, 4), "cereals": (9, 2), "knife": (7, 12)}


class Event(NamedTuple):
    start: int
    end: int
    hand: str
    code: int

    @property
    def name(self):
        return NAMES[self.code].split()[1]


def events(record):
    if set(record) != {"left_hand", "right_hand"}:
        raise ValueError("Expected both hands")
    out = []
    for hand, arr in record.items():
        if len(arr) % 2 != 1 or arr[0] != 0:
            raise ValueError("Invalid segmentation")
        for start, code, end in zip(arr[0:-1:2], arr[1::2], arr[2::2], strict=True):
            if not start < end:
                raise ValueError("Non-positive duration")
            if code is not None:
                if type(code) is not int or code not in range(15):
                    raise ValueError("Unknown action")
                out.append(Event(start, end, hand[0], code))
    return sorted(out)


def load(root, diagnostics=None):
    files = []
    for name, expected in ARCHIVES.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Check archive source and SHA-256 for {name}")
        with zipfile.ZipFile(path) as z:
            raw = {p: json.loads(z.read(p)) for p in z.namelist() if p.endswith(".json")}
        if len(raw) != (60 if "ttm" in name else 540):
            raise ValueError("Unexpected archive size")
        files.append(raw)
    original, extended = files
    output = {}
    changed = 0
    for key, r in sorted(extended.items()):
        m = re.fullmatch(r"bimacs_rgbd_data_ground_truth/subject_([1-6])/task_5_k_cereals/take_([0-9])\.json", key)
        if not m:
            raise ValueError(key)
        subject, take = map(int, m.groups())
        changed += int(any(r[h][::2] != original[key][h][::2] for h in r))
        output[subject, take] = (events(r), events(original[key]))
    if len(output) != 60:
        raise ValueError("Not 60 unique recordings")
    if diagnostics is not None:
        diagnostics["different_boundary_vectors"] = changed
        diagnostics["other_tasks"] = screen_other_tasks(original, set(extended))
    return output


def screen_other_tasks(original, covered):
    """Look for the same timing pattern outside muesli. No item identity in these files."""
    counts = defaultdict(Counter)
    for key, raw in original.items():
        if key in covered:
            continue
        task = key.split("/")[2]
        rows = events(raw)
        counts[task]["recordings"] += 1
        lifts = [x for x in rows if x.code == 3]
        prior_pair = False
        actions = set()
        for grab in lifts:
            left = [x for x in lifts if x.hand == "l" and x.end <= grab.start]
            right = [x for x in lifts if x.hand == "r" and x.end <= grab.start]
            if not left or not right or any(x.start < grab.start < x.end for x in lifts):
                continue
            a, b = sorted((left[-1], right[-1]))
            if a.end > b.start:
                continue
            prior_pair = True
            for x in rows:
                if x.hand != grab.hand or x.start < grab.end:
                    continue
                if x.code in (3, 4):
                    break
                if x.code >= 6:
                    actions.add(BASIC_ACTIONS[x.code])
        counts[task]["prior_pair"] += int(prior_pair)
        counts[task]["subsequent_action"] += int(bool(actions))
        for name in sorted(actions):
            counts[task][name] += 1
    return {task: dict(c) for task, c in sorted(counts.items())}


def shared(ev, target):
    """Overlapping same-item lift on the other hand. Touching endpoints do not overlap."""
    return any(x.hand != target.hand and x.code == target.code
               and max(x.start, target.start) < min(x.end, target.end) for x in ev)


def candidate(ev, basic, anchor="milk"):
    """Return the reason for exclusion or the two hand-specific preceding lifts."""
    act, lift = ANCHORS[anchor]
    acts = [e for e in ev if e.code == act]
    if len(acts) != 1:
        return {"reason": "ambiguous_action"}
    ref = acts[0]
    pickups = [e for e in ev if e.code == lift and e.hand == ref.hand and e.end <= ref.start]
    if len(pickups) != 1:
        return {"reason": "no_unique_same_hand_anchor"}
    grab = pickups[0]
    if any(e.code == lift + 1 and e.hand == ref.hand and grab.end <= e.start < ref.start for e in ev):
        return {"reason": "released_before_action"}
    before = [e for e in ev if e.code in LIFT and e.end <= grab.start]
    if any(e.code in LIFT and e.start < grab.start < e.end for e in ev):
        return {"reason": "crosses_anchor"}
    by_hand = [[e for e in before if (e.hand == grab.hand) == same] for same in (True, False)]
    same, other = by_hand
    if not same or not other:
        return {"reason": "missing_other" if same else "missing_same" if other else "missing_both"}
    a, b = max(same, key=lambda x: x.end), max(other, key=lambda x: x.end)
    if a.code == b.code:
        return {"reason": "same_object_" + a.name}
    early, late = sorted((a, b))
    exact = all(e._replace(code=BASIC[e.code]) in basic for e in (a, b, grab, ref))
    return dict(reason="pair", same=a, other=b, early=early, late=late,
                grab=grab, act=ref, separate=early.end <= late.start, exact=exact,
                shared_target=shared(ev, a) or shared(ev, b),
                shared_anchor=any(e.code == lift and e.hand != grab.hand and e.start < ref.start for e in ev),
                same_anchor_item=lift in (a.code, b.code))


def tally(rows):
    """One prediction chooses the same-hand slot. The other question is its complement."""
    if not rows:
        return {"n": 0}
    wins = Counter()
    by_person = defaultdict(Counter)
    def vote(pool):
        return 2 * sum(r["same"] == r["late"] for _, r in pool) > len(pool)

    for person, r in rows:
        a, b = r["early"], r["late"]
        others = [(s, x) for s, x in rows if s != person]
        same_types = [(s, x) for s, x in others if (x["early"].code, x["late"].code) == (a.code, b.code)]
        decisions = dict(earlier=False, later=True,
                         longer=b.end - b.start > a.end - a.start,
                         shorter=b.end - b.start < a.end - a.start,
                         assume_right=b.hand == "r",
                         assume_left=b.hand == "l",
                         posthoc_first_if_knife=a.name != "knife",
                         order_majority_other_subjects=vote(others),
                         item_order_majority_other_subjects=vote(same_types or others))
        for code in sorted(LIFT):
            key = NAMES[code].split()[1]
            decisions["prefer_" + key] = b.code == code
            decisions["avoid_" + key] = a.code == code
        for key, choice in decisions.items():
            win = int((b if choice else a) == r["same"])
            wins[key] += win
            by_person[person][key] += win
    grouped = defaultdict(Counter)
    for _, r in rows:
        grouped[(r["early"].name, r["late"].name)][r["same"] == r["early"]] += 1
    return dict(n=len(rows), people=len(by_person), hits=dict(wins),
                matched_opposite_pairs=sum(min(c[0], c[1]) for c in grouped.values()),
                subject_majority_ceiling=sum(max(c["earlier"], c["later"]) for c in by_person.values()),
                per_subject={str(s): dict(n=sum(p == s for p, _ in rows), hits=dict(c))
                             for s, c in sorted(by_person.items())},
                same_object=dict(Counter(r["same"].name for _, r in rows)),
                other_object=dict(Counter(r["other"].name for _, r in rows)),
                cells=dict(Counter(f"{r['early'].name}>{r['late'].name} | "
                                   + ("first" if r['same'] == r['early'] else "second") for _, r in rows)),
                anchor_side=dict(Counter(r["grab"].hand for _, r in rows)))


def pour_pair(ev, basic):
    """Exploratory question. Did the same hand pour milk and cereals?"""
    pairs = []
    for action, lift in (ANCHORS["milk"], ANCHORS["cereals"]):
        acts = [e for e in ev if e.code == action]
        if len(acts) != 1:
            return "action"
        ref = acts[0]
        grabs = [e for e in ev if e.code == lift and e.end <= ref.start]
        if len(grabs) != 1 or grabs[0].hand != ref.hand:
            return "grab"
        g = grabs[0]
        if any(e.code == lift + 1 and e.hand == g.hand and g.end <= e.start < ref.start for e in ev):
            return "released"
        if any(x._replace(code=BASIC[x.code]) not in basic for x in (g, ref)):
            return "mismatch"
        pairs.append((g, ref))
    (g1, p1), (g2, p2) = sorted(pairs)
    if p1.end > g2.start:
        return "overlap"
    return (p1.name, p1.hand == p2.hand, p1.hand, p2.hand, p1, p2)


def pour_audit(records):
    """Study order and person priors. Always keep both sides of an actor in the same split."""
    skipped = Counter()
    rows = []
    for (person, take), v in records.items():
        r = pour_pair(*v)
        if isinstance(r, str):
            skipped[r] += 1
        else:
            rows.append((person, take, *r))
    def stats(pool):
        wins = Counter()
        cells = Counter()
        by_person = defaultdict(Counter)
        for person, take, item, same, hand, other, a, b in pool:
            rest = [x for x in pool if x[0] != person]
            order = [x for x in rest if x[2] == item]
            first = [x for x in rest if x[4] == hand]
            def majority(seq):
                return 2 * sum(x[3] for x in seq) >= len(seq)
            decisions = dict(always_same=True, always_different=False,
                             first_right=hand == "r", second_right=other == "r",
                             first_longer=a.end - a.start > b.end - b.start,
                             majority=majority(rest), order_vote=majority(order or rest),
                             first_hand_vote=majority(first or rest))
            for name, answer in decisions.items():
                wins[name] += int(answer == same)
            cells[item + ("_same" if same else "_different")] += 1
            by_person[person, item][same] += 1
        return dict(n=len(pool), people=len({x[0] for x in pool}), hits=dict(wins), cells=dict(cells),
                    actor_order_ceiling=sum(max(c[0], c[1]) for c in by_person.values()))

    def match(keys):
        groups = defaultdict(lambda: [[], []])
        for x in rows:
            groups[tuple(x[i] for i in keys)][x[3]].append(x)
        selected = []
        for neg, pos in groups.values():
            for a, b in zip(sorted(neg), sorted(pos)):
                selected.extend((a, b))
        result = stats(selected)
        result["pairs"] = len(selected) // 2
        return result

    # A complete 2x2 within a person and a fixed item order. No recording is reused.
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        strata[row[0], row[2]][row[4] + row[5]].append(row)
    crossed = []
    for cells in strata.values():
        for quartet in zip(*(sorted(cells[k]) for k in ("ll", "lr", "rl", "rr"))):
            crossed.extend(quartet)
    quads = stats(crossed)
    quads["quartets"] = len(crossed) // 4

    return dict(skipped=dict(skipped), full=stats(rows), matched_actor_order=match([0, 2]),
                matched_actor_order_first_hand=match([0, 2, 4]),
                matched_actor_order_second_hand=match([0, 2, 5]), full_cross=quads)


def analyse(records):
    audit = {}
    orders = Counter()
    changes = 0
    for ext, basic in records.values():
        orders[tuple(e.code for e in ext if e.code in (6, 7, 8, 9))] += 1
        # Item names never enter the original segmentation. Compare the basic verb only.
        changes += int(any(e._replace(code=BASIC[e.code]) not in basic for e in ext))
    audit["action_orders"] = {" ".join(map(str, k)): v for k, v in orders.items()}
    audit["any_nonnull_event_unmatched"] = changes
    audit["cereals_before_milk"] = sum(n for k, n in orders.items() if 6 in k and 9 in k and k.index(9) < k.index(6))
    for name in ANCHORS:
        all_rows = [(s, candidate(*v, name)) for (s, _), v in records.items()]
        wide = [(s, r) for s, r in all_rows if r["reason"] == "pair"]
        separate = [(s, r) for s, r in wide if r["separate"]]
        exact = [(s, r) for s, r in separate if r["exact"]]
        no_transfer = [(s, r) for s, r in exact if not r["shared_anchor"]]
        single = [(s, r) for s, r in no_transfer if not r["shared_target"]]
        actor_groups = defaultdict(Counter)
        for s, r in exact:
            if (r["early"].name, r["late"].name) == ("board", "cereals"):
                actor_groups[s][r["same"] == r["early"]] += 1
        audit[name] = dict(counts=dict(Counter(r["reason"] for _, r in all_rows)),
                           wide=tally(wide), separate=tally(separate), exact=tally(exact),
                           no_shared_anchor=tally(no_transfer), single=tally(single),
                           shared_targets=sum(r["shared_target"] for _, r in exact),
                           board_then_cereals_subject_flips=sum(bool(x[0] and x[1]) for x in actor_groups.values()))
    audit["exploratory_pours"] = pour_audit(records)
    for attribute in ("exact", "single"):
        union = set()
        for k, v in records.items():
            for anchor in ANCHORS:
                r = candidate(*v, anchor)
                if r["reason"] != "pair" or not r["separate"] or not r["exact"]:
                    continue
                if attribute == "single" and (r["shared_anchor"] or r["shared_target"]):
                    continue
                union.add(k)
        audit["distinct_" + attribute] = len(union)
    return audit


def report_for(root):
    info = {}
    records = load(root, info)
    return {**info, **analyse(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with the two official annotation ZIPs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = report_for(args.data)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print("Cereals before milk", report["cereals_before_milk"], "/ 60")
    for key in ANCHORS:
        print(key, report[key]["counts"])
        for group in ("wide", "separate", "exact", "no_shared_anchor", "single"):
            x = report[key][group]
            print(group, x["n"], "people", x.get("people", 0), "earlier", x.get("hits", {}).get("earlier", 0))
    print("Exploratory pours", report["exploratory_pours"])
