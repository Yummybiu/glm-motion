"""Audit paired procedural annotations. Optional RGB and hand probes, no model training.

Use local, legitimately obtained annotations. Prints aggregate statistics only.
All temporal probes use annotation boundaries and are diagnostics, not online scores.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def read_zip(archive, filename):
    hits = [k for k in archive.namelist() if k == filename or k.endswith("/" + filename)]
    ensure(len(hits) == 1, "Expected one copy of " + filename)
    return archive.read(hits[0]).decode("utf-8-sig")


def rows(text):
    return [r for r in csv.reader(io.StringIO(text)) if r]


@dataclass(frozen=True)
class Event:
    clip: str
    key: tuple
    bad: bool
    start: float
    end: float
    index: int

    @property
    def length(self):
        return self.end - self.start


def first_pair(events):
    """One nonoverlapping bad/good pair per recording, earliest completion first."""
    options = []
    grouped = defaultdict(list)
    for event in events:
        grouped[(event.clip, event.key)].append(event)
    for group in grouped.values():
        for bad in (x for x in group if x.bad):
            for good in (x for x in group if not x.bad):
                if min(bad.end, good.end) > max(bad.start, good.start):
                    continue
                rank = (max(bad.end, good.end), bad.start, good.start, bad.index, good.index)
                options.append((rank, bad, good))
    if options:
        return min(options, key=lambda option: option[0])[1:]


def probes(pairs):
    # Predictions concern the GOOD member of a pair. Ties are counted separately.
    def counts(feature):
        margins = [feature(g) - feature(b) for b, g in pairs]
        return {"higher": sum(m > 1e-7 for m in margins),
                "tie": sum(abs(m) <= 1e-7 for m in margins),
                "lower": sum(m < -1e-7 for m in margins)}
    return {"pairs": len(pairs), "good_start": counts(lambda e: e.start),
            "good_duration": counts(lambda e: e.length)}


def assembly(path):
    status, reasons = Counter(), Counter()
    pairs, subjects, toys = [], set(), set()
    chain_clips, chain_people = set(), set()
    wrong_pos = future_bad = future_good = 0
    with zipfile.ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".csv"))
        for name in names:
            actor, toy = Path(name).name.split("_")[3].split("-", 1)
            data = rows(archive.read(name).decode("utf-8-sig"))
            ensure(all(len(r) in (6, 7) for r in data), "Unexpected assembly row")
            data = [(int(r[0]), int(r[1]), *r[2:6], (r + [""])[6]) for r in data]
            status.update(r[5] for r in data)
            wrong_pos += sum(r[2] == "attach" and r[5:] == ("mistake", "wrong position")
                             for r in data)
            if any(r[1] <= r[0] for r in data):
                reasons["nonpositive"] += 1
                continue
            if any(x[1] > y[0] for x, y in zip(data, data[1:])):
                reasons["overlap"] += 1
                continue
            if any(r[2] not in {"attach", "detach", "position"} for r in data):
                reasons["verb"] += 1
                continue
            events = [Event(name, r[3:5], r[5] == "mistake", r[0], r[1], i)
                      for i, r in enumerate(data) if r[2] == "attach" and
                      (r[5] == "correct" or r[5:] == ("mistake", "wrong position"))]

            def followed_by_repair(event):
                i = event.index + 1
                return (i < len(data) and data[i][2] == "detach" and
                        data[i][3:5] == event.key and data[i][5] == "correction")

            for event in events:
                j = event.index + 2
                if (event.bad and followed_by_repair(event) and j < len(data)
                        and data[j][2] == "attach" and data[j][3:5] == event.key
                        and data[j][5] == "correct"):
                    chain_clips.add(name)
                    chain_people.add(actor)
            pair = first_pair(events)
            if pair:
                pairs.append(pair)
                subjects.add(actor)
                toys.add(toy)
                future_bad += followed_by_repair(pair[0])
                future_good += followed_by_repair(pair[1])
    return {"recordings": len(names), "labels": status, "excluded": reasons,
            "wrong_position_attach": wrong_pos, "actors_paired": len(subjects),
            "toys_paired": len(toys), **probes(pairs),
            "next_detach_correction_AFTER_bad_good": [future_bad, future_good],
            "adjacent_chains_recordings": len(chain_clips), "chain_actors": len(chain_people)}


def greedy_pairs(events):
    """No reuse of either recording across steps or sides. Not maximum matching."""
    groups = defaultdict(list)
    for e in events:
        groups[e.key].append(e)
    choices = []
    for group in groups.values():
        for b in (x for x in group if x.bad):
            for g in (x for x in group if not x.bad):
                if b.clip != g.clip:
                    choices.append((b, g))
    used, result = set(), []
    for b, g in sorted(choices, key=lambda p: (p[0].clip, p[1].clip, p[0].index, p[1].index)):
        if not used.intersection((b.clip, g.clip)):
            used.update([b.clip, g.clip])
            result.append((b, g))
    return result


def captain(path):
    with zipfile.ZipFile(path) as archive:
        ann = json.loads(read_zip(archive, "error_annotations.json"))
        full = json.loads(read_zip(archive, "complete_step_annotations.json"))
        info = list(csv.DictReader(io.StringIO(read_zip(archive, "metadata/video_information.csv"))))
        splits = json.loads(read_zip(archive, "person_data_split_combined.json"))
    meta = {r["recording_id"]: r for r in info}
    ids = [r["recording_id"] for r in ann]
    ensure(len(meta) == len(info) == len(set(ids)) == len(ids)
           and set(ids) == set(meta) == set(full), "CaptainCook4D ID mismatch")
    ensure(Counter(k for ls in splits.values() for k in ls) == Counter(ids), "Split mismatch")
    conflicts = {k for k in ids if int(meta[k]["person_id"]) != full[k]["person_id"]}
    env_diff = {k for k in ids if int(meta[k]["environment_id"]) != full[k]["environment"]}
    count = Counter()
    pool = []
    for recording in ann:
        k = recording["recording_id"]
        seq = recording["step_annotations"]
        ref = full[k]["steps"]
        ensure(len(seq) == len(ref) and recording["activity_id"] == full[k]["activity_id"],
               "Mismatched step count or activity")
        ensure(recording["is_error"] == any(r.get("errors") for r in seq), "Clip flag mismatch")
        freq = Counter(r["step_id"] for r in seq)
        count["duplicate_step_recordings"] += any(n > 1 for n in freq.values())
        for i, (r, s) in enumerate(zip(seq, ref)):
            ensure(all(r[x] == s[x] for x in ("step_id", "description", "start_time", "end_time"))
                   and bool(r.get("errors")) == s["has_errors"], "Mismatched step data")
            tags = [e["tag"] for e in r.get("errors", [])]
            a, b = r["start_time"], r["end_time"]
            valid = 0 <= a < b and math.isfinite(b)
            count["steps"] += 1
            count["steps_with_errors"] += bool(tags)
            count["technique_tags"] += tags.count("Technique Error")
            count["only_technique"] += tags == ["Technique Error"]
            count["invalid_times"] += not valid
            if (not valid or k in conflicts or freq[r["step_id"]] != 1 or
                    (tags and tags != ["Technique Error"])):
                continue
            key = (recording["activity_id"], r["step_id"], r["description"], full[k]["person_id"])
            pool.append((Event(k, key, bool(tags), a, b, i), recording["is_error"]))
    stats = {}
    for both in (False, True):
        for env in (False, True):
            events = []
            for e, error_clip in pool:
                if (both and not error_clip) or (env and e.clip in env_diff):
                    continue
                key = e.key + ((full[e.clip]["environment"],) if env else ())
                events.append(Event(e.clip, key, e.bad, e.start, e.end, e.index))
            pairs = greedy_pairs(events)
            tag = "same_actor" + ("_env" if env else "") + ("_both_error_clips" if both else "")
            stats[tag] = {**probes(pairs), "actors": len({b.key[3] for b, _ in pairs}),
                          "activities": len({b.key[0] for b, _ in pairs})}
    return {"recordings": len(ids), "actor_conflicts": len(conflicts),
            "environment_conflicts": len(env_diff), **count, **stats}


RIGHT = "Correct Action"
WRONG = {"Wrong Action, corrected by instructor verbally",
         "Wrong Action, corrected by student", "Wrong Action, not corrected"}


def holo_pair(record):
    events, labels = [], Counter()
    first_correction = math.inf
    for i, r in enumerate(record["events"]):
        attr = r["attributes"]
        if r["label"] == "Conversation":
            purpose = attr.get("Conversation Purpose") or ""
            if purpose.startswith("instructor-") and purpose.endswith("_correct the wrong action"):
                first_correction = min(first_correction, r["start"])
        if r["label"] != "Fine grained action":
            continue
        label = attr.get("Action Correctness")
        labels[label] += 1
        if label not in WRONG and label != RIGHT:
            continue
        if not (0 <= r["start"] < r["end"] and math.isfinite(r["end"])):
            continue
        key = (record["taskType"], attr["Verb"], attr["Noun"])
        if not all(key):
            continue
        events.append(Event(record["video_name"], key, label in WRONG,
                            r["start"], r["end"], i))
    return first_pair(events), labels, first_correction


def balance_order(pairs):
    by_key = defaultdict(lambda: ([], []))
    for b, g in pairs:
        by_key[b.key][int(g.start > b.start)].append((b, g))
    result = []
    for groups in by_key.values():
        n = min(map(len, groups))
        for group in groups:
            result.extend(sorted(group, key=lambda p: hashlib.sha256(p[0].clip.encode()).digest())[:n])
    return result


def instruction_context(record, pair):
    """Time-only screen. A second instruction event may repeat the same goal."""
    high, follow = [], []
    for i, e in enumerate(record["events"]):
        if e["label"] != "Conversation":
            continue
        purpose = e["attributes"].get("Conversation Purpose") or ""
        if purpose == "instructor-start-conversation_describing high-level instruction":
            high.append((e["end"], i))
        if purpose.startswith("instructor-") and purpose.endswith("_follow-up instruction"):
            follow.append((e["start"], e["end"]))
    latest = [max((h for h in high if h[0] <= action.start), default=None)
              for action in pair]
    kind = ("missing" if None in latest else
            "same_event" if latest[0] == latest[1] else "different_event")
    start, end = min(r.start for r in pair), max(r.end for r in pair)
    hint = any(s < end and t > start for s, t in follow)
    return kind, hint


def holo(path, split_path):
    records = json.loads(path.read_bytes())
    by_name = {r["video_name"]: r for r in records}
    ensure(len(by_name) == len(records), "Repeated HoloAssist session")
    with zipfile.ZipFile(split_path) as archive:
        splits = {s: read_zip(archive, s + "-v1_2.txt").splitlines()
                  for s in ("train", "val", "test")}
    names = sum(splits.values(), [])
    ensure(len(set(names)) == len(names), "Overlapping or duplicate splits")
    result = {"source": len(records), "outside_splits": len(by_name.keys() - set(names)),
              "test_overlap_excluded": len(set(splits["test"]) & by_name.keys())}
    for split in ("train", "val"):
        labels, mistake_types = Counter(), Counter()
        pairs, early = [], []
        no_corrections = 0
        for name in splits[split]:
            if name not in by_name:
                continue
            record = by_name[name]
            pair, counts, cutoff = holo_pair(record)
            labels.update(counts)
            if not pair:
                continue
            pairs.append(pair)
            mistake_types[record["events"][pair[0].index]["attributes"]["Action Correctness"]] += 1
            if max(e.end for e in pair) < cutoff:
                early.append(pair)
                no_corrections += int(math.isinf(cutoff))
        matched = balance_order(early)
        contexts = [instruction_context(by_name[b.clip], (b, g)) for b, g in matched]
        result[split] = {
            "intersection": len(set(splits[split]) & by_name.keys()), "labels": labels,
            **probes(pairs), "bad_member_type": mistake_types,
            "order_balanced": len(balance_order(pairs)), "before_first_correction": probes(early),
            "no_correction_tag_in_session": no_corrections,
            "early_order_balanced": probes(matched),
            "early_balanced_keys": len({b.key for b, _ in matched}),
            "early_balanced_tasks": len({b.key[0] for b, _ in matched}),
            "high_level_context": Counter(kind for kind, _ in contexts),
            "without_intervening_followup": Counter(kind for kind, hint in contexts if not hint),
            "early_task_types": len({b.key[0] for b, g in early})}
    return result


def state_flags(raw):
    """Use per-component runs, not just neighboring CSV lines."""
    ensure(raw and all(len(row) == 12 for row in raw), "Expected filename and 11 state values")
    time = [int(Path(row[0]).stem) for row in raw]
    ensure(time == sorted(time), "Nonchronological state table")
    flags = set()
    for column in zip(*(r[1:] for r in raw)):
        ensure(set(column) <= {"-1", "0", "1"}, "Unknown state")
        runs = [v for i, v in enumerate(column) if i == 0 or column[i-1] != v]
        if "-1" not in runs:
            continue
        flags.add("has_incorrect")
        if "1" in runs[runs.index("-1")+1:]:
            flags.add("incorrect_then_correct")
        if "1" in runs and "-1" in runs[runs.index("1")+1:]:
            flags.add("correct_then_incorrect")
        if any(runs[i:i+3] == ["-1", "0", "1"] for i in range(len(runs)-2)):
            flags.add("incorrect_unfinished_correct")
        if runs[-1] == "-1":
            flags.add("ends_with_incorrect")
    if {"incorrect_then_correct", "ends_with_incorrect"}.issubset(flags):
        flags.add("has_repair_and_ends_with_error")
    return flags


def action_cycles(actions):
    """Offline heuristic from gold action names. Neither order nor names imply success."""
    levels = {("tighten", "loosen"): "fastener", ("plug", "pull"): "other",
              ("fit", "pull"): "other"}
    by_name = defaultdict(list)
    for _, _, name, a, b in actions:
        by_name[name].append((int(Path(a).stem), int(Path(b).stem)))
    out = set()
    for (do, undo), label in levels.items():
        for name in list(by_name):
            if not name.startswith(do + "_"):
                continue
            inverse = undo + name[len(do):]
            for t0, t1 in by_name.get(inverse, ()):
                if (any(b < t0 for a, b in by_name[name])
                        and any(a > t1 for a, b in by_name[name])):
                    out.add(label)
    return out


def fastener_span(actions):
    """First completed cycle. Ends are inclusive. Overlaps are excluded."""
    ordered = [(name, int(Path(a).stem), int(Path(b).stem)) for _, _, name, a, b in actions]
    spans = []
    for name, start, end in ordered:
        if name.startswith("loosen_"):
            key = "tighten_" + name[len("loosen_"):]
            pre = [b for n, _, b in ordered if n == key and b < start]
            post = [b for n, a, b in ordered if n == key and a > end]
            if pre and post:
                spans.append((min(post), start, end, max(pre)))
    if not spans:
        return None
    right, start, end, left = min(spans)
    checks = sum(n == "check_instruction" and left < a < right for n, a, b in ordered)
    return left, right, end - start + 1, checks


def hand_summary(data, left, right):
    previous, distances = {}, []
    travel, samples, edges = 0.0, 0, 0
    for r in data:
        t = int(Path(r[0]).stem)
        if not left <= t <= right:
            continue
        ensure(len(r) == 105, "Expected 26 joint pairs per hand")
        xy = list(map(float, r[1:]))
        centers = []
        for side in (0, 1):
            coords = xy[52*side:52*(side+1)]
            points = [(x, y) for x, y in zip(coords[::2], coords[1::2])
                      if (x or y) and math.isfinite(x) and math.isfinite(y)]
            if len(points) < 13:
                continue
            center = tuple(map(median, zip(*points)))
            centers.append(center)
            samples += 1
            if side in previous and previous[side][0] + 1 == t:
                travel += math.dist(previous[side][1], center)
                edges += 1
            previous[side] = (t, center)
        if len(centers) == 2:
            distances.append(math.dist(*centers))
    ensure(distances and edges, "Insufficient hand observations")
    return {"hand_path": travel, "hand_distance": median(distances),
            "hand_coverage": samples / (2 * (right - left + 1)), "hand_step": travel / edges}


def visual_probes(folder, actions):
    from PIL import Image, ImageChops, ImageStat

    left, right, duration, checks = fastener_span(actions)
    values = {"interval": right - left, "loosen_duration": duration, "check_count": checks}
    data = rows((folder / "hands.csv").read_text(encoding="utf-8-sig"))
    values.update(hand_summary(data, left, right))
    pictures = []
    for frame in (left, right):
        with Image.open(folder / "rgb" / f"{frame:06d}.jpg") as im:
            pictures.append(im.convert("L").resize((160, 90), Image.Resampling.BILINEAR))
    diff = ImageChops.difference(*pictures)
    values["gray_difference"] = ImageStat.Stat(diff).mean[0]
    return values


def rank_summary(scored):
    yes, no = [[v for label, v in scored if label == target] for target in (True, False)]
    ensure(yes and no, "AUC needs both labels")
    result = {"positive": len(yes), "negative": len(no)}
    for key in yes[0]:
        margins = [a[key] - b[key] for a in yes for b in no]
        wins = sum(m > 0 for m in margins)
        ties = sum(m == 0 for m in margins)
        result[key] = {"wins": wins, "ties": ties, "auc": (wins + 0.5 * ties) / len(margins)}
    return result


def first_repair_frame(raw):
    """Earliest completion on any previously incorrect component in the recording."""
    wrong = set()
    for row in raw:
        for j, value in enumerate(row[1:]):
            if value == "-1":
                wrong.add(j)
            if value == "1" and j in wrong:
                return int(Path(row[0]).stem)


def indust(path, state_root, visual=False):
    sessions, totals, tasks = {}, {}, Counter()
    actions = defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        for split in ("train", "val", "test"):
            data = rows(read_zip(archive, split + ".csv"))
            vids = {r[0] for r in data}
            ensure(not vids.intersection(sessions), "Overlapping action splits")
            sessions.update(dict.fromkeys(vids, split))
            tasks.update(r[2] for r in data)
            for row in data:
                actions[row[0]].append(row)
            totals[split] = {"recordings": len(vids), "actions": len(data)}
    result = {"action_splits": totals, "recordings": len(sessions), "actions": sum(tasks.values()),
              "action_names": len(tasks)}
    if state_root:
        found = set()
        scored = []
        timing = Counter()
        flags = defaultdict(Counter)
        confusion = defaultdict(lambda: {k: dict.fromkeys(("tp", "tn", "fp", "fn"), 0)
                                         for k in ("tighten", "broader")})
        for file in sorted(state_root.rglob("PSR_labels_raw.csv")):
            name = file.parent.name
            ensure(name in sessions and name not in found, "Unknown or duplicate state file")
            found.add(name)
            split = sessions[name]
            raw = rows(file.read_text(encoding="utf-8-sig"))
            outcomes = state_flags(raw)
            cycles = action_cycles(actions[name])
            task = name.split("_")[1]
            truth = "incorrect_then_correct" in outcomes
            if truth and "fastener" in cycles:
                second_end = fastener_span(actions[name])[1]
                first_fix = first_repair_frame(raw)
                relation = ("later" if first_fix > second_end else
                            "same" if first_fix == second_end else "earlier")
                timing[relation] += 1
            if visual and "fastener" in cycles:
                scored.append((truth, visual_probes(file.parent, actions[name])))
            for rule, pred in (("tighten", "fastener" in cycles), ("broader", bool(cycles))):
                cell = ("t" if pred == truth else "f") + ("p" if pred else "n")
                confusion[task][rule][cell] += 1
            for tag in ("all", split):
                flags[tag].update(outcomes)
                flags[tag]["read"] += 1
        ensure(found, "No PSR_labels_raw.csv found")
        result["states"] = dict(flags)
        result["offline_gold_action_probes"] = dict(confusion)
        result["first_repair_relative_to_second_tighten_end"] = dict(timing)
        result["missing_state_files"] = len(sessions) - len(found)
        if visual:
            ensure(len(found) == len(sessions), "Visual probe requires all state files")
            result["within_fastener_candidates"] = rank_summary(scored)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("assembly", "captain", "holo", "splits", "indust", "states"):
        cli.add_argument("--" + flag, type=Path)
    cli.add_argument("--visual", action="store_true", help="Requires hands, RGB files and Pillow")
    args = cli.parse_args()
    if not any((args.assembly, args.captain, args.holo, args.indust)):
        cli.error("Select one or more annotation archives.")
    if bool(args.holo) != bool(args.splits) or (args.states and not args.indust):
        cli.error("Use --holo with --splits, and --states with --indust.")
    if args.visual and not args.states:
        cli.error("Use --visual with --states and --indust.")
    result = {}
    if args.assembly:
        result["assembly"] = assembly(args.assembly)
    if args.captain:
        result["captain"] = captain(args.captain)
    if args.holo:
        result["holo"] = holo(args.holo, args.splits)
    if args.indust:
        result["indust"] = indust(args.indust, args.states, args.visual)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
