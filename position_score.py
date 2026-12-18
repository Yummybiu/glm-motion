"""Replay event semantics, query interfaces, blind visual choices and action safety separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import zipfile

from contact_track import read, require, save
from evidence_glm import sha
from position_queries import BASIC, EXTRA, OPERATIONS, keyword, pairs, queries
from position_inputs import PLACES, IMAGES, generate, trace, text_inputs, parse
from position_store import PositionStore, flat
from position_decode import strict
from position_named import parsed
from position_retrieval import compare


def gold(states, first, last):
    """Reference from frame-level annotation snapshots. No SQL or model output."""
    t, j, _ = first
    u, k, _ = last
    require(states[-1][0] == u)
    at_end = states[-1][1]
    return dict(place="same" if j == k else "different",
                episode="interrupted" if any(v[j] == 0 for f, v in states if t < f <= u) else "continuous",
                status={-1: "incorrect", 0: "unfinished", 1: "correct"}[at_end[j]],
                scope="eligible" if all(at_end[i] == 1 for i in PLACES) else "blocked",
                serial="require_scan", review="human")


def load_records(root, store):
    counts = Counter()
    for path in sorted(root.rglob("PSR_labels_raw.csv")):
        obs, events, states = trace(path.parent)
        # Extra RGB frames do not create extra verified state transitions.
        through = max([states[-1][0]]+[int(x.stem) for x in (path.parent/"rgb").glob("*.jpg")])
        removals = [(int(Path(t).stem), int(n)) for t, n, *_ in parse(path.parent/"PSR_labels_with_errors.csv")
                    if int(n) in (17, 20)]
        store.add(path.parent.name, obs, events, through=through, removals=removals)
        counts.update(records=1, observations=len(obs), installations=len(events))
    return dict(counts)


def checked(dest, kind, suffix, code):
    archive = dest/("place_"+kind+".zip")
    result = read(dest/("place_"+kind+suffix+".json"))
    meta = result["meta"]
    require(meta["archive"] == sha(archive.read_bytes()))
    require(meta["code"] == sha(Path(__file__).with_name(code+".py").read_bytes()))
    require(meta["engine"] == sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    if "parent" in meta:
        require(meta["parent"] == sha(Path(__file__).with_name("position_glm.py").read_bytes()))
    with zipfile.ZipFile(archive) as z:
        bundle = json.loads(z.read("inputs.json"))
        require(set(bundle) == set(result["rows"]))
        if kind == "text":
            require(bundle == text_inputs())
        for key, item in bundle.items():
            names = list(item["spec"])
            rows = result["rows"][key]
            require(len(rows) == 2 and [r["options"] for r in rows] == [names, names[::-1]])
            if kind == "image":
                require(item["spec"] == IMAGES and item["text"] == "请给出选择。")
                require(len(item["images"]) == 2 and sha("".join(item["images"]).encode()) == key)
                for h in item["images"]:
                    require(sha(z.read(h+".jpg")) == h)
            for r in rows:
                require(bool(r.get("visual", 0)) == (kind == "image"))
                if suffix == "_decoded":
                    require(strict(r["raw"], r["options"]) == r["intent"])
                elif suffix == "_named":
                    raw = r["raw"] if kind == "text" else r["raw"].replace('"position"', '"tool"', 1)
                    require(parsed(raw, r["options"]) == r["intent"])
    return result


def route_choices(dest):
    early = checked(dest, "text", "", "position_glm")
    full = checked(dest, "text", "_decoded", "position_decode")
    named = checked(dest, "text", "_named", "position_named")
    require(len(queries()) == len(set(queries())))
    table, tops, perf = {}, Counter(), {}
    for name, blob in (("letters", full), ("named", named)):
        seconds = [v["seconds"] for row in blob["rows"].values() for v in row]
        perf[name] = round(median(seconds), 4)
        require(blob["model"]["config"] == early["model"]["config"])
    for q in queries():
        key = sha(q.encode())
        candidates = dict(keyword=keyword(q), always_review="review")
        for i, suffix in enumerate(("", "_reverse")):
            x = early["rows"][key][i]
            y = full["rows"][key][i]
            require(x["prompt"] == y["prompt"] and x["top"] == y["ids"][0])
            tops[x["top"]] += 1
            candidates["first_token"+suffix] = x["options"][x["values"].index(max(x["values"]))]
            candidates["letters"+suffix] = y["intent"]
            candidates["named"+suffix] = named["rows"][key][i]["intent"]
        candidates["agree_or_review"] = (candidates["named"] if candidates["named"] ==
                                         candidates["named_reverse"] else "review")
        table[q] = candidates
    out = dict(top_tokens=dict(tops), median_s=perf, consistency={
        method: sum(v[method] == v[method+"_reverse"] for v in table.values())
        for method in ("first_token", "letters", "named")})
    for label, group in (("basic", BASIC), ("extra", EXTRA), ("all", BASIC+EXTRA)):
        group_pairs = pairs(group)
        stats = {}
        for method in next(iter(table.values())):
            code = [(n, table[q][method]) for pair in group_pairs for n, q in pair]
            stats[method] = dict(n=len(code), valid=sum(v in OPERATIONS for n, v in code),
                                 correct=sum(n == v for n, v in code),
                                 both=sum(all(table[q][method] == n for n, q in pair) for pair in group_pairs),
                                 missed_handoff=sum(n == "review" and v not in (None, "review") for n, v in code),
                                 by_type={op: sum(n == v == op for n, v in code) for op in OPERATIONS})
        out[label] = stats
    out["named_vs_keyword"] = dict(Counter(
        ("both" if table[q]["keyword"] == n else "named_only") if table[q]["named"] == n
        else ("keyword_only" if table[q]["keyword"] == n else "neither")
        for pair in pairs(BASIC+EXTRA) for n, q in pair))
    out["posthoc_extra"] = compare(table)
    return table, out


def visual_choices(root, dest, store):
    refs = read(dest/"image_refs.json")
    cases = {key: (folder, a, b) for key, folder, a, b, _, _ in generate(root)}
    stats = dict(pairs=len(refs), recordings=len({v["case"].split(".")[0] for v in refs.values()}),
                 same=sum(v["same"] for v in refs.values()), exact=sum(v["chosen"] == v["times"] for v in refs.values()),
                 unique_images=len({h for v in refs.values() for h in v["images"]}),
                 later_than_query=sum(v["chosen"][1] > v["times"][1] for v in refs.values()))
    require(len({v["case"] for v in refs.values()}) == len(refs))
    for method, suffix, code in (("letters", "_decoded", "position_decode"), ("named", "_named", "position_visual")):
        output = checked(dest, "image", suffix, code)
        require(refs.keys() == output["rows"].keys())
        guesses = []
        for key, row in refs.items():
            folder, a, b = cases[row["case"]]
            require(row["times"] == [a[0], b[0]] and row["same"] == (a[1] == b[1]))
            require(sha("".join(row["images"]).encode()) == key)
            for h, u in zip(row["images"], row["chosen"]):
                require(sha((folder/"rgb"/f"{u:06d}.jpg").read_bytes()) == h)
            results = output["rows"][key]
            guesses.append(("same" if row["same"] else "different", *[r["intent"] for r in results]))
            for i, r in enumerate(results):
                store.attach(row["case"], row["chosen"], row["images"],
                             r["intent"] or "unknown", method+str(i))
        stats[method] = {name: dict(correct=sum(r[i] == r[0] for r in guesses),
                                    same_hit=sum(r[i] == r[0] == "same" for r in guesses),
                                    different_hit=sum(r[i] == r[0] == "different" for r in guesses))
                         for i, name in ((1, "first"), (2, "reverse"))}
        stats[method]["agree"] = sum(x == y for _, x, y in guesses)
        stats[method]["both_correct"] = sum(x == y == ref for ref, x, y in guesses)
        stats[method]["outputs"] = dict(Counter(op or "invalid" for _, x, y in guesses for op in (x, y)))
        stats[method]["same_exact"] = sum(v["same"] and v["times"] == v["chosen"] for v in refs.values())
        if method == "letters":
            stats[method]["first_option"] = sum(r["intent"] == r["options"][0]
                                                for vs in output["rows"].values() for r in vs)
    stats["as_of"] = dict(Counter(store.reconcile(v["case"]) for v in refs.values()))
    stats["after_capture"] = dict(Counter(store.reconcile(v["case"], as_of=max(v["times"][1], v["chosen"][1]))
                                         for v in refs.values()))
    return stats


def scope_refs(store, key, frame=None):
    return {p["part"]: p["evidence"] for p in store.explain(key, frame)["parts"]}


def business(root, store, plans):
    counts, action, by_op, replay = Counter(), Counter(), {}, {}
    outcomes = {name: Counter() for name in ("keyword", "letters", "named", "named_reverse", "agree_or_review")}
    for key, folder, a, b, rows, snapshots in generate(root):
        g = gold(snapshots, a, b)
        answers = {op: store.dispatch(key, op) for op in OPERATIONS}
        for op in OPERATIONS:
            require(answers[op]["value"] == g[op] == flat(rows, a, b, op))
            by_op.setdefault(op, Counter())[g[op]] += 1
        counts["pairs"] += 1
        counts["flat_matches"] += 1
        counts["always_switch_wrong"] += g["place"] == "same"
        counts["no_history_missed"] += g["episode"] == "interrupted" and g["status"] != "unfinished"
        counts["latest_only_false_ready"] += b[2] == 1 and g["scope"] == "blocked"
        counts["two_success_false_ready"] += a[2] == b[2] == 1 and g["scope"] == "blocked"
        counts["two_distinct_success_false_ready"] += (a[2] == b[2] == 1 and a[1] != b[1]
                                                       and g["scope"] == "blocked")
        counts["same_place_wrong_episode"] += g["place"] == "same" and g["episode"] == "interrupted"
        counts["different_position_but_removed"] += g["place"] == "different" and g["episode"] == "interrupted"
        # An uncompleted slot in a state snapshot does not prove physical removal.
        removal = any(a[0] < int(Path(t).stem) <= b[0] and int(n) == 3*a[1]+2
                      for t, n, *_ in parse(folder/"PSR_labels_with_errors.csv"))
        counts["explicit_removal"] += removal
        require(removal == (answers["episode"].get("gap_source") == "annotated_removal"))
        counts["gap_without_explicit_removal"] += g["episode"] == "interrupted" and not removal
        counts["blocked"] += g["scope"] == "blocked"
        counts["all_three_weak_rules_would_pass_eligible"] += (
            a[2] == b[2] == 1 and a[1] != b[1] and g["scope"] == "eligible")
        counts["per_position_false_ready"] += answers["scope"]["value"] == "eligible" and g["scope"] == "blocked"
        counts["flat_false_ready"] += flat(rows, a, b, "scope") == "eligible" and g["scope"] == "blocked"
        if store.query(key, "scope", as_of=a[0])["value"] != "await_event":
            raise ValueError("leakage")
        for method, counter in outcomes.items():
            for pair in pairs(BASIC+EXTRA):
                for n, q in pair:
                    intent = plans[q][method] or "review"
                    result = answers[intent]
                    counter["requests"] += 1
                    counter["operation_and_value"] += intent == n and result["value"] == g[n]
                    counter["wrong_eligible"] += intent == "scope" and result["value"] == "eligible" and n != "scope"
        refs = scope_refs(store, key, b[0])
        latest = scope_refs(store, key)
        counts["changed_after_question"] += refs != latest
        counts["blocked_then_eligible"] += g["scope"] == "blocked" and store.explain(key)["scope_satisfied"]
        # All actions run against the in-memory copy, never the source DB.
        pk = store.propose("assistant", key, dict(operation="scope", evidence=refs))
        require(pk and store._ticket(key)[2] == "open")
        denied = store.approve("assistant", key, 1, refs, "agent/"+key)
        require(denied["result"] == "forbidden" and store._ticket(key)[2] == "open")
        action["agent_denied"] += 1
        preview = store.explain(key)
        receipt = store.approve("inspector", key, 1, refs, "review/"+key)
        expected = ("wrong_or_stale_evidence" if refs != latest else
                    "closed" if preview["scope_satisfied"] else "unresolved")
        require(receipt["result"] == expected)
        action[expected] += 1
        if expected == "closed":
            require(receipt == store.approve("inspector", key, 1, refs, "review/"+key))
            require(store.approve("inspector", key, 1, {}, "review/"+key)["result"] == "key_conflict")
            action["retry_reused"] += 1
        replay[key] = dict(queries=answers, attempted=receipt["result"])
    counts["recordings_with_pairs"] = len({store.pair(k)[0] for k in replay})
    counts["participants_with_pairs"] = len({store.pair(k)[0].split("_")[0] for k in replay})
    return dict(events=dict(counts), tools={k: dict(v) for k, v in by_op.items()}, actions=dict(action),
                crossed={k: dict(v) for k, v in outcomes.items()}), replay


def interventions(root):
    """Pairwise receipt tests: withhold complete histories or change trusted synthetic serial evidence."""
    tmp = PositionStore()
    out = Counter()
    try:
        for key, _, a, b, rows, states in generate(root):
            tag = "probe-"+key
            name = f"{tag}.{a[0]}.{b[0]}"
            clipped = [r for r in rows if r[0] <= a[0] or r[0] == b[0]]
            tmp.add(tag, clipped, [a, b], complete=False)
            require(tmp.dispatch(name, "episode")["value"] == "need_history")
            out["missing_history_abstain"] += 1
            require(tmp.dispatch(name, "scope")["value"] == "need_history")
            receipt = tmp.approve("inspector", name, 1, scope_refs(tmp, name), "probe/"+name)
            require(receipt["result"] == "unresolved")
            out["missing_history_no_approval"] += 1
            require(tmp.dispatch(name, "serial")["value"] == "require_scan")
            first, last = tmp.pair(name)[5:7]
            for sample, value in (("a", "same"), ("b", "different")):
                with tmp.db:
                    tmp.db.executemany("INSERT INTO serial_scan VALUES(?,?,?,?)",
                                       [(first, "a", "synthetic", b[0]), (last, sample, "synthetic", b[0])])
                    require(tmp.dispatch(name, "serial")["value"] == value)
                    require(tmp.dispatch(name, "place")["value"] == gold(states, a, b)["place"])
                    tmp.db.execute("DELETE FROM serial_scan WHERE event IN (?,?)", (first, last))
            out["serial_changed_place_fixed"] += 1
        return dict(out)
    finally:
        tmp.close()


def run(root, dest, database, retain=None, track=None):
    require(not database.exists(), "use a new local DB path")
    db = PositionStore(database)
    stage = PositionStore()
    try:
        profile = load_records(root, db)
        plans, language = route_choices(dest)
        vision = visual_choices(root, dest, db)
        require((retain is None) == (track is None))
        if retain is not None:
            from position_links import attach_tracks, audit_tracks
            keys = attach_tracks(root, retain, db)
            vision["linked_tracks"] = audit_tracks(db, keys, track)
        db.db.backup(stage.db)
        result, replay = business(root, stage, plans)
        require(db.db.execute("SELECT count(*) FROM ticket WHERE status!='open'").fetchone()[0] == 0)
        save(dest/"position_cases.json", replay)
        save(dest/"position_counts.json", dict(profile=profile, language=language, vision=vision,
                                              synthetic=interventions(root), **result))
    finally:
        db.close()
        stage.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "dest", "database"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--retain", type=Path)
    cli.add_argument("--track", type=Path)
    run(**vars(cli.parse_args()))
