"""Aggregate strict parsing, diagnostic call extraction, paired order changes and receipt controls."""
from pathlib import Path
import re
import argparse
from collections import Counter
from contact_track import read, require, save
from evidence_glm import sha
import pivot_glm
import pivot_json
import pivot_named
from pivot_tasks import tasks, route, LANG, keyword, rule, SCOPES
from pivot_shaft import adjusted
from position_retrieval import closest


def second(root):
    m = read(root/"mid_marks.json")
    pairs = read(root/"all_ends.json")
    for h, r in m.items():
        r["point"] = adjusted(r, pairs.get(h), "both")
    prompts, key = tasks(read(root/"plan.json")["pool"], read(root/"selected.json"), m)
    old = read(root/"anonymous.json")
    sub = root/"second"
    jobs = {h: q for h, q in prompts.items() if h not in old}
    for name, data in (("anonymous.json", prompts), ("local_key.json", key),
                       ("mid_marks.json", m), ("extra_jobs.json", jobs)):
        if (sub/name).exists():
            require(read(sub/name) == data)
        else:
            save(sub/name, data)
    save(root/"spec.json", list(pivot_named.TOOLS.items()))


def suffix(raw):
    """Only a single trailing XML call. No extracting letters from prose."""
    if raw.count("<tool_call>") != 1 or raw.count("</tool_call>") != 1:
        return None
    return pivot_glm.parse(raw[raw.index("<tool_call>"):])


def name_only(raw):
    """Diagnostic only. Never dispatch arguments or incomplete calls."""
    if raw.count("<tool_call>") != 1:
        return None
    m = re.search(r"<tool_call>\s*([a-z_]+)(?=\s|<)", raw)
    return m[1] if m and m[1] in pivot_named.TOOLS else None


def verify(out, jobs, runner):
    require(out["meta"]["code"] == sha(Path(runner.__file__).read_bytes()))
    require(out["meta"]["tasks"] == sha(jobs.read_bytes()))
    require(set(out["rows"]) == set(read(jobs)))
    return out["rows"]


def choice(row, mode):
    if mode == "suffix":
        return suffix(row["raw"])
    if mode == "greedy":
        require(row["greedy"] == pivot_glm.parse(row["raw"]))
    else:
        require(row["constrained"] == "ABC"[row["scores"].index(max(row["scores"]))])
    return row[mode]


def links(key, rows):
    out = {}
    for kind in ("coordinates", "computed"):
        out[kind] = {}
        for mode in ("greedy", "suffix", "constrained"):
            report = []
            correct = []
            for flip in (False, True):
                items = [r for r in key if r["kind"] == kind and r["flip"] == flip]
                acc, opts = {}, Counter()
                for r in items:
                    c = choice(rows[r["job"]], mode)
                    opts[c or "invalid"] += 1
                    acc[r["k"], r["s"]] = c == r["target"]
                require(len(acc) == len(items))
                correct.append(acc)
                n = sum(acc.values())
                report.append(dict(hit=n, wrong=opts["A"]+opts["B"]-n, choices=opts,
                                   joint=sum(acc[k, "17"] and acc[k, "20"] for k, s in acc if s == "17")))
            out[kind][mode] = dict(order=report,
                                   both=sum(a and correct[1][ix] for ix, a in correct[0].items()))
    return out


def compare(y, pred):
    return dict(hit=sum(x == t for x, t in zip(pred, y)),
                by_type=[sum(x == t == s for x, t in zip(pred, y)) for s in SCOPES],
                invalid=pred.count(None),
                false_query=sum(t == "clarify" and x in SCOPES[:2] for t, x in zip(y, pred)))


def intents(key, rows, named, encoded):
    examples = [(s, q) for s, qs in LANG.items() for q in qs]
    lookup = {(r["scope"], r["i"], r["flip"]): rows[r["job"]] for r in key if r["kind"] == "intent"}
    names = dict(zip(pivot_named.TOOLS, SCOPES))
    out = {}
    for label, g in (("base", LANG), ("extra", pivot_named.EXTRA)):
        samples = [(s, i, q) for s, qs in g.items() for i, q in enumerate(qs)]
        y = [s for s, i, q in samples]
        report = out[label] = {}
        for f in (keyword, rule):
            report[f.__name__] = compare(y, [f(q) for s, i, q in samples])
        if label == "extra":
            require(not {q for s, q in examples}.intersection(q for s, i, q in samples))
            report["nearest"] = compare(y, [closest(q, examples) for s, i, q in samples])
        methods = ["named", "only_name", "json"]
        if label == "base":
            methods += ["greedy", "suffix", "constrained"]
        for method in methods:
            by_order = []
            for flip in (0, 1):
                pred = []
                for s, i, q in samples:
                    h = sha(pivot_named.task(q).encode())
                    if method in ("named", "only_name", "json"):
                        x = (encoded if method == "json" else named)[h][flip]
                        f = (pivot_named.parse if method == "named" else name_only if method == "only_name"
                             else lambda raw: pivot_json.parse(raw, names))
                        if method != "only_name":
                            require(x["name"] == f(x["raw"]))
                        pred.append(names.get(f(x["raw"])))
                    else:
                        c = choice(lookup[s, i, bool(flip)], method)
                        pred.append(None if c is None else SCOPES[2 if c == "C" else ("AB".index(c) ^ flip)])
                by_order.append(pred)
            agree = [a if a == b and a is not None else "clarify" for a, b in zip(*by_order)]
            report[method] = dict(order=[compare(y, p) for p in by_order],
                                  both=sum(a == b == t for a, b, t in zip(*by_order, y)),
                                  agree_or_refer=compare(y, agree))
    return out


def receipts(pool):
    c = Counter()
    for z in pool.values():
        e = z["events"]
        for s, good, bad in (("17", "15", "16"), ("20", "18", "19")):
            a, b = [route(e, s, scope) for scope in SCOPES[:2]]
            require(route(e, s, "clarify") is None)
            c["positions"] += 1
            c["same"] += int(a == b)
            c["different"] += int(a != b)
            c["attempt_window"] += int(a is not None)
            c["accepted_window"] += int(b is not None)
            c["no_receipt"] += int(good not in e and bad not in e)
            c["incorrect"] += int(bad in e)
            c["unlinked_incorrect"] += int(bad in e and "mid" not in e[bad])
            c["repaired"] += int(bad in e and good in e and e[bad]["t"] < e[good]["t"])
    return c


def contrast(pool, encoded):
    """Replay only records where the requested scope changes the expected video or handoff.

    Count a wrong scope even if a no-result would mask it. The model cannot write a status.
    """
    records = []
    for z in pool.values():
        for s in ("17", "20"):
            e = z["events"]
            a, b = [route(e, s, scope) for scope in SCOPES[:2]]
            if a != b:
                records.append((e, s))
    names = dict(zip(pivot_named.TOOLS, SCOPES))
    results = {}
    library = [(s, q) for s, qs in LANG.items() for q in qs]
    for label, g in [("base", LANG), ("extra", pivot_named.EXTRA)]:
        out = results[label] = {}
        for scope, texts in g.items():
            for q in texts:
                key = sha(pivot_named.task(q).encode())
                choices = [names.get(row["name"]) for row in encoded[key]]
                predictions = dict(rule=rule(q), json=choices[0], swap=choices[1],
                                   agree=choices[0] if choices[0] == choices[1] else "clarify")
                if label == "extra":
                    predictions["nearest"] = closest(q, library)
                for method, pred in predictions.items():
                    c = out.setdefault(method, Counter())
                    for events, s in records:
                        want = route(events, s, scope)
                        got = route(events, s, pred)
                        c["n"] += 1
                        c["scope_and_window"] += int(pred == scope and want == got)
                        c["right_window"] += int(got is not None and got == want)
                        c["missed_window"] += int(want is not None and got is None)
                        c["wrong_window"] += int(got is not None and got != want)
                        c["false_on_clarify"] += int(scope == "clarify" and got is not None)
                        c["wrong_as_accepted"] += int(scope == "accepted" and got is not None and got != want)
                        c["no_window"] += int(got is None and want is None)
    return dict(positions=len(records), queries=results)


def run(root):
    second(root)
    old, extra, native, js = [read(root/file) for file in
                              ("pivot_out.json", "second/extra_out.json", "named_out.json", "json_out.json")]
    require(len({(o["meta"]["config"], o["meta"]["template"]) for o in [old, extra, native, js]}) == 1)
    first = verify(old, root/"anonymous.json", pivot_glm)
    additional = verify(extra, root/"second/extra_jobs.json", pivot_glm)
    named = verify(native, root/"named.json", pivot_named)
    encoded = verify(js, root/"named.json", pivot_json)
    require(js["meta"]["spec"] == sha((root/"spec.json").read_bytes()))
    key = read(root/"local_key.json")
    pool = read(root/"plan.json")["pool"]
    require((read(root/"anonymous.json"), key) ==
            tasks(pool, read(root/"selected.json"), read(root/"mid_marks.json")))
    summary = dict(unique=[len(first), len(additional), len(named), len(encoded)],
                   base=links(key, first), shaft=links(read(root/"second/local_key.json"), first | additional),
                   intent=intents(key, first, named, encoded), receipt=receipts(pool),
                   contrast=contrast(pool, encoded),
                   strict=sum(x["greedy"] is not None for x in first.values()),
                   suffix=sum(suffix(x["raw"]) is not None for x in first.values()))
    save(root/"language.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    (second if args.prepare else run)(args.root)
