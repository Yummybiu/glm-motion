"""Paired evidence audit. Share aggregate counts only; keep case traces private."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from evidence_glm import BASE, PAIRS, sha, write
from evidence_replay import compatible, letter, remap
from procedure_audit import ensure


def read(path):
    return json.loads(path.read_bytes())


def metric(y, guess):
    ensure(len(y) == len(guess) > 0, "Mismatched scores")
    return dict(n=len(y), hits=sum(a == b for a, b in zip(y, guess)),
                tp=sum(a and b is True for a, b in zip(y, guess)),
                fp=sum(not a and b is True for a, b in zip(y, guess)),
                missing=guess.count(None))


def gains(y, active, baseline):
    ensure(len(y) == len(active) == len(baseline), "Unpaired")
    return dict(fixed=sum(x == a and x != b for x, a, b in zip(y, active, baseline)),
                broken=sum(x != a and x == b for x, a, b in zip(y, active, baseline)))


def answer(calls):
    """Strict consistency counts invalid outputs and order conflicts as unsuccessful."""
    a, b = calls
    aa, bb = letter(a["raw"]), letter(b["raw"])
    first = aa == "A" if aa else None
    second = bb == "B" if bb else None
    margin = None
    if a["post_box"] is not None and b["post_box"] is not None:
        margin = (a["post_box"] - b["post_box"])/2
    return dict(first=first, second=second, stable=first if first == second else None,
                both_A=aa == bb == "A", both_B=aa == bb == "B",
                margin=margin, post_box=margin > 0 if margin is not None else None)


def cost(rows):
    return dict(median_s=round(median(sum(x["seconds"] for x in r) for r in rows), 3),
                visual_per_record=sorted(set(sum(x["visual"] for x in r) for r in rows)),
                peak_mib=round(max(x["peak_mib"] for r in rows for x in r), 1))


def named(pair):
    return "pair%d%d" % tuple(pair)


def chinese(folder, env, tags, methods, jobs, gold, private):
    from evidence_chinese import decode
    context = read(folder/"chinese"/"meta.json")
    ensure(all(context[k] == env[k] for k in ("archive", "schedule", "model", "config", "template")),
           "Different model or input")
    batches = []
    for t in tags:
        data = read(folder/"chinese"/(t+".json"))
        ensure(data["complete"] and data["parent"] == sha((folder/"traces"/(t+".json")).read_bytes()),
               "Incomplete free generation")
        batches.append(data["runs"])
        private[t]["chinese"] = {}
    summary = {}
    binary = {"是": True, "否": False}
    accepted = {}
    for name in ("preview", "fixed_only", "fixed", "delayed", "center", "object_hand", "active", "native"):
        calls, guesses = [], []
        for t, batch, k, job in zip(tags, batches, methods[name], jobs):
            records = batch[k]
            ensure(len(records) == 2 and all(r["decoded"] == decode(r["raw"]) for r in records),
                   "Invalid decode")
            if k != "native":
                ensure(all(r["visual"] == job[k]["decisions"][0]["visual"] for r in records), "Visual budget")
            calls.append(([job["choose"]] if name in ("active", "native") else []) + records)
            pair = [r["decoded"] for r in records]
            guesses.append(pair)
            private[t]["chinese"][name] = pair
        stable = [binary.get(a) if a == b else None for a, b in guesses]
        accepted[name] = stable
        summary[name] = dict(stable=metric(gold, stable), per_order=[
            metric(gold, [binary.get(pair[j]) for pair in guesses]) for j in (0, 1)],
            both_uncertain=sum(a == b == "看不清" for a, b in guesses),
            different=sum(a != b for a, b in guesses),
            malformed=sum("格式异常" in pair for pair in guesses), cost=cost(calls))
    return dict(methods=summary,
                paired={k: gains(gold, accepted["active"], v) for k, v in accepted.items()})


def replacement(folder, tags, gold, private):
    from evidence_chinese import decode
    original, replaced = [], []
    for t in tags:
        src = (folder/"chinese"/(t+".json")).read_bytes()
        record = read(folder/"intervention"/(t+".json"))
        ensure(record["source"] == sha(src) and len(record["records"]) == 2, "Bad intervention parent")
        pair = []
        for r, ref in zip(record["records"], json.loads(src)["runs"]["native"]):
            ensure(all(r[k] == ref[k] for k in ("tokens", "visual", "prompt_sha")), "Context changed")
            pair.append(decode(r["raw"]))
        original.append(private[t]["chinese"]["native"])
        replaced.append(pair)
        private[t]["gray_return"] = pair
    code = {"是": True, "否": False}
    summary = []
    for j in (0, 1):
        before = [code.get(row[j]) for row in original]
        after = [code.get(row[j]) for row in replaced]
        summary.append(dict(changed=sum(a[j] != b[j] for a, b in zip(original, replaced)),
                            gray=metric(gold, after), real_vs_gray=gains(gold, before, after)))
    return dict(orders=summary, both_unchanged=sum(a == b for a, b in zip(original, replaced)),
                outcomes=dict(Counter("/".join(pair) for pair in replaced)))


def natural(folder, tags, gold, private):
    from evidence_chinese import decode
    output = {}
    rows = sorted(tags)
    donor = dict(zip(rows, rows[1:] + rows[:1]))
    items = []
    for t in tags:
        source = (folder/"chinese"/(t+".json")).read_bytes()
        a = read(folder/"natural"/(t+".json"))
        ensure(a["source"] == sha(source) and a["donor"] == donor[t] != t, "Mismatched substitution")
        for k in ("substitute", "delayed"):
            ensure(len(a[k]) == 2, "Wrong response count")
            for row, orig in zip(a[k], json.loads(source)["runs"]["native"]):
                ensure(row["tokens"] == orig["tokens"] and row["visual"] == orig["visual"], "Budget changed")
                if k == "substitute":
                    ensure(row["prompt_sha"] == orig["prompt_sha"], "Different prompt")
            private[t]["chinese"][k + "_history"] = [decode(r["raw"]) for r in a[k]]
        items.append(private[t]["chinese"])
    def verdict(pair):
        return {"是": True, "否": False}.get(pair[0]) if pair[0] == pair[1] else None
    orig = [item["native"] for item in items]
    for name in ("substitute", "delayed"):
        pairs = [item[name + "_history"] for item in items]
        output[name] = dict(unchanged_both=sum(x == y for x, y in zip(orig, pairs)),
                            changed=[sum(x[i] != y[i] for x, y in zip(orig, pairs)) for i in (0, 1)],
                            outcomes=dict(Counter("/".join(x) for x in pairs)))
        if name == "substitute":
            diff = [i for i, t in enumerate(tags) if private[donor[t]]["label"] != gold[i]]
            output[name].update(different_window_label=len(diff),
                                unchanged_if_different=sum(orig[i] == pairs[i] for i in diff),
                                other_people=sum(private[t]["clip"].split("_")[0] !=
                                                 private[donor[t]]["clip"].split("_")[0] for t in tags))
        if name == "delayed":
            stable = list(map(verdict, pairs))
            output[name].update(stable=metric(gold, stable),
                                active_vs_delayed=gains(gold, list(map(verdict, orig)), stable),
                                orders=[metric(gold, [{"是": True, "否": False}.get(p[i]) for p in pairs])
                                        for i in (0, 1)])
    return output


def score(folder):
    cases = read(folder/"cases.json")
    meta = read(folder/"manifest.json")
    outputs = read(folder/"controls.json")
    replay = folder/"replay"
    traces = folder/"traces"
    env = read(replay/"replay-meta.json")
    ensure(env["archive"] == sha((folder/"input.zip").read_bytes()) and
           env["schedule"] == sha((folder/"schedule.json").read_bytes()), "Replay digest mismatch")
    ensure(len(cases) == 18 and cases.keys() == meta.keys(), "Incomplete cases")
    tags = list(cases)
    gold = [cases[k]["local"] for k in tags]
    other = [cases[k]["global_label"] for k in tags]
    ensure(sum(gold) == 8 and sum(other) == 9, "Unexpected cohort")
    jobs, reruns = [], []
    tops = Counter()
    for tag in tags:
        path = traces/(tag+".json")
        job = read(path)
        checks = read(replay/path.name)
        ensure(job["complete"] and checks["parent"] == sha(path.read_bytes()), "Partial or stale")
        ensure(job["identity"] == dict(images=meta[tag]["images"], config=env["config"],
                                       runner=env["runner"], template=env["template"]), "Conditions changed")
        runs = job["runs"]
        for key, result in runs.items():
            if "decisions" in result:
                tops.update(x["top"] for x in result["decisions"])
                ensure(result["pred"] == (result["score"] > 0), "Prediction mismatch")
        for key, calls in checks["generated"].items():
            src = checks[key] if key == "native" else runs[key]
            ensure(len(calls) == 2 and all(c["prompt_sha"] == p["prompt_sha"] and
                    c["visual"] == p["visual"] and c["decoded"] == letter(c["raw"])
                    for c, p in zip(calls, src["decisions"])), "Mismatched replay")
        ensure(tuple(checks["pair"]) == (compatible(runs["choose"]["raw"]) or BASE), "Wrong pair")
        jobs.append(runs)
        reruns.append(checks)
    n = len(tags)
    indices = range(n)
    gray = compatible(read(replay/"gray.json")["raw"])
    chosen = [compatible(x["choose"]["raw"]) for x in jobs]
    rev = [compatible(x["reverse"]["raw"]) for x in jobs]
    ensure(all(chosen) and all(rev) and gray, "Incomplete compatible tool calls")
    policies = {k: [tuple(cases[t]["choices"][k]) for t in tags] for k in cases[tags[0]]["choices"]}
    policies.update(strict=[tuple(x["choose"]["pair"]) for x in jobs], active=chosen,
                    reverse=[remap(p) for p in rev], gray_fixed=[gray]*n)
    methods = {k: [named(p) for p in ps] for k, ps in policies.items()}
    methods.update({k: [k]*n for k in ("preview", "fixed_only", "six", "native", "only")})
    private = {t: dict(label=gold[i], clip=meta[t]["clip"], times=meta[t]["times"],
                       selected=chosen[i], eligible=cases[t]["compatible_pairs"], forced={}, generated={})
               for i, t in enumerate(tags)}
    counts = dict(n=n, positives=sum(gold), people=outputs["meta"]["people"],
                  changed_outcome=sum(a != b for a, b in zip(gold, other)), top_token_counts=dict(tops),
                  environment={k: env[k] for k in ("gpu", "model", "transformers", "torch", "attention")})
    counts["tool"] = dict(strict=sum(bool(x["choose"]["args"]) for x in jobs),
                          valid=sum(bool(x) for x in chosen), reverse_valid=sum(bool(x) for x in rev),
                          histogram=dict(Counter(map(named, chosen))), gray=gray,
                          same_ordinal=sum(a == b for a, b in zip(chosen, rev)),
                          same_physical=sum(a == remap(b) for a, b in zip(chosen, rev)),
                          cost=cost([[r["choose"]] for r in jobs]))
    forced, free = {}, {}
    def lookup(i, k):
        return reruns[i][k] if k in ("native", "only") else jobs[i][k]
    def overhead(i, k):
        if k == "reverse":
            return [jobs[i]["reverse"]]
        if k in ("active", "strict", "native", "only"):
            return [jobs[i]["choose"]]
        return []
    for method, keys in methods.items():
        data = [lookup(i, k) for i, k in enumerate(keys)]
        pred = [r["pred"] for r in data]
        calls = [overhead(i, method) + r["decisions"] for i, r in enumerate(data)]
        one = [r["decisions"][0]["ab"] > 0 for r in data]
        two = [r["decisions"][1]["ab"] < 0 for r in data]
        row = dict(**metric(gold, pred), whole_hits=metric(other, pred)["hits"],
                   single=[metric(gold, one)["hits"], metric(gold, two)["hits"]],
                   ties=sum(r["score"] == 0 for r in data), cost=cost(calls))
        if method in policies:
            row["covered"] = sum(list(p) in cases[t]["compatible_pairs"]
                                 for p, t in zip(policies[method], tags))
        forced[method] = row
        for i, t in enumerate(tags):
            private[t]["forced"][method] = pred[i]
        if all(k in reruns[i]["generated"] for i, k in enumerate(keys)):
            calls = [reruns[i]["generated"][k] for i, k in enumerate(keys)]
            decoded = [answer(x) for x in calls]
            result = {k: metric(gold, [r[k] for r in decoded]) for k in ("first", "second", "stable", "post_box")}
            result.update(both_A=sum(r["both_A"] for r in decoded), both_B=sum(r["both_B"] for r in decoded),
                          ties=sum(r["margin"] == 0 for r in decoded),
                          cost=cost([overhead(i, method)+x for i, x in enumerate(calls)]))
            free[method] = result
            for i, t in enumerate(tags):
                private[t]["generated"][method] = decoded[i]
    counts.update(forced=forced, generation=free)
    direct = dict(outputs["answers"], always_no={k: False for k in tags})
    def get(k, code=None):
        if k in direct:
            return [direct[k][t] for t in tags]
        if code:
            return [private[t]["generated"][k][code] for t in tags]
        return [private[t]["forced"][k] for t in tags]
    counts["direct"] = {k: metric(gold, get(k)) for k in direct}
    counts["detector"] = outputs["meta"]
    counts["forced_pairwise"] = {k: gains(gold, get("active"), get(k)) for k in [*forced, *direct]}
    counts["generation_pairwise"] = {
        code: {k: gains(gold, get("active", code), get(k, code)) for k in [*free, *direct]}
        for code in ("stable", "post_box", "first", "second")}

    combos = {named(p): [j[named(p)]["pred"] for j in jobs] for p in PAIRS}
    per_item = [sum(out[i] == gold[i] for out in combos.values()) for i in indices]
    counts["combinations"] = dict(correct_histogram=dict(Counter(per_item)),
                                  attainable=sum(v > 0 for v in per_item), total_correct=sum(per_item),
                                  fixed={k: metric(gold, v)["hits"] for k, v in combos.items()},
                                  supported=sum(bool(v["compatible_pairs"]) for v in cases.values()))
    spec = read(folder/"specialist.json")
    ii = [tags.index(t) for t in spec]
    sy = [gold[i] for i in ii]
    sub = {k: [get(k)[i] for i in ii] for k in ("active", "delayed", "object_hand", "hand_sharp")}
    sub["specialist"] = [jobs[i][named(v["pair"])]["pred"] for i, v in zip(ii, spec.values())]
    counts["specialist_subgroup"] = dict(
        n=len(sy), positives=sum(sy), frames_found=sum(v["six_found"] for v in spec.values()),
        groups_with_box=sum(sum(v["groups"]) for v in spec.values()),
        paired_coverage=sum(all(v["groups"]) for v in spec.values()),
        all_window_nonempty=sum(v["in_window"] > 0 for v in spec.values()),
        heuristic={key: metric(sy, [v[key] for v in spec.values()]) for key in ("change_six", "change_all")},
        forced={k: metric(sy, v) for k, v in sub.items()})
    if (folder/"chinese").exists():
        counts["chinese"] = chinese(folder, env, tags, methods, jobs, gold, private)
        if (folder/"intervention").exists():
            counts["intervention"] = replacement(folder, tags, gold, private)
        if (folder/"natural").exists():
            counts["natural"] = natural(folder, tags, gold, private)
    write(folder/"scored.json", private)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, score(args.folder))
