"""Score identical preview requests with and without a changed tool receipt."""
from collections import Counter
from pathlib import Path
import argparse

from contact_track import read, require, save
from evidence_glm import sha
from relay_extra import score_choices, strict
from relay_inputs import pack_id
from relay_number import parse_number
from relay_score import paired, stats


def physical(records):
    require([r["flip"] for r in records] == [False, True])
    picks = [parse_number(r["raw"]) for r in records]
    require(picks == [r["choice"] for r in records])
    a, b = picks
    b = 1-b if b is not None else None
    return a, b, strict(a, b)


def counter(rows, full, other):
    require(len(rows) == len(full) == len(other))
    return dict(changed=sum(a != b and a is not None and b is not None for a, b in zip(full, other)),
                both_correct=sum(a == r["target"] and b == 1-r["target"]
                                 for a, b, r in zip(full, other, rows)),
                both_wrong=sum(a == 1-r["target"] and b == r["target"]
                               for a, b, r in zip(full, other, rows)),
                follows_returned=sum(b == 1-r["target"] for r, b in zip(rows, other)))


def audit(root):
    key, links, seq, rec = [read(root/(n+".json")) for n in ("key", "number_key", "requests", "number")]
    require(key["archive"] == seq["archive"] == links["archive"] == rec["meta"]["archive"])
    require(rec["meta"]["schedule"] == sha((root/"requests.json").read_bytes()))
    require(set(rec["rows"]) == set(seq["requests"]))
    require(len({(x["prompt"], x["tokens"], x["visual"]) for q in rec["rows"].values() for x in q}) == 1)
    rows = key["rows"]
    picks = {m: [] for m in ("low", "full", "other")}
    for i, row in enumerate(rows):
        h, low = row["ids"]["full"], row["ids"]["low"]
        other = rows[i ^ 1]
        require(row["person"] == other["person"] and row["target"] != other["target"])
        for mode, receipt in [("low", low), ("full", h), ("other", other["ids"]["full"])]:
            k = links["index"][h][mode]
            require(k == pack_id([low, receipt]) and seq["requests"][k] == [low, receipt])
            picks[mode].append(physical(rec["rows"][k]))
    scores = {}
    for j, name in enumerate(("forward", "reverse", "both")):
        answers = {m: [z[j] for z in v] for m, v in picks.items()}
        low, full = (score_choices(rows, answers[m]) for m in ("low", "full"))
        scores[name] = dict(low=stats(low), full=stats(full), vs_low=paired(low, full),
                            intervention=counter(rows, answers["full"], answers["other"]))
    for name in ["free", "resnet", "geo_resnet"]:
        v = read(root/"choices.json")["rows"]
        ids = [v[row["ids"]["full"]][name] for row in rows]
        scores[name] = counter(rows, ids, [ids[i ^ 1] for i in range(len(ids))])
    out = dict(archive=key["archive"], outputs=Counter(str(x["choice"]) for z in rec["rows"].values() for x in z),
               scores=scores)
    save(root/"number_counts.json", out)
    print(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    audit(cli.parse_args().root)
