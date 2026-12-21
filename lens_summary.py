"""Summarise verified decisions. Never export input frames, activation dumps, keys or individual text."""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np

from contact_track import read, require, save
from evidence_glm import sha
from lens_bridge_score import signed_choice
from lens_frames import MODES
from lens_metrics import decode, measure, trials
from lens_open import BOXED, classify
from relay_inputs import unpack
from relay_score import check_rows, paired


def after_blank(full, blank):
    """Correct each displayed order independently. Never estimate a bias on labelled examples."""
    x = np.asarray(full, float)
    z = np.asarray(blank, float)
    require(x.shape == z.shape and x.ndim == 3 and x.shape[1:] == (2, 2))
    require(np.isfinite(x).all() and np.isfinite(z).all() and np.array_equal(z[:, 0], z[:, 1]))
    return x-z


def marked_choice(r):
    """Post-hoc sensitivity only. Accept a single explicit boxed or bold letter in a finished answer."""
    if not r["finished"] or r["final"] is not None:
        return r["final"]
    letters = re.findall(BOXED, r["raw"])+re.findall(r"\*\*([AB])\*\*", r["raw"])
    return "AB".index(letters[0]) if len(letters) == 1 else None


def qa_scores(rows, ids, targets):
    pairs = [rows[k] for k in ids]
    answers = [r for pair in pairs for r in pair]
    for pair in pairs:
        require([r["flip"] for r in pair] == [False, True])
        for row in pair:
            check = classify(row["raw"], row["finished"])
            require(all(row[k] == v for k, v in check.items()))
    out = dict(format=dict(Counter(r["kind"] for r in answers)),
               lengths=[min(r["length"] for r in answers), max(r["length"] for r in answers)])
    for k in ("strict", "final"):
        x = np.array([[signed_choice(v[k]) for v in pair] for pair in pairs]).reshape(-1, 2, 2)
        out[k] = decode(x, targets)
    sensitivity = np.array([[signed_choice(marked_choice(v)) for v in pair] for pair in pairs])
    out["marked_posthoc"] = decode(sensitivity.reshape(-1, 2, 2), targets)
    return out


def summarize(relay, root):
    key, idx = read(relay/"key.json"), read(root/"frame_key.json")
    check_rows(key, unpack(relay/"input.zip")[0])
    probe, primary, bridge, ctrl = [read(root/(n+".json")) for n in ("probe", "counts", "bridge", "controls")]
    require(probe["meta"]["archive"] == key["archive"] == idx["parent"] == primary["archive"] ==
            sha((relay/"input.zip").read_bytes()))
    require(bridge["archive"] == ctrl["archive"] == idx["archive"] == sha((root/"frames.zip").read_bytes()))
    rows = key["rows"]
    n = len(rows)//2
    targets = np.array([r["target"] for r in rows]).reshape(n, 2)
    blank = {}
    for precision in ("ab", "fp"):
        def scores(mode):
            return np.array([[v[precision] for v in probe["rows"][x["ids"][mode]]] for x in rows]).reshape(n, 2, 2)
        full, gray = scores("full"), scores("blank")
        corrected = after_blank(full, gray)
        z = decode(corrected, targets)
        z["gray_range"] = [float(gray.min()), float(gray.max())]
        z["same_as_gray"] = int((corrected == 0).sum())
        z["paired"] = paired(trials(full[..., 0]*(1-2*targets)), trials(corrected[..., 0]*(1-2*targets)))
        blank[precision] = z
    answers, parent = [read(root/"near"/(k+".json")) for k in ("open", "answer")]
    require(answers["meta"]["parent"] == parent["meta"] and parent["meta"]["parent"]["archive"] == idx["archive"])
    require(set(answers["rows"]) == set(parent["rows"]) == set(unpack(root/"frames.zip")[0]))
    require(all(v["start"]["prompt"] == answers["meta"]["prompt"] for vs in parent["rows"].values() for v in vs))
    for k in ("gpu", "config", "template", "labels", "transformers", "attention", "torch"):
        require(answers["model"][k] == probe["meta"]["model"][k])
    qa = dict(batch=answers["meta"]["batch"], limit=answers["meta"]["limit"], modes={})
    geo = read(root/"geometry.json")
    require(geo["archive"] == idx["archive"])
    dense = read(root/"near"/"dense.json")
    require(dense["meta"]["archive"] == idx["archive"])
    for mode in MODES:
        ids = [idx["schedule"][r["ids"]["full"]][mode] for r in rows]
        result = qa_scores(answers["rows"], ids, targets)
        result["first_token_matches"] = sum(x["first"] == y["start"]["top"] for k in ids
                                            for x, y in zip(answers["rows"][k], parent["rows"][k], strict=True))
        qa["modes"][mode] = result
        coverage = np.array([dense["rows"][k]["post"]["local"] is not None for k in ids]).reshape(n, 2)
        geometry = np.array([geo["rows"][k]["geometry"] for k in ids]).reshape(n, 2)*(1-2*targets)
        require(np.array_equal(coverage, geometry != 0))
        require(measure(geometry) == bridge["modes"][mode]["visual"]["geometry"])
    bundle = dict(primary=primary, neutral=bridge, controls=ctrl, blank=blank, open_qa=qa)
    save(root/"lens_counts.json", bundle)
    return bundle


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("relay", type=Path)
    cli.add_argument("root", type=Path)
    z = summarize(**vars(cli.parse_args()))
    for name, d in z["open_qa"]["modes"].items():
        print(name, d["format"], d["final"]["first"])
