"""Validate the extra answer-format and patch controls. All scores are offline diagnostics."""
import argparse
from pathlib import Path
import numpy as np

from contact_track import read, require, save
from evidence_glm import sha
from lens_frames import MODES
from lens_metrics import decode, measure, trials
from lens_probe import STAGES
from relay_inputs import unpack
from relay_score import check_rows, paired


def conditional(local, whole, pooled):
    """Preserve the common subset. Neither an unavailable crop nor its control may be counted."""
    values = np.asarray(local, dtype=float)
    keep = np.isfinite(values)
    require(values.ndim == 2 and values.shape[1] == 2)
    out = dict(covered=int(keep.sum()), both=int(keep.all(axis=1).sum()))
    for name, x in (("local", values), ("dense", whole), ("mean", pooled)):
        out[name] = measure(np.where(keep, x, 0))
    return out


def readouts(raw, ref, ids, target, labels):
    rows = [raw["rows"][h] for h in ids]
    meta = raw["meta"]
    for k, pair in zip(ids, rows):
        require([r["flip"] for r in pair] == [False, True])
        for r, check in zip(pair, ref["rows"][k], strict=True):
            require(all(r[name]["grid"] == check["grid"] for name in ("forced", "plain", "start")))
            require(r["plain"]["tokens"] == r["start"]["tokens"]+1)
    starts = sum(r["start"]["top"] == meta["box"] for pair in rows for r in pair)
    out = dict(start_box=starts)
    for name in ("plain", "forced"):
        values = np.array([[r[name]["ab"] for r in pair] for pair in rows]).reshape(-1, 2, 2)
        out[name] = decode(values, target)
        out[name]["top_ab"] = sum(r[name]["top"] in labels for pair in rows for r in pair)
    return out


def evaluate(relay, root):
    key = read(relay/"key.json")
    check_rows(key, unpack(relay/"input.zip")[0])
    idx = read(root/"frame_key.json")
    raw, ref, parts = [read(root/"near"/(k+".json")) for k in ("answer", "match", "dense")]
    require(key["archive"] == sha((relay/"input.zip").read_bytes()) == idx["parent"])
    require(idx["archive"] == ref["meta"]["archive"] == parts["meta"]["archive"] == sha((root/"frames.zip").read_bytes()))
    require(parts["meta"]["regions"] == sha((root/"regions.json").read_bytes()))
    require(raw["meta"]["parent"] == ref["meta"])
    for k in ("gpu", "config", "template", "labels", "transformers", "attention", "torch"):
        require(raw["model"][k] == ref["model"][k] == parts["meta"]["model"][k])
    require(set(raw["rows"]) == set(ref["rows"]) == set(parts["rows"]) == set(unpack(root/"frames.zip")[0]))
    require(all(r["prompt"] == parts["meta"]["prompt"] for pair in ref["rows"].values() for r in pair))
    for name in ("forced", "plain", "start"):
        require(len({r[name]["prompt"] for pair in raw["rows"].values() for r in pair}) == 1)
    n = len(key["pool"])
    tgt = np.array([r["target"] for r in key["rows"]]).reshape(n, 2)
    orient = 1-2*tgt
    full = [r["ids"]["full"] for r in key["rows"]]
    report = dict(archive=idx["archive"], modes={}, people=n)
    for mode in MODES:
        ids = [idx["schedule"][h][mode] for h in full]
        z = readouts(raw, ref, ids, tgt, ref["model"]["labels"])
        z["features"] = {}
        for stage in STAGES:
            old = np.array([ref["rows"][h][0]["cos"][stage] for h in ids]).reshape(n, 2)*orient
            def scores(name):
                return np.array([parts["rows"][h][stage][name] for h in ids], float).reshape(n, 2)*orient
            pooled, dense, local = scores("mean"), scores("dense"), scores("local")
            require(np.all(np.isfinite(dense)) and np.allclose(pooled, old, atol=2e-6, rtol=1e-4))
            z["features"][stage] = dict(pooled=measure(pooled), dense=measure(dense),
                                        mean_flips=int((np.sign(pooled) != np.sign(old)).sum()),
                                        delta=paired(trials(old), trials(dense)),
                                        subset=conditional(local, dense, pooled))
        report["modes"][mode] = z
    save(root/"controls.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("relay", type=Path)
    cli.add_argument("root", type=Path)
    result = evaluate(**vars(cli.parse_args()))
    for kind, record in result["modes"].items():
        print(kind, record["plain"]["first"]["correct"], record["features"]["post"]["dense"])
