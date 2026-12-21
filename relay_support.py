"""Separate, explicitly labelled cross-operator controls and positive-control metadata."""
import argparse
from pathlib import Path
from statistics import median
import numpy as np

from contact_track import read, require, save
from evidence_glm import sha
from relay_cv import resnet
from relay_inputs import unpack
from relay_score import check_rows


def mapping(key):
    return dict(archive=key["archive"], rows={
        r["ids"]["full"]: dict(source=int(r["first"] == 20),
                               options=[int(i == 18) for i in r["options"]]) for r in key["rows"]})


def reference(pool, jobs, points, vectors, excluded):
    by_class = {s: [[], []] for s in ("source", "options", "distance")}
    people = set()
    for r in pool:
        if r["person"] == excluded:
            continue
        people.add(r["person"])
        j = jobs[r["ids"]["full"]]
        front_back = int(r["first"] == 20)
        q = j["receipt"]
        by_class["source"][front_back].append(vectors[q])
        by_class["options"][front_back].append(vectors[j["options"][r["target"]]])
        dist = points[q]["distance"]
        if dist is not None:
            by_class["distance"][front_back].append(dist)
    require(excluded not in people and len(people)*2 == len(pool)-2)
    require(all(by_class["distance"]))
    delta = {}
    for name in ["source", "options"]:
        front, back = by_class[name]
        require(len(front) == len(back) == len(people))
        delta[name] = np.mean(front, axis=0, dtype=float)-np.mean(back, axis=0, dtype=float)
    return delta, [median(v) for v in by_class["distance"]]


def support(root, weights):
    key = read(root/"key.json")
    require(key["archive"] == sha((root/"input.zip").read_bytes()))
    jobs, pics = unpack(root/"input.zip")
    check_rows(key, jobs)
    require(mapping(key) == read(root/"given.json"))
    geometry = read(root/"geometry.json")
    cv = read(root/"cv.json")
    require(key["archive"] == geometry["archive"] == cv["archive"])
    require(sha(weights.read_bytes()) == cv["weight"])
    vectors = resnet(pics, weights)
    out = {}
    for r in key["rows"]:
        delta, loc = reference(key["rows"], jobs, geometry["points"], vectors, r["person"])
        h = r["ids"]["full"]
        job = jobs[h]
        q = job["receipt"]
        a, b = job["options"]
        require(abs(vectors[q].astype(float) @ (vectors[a].astype(float)-vectors[b]) -
                    cv["rows"][h]["resnet"]) < 1e-7)
        dist = geometry["points"][q]["distance"]
        margin = None if dist is None else abs(dist-loc[1])-abs(dist-loc[0])
        out[h] = dict(source=float(vectors[q] @ delta["source"]),
                      options=[float(vectors[v] @ delta["options"]) for v in (a, b)],
                      geometry=margin, median=loc)
    save(root/"references.json", dict(archive=key["archive"], rows=out, weight=cv["weight"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.weights:
        support(args.root, args.weights)
    else:
        save(args.root/"given.json", mapping(read(args.root/"key.json")))
