"""Auxiliary test with reviewer-supplied point pairs. Never feed the review to the automatic path."""
import argparse
from pathlib import Path

import numpy as np

from contact_track import read, require, save
from couple_jobs import store, export
from evidence_glm import sha


def make(root):
    marks, lookup = read(root/"marks.json"), read(root/"key.json")
    require(set(marks) == set(lookup))
    tasks, keys = {}, {}
    for h, m in marks.items():
        if not m["role"] or m["p_grade"] != 2:
            continue
        for endpoint, kinds in (("q", ("role", "brace")), ("other", ("nut", "color"))):
            if not m[endpoint] or (endpoint == "q" and m["q_grade"] < 2):
                continue
            points = [m["p"], m[endpoint]]
            require(np.linalg.norm(np.subtract(*points)) > 25)
            for kind in kinds:
                store(tasks, keys, h, kind, lookup[h]["frames"], points, kind)
    export(root, tasks, keys, "review")
    save(root/"reference.json", {f:sha((root/f).read_bytes()) for f in
                               ["marks.json","review.zip","frames.zip","review_map.json","key.json"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    make(**vars(parser.parse_args()))
