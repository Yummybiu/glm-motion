"""Prepare an anonymous ablation schedule. No ground-truth position or option index leaves this step."""
import argparse
from pathlib import Path

from contact_track import read, require, save
from evidence_glm import sha
from relay_inputs import unpack
from relay_score import check_rows


def plan(root, dest):
    key, geo = (read(root/name) for name in ("key.json", "geometry.json"))
    jobs, images = unpack(root/"input.zip")
    check_rows(key, jobs)
    require(key["archive"] == geo["archive"] == sha((root/"input.zip").read_bytes()))
    # Pairs sorted by content digest, never by front/rear or time.
    pairs = sorted(sorted(r["ids"]["full"] for r in key["rows"] if r["person"] == p) for p in key["pool"])
    xy = {k: geo["points"][k]["point"] for k in images}
    save(dest, dict(archive=key["archive"], pairs=pairs, xy=xy))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    plan(**vars(cli.parse_args()))
