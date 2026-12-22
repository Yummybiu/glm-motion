"""Acquire exactly two additional upper-body pose calls per answerable request."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from joint_zoom import remeasure
from motion_pool import check, digest, image, load, write
from vision import MODELS, WEIGHTS


def run(root, folder):
    import cv2
    from rtmlib import RTMPose
    cv2.setNumThreads(1)
    weight = MODELS / WEIGHTS[1]
    engine = SimpleNamespace(pose=RTMPose(str(weight), device="cpu"))
    check(engine.pose.session.get_providers() == ["CPUExecutionProvider"])
    meta = load(folder/"pool_meta.json")
    spec = load(folder/"acceptance_manifest.json")
    check(meta["source"] == digest(folder/"requests.json") == spec["inputs"])
    check(meta["engine"]["weights"][WEIGHTS[1]] == digest(weight))
    write(folder/"repeat_meta.json", dict(model=digest(weight), source=meta["source"],
          code=digest(Path(__file__)), crop=digest(Path(__file__).with_name("joint_zoom.py"))), True)
    n = 0
    for q in load(folder/"requests.json")["requests"]:
        k = q["id"]
        src = folder/"pool"/(k+".json")
        p = load(src)
        check(p["id"] == k and p["side"] == q["side"])
        if p["estimate"] is None:
            continue
        n += 1
        dest = folder/"zoom"/(k+".json")
        if dest.exists():
            check(load(dest)["input"] == digest(src))
            continue
        views = [image(root, q, i) for i in (0, 3)]
        obs = remeasure(engine, views, p["tracks"][::3], q["side"], "upper")
        write(dest, dict(id=k, input=digest(src), results={"upper": obs}), True)
        if n % 10 == 0:
            print(k, n, flush=True)
    print("ready", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "folder"):
        p.add_argument(f, type=Path)
    run(**vars(p.parse_args()))
