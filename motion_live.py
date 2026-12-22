"""Run conditional person review on four real, ordered RGB files, without labels or caches."""
import argparse
import base64
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from motion_decide import align, direction
from motion_gate import gate
from motion_pair import as_bytes, choose, histogram, patch
from motion_pool import check, detections, joints
from motion_repose import supports
from vision import Estimator, measure, sha


class Pipe:
    """Optional subprocess for GPU inference only. Its argv must be supplied by the operator."""
    def __init__(self, argv):
        self.argv = argv
        self.proc = None

    def __call__(self, png):
        if self.proc is None:
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        line = json.dumps([base64.b64encode(v).decode("ascii") for v in png])
        self.proc.stdin.write(line.encode("ascii") + b"\n")
        self.proc.stdin.flush()
        data = self.proc.stdout.readline()
        check(data, "GPU worker exited before the response")
        return json.loads(data)

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            try:
                check(self.proc.wait(timeout=30) == 0, "GPU worker failed")
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise
            finally:
                self.proc.stdout.close()


def review_crops(crops, embed, mode, reader, log):
    """Select the same two candidates as in the offline experiment."""
    png = [as_bytes(pic) for pic in crops]
    ids = [sha(v) for v in png]
    bank = dict(zip(ids, crops))
    pair = choose(ids, embed(bank), {k: histogram(v) for k, v in bank.items()})
    j = 1 + pair["competitor"]
    color = pair["color"][j] > pair["color"][0]
    log.update(color_swap=color, order=pair["order"], crop_hashes=pair["ids"])
    if mode == "color":
        return j, color
    check(mode in ("glm", "agree"))
    views = [png[0]] + [png[[1, j+1][idx]] for idx in pair["order"]]
    out = reader(views)
    check(out["hashes"] == [sha(v) for v in views], "reviewed crops do not match")
    scores = align(pair["order"], *out["gaps"])
    log.update(gaps=scores, visual=out["visual"], forward_s=out["seconds"])
    return j, (scores["margin"] > 0 if mode == "glm" else min(scores["first"], scores["second"]) > 0)


def process(imgs, side, click, engine, embed, mode, reader=None):
    check(len(imgs) == 4 and len(click) == 2 and all(0 <= x <= 1 for x in click))
    check(side in ("left", "right") and mode in ("color", "glm", "agree"))
    h, w = imgs[0].shape[:2]
    tracks = engine.run(imgs, click)
    start, last = tracks[0], tracks[-1]
    est = measure(tracks, side)
    log = dict(original=direction(est), method=mode, side=side, click=click,
               first_box=start["box"], original_box=last["box"], final_box=last["box"],
               reviewed=False, visual=0, status="unavailable", answer=direction(est),
               measurement=est)
    if est is None:
        return log
    if last["count"] <= 1:
        log.update(status="no_alternative")
        return log
    # Continuous tracks do not need an alternative. Only the incumbent support is used.
    flow = supports(imgs[-2:], dict(tracks=tracks), last["box"])
    log.update(flow_points=flow["n"], original_support=flow["support"][0])

    def review():
        log["reviewed"] = True
        b = detections(dict(width=w, height=h), imgs[-1], engine)
        chosen = np.isclose(b, last["box"], rtol=0, atol=1e-4).all(axis=1)
        check(len(b) == last["count"] and chosen.sum() == 1)
        boxes = [last["box"]] + b[~chosen].tolist()
        crops = [patch(imgs[0], start["box"])] + [patch(imgs[-1], box) for box in boxes]
        index, change = review_crops(crops, embed, mode, reader, log)
        other = boxes[index]
        log["candidate_box"] = other

        def recompute():
            new = joints(engine, imgs[-1], other)
            log["final_box"] = other
            return measure([start, dict(joints=new)], side)
        return change, recompute

    status, result = gate(est, flow, review)
    log.update(status=status, measurement=result, answer=direction(result))
    return log


def run(args):
    import cv2
    from relay_cv import resnet
    cv2.setNumThreads(1)
    with redirect_stdout(sys.stderr):
        detector = Estimator()
    pipe = None
    reader = None
    if args.mode != "color":
        check(bool(args.model) != bool(args.worker), "choose exactly one model or worker")
        if args.worker:
            pipe = reader = Pipe(args.worker)
        else:
            from motion_infer import Reviewer
            reader = Reviewer(args.model)
    embed = lambda images: resnet(images, args.weights)
    try:
        for line in args.input.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            start = perf_counter()
            q = json.loads(line)
            check(set(q) == {"files", "click", "side"} and len(q["files"]) == 4)
            raw = [(args.input.parent / name).read_bytes() for name in q["files"]]
            imgs = [cv2.imdecode(np.frombuffer(v, np.uint8), cv2.IMREAD_COLOR) for v in raw]
            check(all(im is not None for im in imgs))
            with redirect_stdout(sys.stderr):
                row = process(imgs, q["side"], q["click"], detector, embed, args.mode, reader)
            row.update(elapsed_s=round(perf_counter()-start, 4), frames=[sha(v) for v in raw])
            print(json.dumps(row, allow_nan=False), flush=True)
    finally:
        if pipe:
            pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--mode", choices=("glm", "agree", "color"), default="color")
    p.add_argument("--model", type=Path)
    p.add_argument("--worker", nargs=argparse.REMAINDER)
    run(p.parse_args())
