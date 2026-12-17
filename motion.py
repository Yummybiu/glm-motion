"""Offline motion index construction, lookup, and GLM Chinese search."""

import argparse
import contextlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from agent import DEFAULT_MODEL, GLM, sha
from planner import valid, DOMAIN, plan, parse_plan
from slots import combine, predict
from runtime import route

MODELS = Path.home() / ".cache/rtmlib/hub/checkpoints"


def direction(x):
    return "U" if x < 0 else "D" if x > 0 else None


def describe(v, minimum=0.0):
    # Validate saved measurements on a query-only machine without OpenCV or ONNX.
    m = v["estimate"]
    k = {"left": 5, "right": 6}[v["side"]]
    endpoints = [v["tracks"][i]["joints"] for i in (0, -1)]
    if any(a is None for a in endpoints):
        if m is not None:
            raise ValueError("Estimate present for missing joints")
    else:
        s = [a[k][1] for a in endpoints]
        w = [a[k + 4][1] for a in endpoints]
        score = min(a[j][2] for a in endpoints for j in (k, k + 4))
        if (
            not m
            or m["wrist"] != w
            or m["shoulder"] != s
            or score != m["confidence"]
            or not np.allclose(
                [m["screen"], m["body"]],
                [w[1] - w[0], (w[1] - s[1]) - (w[0] - s[0])],
                atol=1e-8,
                rtol=0.0,
            )
        ):
            raise ValueError("Joint measurements disagree with index")
    reason = "missing" if m is None else ("low_score" if m["confidence"] < minimum else "ok")
    result = dict(
        id=v["id"],
        frames=v["frames"],
        side=v["side"],
        status=reason,
        screen=None,
        body=None,
        estimate=m,
        files=[x["file"] for x in v["images"]["full"]],
    )
    if reason == "ok":
        result.update({k: direction(m[k]) for k in ("screen", "body")})
    return result


def matches(records, fields):
    if not valid(fields):
        raise ValueError("Unsupported fields")
    return [r for r in records if all(x == "any" or r[k] == x for k, x in fields.items())]


def lookup(records, state, fields):
    if state == "search":
        return matches(records, fields)
    if state not in ("invalid", "reject") or fields is not None:
        raise ValueError("Invalid plan")
    return []


def parse_with_preamble(raw):
    if "<tool_call>" not in raw:
        return parse_plan(raw)
    before, token, rest = raw.partition("<tool_call>")
    if re.search(r"[<>]|REJECT", before, re.I) or raw.count(token) != 1:
        return "invalid", None
    return parse_plan(token + rest)


def checked_plan(entry, strict=False):
    if "decisions" in entry:
        from slots import SPECS

        if set(entry["decisions"]) != set(SPECS):
            raise ValueError("Unexpected decision keys")
        values = {}
        for k, (_, opts) in SPECS.items():
            d = entry["decisions"][k]
            if set(d["logits"]) != set(opts):
                raise ValueError("Unexpected logits")
            values[k] = opts[max(opts, key=d["logits"].get)]
            if values[k] != d["choice"]:
                raise ValueError("Logits do not reproduce decision")
        result = combine(values)
    else:
        result = parse_plan(entry["raw"])
    if result != (entry["status"], entry["fields"]):
        raise ValueError("Replayed plan differs from saved decision")
    if "decisions" in entry or strict:
        return result
    return parse_with_preamble(entry["raw"])


def read_input(path, frames):
    import cv2

    if sorted(set(frames)) != frames or len(frames) != 4 or frames[0] < 0:
        raise ValueError("Four strictly increasing nonnegative frame numbers required")
    images, hashes = [], []
    if path.is_dir():
        for num in frames:
            buf = (path / f"{num:06}.jpg").read_bytes()
            images.append(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR))
            hashes.append(sha(buf))
    else:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video")
            # Decode in sequence. Avoid imprecise seeking to an interframe.
            for i in range(frames[-1] + 1):
                if not cap.grab():
                    raise ValueError(f"Video ends before frame {i}")
                if i in frames:
                    ok, img = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Could not read frame {i}")
                    images.append(img)
                    hashes.append(sha(img.tobytes()))
        finally:
            cap.release()
    if any(x is None for x in images) or len({x.shape for x in images}) != 1:
        raise ValueError("Missing frames or inconsistent size")
    return images, hashes


def clip(args):
    from vision import Estimator, write_views, save

    if not all(0 <= v <= 1 for v in args.click):
        raise ValueError("Expected normalized click in [0,1]")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose a new output directory")
    images, h = read_input(args.input, args.frames)
    req = dict(id="clip", frames=args.frames, side=args.side, click=args.click, sha256=h)
    with contextlib.redirect_stdout(sys.stderr):
        engine = Estimator(args.weights)
    v = write_views(req, images, engine, args.out)
    save(args.out / "bundle.json", [v])
    save(
        args.out / "source.json",
        dict(
            input=str(args.input.resolve()),
            estimator=engine.info,
            sha_type="jpg" if args.input.is_dir() else "BGR",
            request=req,
        ),
    )
    rec = describe(v, args.min_score)
    save(args.out / "answer.json", rec)
    return rec


def library(args):
    from vision import Estimator, write_views, save

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose a new output directory")
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not rows or len({r["id"].casefold() for r in rows}) != len(rows):
        raise ValueError("Supply distinct clip IDs")
    for r in rows:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", r["id"]) or r["side"] not in ("left", "right"):
            raise ValueError("Unsupported clip ID or side")
        if len(r["click"]) != 2 or not all(0 <= x <= 1 for x in r["click"]):
            raise ValueError("Bad click")
    with contextlib.redirect_stdout(sys.stderr):
        engine = Estimator(args.weights)
    entries = []
    for r in rows:
        path = args.manifest.parent / Path(r["input"])
        images, hashes = read_input(path, r["frames"])
        req = {key: r[key] for key in ("id", "frames", "click", "side")}
        req["sha256"] = hashes
        v = write_views(req, images, engine, args.out)
        entries.append(v)
    save(args.out / "bundle.json", entries)
    save(
        args.out / "source.json",
        dict(manifest=str(args.manifest.resolve()), items=rows, estimator=engine.info),
    )
    return dict(
        indexed=len(entries),
        out=str(args.out.resolve()),
        missing=sum(e["estimate"] is None for e in entries),
    )


def get_plan(args, model=None):
    method = args.method
    if args.trace:
        entry = json.loads(args.trace.read_bytes())
        if "decisions" in entry and method == "function":
            if "baseline" not in entry:
                raise ValueError("Function trace expected")
            entry = entry["baseline"]
        if method == "slots" and "decisions" not in entry:
            raise ValueError("Slot trace expected")
        decision = checked_plan(entry)
        if method in ("hybrid", "frozen", "grammar"):
            result = route(
                entry["question"],
                None if method == "grammar" else lambda _: decision,
                patched=method != "frozen",
            )
            return dict(
                result,
                source="replay",
                method=method,
                decoder="slots" if "decisions" in entry else "function",
            )
        return dict(
            question=entry["question"],
            status=decision[0],
            fields=decision[1],
            source="replay",
            method=method,
        )
    if args.question is not None:
        traces = []

        def call(q):
            with contextlib.redirect_stdout(sys.stderr):
                engine = model() if model else GLM(args.model)
                entry = (plan if method == "function" else predict)(engine, q)
            traces.append(entry)
            return checked_plan(entry)

        if method in ("hybrid", "frozen", "grammar"):
            result = route(
                args.question, None if method == "grammar" else call, patched=method != "frozen"
            )
        else:
            state, fields = call(args.question)
            result = dict(question=args.question, status=state, fields=fields, model_used=True)
        if traces:
            result["trace"] = traces[0]
        return dict(result, source="live", method=method)
    fields = {k: getattr(args, k) for k in DOMAIN}
    if not valid(fields):
        raise ValueError("Specify --screen U/D, --body U/D or a question")
    return dict(fields=fields, status="search", source="structured")


def search(args, model=None):
    if (args.trace or args.question is not None) and any(getattr(args, k) != "any" for k in DOMAIN):
        raise ValueError("Use either a query or filters")
    p = get_plan(args, model)
    if p["status"] != "search":
        return dict(plan=p, n_matches=0, matches=[], index_read_and_filter_s=0.0, executed=False)
    start = perf_counter()
    vs = json.loads((args.views / "bundle.json").read_bytes())
    if len({v["id"] for v in vs}) != len(vs):
        raise ValueError("Duplicate clip")
    records = [describe(v, args.min_score) for v in vs]
    rows = lookup(records, p["status"], p["fields"])
    elapsed = perf_counter() - start
    return dict(
        plan=p,
        executed=True,
        n_indexed=len(records),
        n_unavailable=sum(r["status"] != "ok" for r in records),
        n_matches=len(rows),
        matches=rows,
        views=str(args.views.resolve()),
        index_read_and_filter_s=elapsed,
    )


def main():
    ap = argparse.ArgumentParser(
        description="Index clips and search wrist displacement in image or shoulder coordinates."
    )
    sub = ap.add_subparsers(dest="mode", required=True)
    clipper = sub.add_parser(
        "clip", help="index four frames from a video or six-digit JPG directory"
    )
    clipper.add_argument("--input", type=Path, required=True)
    clipper.add_argument("--frames", type=int, nargs=4, required=True)
    clipper.add_argument("--click", type=float, nargs=2, required=True)
    clipper.add_argument("--side", choices=("left", "right"), required=True)
    clipper.add_argument("--out", type=Path, required=True)
    clipper.add_argument("--weights", type=Path, default=MODELS)
    builder = sub.add_parser("index", help="index a JSONL manifest of selected video windows")
    builder.add_argument("--manifest", type=Path, required=True)
    builder.add_argument("--out", type=Path, required=True)
    builder.add_argument("--weights", type=Path, default=MODELS)
    finder = sub.add_parser("search", help="query an existing folder with bundle.json")
    finder.add_argument(
        "--views", type=Path, required=True, help="Directory containing bundle.json"
    )
    finder.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Local GLM-4.6V-Flash directory, only needed for live model calls",
    )
    finder.add_argument(
        "--method",
        choices=("hybrid", "grammar", "frozen", "slots", "function"),
        default="hybrid",
        help="grammar stays on CPU, hybrid uses GLM for unresolved directions, frozen replays the evaluation rules",
    )
    group = finder.add_mutually_exclusive_group()
    group.add_argument(
        "--trace", type=Path, help="Replay a single saved query decision without loading GLM"
    )
    group.add_argument("--question")
    group.add_argument("--batch", type=Path, help="UTF-8 text file containing one query per line")
    for k, opts in DOMAIN.items():
        finder.add_argument("--" + k, choices=opts, default="any")
    for parser in (clipper, finder):
        parser.add_argument(
            "--min-score",
            type=float,
            default=0.0,
            help="Minimum confidence across both joints at the first and last frame",
        )
    a = ap.parse_args()
    if a.mode == "index":
        print(json.dumps(library(a), ensure_ascii=False, indent=2))
        return
    if not 0 <= a.min_score <= 1:
        raise ValueError("Score threshold must be in [0,1]")
    if a.mode == "search" and a.batch:
        engine = None

        def lazy():
            nonlocal engine
            if engine is None:
                engine = GLM(a.model)
            return engine

        for q in a.batch.read_text(encoding="utf-8-sig").splitlines():
            if q.strip():
                a.question = q
                print(json.dumps(search(a, lazy), ensure_ascii=False), flush=True)
    else:
        print(json.dumps(clip(a) if a.mode == "clip" else search(a), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
