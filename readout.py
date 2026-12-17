"""Single-request matched free decoding for all tool arms and native video."""

import argparse
import re
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from agent import GLM, DEFAULT_MODEL, HERE, REFS, VIEWS, sha, atomic, request, load_picture
from repair import generate, short_answer

ARMS = ("native",) + VIEWS


def native(engine, v, folder, ref):
    p, t = engine.p, engine.t
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = perf_counter()
    msgs, imgs, mode, tools = request(v, ref, "native")
    prompt = p.apply_chat_template(
        msgs, tokenize=False, enable_thinking=False, add_generation_prompt=True, tools=tools
    )
    pictures = [load_picture(folder, i) for i in imgs]
    meta = engine.video_metadata(
        total_num_frames=len(pictures),
        fps=1.0,
        duration=float(len(pictures)),
        frames_indices=list(range(len(pictures))),
    )
    x = p(
        text=prompt,
        videos=[np.stack([np.asarray(im) for im in pictures])],
        do_sample_frames=False,
        video_metadata=[meta],
        return_tensors="pt",
    )
    grid = x["video_grid_thw"].tolist()
    x.pop("token_type_ids", None)
    ids = x["input_ids"][0]
    vis = int((ids == p.image_token_id).sum())
    if vis != sum(a * b * c // 4 for a, b, c in grid):
        raise ValueError("Unexpected native token count")
    rec = dict(
        action="native",
        frames=[i["frame"] for i in imgs],
        assets=[i["file"] for i in imgs],
        grid=grid,
        visual=vis,
        n_in=len(ids),
        prompt=prompt,
        prompt_sha=sha(prompt.encode()),
        input_sha=sha(ids.numpy().tobytes()),
        cap=24,
    )
    with t.inference_mode():
        result = engine.model.generate(
            **x.to("cuda:0"),
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=24,
            return_dict_in_generate=True,
            output_logits=True,
        )
        out = result.sequences[0, len(ids) :].tolist()
        raw = p.tokenizer.decode(out, skip_special_tokens=False)
        score = result.logits[0][0, engine.ids].float()
        rec.update(
            raw=raw,
            emitted=out,
            n_out=len(out),
            hit_cap=len(out) == 24,
            answer=short_answer(raw),
            logits=score.tolist(),
            forced=("U", "D")[int(score.argmax())],
        )
    t.cuda.synchronize()
    rec.update(wall_s=perf_counter() - start, peak_mib=t.cuda.max_memory_allocated() / 2**20)
    return rec


def decode(engine, v, folder, ref, key):
    # Capture the original GLM output without a second decode. The hook only
    # saves two logits and the final token for each autoregressive forward.
    steps = []

    def observe(module, args, out):
        steps.append(out.logits[0, -1, engine.ids].float().detach())

    handle = engine.model.register_forward_hook(observe)
    try:
        c = (
            native(engine, v, folder, ref)
            if key == "native"
            else generate(engine, v, folder, ref, key)
        )
    finally:
        handle.remove()
    c["step_logits"] = engine.t.stack(steps).tolist()
    if len(steps) != c["n_out"] or c["logits"] != c["step_logits"][0]:
        raise ValueError("Generation steps mismatch")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument(
        "--views", type=Path, required=True, help="Folder produced by motion.py clip or index"
    )
    ap.add_argument("--out", type=Path, default=HERE / "runs/readout")
    args = ap.parse_args()
    buf = (args.views / "bundle.json").read_bytes()
    vs = json.loads(buf)
    if (
        not vs
        or len({v["id"] for v in vs}) != len(vs)
        or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", v["id"]) for v in vs)
    ):
        raise ValueError("Supply non-empty views with distinct valid clip IDs")
    cfg = dict(
        code=sha(Path(__file__).read_bytes()),
        runner=sha((HERE / "agent.py").read_bytes()),
        repair=sha((HERE / "repair.py").read_bytes()),
        protocol=sha((HERE / "reports" / "decoding.md").read_bytes()),
        arms=ARMS,
        bundle=sha(buf),
        model_files={
            s: sha((args.model / s).read_bytes())
            for s in (
                "chat_template.jinja",
                "config.json",
                "model.safetensors.index.json",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "generation_config.json",
                "tokenizer.json",
            )
        },
    )
    path = args.out / "contract.json"
    if path.exists() and json.loads(path.read_bytes()) != json.loads(json.dumps(cfg)):
        raise ValueError("Changed contract. Choose fresh output.")
    atomic(path, cfg)
    jobs = [
        (v, ref, args.out / "traces" / (v["id"] + "-" + ref + ".json")) for v in vs for ref in REFS
    ]
    pending = [job for job in jobs if not job[2].exists()]
    if not pending:
        return
    engine = GLM(args.model)
    slot = len(list(args.out.glob("session-*.json"))) + 1
    meta = args.out / f"session-{slot}.json"
    atomic(meta, engine.meta)
    print(engine.meta, flush=True)
    warm = [
        decode(engine, pending[0][0], args.views, pending[0][1], k) for k in ("native", "fixed")
    ]
    atomic(meta, dict(**engine.meta, warmup=warm))
    for v, ref, dest in pending:
        calls = {k: decode(engine, v, args.views, ref, k) for k in ARMS}
        atomic(
            dest,
            dict(
                id=v["id"],
                ref=ref,
                side=v["side"],
                calls=calls,
                session=slot,
                contract=sha(path.read_bytes()),
            ),
        )
        print(
            v["id"],
            ref,
            "".join(c["answer"] or "-" for c in calls.values()),
            round(sum(c["wall_s"] for c in calls.values()), 2),
            flush=True,
        )
    print("Done", len(jobs), flush=True)


if __name__ == "__main__":
    main()
