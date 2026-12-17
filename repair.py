"""Independent native decoding audit. No access to annotation files or first-pass predictions."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from agent import (
    DEFAULT_MODEL,
    HERE,
    REFS,
    VIEWS,
    GLM,
    Image,
    atomic,
    load_picture,
    parse,
    request,
    sha,
)


def short_answer(s):
    s = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>)\s*$", "", s).strip()
    m = re.fullmatch(r"(?:<\|begin_of_box\|>\s*([UD])\s*<\|end_of_box\|>|([UD]))[.。]?", s)
    return (m[1] or m[2]) if m else None


def generate(engine, v, folder, ref, action):
    t = engine.t
    p = engine.p
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = perf_counter()
    msgs, imgs, mode, tools = request(v, ref, action)
    pics = [load_picture(folder, it) for it in imgs]
    assert mode == "low"
    pics[:2] = [im.resize((168, 168), Image.Resampling.LANCZOS) for im in pics[:2]]
    prompt = p.apply_chat_template(
        msgs, tokenize=False, enable_thinking=False, add_generation_prompt=True, tools=tools
    )
    x = p(text=prompt, images=pics, return_tensors="pt")
    x.pop("token_type_ids", None)
    ids = x.input_ids[0]
    grid = x.image_grid_thw.tolist()
    vis = int((ids == p.image_token_id).sum())
    assert vis == sum(a * b * c // 4 for a, b, c in grid)
    cap = 112 if action == "policy" else 24
    rec = dict(
        action=action,
        frames=[i["frame"] for i in imgs],
        assets=[i["file"] for i in imgs],
        grid=grid,
        visual=vis,
        n_in=len(ids),
        prompt=prompt,
        prompt_sha=sha(prompt.encode()),
        input_sha=sha(ids.numpy().tobytes()),
        cap=cap,
    )
    with t.inference_mode():
        res = engine.model.generate(
            **x.to("cuda:0"),
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=cap,
            return_dict_in_generate=True,
            output_logits=(action != "policy"),
        )
        out = res.sequences[0, len(ids) :].tolist()
        s = p.tokenizer.decode(out, skip_special_tokens=False)
        rec.update(raw=s, emitted=out, n_out=len(out), hit_cap=len(out) == cap)
        if action == "policy":
            rec["selected"], rec["answer"] = parse(s)
        else:
            score = res.logits[0][0, engine.ids].float()
            rec.update(
                answer=short_answer(s),
                logits=score.tolist(),
                forced=("U", "D")[int(score.argmax())],
            )
    t.cuda.synchronize()
    rec.update(wall_s=perf_counter() - start, peak_mib=t.cuda.max_memory_allocated() / 2**20)
    return rec


def one(engine, v, folder, ref):
    p = generate(engine, v, folder, ref, "policy")
    calls = {"policy": p}
    a = p["selected"]
    answer = forced = p["answer"]
    if a in VIEWS:
        read = generate(engine, v, folder, ref, a)
        calls[a] = read
        answer = read["answer"]
        forced = read["forced"]
    return dict(
        id=v["id"], ref=ref, side=v["side"], choice=a, answer=answer, forced=forced, calls=calls
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument(
        "--views", type=Path, required=True, help="Folder produced by motion.py clip or index"
    )
    ap.add_argument("--out", type=Path, default=HERE / "runs/repair")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    buf = (args.views / "bundle.json").read_bytes()
    vs = json.loads(buf)
    cfg = dict(
        code=sha(Path(__file__).read_bytes()),
        runner=sha((HERE / "agent.py").read_bytes()),
        protocol=sha((HERE / "reports" / "decoding.md").read_bytes()),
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
    if path.exists() and json.loads(path.read_bytes()) != cfg:
        raise ValueError("Changed contract, choose a new output folder")
    atomic(path, cfg)
    if (
        not vs
        or len({v["id"] for v in vs}) != len(vs)
        or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", v["id"]) for v in vs)
    ):
        raise ValueError("Supply non-empty views with distinct valid clip IDs")
    jobs = [
        (v, ref, args.out / "traces" / (v["id"] + "-" + ref + ".json"))
        for v in vs[: args.limit]
        for ref in REFS
    ]
    pending = [j for j in jobs if not j[2].exists()]
    if not pending:
        return
    print("Loading", len(pending), flush=True)
    engine = GLM(args.model)
    slot = len(list(args.out.glob("session-*.json"))) + 1
    meta = args.out / f"session-{slot}.json"
    atomic(meta, engine.meta)
    print(engine.meta, flush=True)
    atomic(meta, dict(**engine.meta, warmup=one(engine, vs[-1], args.views, "screen")))
    for v, ref, dest in pending:
        r = one(engine, v, args.views, ref)
        r.update(session=slot, contract=sha(path.read_bytes()))
        atomic(dest, r)
        print(
            r["id"],
            ref,
            r["choice"],
            r["answer"],
            r["forced"],
            r["calls"]["policy"]["n_out"],
            round(sum(c["wall_s"] for c in r["calls"].values()), 2),
            flush=True,
        )
    print("Done", len(jobs), flush=True)


if __name__ == "__main__":
    main()
