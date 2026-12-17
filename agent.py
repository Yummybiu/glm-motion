"""One real GLM action per question, followed by a matched forced-action replay."""

import argparse
import hashlib
import io
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "models/GLM-4.6V-Flash"
VIEWS = ("full", "fixed", "follow", "mapped", "pose")
REFS = ("screen", "body")
PETITION = (
    "The pictures are low-resolution previews. Give the single letter U or D now if certain. "
    "Otherwise call inspect exactly once to get better evidence. "
    "Pick the view best suited to the reference in the question. Do not explain."
)
TOOLS = [
    dict(
        type="function",
        function=dict(
            name="inspect",
            description="Choose one observation of the same interval. full: larger original views. "
            "fixed: fixed zoom around the whole path. follow: tight moving crops. "
            "mapped: moving crops plus original window locations. pose: noisy estimates of both joint positions on the original image.",
            parameters=dict(
                type="object",
                properties={"view": dict(type="string", enum=list(VIEWS))},
                required=["view"],
            ),
        ),
    )
]
IMG = {"type": "image"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8"
    )
    os.replace(temp, path)


def question(v, ref):
    if ref not in REFS or v["side"] not in ("left", "right"):
        raise ValueError("Invalid question")
    side = v["side"]
    click = [int(round(100 * i)) for i in v["click"]]
    target = (
        "Use its vertical position in the ORIGINAL uncropped image, relative to the top edge. "
        "Do not subtract the person's motion."
        if ref == "screen"
        else f"Use its vertical position RELATIVE TO the person's own {side} shoulder. "
        "Compare wrist minus shoulder, ignoring the whole body's translation."
    )
    return (
        f"Images in chronological order. Track the person in the thin yellow box, "
        f"initially near ({click[0]}%,{click[1]}%) of the source frame. "
        f"From FIRST to LAST, does this person's anatomical {side} wrist move UP or DOWN? "
        + target
        + " U means up. D means down."
    )


def text(s):
    return {"type": "text", "text": s}


def user(q, n=2):
    return {"role": "user", "content": [IMG] * n + [text(q)]}


def parse(raw):
    s = re.sub(r"(?:<\|(?:observation|user|endoftext)\|>)\s*$", "", raw).strip()
    short = re.fullmatch(r"(?:<\|begin_of_box\|>)?([UD])(?:<\|end_of_box\|>)?[.。]?", s)
    if short and (("<|begin_of_box|>" in s) == ("<|end_of_box|>" in s)):
        return "direct", short[1]
    prefix, op, tail = s.partition("<tool_call>")
    if not op or re.search(r"<\||</?(?:arg_|tool_)", prefix):
        return "invalid", None
    m = re.fullmatch(
        r"\s*inspect\s*<arg_key>\s*view\s*</arg_key>\s*<arg_value>\s*"
        r'("[a-z]+"|[a-z]+)\s*</arg_value>\s*</tool_call>',
        tail,
    )
    if m and m[1].strip('"') in VIEWS:
        return m[1].strip('"'), None
    return "invalid", None


def load_picture(folder, rec):
    path = (folder / rec["file"]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Unexpected path")
    b = path.read_bytes()
    if sha(b) != rec["sha256"]:
        raise ValueError(f"image mismatch {path}")
    with Image.open(io.BytesIO(b)) as im:
        return im.convert("RGB")


def observation(v, action):
    if action not in VIEWS:
        raise ValueError(action)
    if action == "pose":
        m = v["estimate"]
        if m is None:
            return "Could not reliably track the two joints. Use the previews.", []
        val = lambda a: ", ".join(f"{x:.1f}" for x in a)
        return (
            "Predicted original vertical coordinates in pixels, increasing DOWN. "
            f"Wrist [first, last] = [{val(m['wrist'])}]. Shoulder [first, last] = [{val(m['shoulder'])}]. "
            f"Minimum keypoint score {m['confidence']:.2f}.",
            [],
        )
    tag = "follow" if action == "mapped" else action
    ims = v["images"][tag]
    notes = {
        "fixed": "Same stationary window and scale in both images.",
        "full": "Same full-frame view in both images.",
        "follow": "These are independently moving crops.",
        "mapped": "These are independently moving crops.",
    }
    note = notes[action]
    if action == "mapped":
        a, b = v["windows"]["follow"][0], v["windows"]["follow"][-1]
        note += (
            " For each crop y_source = top + side * normalized_y, measured down from the upper edge. "
            f"First (top,side)=({a[1]},{a[2]}), last ({b[1]},{b[2]})."
        )
    if any(v["tracks"][i]["box"] is None for i in (0, -1)):
        note += " The box is missing where detection failed."
    return note, [ims[0], ims[-1]]


def request(v, ref, action):
    q = question(v, ref)
    low = [v["images"]["full"][i] for i in (0, -1)]
    if action == "native":
        return (
            [
                {
                    "role": "user",
                    "content": [{"type": "video"}, text(q + " Reply with U or D only.")],
                }
            ],
            v["images"]["full"],
            "video",
            None,
        )
    if action == "plain":
        return [user(q + " Reply with U or D only.")], low, "normal", None
    if action == "preview":
        return [user(q + " Reply with U or D only.")], low, "low", None
    history = [user(q + " " + PETITION)]
    if action == "policy":
        return history, low, "low", TOOLS
    note, extra = observation(v, action)
    history.extend(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "inspect", "arguments": {"view": action}}}],
            },
            {"role": "tool", "content": [text(note)] + [IMG] * len(extra)},
            {"role": "user", "content": q + " Answer now. Reply only with one letter U or D."},
        ]
    )
    return history, low + extra, "low", TOOLS


class GLM:
    def __init__(self, path):
        if not Path(path).is_dir():
            raise FileNotFoundError(
                "Pass a local GLM-4.6V-Flash directory via --model or use --method grammar for offline search."
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        if sys.platform == "win32" and importlib.util.find_spec("pyarrow"):
            # Initialize Arrow before Torch on Windows when both are installed.
            importlib.import_module("pyarrow")
        import torch
        import transformers
        from transformers.video_utils import VideoMetadata

        self.video_metadata = VideoMetadata
        self.t = torch
        torch.set_num_threads(3)
        free, total = torch.cuda.mem_get_info(0)
        if free < 21300 * 2**20:
            raise RuntimeError(
                f"Insufficient free VRAM: {free//2**20} MiB. No other jobs will be stopped."
            )
        start = perf_counter()
        self.p = transformers.AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = transformers.Glm4vForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"}
        ).eval()
        opts = [self.p.tokenizer.encode(c, add_special_tokens=False) for c in ("U", "D")]
        if [len(r) for r in opts] != [1, 1]:
            raise ValueError("Expected one token per choice")
        self.ids = [a[0] for a in opts]
        torch.cuda.synchronize()
        self.meta = dict(
            gpu=torch.cuda.get_device_name(0),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            model=str(path),
            bf16=True,
            thinking=False,
            choice_ids=self.ids,
            load_s=perf_counter() - start,
            attn=self.model.config.text_config._attn_implementation,
            free_before_mib=free / 2**20,
        )

    def call(self, v, folder, ref, action):
        t = self.t
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        start = perf_counter()
        msgs, imgs, mode, tools = request(v, ref, action)
        pictures = [load_picture(folder, it) for it in imgs]
        if mode == "low":
            pictures[:2] = [im.resize((168, 168), Image.Resampling.LANCZOS) for im in pictures[:2]]
        prompt = self.p.apply_chat_template(
            msgs, tokenize=False, enable_thinking=False, add_generation_prompt=True, tools=tools
        )
        if mode == "video":
            import numpy as np

            # The source set lacks an authoritative FPS. One step per unit of normalized clip time.
            meta = self.video_metadata(
                total_num_frames=len(pictures),
                fps=1.0,
                duration=float(len(pictures)),
                frames_indices=list(range(len(pictures))),
            )
            x = self.p(
                text=prompt,
                videos=[np.stack([np.asarray(im) for im in pictures])],
                do_sample_frames=False,
                video_metadata=[meta],
                return_tensors="pt",
            )
            grid = x["video_grid_thw"].tolist()
        else:
            x = self.p(text=prompt, images=pictures, return_tensors="pt")
            grid = x["image_grid_thw"].tolist()
        x.pop("token_type_ids", None)
        ids = x["input_ids"][0]
        vis = int((ids == self.p.image_token_id).sum())
        if vis != sum(a * b * c // 4 for a, b, c in grid):
            raise ValueError("visual placeholders disagree with THW grid")
        record = dict(
            action=action,
            frames=[i["frame"] for i in imgs],
            assets=[i["file"] for i in imgs],
            grid=grid,
            visual=vis,
            n_in=len(ids),
            prompt=prompt,
            prompt_sha=sha(prompt.encode()),
            input_sha=sha(ids.numpy().tobytes()),
            n_out=1,
        )
        x = x.to("cuda:0")
        with t.inference_mode():
            if action == "policy":
                seq = self.model.generate(
                    **x, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=48
                )
                emitted = seq[0, len(ids) :].tolist()
                raw = self.p.tokenizer.decode(emitted, skip_special_tokens=False)
                choice, answer = parse(raw)
                record.update(
                    raw=raw,
                    emitted=emitted,
                    n_out=len(emitted),
                    selected=choice,
                    answer=answer,
                    hit_cap=len(emitted) == 48,
                )
            else:
                vout = self.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                ud = vout[self.ids]
                score = ud.tolist()
                best = int(vout.argmax())
                record.update(
                    logits=score,
                    answer=("U", "D")[int(ud.argmax())],
                    top_id=best,
                    top=self.p.tokenizer.decode([best]),
                    top_is_ud=best in self.ids,
                )
        t.cuda.synchronize()
        record.update(wall_s=perf_counter() - start, peak_mib=t.cuda.max_memory_allocated() / 2**20)
        return record


def run_question(engine, v, folder, ref, all_views=True):
    first = engine.call(v, folder, ref, "policy")
    chosen = first["selected"]
    calls = {"policy": first}
    if chosen in VIEWS:
        calls[chosen] = engine.call(v, folder, ref, chosen)
    if all_views:
        for key in ("preview", "plain", "native") + VIEWS:
            if key not in calls:
                calls[key] = engine.call(v, folder, ref, key)
    answer = calls[chosen]["answer"] if chosen in VIEWS else first["answer"]
    return dict(id=v["id"], ref=ref, side=v["side"], choice=chosen, answer=answer, calls=calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument(
        "--views", type=Path, required=True, help="Folder produced by motion.py clip or index"
    )
    ap.add_argument("--out", type=Path, default=HERE / "runs/dev1")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-agent", action="store_true")
    ap.add_argument("--ref", choices=REFS)
    args = ap.parse_args()
    buf = (args.views / "bundle.json").read_bytes()
    views = json.loads(buf)
    if len({v["id"] for v in views}) != len(views):
        raise ValueError("Duplicate ID")
    if args.limit:
        views = views[: args.limit]
    cfg = dict(
        code=sha(Path(__file__).read_bytes()),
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
        policy_only=args.only_agent,
        ref=args.ref,
        tools=TOOLS,
    )
    path = args.out / "contract.json"
    if path.exists() and json.loads(path.read_bytes()) != cfg:
        raise ValueError("Changed contract. Use a fresh --out")
    atomic(path, cfg)
    if not views or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", v["id"]) for v in views):
        raise ValueError("Supply non-empty views with valid clip IDs")
    jobs = [
        (v, ref, args.out / "traces" / (v["id"] + "-" + ref + ".json"))
        for v in views
        for ref in REFS
        if not args.ref or ref == args.ref
    ]
    pending = [job for job in jobs if not job[2].exists()]
    if not pending:
        print("No pending questions")
        return
    print("Loading original GLM for", len(pending), "questions", flush=True)
    engine = GLM(args.model)
    print(engine.meta, flush=True)
    slot = len(list(args.out.glob("session-*.json"))) + 1
    meta = args.out / f"session-{slot}.json"
    atomic(meta, engine.meta)
    if not args.only_agent:
        warm = [
            engine.call(pending[0][0], args.views, pending[0][1], k)
            for k in ("plain", "native", "policy", "pose")
        ]
        atomic(meta, dict(**engine.meta, warmup=warm))
    for v, ref, dest in pending:
        row = run_question(engine, v, args.views, ref, not args.only_agent)
        row.update(session=slot, contract=sha(path.read_bytes()))
        atomic(dest, row)
        print(
            row["id"],
            ref,
            row["choice"],
            row["answer"],
            round(sum(c["wall_s"] for c in row["calls"].values()), 2),
            flush=True,
        )
    print("Done", len(jobs), flush=True)


if __name__ == "__main__":
    main()
