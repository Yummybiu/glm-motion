"""Secondary check. Keep the first generation, adapt parsing and replay the tool turn."""
import argparse
import io
import json
from pathlib import Path
import re
from time import perf_counter
import zipfile

from PIL import Image

import evidence_glm as frozen
from evidence_glm import BASE, Engine, SMALL, SHAPE, parse_tool, policy, reader, sha, write

REVERSE = (3, 2, 1, 6, 5, 4)


def compatible(raw):
    prefix, marker, args = raw.partition("<tool_call>")
    if not marker or "<" in prefix or ">" in prefix:
        return None
    return parse_tool(marker+args)


def remap(pair):
    return tuple(REVERSE[i-1] for i in pair) if pair else BASE


def letter(raw):
    clean = re.sub(r"(?:<\|observation\|>|<\|user\|>|<\|endoftext\|>)\s*$", "", raw).strip()
    match = re.fullmatch(r"(?:([AB])|<\|begin_of_box\|>\s*([AB])\s*<\|end_of_box\|>)", clean)
    return (match[1] or match[2]) if match else None


def generate(engine, messages, images, native):
    torch = engine.t
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    prompt = engine.p.apply_chat_template(messages, tools=frozen.TOOLS if native else None,
                                           tokenize=False, enable_thinking=False, add_generation_prompt=True)
    x = engine.p(text=prompt, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    n = x.input_ids.shape[1]
    visual = int((x.input_ids == engine.p.image_token_id).sum())
    with torch.inference_mode():
        out = engine.model.generate(**x.to("cuda:0"), do_sample=False, num_beams=1, use_cache=True,
                                    max_new_tokens=8, return_dict_in_generate=True, output_logits=True)
        ids = out.sequences[0, n:].tolist()
        raw = engine.p.tokenizer.decode(ids, skip_special_tokens=False)
        gap = None
        if raw.startswith("<|begin_of_box|>") and len(ids) > 1:
            a, b = out.logits[1][0, engine.ids].float().tolist()
            gap = a - b
    torch.cuda.synchronize()
    return dict(raw=raw, ids=ids, decoded=letter(raw), post_box=gap, seconds=perf_counter()-start,
                prompt_sha=sha(prompt.encode()), tokens=n, visual=visual, peak_mib=torch.cuda.max_memory_allocated()/2**20)


def schedule(directory):
    """Export only the anonymous frame numbers of conventional policies."""
    cases = json.loads((directory/"cases.json").read_bytes())
    plan = {k: sorted({tuple(v["choices"][s]) for s in ("fixed", "delayed", "center", "object_hand")})
            for k, v in cases.items()}
    write(directory/"schedule.json", plan)


def replay(engine, folder, previous, archive):
    digest = sha(Path(frozen.__file__).read_bytes())
    folder.mkdir(parents=True, exist_ok=True)
    schedule_data = archive.with_name("schedule.json").read_bytes()
    plan = json.loads(schedule_data)
    engine_meta = dict(engine.meta, runner=digest, replay=sha(Path(__file__).read_bytes()), schedule=sha(schedule_data),
                       archive=sha(archive.read_bytes()))
    metadata = folder/"replay-meta.json"
    if metadata.exists():
        old = json.loads(metadata.read_bytes())
        if any(old[k] != v for k, v in engine_meta.items() if k not in ("load_s", "free_mib")):
            raise ValueError("Replay conditions changed")
    else:
        write(metadata, engine_meta)
    gray = folder/"gray.json"
    if not gray.exists():
        result = engine.call(policy(range(6)), [Image.new("RGB", SMALL, (127,)*3) for _ in range(6)], "tool")
        write(gray, result)
        print("gray", compatible(result["raw"]), flush=True)
    with zipfile.ZipFile(archive) as z:
        for tag, files in sorted(json.loads(z.read("manifest.json")).items()):
            if not re.fullmatch("[a-f0-9]{12}", tag):
                raise ValueError("Unexpected name")
            raw = (previous/(tag+".json")).read_bytes()
            job = json.loads(raw)
            if not job.get("complete") or job["identity"] != dict(
                    images=files, runner=digest, config=engine.meta["config"], template=engine.meta["template"]):
                raise ValueError("Invalid parent trace")
            dst = folder/(tag+".json")
            if dst.exists():
                if json.loads(dst.read_bytes())["parent"] != sha(raw):
                    raise ValueError("Parent changed")
                continue
            action = job["runs"]["choose"]["raw"]
            args = compatible(action)
            pair = args or BASE
            suffix = action.partition("<tool_call>")[0].strip() if args else ""
            rgb = []
            for i in range(1, 7):
                name = f"{tag}-{i}.jpg"
                buf = z.read(name)
                if sha(buf) != files[name]:
                    raise ValueError("Frame mismatch")
                rgb.append(Image.open(io.BytesIO(buf)).convert("RGB"))
            low = [im.resize(SMALL, Image.Resampling.LANCZOS) for im in rgb]
            high = [rgb[j-1].resize(SHAPE, Image.Resampling.LANCZOS) for j in pair]
            output = dict(parent=sha(raw), valid=args is not None, pair=pair)
            for kind in (["only", "native"] if args else ["only"]):
                decisions = []
                for flip in (False, True):
                    msg = reader(kind, flip, pair)
                    if kind == "native":
                        msg[1]["content"] = suffix
                    decisions.append(engine.call(msg, high if kind == "only" else low+high, kind))
                score = (decisions[0]["ab"] - decisions[1]["ab"])/2
                output[kind] = dict(decisions=decisions, score=score, pred=score > 0)
            targets = {tuple(p) for p in plan[tag]} | {pair, remap(compatible(job["runs"]["reverse"]["raw"]))}
            if not targets <= set(frozen.PAIRS):
                raise ValueError("Out-of-range pair")
            modes = [("preview", "preview", None), ("fixed_only", "only", BASE)]
            modes += [("pair%d%d" % key, "pair", key) for key in sorted(targets)]
            if args:
                modes.append(("native", "native", pair))
            output["generated"] = {}
            for key, kind, choice in modes:
                pics = [] if kind == "only" else low.copy()
                if choice:
                    pics.extend(rgb[j-1].resize(SHAPE, Image.Resampling.LANCZOS) for j in choice)
                calls = []
                for flip in (False, True):
                    msg = reader(kind, flip, choice)
                    if kind == "native":
                        msg[1]["content"] = suffix
                    row = generate(engine, msg, pics, kind == "native")
                    source = output["native"] if kind == "native" else job["runs"][key]
                    if row["prompt_sha"] != source["decisions"][int(flip)]["prompt_sha"]:
                        raise RuntimeError("Prompt changed")
                    calls.append(row)
                output["generated"][key] = calls
            write(dst, output)
            print(tag, args, repr(output["generated"]["preview"][0]["raw"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "archive", "previous", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    replay(Engine(args.model), args.output, args.previous, args.archive)
