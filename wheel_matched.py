"""Same-recording out-of-scope control with an independent wheel eligibility question."""
import argparse
from collections import Counter
import csv
import io
from pathlib import Path
import json
import time
import zipfile

from PIL import Image
from evidence_glm import Engine, sha, write
from wheel_glm import call
from wheel_stress import read, require, third, action, agree

SCOPE = ("a person attaching or adjusting a black wheel or its axle on a toy car",
         "a person working on a different part of the toy car such as a bracket or the chassis")
CHOICES = ("正在操作黑色轮胎或与它相连的轮轴，答是", "正在操作其他部件或看不清，答否")


def distractor(events):
    wheel = [t for t, j in events if 27 <= j <= 32]
    require(bool(wheel))
    return max(t for t, j in events if 0 <= j < 27 and j % 3 != 2 and all(abs(t-u) > 50 for u in wheel))


def pack(out, root):
    from procedure_audit import rows
    from wheel_views import points, center, box, render, WIDTH, HEIGHT, OFFSETS
    lookup = {p.parent.name: p.parent for p in root.rglob("PSR_labels_with_errors.csv")}
    known = read(out/"key.json")
    require(len(known) == 38 and all(v["split"] == "test" for v in known.values()))
    meta = {t: {k: v[k] for k in ("person", "clip", "side", "views", "time")} for t, v in known.items()}
    with zipfile.ZipFile(out/"matched.zip", "x") as z, zipfile.ZipFile(out/"views.zip") as base:
        def put(blob):
            digest = sha(blob)
            if digest+".png" not in z.NameToInfo:
                z.writestr(digest+".png", blob)
            return digest

        for v in known.values():
            for mode in ("hand", "full"):
                for h in v["views"][mode]:
                    require(put(base.read(h+".png")) == h)
        for clip in sorted({v["clip"] for v in known.values()}):
            folder = lookup[clip]
            rows_in_file = rows((folder/"PSR_labels_with_errors.csv").read_text(encoding="utf-8-sig"))
            t = distractor([(int(Path(r[0]).stem), int(r[1])) for r in rows_in_file])
            frames = [t+d for d in OFFSETS]
            with (folder/"hands.csv").open(encoding="utf-8-sig", newline="") as fp:
                hands = {int(Path(r[0]).stem): points(r) for r in csv.reader(fp)
                         if r and int(Path(r[0]).stem) in frames}
            tag = sha(f"distractor-v1/{clip}/{t}".encode())[:16]
            views, refs = {"full": [], "hand": []}, []
            for i in frames:
                raw = (folder/"rgb"/f"{i:06}.jpg").read_bytes()
                rgb = Image.open(io.BytesIO(raw)).convert("RGB")
                require(rgb.size == (WIDTH, HEIGHT))
                loc = center(hands[i])
                roi = box(loc)
                refs.append(dict(frame=i, image_sha=sha(raw), bounds=roi, fallback=loc is None))
                for mode in views:
                    buf = io.BytesIO()
                    render(rgb, roi, mode).save(buf, "PNG", compress_level=2)
                    views[mode].append(put(buf.getvalue()))
            meta[tag] = dict(person=clip.split("_")[0], clip=clip, time=t, frames=refs, views=views, side="other")
        require(len(meta) == 57)
        z.writestr("plan.json", json.dumps({t: v["views"]["hand"] for t, v in meta.items()}, sort_keys=True))
    write(out/"matched_key.json", meta)


def scope(engine, pictures, rev):
    p, torch = engine.p, engine.t
    options = CHOICES[::-1] if rev else CHOICES
    prompt = ("三张图按时间顺序记录同一辆拼装玩具车。判断操作者此刻是否正在安装或调整车轮。"
              "只判断手中动作，忽略桌面散件、图纸及已经装好的其他轮子。" + "。".join(options) + "。只回答一个字。")
    msg = [{"role": "user", "content": [{"type": "image"} for _ in pictures]+[{"type": "text", "text": prompt}]}]
    text = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text += "<|begin_of_box|>"
    torch.cuda.synchronize()
    start = time.perf_counter()
    ctx = p(text=text, images=pictures, return_tensors="pt")
    ctx.pop("token_type_ids", None)
    ids = [p.tokenizer.encode(c, add_special_tokens=False) for c in ("是", "否")]
    require(all(len(i) == 1 for i in ids) and ctx.input_ids[0, -1].item() == 151361)
    n = int((ctx.input_ids == p.image_token_id).sum())
    require(n == 432)
    with torch.inference_mode():
        logits = engine.model(**ctx.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = logits[[i[0] for i in ids]].tolist()
        return dict(margin=a-b, visual=n, prompt_sha=sha(text.encode()), top=int(logits.argmax()),
                    ids=[i[0] for i in ids], seconds=time.perf_counter()-start)


def infer(model, archive, dest):
    dest.mkdir(exist_ok=True)
    engine = Engine(model)
    meta = dict(engine.meta, archive=sha(archive.read_bytes()), runner=sha(Path(__file__).read_bytes()),
                binary=sha(Path(call.__code__.co_filename).read_bytes()),
                triple=sha(Path(third.__code__.co_filename).read_bytes()))
    path = dest/"engine.json"
    if path.exists():
        old = read(path)
        require(all(old[k] == v for k, v in meta.items() if k not in ("load_s", "free_mib")))
    else:
        write(path, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        require(len(plan) == 57)
        for tag, names in sorted(plan.items()):
            require(len(tag) == 16 and all(c in "0123456789abcdef" for c in tag) and len(names) == 3)
            path = dest/(tag+".json")
            if path.exists():
                require(read(path)["images"] == names)
                continue
            pictures = []
            for h in names:
                data = z.read(h+".png")
                require(sha(data) == h)
                pictures.append(Image.open(io.BytesIO(data)).convert("RGB"))
            binary = [call(engine, pictures, "binary", rev) for rev in (False, True)]
            multiple = [third(engine, pictures, rev) for rev in (False, True)]
            gate = [scope(engine, pictures, rev) for rev in (False, True)]
            write(path, dict(images=names, binary=binary, multiple=multiple, scope=gate))
            print(tag, flush=True)


def cpu(out, dev, config, safe):
    import numpy as np
    from wheel_baselines import norm, clip_features, ENGLISH
    train = {k: v for k, v in read(dev/"key.json").items() if v["split"] == "train"}
    matched = read(out/"matched_key.json")
    keys = {**train, **matched}
    require(len(train) == 40 and len(keys) == 97 and not (
            {v["person"] for v in train.values()} & {v["person"] for v in matched.values()}))
    require(read(dev/"clip.json")["weight_hash"] == sha(safe.read_bytes()))
    by_hash, labels = clip_features([dev/"views.zip", out/"matched.zip"], keys, ["full", "hand"],
                                    config, safe, ENGLISH + SCOPE)
    def vector(t, mode):
        return norm(np.mean([by_hash[h] for h in keys[t]["views"][mode]], axis=0))

    a, b = [np.stack([vector(k, "full") for k in train if train[k]["side"] == side]).astype(float)
            for side in ("front", "rear")]
    require(a.shape[0] == b.shape[0] == 20)
    scores = {}
    with zipfile.ZipFile(out/"matched.zip") as z:
        for t, row in matched.items():
            dark = []
            for h in row["views"]["hand"]:
                with Image.open(io.BytesIO(z.read(h+".png"))) as im:
                    dark.append((np.array(im.convert("L")) < 60).mean())
            v = vector(t, "hand")
            scores[t] = dict(rgb=float((vector(t, "full").astype(float)-(a.mean(0)+b.mean(0))/2) @ (a-b).mean(0)),
                             local=float(v @ (labels[0]-labels[1])),
                             clip_scope=float(v @ (labels[2]-labels[3])), dark=float(np.mean(dark)))
    write(out/"matched_clip.json", scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="op", required=True)
    for fn in (pack, cpu, infer):
        sub = actions.add_parser(fn.__name__)
        for arg in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
            sub.add_argument(arg, type=Path)
    args = vars(cli.parse_args())
    {"pack": pack, "cpu": cpu, "infer": infer}[args.pop("op")](**args)
