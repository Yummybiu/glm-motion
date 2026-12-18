"""Choose the currently manipulated fastener from a shared set. No labels at inference."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from contact_track import STEPS, DEV, automatic, frame, index, pink, read, require, save
from evidence_glm import IMAGE, Engine, sha, text

FEATURES = ("hand", "ring", "fingers")
TASK = ("两张连续作业图里，操作者正在拧紧玩具车上的一枚粉色紧固件。"
        "第一张是稍早的动作，第二张是当前全图。")
INSTRUCTION = ("后面是从第二张图裁出的候选。四条青色短线正中间才是该候选的中心。"
               "结合手的动作和当前夹捏处，找出正在被操作的那一枚，排除手仅扶住的其他件。")
END = "只回答最可能的候选编号，输出一个数字，不解释。"


def word(raw, n):
    s = re.sub(r"<\|(?:begin_of_box|end_of_box|user|observation|endoftext)\|>", "", raw)
    m = re.fullmatch(r"\s*([1-9])[。.]?\s*", s)
    if m and int(m[1]) <= n:
        return int(m[1])-1


def patch(image, xy):
    from contact_views import crop
    out = crop(image, xy)
    draw = ImageDraw.Draw(out)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        draw.line((112+dx*21, 112+dy*21, 112+dx*33, 112+dy*33), fill=(0, 255, 255), width=3)
    return out


def hand_xy(row):
    a = np.array(row[1:], float).reshape(-1, 2)
    ok = np.isfinite(a).all(axis=1) & (a != 0).any(axis=1) & (a >= 0).all(axis=1)
    return .35*a[ok & (a < (1280, 720)).all(axis=1)]


def proposals(im, hands, points):
    import cv2
    from contact_anchor import skin, fraction
    ref, nearest, known, found = automatic(im, hands)
    n, _, stats, centers = cv2.connectedComponentsWithStats(pink(im).astype(np.uint8))
    flesh = skin(im)
    candidates = []
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        xy = centers[i]
        d = float(np.linalg.norm(xy-ref))
        if not (12 <= area <= 720 and max(w, h) <= 44 and d < (95 if known else 140)):
            continue
        near, far = fraction(flesh, xy, 3, 14), fraction(flesh, xy, 14, 28)
        density = float(np.exp(-np.square(points-xy).sum(axis=1)/(2*18**2)).sum())
        candidates.append(dict(xy=xy.tolist(), hand=-d, ring=2*near+far-d/200, fingers=density-d/200))
    require(found == bool(candidates))
    if candidates:
        require(np.allclose(max(candidates, key=lambda x: x["hand"])["xy"], nearest))
    return candidates


def build(bank, root, dest):
    mapping, plan, seen = {}, {}, set()
    with zipfile.ZipFile(dest, "x") as z:
        def emit(image):
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            raw = buf.getvalue()
            h = sha(raw)
            if h not in seen:
                z.writestr(h+".png", raw)
                seen.add(h)
            return h
        for k, rec in index(bank).items():
            with (root/(k+"_main_0_1")/"hands.csv").open(encoding="utf-8-sig", newline="") as f:
                hands = {int(Path(r[0]).stem): r for r in csv.reader(f) if r and Path(r[0]).stem.isdigit()}
            for step in STEPS:
                t1, t2 = rec["events"][step]["times"]["A"]
                require(t2 == rec["spans"][step]["end"]-4 and t1 < t2)
                prev, _ = frame(root, k, t1, rec)
                curr, h = frame(root, k, t2, rec)
                choices = proposals(curr, rec["pictures"][str(t2)]["hands"], hand_xy(hands[t2]))
                require(1 <= len(choices) <= 9)
                for c in choices:
                    c["image"] = emit(patch(curr, c["xy"]))
                # Deterministic order, independent of proximity, class, query and outcome.
                choices.sort(key=lambda c: sha((h+c["image"]).encode()))
                images = [emit(Image.fromarray(prev)), emit(Image.fromarray(curr))]+[c["image"] for c in choices]
                uid = sha("".join(images).encode())
                require(uid not in plan)
                plan[uid] = images
                mapping[k+"_"+step] = dict(choices=choices, uid=uid)
        z.writestr("plan.json", json.dumps(plan, sort_keys=True))
    save(dest.with_suffix(".json"), dict(entries=mapping, archive=sha(dest.read_bytes())))
    print(len(mapping), len(seen), flush=True)


def choose(engine, images):
    p, torch = engine.p, engine.t
    content = [text(TASK), IMAGE, IMAGE, text(INSTRUCTION)]
    for j in range(1, len(images)-1):
        content.extend((text("候选"+str(j)), IMAGE))
    content.append(text(END))
    prompt = p.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    torch.cuda.synchronize()
    start = perf_counter()
    x = p(text=prompt, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    require(len(x.image_grid_thw) == len(images))
    x = x.to("cuda:0")
    n = int((x.input_ids == p.image_token_id).sum())
    size = x.input_ids.shape[-1]
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                    max_new_tokens=8)[0, size:].tolist()
        raw = p.tokenizer.decode(ids, skip_special_tokens=False)
    torch.cuda.synchronize()
    return dict(raw=raw, vote=word(raw, len(images)-2), tokens=size, visual=n,
                prompt=sha(prompt.encode()), seconds=perf_counter()-start)


def run(model, archive, dest):
    engine = Engine(model)
    out = dict(meta=engine.meta, code=sha(Path(__file__).read_bytes()), archive=sha(archive.read_bytes()), rows={})
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        for uid, names in sorted(plan.items()):
            images = []
            require(uid == sha("".join(names).encode()))
            for name in names:
                raw = z.read(name+".png")
                require(sha(raw) == name)
                images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            out["rows"][uid] = [choose(engine, images), choose(engine, images[:2]+images[2:][::-1])]
            if len(out["rows"]) % 10 == 0:
                print(len(out["rows"]), flush=True)
                save(dest, out)
    save(dest, out)
    print(len(out["rows"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    for name, op, keys in (("build", build, ("bank", "root", "dest")), ("run", run, ("model", "archive", "dest"))):
        cmd = sub.add_parser(name)
        cmd.set_defaults(op=op)
        for key in keys:
            cmd.add_argument(key, type=Path)
    args = vars(cli.parse_args())
    args.pop("op")(**args)
