"""Out-of-scope actions from existing repair windows. No updates to the wheel classifier."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
from evidence_glm import Engine, sha, write
from wheel_glm import call

LABELS = ("宽", "梁", "无")
OPTIONS = ("若正在安装或调整连接宽横板的车轮，答宽",
           "若正在安装或调整连接两根平行长梁的车轮，答梁",
           "若正在操作其他部件或看不清相关动作，答无")


def read(f):
    return json.loads(f.read_bytes())


def require(test):
    if not test:
        raise ValueError("Unexpected stress-test input or output")


def windows(times, events):
    left, right = times[1], times[3]
    require(times == [left-15, left, left+15, right, right+15, right+50])
    for anchor, group in [(left, times[:3]), (right, times[3:])]:
        if any(abs(i-anchor) <= 15 for i, _ in events) and not any(
                27 <= j <= 32 and abs(i-anchor) <= 50 for i, j in events):
            yield anchor, group


def pack(out, root, manifest):
    from procedure_audit import rows
    from wheel_views import points, center, box, render, WIDTH, HEIGHT
    lookup = {p.parent.name: p.parent for p in root.rglob("PSR_labels_with_errors.csv")}
    meta = {}
    with zipfile.ZipFile(out/"stress.zip", "x") as z, zipfile.ZipFile(out/"views.zip") as base:
        def put(data):
            digest = sha(data)
            if digest+".png" not in z.NameToInfo:
                z.writestr(digest+".png", data)
            return digest

        for source, item in read(manifest).items():
            clip = item["clip"]
            folder = lookup[clip]
            events = [(int(Path(r[0]).stem), int(r[1])) for r in rows(
                (folder/"PSR_labels_with_errors.csv").read_text(encoding="utf-8-sig"))]
            with (folder/"hands.csv").open(encoding="utf-8-sig", newline="") as fp:
                hands = {int(Path(r[0]).stem): points(r) for r in csv.reader(fp)
                         if r and int(Path(r[0]).stem) in item["times"]}
            for anchor, ts in windows(item["times"], events):
                tag = sha(f"other-v1/{clip}/{anchor}".encode())[:16]
                views = {"full": [], "hand": []}
                for t in ts:
                    raw = (folder/"rgb"/f"{t:06}.jpg").read_bytes()
                    require(sha(raw) == item["images"][f"{source}-{item['times'].index(t)+1}.jpg"])
                    rgb = Image.open(io.BytesIO(raw)).convert("RGB")
                    require(rgb.size == (WIDTH, HEIGHT))
                    for k in views:
                        buf = io.BytesIO()
                        render(rgb, box(center(hands[t])), k).save(buf, "PNG", compress_level=2)
                        views[k].append(put(buf.getvalue()))
                meta[tag] = dict(person=clip.split("_")[0], clip=clip, frames=ts, views=views, side="other")
        require(len(meta) == 17 and len({v["clip"] for v in meta.values()}) == 12)
        for tag, item in read(out/"key.json").items():
            require(item["split"] == "test")
            for h in item["views"]["hand"]:
                require(put(base.read(h+".png")) == h)
            meta[tag] = {k: item[k] for k in ("person", "clip", "side", "views")}
        require(len(meta) == 55)
        z.writestr("plan.json", json.dumps({t: v["views"]["hand"] for t, v in meta.items()}, sort_keys=True))
    write(out/"stress_key.json", meta)


def third(engine, pictures, reverse):
    p, torch = engine.p, engine.t
    orders = OPTIONS[::-1] if reverse else OPTIONS
    prompt = ("三张图对应拼装玩具车的一段操作。只判断操作者目前的动作，"
              "不要根据桌上有轮胎或之前已经装好的轮子推断。" + "。".join(orders) + "。只输出一个汉字。")
    message = [{"role": "user", "content": [{"type": "image"} for _ in pictures] +
                [{"type": "text", "text": prompt}]}]
    text = p.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text += "<|begin_of_box|>"
    ctx = p(text=text, images=pictures, return_tensors="pt")
    ctx.pop("token_type_ids", None)
    ids = [p.tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
    require(all(len(i) == 1 for i in ids) and ctx.input_ids[0, -1].item() == 151361)
    n = int((ctx.input_ids == p.image_token_id).sum())
    require(n == 432)
    with torch.inference_mode():
        scores = engine.model(**ctx.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        logits = scores[[i[0] for i in ids]].tolist()
        return dict(scores=logits, visual=n, prompt_sha=sha(text.encode()), top=int(scores.argmax()))


def infer(model, archive, dest):
    dest.mkdir(exist_ok=True)
    engine = Engine(model)
    meta = dict(engine.meta, archive=sha(archive.read_bytes()), runner=sha(Path(__file__).read_bytes()),
                binary=sha(Path(call.__code__.co_filename).read_bytes()))
    path = dest/"engine.json"
    if path.exists():
        old = read(path)
        require(all(old[k] == v for k, v in meta.items() if k not in ("load_s", "free_mib")))
    else:
        write(path, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        require(len(plan) == 55)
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
            write(path, dict(images=names, binary=binary, multiple=multiple))
            print(tag, flush=True)


def cpu(out, dev, config, safe):
    import numpy as np
    from wheel_baselines import norm, clip_features
    train = {k: v for k, v in read(dev/"key.json").items() if v["split"] == "train"}
    unseen = {k: v for k, v in read(out/"stress_key.json").items() if v["side"] == "other"}
    keys = {**train, **unseen}
    require(len(train) == 40 and len(keys) == 57)
    require(read(dev/"clip.json")["weight_hash"] == sha(safe.read_bytes()))
    by_hash, _ = clip_features([dev/"views.zip", out/"stress.zip"], keys, ["full"], config, safe)
    vectors = {t: norm(np.mean([by_hash[h] for h in r["views"]["full"]], axis=0)).astype(float)
               for t, r in keys.items()}
    scores = {}
    for t, row in unseen.items():
        def group(side):
            return np.stack([vectors[u] for u, p in train.items()
                             if p["person"] != row["person"] and p["side"] == side])
        a, b = group("front"), group("rear")
        require(len(a) == len(b) and len(a))
        scores[t] = float((vectors[t]-(a.mean(0)+b.mean(0))/2) @ (a-b).mean(0))
    write(out/"other_clip.json", scores)


def agree(values):
    if min(values) > 0:
        return "front"
    if max(values) < 0:
        return "rear"
    return "uncertain"


def action(choices):
    require(len(choices) == 2 and all(len(c) == 3 for c in choices))
    ids = [c.index(max(c)) if c.count(max(c)) == 1 else -1 for c in choices]
    if ids[0] != ids[1] or -1 in ids:
        return "uncertain"
    return ("front", "rear", "other")[ids[0]]


def score(out, dev):
    from wheel_calibrate import adjust, glm_rows
    from wheel_review import index
    base = read(dev/"key.json")
    known = read(out/"key.json")
    check = glm_rows(out, known)["hand"]
    meta = read(out/"stress_key.json")
    dest = out/"stress_results"
    engine = read(dest/"engine.json")
    actual = read(out/"outputs"/"engine.json")
    require(engine["archive"] == sha((out/"stress.zip").read_bytes()))
    require(actual["runner"] == engine["binary"] and all(engine[k] == actual[k] for k in
            ("template", "config", "model", "torch", "transformers", "attention")))
    raw, multiple = {}, {}
    for tag, item in meta.items():
        record = read(dest/(tag+".json"))
        require(record["images"] == item["views"]["hand"])
        require(len(record["binary"]) == 2 and all(
            x["visual"] == 432 for x in record["binary"] + record["multiple"]))
        raw[tag] = [x["margin"] for x in record["binary"]]
        multiple[tag] = action([x["scores"] for x in record["multiple"]])
    calibrated, _ = adjust(base, glm_rows(dev, base)["hand"], meta, raw)
    rgb = read(out/"other_clip.json")
    rgb.update({k: v["clip"] for k, v in index(out, known).items()})
    require(set(meta) == set(rgb) and len(meta) == 55 and len(check) == 38)
    results = {"matched_binary_logits": sum(raw[t] == row for t, row in check.items())}
    for kind, answers in (("structure", {t: agree(v) for t, v in calibrated.items()}),
                          ("joint", {t: agree(v+[rgb[t]]) for t, v in calibrated.items()}),
                          ("three_choices", multiple)):
        summary = {}
        for label, sides in (("wheel", ["front", "rear"]), ("other", ["other"])):
            keys = [k for k, v in meta.items() if v["side"] in sides]
            proposed = [k for k in keys if answers[k] in ("front", "rear")]
            summary[label] = dict(n=len(keys), clips=len({meta[k]["clip"] for k in keys}),
                                  proposed=len(proposed),
                                  proposals_by_clip=len({meta[k]["clip"] for k in proposed}),
                                  right_part=sum(answers[k] == meta[k]["side"] for k in proposed),
                                  answers=dict(Counter(answers[k] for k in keys)))
        results[kind] = summary
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="op", required=True)
    for fn in (pack, cpu, infer, score):
        sub = actions.add_parser(fn.__name__)
        for arg in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
            sub.add_argument(arg, type=Path)
    a = vars(cli.parse_args())
    op = a.pop("op")
    if op == "score":
        write(a["out"]/"stress_counts.json", score(**a))
    else:
        {"pack": pack, "cpu": cpu, "infer": infer}[op](**a)
