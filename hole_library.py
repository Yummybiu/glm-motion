"""Post-hoc leave-person-out matched reference cards. Each query is scored once per order."""
import argparse
import json
from io import BytesIO
from pathlib import Path
import zipfile
from statistics import mean
import numpy as np
from PIL import Image

from evidence_glm import Engine, IMAGE, sha, text, write
from hole_glm import check


def cards(data, vectors):
    frames, entries = data["cases"], data["entries"]
    events = {}
    for row in frames.values():
        for t, f, j in zip(row["times"], row["frames"], row["mounts"]):
            best = max((1, 0, 2), key=lambda i: entries[f[i]]["quality"])
            event = (row["rec"].split("_")[0], j, f[best], row["rec"], t)
            check(events.setdefault(f[1], event) == event)
    def vec(t):
        return np.concatenate([vectors[t+"hand"], vectors[t+"full"]])/np.sqrt(2.)
    queue, refs = {}, {}
    for atom, (person, place, target, name, t) in events.items():
        groups, scores = [], []
        for label in (5, 6):
            pool = [(float(vec(target)@vec(other)), other) for other, (owner, j, *_) in events.items()
                    if owner != person and j == label]
            neighbors = sorted(pool, reverse=True)[:3]
            check(len(neighbors) == 3)
            scores.append(mean(v for v, _ in neighbors))
            groups.append(sorted(k for _, k in neighbors))
        first_is_five = groups[0] < groups[1]
        groups.sort()
        alias = sha(("".join(sum(groups, []))+target).encode())
        check(alias not in queue and target not in sum(groups, []))
        queue[alias] = [target, *groups]
        refs[alias] = dict(event=atom, first_is_five=first_is_five, mount=place,
                           cosine=scores[0]-scores[1], operator=person, recording=name, time=t)
    return queue, refs


def plan(root):
    data = json.loads((root/"key.json").read_bytes())
    with np.load(root/"features.npz", allow_pickle=False) as f:
        queue, _ = cards(data, dict(f))
    write(root/"library.json", queue)


def reader(engine, pack, query, group1, group2, reverse):
    order = (group2, group1) if reverse else (group1, group2)
    body = [text("玩具车的后车架有两个不同的安装孔。下面给出两组参考，每组有三个装销实例。"
                 "同组都在同一个孔操作，两组对应不同的孔。参考和待判断实例都成对提供全图及自动裁剪的局部。"
                 "比较手正在装的那一枚与车架端点、孔列和轮轴的相对位置。忽略桌面、手的左右和车架旋转。"
                 "待判断的实例与哪组参考在同一个孔操作？")]
    images = []
    for name, group in (("第一组", order[0]), ("第二组", order[1]), ("待判断的实例", [query])):
        body.append(text(name))
        for k in group:
            body.extend([text("全图"), IMAGE, text("局部"), IMAGE])
            images.extend(pack[k])
    # Use the exact same GLM readout as the forced comparison, with fixed group letters.
    return group_scores(engine, body, images, reverse)


def group_scores(engine, content, images, reverse):
    from time import perf_counter
    from hole_glm import BOX
    content.append(text("仅回答一个选项字母。A=第一组，B=第二组。"))
    p, torch = engine.p, engine.t
    raw = p.apply_chat_template([{"role":"user", "content":content}], tokenize=False,
                                enable_thinking=False, add_generation_prompt=True)+BOX
    check(raw.count("<|begin_of_image|>") == len(images) == 14)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    x = p(text=raw, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    check(int(x.input_ids[0, -1]) == p.tokenizer.convert_tokens_to_ids(BOX))
    n = int((x.input_ids == p.image_token_id).sum())
    x = x.to("cuda:0")
    with torch.inference_mode():
        z = engine.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = z[engine.ids].tolist()
        best = int(z.argmax())
    torch.cuda.synchronize()
    return dict(reverse=reverse, ab=a-b, top_ab=best in engine.ids, top=best, visual=n,
                seconds=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                prompt=sha(raw.encode()))


def launch(model, archive, schedule, dest):
    engine = Engine(model)
    meta = dict(code=sha(Path(__file__).read_bytes()), engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()),
                reader=sha(Path(__file__).with_name("hole_glm.py").read_bytes()),
                archive=sha(archive.read_bytes()), plan=sha(schedule.read_bytes()), config=engine.meta["config"],
                template=engine.meta["template"])
    out = (json.loads(dest.read_bytes()) if dest.exists() else dict(meta=meta, model=engine.meta, rows={}))
    check(meta == out["meta"])
    jobs = json.loads(schedule.read_bytes())
    keys = sorted({t for q, a, b in jobs.values() for t in [q]+a+b})
    pack = {}
    with zipfile.ZipFile(archive) as z:
        for key in keys:
            images = []
            for suffix in (".png", "-local.png"):
                raw = z.read(key+suffix)
                check(suffix != ".png" or sha(raw) == key)
                with Image.open(BytesIO(raw)) as im:
                    images.append(im.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS))
            pack[key] = images
    for i, (k, args) in enumerate(sorted(jobs.items())):
        if k not in out["rows"]:
            out["rows"][k] = [reader(engine, pack, *args, reverse) for reverse in (False, True)]
            write(dest, out)
        print(i+1, len(jobs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="task", required=True)
    tasks.add_parser("plan").add_argument("root", type=Path)
    run = tasks.add_parser("run")
    for param in ("model", "archive", "schedule", "dest"):
        run.add_argument(param, type=Path)
    args = vars(cli.parse_args())
    (plan if args.pop("task") == "plan" else launch)(**args)
