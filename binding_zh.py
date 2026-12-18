"""Post-hoc Chinese labels on the same anonymous inputs, independent of GLM scores."""
import argparse
import io
import json
from pathlib import Path
from time import perf_counter
import zipfile

from PIL import Image

from binding_box import BOX
from binding_glm import question, uid, require
from evidence_glm import Engine, sha, write

METHODS = ("4", "12", "rgb", "joint")


def subset(root):
    from binding_score import choices
    from binding_views import read
    trace = {h: dict(rgb=v) for h, v in read(root/"rgb.json")["scores"].items()}
    return {h for rec in read(root/"index.json").values() for k in METHODS
            for _, h in choices(rec, trace, k).values()}


def pack(folder, batches, dest):
    items, done = {}, set()
    with zipfile.ZipFile(dest, "x") as out:
        for b in batches:
            root = folder/b
            with zipfile.ZipFile(root/"views.zip") as z:
                plan = json.loads(z.read("plan.json"))
                for h in sorted(subset(root)):
                    require(uid(plan[h]) == h and h not in items)
                    items[h] = plan[h]
                    for digest in plan[h]:
                        if digest not in done:
                            blob = z.read(digest+".png")
                            require(sha(blob) == digest)
                            out.writestr(digest+".png", blob)
                            done.add(digest)
        out.writestr("plan.json", json.dumps(items, sort_keys=True))
    print(len(items), len(done))


def zh_question(rev):
    msg = question(False)
    last = msg[0]["content"][-1]
    main, sep, _ = last["text"].partition("A=是")
    require(bool(sep))
    last["text"] = main+("只回答否或是，一个汉字。" if rev else "只回答是或否，一个汉字。")
    return msg


def run(engine, images, rev, ids):
    p, torch = engine.p, engine.t
    prompt = p.apply_chat_template(zh_question(rev), tokenize=False, enable_thinking=False,
                                   add_generation_prompt=True)+"<|begin_of_box|>"
    torch.cuda.synchronize()
    tic = perf_counter()
    x = p(text=prompt, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    n = int((x.input_ids == p.image_token_id).sum())
    require(n == 576 and int(x.input_ids[0, -1]) == BOX)
    with torch.inference_mode():
        y = engine.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=2).logits[0].float()
        top = y.argmax(dim=-1).tolist()
        margin = (y[:, ids[0]]-y[:, ids[1]]).tolist()
    torch.cuda.synchronize()
    return dict(top=top, margin=margin, visual=n, prompt=sha(prompt.encode()), seconds=perf_counter()-tic)


def infer(model, archive, out):
    engine = Engine(model)
    out.mkdir(exist_ok=True, parents=True)
    tokens = [engine.p.tokenizer.encode(x, add_special_tokens=False) for x in ("是", "否")]
    require(all(len(token) == 1 for token in tokens))
    ids = [x[0] for x in tokens]
    meta = dict(engine.meta, archive=sha(archive.read_bytes()), ids=ids, reader=sha(Path(__file__).read_bytes()),
                question=sha(Path(question.__code__.co_filename).read_bytes()))
    p = out/"engine.json"
    if p.exists():
        prior = json.loads(p.read_bytes())
        require(all(prior[k] == v for k,v in meta.items() if k not in ("load_s", "free_mib")))
    else:
        write(p, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        for i, (h, names) in enumerate(sorted(plan.items()), 1):
            require(uid(names) == h)
            dst = out/(h+".json")
            if dst.exists():
                require(json.loads(dst.read_bytes())["images"] == names)
                continue
            images = []
            for digest in names:
                data = z.read(digest+".png")
                require(sha(data) == digest)
                images.append(Image.open(io.BytesIO(data)).convert("RGB"))
            write(dst, dict(images=names, runs=[run(engine, images, rev, ids) for rev in (False, True)]))
            if i == 1 or i % 25 == 0 or i == len(plan):
                print(i, len(plan), flush=True)
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob("*.json")):
            z.write(p, p.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("pack")
    g.add_argument("folder", type=Path)
    g.add_argument("dest", type=Path)
    g.add_argument("batches", nargs="+")
    g = sub.add_parser("infer")
    for name in ("model", "archive", "out"):
        g.add_argument(name, type=Path)
    a = cli.parse_args()
    if a.cmd == "pack":
        pack(a.folder, a.batches, a.dest)
    else:
        infer(a.model, a.archive, a.out)
