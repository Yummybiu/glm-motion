"""Controlled matched-template follow-up. Receives only frames.zip plus code and model."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import numpy as np

from contact_track import read, require, save
from evidence_glm import Engine, sha, text, IMAGE
from lens_probe import Taps, STAGES
from relay_glm import messages, TOOLS, PREFIX, parse
from relay_inputs import unpack


def task():
    tools, items = deepcopy(TOOLS), messages()
    tools[0]["function"]["description"] = "回看指定的螺母操作，返回当时的图。"
    tools[1]["function"]["description"] = "回看同一台车的一段回装录像。只能选一个候选。"
    items[0]["content"][0] = text("这台玩具车的后车架上有两枚相邻的横销，一处靠车头，另一处靠车尾自由端。"
                                 "以下是两次回装操作的预览，顺序任意。请先调用 inspect_source 查看指定的螺母操作，"
                                 "再调用 review_window 选择与返回画面中操作的孔位相同的回装片段。"
                                 "车可能转动。看手正在拧的螺母与白色车架的相对位置。只输出函数调用。")
    items[2]["content"][0] = text("指定的螺母操作画面")
    items[3]["content"] = "现在调用一次 review_window 选择对应的回装片段。"
    return items, tools


def question(flip):
    a, b = ("靠车头", "靠车尾自由端")[::(-1 if flip else 1)]
    return [{"role": "user", "content": [IMAGE, text(
        "玩具车白色后车架的两处相邻横销孔位，一处靠车头，另一处靠车尾自由端。"
        "图中手正在拧的螺母位于哪一处？看螺母相对车架的位置。"
        f"A 表示{a}，B 表示{b}。只回答 A 或 B。")]}]


def render(p, items, tools=None):
    return p.apply_chat_template(items, tools=tools, tokenize=False, enable_thinking=False,
                                 add_generation_prompt=True)


def forward(e, raw, pics, free=False):
    p = e.p
    x = p(text=raw, images=pics, return_tensors="pt")
    x.pop("token_type_ids", None)
    x = x.to("cuda:0")
    n = int(x.input_ids.shape[1])
    out = dict(tokens=n, prompt=sha(raw.encode()), grid=x.image_grid_thw.tolist())
    if free:
        ids = e.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                               max_new_tokens=40)[0, n:].tolist()
        decoded = p.tokenizer.decode(ids, skip_special_tokens=False)
        out.update(raw=decoded, choice=parse(decoded))
    else:
        logits = e.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = logits[e.ids].tolist()
        out.update(ab=a-b, top=int(logits.argmax()))
    return out


def run(model, archive, root):
    jobs, pics = unpack(archive)
    root.mkdir(exist_ok=True, parents=True)
    engine = Engine(model)
    e, torch = engine, engine.t
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                probe=sha(Path(__file__).with_name("lens_probe.py").read_bytes()),
                config=e.meta["config"], template=e.meta["template"])
    raw = render(e.p, *task())
    plain = [render(e.p, question(b)) for b in (False, True)]
    tok = e.p.tokenizer
    for s in [raw+PREFIX, *plain]:
        for label, ident in zip("AB", e.ids):
            require(tok.encode(s+label, add_special_tokens=False) == tok.encode(s, add_special_tokens=False)+[ident])
    start = perf_counter()
    with torch.inference_mode():
        taps = Taps(e)
        for kind, keys in [("match", sorted(jobs)), ("single", sorted(pics)), ("generate", sorted(jobs))]:
            dest = root/(kind+".json")
            rec = read(dest) if dest.is_file() else dict(meta=meta, model=e.meta, rows={})
            require(rec["meta"] == meta)
            if kind == "single":
                for hook in taps.hooks:
                    hook.remove()
            for i, h in enumerate(keys):
                if h in rec["rows"]:
                    continue
                rows = []
                for flip in (False, True):
                    if kind == "single":
                        row = forward(e, plain[int(flip)], [pics[h]])
                    else:
                        j = jobs[h]
                        opts = j["options"][::-1] if flip else j["options"]
                        images = [pics[k] for k in (*opts, j["receipt"])]
                        if kind == "generate":
                            row = forward(e, raw, images, True)
                        else:
                            row = taps.forward(images, raw+PREFIX)
                            offsets = np.cumsum([taps.h[k].shape[1] for k in STAGES])
                            v = taps.visual([None]*3)[:, 0]
                            require(offsets[-1] == v.shape[1])
                            row["cos"] = {}
                            for k, z in zip(STAGES, np.split(v.astype(float), offsets[:-1], axis=1)):
                                a, b, q = z/np.linalg.norm(z, axis=-1, keepdims=True)
                                row["cos"][k] = float(q @ (a-b))
                    row.update(flip=flip)
                    rows.append(row)
                rec["rows"][h] = rows
                if i % 8 == 0 or i == len(keys)-1:
                    save(dest, rec)
                    print(kind, i+1, len(keys), round(perf_counter()-start, 2), flush=True)
            save(dest, rec)
    print("done", round(perf_counter()-start, 2), torch.cuda.max_memory_allocated()/2**20, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "root"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
