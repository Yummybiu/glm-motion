"""Compare the function argument against two answer-box readouts on identical pixels."""
import argparse
from pathlib import Path
from time import perf_counter

from contact_track import read, require, save
from evidence_glm import Engine, IMAGE, sha, text
from lens_bridge import forward, render, task
from lens_slot import BOX
from relay_glm import PREFIX
from relay_inputs import unpack


def plain():
    return [{"role": "user", "content": [
        text("这台玩具车的后车架上有两枚相邻的横销，一处靠车头，另一处靠车尾自由端。"
             "以下是两次回装操作的预览，顺序任意。"), text("候选 A"), IMAGE, text("候选 B"), IMAGE,
        text("指定的螺母操作画面"), IMAGE,
        text("哪个回装片段与指定画面中操作的孔位相同？车可能转动。看手正在拧的螺母与白色车架的相对位置。"
             "只回答 A 或 B。")]}]


def run(model, archive, root):
    jobs, pics = unpack(archive)
    match = read(root/"match.json")
    require(match["meta"]["archive"] == sha(archive.read_bytes()) and set(jobs) == set(match["rows"]))
    engine = Engine(model)
    tok = engine.p.tokenizer
    for key in ("config", "template", "transformers", "labels", "attention", "torch", "gpu"):
        require(match["model"][key] == engine.meta[key])
    tool, direct = render(engine.p, *task()), render(engine.p, plain())
    meta = dict(parent=match["meta"], code=sha(Path(__file__).read_bytes()), box=tok.convert_tokens_to_ids(BOX))
    for s in (tool, direct):
        require(s.count("<|begin_of_image|>") == 3)
        for label, code in zip("AB", engine.ids):
            require(tok.encode(s+BOX+label, add_special_tokens=False) ==
                    tok.encode(s, add_special_tokens=False)+[meta["box"], code])
    dest = root/"answer.json"
    rec = read(dest) if dest.exists() else dict(meta=meta, model=engine.meta, rows={})
    require(rec["meta"] == meta)
    start = perf_counter()
    with engine.t.inference_mode():
        for i, (h, job) in enumerate(sorted(jobs.items())):
            if h in rec["rows"]:
                continue
            rows = []
            for flip in (False, True):
                opts = job["options"][::-1] if flip else job["options"]
                images = [pics[k] for k in [*opts, job["receipt"]]]
                ref = match["rows"][h][int(flip)]
                require(sha((tool+PREFIX).encode()) == ref["prompt"] and ref["flip"] == flip)
                row = dict(flip=flip)
                for name, s in (("forced", tool+BOX), ("start", direct), ("plain", direct+BOX)):
                    row[name] = forward(engine, s, images)
                    require(row[name]["grid"] == ref["grid"])
                require(row["plain"]["tokens"] == row["start"]["tokens"]+1)
                rows.append(row)
            rec["rows"][h] = rows
            if i % 6 == 0 or i+1 == len(jobs):
                save(dest, rec)
                print("readout", i+1, len(jobs), round(perf_counter()-start, 2), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "root"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
