"""Post-hoc permutation audit. Replay the same choices under a cyclic rotation."""
import argparse
import json
from pathlib import Path
import zipfile

from evidence_glm import Engine, sha, write, IMAGE, text
from hole_glm import select, get, check, evaluate, BOX
from time import perf_counter


def rotate(rows):
    return [s[1:]+s[:1] for s in rows]


def match(engine, pack, anchor, x, y, mode):
    msg = [text("同一台玩具车的后车架上有两个装销孔。给出参照操作和两次候选操作。"
                "恰有一个候选与参照操作在同一孔位，另一个在别的孔。"
                "按车架的孔列、梁端和轮轴辨认手正在操作的位置。手可能只是扶着旧件，车架可能转动。"
                "请从两个候选中选出和参照操作同孔的那个。")]
    images = []
    for name, f in zip(("参照操作", "候选一", "候选二"), (anchor, x, y)):
        msg.append(text(name))
        for v in (("full", "hand") if mode == "both" else ("full",)):
            msg.extend([text("全幅画面" if v == "full" else "手部局部"), IMAGE])
            images.append(pack[f, v])
    # A and B are kept in the same slots, only the two candidates exchange places.
    msg.append(text("仅输出一个选项字母。A=候选一，B=候选二。"))
    p, torch = engine.p, engine.t
    prompt = p.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)+BOX
    check(prompt.count("<|begin_of_image|>") == len(images))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    batch = p(text=prompt, images=images, return_tensors="pt")
    batch.pop("token_type_ids", None)
    check(int(batch.input_ids[0, -1]) == p.tokenizer.convert_tokens_to_ids(BOX))
    visual = int((batch.input_ids == p.image_token_id).sum())
    batch = batch.to("cuda:0")
    with torch.inference_mode():
        z = engine.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = z[engine.ids].tolist()
        top = int(z.argmax())
    torch.cuda.synchronize()
    return dict(ab=a-b, top=top, top_ab=top in engine.ids, prompt=sha(prompt.encode()), visual=visual,
                seconds=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)


def run(model, archive, schedule, dest):
    engine = Engine(model)
    meta = dict(code=sha(Path(__file__).read_bytes()), archive=sha(archive.read_bytes()),
                reader=sha(Path(__file__).with_name("hole_glm.py").read_bytes()),
                engine=sha(Path(__file__).with_name("evidence_glm.py").read_bytes()),
                config=engine.meta["config"], template=engine.meta["template"], schedule=sha(schedule.read_bytes()))
    out = (json.loads(dest.read_bytes()) if dest.exists() else
           dict(meta=meta, model=engine.meta, tools={}, repeat={}, forced={}))
    check(out["meta"] == meta)
    with zipfile.ZipFile(archive) as z:
        tasks = json.loads(z.read("jobs.json"))
        pack = {(x, "small"): get(z, x, "small") for x in sorted({f for rows in tasks.values()
                                                                for s in rows for f in s})}
    for i, k in enumerate(sorted(tasks)):
        if k in out["tools"]:
            continue
        out["tools"][k] = select(engine, rotate(tasks[k]), pack)
        write(dest, out)
        print(i+1, len(tasks), flush=True)
    probes = json.loads(schedule.read_bytes())
    with zipfile.ZipFile(archive) as z:
        pack = {(x, m): get(z, x, m) for x in probes["centers"] for m in ("full", "hand")}
    for i, f in enumerate(probes["centers"]):
        if f not in out["repeat"]:
            out["repeat"][f] = {m: evaluate(engine, pack, f, f, m) for m in ("full", "both")}
            write(dest, out)
        print("repeat", i+1, flush=True)
    for i, (key, (a, x, y)) in enumerate(probes["triples"].items()):
        if key not in out["forced"]:
            out["forced"][key] = {m: [match(engine, pack, a, u, v, m) for u, v in ((x, y), (y, x))]
                                  for m in ("full", "both")}
            write(dest, out)
        print("forced", i+1, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "archive", "schedule", "dest"):
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
