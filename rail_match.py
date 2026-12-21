"""GLM group matching on the same fixed supports as CLIP."""
import argparse
import json
from pathlib import Path
import zipfile
from evidence_glm import Engine, IMAGE, sha, text, write
from rail_gallery import get
from rail_glm import check, BOX
from time import perf_counter
import math


def description(job, flip, mode):
    prompt = ("玩具车后车架有两个相邻的装销位。每组是同一销位的两个实例，两组销位不同。"
              "看待查操作与哪组的操作位一致。忽略操作者、背景和车身在画面里的朝向。")
    if mode != "rgb" and mode != "only":
        prompt += "黄圈是估计的操作点。"
    if mode in ("axis", "diagram", "path", "shuffle", "swap"):
        prompt += "蓝点和青点表示相邻的已知结构参照或同一梁上的参照，比较黄圈与参照的相对关系。标记可能缺失。"
    if mode in ("path", "shuffle", "swap", "only"):
        prompt += "深底轨迹是左手橙色、右手青色的运动，越亮越接近待查时刻。"
    parts, ids = [text(prompt)], []
    for i in range(2):
        parts.append(text("第一组" if i == 0 else "第二组"))
        for j, ex in enumerate(job["groups"][i ^ int(flip)]):
            parts.append(text("样例一" if j == 0 else "样例二"))
            parts.extend([IMAGE]*len(ex))
            ids.extend(ex)
    parts += [text("待查实例")]+[IMAGE]*len(job["query"])+[text("仅回答一个字母。A=第一组，B=第二组。")]
    ids.extend(job["query"])
    return parts, ids


def score_ab(engine, parts, images, flip):
    torch, p = engine.t, engine.p
    msg = [{"role": "user", "content": parts}]
    raw = p.apply_chat_template(msg, tokenize=False, enable_thinking=False, add_generation_prompt=True)+BOX
    check(raw.count("<|begin_of_image|>") == len(images) and "<think></think>" in raw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    x = p(text=raw, images=images, return_tensors="pt")
    x.pop("token_type_ids", None)
    check(int(x.input_ids[0, -1]) == p.tokenizer.convert_tokens_to_ids(BOX))
    visual = int((x.input_ids == p.image_token_id).sum())
    x = x.to("cuda:0")
    with torch.inference_mode():
        y = engine.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        a, b = y[engine.ids].tolist()
        top = int(y.argmax())
    torch.cuda.synchronize()
    check(math.isfinite(a-b))
    return dict(ab=a-b, flip=flip, top=top, top_ab=top in engine.ids, prompt=sha(raw.encode()),
                tokens=x.input_ids.shape[1], visual=visual, seconds=perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def run(model, archive, root):
    root.mkdir(parents=True, exist_ok=True)
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), config=engine.meta["config"], template=engine.meta["template"])
    for f, name in [("script", "rail_match.py"), ("ab", "rail_glm.py"), ("engine", "evidence_glm.py"),
                    ("gallery", "rail_gallery.py")]:
        meta[f] = sha(Path(__file__).with_name(name).read_bytes())
    with zipfile.ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
        imgs = {name[:-4]: get(z, name[:-4]) for name in z.namelist() if name.endswith(".png")}
        for i, (k, pack) in enumerate(sorted(jobs.items())):
            check(k == sha(json.dumps(pack, sort_keys=True).encode()))
            dest = root/(k+".json")
            if dest.exists():
                old = json.loads(dest.read_bytes())
                check(old["meta"] == meta and set(old["out"]) == set(pack))
                continue
            out = {}
            for name, job in sorted(pack.items()):
                out[name] = []
                for flip in (False, True):
                    parts, ids = description(job, flip, name)
                    out[name].append(score_ab(engine, parts, [imgs[h] for h in ids], flip))
            write(dest, dict(id=k, out=out, meta=meta, model=engine.meta))
            print("done", i+1, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "archive", "root"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.model, a.archive, a.root)
