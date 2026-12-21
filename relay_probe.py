"""Post-hoc interface checks. Never run the labelled test in the blind routing process."""
from pathlib import Path
import argparse
from time import perf_counter

from contact_track import require, read, save
from evidence_glm import Engine, IMAGE, sha, text
from rail_match import score_ab
from relay_glm import messages, TOOLS, parse
from relay_inputs import unpack

QA = [text("这台玩具车后车架上有两枚相邻的横销。下面是手松螺母的操作。"), IMAGE,
      text("随后两次回装操作中，哪一次手正在拧同一个孔位的螺母？车架可能转动，按相对于车头和后梁的位置判断。"
           "不用判断零件身份。候选 A"), IMAGE, text("候选 B"), IMAGE, text("只答 A 或 B。")]


def known_messages(labels, flip, wrong):
    slots = ["前位", "后位"]
    a, b = labels["options"][::-1] if flip else labels["options"]
    target = labels["source"] ^ int(wrong)
    msg = messages()
    msg[0]["content"][1] = text("候选 A 经核验为"+slots[a])
    msg[0]["content"][3] = text("候选 B 经核验为"+slots[b])
    msg[2]["content"].append(text("本次操作位置经核验为"+slots[target]+"。"))
    msg[3]["content"] = "已核验的位置为准。现在调用一次 review_window 选择回装到该位置的片段。"
    return msg


def answer(engine, msg, pics, flip):
    p, torch = engine.p, engine.t
    raw = p.apply_chat_template(msg, tools=TOOLS, tokenize=False, enable_thinking=False, add_generation_prompt=True)
    require(raw.count("<|begin_of_image|>") == 3 and "<think></think>" in raw)
    torch.cuda.synchronize()
    start = perf_counter()
    x = p(text=raw, images=pics, return_tensors="pt")
    x.pop("token_type_ids", None)
    n = x.input_ids.shape[1]
    x = x.to("cuda:0")
    with torch.inference_mode():
        ids = engine.model.generate(**x, do_sample=False, num_beams=1, use_cache=True,
                                    max_new_tokens=40)[0, n:].tolist()
    result = p.tokenizer.decode(ids, skip_special_tokens=False)
    return dict(choice=parse(result), raw=result, prompt=sha(raw.encode()), flip=flip,
                seconds=perf_counter()-start)


def run(model, archive, root, known):
    jobs, pics = unpack(archive)
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                config=engine.meta["config"], template=engine.meta["template"])
    for name in ["relay_glm", "relay_inputs", "evidence_glm", "rail_match", "rail_glm"]:
        meta[name] = sha(Path(__file__).with_name(name+".py").read_bytes())
    root.mkdir(exist_ok=True, parents=True)
    # Finish the unlabelled probe before opening the explicit positive-control mapping.
    for mode in ("qa", "known", "wrong"):
        if mode != "qa" and not known:
            break
        if mode != "qa":
            labels = read(known)
            require(labels["archive"] == meta["archive"])
            meta["given"] = sha(known.read_bytes())
        dest = root/(mode+".json")
        obj = read(dest) if dest.exists() else dict(meta=meta.copy(), model=engine.meta, rows={})
        require(obj["meta"] == meta)
        keys = sorted(jobs if mode == "qa" else labels["rows"])
        for i, h in enumerate(keys):
            if h in obj["rows"]:
                continue
            job = jobs[h]
            q = pics[job["receipt"]]
            views = []
            for flip in (False, True):
                a, b = job["options"][::-1] if flip else job["options"]
                if mode == "qa":
                    views.append(score_ab(engine, QA, [q, pics[a], pics[b]], flip))
                else:
                    msg = known_messages(labels["rows"][h], flip, mode == "wrong")
                    views.append(answer(engine, msg, [pics[a], pics[b], q], flip))
            obj["rows"][h] = views
            save(dest, obj)
            if i % 8 == 0 or i+1 == len(keys):
                print(mode, i+1, len(keys), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "archive", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--known", type=Path)
    run(**vars(parser.parse_args()))
