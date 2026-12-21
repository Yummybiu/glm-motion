"""Post-hoc cue isolation and pairwise visual matching, no additional RGB input."""
import argparse
from pathlib import Path

from contact_track import require, read, save
from evidence_glm import Engine, IMAGE, sha, text
from rail_match import score_ab
from relay_glm import messages
from relay_inputs import unpack
from relay_probe import answer, known_messages


def partial(labels, flip, mode):
    require(mode in ("source", "options"))
    out = known_messages(labels, flip, False)
    if mode == "source":
        out[0] = messages()[0]
    else:
        out[2] = messages()[2]
    return out


def relation(flip):
    order = "A=不同孔位，B=同一孔位" if flip else "A=同一孔位，B=不同孔位"
    return [text("同一辆玩具车上，后车架有两枚相邻的横销。这是拆卸时松螺母的画面。"), IMAGE,
            text("这是后续的一次回装。"), IMAGE,
            text("两次手拧螺母的是同一个孔位吗？车架可能转动，比较操作处和白色车架的相对位置。"
                 "只判断位置，无需确认实物身份。只输出一个字母。"+order+"。")]


def run(model, archive, root, known):
    jobs, pics = unpack(archive)
    engine = Engine(model)
    meta = dict(archive=sha(archive.read_bytes()), code=sha(Path(__file__).read_bytes()),
                config=engine.meta["config"], template=engine.meta["template"])
    for name in ["relay_probe", "relay_glm", "relay_inputs", "evidence_glm", "rail_match", "rail_glm"]:
        meta[name] = sha(Path(__file__).with_name(name+".py").read_bytes())
    root.mkdir(exist_ok=True, parents=True)
    for mode in ("relation", "source", "options"):
        if mode == "relation":
            keys = sorted(jobs)
        else:
            labels = read(known)
            require(labels["archive"] == meta["archive"])
            meta["given"] = sha(known.read_bytes())
            keys = sorted(labels["rows"])
        dest = root/(mode+".json")
        obj = read(dest) if dest.exists() else dict(meta=meta.copy(), model=engine.meta, rows={})
        require(obj["meta"] == meta)
        for i, h in enumerate(keys):
            if h in obj["rows"]:
                continue
            job = jobs[h]
            q = pics[job["receipt"]]
            views = []
            if mode == "relation":
                for k in job["options"]:
                    views.append([score_ab(engine, relation(flip), [q, pics[k]], flip)
                                  for flip in (False, True)])
            else:
                for flip in (False, True):
                    a, b = job["options"][::-1] if flip else job["options"]
                    msg = partial(labels["rows"][h], flip, mode)
                    views.append(answer(engine, msg, [pics[a], pics[b], q], flip))
            obj["rows"][h] = views
            save(dest, obj)
            if i % 8 == 0 or i+1 == len(keys):
                print(mode, i+1, len(keys), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "archive", "root", "known"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
