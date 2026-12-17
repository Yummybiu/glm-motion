"""Post-hoc Chinese answer diagnostic. Same pixels and frozen tool choices, with abstention."""
import argparse
import io
import json
from pathlib import Path
import re
import zipfile

from PIL import Image

from evidence_glm import BASE, Engine, SMALL, SHAPE, QUESTION, reader, sha, write
from evidence_replay import compatible, generate


def decode(raw):
    s = re.sub(r"(?:<\|observation\|>|<\|user\|>|<\|endoftext\|>)\s*$", "", raw).strip()
    match = re.fullmatch(r"<\|begin_of_box\|>\s*(.*?)\s*<\|end_of_box\|>", s)
    if match:
        s = match[1]
    s = s.removesuffix("。")
    return s if s in ("是", "否", "看不清") else "格式异常"


def prompt(kind, pair, prefix, reverse):
    messages = reader(kind, False, pair)
    choices = "看不清、否、是" if reverse else "是、否、看不清"
    end = "仅根据所示画面判断。若关键细节被遮挡或无法确认，回答看不清。只输出以下一个答案：" + choices + "。"
    if kind == "native":
        messages[1]["content"] = prefix
        messages[-1]["content"] = QUESTION + end
    else:
        messages[-1]["content"][-1]["text"] = end
    return messages


def run(engine, archive, previous, folder):
    folder.mkdir(parents=True, exist_ok=True)
    plan_data = archive.with_name("schedule.json").read_bytes()
    plan = json.loads(plan_data)
    metadata = dict(model=engine.meta["model"], config=engine.meta["config"], template=engine.meta["template"],
                    runner=sha(Path(__file__).read_bytes()), archive=sha(archive.read_bytes()),
                    schedule=sha(plan_data))
    cfg = folder/"meta.json"
    if cfg.exists() and metadata != json.loads(cfg.read_bytes()):
        raise ValueError("Different conditions")
    write(cfg, metadata)
    with zipfile.ZipFile(archive) as z:
        for tag, files in sorted(json.loads(z.read("manifest.json")).items()):
            if not re.fullmatch("[a-f0-9]{12}", tag):
                raise ValueError("Unexpected name")
            target = folder/(tag+".json")
            source = (previous/target.name).read_bytes()
            parent = json.loads(source)
            if parent["identity"]["images"] != files or not parent["complete"]:
                raise ValueError("Incomplete input")
            res = json.loads(target.read_bytes()) if target.exists() else dict(parent=sha(source), runs={})
            if res["parent"] != sha(source):
                raise ValueError("Changed input")
            if res.get("complete"):
                continue
            action = parent["runs"]["choose"]["raw"]
            active = compatible(action)
            if active is None:
                raise ValueError("Expected compatible tool calls")
            prefix = action.partition("<tool_call>")[0].strip()
            rgb = []
            for i in range(1, 7):
                name = f"{tag}-{i}.jpg"
                buf = z.read(name)
                if sha(buf) != files[name]:
                    raise ValueError("Wrong frame")
                rgb.append(Image.open(io.BytesIO(buf)).convert("RGB"))
            low = [im.resize(SMALL, Image.Resampling.LANCZOS) for im in rgb]
            large = [im.resize(SHAPE, Image.Resampling.LANCZOS) for im in rgb]
            pairs = {tuple(p) for p in plan[tag]} | {active}
            modes = [("preview", "preview", None), ("fixed_only", "only", BASE)]
            modes += [("pair%d%d" % p, "pair", p) for p in sorted(pairs)]
            modes.append(("native", "native", active))
            for key, kind, pair in modes:
                if key in res["runs"]:
                    continue
                pics = [] if kind == "only" else low.copy()
                if pair:
                    pics.extend(large[j-1] for j in pair)
                out = []
                for rev in (False, True):
                    item = generate(engine, prompt(kind, pair, prefix, rev), pics, kind == "native")
                    item.pop("post_box")
                    item["decoded"] = decode(item["raw"])
                    out.append(item)
                res["runs"][key] = out
                write(target, res)
            res["complete"] = True
            write(target, res)
            print(tag, [r["decoded"] for r in res["runs"]["native"]], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "archive", "previous", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    run(Engine(args.model), args.archive, args.previous, args.output)
