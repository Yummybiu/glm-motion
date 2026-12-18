"""Read anonymous 2+2-frame records with frozen GLM. No labels or timestamps."""
import argparse
import io
import json
import math
from pathlib import Path
import re
import zipfile

from PIL import Image
from evidence_glm import Engine, IMAGE, sha, text, write


def question(reverse):
    intro = ("这是同一辆拼装玩具车的两段维修画面。甲段正在拧紧一个连接件。"
             "乙段是待核验的另一小段，可能是松手露出该连接处，也可能已经在处理其他部件。")
    task = ("乙段能否作为甲段所拧的同一处连接的后续证据？"
            "请按车架方向、孔位、相邻轮轴和手离开的位置核对。"
            "两枚同色螺母装在不同孔位算不同。同车、外形相似或只在背景中出现不够。"
            "若手已转去操作其他部件、连接处看不清或无法确定，答否。")
    opts = "A=否，B=是。" if reverse else "A=是，B=否。"
    return [{"role": "user", "content": [text(intro+"甲段"), IMAGE, IMAGE, text("乙段"), IMAGE, IMAGE,
                                         text(task+opts+"只输出一个英文字母。")]}]


def require(ok):
    if not ok:
        raise ValueError("Binding input or engine mismatch")


def uid(names):
    require(len(names) == 4 and all(re.fullmatch("[0-9a-f]{64}", h) for h in names))
    return sha("".join(names).encode())[:24]


def infer(model, archive, out):
    engine = Engine(model)
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(engine.meta, archive=sha(archive.read_bytes()), reader=sha(Path(__file__).read_bytes()),
                engine=sha(Path(Engine.call.__code__.co_filename).read_bytes()))
    path = out/"engine.json"
    if path.exists():
        old = json.loads(path.read_bytes())
        require(all(old[k] == v for k, v in meta.items() if k not in ("load_s", "free_mib")))
    else:
        write(path, meta)
    with zipfile.ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        for i, (h, names) in enumerate(sorted(plan.items()), 1):
            require(uid(names) == h)
            dst = out/(h+".json")
            if dst.is_file():
                require(json.loads(dst.read_bytes())["images"] == names)
                continue
            images = []
            for digest in names:
                data = z.read(digest+".png")
                require(sha(data) == digest)
                im = Image.open(io.BytesIO(data)).convert("RGB")
                require(im.size == (448, 252))
                images.append(im)
            runs = [engine.call(question(rev), images, "pair") for rev in (False, True)]
            require(all(r["visual"] == 576 and math.isfinite(r["ab"]) for r in runs))
            write(dst, dict(images=names, runs=runs))
            if i == 1 or i % 20 == 0 or i == len(plan):
                print(i, len(plan), flush=True)
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob("*.json")):
            z.write(p, p.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "archive", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    infer(a.model, a.archive, a.out)
