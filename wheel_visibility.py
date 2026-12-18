"""Prepare two independent visibility checks of the exact GLM hand-window inputs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import secrets
import zipfile

from evidence_glm import sha, write
from procedure_audit import ensure

FIELDS = ("编号", "当前操作", "连接结构", "证据帧", "不确定原因")
ACTIONS = ("装轮", "其他", "不清楚")
STRUCTURES = ("宽板", "双梁", "不清楚", "不适用")
READERS = ("A", "B")
GUIDE = """每个文件夹是一道独立问题，1.png 到 3.png 按时间排列。只看这三张图，先独立完成记录，再讨论。
当前操作填 装轮 / 其他 / 不清楚。装轮包括正在安装或调整轮胎或轮轴。看见已装好的车轮不代表手正在操作它。
连接结构填 宽板 / 双梁 / 不清楚 / 不适用。宽板指轮轴装在宽的横向多孔板一端，双梁指轮轴穿过两根并行长梁一端。
只有判断为装轮时才填结构，挡住时写不清楚。当前操作为其他或不清楚时，结构写不适用。
证据帧用连续数字填出所有支持判断的帧，如 13 代表第 1 和 3 张。无可靠证据写 0。
操作或结构不清楚时填原因，例如手遮挡、连接点出画或缺乏前后过程。不要根据其他文件夹的内容猜答案。
仅限获准使用原数据的本地评阅者。不要上传图像或填写个人身份信息。填写后保留原列名，另存 UTF-8 CSV。
"""


def read(path):
    return json.loads(path.read_bytes())


def prepare(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    meta = read(folder/"matched_key.json")
    private = {}
    with zipfile.ZipFile(folder/"matched.zip") as z:
        plan = json.loads(z.read("plan.json"))
        ensure(set(plan) == set(meta) and all(len(v) == 3 and v == meta[k]["views"]["hand"]
               for k, v in plan.items()), "Wrong set of windows")
        for person in READERS:
            order = list(plan)
            secrets.SystemRandom().shuffle(order)
            root = out/person
            root.mkdir()
            (root/"说明.txt").write_text(GUIDE, encoding="utf-8-sig")
            private[person] = {}
            with (root/"复核.csv").open("x", newline="", encoding="utf-8-sig") as fp:
                writer = csv.writer(fp)
                writer.writerow(FIELDS)
                for i, tag in enumerate(order, 1):
                    alias = f"{person}{i:03}"
                    private[person][alias] = tag
                    writer.writerow([alias, "", "", "", ""])
                    dest = root/alias
                    dest.mkdir()
                    for n, h in enumerate(plan[tag], 1):
                        data = z.read(h+".png")
                        ensure(sha(data) == h, "Wrong frame")
                        (dest/f"{n}.png").write_bytes(data)
    write(out/"mapping.json", private)


def parse(path, aliases):
    answers = {}
    with path.open(newline="", encoding="utf-8-sig") as fp:
        reader = csv.reader(fp)
        ensure(tuple(next(reader, [])) == FIELDS, "Unexpected headers")
        for line in reader:
            ensure(len(line) == len(FIELDS), "Wrong number of columns")
            key, act, link, frame, why = (x.strip() for x in line)
            ensure(key in aliases and aliases[key] not in answers, "Unknown or repeated window")
            ensure(act in ACTIONS and link in STRUCTURES, "Incomplete response")
            ensure((act == "装轮") == (link != "不适用"), "Inapplicable structure")
            ensure(frame in ("0", "1", "2", "3", "12", "13", "23", "123"), "Invalid evidence")
            ensure(frame != "0" or act == "不清楚", "Missing support")
            ensure("不清楚" not in (act, link) or why, "Specify uncertainty")
            answers[aliases[key]] = (act, link, set(frame)-{"0"})
    ensure(set(answers) == set(aliases.values()), "Missing windows")
    return answers


def adjudicate(meta, a, b):
    ensure(set(a) == set(b) == set(meta), "Unpaired review")
    out = Counter(n=len(meta))
    for tag, item in meta.items():
        x, y = a[tag], b[tag]
        same = x[0] == y[0]
        out["action_agreement"] += int(same)
        out["action_unknown_either"] += int("不清楚" in (x[0], y[0]))
        if not same or x[0] == "不清楚":
            continue
        out["action_decided_both"] += 1
        out["action_matches_event"] += int((x[0] == "装轮") == (item["side"] != "other"))
        if x[0] == "装轮":
            out["both_say_wheel"] += 1
            out["structure_agreement"] += int(x[1] == y[1])
            if x[1] != y[1] or x[1] == "不清楚":
                continue
            side = "front" if x[1] == "宽板" else "rear"
        else:
            side = "other"
        out["same_complete_judgment"] += 1
        out["same_judgment_with_shared_frame"] += int(bool(x[2] & y[2]))
        out["same_judgment_matches_event"] += int(side == item["side"])
    return dict(out)


def score(folder, out):
    meta = read(folder/"matched_key.json")
    mapping = read(out/"mapping.json")
    results = []
    for person in READERS:
        root = out/person
        ensure(len(mapping[person]) == len(meta) and set(mapping[person].values()) == set(meta), "Mapping drift")
        for alias, t in mapping[person].items():
            ensure(len(alias) == 4 and alias.startswith(person) and alias[1:].isdigit(), "Invalid alias")
            for i, h in enumerate(meta[t]["views"]["hand"], 1):
                ensure(sha((root/alias/f"{i}.png").read_bytes()) == h, "Review input changed")
        results.append(parse(root/"复核.csv", mapping[person]))
    return adjudicate(meta, *results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--score", action="store_true")
    a = cli.parse_args()
    if a.score:
        print(json.dumps(score(a.folder, a.out), ensure_ascii=False))
    else:
        prepare(a.folder, a.out)
