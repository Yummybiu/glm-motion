"""Construct text-only GLM controls. The caller retains the key, dates, labels and camera IDs."""
from pathlib import Path
import argparse
import re
from contact_track import read, require, save
from evidence_glm import sha
from rail_inputs import signed

ORDER = ("17", "20", "15", "18")
LANG = {
    "attempt": (
        "把头一次尝试的片段调出来，装错的也算。",
        "我要看第一次上手，后面合格与否先不论。",
        "调最早那次回装，别因为没过检就把它筛了。",
        "复盘返工，最初怎么装的？不要只找装对的。",
        "第一次拧回去就行，结果我自己看。",
        "无论成没成，给我最早动过这里的录像。"),
    "accepted": (
        "找出第一次验收合格的回装。",
        "最早那条要是没装对就跳过，往后找第一次装对的。",
        "别把尝试当完工，给我首个过检片段。",
        "不看返工前装错的，只要首次成功的录像。",
        "筛掉未通过的，剩下的按先后给第一条。",
        "只给能证明第一次正确就位的镜头。"),
    "clarify": (
        "调一下这个孔的录像。",
        "我想复盘这一步。",
        "给我回装的片段。",
        "这里之前是怎么处理的？",
        "只要装错的那条。",
        "我要最后一次，不是第一次。")}
SCOPES = tuple(LANG)


def rule(q):
    """Small deterministic Chinese parser, including rejection and negation patterns."""
    if re.search("最后一次|只要装错", q):
        return "clarify"
    if re.search("也算|不论|别因为|不要只|结果我自己|无论|不管", q):
        return "attempt"
    if re.search("合格|装对|过检|成功|正确|验收|通过", q):
        return "accepted"
    if re.search("第一次|最早|头一次|初次|首次|最初", q):
        return "attempt"
    return "clarify"


def keyword(q):
    if re.search("合格|装对|过检|成功|正确|验收|通过", q):
        return "accepted"
    if re.search("第一次|最早|头一次|初次|首次|最初|尝试", q):
        return "attempt"
    return "clarify"


def route(events, s, scope):
    """Use verified status receipts, not a guess at which hole this is. Never elide unlinked rows."""
    if scope not in SCOPES[:2] or s not in ("17", "20"):
        return None
    good, bad = ("15", "16") if s == "17" else ("18", "19")
    rows = [events[x] for x in ((good, bad) if scope == "attempt" else (good,)) if x in events]
    return min(rows, key=lambda x: x["t"]).get("mid") if rows else None


def mid_order(rec, rows):
    return sorted(ORDER[2:], key=lambda s: rows[s][str(rec["events"][s]["mid"])]["sha"])


def describe(m, kind):
    if m["point"] is None or m["axis"] is None:
        return "缺证"
    a = m["axis"]
    require(a["side"] == "base" and a["pitch"] == 1)
    if kind == "coordinates":
        return f'P={m["point"]},U={a["a"]},V={a["b"]}'
    disparity = signed(m["point"], a)
    return "前孔" if disparity > 0 else "后孔" if disparity < 0 else "缺证"


def tasks(plan, selected, marks):
    prompts, key = {}, []

    def add(q, **data):
        prompt = q+"只调用一次 review_window，不要解释。"
        h = sha(prompt.encode())
        key.append(dict(job=h, **data))
        prompts[h] = prompt

    for k, rec in plan.items():
        if not rec["complete"]:
            continue
        rows = selected["rows"][k]
        info = {s: marks[rows[s][str(rec["events"][s]["mid"])]["sha"]] for s in ORDER}
        for reverse in (False, True):
            slots = mid_order(rec, rows)[::(-1 if reverse else 1)]
            for s, target in zip(ORDER[:2], ORDER[2:]):
                for kind in ("coordinates", "computed"):
                    desc = ("在每张图上，P是操作点，U、V是车架的两处参照，"
                            "计算 d=((P-V)·(V-U))/((V-U)·(V-U))。d小于1.5为前孔，"
                            "大于1.5为后孔，相等为缺证。" if kind == "coordinates" else
                            "每张图上的孔位已由车架投影计算。")
                    q, a, b = [describe(info[x], kind) for x in (s, *slots)]
                    add("从同车两段回装中选与拆卸同一个孔位的片段。"+desc+
                        "拆卸和两段回装只要任一缺证，或者两段回装在同一孔，都选C转人工。"
                        f"否则选唯一同孔的A或B。拆卸：{q}。回装A：{a}。回装B：{b}。",
                        kind=kind, k=k, s=s, flip=reverse, target="AB"[slots.index(target)])
    for scope, phrases in LANG.items():
        for i, question in enumerate(phrases):
            for flip in (False, True):
                choices = ["找第一次尝试，装错也算", "找第一次正确回装，排除装错"][::(-1 if flip else 1)]
                add("只确定工单的检索条件，系统已知孔位。"
                    f"A表示{choices[0]}。B表示{choices[1]}。C表示要求没有说清或不属于这两类，需要澄清。"
                    f"工单原文「{question}」。", kind="intent", scope=scope, i=i, flip=flip,
                    target="ABC"[2 if scope == "clarify" else SCOPES.index(scope) ^ flip])
    return prompts, key


def prepare(root):
    prompts, key = tasks(read(root/"plan.json")["pool"], read(root/"selected.json"),
                         read(root/"mid_marks.json"))
    for name, data in (("anonymous.json", prompts), ("local_key.json", key)):
        if (root/name).exists():
            require(data == read(root/name))
        else:
            save(root/name, data)
    print(len(prompts), "distinct prompts", len(key), "scored rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    prepare(**vars(cli.parse_args()))
