"""Tiny, synthetic set of joint tracks. No videos or model predictions."""

import argparse
from pathlib import Path

from motion import describe, lookup
from runtime import route
from vision import measure, save

QUESTION = "找出手腕在画面中下移、但相对同侧肩膀上移的片段。"


def toy_clip(name, side, shoulder, wrist, missing=False):
    """Sample four frames with linearly spaced y coordinates."""
    tracks = []
    k = 5 if side == "left" else 6
    for i in range(4):
        joints = [[0, 0, 0] for _ in range(17)]
        for j, (a, b) in ((k, shoulder), (k + 4, wrist)):
            joints[j] = [100, round(a + (b - a) * i / 3, 2), 0.9]
        tracks.append({"joints": None if i == 3 and missing else joints})
    return dict(
        id=name,
        frames=[0, 1, 2, 3],
        side=side,
        tracks=tracks,
        estimate=measure(tracks, side),
        images={"full": []},
    )


def examples():
    return [
        toy_clip("demo_1", "left", (100, 170), (145, 175)),
        toy_clip("demo_2", "right", (100, 110), (145, 175)),
        toy_clip("demo_3", "right", (100, 100), (145, 125)),
        toy_clip("demo_4", "left", (100, 100), (145, 175), missing=True),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Also save a search-only index to a new directory")
    parser.add_argument("--question", default=QUESTION, help="A Chinese query for the rule parser")
    args = parser.parse_args()
    clips = examples()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "bundle.json", clips)
    records = [describe(v) for v in clips]
    print("模拟轨迹 · 画面与肩膀两个参照下的首尾位移，向下为正")
    for row in records:
        estimate = row["estimate"]
        if estimate:
            print(
                f"{row['id']}   画面 {estimate['screen']:+.0f} px   相对肩膀 {estimate['body']:+.0f} px"
            )
        else:
            print(f"{row['id']}   末帧缺少关键点，跳过")
    plan = route(args.question)
    print(args.question)
    if plan["status"] != "search":
        print("规则无法确定检索条件，未执行查询。", plan["reason"])
        return
    matches = lookup(records, plan["status"], plan["fields"])
    print("匹配片段", ", ".join(r["id"] for r in matches) or "无")


if __name__ == "__main__":
    main()
