"""Three rotations per question. Text supplied to the reader never contains a class label."""
from transfer_prompts import rotations, state


def ask(kind, noun):
    if kind == "legacy":
        return state("object")
    if kind not in ("joint", "single", "box", "boxsingle", "name"):
        raise ValueError(kind)
    if kind in ("box", "boxsingle"):
        subject = "目标是" + noun + "线框对应的物品。框暂缺时也只找同一物品。"
    else:
        subject = "目标是" + noun + "。" if noun else "目标是人正在操作的物品。"
    if kind in ("single", "boxsingle"):
        return rotations(subject, "只检查目标，手与它的关系是什么？不要把别的物体算进来。",
                         ["手确实正拿着或捏着它。", "它已脱离手，独自运动或落在别处。",
                          "未出现，或看不清它和手的关系。"])
    prompt = "六幅图按先后排列。" if kind != "name" else "这里没有画面可供核实。"
    return rotations(prompt + subject,
                     "只看目标。要先看到手拿着它，再看到同一件东西独立飞行、下落或落在别处。"
                     "从未拿起、挥动、被挡、消失或看不清不算。接住之前有明确离手也算。"
                     "哪项最符合可核实的证据？",
                     ["没有足够证据确认它曾离手。", "首次可见离手在第2或第3张。",
                      "首次可见离手在第4至6张。"])
