"""Frozen three-way multiple-choice probes for one pair or six ordered frames."""
from transfer_prompts import rotations, state, event


def ask(kind):
    if kind == "single":
        return state("object")
    if kind == "direct":
        return event("object")
    if kind == "path":
        return rotations(
            "这六张照片来自同一个视频，从左到右按时间排列。观察同一件被人操作的物品。",
            "哪个过程有画面支持？物品被挡住、移出画面或看不清，都不能证明它脱手。",
            ["手松开物品，物品抛出或掉下，最后没有接回。",
             "物品一度在空中与手分开，随后又被手接住。",
             "一直持有、只是假动作，或者没有看清物品离手。"])
    a = "只比较两幅图中投球者手里的那颗球。"
    b = "按给出的次序，第一张手还拿着它，第二张同一物体已经脱离手并清晰可见吗？物体消失、被遮挡或仅仅挥手都不能当作离手。"
    opts = ["第一张拿着，第二张可见且脱手。", "两张没有这种变化。", "无法核实同一物体或接触状态。"]
    if kind == "original":
        return rotations(a, b, opts)
    a = "下面两张保龄球照片的排列顺序是随机的，也可能是同一张照片。"
    b = "仅核对投球者与同一颗真实的球在两张图中的接触状态。不要根据投球常识补全动作。"
    if kind == "neutral":
        return rotations(a, b, opts)
    if kind == "direction":
        return rotations(a, b, ["第一张手接触球，第二张手与球分开。",
                              "第一张手与球分开，第二张手接触球。",
                              "状态相同，或证据不足无法区分。"])
    raise ValueError(kind)


def exploratory(kind):
    """Post-hoc probes, excluded from primary evaluation."""
    if kind == "locate":
        return rotations(
            "六张照片按时间顺序排列。请定位同一件物品第一次有把握的离手画面。",
            "必须先看见手拿着这件物品，后来有一张能看见它离开手独立飞行、滚动或下落。"
            "后来接住仍然算。手没入画、物体被挡住、背景有别的东西、只见手张开都不够。"
            "从左往右数，最早满足条件的离手画面在哪？",
            ["第2或第3张。", "第4、第5或第6张。", "没有满足条件的画面。"])
    if kind not in ("ball_hold", "ball_free", "item_hold", "item_free"):
        raise ValueError(kind)
    subject = "投球者正在投的同一颗保龄球" if kind.startswith("ball") else "手正在操作的同一件物品"
    relation = "物品还被手拿着" if kind.endswith("_hold") else "物品清楚可见，已与手分开"
    return rotations(
        "下面两张图顺序随机。只比较" + subject + "。",
        "哪一张更能看出“" + relation + "”？不要用消失或被遮挡来推断。",
        ["第一张。", "第二张。", "一样或不能确定。"])
