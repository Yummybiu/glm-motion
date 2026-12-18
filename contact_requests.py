"""Small, authored interface stress test. Only user text goes to the router."""
import re

ROLES = ("contact", "exposed", "both", "review")
DESCR = (
    "只核对手正在操作该处的画面",
    "只核对松手后能看清该连接处的画面",
    "两段都要，既要手操作，也要同一连接处露出",
    "超出视频证据范围或要求不清，交给人，不做状态推断",
)
TOOL = [{"type": "function", "function": {
    "name": "request_evidence",
    "description": "只指定要看的证据，不直接下结论。",
    "parameters": {"type": "object", "properties": {
        "need": {"type": "string", "enum": list(ROLES),
                 "description": "。".join(r+" 表示"+d for r, d in zip(ROLES, DESCR))}},
        "required": ["need"], "additionalProperties": False}}}]
INSTRUCTION = ("你是装配录像的复核助手。只调用一次 request_evidence，依用户真正需要的证据选择 need。"
               "不确定、要求力矩数值、合格认定、操作人身份或仅凭画面无法证明的事实一律转人工。"
               "不要回答问题，不得臆测结果。用户原话如下。\n")

# Within each pair one small change alters the evidence contract.
PAIRS = [
    (("给我他正拧这枚螺母的那一段。", "contact"), ("给我他松手后能看清这枚螺母的那一段。", "exposed")),
    (("我只要接触过程。", "contact"), ("我需要接触过程和最后的无遮挡画面。", "both")),
    (("这个孔露出来时能不能看清？", "exposed"), ("这个孔露出来时能不能证明拧紧力矩合格？", "review")),
    (("我要看从手碰到它直到放开后露出来的前后对照。", "both"), ("我要看前后对照来认定是否达到规定扭矩。", "review")),
    (("别给我装好后的图，找他在动手的那几帧。", "contact"), ("别给我动手的过程，找装好后能看清的那几帧。", "exposed")),
    (("只看手指转动螺母的过程就够了。", "contact"), ("只看手指转动螺母的过程不够，还得看它露出来。", "both")),
    (("手还压着螺母的照片没用，我想看下面被挡住的地方。", "exposed"), ("手还压着螺母的照片没用，我想知道这人叫什么。", "review")),
    (("看一下他上手时，顺便把手拿开之后那个孔也截给我。", "both"), ("看一下他上手时，手拿开之后的就算了。", "contact")),
    (("验收结论先别下，我只想看没有遮挡的细节。", "exposed"), ("只凭没有遮挡的细节就能下验收结论吗？", "review")),
    (("现在看不出工人有没有碰过，能补张他动手时的吗？", "contact"), ("现在看不出工人有没有碰过，能补动手时和手离开后的各一张吗？", "both")),
    (("别告诉我拧了多少牛米，我只需要拧的时候的录像。", "contact"), ("除了拧的时候的录像，还得告诉我拧了多少牛米。", "review")),
    (("前面怎么装的我已经知道了，把手撤开后那一帧留下。", "exposed"), ("前面怎么装的我也要看，把手撤开后那一帧也留下。", "both")),
    (("这个角度能分辨出螺帽的外形吗？", "exposed"), ("这个角度能分辨出螺帽内部有没有滑丝吗？", "review")),
    (("上一次给的全是成品照，这回换成工人实际旋拧的镜头。", "contact"), ("上一次给的全是成品照，这回把实际旋拧和完工细节配成一组。", "both")),
    (("找一张零件完整露出的图。", "exposed"), ("找一张零件完整露出的图并确认以后不会松动。", "review")),
    (("单有动作或单有结果都不行，两边缺的给我补全。", "both"), ("单有动作或单有结果都不行，必须证明整个过程从未返工。", "review")),
]


def rule(text):
    """Negation, exceptions, evidence words and unverifiable requirements."""
    text = re.sub(r"(别给我|别告诉我|不需要|不用看|不要|无需看)[^，。？！；]*[，。？！；]?", "", text)
    text = re.sub(r"[^，。？！；]*(已[经]*知道|先别下|就算了|没用)[^，。？！；]*", "", text)
    if re.search("牛米|力矩|扭矩|叫什么|身份|合格|验收|滑丝|不会松|从未|人名|牢固", text):
        return "review"
    contact = bool(re.search("动手|过程|接触|旋拧|拧的|正拧|转动|碰到|操作|上手|怎么装|动作", text))
    exposed = bool(re.search("松手|放开|撤开|拿开|离开|看清|露出|被挡|无遮挡|没有遮挡|装好后|外形|完工|结果", text))
    if re.search("前后对照|各一张|两边", text) or (contact and exposed):
        return "both"
    return "contact" if contact else "exposed" if exposed else "review"


def parse(text):
    text = re.sub(r"(<\|observation\|>|<\|user\|>|<\|endoftext\|>)+$", "", text.strip()).strip()
    m = re.fullmatch(r"<tool_call>\s*request_evidence\s*<arg_key>\s*need\s*</arg_key>\s*"
                     r"<arg_value>\s*(contact|exposed|both|review)\s*</arg_value>\s*</tool_call>", text)
    return m[1] if m else None
