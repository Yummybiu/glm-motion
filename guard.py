"""Local scope checks for Chinese net-displacement queries.

The host owns supported operations and the set of filters. A model may resolve
the direction of a requested filter, never invent a missing reference.
"""

import re

from planner import valid

REF = re.compile(
    r"(?P<body>肩)|(?P<screen>画面|屏幕|画框|原图|图像|原片|整幅图|镜头|视频上沿|[上下顶底]边缘|相机|取景框)"
)
DIR = re.compile(
    r"(?P<U>(?:向|往|朝)上|上移|抬高|抬起|升高|上升|升了|靠上|更高|变高|往高|低到高)"
    r"|(?P<D>(?:向|往|朝)下|下移|降低|下降|下落|降了|靠下|更低|变低|往低|高到低)"
)
IGNORE = re.compile(
    r"忽略|不(?:管|限|关心|考虑|要求|在意|作为|用看)|无(?:需|所谓|论.{0,4}如何)|"
    r"别(?:用|管|看|考虑)|都(?:行|接受|可以)|不作限制|随意|不限|不做要求"
)
UNSUPPORTED = re.compile(
    r"先.{0,7}(?:再|后)(?:向|往|抬|上|下|落|降|升)|几次|多少次|摆动|反复|"
    r"最高|最低|最大|最小|排行|排序|前[一二三四五六七八九十\d]|速度|像素|多少|"
    r"同时.{0,4}双手|两(?:只)?手|左右(?:手)?腕|双腕|双手|头顶|膝|鼻|髋|肘|"
    r"左(?:手)?腕.{0,10}右肩|右(?:手)?腕.{0,10}左肩|高于|低于|超过|"
    r"或者|任一|二选一|持续|始终|全程|先上后下|先下后上"
)


def scope(text):
    if not re.search(r"腕", text):
        return None, "no_wrist"
    if UNSUPPORTED.search(text):
        return None, "unsupported"
    s = re.sub(r"左右手(?:都可|均可|不限)|哪边的手都可以|不管哪只手", "", text)
    sides = set(re.findall(r"([左右])(?:手|腕|肩)", s))
    if len(sides) > 1:
        return None, "multiple_sides"
    side = {"左": "left", "右": "right"}.get(next(iter(sides), ""), "any")
    parts = re.split(
        r"[，,。；;！？?!]|(?:但是|但|却是|同时|而且|不过|以及|只要|无需|至于)(?=[^，,。；;！？?!])",
        s.replace("无需", "，不要求"),
    )
    refs = []
    dirs = []
    for part in parts:
        if IGNORE.search(part):
            continue
        for m in REF.finditer(part):
            r = m.lastgroup
            if (
                r == "screen"
                and m[0] == "镜头"
                and not re.search(r"(?:相对|按|在|对照|固定|以)镜头|镜头中|镜头里", part)
            ):
                continue
            if r not in refs:
                refs.append(r)
        for m in DIR.finditer(part):
            if part[max(0, m.start() - 1) : m.end() + 2].endswith("为正") or part[
                m.end() :
            ].startswith("为正"):
                continue
            dirs.append(m.lastgroup)
    if not refs:
        return None, "no_reference"
    if not dirs and not re.search(
        r"移动|移了|走|位置|靠近|远|近|高度|[Yy]|坐标|变化|升|降|高|低|抬|落|方向|缩短|增大|减少", s
    ):
        return None, "no_motion"
    if len(refs) == 1 and len(set(dirs)) > 1:
        return None, "ambiguous"
    if len(dirs) == 1 and len(refs) == 2 and not re.search(r"均|都|同样|同时|一样|皆", s):
        # One explicit direction plus an implicit expression. Leave both
        # unresolved rather than copying one direction onto both axes.
        dirs = []
    if len(dirs) == 1 and len(refs) == 2:
        dirs *= 2
    resolved = dict(zip(refs, dirs)) if len(refs) == len(dirs) else {}
    return dict(side=side, refs=refs, resolved=resolved), "supported"


def guarded(q, decision=None, policy="hybrid"):
    if policy not in ("hybrid", "grammar", "scope"):
        raise ValueError(policy)
    info, reason = scope(q)
    if info is None:
        return "reject", None, reason
    fields = dict(screen="any", body="any", side=info["side"])
    source = {}
    for ref in info["refs"]:
        if policy != "scope" and ref in info["resolved"]:
            fields[ref] = info["resolved"][ref]
            source[ref] = "grammar"
        elif (
            policy != "grammar"
            and decision
            and decision[0] == "search"
            and valid(decision[1])
            and decision[1][ref] != "any"
        ):
            fields[ref] = decision[1][ref]
            source[ref] = "model"
        else:
            return "reject", None, "unresolved_" + ref
    if not valid(fields):
        return "reject", None, "invalid"
    return "search", fields, source
