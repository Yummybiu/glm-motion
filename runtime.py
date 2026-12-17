"""Post-evaluation boundary checks. Never used for frozen A/B/C scores."""

import re
from guard import guarded


def normalize(q):
    if not isinstance(q, str) or not q.strip() or len(q) > 512 or "<|" in q:
        return None, "invalid_input"
    if re.search(
        r"腰|颈|脚|胸|下巴|耳朵|眉|额头|头部|眼睛|胯|手掌|地面|地平线|水平移动|"
        r"[向往朝][左右]|[左右]移|静止|不动的时段|几帧|第[一二三四五六七八九十0-9]+秒|"
        r"最[多少快慢远近]|前两|倒数|排名|居首|名次|首位|[Tt][Oo][Pp]\s*\d|"
        r"速度|[0-9]+\s*(?:cm|mm|px|米|厘米|度)|运动幅度|先.{1,6}再|相对(?:躯干|身体|人脸)",
        q,
    ):
        return None, "unsupported_target_or_operation"
    # Avoid turning a negated second clause into a positive filter.
    q = re.sub(r"无需(?:同时)?(?:满足)?[^，。；,;！？!?]*", "", q)

    # A signed change of distance to a fixed horizontal frame edge can be
    # translated to image coordinates without an LLM.
    def boundary(m):
        top = m[1][0] in "上顶"
        farther = m[2] in ("增大", "增加", "变大", "更远", "变远", "拉大", "变长")
        return "画面" + ("下降" if top == farther else "上升")

    q = re.sub(
        r"(上边缘|上沿|顶边|顶部|下边缘|下沿|底边|底部)(?:的)?(?:垂直)?(?:距离)?"
        r"(增大|增加|变大|更远|变远|拉大|变长|减小|减少|更近|靠近|缩短|变小|变近)",
        boundary,
        q,
    )
    if re.search(r"[yY]\s*轴|纵坐标|[yY]\s*值", q):
        if re.search(r"(?:向|朝)上(?:为正|是正)|正向(?:朝|向)上", q):
            return None, "coordinate_convention"
        changes = re.findall(
            r"(?:纵坐标|[yY]\s*值)(?:在结尾|最后|最终)?(变大|变小|增大|增加|减小|减少)", q
        )
        if len(changes) != 1 or not re.search(r"(?:向|朝)下(?:为正|是正)|正向(?:朝|向)下", q):
            return None, "coordinate_convention"
        q = re.sub(r"(?:向|朝)下(?:为正|是正)|正向(?:朝|向)下", "", q)
        q += "，画面" + ("下降" if changes[0] in ("变大", "增大", "增加") else "上升")
    return q.replace("画面画面", "画面"), None


def route(question, backend=None, patched=True):
    normalized, reason = normalize(question) if patched else (question, None)
    if reason:
        return dict(
            question=question, status="reject", fields=None, reason=reason, model_used=False
        )
    state, fields, why = guarded(normalized, policy="grammar")
    used = False
    if state == "reject" and why.startswith("unresolved_") and backend is not None:
        state, fields, why = guarded(normalized, backend(question), "hybrid")
        used = True
    return dict(
        question=question,
        normalized=normalized,
        status=state,
        fields=fields,
        reason=why,
        model_used=used,
    )
