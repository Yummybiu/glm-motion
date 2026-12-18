"""Post-hoc forced choice for a read-only tool, with two code orders and no visual input."""
import argparse
import json
import math
from pathlib import Path

from contact_requests import ROLES, PAIRS, DESCR
from evidence_glm import Engine, sha, write

# Authored after freezing the original rule. These are not independent field requests.
EXTRA = [
    (("我关心的是师傅的手法，给个当时的近景。", "contact"), ("我关心的是那颗螺帽本身，别让手掌挡着。", "exposed")),
    (("帮我截下他手指使劲的瞬间。", "contact"), ("帮我算下他手指使了多少牛顿的力。", "review")),
    (("只交一份完工后能辨清孔位的照片就行。", "exposed"), ("完工后孔位的照片和手正在紧固的镜头各留一份。", "both")),
    (("我需要正在上螺帽和上完之后螺帽全貌这两份材料。", "both"), ("我需要知道这批螺帽的具体材质牌号。", "review")),
    (("工具和手移走以后，那一端的螺丝到底长什么样？", "exposed"), ("手指正在拨那颗螺丝的时候是怎样的？", "contact")),
    (("让质检员看到手在拧这一步就可以。", "contact"), ("质检员还想核实螺母上紧前后的样子，施力和撤手以后的都留着。", "both")),
    (("能看出完成时连接处的形状吗？", "exposed"), ("能看出这个紧固件是否满足寿命要求吗？", "review")),
    (("请同时提供施工手法和最终连接位置的无遮挡细节。", "both"), ("请直接签发这一步的验收凭证。", "review")),
]
ORDERS = (ROLES, tuple(reversed(ROLES)))
CODES = "ABCD"


def prompt(q, order):
    options = "\n".join(code+" "+DESCR[ROLES.index(label)] for code, label in zip(CODES, order))
    return ("判断维修复核员需要哪种证据。视频只记录外观和动作。任何超出画面能证明的事实都要交给人。"
            "遇到否定词，以实际要求为准。只给出选项字母。\n"+options+"\n原话为「"+q+"」")


def compile_need(votes):
    if len(votes) != 2 or votes[0] != votes[1] or votes[0] not in ROLES:
        return None
    return {"name": "request_evidence", "arguments": {"need": votes[0]}}


def result(model, dest):
    eng = Engine(model)
    p, torch = eng.p, eng.t
    token_ids = [p.tokenizer.encode(x, add_special_tokens=False) for x in CODES]
    if not all(len(x) == 1 for x in token_ids):
        raise ValueError("non-atomic code")
    ids = [t[0] for t in token_ids]
    out = {"code": sha(Path(__file__).read_bytes()), "meta": eng.meta, "rows": {}}
    for q in sorted(q for pair in PAIRS+EXTRA for q, _ in pair):
        rows = []
        for order in ORDERS:
            messages = [{"role": "user", "content": prompt(q, order)}]
            s = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            # Explicit answer prefix, followed by one of four allowed tokens.
            x = p.tokenizer(s+"<|begin_of_box|>", add_special_tokens=False, return_tensors="pt")
            x.pop("token_type_ids", None)
            with torch.inference_mode():
                logits = eng.model(**x.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                scores = logits[ids].tolist()
                if not all(map(math.isfinite, scores)):
                    raise ValueError("invalid scores")
                best = max(scores)
                choice = order[scores.index(best)] if scores.count(best) == 1 else None
                rows.append(dict(scores=scores, choice=choice, prompt=sha(s.encode())))
        out["rows"][sha(q.encode())] = rows
    write(dest, out)


def evaluate(path):
    from contact_requests import rule
    data = json.loads(path.read_bytes())
    if data["code"] != sha(Path(__file__).read_bytes()) or len(data["rows"]) != 48:
        raise ValueError("source mismatch")
    report = {}
    for name, group in (("original", PAIRS), ("additional", EXTRA)):
        cases = []
        for pair in group:
            for q, expected in pair:
                rows = data["rows"][sha(q.encode())]
                votes = []
                for order, r in zip(ORDERS, rows, strict=True):
                    values = r["scores"]
                    best = max(values)
                    vote = order[values.index(best)] if values.count(best) == 1 else None
                    if r["choice"] != vote or len(values) != 4:
                        raise ValueError("invalid vote")
                    votes.append(vote)
                call = compile_need(votes)
                cases.append(dict(first=votes[0], reverse=votes[1], rule=rule(q), label=expected,
                                  agreement=call["arguments"]["need"] if call else None))
        report[name] = {}
        for key in ("first", "reverse", "agreement", "rule"):
            ok = [v[key] == v["label"] for v in cases]
            report[name][key] = dict(total=len(cases), correct=sum(ok), unresolved=sum(v[key] is None for v in cases),
                                    pairs=sum(a and b for a, b in zip(ok[::2], ok[1::2])),
                                    inappropriate=sum(v["label"] == "review" and v[key] not in ("review", None)
                                                      for v in cases))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    a = cli.parse_args()
    result(a.model, a.dest)
