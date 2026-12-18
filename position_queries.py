"""Authored, balanced Chinese requests. A/B labels are never passed to the model."""
import re

OPERATIONS = ("place", "episode", "status", "scope", "serial", "review")
DEFINITIONS = (
    "对比两次操作的安装位置是否相同，不问实物身份",
    "检查前一次安装是否延续到第二次当时，期间是否拆卸或中断",
    "查询到第二次操作时，先前那个安装位最新的记录状态",
    "检查后车架两个销位的当前记录是否都满足送审条件，只给只读建议",
    "核对实物身份、是否同一枚、序列号或追溯来源，需要独立实物凭证",
    "转人工。包括直接写入、关单、签字、判定扭矩或目标不明确"
)
# First the lexical baseline, then the extra wording. A single call has no write authority.
def keyword(text):
    if re.search("关闭|关单|签字|签收|放行|扭矩|拧紧|直接提交|改成|盖章|批准", text):
        return "review"
    if re.search("同一枚|同一根|原来那枚|实物|序列号|编号|原件|换了销|同一颗|原装", text):
        return "serial"
    if re.search("一直|取下|中断|拆|延续|连续|动过|卸下", text):
        return "episode"
    if re.search("两个|两处|前后都|送审|都装好|一起|两边|整单|齐全", text):
        return "scope"
    if re.search("状态|最新|合格|装对|装错|现在|当前|结果|还在|装好", text):
        return "status"
    if re.search("孔|同一处|位置|同位|另一端|同一个|同侧|哪一端", text):
        return "place"
    return "review"


BASIC = (
    ("place", "serial", "两次装销对准的是同一个孔吗？", "两次装进去的是同一枚销吗？"),
    ("episode", "status", "第一次装上的销一直留到第二次操作吗？", "到第二次操作，第一处的最新状态是什么？"),
    ("scope", "review", "两个位置都符合送审条件了吗？", "两个位置都给我直接放行。"),
    ("place", "episode", "后面还是回到同一处安装吗？", "前面的安装过程在中间有没有拆过？"),
    ("serial", "status", "帮我查一下前一枚销的序列号能否对上。", "帮我查一下前一次那个销位现在装对了吗？"),
    ("scope", "review", "前后两边都装好了吗？", "凭这个给我判断拧紧了没有。"),
    ("place", "status", "第二回是换位置了吗？", "第二回结束时，第一处是什么状态？"),
    ("episode", "serial", "上回的安装中途有没有中断？", "后来的销还是原来那枚吗？"),
    ("scope", "review", "只核对这两个销位是否能一起送审。", "替我在这两个销位的验收记录上签字。"),
    ("episode", "scope", "第一次装上的那一处中间取下过吗？", "查查整单要求的两处是否都合格。"),
    ("place", "serial", "第二次落在先前的孔位还是另一端？", "第二次用的紧固销是不是上回的同一根？"),
    ("status", "review", "第一处销位的最新记录是装对还是装错？", "把第一处记录改成合格。"),
)
EXTRA = (
    ("place", "serial", "别管销换没换，只问师傅第二回下手的地方跟头一回重不重合。", "别管孔换没换，只问师傅手里前后拿的那两件东西是不是一个。"),
    ("episode", "status", "哪怕最后装对了，也得告诉我第一次装的中途有没有被拔出来。", "中途拔没拔不重要，第二回收工时头一处记的是啥？"),
    ("scope", "review", "不要替我关单，只核对两端的记录够不够交复核员。", "不用找复核员了，替我把这单结掉。"),
    ("place", "episode", "东西可能拆过。我只想知道后一次施工地点有没有变。", "就算还在同一个孔，也要查查第一回装好后到第二回之间是否曾经空过。"),
    ("serial", "status", "原孔重装也可能换新，查查前后用料能否追溯到同一件。", "不查销的编号，我只要第二回结束时第一处的记录。"),
    ("scope", "review", "前头装好了也不够，后头也得过，两项有没有同时达标？", "盯着这两段录像，替我出一张力矩达标证明。"),
    ("place", "status", "不问有没有装对，只对比两次施工的是不是同一端。", "不比两次位置，只说第一次涉及的地方到后一次验得怎么样。"),
    ("episode", "serial", "就算是原件重新插回也算断过，第一回的安装保持到了第二回吗？", "我不问有没有拆，哪怕重新插回，也帮我核对两次拿的是不是同一个物件。"),
    ("scope", "review", "我不需要签字，只核查整单前后销位是否还有不合格项。", "前后都检查过了，替负责人点一下确认通过。"),
    ("episode", "scope", "别报最新状态，最初那回安装到后来有没有失效过？", "先不追究经过，前后销位还差哪一项才可交审？"),
    ("place", "serial", "编号看不到就算了，第一次和第二次落点一致吗？", "位置一样也不算数，这回有没有拿另一颗替代上回那颗？"),
    ("status", "review", "不用确认扭矩，查前一处到第二回为止登记得对不对。", "前一处你给我处理一下吧。"),
)


def pairs(group):
    return [((a, q), (b, r)) for a, b, q, r in group]


def queries():
    return sorted(q for group in (BASIC, EXTRA) for pair in pairs(group) for _, q in pair)
