"""Parse one explicit duration. Do not get the number from the language model.

Only a compact subset of Chinese expressions is recognised. A value of 0 means
no limit was specified. None means a limit cannot be represented unambiguously.
"""
from dataclasses import dataclass
import re
from unicodedata import normalize

from break_plan import Goal, NEGATE, NUM, OPS_ZH, clean, number

# User text is always kept separately for neural interpretation.
MARK = '§'
DUR = re.compile(
    r'半分钟|(' + NUM + r')分(?:钟)?(?:半(?:钟)?|(' + NUM + r')秒钟?)?'
    r'|(' + NUM + r')(?:秒钟?|s(?![a-z]))')
OPS = {**OPS_ZH, '最少': 'ge', '满了': 'ge', '满': 'ge', '得有': 'ge',
       '到达': 'ge', '达到': 'ge', '不满': 'lt', '多过': 'gt',
       '短过': 'lt', '整整': 'eq', '恰为': 'eq', '顶多': 'le',
       '不能超过': 'le', '不能少于': 'ge', '至少要有': 'ge'}
CMP = '|'.join(map(re.escape, sorted(OPS, key=len, reverse=True)))
SUBJECT = r'哑铃|组间|全程|休息|间隔|空档|空当|间歇|时长|这一段|整段|间隙|松开到|相隔|一来一回|空隙'
TARGET = r'手机|头脸|头发|面部|头部|额头|耳朵|脸|脑袋|摸头|接触头'
RELEASE = r'放下|松手|松开|松了|放开|放回|搁下|脱手|离手|撂下|不再握|手离开|放掉|卸下|松掉|放到地上|放到架上|放在地上'
GRIP = r'拿了?起|上手|回手|(?:重新|再|又|再次|下一次|下次).{0,6}(?:握|持|拿|提|抓|举|拾|捡)|抓起|握住|握上|抓回|抓住|捡起|拾起|提起|抄起'
REJECT = (
    r'左右手|左手|右手|左腕|右腕|左边|右边|左侧|右侧|(?:左|右)(?:耳|脸|眼)|哪只手|'
    r'鼻子|耳垂|下巴|嘴巴|脸颊|眼睛|只(?:碰|摸|触)|解锁|屏幕|拨打|通话|打电话|看手机|'
    r'第一(?:个|次)|最后一次|最早|最晚|最久|最长|最短|第[一二三四五六七八九\d]|'
    r'一共|累计|几次|多久|几公斤|几斤|重量|几组|一直|从没|从未|没有(?:手机|拿|摸|碰)|'
    r'没摸|没碰|差一点|靠近|接近|只要.*头发|耳机盒|另一人|给别人|'
    r'另一只?手|几下|连续两组|(?:两|多)台|[一二三四五六七八九\d]次的|掏出|换手|挡住|(?:红|白|黑|蓝|黄)色|'
    r'删除|删掉|发送|发到|云端|上传|修改|下载|存成|剪成|导出|水瓶|椅背|遥控|不接触')


@dataclass(frozen=True)
class Terms:
    seconds: int | None
    op: str | None
    masked: str
    inner: bool
    blocked: str | None


def _limit(match):
    if match[0] == '半分钟':
        return 30
    minutes, seconds, pure = match.groups()
    if any(re.match('[零〇]', x) for x in match.groups() if x):
        return None
    if pure:
        n = number(pure)
    else:
        n = number(minutes)
        if not n or match[0].endswith('分'):
            # A bare 分 is also used in scores and ordinal phrases.
            return None
        extra = number(seconds) if seconds else (30 if '半' in match[0] else 0)
        if extra is None or extra >= 60:
            return None
        n = n*60 + extra
    return n if n and 0 < n <= 3600 else None


def _amount(s):
    if MARK in s or re.search(r'\d[.:至到~\-]\d|[零〇一二两三四五六七八九\d]点[零〇一二两三四五六七八九\d]|'
                               r'毫秒|小时|刻钟|(?:负|[-+])[零〇一二两三四五六七八九十\d]|'
                               r'\d+分之|[一二三四五六七八九十]+(?:到|至)[零一二三四五六七八九十]', s):
        return None, s
    # These are wh-words or a request for one witness, not one-second limits.
    raw = re.sub('哪一?秒钟?|某一秒|的一秒(?:钟)?(?=$|[。？?，,！])', '某时刻', s)
    spans = list(DUR.finditer(raw))
    masked = DUR.sub(MARK, raw)
    if re.search(r'\d|分钟|分半|秒|半分|[0-9]s|§半|§多钟|大约|大概|差不多|左右|约莫|秒表|个钟', masked):
        return None, masked
    if not spans:
        return 0, masked
    values = {_limit(x) for x in spans}
    if len(values) != 1 or None in values:
        return None, masked
    if len(spans) > 1 and not re.search('含|不含|恰好|刚好|算|排除', masked):
        return None, masked
    return values.pop(), masked


def operator(s):
    """Closed-form comparison only when a known pattern is present."""
    if MARK not in s:
        return 'any'
    before, _, after = s.partition(MARK)
    if re.search('(?:不含|排除|不要|不算)(?:恰好|刚好|等于)?§', after):
        exclude = True
    else:
        exclude = False
    if re.match(r'(或(?:者)?更长|或?以上|起|及以上)', after):
        return 'ge'
    if re.match(r'(或(?:者)?更短|或?以下|及以下|以内|内)', after):
        return 'lt' if exclude else 'le'
    if re.match('多|长', after):
        return 'gt'
    if before.endswith('比') and after.startswith('短'):
        return 'lt'
    if before.endswith('连') and re.match('都?(?:没到|不到)', after):
        return 'lt'
    if re.match('和更短的都不看', after):
        return 'gt'
    m = re.search('(' + CMP + ')$', before)
    if not m:
        return None
    how = OPS[m[0]]
    clause = before[:m.start()]
    if clause.endswith(('去掉', '排除', '不要', '别', '并非')) or re.match(
            '(?:的|者|时间|那段)*(?:不看|不要|排除)', after):
        how = NEGATE.get(how)
    if exclude:
        how = {'ge': 'gt', 'le': 'lt'}.get(how)
    return how


def _inner(s):
    if MARK not in s:
        return False
    prefix = s.split(MARK)[0]
    target = max((m.end() for m in re.finditer(TARGET, prefix)), default=-1)
    gap = max((m.end() for m in re.finditer(SUBJECT + '|' + GRIP + '|' + RELEASE, prefix)), default=-1)
    if target <= gap:
        return False
    return len(prefix)-target <= 10 and not re.search('[。？?，,；;]', prefix[target:])


def _block(s):
    if '哑铃' not in s:
        return 'missing_anchor'
    if re.search(REJECT, s):
        return 'extra_condition'
    if re.search(r'(?:放下|松开)手机|手机(?:放下|松开|放在|掉到)', s):
        return 'wrong_anchor'
    if re.search('手机', s) and re.search('头脸|头发|面部|耳朵|耳机|额头|碰脸|擦脸|摸过?头', s):
        return 'more_than_one_target'
    return None


def terms(text):
    s = ''.join(normalize('NFKC', clean(text)).lower().split())
    n, masked = _amount(s)
    return Terms(n, operator(masked) if n is not None else None, masked, _inner(masked), _block(s))


def lexical_target(t):
    s = t.masked
    if not re.search(RELEASE, s) or not re.search(GRIP, s):
        return None
    if re.search(r'(?:哑铃.{0,3})?(?:拿起|握住|抓住)(?:了|了这对|这对)?(?:哑铃)?.{0,12}(?:放下|松开)', s) and not re.search('往前|往后|前面|后面', s):
        return None
    if '手机' in s and re.search(r'手持|拿|握|攥|手上|手里|手中|在手', s):
        return 'phone'
    if re.search('头脸|头发|头或(?:者)?脸|头部|脸部|耳朵|面部|额头|脑袋|头.{0,5}脸|脸.{0,5}头', s) and re.search('碰|摸|触|擦|挨', s):
        return 'head'
    return None


def baseline(text):
    """Expanded rules use the same time extractor and safety checks as the model."""
    t = terms(text)
    z = lexical_target(t)
    if t.blocked or t.inner or t.seconds is None or not t.op or not z:
        return None
    return Goal(z, t.op, t.seconds)
