"""Constrained Chinese parser for one read-only video tool.

Raw model text is never passed to the video reader. A candidate plan has an
enum target and a bounded integer comparison. Operator checks are deliberately
incomplete; a successful parse does not certify semantic equivalence.
"""
from dataclasses import asdict, dataclass
import json
import re
from time import perf_counter
from unicodedata import normalize, category

from request_journal import signature

GRIP = '图中靠近中心的手现在是否正抓着、拿着或扶着训练用的哑铃？手只在旁边不算。'
TARGETS = {
    'phone': '图中靠近中心的手现在是否正抓着、拿着或扶着手机？手只在旁边不算。',
    'head': '图中靠近中心的手现在是否正碰着自己的头发、脸、额头或耳部？拨弄耳侧设备也算。仅仅靠近或拿着手机不算。'
}
OPS = ('any', 'lt', 'le', 'eq', 'ge', 'gt')
TOOL = 'locate_break'
REJECT = 'not_supported'
LIMIT = 144


@dataclass(frozen=True)
class Goal:
    target: str
    comparison: str = 'any'
    seconds: int = 0

    def __post_init__(self):
        if (type(self.target) is not str or self.target not in TARGETS or
                type(self.comparison) is not str or self.comparison not in OPS or
                type(self.seconds) is not int or not 0 <= self.seconds <= 3600 or
                (self.comparison == 'any') != (self.seconds == 0)):
            raise ValueError('invalid_plan')

    @property
    def duration(self):
        return None if self.comparison == 'any' else (self.comparison, self.seconds)

    def record(self):
        return asdict(self)


def clean(text):
    if type(text) is not str:
        raise ValueError('invalid_input')
    text = normalize('NFC', text).translate(str.maketrans('０１２３４５６７８９', '0123456789'))
    if (not 1 <= len(text.strip()) <= 256 or re.search(r'[<>|]', normalize('NFKC', text)) or
            any(category(c)[0] == 'C' for c in text)):
        raise ValueError('invalid_input')
    return text.strip()


def tools():
    args = dict(
        target=dict(type='string', enum=list(TARGETS), description='phone 手持手机。head 手触自己头、发、脸、耳任一处或调整耳机。'),
        comparison=dict(type='string', enum=list(OPS),
                        description='整个间隔的时长。不限 any，小于 lt，不超过 le，等于 eq，至少 ge，严格大于 gt。'),
        seconds=dict(type='integer', minimum=0, maximum=3600,
                     description='整段阈值，整秒。不限写 0。'))
    spec = dict(type='object', properties=args, required=list(args), additionalProperties=False)
    return [
        dict(type='function', function=dict(name=TOOL, description='在两手都松开训练哑铃到至少一手再次握住之间，'
             '定位一处符合要求的手部动作。只返回采样证据。', parameters=spec)),
        dict(type='function', function=dict(name=REJECT, description='不能准确表示请求的全部条件时使用。',
             parameters=dict(type='object', properties={}, additionalProperties=False)))]


def messages(text):
    return [
        dict(role='system', content='你把中文视频检索请求准确地翻译为唯一一次函数调用，不要解释。'
             '只允许放下哑铃到再次拿起这段里的一个内部动作，必须有这两个边界。'
             '用户须接受手持手机或手碰头脸这一整类，具体到手、仅某部位、手机用途、首次、最后、否定动作、次数或先后组合都不支持。'
             '时长只能限制整个间歇，不可用于限制内部动作。保留严格大于和大于等于、严格小于和小于等于的区别，注意排除语义。'
             '不能表达所有条件时调用 not_supported，不要猜。'),
        dict(role='user', content=clean(text))]


def decode(raw):
    """Parse exactly one native GLM call. Never accept a truncated generation."""
    if type(raw) is not str or len(raw) > 2048:
        raise ValueError('bad_reply')
    if raw.count('<tool_call>') != 1 or raw.count('</tool_call>') != 1:
        raise ValueError('call_count')
    prefix, _, tail = raw.partition('<tool_call>')
    if prefix.strip() and (not prefix.endswith('\n') or len(prefix) > 512 or
                           re.search(r'[<>|\x00-\x09\x0b-\x1f]', prefix)):
        raise ValueError('preamble')
    body = re.fullmatch(
        r'\s*([a-z_]+)\s*(.*?)\s*</tool_call>\s*<\|observation\|>\s*', tail, re.S)
    if not body:
        raise ValueError('wrong_stop')
    name, rest = body.groups()
    if name == REJECT and not rest:
        return None
    if name != TOOL:
        raise ValueError('wrong_tool')
    args = {}
    while rest:
        arg = re.match(r'\s*<arg_key>\s*([a-z_]+)\s*</arg_key>\s*<arg_value>\s*'
                       r'([^<>]{1,32}?)\s*</arg_value>\s*', rest)
        if not arg:
            raise ValueError('bad_argument')
        k, v = arg.groups()
        if k in args or k not in ('target', 'comparison', 'seconds'):
            raise ValueError('bad_key')
        if v.startswith('"'):
            try:
                v = json.loads(v)
            except ValueError:
                raise ValueError('bad_quote') from None
        if k == 'seconds':
            if not re.fullmatch(r'0|[1-9][0-9]{0,3}', v):
                raise ValueError('not_whole_seconds')
            v = int(v)
        args[k] = v
        rest = rest[arg.end():]
    if len(args) != 3:
        raise ValueError('missing_field')
    return Goal(**args)


def generate(reader, text):
    """One unbatched local query with the model's own tool-use template."""
    started = perf_counter()
    torch, model = reader.torch, reader.model
    tok = reader.processor.tokenizer
    prompt = tok.apply_chat_template(messages(text), tools=tools(), tokenize=False,
                                     enable_thinking=False, add_generation_prompt=True)
    if '<tool_call>' not in prompt or '<think></think>' not in prompt or '/nothink' not in prompt:
        raise ValueError('unexpected GLM tool template')
    stop = model.generation_config.eos_token_id
    stops = stop if isinstance(stop, list) else [stop]
    if not stops or any(type(v) is not int for v in stops):
        raise ValueError('missing stop configuration')
    x = tok([prompt], return_tensors='pt', add_special_tokens=False, return_token_type_ids=False)
    x = x.to(reader.device)
    size = int(x.input_ids.shape[1])
    if size > 2048:
        raise ValueError('prompt too long')
    with torch.inference_mode():
        seq = model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask,
                             do_sample=False, use_cache=True, max_new_tokens=LIMIT,
                             pad_token_id=tok.pad_token_id, eos_token_id=stops)
    ids = seq[0, size:].tolist()
    raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(answer=raw, stop=bool(ids and ids[-1] in stops), prompt=signature(prompt),
                input_tokens=size, output_tokens=len(ids), max_tokens=LIMIT, elapsed=perf_counter()-started)


# A conservative lexical baseline. Keep separate from model decisions.
# It catches explicit operators, not arbitrary logical negation.
OPS_ZH = {
    '不超过': 'le', '不多于': 'le', '至多': 'le', '不高于': 'le', '最多': 'le', '小于等于': 'le',
    '不长于': 'le', '不大于': 'le', '不短于': 'ge', '不小于': 'ge', '不低于': 'ge',
    '至少': 'ge', '不少于': 'ge', '最低': 'ge', '大于等于': 'ge',
    '多于': 'gt', '超过': 'gt', '高于': 'gt', '长于': 'gt', '大于': 'gt',
    '少于': 'lt', '小于': 'lt', '低于': 'lt', '短于': 'lt', '不到': 'lt', '不足': 'lt',
    '恰好': 'eq', '正好': 'eq', '刚好': 'eq', '等于': 'eq'
}
NUM = r'[0-9零〇一二两三四五六七八九十百千]+'
NEGATE = dict(ge='lt', le='gt', lt='ge', gt='le')


def number(s):
    if re.fullmatch(r'[1-9][0-9]{0,3}', s):
        return int(s)
    digits = dict(zip('零一二三四五六七八九', range(10)), 两=2, 〇=0)
    units = {'千': 1000, '百': 100, '十': 10}
    total, last, pending = 0, 10000, None
    for i, c in enumerate(s):
        if c in digits:
            if pending not in (None, 0):
                return None
            pending = digits[c]
        elif c in units and units[c] < last and (pending or i == 0 and c == '十'):
            last = units[c]
            total += (pending or 1) * last
            pending = None
        else:
            return None
    return total + (pending or 0)


def extract_time(text):
    """'ambiguous' defers to review, 'implicit' needs the model, 'literal' can veto a guess."""
    s = re.sub(r'\s+', '', text)
    if re.search(r'\d[.点到至~\-]\d|[零〇一二两三四五六七八九]点[零〇一二两三四五六七八九]|毫秒|小时|刻钟', s):
        return 'ambiguous', None
    times = list(re.finditer('('+NUM+')(分钟|分半|秒)(?!钟表)', s))
    times = [m for m in times if not (m.group(0) == '一秒' and s[:m.start()].endswith(('哪', '的')))]
    if not times:
        if re.search(r'\d|分钟|分半|秒', s.replace('哪一秒', '').replace('哪秒', '').replace('的一秒', '')):
            return 'ambiguous', None
        return 'literal', ('any', 0)
    if len(times) != 1:
        return 'ambiguous', None
    m, = times
    n = number(m[1])
    if n is None:
        return 'ambiguous', None
    n = n if m[2] == '秒' else n*60 + (30 if m[2] == '分半' else 0)
    if not 0 < n <= 3600 or re.search(r'\d|秒半|分半钟', s[:m.start()] + s[m.end():]) or s[m.end():].startswith('半'):
        return 'ambiguous', None
    before, after = s[:m.start()], s[m.end():]
    for term in sorted(OPS_ZH, key=len, reverse=True):
        if before.endswith(term):
            op = OPS_ZH[term]
            context = before[:-len(term)]
            if context.endswith(('去掉', '排除', '不要', '别', '并非')):
                op = NEGATE.get(op)
            if re.match(r'(?:的|者|时间|那段)*(?:不看|不要|排除)', after):
                op = NEGATE.get(op)
            if op:
                return 'literal', (op, n)
            break
    for term, op in [('以上','ge'), ('起','ge'), ('以内','le'), ('以下','le'), ('多','gt')]:
        if after.startswith(term):
            return 'literal', (op, n)
    return 'implicit', n


def scope(text):
    """Return a veto reason or None. No semantic guarantee for unrecognised paraphrases."""
    if re.search(r'左手|右手|左腕|右腕|左边|右边|一只?手.*另一|(?:左|右)(?:耳|脸|眼)|'
                 r'鼻子|耳垂|下巴|嘴巴|仅.*头发|只(?:碰|摸|触)|拨打|打电话|解锁|屏幕|通话|看手机|'
                 r'第一(?:个|次)|最后一次|最早|最晚|最久|最长|最短|第[一二三四五六七八九\d]|'
                 r'一共|累计|几次|多久|几公斤|几斤|重量|几组|一直|从没|从未|没有(?:手机|拿|摸|碰)|'
                 r'靠近|接近|没碰|地上|水瓶|椅背|遥控|删除|删掉|发送|发到|云端|上传|修改|下载|'
                 r'(?:手持|摸|碰|拿着?|触摸)(?:着|过)?(?:手?机|头|脸|头脸)(?:至少|不超过|超过|持续|长达|\d)', text):
        return 'unsupported_modifier'
    if '哑铃' not in text:
        return 'missing_object'
    if not re.search(r'放下|松手|松开|放开|放回|搁下|脱手|撂下|不再握|手离开|放掉|卸下|松掉', text):
        return 'missing_release'
    if not re.search(r'拿起|上手|回手|(?:重新|再|又|再次|下一次|下次).{0,6}(?:握|持|拿|提|抓|举|拾|捡)|抓起|抓回|捡起|拾起|提起', text):
        return 'missing_grip'
    if not re.search(r'手机|头脸|脑袋|头部|面部|脸|头发|发梢|头顶|耳机|耳朵|摸头|碰头', text):
        return 'missing_target'
    if re.search(r'(?:摸|碰|触|调整)(?:了|过|到|着|自己的)*[一二两]?(?:耳机|耳朵|头发|额头|脸)(?![或和、])', text) and not re.search(
            r'头脸|头.{0,6}脸|脸.{0,6}头|头部|脑袋', text):
        return 'only_one_part'
    if re.search(r'手机', text) and re.search(r'头脸|头发|面部|耳朵|耳机|额头|碰脸|擦脸', text):
        return 'multiple_targets'
    if re.search(r'(?:拿起|握住|抓住)(?:了|了这对|这对)?哑铃.*(?:放下|松开)', text):
        return 'other_order'
    if re.search(r'(?:手机|头脸)(?:放下|松开)|(?:放下|松开)手机', text):
        return 'other_object'
    return None


def rule(text):
    """Standalone baseline. It never falls back to a model or a known answer."""
    s = clean(text)
    if scope(s):
        return None
    start = re.search(r'放下|放开|松开|搁下|松手|脱手', s)
    if not start or not re.search(r'拿了?起|握住|握上|抓住|抓起|上手|再握', s[start.end():]):
        return None
    targets = []
    if '手机' in s and re.search(r'手持|拿|握|手上|手里|手中', s):
        targets.append('phone')
    if re.search(r'头脸|头发|头或(?:者)?脸|头部|脸部|耳朵|面部|额头', s) and re.search(r'碰|摸|触|擦', s):
        targets.append('head')
    how, val = extract_time(s)
    return Goal(targets[0], *val) if len(targets) == 1 and how == 'literal' else None


def guard(text, goal):
    """A guard can withhold execution but cannot fix the proposed plan."""
    s = clean(text)
    reason = scope(s)
    if reason:
        return reason
    if goal.target == 'phone' and '手机' not in s or goal.target == 'head' and '手机' in s:
        return 'different_object'
    how, val = extract_time(s)
    if how == 'ambiguous':
        return 'time_not_unique'
    if how == 'literal' and val != (goal.comparison, goal.seconds):
        return 'different_operator_or_number'
    if how == 'implicit' and goal.seconds != val:
        return 'different_number'
    return None


def interpret(text, response):
    s = clean(text)
    if response.get('stop') is not True:
        return None, 'truncated'
    try:
        plan = decode(response['answer'])
    except (ValueError, KeyError) as ex:
        return None, 'format_'+str(ex)
    if plan is None:
        return None, 'declined'
    reason = guard(s, plan)
    return (None, reason) if reason else (plan, 'supported')
