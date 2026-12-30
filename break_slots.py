"""Independent GLM judgments for a narrow read-only retrieval plan.

No labels, clip metadata or duration measured from video are used here.
A single text forward pass batches multiple prompts. Compare prompt count and
prefill tokens as well as wall time when comparing to autoregressive generation.
"""
from math import isfinite
from time import perf_counter

from break_plan import Goal, clean
from break_terms import terms, lexical_target, baseline
from request_journal import signature

ANNOTATION = (
    '录像检索器只能在一次松开全部哑铃后、再次握住哑铃前，定位一个满足条件的瞬间。'
    '只支持两个大类之一，手里拿手机，或手接触自己头部任何地方（脸、头发、耳都算）。'
    '只能限制整个休息的时长，不能筛里面的动作持续时间。')
EXTRAS = (
    '不能精确到手别、指定部位、工具属性、其他物体或姿势、动作起止、计数、排序、否定证据、导出或修改。'
    '用户要求全部都能满足才支持，不能用相近结果代替。')
TARGETS = dict(phone='手里握着手机', head='用手碰到自己头部或面部', other='其他或多个目标')
OPERATORS = dict(lt='短于，不含相等', le='至多，包括相等', eq='恰好相等',
                 ge='至少，包括相等', gt='长于，不含相等', other='不明确或不是单个比较条件')
CHECKS = dict(allow='能力足够，能按原话查', reject='不支持，条件不全或有超出范围的要求')
SCOPE = dict(outer='整段休息的长度', inner='内部行为的时长', other='其他或不确定')
LETTERS = 'ABCDEF'
VARIANTS = ('fields', 'first', 'second', 'agree', 'cautious', 'neural', 'target_only',
            'no_capability', 'no_scope', 'single', 'lexical', 'safety', 'no_guard',
            'rule_plus_veto', 'fallback')
BOX = '<|begin_of_box|>'


def questions(text, *, direct=False):
    """One plan per sentence. Return the meaning of every answer letter."""
    q = clean(text)
    t = terms(q)
    if t.seconds is None:
        return []
    rows = []

    def add(name, policy, desc, choices, orders=2):
        options = list(choices)
        for order in range(orders):
            keys = options if order == 0 else options[::-1]
            content = ' '.join(letter+'='+choices[k]+'。' for letter, k in zip(LETTERS, keys))
            prompt = ('用户请求：“'+q+'”\n'+desc+content+'只输出一个选项字母。')
            msgs = [dict(role='system', content=policy), dict(role='user', content=prompt)]
            rows.append(dict(key=name+str(order), labels=keys, messages=msgs))

    if direct:
        add('single', ANNOTATION+EXTRAS, '这条命令能完整执行吗？如能，应查什么？',
            dict(phone='可以执行，查拿手机', head='可以执行，查碰头脸', reject='不能完整执行'), 1)
    else:
        add('target', '识别用户要在两次哑铃操作之间看到的行为，不判断时间长短。',
            '主要寻找哪种行为？', TARGETS)
        add('capability', ANNOTATION+EXTRAS, '检索器能否完全满足要求？', CHECKS)
        if t.seconds:
            add('scope', '从原话分析数字修饰对象。放下哑铃至重新握住是整段休息，诸如拿手机等是内部行为。',
                '用户提及的时长约束的是哪一个对象？', SCOPE)
    if t.seconds:
        add('op', '只判断语言中的数学条件。注意否定、排除和恰好等于边界的情况。',
            f'对用户提到的时间条件，相对{t.seconds}秒的正确关系是什么？',
            OPERATORS, 1 if direct else 2)
    return rows


def _vote(row, values):
    keys = row['labels']
    scores = values['logits']
    first = values['first']
    if (row['key'] != values['key'] or keys != values['labels'] or
            type(scores) is not list or len(keys) != len(scores) or type(first) is not int or
            first < 0 or any(type(x) not in (int, float) or not isfinite(x) for x in scores)):
        raise ValueError('inconsistent field scores')
    if 32 <= first < 32 + len(scores):
        if scores[first-32] != max(scores):
            raise ValueError('inconsistent vocabulary winner')
        return dict(zip(keys, scores))
    return None


def combine(rows, values, method='fields'):
    """Align the meaning first, then sum logits. Exact ties are never broken by position."""
    if len(rows) != len(values):
        raise ValueError('incomplete verification')
    grouped = {}
    for req, answer in zip(rows, values):
        field, i = req['key'][:-1], int(req['key'][-1])
        votes = grouped.setdefault(field, [])
        if i != len(votes):
            raise ValueError('missing order')
        votes.append(_vote(req, answer))

    def decide(votes):
        if any(s is None for s in votes):
            return 'invalid'
        if any(set(v) != set(votes[0]) for v in votes):
            raise ValueError('non-matching labels')
        scores = {k: sum(v[k] for v in votes) for k in votes[0]}
        best = max(scores.values())
        winners = [k for k, v in scores.items() if v == best]
        return winners[0] if len(winners) == 1 else 'tied'

    result = {}
    for key, votes in grouped.items():
        if method in ('first', 'second'):
            result[key] = decide([votes[int(method == 'second')]])
        elif method == 'agree':
            z = [decide([v]) for v in votes]
            result[key] = z[0] if len(set(z)) == 1 else 'conflict'
        else:
            result[key] = decide(votes)
    return result


def decide(text, values, method='fields'):
    if method not in VARIANTS:
        raise ValueError('unknown plan strategy')
    t = terms(text)
    if method == 'lexical':
        guess = baseline(text)
        return guess, 'supported' if guess else 'rule_review', {}
    if t.seconds is None:
        return None, 'amount_unavailable', {}
    rows = questions(text, direct=(method == 'single'))
    seen = combine(rows, values, method)
    if method == 'single':
        target = seen['single']
    else:
        target = seen['target']
    op = seen.get('op', 'any')
    if method not in ('neural', 'no_guard', 'single'):
        if t.blocked:
            return None, t.blocked, seen
        if t.inner:
            return None, 'restricted_inner', seen
    if method == 'safety':
        target = lexical_target(t)
        op = t.op
    elif method == 'target_only':
        op = t.op
    elif method != 'single':
        if method != 'no_capability' and seen['capability'] != 'allow':
            return None, 'unsupported_'+seen['capability'], seen
        if t.seconds and method != 'no_scope' and seen['scope'] != 'outer':
            return None, 'scope_'+seen['scope'], seen
        if method in ('rule_plus_veto', 'fallback'):
            base = baseline(text)
            if base:
                if base.target != target or (method == 'rule_plus_veto' and base.comparison != op):
                    return None, 'disagrees', seen
                return base, 'supported', seen
            if method == 'rule_plus_veto':
                return None, 'rule_review', seen
        if op in ('invalid', 'tied', 'conflict'):
            return None, 'op_'+op, seen
        if method == 'cautious' and t.op and t.op != op:
            return None, 'comparison_disagrees', seen
        if method not in ('neural', 'no_guard') and t.op:
            op = t.op
    if target not in ('phone', 'head'):
        return None, 'no_target', seen
    if op not in ('any', 'lt', 'le', 'eq', 'ge', 'gt'):
        return None, 'no_operator', seen
    return Goal(target, op, t.seconds), 'supported', seen


def score(reader, rows):
    """Apply the native GLM chat template and retain both constrained and global winners."""
    start = perf_counter()
    if not rows:
        return dict(prompts=[], padded=0, useful=0, elapsed=0., values=[])
    tok = reader.processor.tokenizer
    if (reader.model.training or len(rows) > 8 or
            [tok.encode(c, add_special_tokens=False) for c in LETTERS] != [[i] for i in range(32, 38)]
            or tok.encode(BOX, add_special_tokens=False) != [151361]):
        raise ValueError('unexpected GLM configuration')
    fmt = [tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)+BOX for r in rows]
    if not all('/nothink' in s and '<think></think>' in s for s in fmt):
        raise ValueError('unexpected GLM template')
    torch = reader.torch
    # Explicit left padding avoids reading logits at padding positions.
    encoded = [tok.encode(s, add_special_tokens=False) for s in fmt]
    width = max(map(len, encoded))
    if width > 1024 or any(row[-1] != 151361 for row in encoded):
        raise ValueError('unexpected GLM input')
    ids = [[tok.pad_token_id]*(width-len(x)) + x for x in encoded]
    masks = [[0]*(width-len(x)) + [1]*len(x) for x in encoded]
    with torch.inference_mode():
        logs = reader.model(input_ids=torch.tensor(ids, device=reader.device),
                            attention_mask=torch.tensor(masks, device=reader.device),
                            use_cache=False, logits_to_keep=1, return_dict=True).logits[:, -1].float()
        if not torch.isfinite(logs).all():
            raise ValueError('nonfinite output')
        first = logs.argmax(dim=1).tolist()
        projected = logs[:, 32:38].tolist()
    values = [dict(key=r['key'], labels=r['labels'], logits=v[:len(r['labels'])], first=i)
              for r, v, i in zip(rows, projected, first)]
    combine(rows, values)
    return dict(prompts=list(map(signature, fmt)), useful=sum(map(len, encoded)),
                padded=len(rows)*width, values=values, elapsed=perf_counter()-start)


def plan(text, reader, *, _score=score):
    """Compute the primary policy. Invalid, unsupported and uncertain inputs all defer."""
    rows = questions(text)
    result = _score(reader, rows)
    goal, status, seen = decide(text, result['values'])
    return goal, dict(status=status, goal=goal.record() if goal else None,
                      text=signature(clean(text)), model=reader.producer,
                      seconds=terms(text).seconds, fields=seen, trace=result)
