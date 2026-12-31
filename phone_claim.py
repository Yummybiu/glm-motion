"""An explicit four-row, same-pixel check of phone and handle claims.

The expensive 15-row variant measures additional controls. The short form
reports exactly the four prompts it ran and never manufactures other scores.
"""
from __future__ import annotations

from hand_evidence import prompts, align
from hand_reader import read, select
from contact_check import margins
from request_journal import signature


KEYS = ('phone0', 'phone1', 'grip0', 'grip1')


def evidence(rows):
    if type(rows) not in (list, tuple) or len(rows) not in (4, 15):
        raise ValueError('expected 4 or 15 hand verdicts')
    if len(rows) == 15:
        d = align(rows)
        questions, order = d['questions'], d['order']
    else:
        def pair(x):
            z = margins(x)
            return list(z) if z is not None else None
        questions = dict(phone=pair(rows[:2]), grip=pair(rows[2:]))
        order = signature(select(KEYS))
    phone, grip = questions['phone'], questions['grip']
    if phone is None or grip is None:
        reason = 'invalid_verdict'
    elif min(grip) > 0:
        reason = 'possible_grip'
    elif .5*phone[0]+.5*phone[1] > 0:
        reason = 'supported'
    else:
        reason = 'unconfirmed'
    return dict(eligible=reason=='supported', reason=reason, phone=phone,
                grip=grip, prompt_digest=order, rows=len(rows))


def instructions(mode):
    if mode == 'short':
        return select(KEYS)
    if mode == 'full':
        return list(prompts())
    raise ValueError('expected short or full hand verification')


def score(model, processor, pixels, *, mode='short', batch=1, check=True):
    expected = instructions(mode)
    rows, cost = read(model, processor, pixels, batch=batch, check=check,
                      only=[key for key, _ in expected])
    decisions = [evidence(row) for row in rows]
    if (len(decisions) != len(pixels) or cost['prompts'] != signature(expected)
            or any(t['prompt_digest'] != cost['prompts'] for t in decisions)):
        raise ValueError('verification layout changed')
    return rows, decisions, cost
