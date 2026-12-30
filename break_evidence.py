"""Keep the chosen action fixed and attach a second, checkable pair of time brackets.

Works on a private review_break result and the same index. Does not run any
model or replace a timestamp in that result. This is a review aid. An agreement
of model votes never establishes that the source video proves the event.
"""
import argparse
from itertools import product
import json
from pathlib import Path

from bank_query import load_index, _manifest
import bank_timeline as clock
import break_plan as spec
from duration_bounds import Span, compare
from request_journal import signature, dumps
import review_break as review


def _ints(values):
    return all(type(n) is int and n >= 0 for n in values)


def _validate(points, states, count, max_step, ticks):
    if (not _ints([max_step]) or not max_step or count < 3 or
            len(points) != 5 or not _ints(points) or len(states) != count or len(ticks) != count or
            not _ints(ticks) or any(b <= a for a, b in zip(ticks, ticks[1:])) or
            any(type(s) is not int or s not in (-1, 0, 1) for s in states)):
        raise ValueError('invalid timeline or candidate')
    l, a, i, b, d = points
    if not (l < a <= i <= b < d < count):
        raise ValueError('unordered evidence')
    if (ticks[a] - ticks[l] > max_step or ticks[d] - ticks[b] > max_step or
            any(ticks[j+1] - ticks[j] > max_step for j in range(l, d))):
        raise ValueError('gap exceeds supplied maximum')


def variants(ticks, points, states, *, radius=1, max_step):
    """Generate outward-only expansions in sample order. Never cross the witness.

    The two inner points move toward the witness. The outer points move away.
    Crossed votes must have the expected sign. The outer bracket may not cross
    a clock hole. Preserve even a disputed original, for inspection.
    """
    n = len(ticks)
    _validate(points, states, n, max_step, ticks)
    if type(radius) is not int or radius not in (0, 1, 2):
        raise ValueError('use up to two observed neighbours')
    l, a, i, b, d = points

    def walk(origin, step, stop, expected):
        yield origin
        j = origin
        for _ in range(radius):
            if j == stop:
                break
            other = j + step
            if states[other] != expected or abs(ticks[j]-ticks[other]) > max_step:
                break
            j = other
            yield j

    choices = product(walk(l, -1, 0, 1), walk(a, 1, i, -1),
                      walk(b, -1, i, -1), walk(d, 1, n-1, 1))
    for x, y, z, w in choices:
        if ticks[y]-ticks[x] <= max_step and ticks[w]-ticks[z] <= max_step:
            yield (x, y, i, z, w)


def _bounds(ticks, positions):
    x, y, _, z, w = positions
    return Span(ticks[z] - ticks[y], ticks[w] - ticks[x])


def _rank(ticks, states, old, positions, verdict, policy):
    dist = [abs(a-b) for a, b in zip(old, positions)]
    # The action is never re-ranked. Ties prefer balanced coverage and a narrow time range.
    errors = sum(states[j] != s for j, s in zip(positions, (1, -1, -1, -1, 1)))
    width = _bounds(ticks, positions)
    order = (errors, -sum(dist), max(dist), width.hi-width.lo, positions)
    return ((verdict != 'match',) + order) if policy == 'duration' else order


def choose(ticks, points, states, *, clock_rate, duration=None, radius=1, max_step, policy='context'):
    """Attach additional evidence without deciding a new action or fabricating scores.

    States are observed signs after both answer mappings agree. Unknown is zero.
    duration is None or a (comparison, positive integer seconds) pair.
    """
    if type(clock_rate) is not int or clock_rate < 1 or policy not in ('duration', 'context'):
        raise ValueError('invalid clock or selection policy')
    if duration is not None:
        if type(duration) is not tuple or len(duration) != 2 or duration[0] == 'any':
            raise ValueError('expected a duration comparison')
        op, sec = duration
        if (op not in ('lt', 'le', 'eq', 'ge', 'gt') or type(sec) is not int or not 1 <= sec <= 3600):
            raise ValueError('invalid comparison or number of seconds')
    def verdict(span):
        return 'match' if duration is None else compare(span, duration[0], duration[1]*clock_rate)

    def describe(ps):
        span = _bounds(ticks, ps)
        missing = [role for role, j, sign in zip(review.ROLES, ps, (1, -1, -1, -1, 1))
                   if states[j] != sign]
        return dict(positions=list(ps), span_ticks=[span.lo, span.hi], duration=verdict(span),
                    disputed_roles=missing, distinct_frames=len(set(ps)))

    configs = list(variants(ticks, points, states, radius=radius, max_step=max_step))
    fixed = describe(points)
    if fixed['duration'] != 'match':
        raise ValueError('duration was not supported by the initial proposal')
    ranked = [(_rank(ticks, states, points, ps, verdict(_bounds(ticks, ps)), policy), ps) for ps in configs]
    result = describe(min(ranked)[1])
    if policy == 'duration' and result['duration'] != 'match':
        raise RuntimeError('selected evidence violates the original request')
    return dict(initial=fixed, evidence=result, alternatives=len(configs),
                duration_ambiguous=sum(verdict(_bounds(ticks, ps)) == 'review' for ps in configs))


def attach(data, result, *, max_gap='4', radius=1, policy='context'):
    """Read one completed Session.ask result, validate its source, re-derive its decision.

    Use the same maximum gap as the session. Caller-owned input remains intact.
    Only read trusted local results. The receipt is not an authenticity guarantee.
    """
    _manifest(data)
    if type(radius) is not int or radius not in (0, 1, 2) or policy not in ('duration', 'context'):
        raise ValueError('invalid selection options')
    gap = clock._seconds(max_gap)
    step = int(gap * data['clock'])
    if step <= 0:
        raise ValueError('sub-tick maximum gap')
    if (result['index'] != signature(data) or result['source_id'] != data['source_id'] or
            result['mode'] not in review.MODES or result['scope'] != 'single_person_sampled_candidate'):
        raise ValueError('wrong source, mode or scope')
    selected = result['candidate']
    receipt = dict(index=result['index'], source_id=result['source_id'], request=result['request'],
                   mode=result['mode'], clock=data['clock'], max_gap=str(gap), policy=policy, radius=radius,
                   new_model_calls=0, needs_review=True)
    if selected is None:
        if result['decision'] != 'review':
            raise ValueError('inconsistent absent candidate')
        return dict(receipt, decision='review', reason=result['reason'], evidence=None)
    if result['decision'] != 'candidate' or result['reason'] != 'unique':
        raise ValueError('not a unique result')
    goal = spec.Goal(**result['interpretation']['goal'])
    for prefix, query in [('outer', spec.GRIP), ('inner', spec.TARGETS[goal.target])]:
        rec = result[prefix]
        if not rec or rec['index'] != result['index'] or rec['question'] != query:
            raise ValueError('wrong question or index')
    outer = result['outer']['events']
    inner = result['inner']['events']
    audit = review.decide(data, outer, inner, mode=result['mode'], max_gap=str(gap), duration=goal.duration)
    original = audit['candidate']
    rest = {k: v for k, v in selected.items() if k != 'evidence'}
    if original is None or signature(original) != signature(rest) or signature(audit['plan']) != signature(result['plan']):
        raise ValueError('source decision disagrees with the paid evidence')
    timeline = data['timeline']
    index = {v['frame']: i for i, v in enumerate(timeline)}
    points = [index[selected[role]['frame']] for role in review.ROLES]

    def describe(pos):
        return {role: dict(point=clock._point(timeline[j]), views=timeline[j]['views'].copy())
                for role, j in zip(review.ROLES, pos)}

    if signature(describe(points)) != signature(selected['evidence']):
        raise ValueError('evidence pixels do not belong to this source')
    states = [{'yes': 1, 'no': -1, 'unknown': 0}[item['state']] for item in outer]
    # A confirmed opposite sign in the old interval cannot be hidden by replacement frames.
    l, _, _, _, d = points
    retained = sorted(set(selected['conflicts']) |
                      {timeline[j]['frame'] for j in range(l+1, d) if states[j] == 1})
    decision = choose([v['tick'] for v in timeline], points, states, clock_rate=data['clock'],
                      duration=goal.duration, radius=radius, max_step=step, policy=policy)
    shown = decision['evidence']
    detail = describe(shown['positions'])
    # Expose sensitivity to legal alternatives even when a policy prefers to meet the time limit.
    sensitive = bool(decision['duration_ambiguous'])
    ambiguous = shown['duration'] != 'match' or sensitive
    reason = ('duration_review' if ambiguous else 'original_conflict' if retained
              else 'disputed_roles' if shown['disputed_roles'] else 'sampled_support')
    return dict(receipt, goal=goal.record(), decision='candidate' if reason == 'sampled_support' else 'review',
                reason=reason, original=describe(points), evidence=detail, comparison=decision,
                sensitive_to_endpoints=sensitive, conflicts=retained,
                original_unknown_edges=list(selected['uncertain_edges']),
                initial_disputes=list(selected['disputed_roles']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--max-gap', default='4')
    parser.add_argument('--radius', type=int, choices=(0, 1, 2), default=1)
    parser.add_argument('--policy', choices=('context', 'duration'), default='context')
    args = parser.parse_args(argv)
    out = attach(load_index(args.index), json.loads(Path(args.result).read_text(encoding='utf-8-sig')),
                 max_gap=args.max_gap, policy=args.policy, radius=args.radius)
    print(dumps(out))


if __name__ == '__main__':
    main()
