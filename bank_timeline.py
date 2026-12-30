"""Ask a wrist question inside a bounded break in a second wrist activity.

The model reads each view, with both answer orders. The timeline and budget
are enforced by code. Results are candidates on a sampled clock, never a
claim about uninterrupted physical contact or a whole-video negative.
"""
import argparse
from contextlib import nullcontext
from fractions import Fraction
from math import isfinite
from time import perf_counter

import bank_query as b
import bank_shortlist as s
from episode_video import digest
from duration_bounds import Span, compare
from request_journal import dumps, signature
from row_bank import RowBank
from visual_bank import VisualBank


def _seconds(value):
    try:
        if type(value) not in (str, int):
            raise ValueError
        x = Fraction(value)
        if x <= 0:
            raise ValueError
        return x
    except (ValueError, ZeroDivisionError):
        raise ValueError('supply a positive integer, decimal string or fraction') from None


def _text(question):
    if (type(question) is not str or not question.strip() or len(question) > 256 or
            '<|' in question or '|>' in question):
        raise ValueError('supply a short literal question')


def _point(sample):
    return {k: sample[k] for k in ('frame', 'pts', 'tick')}


def _events(data, samples, expected):
    b._manifest(data)
    if len(samples) != len(expected):
        raise ValueError('incomplete evidence')
    known = {x['frame']: x for x in data['timeline']}
    if expected != sorted(set(expected)):
        raise ValueError('invalid frame order')
    for ref, item in zip(expected, samples):
        if (ref not in known or _point(known[ref]) != _point(item) or
                any(type(item[k]) is not int for k in ('frame', 'pts', 'tick')) or
                item['state'] not in ('yes', 'no', 'unknown')):
            raise ValueError('mismatched index, time, frame or state')
        if item['state'] == 'yes':
            v = item['margin']
            if type(v) not in (float, int) or not isfinite(v) or v <= 0:
                raise ValueError('invalid supporting margin')
        elif item['margin'] is not None:
            raise ValueError('unexpected positive margin')


def duration_filter(plan, clock, duration):
    """Only ask about a witness where both duration bounds certify the comparison."""
    if duration is None:
        return plan
    if (type(duration) is not tuple or len(duration) != 2
            or type(clock) is not int or clock < 1
            or duration[0] not in ('le', 'ge', 'lt', 'gt', 'eq')
            or type(duration[1]) is not int or not 1 <= duration[1] <= 3600):
        raise ValueError('expected an operator and 1..3600 whole seconds')
    op, seconds = duration
    keep, blocked = [], list(plan['blocked'])
    for item in plan['windows']:
        state = compare(Span(*item['span_ticks']), op, seconds*clock)
        if state == 'match':
            keep.append(item)
        else:
            blocked.append(dict(before=item['edges'][0]['frame'], after=item['edges'][-1]['frame'],
                                span_ticks=item['span_ticks'], reason='duration_'+state))
    return dict(windows=keep, blocked=blocked, frames=[f for win in keep for f in win['frames']],
                duration=dict(op=op, seconds=seconds))


def intervals(data, outer, *, max_gap='4', duration=None):
    """Build disjoint [yes, no, ..., no, yes] windows.

    Consecutive yes observations bound a possible break. Unknown observations
    at the edges widen transition brackets. An unknown *between* two no
    observations invalidates the whole candidate, even if other views look good.
    """
    rows = data['timeline']
    _events(data, outer, [r['frame'] for r in rows])
    gap = _seconds(max_gap) * data['clock']
    left = None
    valid = []
    blocked = []
    for j, obs in enumerate(outer):
        if obs['state'] != 'yes':
            continue
        if left is not None and j > left+1:
            interior = range(left+1, j)
            no = [i for i in interior if outer[i]['state'] == 'no']
            reason = None
            if not no:
                reason = 'no_confirmed_break'
            elif any(outer[i+1]['tick']-outer[i]['tick'] > gap for i in range(left, j)):
                reason = 'clock_gap'
            elif no[-1]-no[0]+1 != len(no):
                reason = 'unknown_inside'
            elif (outer[no[0]]['tick'] - outer[left]['tick'] > gap or
                  outer[j]['tick'] - outer[no[-1]]['tick'] > gap):
                reason = 'wide_transition'
            if reason:
                blocked.append(dict(before=outer[left]['frame'], after=obs['frame'], reason=reason))
            else:
                endpoints = [left, no[0], no[-1], j]
                a, u, v, d = [_point(outer[i]) for i in endpoints]
                valid.append(dict(edges=[a, u, v, d], frames=[outer[i]['frame'] for i in no],
                                  unknown_edges=[outer[i]['frame'] for i in interior if i not in range(no[0], no[-1]+1)],
                                  span_ticks=[v['tick']-u['tick'], d['tick']-a['tick']]))
        left = j
    plan = dict(windows=valid, blocked=blocked, frames=[i for x in valid for i in x['frames']])
    return duration_filter(plan, data['clock'], duration)


def finish(data, outer, inner, *, max_gap='4', duration=None):
    """Return five witness roles and the original timestamps, with explicit abstentions."""
    plan = intervals(data, outer, max_gap=max_gap, duration=duration)
    _events(data, inner, plan['frames'])
    rows = {i: x for x in plan['windows'] for i in x['frames']}
    votes = [x for x in inner if x['state'] == 'yes']
    best = max((x['margin'] for x in votes), default=None)
    winners = [x for x in votes if x['margin'] == best]
    reason = ('no_bounded_break' if not rows else 'no_confirmed_witness' if not winners
              else 'tied_witnesses' if len(winners) > 1 else 'unique')
    hit = None
    if not rows:
        causes = {x['reason'] for x in plan['blocked']}
        if 'duration_review' in causes:
            reason = 'duration_review'
        elif 'duration_exclude' in causes:
            reason = 'duration_excluded'
    if len(winners) == 1:
        witness = winners[0]
        chosen = rows[witness['frame']]
        a, u, v, d = chosen['edges']
        hit = dict(before=a, first_negative=u, witness=_point(witness), last_negative=v, after=d,
                   span_ticks=chosen['span_ticks'], clock=data['clock'], margin=best,
                   distinct_frames=len({a['frame'], u['frame'], v['frame'], d['frame'], witness['frame']}),
                   uncertain_edges=chosen['unknown_edges'])
    return dict(decision='candidate' if hit else 'review', reason=reason, candidate=hit, plan=plan,
                unknown_witnesses=[x['frame'] for x in inner if x['state'] == 'unknown'],
                tied_frames=[x['frame'] for x in winners] if len(winners) > 1 else [])


def bounds(data, *, row_storage=False):
    b._manifest(data)
    first = s.quote(data, [r['frame'] for r in data['timeline']], row_storage=row_storage)
    return dict(first=first, minimum=first['model_rows'], ceiling=2*first['model_rows'],
                units='decoder rows including padding, two orders per row')


def ask(data, reader, bank, outer, inner, *, max_views, max_gap='4', duration=None, _ask=s.ask):
    """The actual stage-two bill depends on the first reply. Never silently trim evidence."""
    start = perf_counter()
    _text(outer)
    _text(inner)
    if outer.strip() == inner.strip():
        raise ValueError('the witness and boundary must use different questions')
    limit = str(_seconds(max_gap))
    duration_filter(dict(windows=[], blocked=[]), data['clock'], duration)
    by_row = isinstance(bank, RowBank)
    estimate = bounds(data, row_storage=by_row)
    first = estimate['first']
    if type(max_views) is not int or max_views < estimate['minimum']:
        raise ValueError('cannot pay for the outer scan')
    if reader.producer != data['producer']:
        raise ValueError('index belongs to a different reader')

    def run(question, cost):
        reply = _ask(data, reader, bank, question, cost['frames'], max_views=cost['model_rows'])
        if (reply['index'] != first['index'] or reply['question'] != question or reply['budget'] != cost or
                reply['total_prefills'] != cost['query_prefills'] or reply['visual_encoder_calls'] != 0):
            raise ValueError('unexpected reader result or charge')
        return reply

    gate = run(outer, first)
    plan = intervals(data, gate['events'], max_gap=limit, duration=duration)
    cost = s.quote(data, plan['frames'], row_storage=by_row) if plan['frames'] else None
    need = estimate['minimum'] + (cost['model_rows'] if cost else 0)
    second = None
    if need > max_views:
        result = dict(decision='review', reason='insufficient_budget', candidate=None, plan=plan)
    else:
        if cost:
            second = run(inner, cost)
        result = finish(data, gate['events'], second['events'] if second else [],
                        max_gap=limit, duration=duration)
    used = estimate['minimum'] + (cost['model_rows'] if second else 0)
    import duration_bounds
    request = signature(dict(index=first['index'], questions=[outer, inner], max_gap=limit, duration=duration,
                             implementation=[digest(__file__), digest(duration_bounds.__file__)], outer=gate['request'],
                             inner=None if second is None else second['request'], max_views=max_views))
    return dict(**result, scope='bounded_sampled_breaks_only', index=first['index'],
                source_id=data['source_id'], max_gap=limit, request=request,
                budget=dict(limit=max_views, model_rows=used, needed=need, full=estimate['ceiling'],
                            query_prefills=2*used, inner_quote=cost),
                questions=[outer, inner], outer=gate, inner=second, elapsed=perf_counter()-start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True)
    parser.add_argument('--model')
    files = parser.add_mutually_exclusive_group()
    files.add_argument('--bank')
    files.add_argument('--rows')
    parser.add_argument('--outer', help='yes/no question for the surrounding activity')
    parser.add_argument('--inner', help='yes/no question for the witness inside the break')
    parser.add_argument('--max-gap', default='4')
    parser.add_argument('--max-views', type=int)
    parser.add_argument('--quote', action='store_true')
    args = parser.parse_args(argv)
    data = b.load_index(args.index)
    limits = bounds(data, row_storage=bool(args.rows))
    if args.quote:
        print(dumps(limits))
        return
    if not args.model or not (args.rows or args.bank) or args.max_views is None:
        parser.error('provide --model, --bank or --rows, and --max-views')
    try:
        _text(args.outer)
        _text(args.inner)
        _seconds(args.max_gap)
    except ValueError as exc:
        parser.error(str(exc))
    if args.outer.strip() == args.inner.strip() or args.max_views < limits['minimum']:
        parser.error('provide distinct questions and a sufficient outer budget')
    opened = (RowBank(args.rows, read_only=True) if args.rows else
              nullcontext(VisualBank(args.bank, read_only=True)))
    with opened as bank:
        result = ask(data, b.local_reader(args.model), bank, args.outer, args.inner,
                     max_views=args.max_views, max_gap=args.max_gap)
        print(dumps(result))


if __name__ == '__main__':
    main()
