"""Inspect a timed single-person break with a typed query and conflicting evidence.

Only the two named predicates can be requested. Nothing here runs arbitrary model
output. All proposed clips, especially those with suppressed votes, need review.
"""
import argparse
from contextlib import nullcontext
import math
from statistics import median
from time import perf_counter

import bank_query as video
import bank_shortlist as select
import bank_timeline as clock
import break_plan as spec
import break_slots as fields
import break_terms as terms
import duration_bounds
from episode_video import digest
from request_journal import signature, dumps
from row_bank import RowBank
from visual_bank import VisualBank

MODES = ('agreement', 'sign', 'smooth', 'protected')
ROLES = ('before', 'first_negative', 'witness', 'last_negative', 'after')


def _check(item):
    """A mean is a signed score, never a probability or a new observation."""
    states = {}
    for k, hand in item['hands'].items():
        a, b = hand['orders']
        if any(type(v) not in (float, int) or not math.isfinite(v)
               for v in (a, b, hand['margin'])) or a/2 + b/2 != hand['margin']:
            raise ValueError('invalid aligned score')
        state = hand['status']
        label = 'yes' if min(a, b) > 0 else 'no' if max(a, b) < 0 else 'uncertain'
        if state not in (label, 'outside'):
            raise ValueError('inconsistent order votes')
        if state != 'outside':
            states[k] = hand['margin']
    yes = [u['margin'] for u in item['hands'].values() if u['status'] == 'yes']
    no = len(item['hands']) == 2 and all(u['status'] == 'no' for u in item['hands'].values())
    if (item['state'] != ('yes' if yes else 'no' if no else 'unknown')
            or item['margin'] != max(yes, default=None)):
        raise ValueError('inconsistent hand votes')
    if any(v > 0 for v in states.values()) or len(states) == 2:
        return max(states.values())
    return 0.


def paths(margins, locks, *, cost=2.):
    """Two-state maximum-score path. Both ends are free, exact ties stay."""
    if (not margins or len(margins) != len(locks) or type(cost) not in (float, int)
            or not math.isfinite(cost) or cost < 0
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in margins)
            or any(type(p) is not bool or (p and x <= 0) for p, x in zip(locks, margins))):
        raise ValueError('bad state evidence')
    scale = max(1e-6, median(map(abs, margins)))
    score = (0., 0.)
    back = []
    for margin, lock in zip(margins, locks):
        a, b = score
        z = math.tanh(margin / scale) * .5
        back.append((int(b-cost > a), int(a-cost <= b)))
        score = (-math.inf if lock else max(a, b-cost)-z, max(b, a-cost)+z)
    state = int(score[1] > score[0])
    route = []
    for before in reversed(back):
        route.append(bool(state))
        state = before[state]
    return route[::-1]


def _segments(events, gap):
    start = 0
    for i in range(1, len(events)):
        if events[i]['tick'] - events[i-1]['tick'] > gap:
            yield start, i
            start = i
    yield start, len(events)


def propose(data, outer, *, mode='protected', max_gap='4', duration=None):
    """Temporal inference never changes the original hand votes.

    Return all inconsistencies, not only those affecting the winning witness.
    A decoded state is not evidence for a boundary. Each endpoint still
    needs the correct sign and an internal unknown is not filled in.
    """
    if mode not in MODES:
        raise ValueError('unknown retrieval mode')
    clock._events(data, outer, [r['frame'] for r in data['timeline']])
    if any(set(row['views']) != set(x['hands']) for row, x in zip(data['timeline'], outer)):
        raise ValueError('hand keys do not match index')
    gap = clock._seconds(max_gap) * data['clock']
    scores = [_check(x) for x in outer]
    hard = [v['state'] == 'yes' for v in outer]
    if mode == 'agreement':
        out = clock.intervals(data, outer, max_gap=max_gap, duration=duration)
        return dict(**out, suppressed=[], inferred=[], signed=scores, path=None)
    path = []
    for a, b in _segments(outer, gap):
        seq = scores[a:b]
        if mode == 'sign':
            path.extend(v > 0 for v in seq)
        else:
            locks = hard[a:b] if mode == 'protected' else [False] * len(seq)
            path.extend(paths(seq, locks))
    pins = [i for i, v in enumerate(path) if v]
    frames = [e['frame'] for e in outer]
    windows, blocked = [], []
    for l, d in zip(pins, pins[1:]):
        if d <= l + 1:
            continue
        body = range(l+1, d)
        clear = [i for i in body if scores[i] < 0]
        reason = None
        if any(outer[i+1]['tick'] - outer[i]['tick'] > gap for i in range(l, d)):
            reason = 'clock_gap'
        elif scores[l] <= 0 or scores[d] <= 0:
            reason = 'inferred_endpoint'
        elif not clear:
            reason = 'no_confirmed_break'
        elif (outer[clear[0]]['tick'] - outer[l]['tick'] > gap or
              outer[d]['tick'] - outer[clear[-1]]['tick'] > gap):
            reason = 'wide_transition'
        elif any(scores[i] == 0 for i in range(clear[0], clear[-1]+1)):
            reason = 'unknown_inside'
        if reason:
            blocked.append(dict(before=frames[l], after=frames[d], reason=reason))
            continue
        u, v = clear[0], clear[-1]
        edges = [clock._point(outer[i]) for i in (l, u, v, d)]
        windows.append(dict(edges=edges, frames=frames[u:v+1],
                            unknown_edges=[frames[i] for i in body if not u <= i <= v],
                            span_ticks=[outer[v]['tick']-outer[u]['tick'], outer[d]['tick']-outer[l]['tick']]))
    out = clock.duration_filter(dict(windows=windows, blocked=blocked,
                                     frames=[i for w in windows for i in w['frames']]),
                                data['clock'], duration)
    return dict(**out, path=path, signed=scores,
                suppressed=[f for f, x, p in zip(frames, scores, path) if x > 0 and not p],
                inferred=[f for f, x, p in zip(frames, scores, path) if x <= 0 and p])


def decide(data, outer, inner, *, mode='protected', max_gap='4', duration=None):
    """Single best confirmed target in any paid, bounded window, retaining disputes."""
    plan = propose(data, outer, mode=mode, max_gap=max_gap, duration=duration)
    clock._events(data, inner, plan['frames'])
    views = {r['frame']: r['views'] for r in data['timeline']}
    for item in inner:
        if set(views[item['frame']]) != set(item['hands']):
            raise ValueError('missing inner hand')
        _check(item)
    votes = [v for v in inner if v['state'] == 'yes']
    largest = max((v['margin'] for v in votes), default=None)
    best = [v for v in votes if v['margin'] == largest]
    if not plan['windows']:
        reasons = {i['reason'] for i in plan['blocked']}
        why = ('duration_review' if 'duration_review' in reasons else
               'duration_excluded' if 'duration_exclude' in reasons else 'no_bounded_break')
    else:
        why = 'no_confirmed_witness' if not best else 'tied_witnesses' if len(best) > 1 else 'unique'
    hit = None
    if len(best) == 1:
        witness, = best
        win, = [w for w in plan['windows'] if witness['frame'] in w['frames']]
        a, u, v, d = win['edges']
        points = [a, u, clock._point(witness), v, d]
        raw = {x['frame']: x['state'] for x in outer}
        disagree = [i for i in plan['suppressed'] if a['frame'] < i < d['frame']]
        disputed = [name for name, p, expect in zip(ROLES, points, ['yes','no','no','no','yes'])
                    if raw[p['frame']] != expect]
        hit = dict(zip(ROLES, points))
        hit.update(span_ticks=win['span_ticks'], clock=data['clock'], margin=largest,
                   uncertain_edges=win['unknown_edges'], conflicts=disagree, disputed_roles=disputed,
                   distinct_frames=len({i['frame'] for i in points}),
                   two_order_support=not disputed and not disagree,
                   needs_review=True)
    return dict(decision='candidate' if hit else 'review', reason=why, candidate=hit,
                plan=plan, tied_frames=[v['frame'] for v in best] if len(best) > 1 else [])


class Session:
    """Private, in-process memo for one read-only index and one frozen reader.

    No cross-session hits. Cache exact paid scopes, including their batch shape.
    Admission is independent of cache warmth. Cached answers spend no extra rows.
    """
    def __init__(self, data, reader, bank, *, _ask=select.ask):
        self.data = data
        self.reader = reader
        self.bank = bank
        self._ask = _ask
        self.row = isinstance(bank, RowBank)
        self.limits = clock.bounds(data, row_storage=self.row)
        self.key = self.limits['first']['index']
        self.cache = {}
        self.producer = data['producer']
        if self.producer != reader.producer:
            raise ValueError('incompatible reader')
        self.revision = [digest(f) for f in (__file__, clock.__file__, spec.__file__, terms.__file__,
                                               duration_bounds.__file__, fields.__file__, select.__file__,
                                               video.__file__)]

    def _read(self, question, cost):
        if question not in (spec.GRIP, *spec.TARGETS.values()):
            raise ValueError('unknown predicate')
        key = signature(dict(question=question, cost=cost, producer=self.producer))
        hit = key in self.cache
        if not hit:
            value = self._ask(self.data, self.reader, self.bank, question, cost['frames'],
                              max_views=cost['model_rows'])
            if (value['index'] != self.key or value['question'] != question or value['budget'] != cost
                    or value['total_prefills'] != cost['query_prefills'] or value['visual_encoder_calls'] != 0):
                raise ValueError('unexpected reader result or charge')
            clock._events(self.data, value['events'], cost['frames'])
            for item in value['events']:
                _check(item)
            self.cache[key] = dumps(value)
        from json import loads
        return loads(self.cache[key]), hit

    def ask(self, text, *, max_views, max_gap='4', mode='protected', _score=fields.score):
        start = perf_counter()
        if self.key != signature(self.data) or self.reader.producer != self.producer:
            raise ValueError('changed index or reader')
        gap = str(clock._seconds(max_gap))
        if mode not in MODES or type(max_views) is not int or max_views < self.limits['minimum']:
            raise ValueError('bad retrieval mode or budget')
        goal, trace = fields.plan(text, self.reader, _score=_score)
        used, paid = 0, 0
        first = second = None
        gate = found = False
        needed = 0
        if not goal:
            result = dict(decision='review', candidate=None, plan=None, reason=trace['status'])
        else:
            first, gate = self._read(spec.GRIP, self.limits['first'])
            n = self.limits['minimum']
            used += n
            paid += 0 if gate else n
            inputs = dict(mode=mode, max_gap=gap, duration=goal.duration)
            plan = propose(self.data, first['events'], **inputs)
            cost = (select.quote(self.data, plan['frames'], row_storage=self.row) if plan['frames'] else None)
            needed = used + (cost['model_rows'] if cost else 0)
            if needed > max_views:
                result = dict(decision='review', candidate=None, plan=plan, reason='insufficient_budget')
            else:
                if cost:
                    second, found = self._read(spec.TARGETS[goal.target], cost)
                    used += cost['model_rows']
                    paid += 0 if found else cost['model_rows']
                result = decide(self.data, first['events'], second['events'] if second else [], **inputs)
        hit = result['candidate']
        if hit:
            hit['evidence'] = {k:dict(views=self._views(hit[k]['frame']), point=hit[k]) for k in ROLES}
        key = signature(dict(index=self.key, mode=mode, gap=gap, limit=max_views, versions=self.revision,
                             text=trace['text'], prompts=trace['trace']['prompts'], goal=trace['goal'],
                             evidence=[v['request'] for v in (first, second) if v]))
        return dict(**result, interpretation=trace, request=key, mode=mode, index=self.key,
                    source_id=self.data['source_id'], scope='single_person_sampled_candidate',
                    outer=first, inner=second,
                    cost=dict(limit=max_views, needed=needed, used=used, newly_computed=paid,
                              image_decoder_rows=2*paid, visual_encoder_calls=0,
                              text_prefill_tokens=trace['trace']['padded'], outer_hit=gate, inner_hit=found),
                    elapsed=perf_counter()-start)

    def _views(self, frame):
        return next(r['views'].copy() for r in self.data['timeline'] if r['frame'] == frame)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--index')
    parser.add_argument('--mode', choices=MODES, default='protected')
    parser.add_argument('--max-views', type=int)
    parser.add_argument('--max-gap', default='4')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--bank')
    group.add_argument('--rows')
    args = parser.parse_args(argv)
    text = spec.clean(args.query)
    if args.plan_only:
        print(dumps(fields.plan(text, video.local_reader(args.model))[1]))
        return
    if not (args.index and (args.bank or args.rows) and args.max_views):
        parser.error('provide --index, --bank or --rows and --max-views')
    data = video.load_index(args.index)
    if args.max_views < clock.bounds(data)['minimum']:
        parser.error('insufficient views')
    clock._seconds(args.max_gap)
    ctx = (RowBank(args.rows, read_only=True) if args.rows else
           nullcontext(VisualBank(args.bank, read_only=True)))
    with ctx as bank:
        session = Session(data, video.local_reader(args.model), bank)
        print(dumps(session.ask(text, max_views=args.max_views, mode=args.mode, max_gap=args.max_gap)))


if __name__ == '__main__':
    main()
