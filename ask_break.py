"""Find one supported wrist observation in a timed break. Local, single-person clips only."""
import argparse
from contextlib import nullcontext
from time import perf_counter

import bank_query
import bank_timeline
import break_plan
from episode_video import digest
from request_journal import dumps, signature
from row_bank import RowBank
from visual_bank import VisualBank


def plan(text, reader, *, _generate=break_plan.generate):
    """No access to images, PTS, labels, paths or budgets in the text model's prompt."""
    text = break_plan.clean(text)
    record = _generate(reader, text)
    goal, reason = break_plan.interpret(text, record)
    return goal, dict(status=reason, goal=goal.record() if goal else None,
                      model=reader.producer, text=signature(text), prompt=record['prompt'],
                      input_tokens=record['input_tokens'], output_tokens=record['output_tokens'],
                      stop=record['stop'], elapsed=record['elapsed'])


def ask(text, data, reader, bank, *, max_views, max_gap='4',
        _generate=break_plan.generate, _ask=bank_timeline.ask):
    started = perf_counter()
    text = break_plan.clean(text)
    limits = bank_timeline.bounds(data, row_storage=isinstance(bank, RowBank))
    gap = str(bank_timeline._seconds(max_gap))
    if type(max_views) is not int or max_views < limits['minimum']:
        raise ValueError('cannot afford the outer scan')
    if reader.producer != data['producer']:
        raise ValueError('incompatible reader')
    goal, trace = plan(text, reader, _generate=_generate)
    receipt = dict(interpretation=trace, index=limits['first']['index'],
                   source_id=data['source_id'], scope='one_candidate_on_sampled_clock')
    if goal is None:
        reply = dict(decision='review', reason=trace['status'], candidate=None,
                     result=None, used_views=0)
    else:
        outer = break_plan.GRIP
        inner = break_plan.TARGETS[goal.target]
        result = _ask(data, reader, bank, outer, inner, max_views=max_views,
                      max_gap=gap, duration=goal.duration)
        bill = result['budget']
        if (result['index'] != receipt['index'] or result['source_id'] != receipt['source_id']
                or result['questions'] != [outer, inner] or result['max_gap'] != gap
                or result['plan'].get('duration') != (dict(op=goal.comparison, seconds=goal.seconds)
                                                       if goal.duration else None)
                or bill['limit'] != max_views or bill['model_rows'] > max_views
                or bill['model_rows'] < limits['minimum']
                or bill['query_prefills'] != 2*bill['model_rows']):
            raise ValueError('mismatched result')
        reply = dict(decision=result['decision'], reason=result['reason'], candidate=result['candidate'],
                     result=result, used_views=bill['model_rows'])
    key = signature(dict(index=receipt['index'], text=trace['text'], prompt=trace['prompt'],
                         model=reader.producer, gap=gap, limit=max_views, goal=trace['goal'],
                         versions=[digest(__file__), digest(break_plan.__file__)],
                         execution=reply['result']['request'] if reply['result'] else None))
    return dict(**receipt, **reply, request=key, elapsed=perf_counter()-started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--index')
    files = parser.add_mutually_exclusive_group()
    files.add_argument('--bank')
    files.add_argument('--rows')
    parser.add_argument('--max-views', type=int)
    parser.add_argument('--max-gap', default='4')
    args = parser.parse_args(argv)
    try:
        text = break_plan.clean(args.query)
        bank_timeline._seconds(args.max_gap)
    except ValueError as e:
        parser.error(str(e))
    if args.plan_only:
        _, preview = plan(text, bank_query.local_reader(args.model))
        print(dumps(preview))
        return
    if not (args.index and (args.bank or args.rows) and args.max_views):
        parser.error('provide --index, --bank or --rows, and --max-views')
    data = bank_query.load_index(args.index)
    if args.max_views < bank_timeline.bounds(data)['minimum']:
        parser.error('insufficient views for the first question')
    reader = bank_query.local_reader(args.model)
    ctx = (RowBank(args.rows, read_only=True) if args.rows else
           nullcontext(VisualBank(args.bank, read_only=True)))
    with ctx as bank:
        print(dumps(ask(text, data, reader, bank, max_views=args.max_views, max_gap=args.max_gap)))


if __name__ == '__main__':
    main()
