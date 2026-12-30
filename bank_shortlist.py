"""Ask a new question only at recorded candidate frames. Never assert a whole-video absence.

This is a local reader for indices made with bank_query.py. It does not predict
when an event happens. The caller supplies a shortlist, for example the frame
IDs inside disputed intervals, or half-open time ranges in playback seconds.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import bank_query as b
import sparse_bank as sparse
from episode_video import SIZE, digest
from request_journal import dumps, signature
from visual_bank import VisualBank, tensor


def frames_between(data, ranges):
    """Resolve half-open seconds on the original rational timeline. Do not round PTS."""
    b._manifest(data)
    selected = set()
    for lower, upper in ranges:
        try:
            if any(type(x) not in (int, str) for x in (lower, upper)):
                raise ValueError
            lo = Fraction(lower)
            hi = Fraction(upper)
        except (ValueError, ZeroDivisionError):
            raise ValueError('supply seconds as exact decimals or fractions') from None
        if lo < 0 or hi <= lo:
            raise ValueError('expected 0 <= start < end')
        part = {v['frame'] for v in data['timeline']
                if lo * data['clock'] <= v['tick'] < hi * data['clock']}
        if not part:
            raise ValueError('a time range contains no indexed frame')
        selected.update(part)
    if not selected:
        raise ValueError('empty selection')
    return sorted(selected)


def _select(data, frames):
    blocks = b._manifest(data)
    ids = tuple(frames)
    if (not ids or any(type(x) is not int for x in ids) or
            len(set(ids)) != len(ids)):
        raise ValueError('supply distinct original frame numbers')
    wanted = set(ids)
    picked = [r for r in data['timeline'] if r['frame'] in wanted]
    if len(picked) != len(wanted):
        raise ValueError('only indexed frames are available')
    selected = {key for row in picked for key in row['views'].values()}
    keys = [key for layout in blocks for key in layout.pixels]
    indices = [i for i, key in enumerate(keys) if key in selected]
    return blocks, indices, sorted(ids)


def quote(data, frames, *, row_storage=False):
    layouts, indices, ids = _select(data, frames)
    c = sparse.cost(layouts, indices)
    width = 8192 if data['codec'] == 'bf16' else 4100
    if row_storage:
        c['rows_read'] = c['requested']
    return dict(**c, frames=ids, unobserved=len(data['timeline'])-len(ids),
                image_tokens=c['model_rows']*layouts[0].tokens,
                payload_bytes=c['rows_read']*layouts[0].tokens*width,
                query_prefills=2*c['model_rows'], index=signature(data))


@dataclass(frozen=True)
class _Loaded:
    layout: object
    tokens: object


def _stack(reader, values):
    return reader.torch.stack(values).to(reader.device)


def ask(data, reader, bank, question, frames, *, max_views, _read=b.read_logits,
        _tensor=tensor, _pack=_stack):
    """Budget includes padded decoder rows. Both answer orders are mandatory."""
    start = perf_counter()
    layouts, indices, ids = _select(data, frames)
    from row_bank import RowBank, stream_rows
    by_row = isinstance(bank, RowBank)
    summary = quote(data, ids, row_storage=by_row)
    if (type(max_views) is not int or max_views < summary['model_rows']):
        raise ValueError('selected groups including padding exceed --max-views')
    if reader.producer != data['producer']:
        raise ValueError('index belongs to another reader')
    if (type(question) is not str or not question.strip() or len(question) > 256 or
            '<|' in question or '|>' in question):
        raise ValueError('supply a short literal question')
    scores = {}
    prepared = {}
    blocks_read = 0
    prefills = 0
    rows_read = 0

    def pull(j, layout):
        nonlocal blocks_read, rows_read
        block = bank.get(layout, data['codec'])
        if block is None:
            raise KeyError('missing source block, resume the build')
        if block.codec != data['codec'] or block.layout != layout:
            raise ValueError('incorrect source block')
        blocks_read += 1
        rows_read += len(layout.pixels)
        return layout, _tensor(block)

    class Meter:
        def get(self, layout, codec, parts):
            nonlocal blocks_read, rows_read
            got = bank.get(layout, codec, parts)
            blocks_read += 1
            rows_read += len(got)
            return got

    if by_row:
        stream = stream_rows(layouts, indices, Meter(), data['codec'], lambda part: _tensor(part)[0])
    else:
        stream = sparse.stream(layouts, indices, pull)
    for group, layout, row_data in stream:
        n = len(row_data)
        if n not in prepared:
            prepared[n] = [reader.prepare(question, flag, SIZE, n) for flag in (False, True)]
        block = _Loaded(layout, _pack(reader, row_data))
        a, c = [_read(reader, block, p, None) for p in prepared[n]]
        if len(a) != n or len(c) != n:
            raise ValueError('incomplete decoder batch')
        prefills += 2*n
        for i in range(group.useful):
            key = layout.pixels[i]
            if key in scores:
                raise ValueError('duplicate unpadded view')
            scores[key] = (a[i], c[i])
    actual = (len(scores), blocks_read, rows_read, prefills)
    if actual != (summary['requested'], summary['source_blocks'],
                  summary['rows_read'], summary['query_prefills']):
        raise RuntimeError('unexpected query work')
    result = b.analyze(data, scores, frames=ids)
    import row_bank
    revision = [digest(p) for p in (__file__, b.__file__, sparse.__file__, row_bank.__file__)]
    request = signature(dict(index=summary['index'], question=question,
                             frames=ids, mode='selected-two', implementation=revision))
    return dict(**result, request=request, question=question, scope='selected_only',
                index=summary['index'], codec=data['codec'], budget=summary,
                elapsed=perf_counter()-start, visual_encoder_calls=0, total_prefills=prefills)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True)
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument('--frames', type=int, nargs='+')
    choose.add_argument('--seconds', nargs=2, action='append', metavar=('START', 'END'))
    parser.add_argument('--quote', action='store_true')
    io = parser.add_mutually_exclusive_group()
    io.add_argument('--bank')
    io.add_argument('--rows')
    parser.add_argument('--model')
    parser.add_argument('--question')
    parser.add_argument('--max-views', type=int)
    args = parser.parse_args(argv)
    data = b.load_index(args.index)
    frames = frames_between(data, args.seconds) if args.seconds else args.frames
    estimate = quote(data, frames, row_storage=bool(args.rows))
    if args.quote:
        print(dumps(estimate))
        return
    q = args.question
    if (not args.model or not (args.bank or args.rows) or not q or not q.strip() or
            len(q) > 256 or '<|' in q or '|>' in q or args.max_views is None):
        parser.error('supply --model, --bank or --rows, --question and --max-views')
    if args.max_views < estimate['model_rows']:
        parser.error('selected groups including padding exceed --max-views')
    from contextlib import nullcontext
    from row_bank import RowBank
    opened = (RowBank(args.rows, read_only=True) if args.rows else
              nullcontext(VisualBank(args.bank, read_only=True)))
    with opened as bank:
        reader = b.local_reader(args.model)
        print(dumps(ask(data, reader, bank, q, frames, max_views=args.max_views)))


if __name__ == '__main__':
    main()
