"""Image tokens once, visual questions later. A private wrist-view search CLI.
The index manifest contains no RGB, text answer or local video path. A different
input order, batch layout, producer or codec must not produce silent cache hits.
"""
from collections import Counter
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from episode_video import Archive, SIZE, digest
from glm_visual_bank import BankReader, bind
from request_journal import dumps, signature
from visual_bank import Layout, VisualBank

SCHEMA = 'glm-wrist-timeline-v1'


def _manifest(data):
    """Validate a compact, independently readable clock and its batch layout."""
    keys = {'schema', 'source_id', 'producer', 'codec', 'batch', 'clock', 'timeline'}
    if (type(data) is not dict or set(data) != keys or data['schema'] != SCHEMA or
            data['codec'] not in ('bf16', 'int8') or
            type(data['batch']) is not int or not 1 <= data['batch'] <= 16 or
            type(data['clock']) is not int or data['clock'] < 1 or
            type(data['timeline']) is not list or len(data['timeline']) < 2):
        raise ValueError('invalid bank manifest')
    Layout(data['producer'], SIZE, (data['source_id'],))
    photos = {}
    previous = None
    origin = None
    step = None
    for row in data['timeline']:
        if (type(row) is not dict or set(row) != {'frame', 'pts', 'tick', 'views'} or
                any(type(row[k]) is not int for k in ('frame', 'pts', 'tick')) or
                row['frame'] < 0 or row['tick'] < 0 or
                (not previous and row['tick'] != 0) or
                (previous and any(row[k] <= previous[k] for k in ('frame', 'pts', 'tick'))) or
                type(row['views']) is not dict or set(row['views']) - {'0', '1'}):
            raise ValueError('bad position or hand slot')
        if origin is None:
            origin = row['pts']
        else:
            pts_step, rem = divmod(row['tick'], row['pts'] - origin)
            if rem or pts_step < 1 or step not in (None, pts_step):
                raise ValueError('source PTS and time base disagree')
            step = pts_step
        for _, key in sorted(row['views'].items()):
            Layout(data['producer'], SIZE, (key,))
            photos[key] = None
        previous = row
    if not photos:
        raise ValueError('no wrist views')
    keys = tuple(photos)
    size = data['batch']
    return tuple(Layout(data['producer'], SIZE, keys[i:i+size]) for i in range(0, len(keys), size))


def timeline(archive, producer, codec='bf16', batch=16):
    rows = [dict(frame=x['frame'], pts=x['pts'], tick=x['tick'],
                 views={k: h['rgb'] for k, h in x['hands'].items()}) for x in archive.rows]
    data = dict(schema=SCHEMA, source_id=archive.version, producer=producer,
                codec=codec, batch=batch, clock=archive.clock, timeline=rows)
    _manifest(data)
    return data


def load_index(path):
    payload = json.loads(Path(path).read_bytes())
    if (type(payload) is not dict or set(payload) != {'key', 'data'} or
            signature(payload['data']) != payload['key']):
        raise ValueError('index digest mismatch')
    _manifest(payload['data'])
    return payload['data']


def _commit(path, data):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(key=signature(data), data=data)
    with TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / 'index.tmp'
        tmp.write_bytes(dumps(payload).encode('utf8'))
        try:
            os.link(tmp, dest)
        except FileExistsError:
            if load_index(dest) != data:
                raise ValueError('index already belongs to another build') from None


def _pictures(archive, layout):
    from PIL import Image
    return [Image.frombytes('RGB', (SIZE, SIZE), data) for data in archive.pixels(layout.pixels)]


def quote(data):
    blocks = _manifest(data)
    n = sum(len(x.pixels) for x in blocks)
    return dict(positions=len(data['timeline']), unique_views=n, batches=len(blocks),
                visual_tokens=n * blocks[0].tokens, query_prefills=2*n,
                payload_bytes=n * blocks[0].tokens * (8192 if data['codec'] == 'bf16' else 4100))


def build_index(archive, reader, bank, index, codec='bf16', batch=16):
    data = timeline(archive, reader.producer, codec, batch)
    path = Path(index)
    if path.exists() and load_index(path) != data:
        raise ValueError('choose a new index for this producer, layout, archive or codec')
    if path.resolve() in (archive.path, bank.path) or archive.path == bank.path:
        raise ValueError('keep archive, bank and manifest in different files')
    start = perf_counter()
    written = 0
    for layout in _manifest(data):
        if bank.get(layout, codec) is not None:
            continue
        key, _ = reader.publish(bank, _pictures(archive, layout), SIZE, (codec,))
        if key != layout or bank.get(layout, codec) is None:
            raise ValueError('incomplete or misbound image batch')
        written += len(layout.pixels)
    _commit(index, data)
    return dict(**quote(data), index=signature(data), encoded=written,
                codec=codec, elapsed=perf_counter()-start)


def read_logits(reader, block, prepared, originals=None):
    """One replay, optionally verify all last-token logits with fresh pixels."""
    import torch
    cached = reader.forward(block.layout, block.tokens, prepared)
    if not torch.isfinite(cached).all().item():
        raise ValueError('non-finite response')
    if originals is not None:
        full = reader.full(originals, prepared)
        if not torch.equal(full, cached):
            raise ValueError('BF16 verification failed')
    data = torch.stack((cached[:, 32], cached[:, 33], cached.argmax(1).float()), dim=1)
    return [(a, b, int(token)) for a, b, token in data.tolist()]


class Loaded:
    """The two answer orders can share the exact same transferred visual block."""
    def __init__(self, block, reader):
        from visual_bank import tensor
        self.layout = block.layout
        self.tokens = tensor(block, reader.device)


def _vote(raw, reverse):
    a, b, word = raw
    if (type(word) is not int or word < 0 or
            any(type(t) not in (float, int) or not math.isfinite(t) for t in (a, b)) or
            (word == 32 and b > a) or (word == 33 and a > b) or not math.isfinite(a - b)):
        raise ValueError('invalid token score')
    delta = b-a if reverse else a-b
    return delta, word in (32, 33)


def analyze(data, scores, *, frames=None):
    """Reduce only observed positions. A repeated view never expands a supplied scope."""
    _manifest(data)
    timeline_rows = data['timeline']
    if frames is not None:
        ids = tuple(frames)
        if (not ids or any(type(i) is not int for i in ids) or
                len(set(ids)) != len(ids)):
            raise ValueError('expected distinct observed frame ids')
        selected = set(ids)
        timeline_rows = [row for row in timeline_rows if row['frame'] in selected]
        if len(timeline_rows) != len(ids):
            raise ValueError('frame outside this timeline')
    keys = {k for row in timeline_rows for k in row['views'].values()}
    if set(scores) != keys:
        raise ValueError('one score pair per ordered pixel hash required')
    choices = {}
    for k, (first, second) in scores.items():
        a, va = _vote(first, False)
        b, vb = _vote(second, True)
        status = ('outside' if not (va and vb) else 'yes' if min(a, b) > 0
                  else 'no' if max(a, b) < 0 else 'uncertain')
        choices[k] = dict(margin=a/2+b/2, status=status, orders=[a, b])
    points = []
    for row in timeline_rows:
        view = {side: choices[digest] for side, digest in sorted(row['views'].items())}
        yes = [x['margin'] for x in view.values() if x['status'] == 'yes']
        state = ('yes' if yes else 'no' if len(view) == 2 and all(x['status'] == 'no'
                  for x in view.values()) else 'unknown')
        points.append(dict(frame=row['frame'], pts=row['pts'], tick=row['tick'],
                           seconds=row['tick']/data['clock'], hands=view,
                           state=state, margin=max(yes, default=None)))
    candidates = [x for x in points if x['state'] == 'yes']
    best = max((x['margin'] for x in candidates), default=None)
    top = [x for x in candidates if x['margin'] == best]
    reason = 'no_agreement' if not top else 'tied' if len(top) > 1 else 'unique'
    return dict(decision='candidate' if len(top) == 1 else 'review', reason=reason,
                events=points, best=top[0] if len(top) == 1 else None,
                tied_frames=[x['frame'] for x in top] if len(top) > 1 else [],
                states=dict(Counter(x['state'] for x in points)),
                hand_votes=dict(Counter(x['status'] for x in choices.values())))


def query_index(data, reader, bank, question, *, verify=None, max_views=None,
                _load=Loaded, _read=read_logits):
    start = perf_counter()
    layouts = _manifest(data)
    if reader.producer != data['producer']:
        raise ValueError('different model or producer environment')
    if (type(question) is not str or not question.strip() or len(question) > 256 or
            '<|' in question or '|>' in question):
        raise ValueError('provide a short literal question')
    if verify is not None and (data['codec'] != 'bf16' or
                               timeline(verify, reader.producer, 'bf16', data['batch']) != data):
        raise ValueError('verification needs the same BF16 build and source archive')
    cost = quote(data)
    needed = cost['unique_views'] * (2 if verify is not None else 1)
    if max_views is not None and (type(max_views) is not int or max_views < needed):
        raise ValueError('query exceeds the view budget')
    prepared = {}
    values = {}
    for layout in layouts:
        block = bank.get(layout, data['codec'])
        if block is None:
            raise KeyError('missing committed block, resume the existing build')
        n = len(layout.pixels)
        if n not in prepared:
            prepared[n] = [reader.prepare(question, flag, SIZE, n) for flag in (False, True)]
        originals = None if verify is None else _pictures(verify, layout)
        loaded = _load(block, reader)
        a, b = [_read(reader, loaded, p, originals) for p in prepared[n]]
        if len(a) != n or len(b) != n:
            raise ValueError('incomplete decoder output')
        values.update(zip(layout.pixels, zip(a, b)))
    result = analyze(data, values)
    request = signature(dict(schema=SCHEMA, query=question, index=signature(data),
                             mode='agree-two', implementation=digest(__file__)))
    return dict(**result, request=request, question=question, index=signature(data), codec=data['codec'],
                elapsed=perf_counter()-start, budget=cost,
                total_prefills=cost['query_prefills'] * (1 if verify is None else 2),
                verified=verify is not None, visual_encoder_calls=0 if verify is None else 2*len(layouts))


def local_reader(root):
    import torch
    from transformers import AutoProcessor, Glm4vForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA GPU is required for real inference')
    root = Path(root).resolve(strict=True)
    p = AutoProcessor.from_pretrained(root, local_files_only=True)
    p.tokenizer.padding_side = 'left'
    m = Glm4vForConditionalGeneration.from_pretrained(root, dtype=torch.bfloat16,
            device_map={'': 'cuda:0'}, use_safetensors=True, local_files_only=True).eval()
    return BankReader(m, p, bind(root, m, p))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for cmd in ('build', 'ask', 'info'):
        p = actions.add_parser(cmd)
        p.add_argument('--index', required=True)
        if cmd == 'info':
            continue
        p.add_argument('--model', required=True)
        p.add_argument('--bank', required=True)
        if cmd == 'build':
            p.add_argument('--archive', required=True)
            p.add_argument('--batch', type=int, default=16)
            p.add_argument('--codec', choices=('bf16', 'int8'), default='bf16')
        else:
            p.add_argument('--question', action='append', required=True)
            p.add_argument('--verify-archive')
            p.add_argument('--max-views', type=int, required=True)
            p.add_argument('--details', action='store_true')
    args = parser.parse_args(argv)
    if args.action in ('ask', 'info'):
        data = load_index(args.index)
        if args.action == 'info':
            print(dumps(dict(**quote(data), codec=data['codec'], index=signature(data))))
            return
        if quote(data)['unique_views'] * len(args.question) * (2 if args.verify_archive else 1) > args.max_views:
            parser.error('all questions together exceed --max-views')
        parser_error = [q for q in args.question if not q.strip() or len(q) > 256 or '<|' in q or '|>' in q]
        if parser_error:
            parser.error('provide short literal questions')
        verifier = Archive(args.verify_archive) if args.verify_archive else None
        bank = VisualBank(args.bank, read_only=True)
        reader = local_reader(args.model)
        for text in args.question:
            result = query_index(data, reader, bank, text, verify=verifier)
            if not args.details:
                result.pop('events')
            print(dumps(result), flush=True)
    else:
        source = Archive(args.archive)
        bank = Path(args.bank).resolve()
        if bank in (source.path, Path(args.index).resolve()) or source.path == Path(args.index).resolve():
            parser.error('archive, bank and index must be different files')
        reader = local_reader(args.model)
        print(dumps(build_index(source, reader, VisualBank(bank), args.index, args.codec, args.batch)))


if __name__ == '__main__':
    main()
