"""Build searchable head-contact and held-phone intervals for a single person.

Run 'prepare' on a CPU machine and 'score' on a machine with local GLM
weights, or 'build' on one host. The private NPZ is actual RGB video evidence.
No network call, remote model endpoint, training or reference labels.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

from episode_video import Archive, digest, extract
from motion_events import Reel, Sample
from relation_readout import GLMReader, PRIMARY, decide, prompts
from request_journal import signature, dumps


def _write(dest, emit):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp)/'payload'
        with temp.open('wb') as f:
            emit(f)
        os.link(temp, dest)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def scenes(source, archive):
    """Emit the center square and the two verified wrist patches at the same PTS."""
    import av
    import cv2 as cv
    import numpy as np
    a = archive
    if not isinstance(a, Archive) or a.info['source'] != digest(source):
        raise ValueError('wrong recording')
    rows = a.rows
    inputs = [r['hands'][str(i)]['rgb'] for r in rows for i in range(2) if str(i) in r['hands']]
    parts = iter(a.pixels(inputs))
    filled = 0
    with av.open(str(source)) as src:
        if len(src.streams.video) != 1:
            raise ValueError('expected one video stream')
        track = src.streams.video[0]
        track.thread_count = 1
        unit = Fraction(a.info['pose']['pts_step'], a.clock)
        w, h = a.info['width'], a.info['height']
        side = min(w, h)
        left, top = (w-side)//2, (h-side)//2
        for frame, image in enumerate(src.decode(track)):
            if filled >= len(rows):
                break
            row = rows[filled]
            if frame != row['frame']:
                continue
            if (image.pts != row['pts'] or image.time_base != unit or
                    (image.width, image.height) != (w, h)):
                raise ValueError('archive and video clock disagree')
            data = image.to_ndarray(format='bgr24')
            crop = data[top:top+side, left:left+side]
            scene = cv.resize(crop, (224, 224), interpolation=cv.INTER_AREA)[:, :, ::-1]
            hands = []
            for slot in ('0', '1'):
                if slot in row['hands']:
                    hands.append(np.frombuffer(next(parts), dtype=np.uint8).reshape(112, 112, 3))
                else:
                    hands.append(np.full((112, 112, 3), 127, np.uint8))
            yield np.ascontiguousarray(np.hstack((scene, np.vstack(hands))))
            filled += 1
    if filled != len(rows) or next(parts, None) is not None or digest(source) != a.info['source']:
        raise ValueError('missing or stale observations')


def prepare(source, archive, clip, output):
    import numpy as np
    a = Archive(archive)
    views = np.stack(list(scenes(source, a)))
    pose = dict(a.info['pose'])
    for k in ('click', 'scale', 'pts_step'):
        pose.pop(k)
    layout = signature(dict(pose=pose, format='center224-hands112-v1',
                            encoder=digest(__file__)))
    body = dict(schema='motion-input-v1', clip=clip, video=Path(source).name,
                source=a.info['source'], archive=a.version, layout=layout, clock=a.clock,
                step=a.info['pose']['pts_step'],
                frames=[[r['frame'], r['pts'], len(r['hands'])] for r in a.rows],
                pixels=_sha(views.tobytes()))
    _template(body)
    _write(output, lambda f: np.savez(f, views=views, meta=dumps(body), checksum=signature(body)))
    return dict(prepared=clip, observations=len(views), missing=sum(x[-1] < 2 for x in body['frames']),
                checksum=signature(body))


def _template(data):
    keys = {'schema', 'clip', 'video', 'source', 'archive', 'layout', 'clock', 'step', 'frames', 'pixels'}
    if (type(data) is not dict or set(data) != keys or data['schema'] != 'motion-input-v1'
            or any(type(data[s]) is not str or len(data[s]) != 64 or
                   any(ch not in 'abcdef0123456789' for ch in data[s])
                   for s in ('archive', 'pixels', 'layout'))
            or type(data['frames']) is not list or not 2 <= len(data['frames']) <= 3601
            or any(type(r) is not list or len(r) != 3 or type(r[2]) is not int or
                   r[2] not in (0, 1, 2) for r in data['frames']) or data['frames'][0][0] != 0):
        raise ValueError('incorrect media input')
    rows = tuple(Sample(f, pts, 0, 0., 0.) for f, pts, hands in data['frames'])
    return Reel(data['clip'], data['video'], data['source'], data['layout'], data['clock'],
                data['step'], rows[0].pts, 0, 0, rows)


def read_views(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ['checksum', 'meta', 'views']:
            raise ValueError('unexpected fields')
        data, pictures = json.loads(str(z['meta'])), z['views']
        if signature(data) != str(z['checksum']):
            raise ValueError('modified manifest')
    _template(data)
    if (pictures.dtype != np.uint8 or pictures.shape != (len(data['frames']), 224, 336, 3)
            or _sha(pictures.tobytes()) != data['pixels']):
        raise ValueError('modified visual evidence')
    return data, pictures


def measure(reader, views, *, batch=8, native=True):
    """Yield independent votes. Encoder outputs are shared only within the batch."""
    from PIL import Image
    if type(batch) is not int or not 1 <= batch <= 16 or type(native) is not bool:
        raise ValueError('invalid batch or check setting')
    tables = {r: [] for r in PRIMARY}
    tokens, checks = 0, 0
    for i in range(0, len(views), batch):
        photos = [Image.fromarray(row) for row in views[i:i+batch]]
        cached = reader.encode(photos)
        check = photos if native and i == 0 else None
        for role in PRIMARY:
            values, cost = reader.read(cached, role, check=check)
            if len(values) != len(photos):
                raise ValueError('incomplete readout')
            tables[role].extend(values)
            tokens += cost
            if check is not None:
                checks += cost
    return tables, dict(input_tokens=tokens, native_check_tokens=checks,
                        encoded_visual_tokens=len(views)*96, batch=batch)


def assemble(data, votes, producer, *, batch=8):
    """Both questions see the same intervals. Disagreements are explicit unknowns."""
    template = _template(data)
    if (type(producer) is not str or not producer or type(batch) is not int or not 1 <= batch <= 16
            or set(votes) != set(PRIMARY) or any(len(v) != len(template.rows) for v in votes.values())):
        raise ValueError('incomplete readout or identity')
    import relation_readout
    revision = signature(dict(producer=producer, layout=data['layout'],
                              readout=digest(relation_readout.__file__), batch=batch,
                              policy='unanimous-grip-v1',
                              questions={r: list(prompts(r)) for r in PRIMARY}))
    rows, invalid, missing, conflict = [], 0, 0, 0
    for i, (frame, pts, hands) in enumerate(data['frames']):
        pair = [decide(votes[r][i]) for r in PRIMARY]
        invalid += sum(r.invalid for r in pair)
        missing += hands < 2
        conflict += len(set(r.state for r in pair)) > 1
        held = 0
        if hands == 2 and pair[0].state == pair[1].state:
            held = {'held': 1, 'free': -1, 'unknown': 0}[pair[0].state]
        phone, head = [r.target if not r.invalid and hands == 2 else 0. for r in pair]
        rows.append(Sample(frame, pts, held, head, phone))
    reel = Reel(template.clip, template.video, template.source, revision, template.clock,
                template.step, template.origin, 0, 0, tuple(rows))
    return reel, dict(observations=len(rows), invalid_tokens=invalid, incomplete_views=missing,
                      state_disagreements=conflict, unknown=sum(r.held == 0 for r in rows))


def score(data_path, output, reader, producer, batch):
    path = Path(output)
    if not path.name.endswith('.reel.json') or path.exists() or path.with_suffix('.audit').exists():
        raise ValueError('use a new destination ending in .reel.json')
    start = perf_counter()
    meta, images = read_views(data_path)
    votes, cost = measure(reader, images, batch=batch)
    reel, stats = assemble(meta, votes, producer, batch=batch)
    body = reel.record()
    proof = dict(input=signature(meta), producer=producer, revision=reel.revision,
                 checksum=body['checksum'], votes=votes, stats=stats, cost=cost)
    _write(path.with_suffix('.audit'), lambda f: f.write(dumps(proof).encode('utf-8')))
    try:
        _write(path, lambda f: f.write(dumps(body).encode('utf-8')))
    except Exception:
        path.with_suffix('.audit').unlink()
        raise
    return dict(index=path.name, seconds=perf_counter()-start, cost=cost, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'score', 'build'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('--views', type=Path, required=True)
        if mode != 'score':
            cmd.add_argument('--video', type=Path, required=True)
            cmd.add_argument('--pose-weights', type=Path, required=True)
            cmd.add_argument('--archive', type=Path, required=True)
            cmd.add_argument('--clip', required=True, help='unique ASCII id')
            cmd.add_argument('--center', type=float, nargs=2, default=(.5, .5))
        if mode != 'prepare':
            cmd.add_argument('--output', type=Path, required=True)
            cmd.add_argument('--model', type=Path, required=True)
            cmd.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    if args.mode != 'score':
        print(dumps(extract(args.video, args.archive, args.pose_weights, args.center)))
        print(dumps(prepare(args.video, args.archive, args.clip, args.views)))
    if args.mode != 'prepare':
        from bank_query import local_reader
        native = local_reader(args.model)
        reader = GLMReader(native.model, native.processor)
        print(dumps(score(args.views, args.output, reader, native.producer, args.batch)))


if __name__ == '__main__':
    main()
