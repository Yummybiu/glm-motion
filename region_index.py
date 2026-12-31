"""Build a four-region contact index for a timestamped single-person recording.

Images stay in the local views file. A compact sidecar binds the model's five
option orders to the exact source, wrist archive, frames and grip estimates.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import math

import numpy as np

from episode_video import Archive, digest, wrist_views
from motion_events import Reel
from motion_index import _write
from region_session import Scores
from request_journal import signature, dumps


LABELS = 'ABCDN'
QUESTIONS = ('人的手指或手掌接触眉毛上方的额头、头顶、头发或后脑',
             '人的手或指关节正接触嘴、下巴或下颌',
             '人的手或手指碰到了眼、眉、鼻子或面颊',
             '人的手指或手掌接触太阳穴或耳廓',
             '都不符合或看不清')


def requests():
    for i in range(len(LABELS)):
        keys = LABELS[i:] + LABELS[:i]
        parts = ['ABCDE'[j] + '=' + QUESTIONS[LABELS.index(c)] for j, c in enumerate(keys)]
        yield keys, '选图中最明确的一种接触。' + '。'.join(parts) + '。只输出一个选项字母。'


def aligned(votes):
    """Mean margin vs. the background option, including its rotated position."""
    if len(votes) != 5:
        raise ValueError('expect five different letter orders')
    ok = True
    scores = [0.] * 4
    for (keys, _), vals in zip(requests(), votes):
        if len(vals) != 6 or not all(type(v) in (float, int) and math.isfinite(v) for v in vals):
            raise ValueError('invalid option scores')
        token = vals[-1]
        if token < 0 or int(token) != token:
            raise ValueError('invalid token ID')
        if not 32 <= token < 37:
            ok = False
        elif vals[int(token)-32] != max(vals[:5]):
            raise ValueError('inconsistent option prediction')
        for col, code in enumerate('ABCD'):
            scores[col] += vals[keys.index(code)] - vals[keys.index('N')]
    if not all(math.isfinite(v) for v in scores):
        raise ValueError('overflow')
    return tuple(s/5 for s in scores) if ok else None


def crop(image, pose):
    """Use a square median-face ROI. Return None if the head was not detected."""
    import cv2
    if pose is None:
        return None
    h, w = image.shape[:2]
    a = np.asarray(pose, dtype=float)
    if a.shape != (17, 3) or not np.isfinite(a).all() or min(w, h) < 32:
        raise ValueError('bad pose or frame')
    if (a[:5, 2] >= .35).sum() < 3:
        return None
    center = np.median(a[:5, :2], axis=0)
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        return None
    edge = min(w, h, max(32, round(280*h/720)))
    left, top = np.clip(np.round(center).astype(int) - edge//2, 0, [w-edge, h-edge])
    patch = image[top:top+edge, left:left+edge, ::-1]
    if edge != 280:
        method = cv2.INTER_AREA if edge > 280 else cv2.INTER_LINEAR
        patch = cv2.resize(patch, (280, 280), interpolation=method)
    return (int(left), int(top), edge), np.ascontiguousarray(patch)


def _track(video, archive):
    import av
    a = archive
    with av.open(str(video)) as c:
        if len(c.streams.video) != 1:
            raise ValueError('single video stream required')
        stream = c.streams.video[0]
        stream.thread_type = 'SLICE'
        stream.thread_count = 1
        unit = Fraction(a.info['pose']['pts_step'], a.clock)
        if stream.time_base != unit:
            raise ValueError('changed time base')
        i = 0
        for n, frame in enumerate(c.decode(stream)):
            if n != a.rows[i]['frame']:
                continue
            row = a.rows[i]
            if ((frame.width, frame.height) != (a.info['width'], a.info['height'])
                    or frame.pts != row['pts'] or frame.time_base != unit):
                raise ValueError('changed video clock')
            yield frame.to_ndarray(format='bgr24')
            i += 1
            if i == len(a.rows):
                break
        if i != len(a.rows):
            raise ValueError('missing images')


def track(video, archive, estimator):
    import cv2
    spec = archive.info['pose']
    if spec['estimator'] != estimator.info:
        raise ValueError('reproduce poses with the original weights and runtime')
    w, h = spec['scale']
    faces = [cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) for bgr in _track(video, archive)]
    points = estimator.run(faces, spec['click'])
    factor = np.array([archive.info['width']/w, archive.info['height']/h, 1.])
    return [None if row['joints'] is None else np.asarray(row['joints'])*factor for row in points]


def prepare(video, archive, dest, poses):
    """'poses' must be from the same time grid and tracked subject, in full pixels."""
    a = archive
    if (not isinstance(a, Archive) or a.info['source'] != digest(video) or len(poses) != len(a.rows)):
        raise ValueError('wrong recording or pose count')
    layout = {k: v for k, v in a.info['pose'].items() if k not in ('click', 'scale', 'pts_step')}
    src = dict(source=a.info['source'], archive=a.version, step=a.info['pose']['pts_step'], clock=a.clock,
               layout=signature([layout, 'median-face-280@720p-v1', digest(__file__)]))
    samples, visits = [], []
    for i, bgr in enumerate(_track(video, a)):
        pose = poses[i]
        row = a.rows[i]
        wrist = {str(n): meta for n, (meta, _) in wrist_views(bgr, pose).items()}
        if wrist != row['hands']:
            raise ValueError('wrist identity mismatch')
        item = crop(bgr, pose) if wrist else None
        box, key = None, None
        if item is not None:
            box, im = item
            samples.append(im)
            key = sha256(im.tobytes()).hexdigest()
        visits.append([row['frame'], row['pts'], box, key])
    if a.info['source'] != digest(video) or len(visits) != len(poses):
        raise ValueError('stale recording')
    value = np.asarray(samples, dtype=np.uint8).reshape((-1, 280, 280, 3))
    src['timeline'] = visits
    _write(dest, lambda stream: np.savez_compressed(stream, rgb=value,
            header=dumps(src), checksum=signature(src)))
    return dict(observed=len(value), total=len(visits), layout=src['layout'], file=digest(dest))


def read_views(path, reel):
    with np.load(path, allow_pickle=False) as f:
        meta, u, key = json.loads(str(f['header'])), f['rgb'], str(f['checksum'])
    if (signature(meta) != key or meta['source'] != reel.source or meta['step'] != reel.step
            or meta['clock'] != reel.clock or len(meta['timeline']) != len(reel.rows)
            or u.dtype != np.uint8 or u.shape[1:] != (280, 280, 3)):
        raise ValueError('stale region views')
    known = []
    for (frame, pts, box, tag), row in zip(meta['timeline'], reel.rows):
        if (frame != row.frame-reel.first or pts != row.pts or (tag is None) != (box is None)):
            raise ValueError('region and grip locations differ')
        if tag is not None:
            known.append(tag)
    if known != [sha256(x.tobytes()).hexdigest() for x in u]:
        raise ValueError('region pixel mismatch')
    return meta, u


def evaluate(model, processor, pictures, batch=12):
    """Local GLM-4.6V-Flash. One vision pass per batch and five small prefill jobs."""
    import torch
    from PIL import Image
    if (type(batch) is not int or not 1 <= batch <= 16 or model.training
            or next(model.parameters()).dtype != torch.bfloat16):
        raise ValueError('expected BF16 evaluation and a batch of 1 to 16')
    if [processor.tokenizer.encode(x, add_special_tokens=False)
            for x in [*'ABCDE', '<|begin_of_box|>']] != [[32], [33], [34], [35], [36], [151361]]:
        raise ValueError('unsupported option vocabulary')
    m, p, trunk = model, processor, model.model
    device = next(model.parameters()).device
    costs = dict(encoded_visual_tokens=0, input_tokens=0, native_check_tokens=0)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(pictures), batch):
            photos = [Image.fromarray(row) for row in pictures[start:start+batch]]
            n = len(photos)
            q = p.image_processor(images=photos, return_tensors='pt').to(device)
            if q.image_grid_thw.tolist() != [[1, 20, 20]]*n:
                raise ValueError('unexpected image layout')
            features = trunk.get_image_features(q.pixel_values, q.image_grid_thw, return_dict=True)
            bank = torch.stack(tuple(features.pooler_output))
            if bank.shape != (n, 100, 4096) or bank.dtype != torch.bfloat16:
                raise ValueError('unexpected merger output')
            costs['encoded_visual_tokens'] += n*100
            predictions = []
            for _, prompt in requests():
                msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=prompt)])]
                text = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) + '<|begin_of_box|>'
                # Only the first batch needs a separate original model check.
                views = photos if not start else [Image.new('RGB', (280, 280))]*n
                a = p(text=[text]*n, images=views, padding=True, return_tensors='pt').to(device)
                ids = a.input_ids
                if ((ids == p.image_token_id).sum(1).tolist() != [100]*n
                        or a.image_grid_thw.tolist() != q.image_grid_thw.tolist()
                        or ids[:, -1].tolist() != [151361]*n or int(a.attention_mask.min()) != 1):
                    raise ValueError('unexpected placeholders')
                emb = trunk.get_input_embeddings()(ids)
                pos = trunk.get_rope_index(ids, image_grid_thw=a.image_grid_thw, attention_mask=a.attention_mask,
                                            mm_token_type_ids=a.mm_token_type_ids)[0]
                mask = trunk.get_placeholder_mask(ids, emb)[0]
                if int(mask.expand_as(emb).sum()) != bank.numel():
                    raise ValueError('visual layout mismatch')
                y = m(inputs_embeds=emb.masked_scatter(mask, bank), position_ids=pos,
                      attention_mask=a.attention_mask, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                if not torch.isfinite(y).all():
                    raise ValueError('invalid GLM output')
                costs['input_tokens'] += ids.numel()
                if not start:
                    z = m(**a, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                    if not torch.equal(z[:, 32:37], y[:, 32:37]) or not torch.equal(z.argmax(1), y.argmax(1)):
                        raise ValueError('disagreement with native inference')
                    costs['native_check_tokens'] += ids.numel()
                predictions.append(torch.cat([y[:, 32:37], y.argmax(1, keepdim=True).float()], 1))
            scores.extend(torch.stack(predictions, 1).cpu().tolist())
    return scores, costs


def assemble(reel, meta, predictions, producer, *, batch=12):
    if (not isinstance(reel, Reel) or not isinstance(producer, str) or not producer or
            type(batch) is not int or not 1 <= batch <= 16 or meta['source'] != reel.source
            or len(meta['timeline']) != len(reel.rows) or meta['step'] != reel.step or meta['clock'] != reel.clock):
        raise ValueError('incompatible inputs')
    if any(v[:2] != [p.frame-reel.first, p.pts] for v, p in zip(meta['timeline'], reel.rows)):
        raise ValueError('timeline changed')
    keys = tuple(v[3] for v in meta['timeline'])
    if len(predictions) != sum(x is not None for x in keys):
        raise ValueError('missing votes')
    it = iter(predictions)
    readings = tuple(aligned(next(it)) if x is not None else None for x in keys)
    revision = signature([digest(__file__), list(requests()), meta['layout'], producer, batch])
    return Scores(reel, revision, keys, readings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='stage', required=True)
    a = cmd.add_parser('prepare')
    a.add_argument('--video', type=Path, required=True)
    a.add_argument('--weights', type=Path, required=True)
    a.add_argument('--archive', type=Path, required=True)
    b = cmd.add_parser('score')
    b.add_argument('--model', type=Path, required=True)
    b.add_argument('--reel', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    for p in (a, b):
        p.add_argument('--views', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'prepare':
        from vision import Estimator
        archive = Archive(args.archive)
        if digest(args.video) != archive.info['source'] or args.views.exists():
            parser.error('expected the original MP4 and a new output file')
        pts = track(args.video, archive, Estimator(args.weights))
        print(dumps(prepare(args.video, archive, args.views, pts)))
    else:
        from bank_query import local_reader
        reel = Reel.load(json.loads(args.reel.read_bytes()))
        meta, pics = read_views(args.views, reel)
        if args.output.exists() or args.output.with_suffix('.audit').exists():
            parser.error('use a new output path')
        reader = local_reader(args.model)
        raw, cost = evaluate(reader.model, reader.processor, pics)
        sidecar = assemble(reel, meta, raw, reader.producer)
        log = dict(sidecar=sidecar.record()['checksum'], views=digest(args.views), costs=cost,
                   producer=reader.producer, votes=raw)
        _write(args.output.with_suffix('.audit'), lambda f: f.write(dumps(log).encode()))
        _write(args.output, lambda f: f.write(dumps(sidecar.record()).encode()))
        print(dumps(cost))


if __name__ == '__main__':
    main()
