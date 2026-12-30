"""Prepare six private, timestamped RGB observations of a single-person clip.

The format contains private pixels, locations and clock metadata. Only index
recordings you are allowed to inspect. The offline selection has no query input.
"""
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import tempfile

from episode_video import digest, on_clock, wrist_views
from request_journal import dumps, signature


SITES = 6
SIZE = (336, 224)
STRIDE = math.prod(SIZE) * 3
HEADER = struct.Struct('>8sI')
MAGIC = b'GLMSIX01'
LIMIT = 1 << 16


def near(p):
    """Confidence-weighted distance to the opposite wrist/proximal forearm. No semantics."""
    import numpy as np
    if p is None:
        return None
    pose = np.asarray(p, float)
    if pose.shape != (17, 3) or not np.isfinite(pose).all():
        raise ValueError('invalid COCO joints')
    xy = pose[:, :2]
    confidence = pose[:, 2].clip(0, 1)
    if confidence[[5, 6, 9, 10, 11, 12]].min() < .35:
        return None
    unit = max(15., np.linalg.norm(xy[5:7].mean(0) - xy[11:13].mean(0)))
    wrist = xy[9:11]
    weight = min(confidence[9:11])
    score = math.exp(-np.linalg.norm(wrist[0] - wrist[1]) / unit) * weight
    for j, base in enumerate(wrist):
        ray = xy[7+j] - base
        shift = wrist[1-j] - base
        t = min(.4, max(0., float(shift @ ray) / max(1.e-8, float(ray @ ray))))
        d = np.linalg.norm(shift - t * ray) / unit
        score = max(score, math.exp(-d) * min(weight, confidence[7+j]))
    return float(score)


def select(seed, clock, snapshots):
    """Four near plus two diversity samples. Never replace holes with duplicate frames."""
    if type(clock) is not int or clock <= 0:
        raise ValueError('invalid clock')
    rows = list(snapshots)
    if (any(type(tick) is not int or tick < 0 or type(score) not in (float, int)
            or not 0 <= score <= 1 for tick, score in rows)
            or any(a[0] >= b[0] for a, b in zip(rows, rows[1:]))):
        raise ValueError('invalid ordered samples')
    if len(rows) < SITES:
        raise ValueError('need six real observations with a visible torso and both wrists')

    def tie(name, i):
        return signature([name, seed, rows[i][0]])

    strongest = sorted(range(len(rows)), key=lambda i: (-rows[i][1], tie('tie', i)))
    uniform = sorted(range(len(rows)), key=lambda i: tie('control', i))
    choices = {}
    for reason, pool, limit in [('near', strongest, 4), ('other', uniform, SITES)]:
        for seconds in (3, 2, 1, 0):
            for i in pool:
                if len(choices) >= limit:
                    break
                if i not in choices and all(abs(rows[i][0] - rows[j][0]) >= clock * seconds
                                            for j in choices):
                    choices[i] = (reason, seconds)
    return [(i, *choices[i]) for i in sorted(choices, key=lambda i: tie('send', i))]


def montage(image, crops):
    """Fit the full view on the left. Preserve aspect ratio and both original wrist boxes."""
    import cv2
    import numpy as np
    h, w = image.shape[:2]
    ratio = 224 / max(h, w)
    size = tuple(max(1, round(d * ratio)) for d in (w, h))
    pad = np.zeros((224, 336, 3), np.uint8)
    x, y = ((224 - d) // 2 for d in size)
    how = cv2.INTER_AREA if ratio <= 1 else cv2.INTER_LINEAR
    pad[y:y+size[1], x:x+size[0]] = cv2.resize(image[:, :, ::-1], size, interpolation=how)
    for j in range(2):
        pad[j*112:(j+1)*112, 224:] = np.frombuffer(crops[j][1], np.uint8).reshape(112, 112, 3)
    return pad.tobytes()


def _hash(key):
    return isinstance(key, str) and len(key) == 64 and all(k in '0123456789abcdef' for k in key)


def validate(manifest, rgb):
    if not isinstance(manifest, dict) or set(manifest) != {
            'source', 'person', 'size', 'clock', 'origin', 'sampled', 'eligible', 'pose', 'rows'}:
        raise ValueError('bad metadata')
    if not _hash(manifest['source']) or not _hash(manifest['person']) or not isinstance(manifest['pose'], dict):
        raise ValueError('bad source or group')
    if type(manifest['origin']) is not int:
        raise ValueError('missing original PTS')
    if any(not isinstance(manifest[k], list) or len(manifest[k]) != 2 or
           not all(type(n) is int and n > 0 for n in manifest[k]) for k in ('clock', 'size')):
        raise ValueError('bad dimensions or time base')
    w, h = manifest['size']
    step, freq = manifest['clock']
    if (any(type(manifest[k]) is not int for k in ('sampled', 'eligible'))
            or not SITES <= manifest['eligible'] <= manifest['sampled']):
        raise ValueError('inconsistent eligible count')
    if (not isinstance(manifest['rows'], list) or len(manifest['rows']) != SITES
            or type(rgb) is not bytes or len(rgb) != STRIDE * SITES):
        raise ValueError('expected six images')
    chronology, close = [], 0
    for i, row in enumerate(manifest['rows']):
        if not isinstance(row, dict) or set(row) != {
                'frame', 'pts', 'tick', 'score', 'boxes', 'reason', 'margin', 'rgb'}:
            raise ValueError('invalid location record')
        if (any(type(row[k]) is not int for k in ('frame', 'pts', 'tick', 'margin'))
                or row['tick'] != (row['pts'] - manifest['origin']) * step or min(row['frame'], row['tick']) < 0
                or row['margin'] not in (0, 1, 2, 3) or row['reason'] not in ('near', 'other')
                or type(row['score']) not in (int, float) or not 0 <= row['score'] <= 1):
            raise ValueError('invalid location')
        if (not isinstance(row['boxes'], list) or len(row['boxes']) != 2
                or any(not isinstance(b, list) or len(b) != 4 for b in row['boxes'])):
            raise ValueError('expected two wrist boxes')
        for box in row['boxes']:
            x, y, r, b = box
            if not all(type(z) is int for z in box) or not (0 <= x < r <= w and 0 <= y < b <= h and r-x == b-y):
                raise ValueError('invalid wrist box')
        if row['rgb'] != sha256(rgb[i*STRIDE:(i+1)*STRIDE]).hexdigest():
            raise ValueError('changed RGB bytes')
        chronology.append((row['frame'], row['tick']))
        close += row['reason'] == 'near'
    chronology.sort()
    if close != 4 or any(a >= c or b >= d for (a, b), (c, d) in zip(chronology, chronology[1:])):
        raise ValueError('duplicate or reordered video positions')
    return signature(manifest)


def commit(path, manifest, rgb):
    """Publish only a complete, new file on a local filesystem supporting hard links."""
    path = Path(path)
    key = validate(manifest, rgb)
    header = dumps([key, manifest]).encode('utf8')
    if len(header) > LIMIT:
        raise ValueError('metadata too long')
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = tmp.name
        try:
            tmp.write(HEADER.pack(MAGIC, len(header)))
            tmp.write(header)
            tmp.write(rgb)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.link(temp, path)
        finally:
            tmp.close()
            Path(temp).unlink(missing_ok=True)
    return key


class Sheet:
    def __init__(self, path):
        with open(path, 'rb') as handle:
            entry = handle.read(HEADER.size)
            if len(entry) != HEADER.size:
                raise ValueError('truncated header')
            magic, n = HEADER.unpack(entry)
            if magic != MAGIC or not 0 < n <= LIMIT:
                raise ValueError('unknown sheet')
            header = handle.read(n)
            if len(header) != n:
                raise ValueError('truncated metadata')
            self.key, self.info = json.loads(header)
            self.rgb = handle.read(STRIDE*SITES + 1)
            if validate(self.info, self.rgb) != self.key or dumps([self.key, self.info]).encode('utf8') != header:
                raise ValueError('manifest mismatch')

    def position(self, i):
        if type(i) is not int or not 0 <= i < SITES:
            raise ValueError('invalid evidence index')
        data = self.info['rows'][i]
        step, freq = self.info['clock']
        return {**data, 'time_base': [step, freq], 'seconds': data['tick'] / freq,
                'source_time': data['pts'] * step / freq}

    def pictures(self):
        from PIL import Image
        return [Image.frombytes('RGB', SIZE, self.rgb[i*STRIDE:(i+1)*STRIDE]) for i in range(SITES)]

def extract(source, path, group, weights, click=(.5, .5), max_seconds=300):
    """Two passes, no guessed frame rate. Group is a stable private pseudonym."""
    import av
    import cv2
    import numpy as np
    from vision import Estimator
    source = Path(source).resolve(strict=True)
    if not source.is_file() or Path(path).exists():
        raise ValueError('supply an existing movie and a new output path')
    if not isinstance(group, str) or not group.strip() or len(group) > 100:
        raise ValueError('supply a consistent local person group for exclusion')
    if type(max_seconds) is not int or not 6 <= max_seconds <= 600:
        raise ValueError('expected a short recording')
    if len(click) != 2 or not all(type(u) in (int, float) and 0 <= u <= 1 for u in click):
        raise ValueError('expected relative x and y')
    cv2.setNumThreads(1)
    before = digest(source)
    engine = Estimator(Path(weights))
    with av.open(str(source)) as container:
        video = container.streams.video[0]
        base = Fraction(video.time_base)
        w, h = video.width, video.height
    if base <= 0 or min(w, h) < 32:
        raise ValueError('invalid movie')
    zoom = min(1., 512 / max(w, h))
    dims = [max(1, round(d * zoom)) for d in (w, h)]

    def timeline():
        with av.open(str(source)) as container:
            v = container.streams.video[0]
            v.thread_type, v.thread_count = 'SLICE', 1
            for frame in container.decode(v):
                if frame.pts is None or frame.time_base != base or (frame.width, frame.height) != (w, h):
                    raise ValueError('unstable frame metadata')
                yield frame.pts * base.numerator, frame

    def items():
        for frame, stamp, tick, pic in on_clock(timeline(), base.denominator):
            if tick > max_seconds * base.denominator:
                raise ValueError('trim the recording first')
            bgr = pic.to_ndarray(format='bgr24')
            tiny = cv2.resize(bgr, tuple(dims), interpolation=cv2.INTER_AREA)
            key = (frame, stamp // base.numerator, tick, sha256(tiny.tobytes()).hexdigest())
            yield key, tiny, bgr

    stamps, proxies = [], []
    for loc, small, _ in items():
        stamps.append(loc)
        proxies.append(small)
    if len(stamps) < SITES:
        raise ValueError('too few samples')
    preds = engine.run(proxies, click)
    del proxies
    if len(preds) != len(stamps):
        raise ValueError('pose count mismatch')
    candidates = {}
    for seq, item in enumerate(preds):
        if item['joints'] is None:
            continue
        pose = np.asarray(item['joints']) * [w / dims[0], h / dims[1], 1]
        score = near(pose)
        if score is not None and all(0 <= x < w and 0 <= y < h for x, y in pose[9:11, :2]):
            candidates[seq] = (pose, score)
    positions = list(candidates)
    chosen = select(before, base.denominator, [(stamps[k][2], v[1]) for k, v in candidates.items()])
    visits = {positions[i]: (reason, gap) for i, reason, gap in chosen}
    count = 0
    actual = {}
    for loc, _, image in items():
        k = count
        count += 1
        if k >= len(stamps) or loc != stamps[k]:
            raise ValueError('source frames changed during extraction')
        if k not in visits:
            continue
        pose, score = candidates[k]
        hands = wrist_views(image, pose)
        if set(hands) != {0, 1}:
            raise ValueError('wrist visibility changed')
        rgb = montage(image, hands)
        frame, pts, tick, _ = loc
        record = dict(frame=frame, pts=pts, tick=tick, score=score, reason=visits[k][0],
                      margin=visits[k][1], boxes=[hands[j][0]['box'] for j in range(2)],
                      rgb=sha256(rgb).hexdigest())
        actual[k] = record, rgb
    if count != len(stamps) or digest(source) != before:
        raise ValueError('source changed')
    info = dict(source=before, person=signature(['local group', group.strip()]), size=[w, h],
                clock=[base.numerator, base.denominator], origin=stamps[0][1], sampled=count,
                eligible=len(candidates), rows=[actual[k][0] for k in visits],
                pose=dict(tracker=engine.info, click=list(click), dims=dims, av=av.__version__,
                          selector=digest(__file__), estimator=digest(Path(__file__).with_name('vision.py')),
                          crop=digest(Path(__file__).with_name('episode_video.py'))))
    return commit(path, info, b''.join(actual[k][1] for k in visits))
