"""Build a local, portable archive of timestamped wrist views for one person.

Only the "extract" command needs PyAV, OpenCV, rtmlib and CPU ONNX Runtime.
Views contain private video data. The file never contains annotations, model
answers, executable objects or a filesystem path to the original recording.
"""
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from request_journal import dumps, signature

SIZE = 112
SCHEMA = 1


def digest(path):
    h = sha256()
    with open(path, 'rb') as stream:
        for part in iter(lambda: stream.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def on_clock(frames, step):
    """First displayed frame on/after each grid time, at most once per frame.

    Keep display order and the native PTS clock. Never synthesize a frame
    when several grid instants fall in a hole. Do not infer a frame rate.
    """
    if type(step) is not int or step < 1:
        raise ValueError('invalid grid step')
    origin = previous = due = None
    for index, (pts, value) in enumerate(frames):
        if type(pts) is not int or previous is not None and pts <= previous:
            raise ValueError('expected strictly increasing integer frame PTS')
        if origin is None:
            origin, due = pts, 0
        previous = pts
        tick = pts - origin
        if tick >= due:
            yield index, pts, tick, value
            due = (tick // step + 1) * step


def _view(wrist, radius, image, cv):
    h, w = image.shape[:2]
    x, y = (float(t) for t in wrist[:2])
    if not (0 <= x < w and 0 <= y < h):
        return None
    size = 2 * radius
    a = min(w - size, max(0, round(x) - radius))
    b = min(h - size, max(0, round(y) - radius))
    raw = image[b:b + size, a:a + size, ::-1]
    how = cv.INTER_AREA if size >= SIZE else cv.INTER_LINEAR
    pixels = cv.resize(raw, (SIZE, SIZE), interpolation=how).tobytes()
    return dict(box=[a, b, a + size, b + size], rgb=sha256(pixels).hexdigest()), pixels


def wrist_views(image, joints, score_min=0.35):
    """View is valid only for an in-frame wrist with a confident torso."""
    if joints is None:
        return {}
    import cv2 as cv
    import numpy as np
    p = np.asarray(joints, float)
    if p.shape != (17, 3) or not np.isfinite(p).all():
        raise ValueError('invalid COCO keypoints')
    if min(image.shape[:2]) < 32 or image.shape[2:] != (3,) or image.dtype != np.uint8:
        raise ValueError('expected a uint8 BGR frame')
    if p[[5, 6, 11, 12], 2].min() < score_min:
        return {}
    height = image.shape[0]
    scale = np.linalg.norm(p[5:7, :2].mean(0) - p[11:13, :2].mean(0))
    radius = min(min(image.shape[:2]) // 2, max(1, round(
        np.clip(scale * .95, height * .072, height * .15))))
    pairs = {}
    for i in (0, 1):
        if p[9 + i, 2] < score_min:
            continue
        pair = _view(p[9 + i], radius, image, cv)
        if pair is not None:
            pairs[i] = pair
    return pairs


def _metadata(info, rows):
    if set(info) != {'source', 'clock', 'width', 'height', 'pose'}:
        raise ValueError('invalid metadata')
    n = info['clock']
    if type(n) is not int or n < 1 or type(info['source']) is not str or not info['source']:
        raise ValueError('bad clock or source')
    w, h = info['width'], info['height']
    if any(type(t) is not int or t < 32 for t in (w, h)):
        raise ValueError('bad dimensions')
    if len(rows) < 2:
        raise ValueError('need at least two distinct observation times')
    prev, origin = None, rows[0]['pts']
    step = info['pose'].get('pts_step', 1)
    if type(step) is not int or step <= 0:
        raise ValueError('invalid time base')
    for row in rows:
        if set(row) != {'frame', 'pts', 'tick', 'hands'} or any(
                type(row[k]) is not int for k in ('frame', 'pts', 'tick')):
            raise ValueError('invalid source position')
        if (row['frame'] < 0 or row['tick'] < 0 or row['tick'] != (row['pts'] - origin) * step
                or (prev and (row['frame'] <= prev['frame'] or row['tick'] <= prev['tick']))):
            raise ValueError('positions are not strictly ordered')
        prev = row
        if not isinstance(row['hands'], dict) or set(row['hands']) - {'0', '1'}:
            raise ValueError('two hand slots only')
        for item in row['hands'].values():
            box, rgb = item['box'], item['rgb']
            x, y, x1, y1 = box
            if (any(type(v) is not int for v in box) or not (0 <= x < x1 <= w and 0 <= y < y1 <= h)
                    or x1 - x != y1 - y or not isinstance(rgb, str) or len(rgb) != 64
                    or any(c not in '0123456789abcdef' for c in rgb)):
                raise ValueError('invalid wrist reference')
    return dict(schema=SCHEMA, info=info, timeline=rows)


def write_archive(dest, info, samples):
    """Create only. Keep partially built files invisible to consumers."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / 'parts.sqlite'
        with closing(sqlite3.connect(tmp)) as db, db:
            db.execute('CREATE TABLE manifest(sha TEXT PRIMARY KEY, body TEXT NOT NULL)')
            db.execute('CREATE TABLE pixels(id TEXT PRIMARY KEY, rgb BLOB NOT NULL)')
            for frame, pts, tick, pairs in samples:
                hands = {}
                for side, (meta, img) in sorted(pairs.items()):
                    if type(side) is not int or side not in (0, 1):
                        raise ValueError('invalid hand slot')
                    if (type(img) is not bytes or len(img) != SIZE * SIZE * 3
                            or sha256(img).hexdigest() != meta['rgb']):
                        raise ValueError('invalid image')
                    db.execute('INSERT OR IGNORE INTO pixels VALUES(?,?)', (meta['rgb'], img))
                    hands[str(side)] = meta
                rows.append(dict(frame=frame, pts=pts, tick=tick, hands=hands))
            payload = _metadata(info, rows)
            sid = signature(payload)
            db.execute('INSERT INTO manifest VALUES(?,?)', (sid, dumps(payload)))
        # A competing extractor must not replace an existing archive.
        os.link(tmp, dest)
    return dict(source=info['source'], version=sid, instants=len(rows),
                views=sum(len(r['hands']) for r in rows),
                missing=sum(len(r['hands']) < 2 for r in rows))


class Archive:
    def __init__(self, path):
        self.path = Path(path).resolve()
        with closing(self._connection()) as db:
            (item,) = db.execute('SELECT sha,body FROM manifest').fetchall()
        self.version, raw = item
        data = json.loads(raw)
        self.info, self.rows = data['info'], data['timeline']
        if _metadata(self.info, self.rows) != data or signature(data) != self.version:
            raise ValueError('manifest mismatch')
        self.clock = self.info['clock']

    def _connection(self):
        uri = self.path.as_uri() + '?mode=ro'
        db = sqlite3.connect(uri, uri=True)
        db.execute('PRAGMA trusted_schema=OFF')
        return db

    def pixels(self, keys):
        with closing(self._connection()) as db:
            for key in keys:
                row = db.execute('SELECT rgb FROM pixels WHERE id=?', (key,)).fetchone()
                if (row is None or type(row[0]) is not bytes or len(row[0]) != SIZE * SIZE * 3
                        or sha256(row[0]).hexdigest() != key):
                    raise ValueError('missing or changed view')
                yield row[0]


def extract(source, dest, weights, click, *, max_seconds=600):
    """Decode a bounded local recording. Re-use the public CPU person tracker."""
    import av
    import cv2
    import numpy as np
    from vision import Estimator
    source = Path(source).resolve(strict=True)
    if not source.is_file() or Path(dest).exists():
        raise ValueError('expected an existing file and a new destination')
    if len(click) != 2 or any(not (0 <= x <= 1) for x in click):
        raise ValueError('expected two normalized initial coordinates')
    if type(max_seconds) is not int or not 1 <= max_seconds <= 3600:
        raise ValueError('duration limit must be 1 to 3600 seconds')
    before = digest(source)
    cv2.setNumThreads(1)
    est = Estimator(Path(weights))
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'SLICE'
        stream.thread_count = 1
        base = Fraction(stream.time_base)
        clock = base.denominator
        if base <= 0:
            raise ValueError('video has no time base')
        # Run tracking on a small proxy. Store only fixed-size wrist RGB crops.
        stamps, proxies = [], []

        def timeline(container, stream):
            for image in container.decode(stream):
                if image.pts is None or image.time_base != base:
                    raise ValueError('missing or changed frame time base')
                yield int(image.pts) * base.numerator, image

        width, height = stream.width, stream.height
        if min(width, height) < 32:
            raise ValueError('video too small')
        zoom = min(1., 512 / max(width, height))
        dims = (round(width * zoom), round(height * zoom))
        for frame, pts, tick, image in on_clock(timeline(container, stream), clock):
            if tick > max_seconds * clock:
                raise ValueError('duration limit exceeded, trim the clip first')
            if (image.width, image.height) != (width, height):
                raise ValueError('frame dimensions changed')
            rgb = image.to_ndarray(format='bgr24')
            proxies.append(cv2.resize(rgb, dims, interpolation=cv2.INTER_AREA))
            stamps.append((frame, pts, tick, sha256(proxies[-1].tobytes()).hexdigest()))
    if len(proxies) < 2:
        raise ValueError('no observation beyond one second')
    poses = est.run(proxies, click)
    if len(poses) != len(stamps):
        raise ValueError('pose count mismatch')
    del proxies
    info = dict(source=before, clock=clock, width=width, height=height,
                pose=dict(estimator=est.info, click=list(click), scale=list(dims), grid_seconds=1,
                          pts_step=base.numerator, av=av.__version__, code=digest(__file__),
                          tracker=digest(Path(__file__).with_name('vision.py'))))

    def cropped():
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'SLICE'
            stream.thread_count = 1
            i = 0
            for frame, pts, tick, image in on_clock(timeline(container, stream), clock):
                bgr = image.to_ndarray(format='bgr24')
                small = cv2.resize(bgr, dims, interpolation=cv2.INTER_AREA)
                if i >= len(stamps) or stamps[i] != (
                        frame, pts, tick, sha256(small.tobytes()).hexdigest()):
                    raise ValueError('display stream changed during extraction')
                joints = poses[i]['joints']
                if joints is not None:
                    joints = np.asarray(joints) * [width / dims[0], height / dims[1], 1]
                yield frame, pts // base.numerator, tick, wrist_views(bgr, joints)
                i += 1
            if i != len(stamps) or digest(source) != before:
                raise ValueError('video changed during extraction')
    return write_archive(dest, info, cropped())
