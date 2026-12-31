"""Optional initialization for an explicitly single-person recording.

A central default point misses people near the edge. For a known solo clip,
use the center of the sole detection on the first frame. Never select among
multiple people, silently recenter in mid-recording or guess after a miss.
"""
from pathlib import Path


def solo(boxes, width, height):
    import numpy as np
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError('bad dimensions')
    detections = np.asarray(boxes, dtype=float)
    if not detections.size:
        raise ValueError('no_initial_person')
    if detections.ndim != 2 or detections.shape[1] != 4 or not np.isfinite(detections).all():
        raise ValueError('bad boxes')
    clipped = detections.clip([0, 0, 0, 0], [width, height, width, height])
    viable = clipped[(clipped[:, 2:] - clipped[:, :2]).min(axis=1) > 8]
    if not len(viable):
        raise ValueError('no_initial_person')
    if len(viable) != 1:
        raise ValueError('ambiguous_initial_person')
    x, y, right, bottom = map(float, viable[0])
    return ((x + right) / (2 * width), (y + bottom) / (2 * height))


def first(source, estimator):
    import av
    import cv2
    from episode_video import digest
    source = Path(source).resolve(strict=True)
    identity = digest(source)
    with av.open(str(source)) as video:
        if len(video.streams.video) != 1:
            raise ValueError('expected one video stream')
        track = video.streams.video[0]
        track.thread_type = 'SLICE'
        track.thread_count = 1
        frame = next(video.decode(track), None)
        if frame is None or frame.pts is None or min(frame.width, frame.height) < 32:
            raise ValueError('no usable first frame')
        zoom = min(1., 512 / max(frame.width, frame.height))
        dims = round(frame.width * zoom), round(frame.height * zoom)
        image = cv2.resize(frame.to_ndarray(format='bgr24'), dims, interpolation=cv2.INTER_AREA)
        click = solo(estimator.det(image), *dims)
    if digest(source) != identity:
        raise ValueError('media changed during initialization')
    return click, identity


def leading_gap(rows):
    """Count successive observations with both wrists absent at the start."""
    for i, row in enumerate(rows):
        if row['hands']:
            return i
    return len(rows)


def main():
    import argparse
    from episode_video import Archive, extract
    from vision import Estimator
    from request_journal import dumps
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path, help='new local SQLite archive')
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--solo', action='store_true', required=True,
                   help='the source has one person; refuse zero or multiple viable first-frame detections')
    args = p.parse_args()
    if args.output.exists():
        p.error('supply a new path')
    point, source = first(args.source, Estimator(args.weights))
    result = extract(args.source, args.output, args.weights, point)
    if result['source'] != source:
        raise RuntimeError('source changed between operations, discard this archive')
    result.update(click=point, leading_gap=leading_gap(Archive(args.output).rows))
    print(dumps(result))


if __name__ == '__main__':
    main()
