"""Build a posture schedule from the exact subject anchor of a wrist archive.

There is no automatic recentering. Keep the low-level look_forecast API for
controlled runs, including synthetic motion and missing-history controls.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from episode_video import Archive
from look_forecast import Reel, histories, extract, build, read, write
from motion_events import windows
from request_journal import dumps


def anchor(reel, archive):
    if not isinstance(reel, Reel) or not isinstance(archive, Archive):
        raise ValueError('reel and wrist archive required')
    info, rows = archive.info, archive.rows
    pose = info.get('pose', {})
    if not isinstance(pose, dict):
        raise ValueError('no target anchor')
    click = pose.get('click')
    if (type(click) not in (list, tuple) or len(click) != 2 or
            any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in click)):
        raise ValueError('no valid target anchor')
    if (info.get('source') != reel.source or info.get('clock') != reel.clock
            or pose.get('pts_step') != reel.step or len(rows) != len(reel.rows)
            or any(t['frame'] != s.frame-reel.first or t['pts'] != s.pts
                   for t, s in zip(rows, reel.rows))):
        raise ValueError('wrist archive does not describe this media grid')
    return tuple(click)


def coverage(reel, pts, poses):
    """Report input coverage. A detection is not a verified joint or an identity."""
    seq = tuple(histories(reel, pts, poses))
    sites = [i for w in windows(reel)[0] for i in range(w.positions[1], w.positions[2]+1)]
    active = [i for i in sites if seq[i] is not None]
    detections = sum(p is not None for p in poses)
    status = ('no_tracks' if not detections else 'no_intervals' if not sites
              else 'no_usable_history' if not active else 'partial' if len(active) < len(sites) else 'covered')
    return dict(status=status, off_grid=len(pts), detected=detections, candidates=len(sites),
                with_history=len(active), with_velocity=sum(len(seq[i].poses)>1 for i in active),
                unavailable=[i for i in sites if seq[i] is None])


def checked(reel, history, *, method='both', predict=None, version=None):
    if history['reel'] != reel.record()['checksum']:
        raise ValueError('history belongs to another reel')
    pts, poses = history['pts'], history['poses']
    audit = coverage(reel, pts, poses)
    if audit['status'] in ('no_tracks', 'no_usable_history'):
        raise ValueError(audit['status'] + ' — check the target in the wrist archive before searching')
    return build(reel, pts, poses, history['source'], method=method, predict=predict, version=version), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reel', type=Path)
    parser.add_argument('history', type=Path)
    parser.add_argument('schedule', type=Path)
    parser.add_argument('--method', choices=('hold', 'linear', 'both'), default='both')
    for key in ('archive', 'video', 'weights'):
        parser.add_argument('--'+key, type=Path)
    a = parser.parse_args()
    fresh = (a.archive, a.video, a.weights)
    if any(fresh) and not all(fresh):
        parser.error('specify --archive, --weights and --video together, or use a saved history')
    if a.schedule.exists() or a.video and a.history.exists():
        parser.error('output exists')
    reel = Reel.load(json.loads(a.reel.read_bytes()))
    if a.video:
        from vision import Estimator
        click = anchor(reel, Archive(a.archive))
        write(extract(a.video, reel, Estimator(a.weights), click=click), a.history)
    history = read(reel, a.history)
    try:
        table, audit = checked(reel, history, method=a.method)
    except ValueError as exc:
        parser.error(str(exc))
    table.write(a.schedule)
    print(dumps(dict(clock=table.record()['checksum'], coverage=audit)))


if __name__ == '__main__':
    main()
