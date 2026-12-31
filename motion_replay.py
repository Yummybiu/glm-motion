"""Export a local, silent H.264 review clip with a verified PTS map.

The index points at a specific source file. Resolve only that basename, check
the bytes and presentation times, and re-open the export before handing it out.
No ffmpeg subprocess, network URL or filename supplied by a model.
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile

from motion_events import Proposal, ROLES
from request_journal import signature


def digest(path):
    code = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            code.update(part)
    return code.hexdigest()


def export_clip(item, media_root, destination, *, pad=1):
    if not isinstance(item, Proposal) or type(pad) is not int or not 0 <= pad <= 10:
        raise ValueError('invalid review request')
    import av
    reel = item.clip
    root = Path(media_root).resolve(strict=True)
    source = (root / reel.video).resolve(strict=True)
    dest = Path(destination).resolve()
    meta = dest.with_suffix('.review.json')
    if (source.parent != root or not source.is_file() or source == dest
            or dest.suffix.lower() != '.mp4' or dest.exists() or meta.exists()):
        raise ValueError('expected indexed media and a new MP4 destination')
    if digest(source) != reel.source:
        raise ValueError('media changed since indexing')
    start = reel.tick(item.points[0]) - reel.clock * pad
    stop = reel.tick(item.points[-1]) + reel.clock * pad
    checks = {s.frame: s.pts for s in reel.rows[item.points[0]:item.points[-1]+1]}
    dt = Fraction(reel.step, reel.clock)
    ticks, seen, links = [], set(), {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / 'review.mp4'
        with av.open(str(source)) as src, av.open(str(tmp), 'w') as dst:
            if len(src.streams.video) != 1:
                raise ValueError('expected one video stream')
            stream = src.streams.video[0]
            stream.thread_count = 2
            out = dst.add_stream('libx264', rate=stream.average_rate or 30)
            out.width, out.height = stream.width, stream.height
            if stream.width % 2 or stream.height % 2:
                raise ValueError('expected even frame dimensions')
            out.pix_fmt = 'yuv420p'
            out.codec_context.thread_count = 2
            out.options = dict(preset='veryfast', crf='18', bf='0')
            out.time_base = out.codec_context.time_base = dt
            last = None
            for index, frame in enumerate(src.decode(stream), reel.first):
                pts = frame.pts
                if (frame.time_base != dt or pts is None or
                        (last is None and pts != reel.origin) or (last is not None and pts <= last)):
                    raise ValueError('source clock mismatch')
                last = pts
                if index in checks:
                    if pts != checks[index]:
                        raise ValueError('frame and presentation timestamp disagree')
                    seen.add(index)
                t = reel.offset + (pts - reel.origin)*reel.step
                if t < start:
                    continue
                if t > stop:
                    break
                if index in checks:
                    links[index] = len(ticks)
                ticks.append(pts)
                picture = frame.reformat(format=out.pix_fmt)
                picture.time_base = dt
                picture.pts = pts-ticks[0]
                for packet in out.encode(picture):
                    dst.mux(packet)
            for packet in out.encode():
                dst.mux(packet)
        if set(checks) != seen or set(links) != seen or not ticks:
            raise ValueError('missing a required observation')
        with av.open(str(tmp)) as f:
            actual = [x.pts*x.time_base for x in f.decode(video=0)]
        if actual != [(t-ticks[0])*dt for t in ticks]:
            raise ValueError('export did not preserve the presentation timeline')
        if digest(source) != reel.source:
            raise ValueError('source was modified during export')
        events = {role: dict(frame=links[reel.rows[i].frame],
                             seconds=float(actual[links[reel.rows[i].frame]]))
                  for role, i in zip(ROLES, item.points)}
        body = dict(proposal=item.as_dict(), video=dest.name, sha256=digest(tmp),
                    reel=reel.record()['checksum'], pad=pad, review=events,
                    original_pts=ticks, sound=False, frames=len(ticks))
        doc = dict(review=body, checksum=signature(body))
        temporary = tmp.with_suffix('.json')
        temporary.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2),
                             encoding='utf-8')
        # Refuse to overwrite any existing delivery, including a concurrent one.
        import os
        os.link(tmp, dest)
        try:
            os.link(temporary, meta)
        except Exception:
            dest.unlink()
            raise
    return doc
