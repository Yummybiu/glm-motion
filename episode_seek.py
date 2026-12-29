"""Incremental evidence for duration queries on one recording.

The reader evaluates ONE frame at a time (two independent wrist crops).
A fresh clip is sampled on an honest clock. Further queries reuse committed
observations. The table of raw answers is always returned, including conflicts.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import tempfile

from batch_read import read_batches
from episode_check import Episode, Observation, check
from episode_proof import Reading, trace_path
from episode_reader import LocalGLM, QUESTIONS
from episode_video import Archive, digest, extract, write_archive, SIZE
from request_journal import Conflict, Journal, signature

OPS = {'至少': 'ge', '超过': 'gt', '不超过': 'le', '少于': 'lt', '恰好': 'eq'}
STATES = {'没拿哑铃': -1, '拿着哑铃': 1}
WARNING = '属于离散观测支持的候选，未观测的时间仍可能存在短暂中断。'


@dataclass(frozen=True)
class Goal:
    state: int
    op: str
    seconds: int

    def __post_init__(self):
        if (type(self.state) is not int or self.state not in (-1, 1)
                or type(self.seconds) is not int or not 1 <= self.seconds <= 3600
                or self.op not in OPS.values()):
            raise ValueError("invalid goal")


def parse(text):
    if type(text) is not str or len(text) > 80:
        raise ValueError('expected a short Chinese interval request')
    m = re.fullmatch(r'找出(没拿哑铃|拿着哑铃)(至少|超过|不超过|少于|恰好)([1-9][0-9]{0,3})秒的片段[。]?',
                     text.strip())
    if not m:
        raise ValueError("unsupported request, try 找出没拿哑铃至少10秒的片段")
    return Goal(STATES[m[1]], OPS[m[2]], int(m[3]))


def combine(row, scores):
    """One positive suffices. Negative needs both. Never impute a missing hand."""
    values = [scores[x['rgb']] for x in row['hands'].values() if x['rgb'] in scores]
    valid = [v for v in values if v['argmax'] in (32, 33)]
    if any(v['yes'] > v['no'] for v in valid):
        return 1
    if len(valid) == 2 and all(v['no'] > v['yes'] for v in valid):
        return -1
    return 0


def _validate(key, row):
    if (not isinstance(row, dict) or set(row) != {'key', 'yes', 'no', 'argmax'}
            or key != row['key'] or type(row['argmax']) is not int or row['argmax'] < 0
            or not all(type(row[k]) in (int, float) and math.isfinite(row[k]) for k in ('yes', 'no'))
            or row['argmax'] == 32 and row['yes'] < row['no']
            or row['argmax'] == 33 and row['yes'] > row['no']):
        raise ValueError("invalid or misbound observation")


def primary(n, stride):
    if type(stride) is not int or not 1 <= stride <= 4 or n < 2:
        raise ValueError("invalid schedule")
    return sorted(set(range(0, n, stride)) | {n - 1})


def selected(archive, order):
    return tuple(dict.fromkeys(hand['rgb'] for i in order
                               for _, hand in sorted(archive.rows[i]['hands'].items())))


def _view_log(archive, order, scores):
    data = []
    for i in sorted(order):
        row = archive.rows[i]
        items = {k: dict(**hand, score=scores.get(hand['rgb'])) for k, hand in row['hands'].items()}
        data.append(dict(index=i, frame=row['frame'], pts=row['pts'], tick=row['tick'],
                         elapsed_s=row['tick'] / archive.clock, state=combine(row, scores), hands=items))
    return data


def support(archive, order, scores):
    """Build only complete intervals. A missing view is a gap in knowledge."""
    series = _view_log(archive, order, scores)
    clock = archive.clock
    records, out, skips = [], [], []
    for cur in series:
        if records and cur['tick'] - records[-1].frame > 4 * clock:
            skips.append([records[-1].frame, cur['tick']])
            out.extend(trace_path(records))
            records = []
        # Carry a prediction through unknowns only for proposing a bracket.
        # The raw zero stays on the record and blocks confirmation.
        if not records and not cur['state']:
            continue
        records.append(Reading(cur['tick'], cur['state'], cur['state'] or records[-1].path))
    if records:
        out.extend(trace_path(records))
    return series, [r for r in out if not r.is_event], skips


def proposals(archive, order, scores, goal):
    series, traces, skips = support(archive, order, scores)
    result = []
    for t in traces:
        if t.kind != ('positive' if goal.state > 0 else 'negative'):
            continue
        episode = Episode(goal.state, t.start, t.end)
        old = tuple(Observation(r['tick'], r['state']) for r in series
                    if episode.start.lo <= r['tick'] <= episode.end.hi)
        review = check(episode, old, (), goal.op, goal.seconds * archive.clock)
        result.append((episode, old, review))
    return series, result, skips


def wrist_deviation(rows, i, known):
    """Largest wrist-centre departure from interpolation in pixels.

    Uses only the *indexed boxes* between neighbouring knots. Never peeks
    at a crop, score, hand state or reference. A box can be clipped. This
    is an offline motion heuristic, not a claim of contact or a forecast.
    """
    left = max((k for k in known if k < i), default=None)
    right = min((k for k in known if k > i), default=None)
    if left is None or right is None:
        return 0.0
    a, b, c = (rows[x] for x in (left, i, right))
    t = (b['tick'] - a['tick']) / (c['tick'] - a['tick'])
    def centre(hand):
        x, y, right, bottom = hand['box']
        return complex(x + right, y + bottom) / 2
    keys = a['hands'].keys() & b['hands'].keys() & c['hands'].keys()
    def residual(k):
        u, v, w = (centre(r['hands'][k]) for r in (a, b, c))
        return abs(v - (u + t * (w - u)))
    return max((residual(k) for k in keys), default=0.0)


def suggest(archive, old, candidates, *, limit=2, target='pending', inspected=(),
            policy='spacing', audit=None):
    """Price observations before requesting any new logits.

    First split the widest uncertain bracket. When already supported, try
    to disprove continuity at the largest unsampled interior gap.
    """
    if (target not in ('pending', 'all') or type(limit) is not int or not 0 <= limit <= 12
            or policy not in ('spacing', 'motion')):
        raise ValueError('invalid follow-up policy')
    rows = archive.rows
    ticks = [v['tick'] for v in rows]
    chosen = []
    taken = set(old) | set(inspected)
    for ep, prior, receipt in candidates:
        if receipt.status == 'exclude' or target == 'pending' and receipt.status != 'review':
            continue
        options = [i for i, t in enumerate(ticks) if ep.start.lo < t < ep.end.hi and i not in taken]
        if not options:
            continue
        relevant = [i for i, t in enumerate(ticks) if i in taken and ep.start.lo <= t <= ep.end.hi]
        # A second question inherits earlier inspections. Limit is cumulative
        # per proposal (for this initial grid). Raising it opens another round.
        previous = sum(ep.start.lo < ticks[i] < ep.end.hi for i in inspected)
        for _ in range(min(limit - previous, len(options))):
            need_edge = 'threshold_uncertain' in receipt.reasons
            def priority(i):
                t = ticks[i]
                inside = ep.start.hi < t < ep.end.lo
                width = min(abs(t - ticks[r]) for r in relevant)
                motion = wrist_deviation(rows, i, relevant) if policy == 'motion' else 0.0
                # An uncertain threshold needs a narrower boundary first.
                # For a supported interval, try to find a counterexample.
                return ((inside != need_edge, width, motion, -i) if need_edge
                        else (inside != need_edge, motion, width, -i))
            j = max(options, key=priority)
            if audit is not None:
                audit.append(dict(index=j, frame=rows[j]['frame'],
                                  objective='threshold' if need_edge else 'continuity',
                                  interior=ep.start.hi < ticks[j] < ep.end.lo,
                                  deviation_px=wrist_deviation(rows, j, relevant),
                                  distance_s=min(abs(ticks[j]-ticks[r]) for r in relevant) / archive.clock))
            chosen.append(j)
            relevant.append(j)
            options.remove(j)
            taken.add(j)
    return sorted(chosen)


def _report(archive, result):
    table = {r['tick']: r for r in archive.rows}
    def endpoint(span):
        points = [table[span.lo], table[span.hi]]
        return dict(frames=[r['frame'] for r in points],
                    pts=[r['pts'] for r in points],
                    seconds=[r['tick'] / archive.clock for r in points])
    def span(ep):
        return dict(start=endpoint(ep.start), end=endpoint(ep.end),
                    duration_s=[ep.duration.lo / archive.clock, ep.duration.hi / archive.clock])
    return dict(original=span(result.original), current=span(result.result), status=result.status,
                reasons=list(result.reasons), gap_s=result.max_gap / archive.clock,
                more_frames=[table[t]['frame'] for t in result.added])


def render(archive, first, extras, goal, scores):
    old, found, skipped = proposals(archive, first, scores, goal)
    extra = _view_log(archive, extras, scores)
    data = []
    for ep, seen, original in found:
        more = tuple(Observation(z['tick'], z['state']) for z in extra if ep.start.lo < z['tick'] < ep.end.hi)
        after = check(ep, seen, more, goal.op, goal.seconds * archive.clock)
        data.append(dict(previous=original.status, **_report(archive, after)))
    # Preserve the audit above. Also reconstruct complete brackets from the
    # union in case a single interruption split an interval or revealed a
    # new one. Neither table proves absence between samples or at clip ends.
    _, revised, holes = proposals(archive, sorted(first + extras), scores, goal)
    return dict(intent=asdict(goal), intervals=data,
                rebuilt=[_report(archive, r) for _, _, r in revised],
                rebuilt_holes_s=[[t / archive.clock for t in pair] for pair in holes],
                elapsed_holes_s=[[t / archive.clock for t in pair]
                for pair in skipped], observations=sorted(old + extra, key=lambda a: a['tick']),
                unknown_frames=[z['frame'] for z in sorted(old + extra, key=lambda a: a['tick']) if not z['state']],
                warning=WARNING)


class VersionedIndex:
    """A single immutable archive, one reader version and an append-only score journal."""
    def __init__(self, archive, journal, revision, task, reader=None):
        self.a, self.j, self.read = archive, journal, reader
        if task not in QUESTIONS or not isinstance(revision, str) or not revision:
            raise ValueError('bad task or revision')
        if reader is not None and (reader.version != revision or reader.task != task):
            raise ValueError('reader version changed')
        self.task = task
        self.revision = revision
        self.identity = signature(dict(archive=archive.version, revision=revision, task=task,
                                       prompt=QUESTIONS[task], schema=1))
        self.ns = 'answer.' + self.identity
        self.valid = set(selected(archive, range(len(archive.rows))))

    def _cached(self, keys):
        if not set(keys) <= self.valid:
            raise ValueError('view outside archive')
        found = {}
        requested = set(keys)
        with self.j._open() as con:
            rows = con.execute('SELECT rid,spec,result FROM tasks WHERE namespace=? AND result IS NOT NULL',
                               (self.ns,))
            for key, spec, result in rows:
                if key not in requested:
                    continue
                u = json.loads(result)
                if (signature(dict(key=key, version=self.identity)) != spec
                        or signature(u['score']) != u['sum']):
                    raise ValueError('cache mismatch')
                _validate(key, u['score'])
                found[key] = u['score']
        return found

    def acquire(self, keys, *, max_images, request, spec, dry):
        """Pin a plan under one request ID. Reuse checked observations on restart."""
        if type(max_images) is not int or max_images < 0 or type(dry) is not bool:
            raise ValueError('invalid compute budget')
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate view')
        cached = self._cached(keys)
        pending = tuple(k for k in keys if k not in cached)
        need = len(pending)
        receipt = dict(input_images=len(keys), previously_scored=len(cached), new_images=need,
                       limit_images=max_images, affordable=need <= max_images, paid_now=0,
                       visual_tokens_now=0, request=request)
        if dry:
            return cached, receipt
        if need > max_images:
            raise ValueError(f'need {need} more images, limit {max_images}')
        if need and self.read is None:
            raise ValueError('fresh inference required, supply the same local model')
        plan = dict(spec=spec, source=self.identity, views=list(keys), limit=max_images,
                    code=digest(__file__))
        # This request binds a list of currently missing views once. Future restarts
        # can use the same receipts even after some batches are now in the cache.
        locked, _, _ = self.j.run('request', request, plan, lambda: list(pending))
        if (not isinstance(locked, list) or not set(locked) <= set(keys)
                or len(locked) != len(set(locked)) or not set(pending) <= set(locked)):
            raise RuntimeError('changed selection or lost observation')
        def validate(ids, rows):
            if type(rows) is not list or len(ids) != len(rows):
                raise ValueError('invalid batch length')
            for key, row in zip(ids, rows):
                _validate(key, row)

        def save_observation(key, score):
            item = dict(key=key, version=self.identity)
            row, _, _ = self.j.run(self.ns, key, item, lambda: dict(score=score, sum=signature(score)))
            if row != dict(score=score, sum=signature(score)):
                raise RuntimeError('a concurrent read disagreed, check the two runs')
            cached[key] = score

        def call(ids):
            reuse = self._cached(ids)
            todo = [k for k in ids if k not in reuse]
            if todo:
                more = self.read(list(zip(todo, self.a.pixels(todo))))
                validate(todo, more)
                fresh.extend(todo)
                for key, score in zip(todo, more):
                    save_observation(key, score)
                reuse.update(zip(todo, more))
            return [reuse[k] for k in ids]

        fresh = []
        finished = read_batches(self.j, "video", request, signature(plan), locked, 12, max_images,
                                call, validate=validate, lease=900)
        for batch in finished.batches:
            for key, score in zip(batch.items, batch.output):
                if key not in cached:
                    save_observation(key, score)
                elif cached[key] != score:
                    raise RuntimeError("cache and batch disagree")
        if set(cached) != set(keys) or len(fresh) > max_images:
            raise RuntimeError("incomplete or over budget")
        receipt.update(paid_now=len(fresh), visual_tokens_now=16 * len(fresh),
                       plan=finished.plan, restored_images=finished.resumed)
        return cached, receipt

    def _snapshot(self, request, spec, first, goal, dry):
        """New requests inherit all existing evidence. Retries keep their own view.

        A completed request may be reproduced after a new observation has
        overturned its answer. Mark it historical instead of changing history.
        A partial pair left by an interrupted call can disprove an absence,
        but one negative wrist cannot certify that absence.
        """
        initial = selected(self.a, first)
        known = self._cached(self.valid)
        if spec['phase'] == 'follow' and not set(initial) <= set(known):
            raise ValueError('first run the initial search with this stride')
        def propose():
            extras = []
            audit = []
            prior = sorted(known.keys() - set(initial))
            old = set(prior) | set(initial)
            inherit = [i for i, r in enumerate(self.a.rows) if i not in first
                       and (not r['hands'] or any(x['rgb'] in old for x in r['hands'].values()))]
            if spec['phase'] == 'follow':
                _, candidates, _ = proposals(self.a, first, known, goal)
                extras = suggest(self.a, first, candidates, limit=spec['limit'],
                                 target=spec['target'], inspected=inherit,
                                 policy=spec['selection'], audit=audit)
            payload = dict(inherit=inherit, saved=prior, extra=extras, audit=audit)
            return dict(selection=payload, check=signature(payload))

        # A price check or a rejection before the first model call should
        # not reserve the ID. Allow a user to provision the correct revision
        # or accept a new budget without inventing a new request.
        with self.j._open() as con:
            row = con.execute("SELECT spec,result FROM tasks WHERE namespace='view' AND rid=?",
                              (request,)).fetchone()
        if row and row[0] != signature(spec):
            raise Conflict
        replay = bool(row and row[1])
        frozen = json.loads(row[1]) if replay else propose()
        if not dry:
            required = set(selected(self.a, first + frozen['selection']['extra'])) - set(known)
            if len(required) > spec['max_images']:
                raise ValueError(f"need {len(required)} more images, limit {spec['max_images']}")
            if required and self.read is None:
                raise ValueError('fresh inference required, supply the same local model')
            checked = frozen
            frozen, replay, _ = self.j.run('view', request, spec, lambda: checked)
        pick = frozen['selection']
        if (signature(pick) != frozen['check'] or not set(pick['saved']) <= set(known)
                or len(set(first + pick['inherit'] + pick['extra'])) != (
                    len(first) + len(pick['inherit']) + len(pick['extra']))):
            raise RuntimeError('lost or changed snapshot')
        keys = tuple(dict.fromkeys(selected(self.a, sorted(first + pick['extra'])) + tuple(pick['saved'])))
        return keys, sorted(pick['inherit'] + pick['extra']), pick, replay

    def search(self, goal, request, *, stride=3, phase='initial', limit=2, target='pending',
               max_images=0, dry=False, policy='spacing'):
        if not isinstance(goal, Goal) or phase not in ('initial', 'follow'):
            raise ValueError('expected a duration goal and a valid phase')
        if not isinstance(request, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}', request):
            raise ValueError('invalid request id')
        if (policy not in ('spacing', 'motion') or target not in ('pending', 'all')
                or type(limit) is not int or not 0 <= limit <= 12
                or type(max_images) is not int or max_images < 0 or type(dry) is not bool):
            raise ValueError('bad policy or budget')
        first = primary(len(self.a.rows), stride)
        spec = dict(intent=asdict(goal), stride=stride, phase=phase, limit=limit, target=target,
                    identity=self.identity, selection=policy, policy=digest(__file__), max_images=max_images)
        keys, extras, snapshot, retry = self._snapshot(request, spec, first, goal, dry)
        scores, cost = self.acquire(keys, max_images=max_images, request=request, spec=spec, dry=dry)
        newer = self._cached(self.valid - set(keys))
        data = dict(version=self.identity, archive=self.a.version, revision=self.revision,
                    question=QUESTIONS[self.task], proxy=self.task == 'visible', fps_basis='PTS',
                    ticks_per_second=self.a.clock, source_sha256=self.a.info['source'],
                    native_tick_units=self.a.info['pose'].get('pts_step', 1),
                    preview=dry, cost=cost, initial_frames=[self.a.rows[i]['frame'] for i in first],
                    inherited_frames=[self.a.rows[i]['frame'] for i in snapshot['inherit']],
                    follow_frames=[self.a.rows[i]['frame'] for i in snapshot['extra']],
                    selection_policy=policy, selection_trace=snapshot['audit'],
                    replayed_selection=retry, historical=bool(newer),
                    newer_images=len(newer), snapshot_sha256=signature(snapshot))
        if not dry:
            data.update(render(self.a, first, extras, goal, scores))
            n = len(data['intervals']) + len(data['rebuilt'])
            if n:
                data['outcome'] = 'candidates'
            elif data['unknown_frames'] or data['elapsed_holes_s']:
                data['outcome'] = 'incomplete'
            else:
                data['outcome'] = 'no_complete_candidate'
        return data


def synthetic():
    """Exercise real SQLite, prices and proof reconstruction on generated values only."""
    from hashlib import sha256
    class Samples:
        version = 'synthetic-only'
        task = 'holding'

        def __call__(self, patches):
            result = []
            for key, pixels in patches:
                tick = pixels[0]
                yes = 1 if tick <= 1 or tick >= 14 else -1
                result.append(dict(key=key, yes=yes, no=-yes, argmax=32 if yes > 0 else 33))
            return result

    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / 'video.sqlite'
        def values():
            for i in range(16):
                pair = {}
                for hand in (0, 1):
                    raw = bytes([i, hand, 17]) * SIZE**2
                    meta = dict(box=[0, 0, SIZE, SIZE], rgb=sha256(raw).hexdigest())
                    pair[hand] = (meta, raw)
                yield 30 * i, 100 + i, i, pair
        write_archive(db, dict(source='synthetic', clock=1, width=SIZE, height=SIZE, pose={}), values())
        reader = Samples()
        engine = VersionedIndex(Archive(db), Journal(Path(folder) / 'log.sqlite'),
                                reader.version, reader.task, reader)
        goal = parse('找出没拿哑铃至少10秒的片段')
        a = engine.search(goal, 'first', max_images=12)
        b = engine.search(goal, 'more', phase='follow', limit=4, max_images=8)
        c = engine.search(parse('找出没拿哑铃超过11秒的片段'), 'other', max_images=0)
        return [dict(request=k['cost']['request'], images=k['cost']['paid_now'],
                     range_s=k['intervals'][0]['current']['duration_s'],
                     decision=k['intervals'][0]['status']) for k in (a, b, c)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd', required=True)
    commands.add_parser('demo', help='run synthetic data, no model')
    prepare = commands.add_parser('extract', help='private wrist archive, single person')
    prepare.add_argument('input', type=Path)
    prepare.add_argument('--out', type=Path, required=True)
    prepare.add_argument('--weights', type=Path, required=True)
    prepare.add_argument('--click', nargs=2, type=float, required=True)
    search = commands.add_parser('query', help='return complete proposed intervals only')
    search.add_argument('--archive', type=Path, required=True)
    search.add_argument('--journal', type=Path, required=True)
    search.add_argument('--text', required=True)
    search.add_argument('--request', required=True)
    search.add_argument('--task', choices=tuple(QUESTIONS), default='holding')
    choice = search.add_mutually_exclusive_group()
    choice.add_argument('--model', type=Path, help='local GLM-4.6V-Flash checkpoint')
    choice.add_argument('--revision', help='from an earlier result, never opens GPU')
    search.add_argument('--stride', type=int, choices=(1, 2, 3, 4), default=3)
    search.add_argument('--follow', action='store_true')
    search.add_argument('--target', choices=('pending', 'all'), default='pending')
    search.add_argument('--policy', choices=('spacing', 'motion'), default='spacing',
                        help='choose inspections by gap coverage or by wrist deviation')
    search.add_argument('--limit', type=int, default=2)
    search.add_argument('--max-images', type=int, default=0)
    search.add_argument('--preview', action='store_true')
    args = parser.parse_args(argv)
    if args.cmd == 'extract':
        result = extract(args.input, args.out, args.weights, args.click)
    elif args.cmd == 'demo':
        result = dict(synthetic=True, requests=synthetic())
    else:
        goal = parse(args.text)
        if args.archive.resolve() == args.journal.resolve():
            raise ValueError('separate archive and journal paths required')
        if not args.model and not args.revision and (not args.preview or args.follow):
            raise ValueError('provide a checkpoint or an existing revision')
        reader = LocalGLM(args.model, args.task) if args.model else None
        rev = reader.version if reader else args.revision or 'unpriced-initial-preview'
        index = VersionedIndex(Archive(args.archive), Journal(args.journal), rev, args.task, reader)
        result = index.search(goal, args.request, stride=args.stride, phase='follow' if args.follow else 'initial',
                              limit=args.limit, target=args.target, policy=args.policy,
                              max_images=args.max_images, dry=args.preview)
        if reader:
            result['gpu_batches'] = reader.stats
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
