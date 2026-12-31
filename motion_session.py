"""Read-only, evidence-bound follow-ups over a local video library.

Build once, then make cheap CPU queries. This grammar only accepts a small
subset of Chinese. Use Goal for structured integrations. Scores are ordered
within a single revision, never interpreted as probabilities.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from unicodedata import normalize

from break_plan import Goal, clean
from break_terms import terms
from motion_events import Proposal, Reel, TARGETS, leaders, windows
from motion_continuity import chain_issues
from request_journal import signature


def load_reels(path):
    paths = sorted(Path(path).glob('*.reel.json')) if Path(path).is_dir() else [Path(path)]
    return [Reel.load(json.loads(f.read_bytes())) for f in paths]


@dataclass(frozen=True)
class Page:
    rows: tuple[Proposal, ...]
    partial: tuple[Proposal, ...]
    meta: dict

    def record(self):
        return dict(matches=[p.as_dict() for p in self.rows],
                    review=[p.as_dict() for p in self.partial], **self.meta)


def _trim(values, k):
    # At most one score per clip, with each tied time still present.
    ordered = sorted(values, key=lambda x: (-x.score, x.clip.clip, x.points))
    clips = {}
    for item in ordered:
        clips[item.clip.clip] = item.score
    if len(clips) > k:
        cutoff = list(clips.values())[k-1]
        ordered = [item for item in ordered if item.score >= cutoff]
    return tuple(ordered), len(clips)


class Library:
    def __init__(self, reels, *, max_gap=4):
        reels = tuple(reels)
        if not reels or not all(isinstance(r, Reel) for r in reels):
            raise ValueError('empty or invalid library')
        if len(set(r.revision for r in reels)) != 1:
            raise ValueError('incompatible scoring revisions')
        for field in ('clip', 'source', 'video'):
            if len(set(getattr(r, field).casefold() for r in reels)) != len(reels):
                raise ValueError('duplicate media, file name or key')
        self.reels = {r.clip: r for r in reels}
        self.max_gap = max_gap
        self.by_clip = {r.clip: windows(r, max_gap=max_gap) for r in reels}
        self.events = {(r.clip, t): tuple(leaders(r, self.by_clip[r.clip][0], t))
                       for r in reels for t in TARGETS}
        self.revision = reels[0].revision
        self.key = signature(['motion-session-v1', max_gap, sorted(
            (r.clip, r.record()['checksum']) for r in reels)])

    def validate(self, p):
        if not (isinstance(p, Proposal) and self.reels.get(p.clip.clip) == p.clip
                and any(p in group for group in self.events[p.clip.clip, p.target])):
            raise ValueError('stale or foreign event')
        return p

    def find(self, goal, *, k=5, clip=None, before=None):
        if not isinstance(goal, Goal) or type(k) is not int or k < 1:
            raise ValueError('expected goal and positive limit')
        if before is not None:
            current = self.validate(before).clip.clip
            if clip is not None and current != clip:
                raise ValueError('cannot change source on a follow-up')
            clip = current
        if clip is not None and clip not in self.reels:
            raise ValueError('unknown clip')
        keys = [clip] if clip is not None else sorted(self.reels)
        chosen, later, blocked, examined, absent, excluded = [], [], 0, 0, 0, 0
        for key in keys:
            reel = self.reels[key]
            wins, invalid = self.by_clip[key]
            end = before.points[0] if before else len(reel.rows)-1
            blocked += sum(last <= reel.rows[end].frame for _, last, _ in invalid)
            examined += sum(w.positions[-1] <= end for w in wins)
            groups = [g for g in self.events[key, goal.target] if g[0].points[-1] <= end]
            absent += sum(w.positions[-1] <= end for w in wins) - len(groups)
            kept, near = [], []
            for group in groups:
                kind = group[0].test(goal)
                if kind == 'exclude':
                    excluded += 1
                else:
                    (kept if kind == 'match' else near).append(group)
            for out, seq in [(chosen, kept), (later, near)]:
                if not seq:
                    continue
                if before:
                    out.extend(seq[-1])
                else:
                    best = max(g[0].score for g in seq)
                    out.extend(p for g in seq if g[0].score == best for p in g)
        rows, total = _trim(chosen, k)
        pending, n_pending = _trim(later, k)
        return Page(rows, pending, dict(
            library=self.key, revision=self.revision, plan=goal.record(), limit=k,
            scope=clip, clips=len(keys), matched_clips=total, uncertain_clips=n_pending,
            eligible=examined, filtered_duration=excluded, no_positive_relation=absent,
            rejected=blocked, earlier_than=before.window.key if before else None,
            coverage='sampled_only', order='nearest_earlier' if before else 'score'))


TARGET = r'(?:手(?:里|中|上)?(?:正|有)?|正在)?(?:拿|握|抓|手持)(?:了|住|着|过|起)?手机|(?:用)?手?(?:碰|摸|触|接触|擦)(?:到|了|过|着)?(?:自己的?)?(?:头脸|头或脸|头部或脸部)'
END = r'(?:的)?(?:那次|那段|间歇|休息|那个间歇|的时候|视频|片段)?'
PREFIX = r'(?:请)?(?:帮我|给我|我想)?(?:查找|找找|搜|找|定位|检索|回看|看看)(?:到|出|一下)?(?:我)?'
REL = r'(?:在)?(?:放下|松开)(?:了)?(?:两只|两手的|手里的)?哑铃(?:之后|后|到)'
GRIP = r'(?:再|重新|再次|又)(?:拿起|握住|抓起|握上)(?:来)?(?:哑铃|它)?(?:之前|前|之间)'
PREV = r'(?:那|再)?(?:' + PREFIX + r')?(?:上|前)(?:一|1)?(?:个|次|段)(?:我)?'
FOLLOW = (r'(?:那|请问)?(?:这|那)(?:个|一)?(?:次|段|间歇|休息)(?:真的|真|到底|是否|有)?'
          r'(?:连续|一直)?(?:休息|间歇|空手|时长)?(?:了|有|达到过)?'
          r'(?:至少|最少|超过|大于|少于|不超过|小于|恰好|刚好|等于|不满|不到|至多|满了|满|达到|够了)?'
          r'§(?:以上|以内|以下)?(?:了|了吗|吗|没有|么)?'
          r'(?:中途(?:再|重新)?(?:拿起|握住)(?:来)?(?:过)?(?:哑铃)?也算中断)?')


def _target(s):
    return 'phone' if '手机' in s else 'head'


def parse(text):
    """Recognize only explicit plans. Never drop a body part or a negation."""
    raw = normalize('NFKC', clean(text))
    if re.search(r'\d[\s?。、,!]+\d', raw):
        raise ValueError('unsupported_request')
    s = re.sub(r'[\s?。、,!]', '', raw)
    if re.fullmatch(PREV + '(?:' + TARGET + ')' + END, s):
        return 'previous', Goal(_target(s)), False
    if re.fullmatch('(?:' + PREFIX + ')?' + REL + GRIP + '(?:' + TARGET + ')' + END, s):
        return 'search', Goal(_target(s)), False
    if re.fullmatch(r'(?:选|查看|看)(?:第)?([1-9]\d{0,3})(?:个|条)?', s):
        return 'select', int(re.search(r'\d+', s)[0]), False
    if '§' not in s:
        val = terms(s.replace('够了', '至少'))
        if re.search(r'(?:至少|最少|超过|大于|少于|不超过|小于|恰好|刚好|等于|不满|不到|至多|满了|满|达到)§(?:以上|以内|以下)', val.masked):
            raise ValueError('unsupported_request')
        if (val.seconds and val.op and val.op != 'any' and not val.inner
                and re.fullmatch(FOLLOW, val.masked)):
            return 'duration', (val.op, val.seconds), bool(re.search('连续|中断|一直', s))
    raise ValueError('unsupported_request')


class Session:
    def __init__(self, library, *, clip=None, k=5, check_previous=True):
        if not isinstance(library, Library) or (clip is not None and clip not in library.reels):
            raise ValueError('invalid session library or clip')
        if type(k) is not int or k < 1:
            raise ValueError('invalid limit')
        if type(check_previous) is not bool:
            raise ValueError('invalid support policy')
        self.check_previous = check_previous
        self.library, self.clip, self.k = library, clip, k
        self.current, self.options = None, ()

    def select(self, position):
        if type(position) is not int or not 1 <= position <= len(self.options):
            raise ValueError('invalid_selection')
        self.current = self.library.validate(self.options[position-1])
        return dict(kind='selected', event=self.current.as_dict(), position=position)

    def locate(self, goal, *, previous=False):
        if type(previous) is not bool:
            raise ValueError('invalid follow-up')
        if previous and self.current is None:
            raise ValueError('select_one_first')
        page = self.library.find(goal, k=self.k, clip=self.clip,
                                 before=self.current if previous else None)
        if previous and self.check_previous and page.rows:
            # Only one clip and the nearest earlier interval. Action ties
            # within that interval share the same four transition brackets.
            issues = chain_issues(self.current, page.rows[0], max_gap=self.library.max_gap)
            if any(issues.values()):
                self.options = ()
                data = page.record()
                data['withheld'] = data['matches']
                data['matches'] = []
                return dict(kind='previous', status='insufficient_support',
                            focused=self.current.window.key, issues=issues, **data)
        self.options = page.rows
        if len(page.rows) == 1:
            self.current = page.rows[0]
            status = 'selected'
        elif not page.rows:
            # A failed "previous" leaves the original event in focus.
            if not previous:
                self.current = None
            status = 'duration_unresolved' if page.partial else 'no_supported_candidate'
        else:
            self.current = None
            status = 'select_one_first'
        return dict(kind='previous' if previous else 'search', status=status,
                    focused=self.current.window.key if self.current else None, **page.record())

    def duration(self, op, seconds, *, continuous=False):
        if self.current is None:
            raise ValueError('select_one_first')
        if type(continuous) is not bool or op == 'any':
            raise ValueError('explicit duration required')
        item = self.library.validate(self.current)
        goal = Goal(item.target, op, seconds)
        conditional = item.test(goal)
        # An upper bound can disprove a minimum even if an interruption
        # shortened the rest. No unconditional affirmation across unseen gaps.
        answer = conditional
        if continuous and not (conditional == 'exclude' and op in ('ge', 'gt')):
            answer = 'review'
        return dict(kind='duration', plan=goal.record(), event=item.as_dict(),
                    sampled=conditional, continuous=continuous, result=answer,
                    continuity_verified=False, basis='conditional_on_predicted_brackets')

    def ask(self, text):
        kind, arg, strict = parse(text)
        if kind == 'select':
            return self.select(arg)
        if kind == 'duration':
            return self.duration(*arg, continuous=strict)
        return self.locate(arg, previous=kind == 'previous')

    def respond(self, text):
        """Recover from user input errors without moving the current event."""
        try:
            return self.ask(text)
        except ValueError as exc:
            code = str(exc)
            if code not in ('select_one_first', 'invalid_selection', 'unsupported_request'):
                raise
            return dict(kind='clarify', status=code, options=len(self.options),
                        focused=self.current.window.key if self.current else None)


def clock_text(value):
    ms = round(1000*value)
    return f'{ms//60000:02d}:{(ms//1000)%60:02d}.{ms%1000:03d}'


def describe(row):
    e = row['evidence']
    t = e['action']
    lo, hi = row['duration_ticks']
    name = '碰头脸' if row['target'] == 'head' else '手持手机'
    warning = ''
    if row.get('disputed_grips'):
        t0 = '、'.join(clock_text(i['seconds']) for i in row['disputed_grips'])
        warning = f'\n  {t0} 检出握持冲突。需回看，暂不判断持续时间。'
    a, b, c, d = [clock_text(e[s]['seconds']) for s in ('before', 'released', 'last_free', 'after')]
    return (f"{row['clip']}  {name}候选 {clock_text(t['seconds'])}  原片第 {t['frame']} 帧（从 0 开始）"
            f"  片内 {clock_text(t['playback'])}\n"
            f"  松开在 {a}–{b}  重握在 {c}–{d}  估计间隔 {lo/row['clock']:.3f}–{hi/row['clock']:.3f} 秒" + warning)


def human(reply):
    if reply['kind'] == 'clarify':
        if reply['status'] == 'unsupported_request':
            return ('无法完整识别这条要求，保留原结果。支持的动作是“手碰头脸”和“手持手机”。'
                    '例如“找我放下哑铃后再拿起前手碰头脸的那次”。')
        n = reply['options']
        if not n:
            return '当前没有可选片段。请先查找一个间歇。'
        return f'请选择第 1 至 {n} 条，例如“选1”，然后再追问。'
    if reply['kind'] == 'duration':
        note = {'match': '按采样范围符合', 'exclude': '按采样范围不符合',
                'review': '证据不足，需要复核'}[reply['result']]
        return describe(reply['event']) + f'\n  {note}。未逐帧确认连续性。'
    if reply['kind'] == 'selected':
        return describe(reply['event'])
    if reply['status'] == 'insufficient_support':
        event = {'current': '本次', 'previous': '前一次候选'}
        side = {'repeated_before': '松手前的持有', 'repeated_after': '重新握住后的持有',
                'repeated_free': '中间的空手'}
        parts = []
        for n, issues in reply['issues'].items():
            if 'no_conflict' in issues:
                parts.append(event[n] + '有握持冲突')
            missing = [side[q] for q in issues if q != 'no_conflict']
            if missing:
                parts.append(event[n] + '缺少' + '、'.join(missing) + '重复观测')
        missing = '，'.join(parts)
        return missing + '。暂缓推荐，仍保留本次片段。'
    lines = [f'{j}. {describe(row)}' for j, row in enumerate(reply['matches'], 1)]
    if not lines:
        lines = ['采样范围内没有足够证据推荐。']
    if reply['status'] == 'select_one_first':
        lines.append('有多个结果，请先用“选1”等指令指定一条。')
    if reply['review']:
        lines.append(f"另有 {reply['uncertain_clips']} 段时长需要复核。")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library')
    parser.add_argument('queries', nargs='+')
    parser.add_argument('--clip')
    parser.add_argument('--top', type=int, default=5)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--allow-singletons', action='store_true',
                        help='exploratory mode, allow single-sample support on follow-ups')
    parser.add_argument('--media', help='directory containing the indexed files')
    parser.add_argument('--export', help='new directory for silent review MP4s')
    args = parser.parse_args()
    if bool(args.media) != bool(args.export):
        parser.error('pass --media and --export together')
    session = Session(Library(load_reels(args.library)), clip=args.clip, k=args.top,
                      check_previous=not args.allow_singletons)
    if args.export:
        from motion_replay import export_clip
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=False)
    rendered = {}
    for query in args.queries:
        reply = session.respond(query)
        if (args.export and session.current is not None
                and (reply['kind'] in ('selected', 'duration') or reply.get('status') == 'selected')):
            p = session.current
            name = f'{p.clip.clip}_{p.target}_{p.clip.rows[p.at].frame}.mp4'
            if name not in rendered:
                body = export_clip(p, args.media, out/name)['review']
                rendered[name] = dict(file=name, at=body['review']['action']['seconds'],
                                      sha256=body['sha256'])
            reply['replay'] = rendered[name]
        if args.json:
            print(json.dumps(reply, ensure_ascii=False, allow_nan=False))
        else:
            print(human(reply))
            if 'replay' in reply:
                print('  回放', reply['replay']['file'], clock_text(reply['replay']['at']))


if __name__ == '__main__':
    main()
