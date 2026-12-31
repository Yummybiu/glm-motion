"""A second, separately costed GLM reading of the first contact candidate.

A ranking margin and a binary visibility judgement have different meanings.
Never search for a different instant after a failed check. Candidate-only
results are intended for video review, not assertions about invisible frames.
"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np

from episode_video import digest
from motion_events import Reel
from motion_index import _write
import region_index as ri
from region_session import AREAS, AreaIndex, AreaSession, Scores, render
from request_journal import signature, dumps


SCHEMA = 'motion-check-v1'
POLICIES = ('mean', 'both', 'margin')


def questions(codes=tuple(AREAS)):
    if not codes or any(c not in AREAS for c in codes) or len(set(codes)) != len(codes):
        raise ValueError('supply distinct contact codes')
    for code in codes:
        target = ri.QUESTIONS[tuple(AREAS).index(code)]
        for order, suffix in enumerate(('A=是。B=否。', 'A=否。B=是。')):
            yield code+str(order), '能不能从图中看清'+target+'？'+suffix+'只输出一个选项字母。'


def read(model, processor, pictures, *, codes=tuple(AREAS), rank=False, batch=12):
    """Reuse the vision tower once per image, never share language states.

    A row holds logits for A..E and the winning token of the entire vocabulary.
    With rank=True the five rotated location questions precede binary checks.
    Set codes=(area,) and batch=1 for one nominated site.
    """
    import torch
    from PIL import Image
    if (type(batch) is not int or not 1 <= batch <= 16 or type(rank) is not bool
            or model.training or next(model.parameters()).dtype != torch.bfloat16):
        raise ValueError('BF16 evaluation and a batch of 1 to 16 required')
    if (not isinstance(pictures, np.ndarray) or pictures.dtype != np.uint8
            or pictures.ndim != 4 or pictures.shape[1:] != (280, 280, 3)):
        raise ValueError('expected Nx280x280x3 RGB bytes')
    p, trunk = processor, model.model
    device = next(model.parameters()).device
    if [p.tokenizer.encode(x, add_special_tokens=False) for x in
            [*'ABCDE', '<|begin_of_box|>']] != [[32], [33], [34], [35], [36], [151361]]:
        raise ValueError('unsupported option vocabulary')
    instructions = (list(ri.requests()) if rank else []) + list(questions(codes))
    prompts = []
    for _, q in instructions:
        content = [dict(type='image'), dict(type='text', text=q)]
        msg = [dict(role='user', content=content)]
        prompts.append(p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)+'<|begin_of_box|>')
    stats = dict(encoded_visual_tokens=0, input_tokens=0, native_check_tokens=0, native_rows=0,
                 ranking_tokens=0, check_tokens=0, encoded_images=len(pictures))
    rows = []
    with torch.inference_mode():
        for start in range(0, len(pictures), batch):
            photos = [Image.fromarray(row) for row in pictures[start:start+batch]]
            n = len(photos)
            q = p.image_processor(images=photos, return_tensors='pt').to(device)
            if q.image_grid_thw.tolist() != [[1, 20, 20]]*n:
                raise ValueError('unexpected image token grid')
            out = trunk.get_image_features(q.pixel_values, q.image_grid_thw, return_dict=True)
            bank = torch.stack(tuple(out.pooler_output))
            if bank.shape != (n, 100, 4096) or bank.dtype != torch.bfloat16:
                raise ValueError('unexpected merger output')
            stats['encoded_visual_tokens'] += n*100
            values = []
            for h, text in enumerate(prompts):
                # Pixel values are used here only for the native comparison.
                images = photos if not start else [Image.new('RGB', (280, 280))]*n
                a = p(text=[text]*n, images=images, padding=True, return_tensors='pt').to(device)
                ids = a.input_ids
                if ((ids == p.image_token_id).sum(1).tolist() != [100]*n
                        or a.image_grid_thw.tolist() != q.image_grid_thw.tolist()
                        or ids[:, -1].tolist() != [151361]*n or int(a.attention_mask.min()) != 1):
                    raise ValueError('invalid vision placeholders')
                emb = trunk.get_input_embeddings()(ids)
                pos = trunk.get_rope_index(ids, image_grid_thw=a.image_grid_thw, attention_mask=a.attention_mask,
                                            mm_token_type_ids=a.mm_token_type_ids)[0]
                mask = trunk.get_placeholder_mask(ids, emb)[0]
                if int(mask.expand_as(emb).sum()) != bank.numel():
                    raise ValueError('visual layout mismatch')
                y = model(inputs_embeds=emb.masked_scatter(mask, bank), position_ids=pos,
                          attention_mask=a.attention_mask, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                if not torch.isfinite(y).all():
                    raise ValueError('invalid GLM output')
                stats['input_tokens'] += ids.numel()
                stats['ranking_tokens' if rank and h < 5 else 'check_tokens'] += ids.numel()
                if not start:
                    z = model(**a, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                    if not torch.equal(z[:, 32:37], y[:, 32:37]) or not torch.equal(z.argmax(1), y.argmax(1)):
                        raise ValueError('disagreement with native inference')
                    stats['native_check_tokens'] += ids.numel()
                    stats['native_rows'] += n
                values.append(torch.cat([y[:, 32:37], y.argmax(1, keepdim=True).float()], 1))
            rows.extend(torch.stack(values, 1).cpu().tolist())
    return rows, stats


def margins(rows):
    if len(rows) != 2:
        raise ValueError('need both yes/no orders')
    ok = True
    result = []
    for i, row in enumerate(rows):
        if len(row) != 6 or not all(type(v) in (float, int) and math.isfinite(v) for v in row):
            raise ValueError('malformed binary result')
        winner = int(row[-1])
        if row[-1] != winner or winner < 0:
            raise ValueError('bad argmax')
        if 32 <= winner <= 36 and row[winner-32] != max(row[:5]):
            raise ValueError('inconsistent option prediction')
        if winner not in (32, 33):
            ok = False
        v = float(row[i]-row[1-i])
        if not math.isfinite(v):
            raise ValueError('invalid margin')
        result.append(v)
    return tuple(result) if ok else None


@dataclass(frozen=True)
class Checks:
    scores: Scores
    revision: str
    values: tuple

    def __post_init__(self):
        if (not isinstance(self.scores, Scores) or not isinstance(self.revision, str)
                or not re.fullmatch('[a-f0-9]{64}', self.revision)
                or type(self.values) is not tuple or len(self.values) != len(self.scores.crops)):
            raise ValueError('invalid second reader')
        for crop, row in zip(self.scores.crops, self.values):
            if crop is None and row is None:
                continue
            if crop is None or type(row) is not tuple or len(row) != 4:
                raise ValueError('unbound checks')
            for val in row:
                if val is not None and (type(val) is not tuple or len(val) != 2 or not all(
                        type(v) in (int, float) and math.isfinite(v) for v in val)):
                    raise ValueError('invalid check')

    def record(self):
        rows = [[s.frame, s.pts, key, v] for s, key, v in
                zip(self.scores.reel.rows, self.scores.crops, self.values)]
        body = dict(schema=SCHEMA, areas=self.scores.record()['checksum'], code=self.revision,
                    questions=list(questions()), rows=rows)
        return dict(body=body, checksum=signature(body))

    @classmethod
    def load(cls, scores, record):
        try:
            body = record['body']
            values = tuple(None if e[3] is None else tuple(
                None if v is None else tuple(v) for v in e[3]) for e in body['rows'])
            checks = cls(scores, body['code'], values)
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('invalid checks') from exc
        if dumps(record) != dumps(checks.record()):
            raise ValueError('stale or foreign checks')
        return checks


def assemble(reel, meta, predictions, producer, *, batch=12):
    if any(len(v) != 13 for v in predictions):
        raise ValueError('expected five ranking questions and eight visibility checks')
    scores = ri.assemble(reel, meta, [r[:5] for r in predictions], producer, batch=batch)
    bound = signature([digest(__file__), scores.revision, producer, list(questions()), batch])
    rows = iter([tuple(margins(p[j:j+2]) for j in range(5, 13, 2)) for p in predictions])
    return Checks(scores, bound, tuple(next(rows) if k is not None else None for k in scores.crops))


def judge(margin, values, *, policy='mean', cutoff=None):
    if (policy not in POLICIES or type(margin) not in (int, float) or not math.isfinite(margin)
            or margin <= 0):
        raise ValueError('invalid rank or policy')
    if policy == 'margin':
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff < 0:
            raise ValueError('a nonnegative fixed threshold is required')
        return dict(policy=policy, eligible=margin >= cutoff, margin=margin, cutoff=cutoff)
    if cutoff is not None:
        raise ValueError('cutoff applies only to margin')
    if values is None:
        return dict(policy=policy, eligible=False, reason='invalid_binary_output', margin=margin)
    if (not isinstance(values, (tuple, list)) or len(values) != 2 or
            not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
        raise ValueError('expected two margins')
    mean = .5*values[0]+.5*values[1]
    ok = mean > 0 if policy == 'mean' else min(values) > 0
    return dict(policy=policy, eligible=ok, margin=margin, yes_minus_no=list(values), mean=mean)


class CheckedSession(AreaSession):
    """An abstaining top-one endpoint. No automatic retry or anchor drift."""
    def __init__(self, index, checks=(), *, clip=None, policy='mean', cutoff=None):
        super().__init__(index, clip=clip, k=1)
        judge(1., None, policy=policy, cutoff=cutoff)
        self.policy, self.cutoff = policy, cutoff
        self.checks = {}
        if policy != 'margin':
            for check in checks:
                if not isinstance(check, Checks):
                    raise ValueError('invalid checks')
                name = check.scores.reel.clip
                if name in self.checks or index.scores.get(name) != check.scores:
                    raise ValueError('duplicate or incompatible checks')
                self.checks[name] = check
            if set(self.checks) != set(index.scores) or len({o.revision for o in self.checks.values()}) != 1:
                raise ValueError('missing or mixed checks')
        self.reader = signature([SCHEMA, index.key, self.policy, self.cutoff,
                                 sorted(v.record()['checksum'] for v in self.checks.values())])

    @classmethod
    def open(cls, library, sidecars, *, checks=None, **options):
        idx = AreaIndex.open(library, sidecars)
        items = []
        if options.get('policy') != 'margin':
            for name, scores in idx.scores.items():
                path = Path(checks or sidecars)/(name+'.checks.json')
                items.append(Checks.load(scores, json.loads(path.read_bytes())))
        return cls(idx, items, **options)

    def ask(self, query):
        previous = copy(self.session)
        reply = super().ask(query)
        reply['reader'] = self.reader
        if not reply.get('requested_area') or not reply.get('matches'):
            return reply
        code = reply['requested_area']
        current = self.current
        if len(reply['matches']) != 1 or current is None:
            decision = dict(policy=self.policy, eligible=False, reason='tie')
        else:
            clip, at = current.clip.clip, current.at
            col = tuple(AREAS).index(code)
            v = None if self.policy == 'margin' else self.checks[clip].values[at][col]
            decision = judge(self.index.scores[clip].scores[at][col], v,
                             policy=self.policy, cutoff=self.cutoff)
        reply['check'] = decision
        if decision['eligible']:
            return reply
        if reply['kind'] in ('inside', 'previous'):
            self.session = previous
        else:
            self.session.current = None
        self.session.options = ()
        reply.update(withheld=reply.pop('matches'), matches=[], status='review_required',
                     focused=self.current.window.key if self.current else None)
        return reply


def describe(reply):
    if reply.get('status') == 'review_required':
        msg = '候选并列' if reply['check'].get('reason') == 'tie' else '候选未通过核查'
        focus = '，仍以刚才的片段为准' if reply.get('focused') else ''
        return msg+'，暂不推荐'+focus+'。'
    return render(reply)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest='task', required=True)
    b = cmd.add_parser('index')
    for arg in ('model', 'reel', 'views', 'output'):
        b.add_argument('--'+arg, type=Path, required=True)
    a = cmd.add_parser('query')
    a.add_argument('library')
    a.add_argument('sidecars')
    a.add_argument('questions', nargs='+')
    a.add_argument('--policy', choices=POLICIES, default='mean')
    a.add_argument('--cutoff', type=float)
    a.add_argument('--clip')
    a.add_argument('--json', action='store_true')
    a.add_argument('--export')
    a.add_argument('--media')
    args = p.parse_args()
    if args.task == 'index':
        from bank_query import local_reader
        reel = Reel.load(json.loads(args.reel.read_bytes()))
        meta, pictures = ri.read_views(args.views, reel)
        reader = local_reader(args.model)
        args.output.mkdir(parents=True, exist_ok=False)
        votes, cost = read(reader.model, reader.processor, pictures, rank=True)
        checks = assemble(reel, meta, votes, reader.producer)
        log = dict(sidecar=checks.record()['checksum'], inputs=digest(args.views), costs=cost,
                   producer=reader.producer, votes=votes)
        for suffix, obj in [('areas', checks.scores.record()), ('checks', checks.record()), ('audit', log)]:
            _write(args.output/(reel.clip+'.'+suffix+'.json'), lambda stream: stream.write(dumps(obj).encode()))
        print(dumps(cost))
        return
    if bool(args.media) != bool(args.export):
        p.error('supply --media and --export together')
    s = CheckedSession.open(args.library, args.sidecars, clip=args.clip, policy=args.policy, cutoff=args.cutoff)
    if args.export:
        from motion_replay import export_clip
        folder = Path(args.export)
        folder.mkdir(parents=True, exist_ok=False)
    seen = {}
    for q in args.questions:
        r = s.respond(q)
        if args.export and s.current and (r['kind'] in ('selected','duration') or r.get('status') == 'selected'):
            row = s.current
            tag = s.index.area(row) or row.target
            name = f'{row.clip.clip}_{tag}_{row.clip.rows[row.at].frame}.mp4'
            if name not in seen:
                report = export_clip(row, args.media, folder/name)['review']
                seen[name] = dict(file=name, at=report['review']['action']['seconds'], sha256=report['sha256'])
            r['replay'] = seen[name]
        if args.json:
            print(dumps(r))
        else:
            print(describe(r))
            if 'replay' in r:
                print('  回放', r['replay']['file'], r['replay']['at'])


if __name__ == '__main__':
    main()
