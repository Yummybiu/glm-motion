"""Ask several literal Chinese questions over the SAME six private observations.

Use a short affirmative clause, e.g. "一只手的手指碰到了另一只手腕的手表或腕带".
The result is a candidate instant for review, never a statement about the entire clip.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import unicodedata

from episode_video import digest
from request_journal import Journal, dumps, signature
from six_views import SITES, SIZE, Sheet, extract


INTRO = '每张图左侧是同一时刻的全景，右侧是两处手腕放大，放大可能偏离。'
EXAMPLES = ('有手正在拿着或扶着一部手机', '一只手的手指碰到了另一只手腕的手表或腕带',
            '两只空手在掌面或手指处相接')


def question(clause):
    """One literal relation. Do not let a caller supply structural template tokens."""
    if not isinstance(clause, str):
        raise ValueError('expected a short descriptive phrase')
    value = unicodedata.normalize('NFKC', clause).strip()
    if not 1 <= len(value) <= 80 or any(unicodedata.category(c).startswith('C') for c in value):
        raise ValueError('use at most 80 characters on one line')
    if any(k in value for k in ('<', '>', '|', '=', '？', '?', '\n', ';', '。')):
        raise ValueError('give a literal clause, not a prompt or multiple sentences')
    return INTRO + '能否确认图中' + value + '？'


def result(revision, sheet, clause, pairs):
    """Keep both signed margins and actual unconstrained top IDs. Do not call them probabilities."""
    prompt = question(clause)
    if len(pairs) != 2 or any(len(block) != SITES for block in pairs):
        raise ValueError('need two complete orders')
    scores = []
    for row0, row1 in zip(*pairs):
        values = []
        for j, row in enumerate((row0, row1)):
            if (len(row) != 3 or type(row[2]) is not int or row[2] < 0 or
                    any(type(x) not in (int, float) or not math.isfinite(x) for x in row[:2])):
                raise ValueError('invalid first-token logits')
            margin = row[j] - row[1-j]
            if not math.isfinite(margin):
                raise ValueError('invalid margin')
            values.append(margin)
        scores.append(min(values))
    return dict(engine=revision, prompt=signature(prompt), sheet=sheet.key, person=sheet.info['person'],
                source=sheet.info['source'], orders=pairs, scores=scores,
                other_ids=sum(r[2] not in (32, 33) for block in pairs for r in block))


def locate(sheet, clause, data, background=(), *, policy='agreement'):
    """Only distinct other-person sources scored for this exact question and reader may enter."""
    if policy not in ('agreement', 'relative'):
        raise ValueError('unknown policy')
    rev = data['engine']
    if data != result(rev, sheet, clause, data['orders']):
        raise ValueError('result is not bound to these inputs')
    # Independently validate the background receipts, even when bypassing the rank gate.
    pool, seen = [], {data['source']}
    for other, values in background:
        if values != result(rev, other, clause, values['orders']):
            raise ValueError('mixed questions, readers or images')
        if other.info['person'] == data['person'] or values['source'] in seen:
            raise ValueError('remove same-person and duplicate-source examples')
        seen.add(values['source'])
        pool.append(max(values['scores']))
    if policy == 'relative' and len(pool) < 4:
        raise ValueError('need at least four distinct external source samples')
    scores = data['scores']
    peak = max(scores)
    best = [i for i, v in enumerate(scores) if v == peak]
    threshold = (1 + sum(p >= peak for p in pool), 1 + len(pool))
    if len(best) != 1:
        reason = 'tie'
    elif policy == 'relative':
        reason = 'review' if threshold[0] * 5 <= threshold[1] else 'not_distinct'
    else:
        reason = 'review' if peak > 0 else 'weak_or_disagree'
    return dict(question=clause, decision=reason, policy=policy,
                selected_site=best[0] if reason == 'review' else None,
                relative=list(threshold) if pool else None, other_ids=data['other_ids'],
                sheet=sheet.key, engine=rev, source=data['source'],
                proposal=sheet.position(best[0]) if reason == 'review' else None,
                evidence=[dict(site=i, frame=sheet.position(i)['frame'],
                               margins=[data['orders'][j][i][j] - data['orders'][j][i][1-j] for j in range(2)],
                               best_tokens=[data['orders'][j][i][2] for j in range(2)],
                               score=v) for i, v in enumerate(scores)])


def _receipt(logits):
    import torch
    if logits.shape[0] != SITES or logits.ndim != 2 or not torch.isfinite(logits).all():
        raise ValueError('invalid vocabulary logits')
    ab = logits[:, 32:34].float().cpu().tolist()
    return [[a, b, t] for (a, b), t in zip(ab, logits.argmax(1).cpu().tolist())]


class Reader:
    """Fixed six-row BF16 batch. Reuse the merger output, recompute the whole language side."""
    def __init__(self, bank, verify=False):
        self.bank = bank
        self.verify = verify
        self.engine = signature([bank.producer, digest(__file__), SITES, SIZE, 'fixed BF16'])
        self.opened = self.checked = self.decoded = self.processed = 0
        self.current = self.tokens = None

    def encode(self, sheet):
        if self.current == sheet.key:
            return self.tokens
        b = self.bank
        p, torch = b.processor, b.torch
        with torch.inference_mode():
            enc = p.image_processor(images=sheet.pictures(), return_tensors='pt').to(b.device)
            if enc.image_grid_thw.tolist() != [[1, 16, 24]] * SITES:
                raise ValueError('image processor changed the resolution')
            blocks = b.model.model.get_image_features(enc.pixel_values, enc.image_grid_thw,
                                                       return_dict=True).pooler_output
            joined = torch.stack(tuple(blocks))
            if tuple(joined.shape) != (SITES, 96, 4096) or joined.dtype != torch.bfloat16:
                raise ValueError('unexpected merger layout')
        self.current, self.tokens = sheet.key, joined
        self.opened += SITES
        return joined

    def read(self, sheet, clause):
        from PIL import Image
        from glm_visual_bank import prompt_text
        text = question(clause)
        b = self.bank
        p, torch, glm = b.processor, b.torch, b.model.model
        replies = []
        tokens = self.encode(sheet)
        with torch.inference_mode():
            for flip in (False, True):
                prompt = prompt_text(p, text, flip)
                inputs = dict(text=[prompt]*SITES, padding=True, return_tensors='pt')
                x = p(**inputs, images=[Image.new('RGB', SIZE)]*SITES).to(b.device)
                ids, attn = x.input_ids, x.attention_mask
                if (x.image_grid_thw.tolist() != [[1, 16, 24]] * SITES or
                        ids[:, -1].tolist() != [151361]*SITES or int(attn.min()) != 1 or
                        (ids == p.image_token_id).sum(1).tolist() != [96]*SITES):
                    raise ValueError('prompt layout changed')
                pos = glm.get_rope_index(ids, image_grid_thw=x.image_grid_thw, attention_mask=attn,
                                         mm_token_type_ids=x.mm_token_type_ids)[0]
                embeds = glm.get_input_embeddings()(ids)
                mask, _ = glm.get_placeholder_mask(ids, embeds)
                if mask.expand_as(embeds).sum().item() != tokens.numel() or embeds.dtype != tokens.dtype:
                    raise ValueError('modality mismatch')
                logits = b.model(inputs_embeds=embeds.masked_scatter(mask, tokens), position_ids=pos,
                                 attention_mask=attn, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                replies.append(_receipt(logits))
                self.decoded += SITES
                self.processed += ids.numel()
                if self.verify:
                    live = p(**inputs, images=sheet.pictures()).to(b.device)
                    direct = b.model(**live, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                    if not torch.equal(live.input_ids, ids) or _receipt(direct) != replies[-1]:
                        raise ValueError('native forward differs in A/B scores or top token')
                    self.checked += SITES
        return result(self.engine, sheet, clause, replies)

def query(reader, sheets, clauses, *, policy='agreement', journal=None):
    """Compute one sheet at a time. Old receipts must bind to the exact engine and images."""
    sheets = list(sheets)
    clauses = list(clauses)
    if not sheets or not clauses or policy not in ('agreement', 'relative'):
        raise ValueError('missing sheets, clauses or valid policy')
    prompts = list(map(question, clauses))
    if len(set(prompts)) != len(prompts):
        raise ValueError('duplicate clauses')
    if len({s.info['source'] for s in sheets}) != len(sheets):
        raise ValueError('repeated recording')
    if any(s.info['person'] == sheets[0].info['person'] for s in sheets[1:]):
        raise ValueError('do not use this person in the background')
    if policy == 'relative' and len(sheets) < 5:
        raise ValueError('four or more distinct other-person recordings required')
    data = [[] for _ in prompts]
    hits = 0
    for sheet in sheets:
        for i, clause in enumerate(clauses):
            if journal is not None:
                spec = dict(sheet=sheet.key, prompt=prompts[i], engine=reader.engine,
                            verify=reader.verify)
                rec, replayed, _ = journal.run('instant', signature(spec), spec,
                                                lambda: reader.read(sheet, clause), lease=300)
                hits += int(replayed)
            else:
                rec = reader.read(sheet, clause)
            if rec['engine'] != reader.engine:
                raise ValueError('model revision changed')
            data[i].append(rec)
    return dict(reuse=hits, asked=len(clauses), clips=len(sheets),
                answers=[locate(sheets[0], clause, values[0], zip(sheets[1:], values[1:]), policy=policy)
                         for clause, values in zip(clauses, data)])


def demo():
    """Numbers invented for a policy check only. No model, video or weights."""
    class Example:
        key = 'demo'
        info = dict(source='synthetic', person='synthetic')

        @staticmethod
        def position(i):
            return dict(site=i, frame=30*i, seconds=i)

    clip = Example()
    replies = []
    for clause, peak in zip(EXAMPLES, (1, 4, None)):
        a = [[float(3 if i == peak else -1-i/10), 0., 32 if i == peak else 33] for i in range(6)]
        b = [[0., x+.5, 33 if v == 32 else 32] for x, _, v in a]
        replies.append(locate(clip, clause, result('synthetic', clip, clause, [a, b])))
    return dict(synthetic=True, examples=[(v['question'], v['decision'], v['proposal']) for v in replies])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('demo')
    p = sub.add_parser('prepare')
    p.add_argument('video')
    p.add_argument('sheet')
    p.add_argument('--weights', required=True)
    p.add_argument('--person', required=True)
    p.add_argument('--click', type=float, nargs=2, default=(.5, .5))
    p = sub.add_parser('ask')
    p.add_argument('sheet')
    p.add_argument('--model', required=True)
    p.add_argument('-q', action='append', required=True)
    p.add_argument('--background', action='append', default=[])
    p.add_argument('--journal')
    p.add_argument('--verify', action='store_true')
    p.add_argument('--policy', default='agreement', choices=['agreement', 'relative'])
    p = sub.add_parser('info')
    p.add_argument('sheet')
    p = sub.add_parser('show')
    p.add_argument('sheet')
    p.add_argument('--site', type=int, required=True, choices=range(SITES))
    p.add_argument('--png', required=True)
    a = parser.parse_args(argv)
    if a.action == 'demo':
        doc = demo()
    elif a.action == 'prepare':
        doc = dict(sheet=extract(a.video, a.sheet, a.person, a.weights, a.click))
    elif a.action == 'ask':
        from bank_query import local_reader
        items = [Sheet(path) for path in (a.sheet, *a.background)]
        for clause in a.q:
            question(clause)
        log = Journal(a.journal) if a.journal else None
        engine = Reader(local_reader(a.model), verify=a.verify)
        doc = query(engine, items, a.q, policy=a.policy, journal=log)
        doc.update(encoded=engine.opened, language_rows=engine.decoded,
                   native_check_rows=engine.checked, input_tokens=engine.processed)
    else:
        item = Sheet(a.sheet)
        if a.action == 'info':
            doc = dict(version=item.key, sampled=item.info['sampled'], eligible=item.info['eligible'],
                       rows=[item.position(i) for i in range(SITES)])
        else:
            image = item.pictures()[a.site]
            with Path(a.png).open('xb') as handle:
                image.save(handle, format='PNG')
            doc = item.position(a.site)
    print(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
