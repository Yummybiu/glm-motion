"""Search several short, private single-person videos by a Chinese visual relation.

A review result is one of six real pictures per recording. Candidate coverage is
limited. No temporal or causal claim follows from a frame matching a phrase.
"""
import argparse
from collections import Counter, OrderedDict
import json
import sys

import ask_instant as original
from episode_video import digest
from instant_store import ROW_BYTES, SHAPE, Store, _check_reply
import instant_store
from request_journal import signature
from review_queue import Task, review
from six_views import SITES, SIZE, Sheet
from verified_rerank import Rule


MODES = ('bounded', 'all', 'yeslast', 'yesfirst')
VERSION = 'same-site-support-v1'


def _integer(x, positive=False):
    if type(x) is not int or x < int(positive):
        raise ValueError('expected an integer count')
    return x


def _unique(phrases):
    xs = list(phrases)
    q = list(map(original.question, xs))
    if not q or len(set(q)) != len(xs):
        raise ValueError('expected distinct nonempty questions')
    return xs


def receipt(revision, text, flip, key, site):
    if type(flip) is not bool or not 0 <= _integer(site) < SITES:
        raise ValueError('invalid prompt mapping or site')
    return signature([VERSION, revision, original.question(text), flip, key, site])


def _margin(row, flip):
    return row[int(flip)] - row[1-int(flip)]


class Missing(Exception):
    """A read-only lookup was asked for new data."""


class Runner:
    """A frozen BF16 GLM, six rows per call. The merged features are persisted byte-for-byte."""

    def __init__(self, bank, verify=None):
        self.bridge = original.Reader(bank)
        self.revision = signature([VERSION, self.bridge.engine, digest(__file__), digest(instant_store.__file__)])
        self.bank = bank
        self.templates = OrderedDict()
        self.examples = {} if verify is None else {x.key: x for x in verify}
        self.verified = self.inputs = self.executions = 0

    def extract(self, sheet):
        import torch
        with torch.inference_mode():
            x = self.bridge.encode(sheet)
            if not torch.isfinite(x).all():
                raise ValueError('non-finite feature')
            return x.detach().contiguous().view(torch.int16).cpu().numpy().astype('<i2', copy=False).tobytes()

    def layout(self, clause, flip):
        from PIL import Image
        from glm_visual_bank import prompt_text
        k = (original.question(clause), flip)
        if k not in self.templates:
            bank = self.bank
            p, m = bank.processor, bank.model.model
            text = prompt_text(p, k[0], flip)
            x = p(text=[text]*SITES, images=[Image.new('RGB', SIZE)]*SITES,
                  padding=True, return_tensors='pt').to(bank.device)
            ids, attn = x.input_ids, x.attention_mask
            if (x.image_grid_thw.tolist() != [[1, 16, 24]] * SITES or
                    ids[:, -1].tolist() != [151361]*SITES or int(attn.min()) != 1 or
                    (ids == p.image_token_id).sum(1).tolist() != [96]*SITES):
                raise ValueError('prompt or image layout changed')
            pos = m.get_rope_index(ids, image_grid_thw=x.image_grid_thw,
                                   mm_token_type_ids=x.mm_token_type_ids, attention_mask=attn)[0]
            raw = m.get_input_embeddings()(ids)
            mask, _ = m.get_placeholder_mask(ids, raw)
            if (raw.dtype != bank.torch.bfloat16 or
                    mask.expand_as(raw).sum().item() != SITES*96*4096):
                raise ValueError('embedding mismatch')
            self.templates[k] = text, ids, pos, raw, mask, attn
            if len(self.templates) > 8:
                self.templates.popitem(last=False)
        self.templates.move_to_end(k)
        return self.templates[k]

    def read(self, clause, flip, rows):
        """rows contains one immutable (clip, site, BF16 byte slice) per live job."""
        import numpy as np
        b, torch = self.bank, self.bank.torch
        if (not 1 <= len(rows) <= SITES or b.model.training or
                any(len(r[2]) != ROW_BYTES for r in rows)):
            raise ValueError('bad forward request')
        batch = list(rows) + [rows[-1]]*(SITES-len(rows))
        raw = np.frombuffer(b''.join(r[2] for r in batch), '<u2').astype(np.uint16, copy=True)
        with torch.inference_mode():
            text, ids, pos, emb, mask, attn = self.layout(clause, flip)
            x = torch.from_numpy(raw).view(torch.bfloat16).reshape(SHAPE).to(b.device)
            if not torch.isfinite(x).all():
                raise ValueError('non-finite visual state')
            logits = b.model(inputs_embeds=emb.masked_scatter(mask, x), position_ids=pos,
                             attention_mask=attn, use_cache=False, logits_to_keep=2).logits[:, -1].float()
            result = original._receipt(logits)
            self.inputs += ids.numel()
            self.executions += 1
            if self.examples:
                pics = [self.examples[c].pictures()[j] for c, j, _ in batch]
                native = b.processor(text=[text]*SITES, images=pics, padding=True,
                                     return_tensors='pt').to(b.device)
                direct = b.model(**native, use_cache=False, logits_to_keep=2).logits[:, -1].float()
                if not torch.equal(ids, native.input_ids) or result != original._receipt(direct):
                    raise ValueError('native verification failed')
                self.verified += len(batch)
        return result[:len(rows)]


def build(storage, sheets, runner):
    if storage.readonly or storage.revision != runner.revision:
        raise ValueError('need a matching, writable observation store')
    found = {x.source: k for k, x in storage.clips().items()}
    status = {}
    for item in sheets:
        if not isinstance(item, Sheet) or item.key in status:
            raise ValueError('expected distinct observation sheets')
        if item.key != instant_store.validate(item.info, item.rgb):
            raise ValueError('changed input')
        s = item.info['source']
        if s in found:
            if found[s] != item.key:
                raise ValueError('changed sheet for an existing recording')
            storage.block(item.key)
            status[item.key] = 'verified_existing'
        else:
            status[item.key] = 'created' if storage.register(item, runner.extract(item)) else 'verified_existing'
            found[s] = item.key
    if not status:
        raise ValueError('add one or more clips')
    return status


class Session:
    """One pinned model and a private index. Budget counts actual six-row forwards, including padding."""
    def __init__(self, db, reader=None, limit=None, *, fresh=False):
        if reader is not None and (db.readonly or reader.revision != db.revision):
            raise ValueError('incompatible observation store')
        if (type(fresh) is not bool or (fresh and reader is None)):
            raise ValueError('fresh reads require a model')
        self.db, self.reader, self.fresh = db, reader, fresh
        self.limit = None if limit is None else _integer(limit)
        self.clips = db.clips()
        if not self.clips:
            raise ValueError('empty observation store')
        self.old_loads = db.loads
        self.count = Counter(first=0, second=0, reused=0, padded=0, actual=0, batches=0)
        self.seen = {}
        self.blocks = OrderedDict()

    def _slice(self, key, i):
        if key not in self.blocks:
            self.blocks[key] = self.db.block(key)
            if len(self.blocks) > 8:
                self.blocks.popitem(last=False)
        self.blocks.move_to_end(key)
        return self.blocks[key][i*ROW_BYTES:(i+1)*ROW_BYTES]

    def ask(self, clause, flip, jobs, stage):
        jobs = list(jobs)
        refs = [receipt(self.db.revision, clause, flip, c, i) for c, i in jobs]
        if len(set(refs)) != len(jobs) or any(c not in self.clips for c, _ in jobs):
            raise ValueError('changed site or recording')
        waiting = []
        self.count[stage] += len(jobs)
        for item, uid in zip(jobs, refs):
            previous = self.seen.get(uid)
            if previous is None and not self.fresh:
                previous = self.db.fetch(uid)
            if previous is None:
                waiting.append((item, uid))
            else:
                self.seen[uid] = previous
                self.count['reused'] += 1
        if waiting and self.reader is None:
            raise Missing('not all requested observations have been scored')
        cost = SITES*((len(waiting)+SITES-1)//SITES)
        if self.limit is not None and cost + self.count['padded'] > self.limit:
            raise Missing('insufficient language rows for the next wave')
        for a in range(0, len(waiting), SITES):
            part = waiting[a:a+SITES]
            data = [(c,i,self._slice(c,i)) for (c,i),_ in part]
            reply = self.reader.read(clause, flip, data)
            if len(reply) != len(data):
                raise ValueError('incomplete batch')
            pairs = [(uid,_check_reply(x)) for (_,uid),x in zip(part,reply)]
            self.db.put(pairs)
            self.seen.update(pairs)
            self.count.update(actual=len(data), padded=SITES, batches=1)
        return {item:self.seen[uid] for item,uid in zip(jobs,refs)}

    def charged(self):
        return {**self.count, 'visual_blocks':self.db.loads-self.old_loads, 'limit':self.limit}

def threshold_rank(rows, top):
    """Include every tied candidate at the boundary. Never sort an unsupported result to the top."""
    _integer(top, True)
    available = [r for r in rows if r['decision'] == 'selected']
    available.sort(key=lambda r: (-r['score'], r['sheet']))
    keep = available[:top]
    if len(available)>top:
        keep += [r for r in available[top:] if r['score']==keep[-1]['score']]
    return [r['sheet'] for r in keep]


def run(session, clause, mode, top):
    if mode not in MODES:
        raise ValueError('unknown strategy')
    first_flip = mode != 'yesfirst'
    jobs = [(k,i) for k in session.clips for i in range(SITES)]
    a = session.ask(clause, first_flip, jobs, 'first')
    b = {}
    main = {k:{i:_margin(a[k,i],first_flip) for i in range(SITES)} for k in session.clips}
    def follow(_, batch):
        more = session.ask(clause, False, batch, 'second')
        b.update(more)
        return {key:_margin(row,False) for key,row in more.items()}

    if mode == 'bounded':
        tasks = {k:Task('yes-first', v, Rule(0, 'support')) for k,v in main.items()}
        # One full wave per question. Live rows can share batches regardless of recording.
        out = review(tasks, follow, size=max(SITES,len(tasks)))
        winners = out.decisions
        if not all(d.exact for d in winners.values()):
            raise ValueError('incomplete candidates')
    else:
        if mode == 'all':
            follow(None, jobs)
        winners = {}
    rows = []
    for key, clip in session.clips.items():
        evidence, values = [], []
        for i in range(SITES):
            u = main[key][i]
            v = _margin(b[key,i],False) if (key,i) in b else None
            first = b.get((key,i)) if first_flip else a[key,i]
            last = a[key,i] if first_flip else None
            if v is not None or mode in ('yesfirst','yeslast'):
                values.append((min(u,v) if v is not None else u,i))
            evidence.append(dict(site=i,frame=clip.info['rows'][i]['frame'],
                                 yesfirst=first,yeslast=last))
        upper = None
        if mode == 'bounded':
            proof = winners[key]
            status,site,score,upper = proof.status,proof.site,proof.score,proof.max_unread
            # Validate with direct arithmetic, including the no-positive case.
            if upper is not None and (upper > 0 if score is None else upper >= score):
                raise ValueError('invalid stopping bound')
        values.sort(reverse=True)
        best = values[0][0] if values and values[0][0] > 0 else None
        chosen = values[0][1] if best is not None else None
        if chosen is not None and len(values)>1 and values[1][0]==best:
            expected, chosen = 'tie', None
        else:
            expected = 'selected' if chosen is not None else 'below'
        if mode == 'bounded':
            if (expected,chosen,best) != (status,site,score):
                raise ValueError('stopping decision is inconsistent with available evidence')
        else:
            status,site,score = expected,chosen,best
        rows.append(dict(sheet=key, source=clip.source, decision=status, score=score,
                         proposal=clip.position(site) if site is not None else None,
                         site=site, unread_bound=upper, checked=len(values), evidence=evidence))
    keep = threshold_rank(rows, top)
    return dict(query=clause, mode=mode, top=top, ranked=keep, boundary_tie=len(keep)>top,
                records=rows)


def search(db, clauses, *, mode='bounded', top=3, runner=None, limit=None, fresh=False):
    """Certified for this scoring rule only. Never expose a partial corpus as completed results."""
    clauses = _unique(clauses)
    _integer(top, True)
    if mode not in MODES:
        raise ValueError('unknown search mode')
    ctx = Session(db, runner, limit, fresh=fresh)
    base = dict(revision=db.revision, files=list(ctx.clips), questions=len(clauses))
    replies = []
    try:
        for text in clauses:
            replies.append(run(ctx,text,mode,top))
    except Missing as why:
        return dict(**base, status='incomplete', reason=str(why), cost=ctx.charged(), answers=[])
    return dict(**base, status='complete', cost=ctx.charged(), answers=replies)


def price(db, clauses, mode='bounded'):
    """Give a conservative interval without scoring unseen rows."""
    clauses = _unique(clauses)
    clips = db.clips()
    if not clips or mode not in MODES:
        raise ValueError('empty collection or invalid strategy')
    first = further = 0
    for clause in clauses:
        for flip in (False, True):
            if mode in ('yesfirst','yeslast') and flip != (mode=='yeslast'):
                continue
            n = sum(db.fetch(receipt(db.revision,clause,flip,k,i)) is None
                    for k in clips for i in range(SITES))
            if mode=='bounded' and not flip:
                # Worst case: each new comparison needs its own six-row batch.
                further += n*SITES
            else:
                first += ((n+SITES-1)//SITES)*SITES
    return dict(files=len(clips), mandatory_padded=first, second_padded_upper=further,
                visual_encoder_inputs=0, revision=db.revision)


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    cmds = args.add_subparsers(dest='verb',required=True)
    p = cmds.add_parser('build')
    p.add_argument('db')
    p.add_argument('sheets',nargs='+')
    p.add_argument('--model',required=True)
    for name in ('find','price'):
        p = cmds.add_parser(name)
        p.add_argument('db')
        p.add_argument('-q',required=True,action='append')
        p.add_argument('--mode',choices=MODES,default='bounded')
        if name=='find':
            p.add_argument('--model')
            p.add_argument('--rows',type=int)
            p.add_argument('--top',type=int,default=3)
    a = args.parse_args(argv)
    def open_model():
        from bank_query import local_reader
        return Runner(local_reader(a.model))
    if a.verb=='build':
        runner=open_model()
        with Store(a.db,runner.revision) as db:
            changes=build(db,map(Sheet,a.sheets),runner)
            data=dict(files=changes,revision=runner.revision,encoded=runner.bridge.opened)
    else:
        with Store(a.db,readonly=True) as db:
            if a.verb=='price':
                data=price(db,a.q,a.mode)
            else:
                if a.rows is not None:
                    _integer(a.rows)
                data=search(db,a.q,mode=a.mode,top=a.top,limit=a.rows)
                if data['status']=='incomplete' and a.model:
                    if a.rows is None:
                        args.error('declare --rows when calling the model')
                    if a.rows < price(db,a.q,a.mode)['mandatory_padded'] or a.rows<SITES:
                        data['reason']='insufficient budget, no model loaded'
                    else:
                        revision=db.revision
                        runner=open_model()
                        with Store(a.db,revision) as writable:
                            data=search(writable,a.q,mode=a.mode,top=a.top,runner=runner,limit=a.rows)
                        data.update(processed_tokens=runner.inputs, executions=runner.executions)
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    return 3 if data.get('status')=='incomplete' else 0


if __name__=='__main__':
    sys.exit(main())
