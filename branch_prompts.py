"""Batched yes/no questions about a frozen observation. No answers enter other prompts.

The 'tree' backend shares common input tokens and uses an explicit 4D visibility
mask. 'dense' uses length-sorted, left-padded batches. 'serial' is the original
six-site shape. This module does not write into another backend's response cache.
"""
import argparse
from dataclasses import dataclass
import json

from ask_instant import question, _receipt, result, locate
import causal_branches as cb
from episode_video import digest
from glm_visual_bank import prompt_text
from instant_search import Runner
from instant_store import Store, BYTES, SHAPE
from request_journal import signature
from six_views import SITES, SIZE

METHODS = ('serial', 'dense', 'tree')
MAX_QUESTIONS = 8
MAX_TOKENS = 2048


def requests(clauses, orders=(False, True)):
    if isinstance(clauses, (str, bytes)):
        raise ValueError('supply a list of clauses')
    xs = tuple(clauses)
    qs = [question(c) for c in xs]
    if not 1 <= len(qs) <= MAX_QUESTIONS or len(qs) != len(set(qs)):
        raise ValueError('expected 1 to 8 distinct questions')
    if (not isinstance(orders, tuple) or not orders or any(type(o) is not bool for o in orders)
            or len(set(orders)) != len(orders)):
        raise ValueError('invalid polarity list')
    return tuple(((j, order), q) for j, q in enumerate(qs) for order in orders)


@dataclass(frozen=True)
class Text:
    key: tuple
    ids: tuple
    axes: tuple
    visual: tuple


@dataclass(frozen=True)
class Group:
    keys: tuple
    rows: tuple
    axes: tuple
    visible: tuple
    picks: tuple
    indices: tuple
    allowed: int

    @property
    def cost(self):
        n = len(self.rows[0])
        copies = len(self.rows)
        return dict(inputs=copies*n, projected=copies*len(self.picks),
                    dense=copies*n*n, allowed=self.allowed, cases=len(self.keys))


def plan(items, mode, width=4):
    """Each row is evaluated on the same six images. Axes come from the native processor."""
    items = tuple(items)
    if (mode not in METHODS or type(width) is not int or not 1 <= width <= 4 or
            not 1 <= len(items) <= 2*MAX_QUESTIONS or len({a.key for a in items}) != len(items)):
        raise ValueError('invalid workload')
    for u in items:
        if (not u.visual or len(u.ids) > MAX_TOKENS or not u.axes or
                len(u.axes) != len(items[0].axes) or any(len(r) != len(u.ids) for r in u.axes)
                or any(type(x) is not int or x < 0 for x in u.ids)
                or any(type(x) is not int or x < 0 for r in u.axes for x in r)
                or any(type(x) is not int or x < 0 or x >= len(u.ids) for x in u.visual)
                or tuple(sorted(set(u.visual))) != u.visual or u.visual != items[0].visual):
            raise ValueError('inconsistent processor geometry')
        if u.ids[:1+u.visual[-1]] != items[0].ids[:1+u.visual[-1]]:
            raise ValueError('must use exactly one shared visual prefix')
    if mode == 'tree':
        # An artificial label only determines where to take the next-token logits.
        d = cb.compile_paths(((u.key, u.ids+(0,), 1, u.axes) for u in items), limit=MAX_TOKENS)
        out = cb.targets(d)
        return [Group(tuple(out), (d.ids,), (d.axes,), tuple(map(tuple, d.visible())),
                      d.query_rows(), tuple(a[0][0] for a in out.values()), d.bill()['allowed'])]
    if mode == 'serial':
        width = 1
    else:
        items = sorted(items, key=lambda u: -len(u.ids))
    plans = []
    for a in range(0, len(items), width):
        group = items[a:a+width]
        n = max(len(u.ids) for u in group)
        pad = lambda u: (0,)*(n-len(u))
        plans.append(Group(tuple(u.key for u in group), tuple(pad(u.ids)+u.ids for u in group),
                           tuple(tuple(pad(axis)+axis for axis in u.axes) for u in group),
                           tuple(pad(u.ids)+(1,)*len(u.ids) for u in group),
                           (n-1,), tuple(range(len(group))),
                           sum(len(u.ids)*(len(u.ids)+1)//2 for u in group)))
    return plans


def inspect_case(bank, key, q):
    """Build positions on the native path. Answers are not teacher-forced into the questions."""
    from PIL import Image
    p, model = bank.processor, bank.model.model
    prompt = prompt_text(p, q, key[1])
    batch = p(text=[prompt], images=[Image.new('RGB', SIZE)], return_tensors='pt').to(bank.device)
    ids = tuple(batch.input_ids[0].tolist())
    locations = tuple(i for i, x in enumerate(ids) if x == p.image_token_id)
    if (batch.image_grid_thw.tolist() != [[1,16,24]] or len(locations) != 96 or
            ids[-1] != 151361 or batch.attention_mask.min().item() != 1 or
            not 2 <= len(ids) <= MAX_TOKENS):
        raise ValueError('unexpected image or prompt layout')
    coords = model.get_rope_index(batch.input_ids, image_grid_thw=batch.image_grid_thw,
                                  mm_token_type_ids=batch.mm_token_type_ids,
                                  attention_mask=batch.attention_mask)[0]
    return Text(key, ids, tuple(tuple(a) for a in coords[:,0].tolist()), locations)


def _prepare(bank, g, tree):
    torch, model, dev = bank.torch, bank.model.model, bank.device
    ids = torch.tensor(g.rows, device=dev).repeat_interleave(SITES, dim=0)
    pos = torch.tensor(g.axes, device=dev).transpose(0, 1).repeat_interleave(SITES, dim=1).contiguous()
    emb = model.get_input_embeddings()(ids)
    if (emb.dtype != torch.bfloat16 or emb.shape[-1] != SHAPE[-1] or
            (ids == bank.processor.image_token_id).sum(1).tolist() != [SHAPE[1]]*ids.size(0)):
        raise ValueError('incompatible visual layout')
    slots = (ids == bank.processor.image_token_id)[..., None].expand_as(emb)
    if tree:
        allowed = torch.tensor(g.visible, device=dev, dtype=torch.bool)[None,None]
        attn = torch.zeros(allowed.shape, device=dev, dtype=emb.dtype)
        attn.masked_fill_(~allowed, torch.finfo(emb.dtype).min)
    else:
        attn = torch.tensor(g.visible, device=dev).repeat_interleave(SITES, dim=0)
    # Serial overrides this below to match ask_instant. Dense and tree project only needed rows.
    picks = torch.tensor(g.picks, device=dev) if tree else 1
    return pos, emb, slots, attn, picks


def join(orders, raw, n):
    if set(raw) != {(i,o) for i in range(n) for o in orders}:
        raise ValueError('incomplete or duplicated branch')
    return [[raw[i,o] for o in orders] for i in range(n)]

class Batch:
    """Reusable, question-dependent layout. One new forward per group per video."""
    def __init__(self, runner, clauses, mode='tree', width=4, orders=(False, True)):
        bank = runner.bank
        if bank.model.training or any(bank.processor.tokenizer.encode(s, add_special_tokens=False) != [i]
                                      for i,s in enumerate('AB',32)):
            raise ValueError('use the supported frozen checkpoint in evaluation mode')
        if isinstance(clauses, (bytes, str)):
            raise ValueError('expected a query list')
        self.clauses = tuple(clauses)
        self.orders = orders
        self.bank = bank
        self.mode = mode
        self.revision = runner.revision
        jobs = requests(self.clauses, orders)
        with bank.torch.inference_mode():
            src = [inspect_case(bank,k,q) for k,q in jobs]
            self.groups = plan(src, mode, width)
            self.cache = [_prepare(bank,g,mode == 'tree') for g in self.groups]
        self.identity = signature(['batch/v1', runner.revision, mode, width, [list(x) for x in jobs],
                                   digest(__file__), digest(cb.__file__)])
        self.cost = {k: SITES*sum(g.cost[k] for g in self.groups) for k in self.groups[0].cost}
        if mode == 'serial':
            self.cost['projected'] *= 2
        self.cost.update(calls=len(self.groups), sites=SITES)

    def read(self, block):
        """Return both option logits and the unconstrained best vocabulary ID per site."""
        import numpy as np
        b, torch = self.bank, self.bank.torch
        if type(block) is not bytes or len(block) != BYTES or b.model.training:
            raise ValueError('invalid read')
        with torch.inference_mode():
            data = np.frombuffer(block, '<u2').astype(np.uint16, copy=True)
            x = torch.from_numpy(data).view(torch.bfloat16).reshape(SHAPE).to(b.device)
            if not torch.isfinite(x).all():
                raise ValueError('non-finite visual block')
            out = {}
            for group, (pos, emb, mask, attn, picks) in zip(self.groups, self.cache):
                # Repeat the *contents* for independent prompts, never for tree siblings.
                features = x if len(group.rows)==1 else x.repeat(len(group.rows),1,1)
                raw = b.model(inputs_embeds=emb.masked_scatter(mask, features),
                              position_ids=pos, attention_mask=attn, use_cache=False,
                              logits_to_keep=2 if self.mode == 'serial' else picks).logits
                rows = raw if self.mode == 'tree' else raw[:, -1:].view(len(group.rows),SITES,-1).transpose(0,1)
                for key, col in zip(group.keys,group.indices):
                    out[key] = _receipt(rows[:,col])
        return join(self.orders, out, len(self.clauses))

    def ask(self, db):
        if db.revision != self.revision or self.orders != (False, True):
            raise ValueError('need matching weights and both readings')
        sheets = db.clips()
        if not sheets:
            raise ValueError('empty store')
        out = []
        for key,item in sheets.items():
            for clause,pairs in zip(self.clauses,self.read(db.block(key))):
                receipt = result(self.identity, item, clause, pairs)
                out.append(locate(item, clause, receipt))
        return dict(backend=self.mode, revision=self.identity, clips=len(sheets),
                    fresh_reads=True, cost_per_clip=self.cost, answers=out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('db')
    p.add_argument('--model', required=True)
    p.add_argument('-q', action='append', required=True)
    p.add_argument('--mode', choices=METHODS, default='tree')
    p.add_argument('--width', type=int, choices=range(1,5), default=4)
    p.add_argument('--rows', type=int, required=True, help='maximum logical rows, including both mappings')
    a = p.parse_args(argv)
    jobs = requests(a.q)
    with Store(a.db, readonly=True) as db:
        n = len(db.clips())
        if not n or n*len(jobs)*SITES > a.rows:
            p.error('empty index or insufficient rows, no model loaded')
        from bank_query import local_reader
        runner = Runner(local_reader(a.model))
        if runner.revision != db.revision:
            p.error('index revision differs')
        batch = Batch(runner, a.q, a.mode, a.width)
        out = batch.ask(db)
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
