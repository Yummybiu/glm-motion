"""Build a reference-free GLM index with separate grip and action questions.

Pass the same local NPZ as motion_index.py score. Only the two wrist tiles
are used. The state smoother can suppress a weak positive, but the original
observation remains in the index and conflicts are returned to the user.
"""
import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path
from time import perf_counter

from break_plan import GRIP, TARGETS
from episode_video import digest
from motion_events import Sample, windows
from motion_index import _template, _write, read_views
from request_journal import signature, dumps
from review_break import paths


ASK = {'grip': GRIP, 'phone': TARGETS['phone'], 'head': TARGETS['head']}
MODES = ('protected', 'sign', 'smooth', 'agreement', 'median')


def aligned(row):
    """Two independent answer orders on one wrist. None means unobservable."""
    if row is None:
        return None
    if type(row) not in (tuple, list) or len(row) != 2:
        raise ValueError('expected two answer orders')
    pair = []
    valid = True
    for flip, raw in enumerate(row):
        if type(raw) not in (tuple, list) or len(raw) != 3:
            raise ValueError('expected two logits and one token ID')
        a, b, tok = raw
        if (type(tok) is not int or tok < 0 or
                not all(type(v) in (float, int) and isfinite(v) for v in (a, b)) or
                not isfinite(a-b) or (tok == 32 and a < b) or (tok == 33 and b < a)):
            raise ValueError('inconsistent option prediction')
        if tok not in (32,33):
            valid = False
        pair.append(b-a if flip else a-b)
    return (pair[0]/2+pair[1]/2, min(pair)>0, max(pair)<0) if valid else None


def reduce_hands(left, right):
    """Signed score, affirmed score and consensus-negative indicator."""
    seen = [x for x in (left,right) if x is not None]
    best = max((x[0] for x in seen), default=0.)
    signed = best if best > 0 or len(seen) == 2 else 0.
    strong = max((x[0] for x in seen if x[1]), default=0.)
    return signed, strong, len(seen) == 2 and all(x[2] for x in seen)


def decode(values, locks, ticks, clock, mode):
    if (mode not in MODES or len(values) != len(locks) or len(values) != len(ticks)
            or not len(values) or type(clock) is not int or clock <= 0
            or any(type(u) is not int for u in ticks)
            or any(u >= v for u,v in zip(ticks,ticks[1:]))
            or any(type(v) not in (float,int) or not isfinite(v) or type(lock) is not bool
                   or (lock and v <= 0) for v,lock in zip(values,locks))):
        raise ValueError('invalid observations or clock')
    gaps = [0] + [i for i in range(1,len(ticks)) if ticks[i]-ticks[i-1] > 4*clock] + [len(ticks)]
    path = []
    for a,b in zip(gaps,gaps[1:]):
        x = values[a:b]
        if mode in ('protected','smooth'):
            path.extend(paths(x, locks[a:b] if mode == 'protected' else [False]*len(x)))
        elif mode == 'median':
            z = x[:1]+x+x[-1:]
            path.extend(sorted(z[i:i+3])[1]>0 for i in range(len(x)))
        else:
            path.extend(v>0 for v in x)
    if mode == 'protected' and any(a and not b for a,b in zip(locks,path)):
        raise AssertionError('a two-order positive was lost')
    return tuple(path)


def project(base, grip, locks, head, phone, mode, revision):
    """Project onto the shared integer presentation clock. No labels or gallery."""
    n = len(base.rows)
    if any(len(x)!=n for x in (grip,locks,head,phone)):
        raise ValueError('incomplete observation table')
    route = decode(grip,locks,[base.tick(i) for i in range(n)],base.clock,mode)
    rows = tuple(Sample(r.frame, r.pts, int(g > 0)-int(g < 0), h, p)
                 for r,g,h,p in zip(base.rows,grip,head,phone))
    return replace(base,revision=revision,rows=rows,path=route)


def assemble(data, votes, producer, *, mode='protected', batch=16):
    import review_break
    base = _template(data)
    if (type(producer) is not str or not producer or type(batch) is not int or not 1<=batch<=16
            or type(votes) is not dict or set(votes)!=set(ASK)
            or any(len(tab)!=len(base.rows) for tab in votes.values())):
        raise ValueError('invalid local readout')
    revision = signature(dict(producer=producer,layout=data['layout'],mode=mode,batch=batch,
                              questions=ASK,activation='both-orders-one-wrist',
                              policy=digest(__file__),states=digest(review_break.__file__)))
    values = {k: [] for k in ASK}
    locks, unavailable = [], []
    for i,(_,_,n) in enumerate(data['frames']):
        present = None
        for role, tab in votes.items():
            raw = tab[i]
            if type(raw) not in (list, tuple) or len(raw) != 2:
                raise ValueError('expected two wrist slots')
            seen = tuple(x is not None for x in raw)
            if sum(seen)!=n or (present is not None and seen!=present):
                raise ValueError('missing or inconsistent wrist slots')
            present = seen
            state = [aligned(row) for row in raw]
            signed, strong, absent = reduce_hands(*state)
            if role == 'grip':
                locks.append(strong > 0)
                if None in state:
                    unavailable.append(i)
                # For incomplete input keep only a clear positive, never a free state.
                if None in state and not strong:
                    signed = 0.
                if mode == 'agreement':
                    signed = strong if strong else (-1. if absent else 0.)
                values[role].append(signed)
            else:
                # Preserve a negative margin when both available wrists say
                # no. A weak, one-order positive has no affirmative weight.
                values[role].append(strong if strong else min(0., signed))
    reel = project(base,values['grip'],locks,values['head'],values['phone'],mode,revision)
    accepted, blocked = windows(reel)
    return reel, dict(observations=len(reel.rows),missing_grip_views=unavailable,
                      invalid_orders=sum(raw[2] not in (32,33) for table in votes.values()
                                         for pair in table for arm in pair if arm for raw in arm),
                      uncertain=sum(r.held==0 for r in reel.rows),
                      locked=sum(locks),suppressed=[i for i,r in enumerate(reel.rows)
                                                    if r.held==1 and not reel.path[i]],
                      inferred=[i for i,r in enumerate(reel.rows) if r.held!=1 and reel.path[i]],
                      windows=len(accepted),disputed=sum(bool(w.disputed) for w in accepted),
                      blocked=len(blocked))


def measure(data, pictures, reader, *, batch=16):
    """Query two independent 112-square crops per timestamp, with both orderings."""
    from PIL import Image
    if type(batch) is not int or not 1<=batch<=16:
        raise ValueError('batch size must lie between 1 and 16')
    _template(data)
    if pictures.shape != (len(data['frames']),224,336,3) or str(pictures.dtype) != 'uint8':
        raise ValueError('views must use the dual wrist layout')
    votes = {k:[[None,None] for _ in data['frames']] for k in ASK}
    # A missing crop is filled with gray by motion_index. A naturally gray
    # crop is ambiguous, so if only one hand is present fail closed on ambiguity.
    indices = []
    for i,(_,_,count) in enumerate(data['frames']):
        if count==2:
            indices.extend([(i,0),(i,1)])
        elif count==1:
            keep = [j for j in (0,1) if not (pictures[i,112*j:112*(j+1),224:] == 127).all()]
            if len(keep)!=1:
                raise ValueError('ambiguous side of missing view')
            indices.append((i,keep[0]))
    templates = {}
    total = checks = 0
    torch = reader.torch
    for start in range(0,len(indices),batch):
        block = indices[start:start+batch]
        images = [Image.fromarray(pictures[i,112*j:112*(j+1),224:]) for i,j in block]
        layout, tokens = reader.encode(images,112)
        for k,query in ASK.items():
            for flip in (False,True):
                key = (k,flip,len(images))
                if key not in templates:
                    templates[key] = reader.prepare(query,flip,112,len(images))
                q = templates[key]
                values = reader.forward(layout,tokens,q)
                if not torch.isfinite(values).all().item():
                    raise ValueError('non-finite scores')
                # Check once per question, order and batch geometry, including
                # the final partial batch when the number of views is odd.
                if not start or len(block)<batch:
                    full = reader.full(images,q)
                    if not (torch.equal(full[:,32:34], values[:,32:34])
                            and torch.equal(full.argmax(1),values.argmax(1))):
                        raise ValueError('cached and native visual input differ')
                    checks += int(q.input_ids.numel())
                raw = torch.cat((values[:,32:34],values.argmax(1,keepdim=True).float()),1)
                for (i,j),(a,b,c) in zip(block,raw.tolist()):
                    if not flip:
                        votes[k][i][j]=[]
                    votes[k][i][j].append([a,b,int(c)])
                total += int(q.input_ids.numel())
    return votes,dict(crops=len(indices),encoded_visual_tokens=len(indices)*16,
                      decoder_rows=len(indices)*len(ASK)*2,input_tokens=total,
                      native_check_tokens=checks,batch=batch)


def build(source, output, reader, *, mode='protected',batch=16):
    path = Path(output)
    if not path.name.endswith('.reel.json') or path.exists() or path.with_suffix('.audit').exists():
        raise ValueError('provide a new .reel.json destination')
    start = perf_counter()
    meta,pictures = read_views(source)
    raw,cost = measure(meta,pictures,reader,batch=batch)
    reel,stats = assemble(meta,raw,reader.producer,mode=mode,batch=batch)
    record = reel.record()
    proof = dict(input=signature(meta),producer=reader.producer,cost=cost,mode=mode,
                 votes=raw,revision=reel.revision,checksum=record['checksum'],stats=stats)
    _write(path.with_suffix('.audit'),lambda f:f.write(dumps(proof).encode('utf-8')))
    try:
        _write(path,lambda f:f.write(dumps(record).encode('utf-8')))
    except Exception:
        path.with_suffix('.audit').unlink()
        raise
    return dict(seconds=perf_counter()-start,cost=cost,**stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--mode',choices=MODES,default='protected')
    parser.add_argument('--batch',type=int,default=16)
    args = parser.parse_args()
    from bank_query import local_reader
    reader = local_reader(args.model)
    print(dumps(build(args.views,args.output,reader,mode=args.mode,batch=args.batch)))


if __name__=='__main__':
    main()
