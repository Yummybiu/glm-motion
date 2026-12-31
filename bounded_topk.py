"""Cross-clip Top-K using a one-sided bound on the same two-order score.

A clip contributes only a unique, strictly positive position. All clips tied
at the cutoff are included. No model-specific approximation radius is needed.
"""
import argparse
import heapq
import json

from ask_instant import result, locate
from branch_prompts import Batch, requests
from guarded_branches import inspect
from six_views import SITES
from request_journal import signature


def _check_top(k):
    if type(k) is not int or k < 1:
        raise ValueError('top must be a positive integer')


def reduce_top(first, read, top):
    """first maps each clip to all six B-means-yes rows. read retrieves the other order."""
    _check_top(top)
    if not first or not callable(read):
        raise ValueError('missing observations or reader')
    queue = []
    for key, rows in first.items():
        if not isinstance(key, str) or not key:
            raise ValueError('invalid clip')
        # Validate structure and both signed margins without fabricating a verdict.
        inspect((rows, rows), 0)
        queue.append((-max(b-a for a,b,_ in rows),key))
    queue.sort()
    heap, selected, checked = [], [], []
    unread = None
    for neg,key in queue:
        if neg >= 0 or (len(heap)==top and -neg < heap[0]):
            unread = -neg
            break
        decision = inspect((read(key),first[key]),0)
        checked.append(key)
        if decision.winner is None or decision.maximum<=0:
            continue
        selected.append((-decision.maximum,key,decision.winner))
        if len(heap)<top:
            heapq.heappush(heap,decision.maximum)
        else:
            heapq.heappushpop(heap,decision.maximum)
    cutoff = heap[0] if len(heap)==top else None
    keep = [(-s,k,i) for s,k,i in sorted(selected) if cutoff is None or -s>=cutoff]
    return keep,checked,unread,cutoff


def search(db,runner,clauses,*,top=5,rows):
    """Pin each call to the original six-site shape. Read the local index without score writes."""
    _check_top(top)
    if isinstance(clauses,(str,bytes)):
        raise ValueError('expected an iterable of clauses')
    clauses=tuple(clauses)
    jobs=requests(clauses)
    items=db.clips()
    if not items or db.revision!=runner.revision:
        raise ValueError('empty or incompatible index')
    if type(rows) is not int or rows<len(items)*len(jobs)*SITES:
        raise ValueError('insufficient worst-case budget')
    work=positions=0
    answers=[]
    for q in clauses:
        left=Batch(runner,[q],'serial',orders=(True,))
        right=Batch(runner,[q],'serial',orders=(False,))
        first={k:left.read(db.block(k))[0][0] for k in items}
        extra={}

        def read(k):
            extra[k]=right.read(db.block(k))[0][0]
            return extra[k]

        keep,checked,unread,cut=reduce_top(first,read,top)
        work+=(len(first)+len(checked))*SITES
        positions+=len(first)*left.cost['inputs']+len(checked)*right.cost['inputs']
        # Bind both orders and the policy to one identity.
        rev=signature(['topk-min-v1',left.identity,right.identity])
        ranked=[]
        for score,k,site in keep:
            receipt=result(rev,items[k],q,[extra[k],first[k]])
            entry=locate(items[k],q,receipt)
            if entry['selected_site']!=site or max(receipt['scores'])!=score:
                raise ValueError('inconsistent proof')
            entry['score']=score
            ranked.append(entry)
        answers.append(dict(query=q,ranked=ranked,checked=len(checked),max_unread=unread,
                            cutoff=cut,boundary_tie=len(keep)>top))
    return dict(revision=db.revision,clips=len(items),top=top,logical_rows=work,
                positions=positions,answers=answers,backend='bounded-topk')


def main(argv=None):
    from instant_store import Store
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('db')
    p.add_argument('--model',required=True)
    p.add_argument('-q',action='append',required=True)
    p.add_argument('--top',type=int,default=5)
    p.add_argument('--rows',required=True,type=int)
    args=p.parse_args(argv)
    n=len(requests(args.q))*SITES
    with Store(args.db,readonly=True) as db:
        count=len(db.clips())
        if args.top<1 or not count or count*n>args.rows:
            p.error('bad top, empty index or insufficient rows, no model loaded')
        from bank_query import local_reader
        from instant_search import Runner
        out=search(db,Runner(local_reader(args.model)),args.q,top=args.top,rows=args.rows)
    print(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=='__main__':
    main()
