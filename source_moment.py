"""Score original-frame relations independently of the view used to ask.

A moment has at most one label in this development rubric. Positive states are
existential over the person's hands. In particular a visible weight on the
floor alone does not establish a grip. A transition requires a separate event
trace. No function here can infer one from a still image.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Optional


STATES = {
    #                              visible, contact, grasp, raised
    'free':                          (1, -1, -1, -1),
    'plate':                         (1,  1, -1, -1),
    'bare_rod':                      (1,  1,  1, -1),
    'supported':                     (1,  1,  1, -1),
    'lift_unknown':                  (1,  1,  1,  0),
    'lifted':                        (1,  1,  1,  1),
    'grasp_unknown':                 (1,  1,  0,  0),
    'contact_unknown':               (1,  0,  0,  0),
    'unclear':                       (0,  0,  0,  0),
    'absent':                       (-1, -1, -1, -1),
}
QUESTIONS = {'visible_free':(0,1), 'grasp_not_raised':(2,3), 'visible_not_raised':(0,3)}


def _id(k):
    return type(k) is str and 0<len(k)<=256 and k.strip()==k


def _index(q):
    if type(q) is not str or q not in QUESTIONS:
        raise ValueError('unsupported relation')
    return QUESTIONS[q]


def _rating(x):
    return type(x) in (float,int) and isfinite(x) and abs(x)<=1e6


@dataclass(frozen=True)
class Snapshot:
    key: str
    time: int
    state: str

    def __post_init__(self):
        if (not _id(self.key) or type(self.time) is not int or not 0<=self.time<2**53
                or type(self.state) is not str or self.state not in STATES):
            raise ValueError('bad reference moment')

    def test(self,question,*,opposite=False):
        if type(opposite) is not bool:
            raise ValueError('expected a reference side')
        a,b=_index(question)
        row=STATES[self.state]
        return min(row[a], row[b] if opposite else -row[b])


@dataclass(frozen=True)
class Selection:
    """One result for one video and one question. Keep all paid keys in order."""
    question: str
    visits: tuple[str,...]
    key: Optional[str]
    score: Optional[float]

    def __post_init__(self):
        _index(self.question)
        if (type(self.visits) is not tuple or not all(_id(k) for k in self.visits)
                or len(set(self.visits))!=len(self.visits)
                or (self.key is None)!=(self.score is None)
                or self.key is not None and (not _id(self.key) or self.key not in self.visits
                                              or not _rating(self.score))):
            raise ValueError('unbound answer or invalid score')


def _pool(references):
    rows=tuple(references)
    if (not rows or not all(isinstance(s,Snapshot) for s in rows)
            or len({s.key for s in rows})!=len(rows)
            or len({s.time for s in rows})!=len(rows)):
        raise ValueError('expected one complete, unambiguous video grid')
    return rows


@dataclass(frozen=True)
class Grade:
    state: int
    first: bool
    reached: bool
    chosen: Optional[int]
    issued: Optional[int]

    @property
    def hit(self):
        return self.issued==1


def evaluate(references,answer,*,limit=4,opposite=False):
    """Distinguish lack of evidence, wrong ranking, abstention and an unknown label."""
    rows=_pool(references)
    if (not isinstance(answer,Selection) or type(limit) is not int
            or limit<0 or len(answer.visits)>limit):
        raise ValueError('invalid plan or budget exceeded')
    signs={r.key:r.test(answer.question,opposite=opposite) for r in rows}
    if not set(answer.visits)<=set(signs):
        raise ValueError('unknown paid time')
    paid=[signs[k] for k in answer.visits]
    chosen=signs.get(answer.key)
    return Grade(max(signs.values()),1 in paid[:2],1 in paid,chosen,
                 chosen if answer.score is not None and answer.score>0 else None)


def paired(references,first,second,*,limit=4,shared=False):
    """Two questions, each with its own limit, or the two sides of one paid path."""
    if type(shared) is not bool or not all(isinstance(r,Selection) for r in (first,second)):
        raise ValueError('two selections required')
    rows=_pool(references)
    if shared:
        if first.question!=second.question or first.visits!=second.visits:
            raise ValueError('a two-sided answer must share the same evidence')
    elif first.question==second.question:
        raise ValueError('repeat is not a new question')
    a=evaluate(rows,first,limit=limit)
    b=evaluate(rows,second,limit=limit,opposite=shared)
    overlap=any(r.test(first.question)==r.test(second.question,opposite=shared)==1 for r in rows)
    eligible=a.state==b.state==1 and not overlap
    return dict(eligible=eligible,reachable=eligible and a.reached and b.reached,
                both=eligible and a.hit and b.hit and first.key!=second.key,
                first=a,second=b,reads=len(first.visits)+(0 if shared else len(second.visits)))
