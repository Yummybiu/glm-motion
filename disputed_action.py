"""Choose a second picture after a disagreement without rewriting the first.

The index may nominate *any* already paid low-resolution observation, even
a negative one. A positive high-resolution action answer is still mandatory.
The visual margin must come from the same picture and the same claim.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite

from action_or_edge import Plan, Request
from event_dispute import Index, Query
from personal_search import PersonalSearch, Visit
from request_journal import dumps, signature


def _score(x):
    return type(x) in (float, int) and isfinite(x) and abs(x) <= 1e6


class Review(PersonalSearch):
    """Retrieve at most one action from two inspections of one user's files.

    low is a mapping of (clip, tick) to a question-specific score. Allowed
    modes vary acceptance only. With adaptive=False we keep the old second
    address even if the question score and the visual lookup disagree.
    """
    MODES = ('mean', 'veto', 'keep', 'corroborate', 'without_order', 'without_pair')

    def __init__(self, indices, claim, low, revision, *, mode='corroborate', adaptive=True):
        indices = tuple(indices)
        if (type(revision) is not str or not revision.strip() or type(low) is not dict
                or type(adaptive) is not bool or mode not in self.MODES
                or not all(isinstance(s, Index) for s in indices)):
            raise ValueError('invalid review inputs')
        positions = {(s.key, t) for s in indices for t in s.valid}
        for address, score in low.items():
            if (type(address) is not tuple or len(address) != 2 or type(address[0]) is not str
                    or type(address[1]) is not int or address not in positions or not _score(score)):
                raise ValueError('each nomination needs one valid, paid address')
        plans = []
        for s in indices:
            n = len(s.grip)
            zero = (0.,) * n
            plans.append(Plan(s, Query(claim, zero, zero, zero, (None,) * n, n), zero, strategy='edge'))
        super().__init__(plans, policy='edge')
        self.paid = tuple(sorted(low.items()))
        self.revision = revision
        self.mode = mode
        self.adaptive = adaptive

    def seal(self):
        return signature(dict(base=super().seal(), paid=self.paid, revision=self.revision,
                              mode=self.mode, adaptive=self.adaptive))

    def _best(self, prior=None, *, different=False):
        candidates = []
        legal = {}
        for (k, t), score in self.paid:
            local = prior is not None and prior[0] == k
            if local and (different or prior[1].tick == t):
                continue
            if k not in legal:
                edits = ((prior[1].tick, prior[1].held),) if local and prior[1].held else ()
                legal[k] = self._legal(self.items[k], edits)
            clip = sha256(dumps([self.claim, k]).encode('utf-8')).digest()
            p = self.items[k]
            coin = p.search._order(p.q)[t]
            candidates.append(((t in legal[k], score, clip, coin), k, t))
        if not candidates:
            return None
        _, k, t = max(candidates)
        return Visit(k, Request(t, self.claim, 'action'))

    def _same_interval(self, observed):
        if len(observed) != 2:
            return False
        (a, x), (b, y) = observed
        if a.key != b.key or not x.support or not y.support or max(x.held, y.held) > 0:
            return False
        spans = self.items[a.key].search.route(((x.tick, x.held), (y.tick, y.held)))
        return any(l <= min(x.tick, y.tick) and max(x.tick, y.tick) <= r for _, l, r, _ in spans)

    def inspect(self, read):
        """Read returns (4 A/B rows, visual margin) for a requested picture.

        Rows are the grip pair and the action or empty-hands pair in that
        order. Visual margin is None for grip checks. A split vote is kept
        as a split vote. The receipt includes both observations, routing
        reason and the acceptance decision made *after* the second look.
        """
        if not callable(read):
            raise ValueError('a trusted reader is required')
        stamp = self.seal()
        evidence, seen = [], []
        visit = self.first()
        reason = 'no_candidate'
        for turn in range(2):
            if visit is None:
                break
            req = visit.task
            result = read(visit.key, req.tick, self.claim, req.task)
            if type(result) not in (tuple, list) or len(result) != 2:
                raise ValueError('need scores and a visual comparison')
            rows, margin = result
            vote = req.accept(rows)
            action = req.task == 'action'
            if (action and not _score(margin)) or (not action and margin is not None):
                raise ValueError('visual comparisons are only for action reads')
            agreed = bool(action and vote.support and rows[2][0] > rows[2][1]
                          and rows[3][1] > rows[3][0])
            visual = bool(action and margin > 0)
            evidence.append(dict(visit=asdict(visit), scores=[list(z) for z in rows],
                                 vote=asdict(vote), margin=margin, agrees=agreed, visual=visual))
            seen.append((visit, vote))
            if turn == 0:
                if (self.adaptive and self.mode != 'mean' and vote.support
                        and vote.held <= 0 and not visual):
                    reason = 'dispute'
                    visit = self._best((visit.key, vote))
                else:
                    visit = self.second(visit, vote)
                    reason = ('boundary' if visit and visit.task.task == 'grip'
                              else 'alternative' if visit else 'exhausted')
        shared = self._same_interval(seen)
        accepted = []
        for (visit, vote), item in zip(seen, evidence):
            admit = (self.mode in ('mean', 'keep') or item['visual']
                     or self.mode not in ('veto', 'without_order') and item['agrees']
                     or self.mode not in ('veto', 'without_pair') and shared)
            item['accepted'] = bool(vote.support and admit)
            # Even a disputed action is still evidence about the grip.
            accepted.append((visit, vote if admit else replace(vote, action=None)))
        choice = self.resolve(accepted)
        if self.seal() != stamp:
            raise ValueError('review changed during the call')
        body = dict(schema='disputed-action-v1', plan=stamp, mode=self.mode,
                    adaptive=self.adaptive, reason=reason, shared=shared, reviews=evidence,
                    images=len(seen), rows=4 * len(seen), choice=choice)
        return dict(body=body, checksum=signature(body))
