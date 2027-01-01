import itertools
from dataclasses import replace
from copy import deepcopy
import random
import unittest

import action_evidence as ae
from request_journal import signature
from motion_events import Sample, Reel, Proposal, windows
from action_support import transitions, supplement


def sample(key='a', size=18, start=4, end=12, site=8, dispute=None):
    raw=tuple(int(i<start or i>end or i==dispute)*2-1 for i in range(size))
    path=tuple(i<start or i>end for i in range(size))
    r=Reel('record','set.mp4',key*64,'2'*64,1000,1,100,3000,70,
           tuple(Sample(i*30+70,i*1000+100,s,.5,-1) for i,s in enumerate(raw)),path)
    w,=windows(r)[0]
    p=Proposal(r,w,site,'head')
    return ae.Space(p,raw,raw,[0.]*size)


def fixed(reply):
    def call(location):
        i=location['index']
        s=reply[i]
        return ae.Read(s,signature([location,s]))
    return call


class ActionEvidenceTest(unittest.TestCase):
    def test_seed_and_clock(self):
        space=sample()
        self.assertEqual(space.start(),(2,5,11,14))
        self.assertEqual(space.start('original'),(3,4,12,13))
        for mode in ('one','original','far','signal'):
            ref=supplement(space.proposal,mode,signal=space.first if mode=='signal'else None)
            a,b,i,c,d=ref.points
            self.assertEqual(space.start(mode),(a,b,c,d))
        proof=ae.review(space,fixed(dict(space.need)))
        self.assertEqual(proof['paid'],4)
        self.assertTrue(proof['uncontested'])
        self.assertEqual(proof['views']['before']['tick'],5000)
        self.assertEqual(proof['action']['frame'],310)
        self.assertEqual(proof['action']['media_frame'],240)
        self.assertFalse(proof['retimed'])
        self.assertFalse(proof['continuity_verified'])
        self.assertEqual(proof['selected'],[2,5,11,14])

    def test_same_photo_not_charged_twice(self):
        space=sample(size=3,start=1,end=1,site=1)
        result=ae.review(space,fixed(dict(space.need)))
        self.assertEqual(result['selected'],[0,1,1,2])
        self.assertEqual(result['paid'],3)
        self.assertEqual(result['views']['released'],result['views']['last_free'])

    def test_alternate_keeps_latest_disagreement(self):
        sp=sample()
        for value in (0,-1):
            evidence=dict(sp.need);evidence[2]=value
            out=ae.review(sp,fixed(evidence))
            self.assertTrue(out['supported'])
            self.assertEqual(out['uncontested'],value==0)
            self.assertEqual(out['paid'],5)
            self.assertNotIn(2,out['selected'])
            self.assertEqual(out['reader_disagreements'],[2]if value else [])
            self.assertIsNone(ae.review(sp,fixed(evidence),extra=0)['selected'])

    def test_variation_in_two_wrong_roles(self):
        sp=sample()
        votes=dict(sp.need)
        for i in (2,11):
            votes[i]=0
        out=ae.review(sp,fixed(votes),extra=2)
        self.assertTrue(out['supported'])
        self.assertEqual(out['paid'],6)
        self.assertEqual(out['reader_disagreements'],[])
        short=ae.review(sp,fixed(votes),extra=1)
        self.assertIsNone(short['selected'])
        self.assertFalse(short['supported'])

    def test_no_permitted_replacement(self):
        sp=sample(size=4,start=1,end=2,site=1)
        votes=dict(sp.need);votes[0]=-1
        out=ae.review(sp,fixed(votes))
        # Both inner roles use the action frame. Reading the other inner
        # frame cannot repair the only unavailable external witness.
        self.assertEqual(out['paid'],3)
        self.assertIsNone(out['selected'])
        self.assertIsNone(out['views'])
        self.assertFalse(out['supported'])

    def test_partial_never_succeeds(self):
        sp=sample()
        out=ae.review(sp,fixed({k:0 for k,_ in sp.need}))
        self.assertIsNone(out['selected'])
        self.assertFalse(out['uncontested'])
        self.assertLessEqual(out['paid'],6)

    def test_cannot_skip_a_conflict(self):
        sp=sample(dispute=8)
        out=ae.review(sp,fixed(dict(sp.need)))
        self.assertEqual(out['index_conflicts'],[8])
        self.assertIsNotNone(out['selected'])
        self.assertFalse(out['supported'])
        self.assertFalse(out['uncontested'])

    def test_only_select_known_roles(self):
        sp=sample()
        values=dict(sp.need)
        initial=sp.start()
        for signs in itertools.product((-1,0,1),repeat=4):
            replies=dict(values)
            replies.update(dict(zip(initial,signs)))
            for policy in ae.POLICIES:
                accessed=[]
                def read(loc):
                    j=loc['index']
                    self.assertNotIn(j,accessed)
                    self.assertIn(j,values)
                    accessed.append(j)
                    return fixed(replies)(loc)
                receipt=ae.review(sp,read,policy=policy)
                self.assertEqual(receipt['paid'],len(accessed))
                self.assertEqual(receipt['paid'],len(set(accessed)))
                self.assertEqual(accessed[:4],list(initial))
                self.assertLessEqual(len(accessed),6)
                possible=[r for r in sp.choices if all(i in accessed and replies[i]==s for i,s in zip(r,ae.EXPECTED))]
                self.assertEqual(receipt['supported'],bool(possible))
                if possible:
                    self.assertIn(tuple(receipt['selected']),possible)

    def test_receipt_must_be_reproducible_from_paid_slots_only(self):
        s=sample()
        replies=dict(s.need);replies[5]=0
        paid={}
        def observe(loc):
            evidence=fixed(replies)(loc)
            paid[loc['index']]=evidence
            loc['tick']=-1
            return evidence
        original=ae.review(s,observe)
        self.assertGreater(original['observations'][0]['at']['tick'],0)
        context=lambda loc,ref:paid[loc['index']]
        self.assertEqual(ae.replay(s,original,context),original)
        with self.assertRaises(ValueError):
            ae.replay(sample(key='b'),original,context)
        with self.assertRaises(ValueError):
            ae.replay(replace(s,cue=tuple(.2 for _ in s.cue)),original,context)
        for edit in ('tick','ref','score','drop','scope','extra','selected','confidence','append'):
            trace=deepcopy(original)
            event=trace['observations'][0]
            if edit=='tick':event['at']['tick']+=1
            if edit=='extra':trace['extra']=10
            if edit=='ref':event['ref']='f'*64
            if edit=='score':event['state']=0
            if edit=='drop':trace['observations'].pop()
            if edit=='scope':trace['scope']='a'*64
            if edit=='selected':trace['selected'][0]+=1
            if edit=='confidence':trace['continuity_verified']=True
            if edit=='append':trace['observations'].append(deepcopy(event))
            with self.assertRaises(ValueError):
                ae.replay(s,trace,context)

    def test_visibility(self):
        j=[[120.,120.]for _ in range(17)]
        self.assertEqual(ae.visibility(None),0.)
        self.assertEqual(ae.visibility(j),0.)
        j[11]=j[12]=[120.,200.]
        j[9]=[40.,155.]
        j[10]=[210.,150.]
        prior=ae.visibility(j)
        self.assertGreater(prior,0.)
        self.assertLessEqual(prior,1.)
        self.assertAlmostEqual(ae.visibility([[640-x,y]for x,y in j]),prior)
        self.assertAlmostEqual(ae.visibility([[2*x,2*y]for x,y in j],1280,720),prior)
        for v in ([120.,160.],[-5.,-20.]):
            j[9]=j[10]=v
            self.assertLess(ae.visibility(j),prior)
        for invalid in ([1.,2.],[[float('nan'),0.]]*17,[[float('inf'),0.]]*17):
            with self.assertRaises(ValueError):
                ae.visibility(invalid)
        with self.assertRaises(ValueError):
            ae.visibility(None,width=True)

    def test_reject_bad_inputs_before_observation(self):
        s=sample()
        def bad(loc):self.fail('reader should not be called')
        for change in (dict(first=[0]),dict(second=list(s.first)+[0]),dict(cue=[2.]*len(s.cue)),
                       dict(first=[float('nan')]*len(s.cue)),dict(mode='wrong'),dict(proposal=None)):
            with self.assertRaises(ValueError):replace(s,**change)
        for args in (dict(extra=True),dict(extra=1.5),dict(extra=3),dict(extra=-1),dict(policy='all'),dict(seed='fresh')):
            with self.assertRaises(ValueError):
                ae.review(s,bad,**args)
        with self.assertRaises(ValueError):
            ae.review(s,lambda loc:True)
        with self.assertRaises(ValueError):
            ae.replay(s,{},None)

    def test_random_reachability(self):
        rng=random.Random(274)
        for _ in range(350):
            n=rng.randrange(3,33)
            lo=rng.randrange(1,n-1)
            hi=rng.randrange(lo,n-1)
            s=sample(size=n,start=lo,end=hi,site=rng.randint(lo,hi))
            replies={i:rng.choice([-1,1,0])for i,j in s.need}
            r=ae.review(s,fixed(replies),seed=rng.choice(ae.SEEDS),
                        policy=rng.choice(ae.POLICIES),extra=rng.randrange(3))
            visited={v['at']['index']:v['state']for v in r['observations']}
            a,b=transitions(s.proposal)
            ok=[(i,j,m,p)for i,j in a for p,m in b if
                [visited.get(y)for y in (i,j,m,p)]==[1,-1,-1,1]]
            self.assertEqual(bool(ok),r['supported'])
            if r['supported']:
                self.assertIn(tuple(r['selected']),ok)


if __name__=='__main__':
    unittest.main()
