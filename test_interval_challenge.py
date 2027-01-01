import copy
from itertools import combinations
import random
import unittest
from break_plan import Goal
from contact_check import AreaIndex, CheckedSession
from evidence_thread import EvidenceThread
from interval_challenge import review, replay, follow, plan, Read, OPTIONS
from motion_events import Sample, Reel, Proposal, windows
from request_journal import signature
from test_contact_check import checked
from test_region_session import sample, FIND, DURATION


def example(width=43,act=13):
    p=[0.]*(width+1)
    if width>25:
        for i,v in ((5,9.),(13,8.),(22,4.),(25,7.)):
            p[i]=v
    path=tuple(i in (0,width) for i in range(len(p)))
    rows=tuple(Sample(25+30*i,49+100*i,1 if path[i] or p[i]>0 else -1,0.,0.) for i in range(len(p)))
    r=Reel('clock','one.mp4','a'*64,'b'*64,100,1,49,310,25,rows,path=path)
    return Proposal(r,windows(r)[0][0],act,'head'),p


def read(x):
    return lambda loc:Read(x,signature([loc,x]))


class CutTests(unittest.TestCase):
    def setUp(self):
        self.p,self.s=example()
        self.goal=Goal('head','ge',20)

    def test_strongest_point_infeasible(self):
        z=review(self.p,self.goal,self.s,read(1))
        self.assertEqual(z['paid'],2)
        self.assertEqual([x['at']['index'] for x in z['observations']],[13,25])
        self.assertEqual(z['observations'][0]['considered'],[13,25])
        self.assertEqual(z['end']['upper'],dict(around_action=0,anywhere=1800))
        self.assertEqual(z['end']['conditional']['anywhere'],'exclude')
        self.assertEqual(z['end']['spans'],[])
        self.assertFalse(z['continuity_verified'])
        self.assertEqual(z['end']['adjacent'],[])
        self.assertEqual(z['conflicts'],[5,13,22,25])
        self.assertEqual(z['observations'][0]['at']['frame'],415)

    def test_disagree_allows_another_attempt(self):
        for st in (0,-1):
            calls=[]
            def one(loc):
                calls.append(loc['index'])
                loc['index']=1000
                return Read(st if len(calls)==1 else 1,'b'*64)
            z=review(self.p,self.goal,self.s,one)
            self.assertEqual(calls,[13,5])
            self.assertEqual(z['observations'][0]['at']['index'],13)
            self.assertEqual(z['end']['conditional']['anywhere'],'open')
            self.assertEqual(z['end']['upper']['anywhere'],3800)
            self.assertEqual(len(z['conditional_cuts']),3)
            self.assertEqual(z['observations'][0]['after'],z['start'])

    def test_minimum_and_strict_thresholds(self):
        p,s=example(35,2)
        s=[float(i==15) for i in range(36)]
        for op,expect,cost in (('ge','open',2),('gt','exclude',1)):
            r=review(p,Goal('head',op,20),s,lambda loc:read(1 if loc['index']==15 else -1)(loc))
            self.assertEqual(r['paid'],cost)
            self.assertEqual(r['end']['upper']['anywhere'],2000)
            self.assertEqual(r['end']['conditional'],dict(anywhere=expect,around_action='exclude'))
            self.assertEqual(r['end']['adjacent'],[[310,1810]])
            self.assertFalse(r['continuity_verified'])

    def test_no_proof_from_negative(self):
        for policy in OPTIONS:
            for signed in (0,-1):
                r=review(self.p,self.goal,self.s,read(signed),policy=policy)
                self.assertEqual(r['end'],r['start'])
                self.assertFalse(r['continuity_verified'])
                self.assertEqual(r['interruption'],'not_found')
                self.assertEqual(len(set(z['at']['index']for z in r['observations'])),2)

    def test_very_short_and_zero(self):
        for length,cost in ((2,0),(3,0),(4,1)):
            p,s=example(length,1)
            z=review(p,self.goal,s,read(1))
            self.assertEqual(z['paid'],cost)
            self.assertEqual(z['start']['conditional']['anywhere'],'exclude')
        self.assertEqual(review(self.p,self.goal,self.s,lambda _:self.fail(),budget=0)['paid'],0)

    def test_shortest_first(self):
        p,s=example(33,7)
        s=[float(i in (4,28))*10+float(i==17) for i in range(34)]
        z=review(p,self.goal,s,read(1))
        self.assertEqual(z['paid'],1)
        self.assertEqual(z['observations'][0]['at']['index'],17)

    def test_fix_policy_and_replay(self):
        base=review(self.p,self.goal,self.s,read(1))
        def lookup(loc,ref):
            return read(1)(loc)
        self.assertEqual(replay(self.p,self.goal,self.s,base,lookup),base)
        for key,v in (('source','b'*64),('paid',1),('observations',[]),('place','X')):
            bad=copy.deepcopy(base)
            bad[key]=v
            with self.assertRaises(ValueError):
                replay(self.p,self.goal,self.s,bad,lookup)
        with self.assertRaises(ValueError):
            replay(self.p,self.goal,self.s,base,lambda x,y:read(0)(x))
        with self.assertRaises(ValueError):
            replay(self.p,self.goal,[0.]*len(self.s),base,lookup)

    def test_minimality_vs_exhaustive(self):
        rng=random.Random(310)
        for _ in range(900):
            times=sorted(rng.sample(range(1,60),10))
            scores={i:rng.randint(-2,8) for i in range(len(times))}
            limit=rng.randint(1,45)
            count=rng.randint(0,2)
            bounds=[0,60]
            if rng.randrange(2):
                bounds.insert(1,30)
            points=[i for i in scores if times[i] not in bounds]
            out=plan(points,scores,times,bounds,count,limit)
            expected=[]
            for n in range(0,count+1):
                for indices in combinations([i for i in points if scores[i]>0],n):
                    ticks=sorted([times[i] for i in indices]+bounds)
                    gap=max(b-a for a,b in zip(ticks,ticks[1:]))
                    if gap<=limit:
                        v=[scores[i]for i in indices]
                        expected.append((n,-min(v,default=0),-sum(v),gap,indices))
            self.assertEqual(out,min(expected)[-1] if expected else ())

    def test_validation(self):
        for budget in (-1,3,True):
            with self.assertRaises(ValueError):
                review(self.p,self.goal,self.s,read(0),budget=budget)
        for goal in (Goal('head'),Goal('head','le',20),Goal('phone','ge',1)):
            with self.assertRaises(ValueError):
                review(self.p,goal,self.s,read(0))
        with self.assertRaises(ValueError):
            review(self.p,self.goal,self.s,lambda _:True)
        with self.assertRaises(ValueError):
            review(self.p,self.goal,[float('nan')]*len(self.s),read(1))
        with self.assertRaises(ValueError):
            Read(True,'0'*64)
        with self.assertRaises(ValueError):
            Read(-1,'unbound')
        with self.assertRaises(ValueError):
            p,s=example(525,2)
            review(p,self.goal,s,read(0))

    def test_only_current_turn(self):
        v=sample()
        runner=EvidenceThread(CheckedSession(AreaIndex([v]),[checked(v)]))
        runner.ask(FIND)
        s=[-1.]*len(v.reel.rows)
        with self.assertRaises(ValueError):
            follow(runner,s,read(0))
        r=runner.ask(DURATION.replace('20','3'))
        value=follow(runner,s,read(1))
        self.assertEqual(value['turn'],2)
        self.assertEqual(value['review']['place'],r['place'])
        self.assertEqual(len(runner.turns),2)
        runner.ask('这次有没有摸耳朵？')
        with self.assertRaises(ValueError):
            follow(runner,s,read(0))
