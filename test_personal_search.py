from dataclasses import replace
from unittest import TestCase

from action_or_edge import Request, Plan
from event_dispute import Index, Query, Read
from personal_search import PersonalSearch, Visit


def example(k='a',q='phone',t=3,other=5.,rank=6.,valid=None):
    g=(1.,1.,-1.,-1.,-1.,-1.,-1.,-1.,1.,1.)
    n=len(g)
    a=Index(k,g,tuple(t>0 for t in g),g,tuple(range(n))if valid is None else valid)
    s=tuple(rank if j==t else other if j==5 else -1. for j in range(n))
    w=Query(q,s,s,s,(None,)*n,n)
    return Plan(a,w,(0.,)*n,strategy='edge')


def vote(s):
    return [(s,0,32 if s>0 else 33),(0,s,33 if s>0 else 32)]


def reader(k,i,claim,mode):
    return vote(-2)+vote(3 if k=='a' else 2)


class TestPersonal(TestCase):
    def setUp(self):
        self.items=(example(),example('b',rank=5.5))
        self.search=PersonalSearch(self.items)

    def test_used_pictures(self):
        log=[]
        def record(*args):
            log.append(args)
            return reader(*args)
        receipt=self.search.inspect(record)
        self.assertEqual(receipt['body']['images'],2)
        self.assertEqual(receipt['body']['rows'],8)
        self.assertEqual([x[-1] for x in log],['action','grip'])
        self.assertTrue(all(x[0]=='a' for x in log))
        self.assertEqual(receipt['body']['choice']['file'],'a')
        self.assertFalse(receipt['body']['choice']['continuity'])
        self.assertEqual(self.search.verify(reader,receipt)['tick'],3)

    def test_move_to_second_recording(self):
        def read(k,*a):
            return vote(-1)+vote(-1 if k=='a' else 2)
        x=self.search.inspect(read)['body']
        self.assertEqual(x['choice']['file'],'b')
        self.assertEqual(x['choice']['tick'],3)
        self.assertEqual(x['choice']['span'],[1,2,7,8])
        self.assertEqual(x['reviews'][1]['visit']['task']['task'],'action')
        local=PersonalSearch(self.items,policy='same_file').inspect(read)['body']
        self.assertIsNone(local['choice'])
        self.assertEqual(local['reviews'][1]['visit']['key'],'a')

    def test_avoid_borrowing_an_endpoint(self):
        bad=example('a',valid=(3,))
        g=(1.,1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.)
        k=replace(bad.search.index,grip=g,lock=tuple(t>0 for t in g))
        a=Plan(k,bad.q,bad.motion)
        # One clip ends open. The only other clip lacks evidence of a true action.
        def read(key,i,c,t):return vote(-1)+vote(2 if key=='a'else -2)
        result=PersonalSearch((a,example('b')),policy='other_file').inspect(read)['body']
        self.assertIsNone(result['choice'])
        self.assertEqual(result['reviews'][0]['visit']['key'],'b')
        self.assertEqual(result['reviews'][1]['visit']['key'],'a')

    def test_equal_positive_scores_abstain(self):
        for policy in ('action','other_file'):
            s=PersonalSearch(self.items,policy=policy)
            r=s.inspect(lambda *a:vote(-2)+vote(1))['body']
            self.assertIsNone(r['choice'])
            self.assertEqual(r['images'],2)

    def test_one_or_none(self):
        one=PersonalSearch(self.items,policy='single').inspect(reader)
        self.assertEqual(one['body']['images'],1)
        self.assertEqual(one['body']['choice']['file'],'a')
        self.assertEqual(PersonalSearch([example(valid=())]).inspect(reader)['body']['images'],0)
        self.assertEqual(PersonalSearch([example()],policy='other_file').inspect(reader)['body']['images'],1)

    def test_budget_and_tie(self):
        cases=[example('c',other=6.),example('a',other=6.)]
        for rule in ('single','action','compare','other_file','same_file','edge'):
            a=PersonalSearch(cases,policy=rule)
            b=PersonalSearch(reversed(cases),policy=rule)
            self.assertEqual(a.inspect(reader),b.inspect(reader))
            x=a.first()
            self.assertEqual(a.items[x.key].first(),x.task)

    def test_unrelated_observations(self):
        for trials in [[],[example(),example()],[example(),example('b','head')],[None]]:
            with self.assertRaises(ValueError):PersonalSearch(trials)
        with self.assertRaises(ValueError):PersonalSearch(self.items,policy='unknown')
        s=self.search
        x=s.first()
        with self.assertRaises(ValueError):s.second(x,Read(3,'head',1,0))
        v=Visit('b',Request(3,'phone','grip'))
        with self.assertRaises(ValueError):s.resolve([(v,Read(3,'phone',2,-1))])
        with self.assertRaises(ValueError):s.resolve([(x,Read(3,'phone',1,-1))]*2)

    def test_rerank_changes_plan(self):
        x=self.search.inspect(reader)
        x['body']['choice']['file']='b'
        with self.assertRaises(ValueError):self.search.verify(reader,x)
        with self.assertRaises(ValueError):self.search.verify(lambda *a:{}[a],x)
        with self.assertRaises(ValueError):
            PersonalSearch(self.items,policy='action').verify(reader,self.search.inspect(reader))
        def mutate(*a):
            self.search.policy='action'
            return reader(*a)
        with self.assertRaises(ValueError):self.search.inspect(mutate)
