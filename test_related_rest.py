from dataclasses import replace
from unittest import TestCase

from test_look_session import example,build,FIND,PREV,DURATION
from test_region_session import sample
from evidence_thread import EvidenceThread, identity
from related_rest import RelatedRest, parse_pair, request, scoped, conversation, AREAS


class SearchTests(TestCase):
    def test_exact_intent(self):
        for c in AREAS:
            self.assertEqual(parse_pair(request(c)),c)
            self.assertEqual(parse_pair('找出我在同一段录像里先在一次间歇拿过手机，后来在另一次间歇手摸过'+AREAS[c]+'的片段。'),c)
        for q in (PREV,FIND,request('A')+'别推荐',request('D').replace('或太阳穴',''),
                  request('D').replace('更早','紧邻'),request('C').replace('拿过','没拿过')):
            self.assertIsNone(parse_pair(q))
        self.assertRaises(ValueError,request,'ear')

    def test_look_before_ask_and_focus(self):
        look=example()
        calls=[]
        original=look.source.rank
        def read(i):
            calls.append(i)
            return original(i)
        look.source.rank=read
        t=conversation(look,build(look.reel),[request('D'),DURATION,PREV])
        one,two,three=t.transcript()['history']
        self.assertCountEqual(calls,[7,8,9])
        self.assertEqual(one['answer']['status'],'selected')
        self.assertEqual(one['answer']['phone_index']['stored_rows'],4)
        self.assertEqual(one['answer']['earlier']['place'],three['place'])
        self.assertEqual(one['answer']['earlier']['check'],three['answer']['check'])
        self.assertEqual(one['place'],two['place'])
        self.assertNotEqual(one['place'],three['place'])
        self.assertEqual(t.reader.current.at,3)
        self.assertEqual(three['answer']['kind'],'previous')
        self.assertEqual(one['answer']['look']['cost']['attempts'],3)

    def test_reject_relationship_before_reading_any_image(self):
        look=example()
        look.source.rank=lambda i:self.fail()
        reader=RelatedRest(look,build(look.reel,ok=False))
        self.assertFalse(reader.eligible)
        reply=reader.ask(request('D'))
        self.assertEqual(reply['status'],'no_supported_candidate')
        self.assertIsNone(reader.current)
        self.assertEqual(reply['look']['cost']['language_rows'],0)
        self.assertNotIn('earlier',reply)

    def test_same_rest_or_later_phone_cannot_count(self):
        s=sample()
        reel=replace(s.reel,rows=tuple(replace(x,phone=8 if i==8 else 0)
                            for i,x in enumerate(s.reel.rows)))
        t=conversation(example(replace(s,reel=reel)),build(reel),[FIND,request('D'),PREV])
        a,b,c=t.transcript()['history']
        self.assertTrue(a['observation'])
        self.assertIsNone(b['observation'])
        self.assertIsNone(c['observation'])
        self.assertEqual(a['place'],c['place'])
        self.assertEqual(t.reader.current.at,8)

    def test_tied_earlier_winner_does_not_skip(self):
        s=sample()
        reel=replace(s.reel,rows=tuple(replace(x,phone=9 if i in (3,4) else 0)
                                  for i,x in enumerate(s.reel.rows)))
        t=conversation(example(replace(s,reel=reel)),build(reel),[request('D')],review_previous=True)
        a=t.transcript()['history'][0]
        self.assertIsNone(a['observation'])
        self.assertEqual(a['answer']['phone_index']['tie'],1)
        self.assertEqual(a['answer']['phone_index']['stored_views'],2)

    def test_research_is_not_a_follow_up(self):
        look=example()
        t=EvidenceThread(RelatedRest(look,build(look.reel)))
        a=t.ask(request('D'))
        b=t.ask(request('A'))
        self.assertIsNone(b['observation'])
        self.assertEqual(b['place'],a['place'])
        self.assertEqual(b['answer']['kind'],'search')
        self.assertEqual(t.ask('这次有没有摸过额头？')['answer']['kind'],'clarify')
        c=t.ask('这次手摸过额头、头顶、头发或后脑吗？')
        self.assertEqual(c['answer']['kind'],'inside')
        self.assertEqual(t.ask(PREV)['place'],a['answer']['earlier']['place'])

    def test_support_missing_is_visible_on_both(self):
        s=sample()
        # Missing grip outside of the later interval does not change the proposal.
        r=replace(s.reel,rows=s.reel.rows[:-1]+(replace(s.reel.rows[-1],held=0),))
        l=example(replace(s,reel=r))
        for mode in (False,True):
            t=conversation(l,build(r),[request('D')],review_previous=mode)
            a=t.transcript()['history'][0]
            self.assertEqual(bool(a['observation']),mode)
            self.assertIn('repeated_after',a['answer']['issues']['current'])
            self.assertEqual(a['answer'].get('provisional',False),mode)
            if mode:
                self.assertEqual(t.ask(DURATION)['answer']['result'],'review')
                self.assertTrue(t.ask(PREV)['answer']['provisional'])
            else:
                self.assertNotIn('earlier',a['answer'])
                self.assertIn('withheld_prior',a['answer'])

    def test_interval_filters_bind_to_complete_clock(self):
        l=example()
        full={w.positions for w in l.sites.values()}
        self.assertEqual(scoped(l,'D',full),l.find(('D',)))
        self.assertRaises(ValueError,scoped,l,'A',{(6,7,8,10)})
        self.assertRaises(ValueError,scoped,l,'B',{(True,2,4,5)})
        self.assertRaises(ValueError,RelatedRest,l,None)
        self.assertRaises(ValueError,RelatedRest,l,build(sample('Another').reel))
        self.assertRaises(ValueError,conversation,l,build(l.reel),[])
