from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest import TestCase
from contextlib import redirect_stdout, redirect_stderr
from tempfile import TemporaryDirectory
import json

from library_session import Collection, CollectionSession, Request, request, text
from library_look import Rule
from evidence_thread import EvidenceThread
from look_session import Look, Timeline, Saved
from request_journal import dumps
from test_look_session import example, sample, FIND, SAME, DURATION, PREV, checked, build
import library_cli as cli


def companion():
    a = sample('J')
    new = list(a.scores)
    # Better ear witness in the other video. A change of question must
    # not escape its interval when the user explicitly says "this time".
    new[8] = (2.,0.,1.,11.)
    new[7] = (0.,4.,0.,1.)
    return example(replace(a,scores=tuple(new)))


class CollectionTests(TestCase):
    def setUp(self):
        self.x = example()
        self.y = companion()
        self.books = Collection([self.x,self.y])

    def test_requests(self):
        for c in 'ABCD':
            for op in ('any','le','ge','lt','gt','eq'):
                q = Request(c,op,20 if op!='any' else 0)
                self.assertEqual(request(text(q)),q)
        q = text(Request('D','gt',20))
        self.assertEqual(request(q.replace('20秒','二十秒')),Request('D','gt',20))
        for t in (SAME,PREV,DURATION,'上周'+q,q.replace('并且','且没'),q.replace('20','2。0'),
                  q.replace('间歇超过20秒并且','').replace('的那次','超过20秒的那次'),
                  q.replace('超过','不满或超过'),q.replace('耳朵或太阳穴','耳朵'),
                  q.replace('超过20秒','大概20秒'),q.replace('手碰到','左手碰到')):
            with self.subTest(t=t):
                self.assertIsNone(request(t))
        for q in (('Z',),('A','lt',0),('D','ge',True),('D','gt',4000)):
            with self.assertRaises(ValueError):
                Request(*q)

    def test_query_budget(self):
        x=self.books.search(FIND)
        self.assertEqual(x,Collection([self.y,self.x]).search(FIND))
        self.assertEqual(x['answers']['D']['clip'],'J')
        self.assertEqual(x['cost']['attempts'],4)
        self.assertEqual(x['cost']['language_rows'],22)
        self.assertEqual(x['positions'],12)
        self.assertEqual(len({(v['clip'],v['index']) for v in x['visits']}),4)
        self.assertTrue(all(v['clip'] in ('J','K') for v in x['visits']))
        s=self.books.find(Request('D'),Request('B'))
        self.assertEqual(s['cost']['attempts'],4)
        self.assertLessEqual(s['cost']['language_rows'],24)
        with self.assertRaises(ValueError):
            self.books.find(Request('D','gt',1),Request('B'))
        with self.assertRaises(ValueError):
            self.books.search(FIND,FIND)

    def test_filter_strictness(self):
        # Both intervals have conditional length in the range [2,4].
        for op,n,expected in [('ge',2,12),('gt',2,0),('gt',4,0),('lt',4,0),('le',4,12)]:
            answer=self.books.find(Request('D',op,n))
            self.assertEqual(answer['positions'],expected)
            self.assertEqual(answer['cost']['attempts'],min(4,expected))
            self.assertEqual(answer['scope'].get('review',0),4 if (op,n) in (('gt',2),('lt',4)) else 0)

    def test_mixed_versions(self):
        x=self.x
        for seq in ([x,x],[x,Look(self.y.timeline,Saved(checked(sample('J'),rev='7'*64)))],
                    [x,example(sample('J'),budget=3)],[x,example(sample('K2'),fallback=True)],[]):
            with self.assertRaises(ValueError):
                Collection(seq)
        with self.assertRaises(ValueError):
            CollectionSession(self.books,phones={})
        with self.assertRaises(ValueError):
            Collection([x],rule=Rule(feedback=False))

    def test_summary_survives_sorted_json(self):
        doc=cli.run(self.books,[FIND,text(Request('B'))],shared=True)
        lines=list(cli.summary(doc))
        ordered=json.loads(json.dumps(doc,sort_keys=True))
        reversed_keys=dict(reversed(list(ordered['shared']['answers'].items())))
        self.assertEqual(lines,list(cli.summary(ordered)))
        ordered['shared']['answers']=reversed_keys
        self.assertEqual(lines,list(cli.summary(ordered)))
        self.assertEqual(lines[1],FIND)
        self.assertIn('原片',lines[2])

    def test_thread(self):
        t=EvidenceThread(CollectionSession(self.books))
        self.assertEqual(t.ask(SAME)['answer']['status'],'select_one_first')
        self.assertEqual(t.ask(DURATION)['answer']['status'],'select_one_first')
        one=t.ask(FIND)
        self.assertEqual(one['answer']['selected_clip'],'J')
        two=t.ask(SAME)
        self.assertEqual(one['place'],two['place'])
        self.assertEqual(two['observation']['relation'],'B')
        self.assertEqual(t.reader.current.clip.clip,'J')
        three=t.ask(PREV)
        self.assertEqual(three['answer']['status'],'missing_phone_evidence')
        self.assertEqual(t.ask(DURATION)['answer']['result'],'exclude')
        self.assertEqual(t.ask('上次'+FIND)['answer']['status'],'unsupported_request')
        four=t.ask(text(Request('A','gt',2)))
        self.assertEqual(four['answer']['status'],'review_required')
        self.assertEqual(four['place'],two['place'])
        self.assertEqual(t.ask(text(Request('A','gt',4)))['answer']['status'],'no_supported_candidate')
        p=t.reader.current
        changed=t.ask(text(Request('B')))
        self.assertEqual(t.reader.index.area(p),'B')
        self.assertEqual(t.reader.index.event(p)['clip'],'J')
        self.assertIn(changed['answer']['status'],('selected','review_required'))

    def test_previous_phone_is_local(self):
        phones={k:build(x.reel)for k,x in self.books.books.items()}
        t=EvidenceThread(CollectionSession(self.books,phones=phones))
        a=t.ask(FIND)
        b=t.ask(PREV)
        self.assertEqual(b['answer']['status'],'selected')
        self.assertEqual(t.reader.current.clip.clip,a['answer']['selected_clip'])
        self.assertNotEqual(a['place'],b['place'])
        self.assertEqual(t.ask(DURATION)['answer']['event']['target'],'phone')

    def test_forbid_unpaid_reads(self):
        seen=[]
        for k,r in self.books.books.items():
            first=r.source.rank
            check=r.source.check
            def observe(i,func=first,key=k):
                self.assertNotIn((key,i),seen)
                seen.append((key,i))
                return func(i)
            def judge(i,c,func=check,key=k):
                self.assertIn((key,i),seen)
                return func(i,c)
            r.source.rank,r.source.check=observe,judge
        assert not self.books.search(text(Request('D','gt',60)))['visits']
        self.assertFalse(seen)
        out=self.books.search(FIND)
        self.assertEqual([(v['clip'],v['index'])for v in out['visits']],seen)

    def test_cli_sessions(self):
        with TemporaryDirectory()as tmp:
            root=Path(tmp)
            for k,x in self.books.books.items():
                scores=x.source._data
                x.timeline.write(root/(k+'.schedule.json'))
                for suffix,y in [('reel',x.reel),('areas',scores.scores),('checks',scores)]:
                    (root/(k+'.'+suffix+'.json')).write_text(dumps(y.record()),encoding='utf-8')
                (root/(k+'.phone.json')).write_text(dumps(build(x.reel)),encoding='utf-8')
            capture=StringIO()
            args=[tmp,FIND,SAME,PREV,DURATION,'--phones',tmp]
            with redirect_stdout(capture):
                cli.main(args+['--json'])
            body=json.loads(capture.getvalue())
            self.assertEqual(body['reader'],self.books.key)
            self.assertEqual(len(body['conversation']['history']),4)
            self.assertIn('原帧',''.join(cli.summary(body)))
            self.assertEqual(body['ledger'][1]['logical']['attempts'],3)
            self.assertFalse(body['ledger'][2]['logical'])
            self.assertFalse(body['ledger'][3]['logical'])
            with self.assertRaises(ValueError):
                cli.load(root,['J','J'])
            with self.assertRaises(ValueError):
                cli.load(root,['../J'])
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                cli.main([tmp,FIND,'--mode','prefix'])
            with redirect_stdout(StringIO()):
                cli.main([tmp,FIND,text(Request('B')),'--share'])
            self.assertEqual(cli.load(root,['K']).keys,('K',))

    def test_blank_visits_charged(self):
        s=sample(absent=True)
        # A visible image with an invalid read is still billed.
        bad=Collection([example(s)]).search(FIND)
        self.assertEqual(bad['cost']['images'],4)
        self.assertIsNone(bad['answers']['D']['index'])
        s=replace(s,crops=tuple(None if i==8 else x for i,x in enumerate(s.crops)))
        a=Collection([example(s)])
        out=a.search(FIND)
        self.assertEqual(out['cost']['attempts'],4)
        self.assertEqual(out['cost']['images'],3)
        self.assertIsNone(out['answers']['D']['index'])
        self.assertEqual(sum(v['rgb'] is None for v in out['visits']),1)
