"""Offline synthetic application tests; no images or model."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ask_break as app
import break_plan as bp
import bank_timeline as w
from bank_query import _commit
from test_bank_timeline import clock, answer
from test_bank_query import Fake


def call(target='phone', op='any', sec=0):
    args = ''.join(f'<arg_key>{k}</arg_key><arg_value>{v}</arg_value>'
                   for k,v in [('target',target), ('comparison',op), ('seconds',sec)])
    return '<tool_call>locate_break\n'+args+'</tool_call><|observation|>'


def fake(text):
    def gen(reader, query):
        return dict(stop=True, answer=text, prompt='f'*64, input_tokens=200, output_tokens=30,
                    elapsed=.01)
    return gen


S = '放下哑铃到再拿起，找一段至少2秒、期间拿着手机的休息。'
N = '<tool_call>not_supported\n</tool_call><|observation|>'


class TestPlan(unittest.TestCase):
    def test_values(self):
        g = bp.Goal('head', 'ge', 3)
        self.assertEqual(g.duration, ('ge',3))
        self.assertEqual(bp.decode('我来查一下。\n'+call('"head"', 'ge', '"3"')), g)
        self.assertIsNone(bp.decode(N))
        self.assertIsNone(bp.Goal('phone').duration)
        for args in [('both',),('phone','lt', True),('head','ge',0),('phone','any',1),
                     ('head','gt',3601),('phone','ne',2),('head','le',2.0)]:
            with self.assertRaises(ValueError):
                bp.Goal(*args)

    def test_bad_wire(self):
        raw = call()
        for bad in [raw+raw, raw+'other', raw[:-3], call('other'), call('head','ge','3.2'),
                    call('head','gt','false'), call('head','gt','-1'), raw.replace('target','other'),
                    raw.replace('comparison','target'), raw.replace('seconds',''),
                    raw.replace('phone','<tag>'), raw.replace('locate_break','another'),
                    raw.replace('locate_break','not_supported'), raw.replace('observation','user'),
                    raw.replace('<arg_key>',''), 'go!'+raw, '<think>\n'+raw]:
            with self.subTest(reply=bad), self.assertRaises(ValueError):
                bp.decode(bad)
        self.assertEqual(bp.interpret(S, {'stop':False, 'answer':call()})[1],'truncated')

    def test_tool_call_format(self):
        funcs = bp.tools()
        self.assertEqual([f['function']['name'] for f in funcs], [bp.TOOL,bp.REJECT])
        spec = funcs[0]['function']['parameters']
        self.assertEqual(set(spec['required']), set(bp.Goal('phone').record()))
        self.assertEqual(bp.messages(' ' + S)[1]['content'], S)
        for text in ['', ' ', None, True, '\nHello', S+'\u200b', '\x00',
                     'a'*257, '<arg_key>foo', '＜tool_call＞', '<|assistant|>']:
            with self.assertRaises(ValueError):
                bp.messages(text)

    def test_rule_and_scope(self):
        self.assertEqual(bp.rule(S), bp.Goal('phone','ge',2))
        self.assertEqual(bp.rule('把哑铃松开到下一次拿起，他手碰到头脸是哪一秒？'), bp.Goal('head'))
        for bad in [S.replace('手机','左手的手机'),S.replace('哑铃','球'),S+'发到云端',
                    S+'只碰鼻子',S.replace('再拿起','下一天'),S.replace('放下','试试'),
                    S+'持续20秒',S+'还摸头脸了',S.replace('拿着手机','拿着手机至少3秒'),
                    S.replace('拿着手机','手摸了耳朵'),S+'一直没用过吗？']:
            with self.subTest(text=bad):
                self.assertIsNotNone(bp.guard(bad,bp.Goal('phone','ge',2)))
        self.assertEqual(bp.guard(S,bp.Goal('head','ge',2)), 'different_object')
        self.assertEqual(bp.guard(S,bp.Goal('phone','gt',2)), 'different_operator_or_number')

    def test_durations(self):
        for txt,op,sec in [('不超过3秒','le',3),('超过3秒','gt',3),('至少两分钟','ge',120),
                          ('至多三十秒','le',30),('少于一分半','lt',90),('不低于2秒','ge',2),
                          ('不短于50秒','ge',50),('不长于24秒','le',24),('不大于11秒','le',11),
                          ('恰好十秒','eq',10),('去掉不足二十五秒的','ge',25),
                          ('排除不超过15秒的','gt',15),('大于等于８秒','ge',8),
                          ('一千零二十秒以上','ge',1020)]:
            self.assertEqual(bp.extract_time(bp.clean(txt)), ('literal',(op,sec)))
        for t in ['3.5秒','1到3秒','五点三秒','2秒半','1分钟2秒','10秒或20秒','20000秒','0秒']:
            self.assertEqual(bp.extract_time(t)[0],'ambiguous')


class TestExecute(unittest.TestCase):
    def test_intervals_exhaustive(self):
        # Enumerate every integer duration in every feasible observation window.
        ops = dict(le=lambda a,b:a<=b, ge=lambda a,b:a>=b, lt=lambda a,b:a<b,
                   gt=lambda a,b:a>b, eq=lambda a,b:a==b)
        for a,b in product(range(6), range(6)):
            if b<a: continue
            k = dict(edges=[dict(frame=0),dict(frame=1)],frames=[7],span_ticks=[a,b])
            for x,op in product(range(1,7),ops):
                r=w.duration_filter(dict(windows=[k],blocked=[]),1,(op,x))
                ok=[ops[op](i,x)for i in range(a,b+1)]
                if all(ok):self.assertEqual(r['frames'],[7])
                else:self.assertEqual(r['blocked'][0]['reason'],'duration_review' if any(ok) else 'duration_exclude')

    def test_pre_filter(self):
        d=clock(9)
        outer=answer(d,'+--++---+')
        # 1..3 seconds and 2..4 seconds. Exactly equal positive margins.
        all_in=answer(d,'.+-..+--.')
        self.assertEqual(w.finish(d,outer,all_in)['reason'],'tied_witnesses')
        part=answer(d,'.....+--.')
        hit=w.finish(d,outer,part,duration=('ge',2))
        self.assertEqual(hit['candidate']['witness']['frame'],157)
        self.assertEqual(hit['plan']['blocked'][0]['reason'],'duration_review')
        with self.assertRaises(ValueError):w.finish(d,outer,all_in,duration=('ge',2))
        self.assertEqual(w.finish(d,outer,[],duration=('gt',2))['reason'],'duration_review')
        self.assertEqual(w.finish(d,outer,[],duration=('gt',4))['reason'],'duration_excluded')

    def exercise(self, text, reply, views=26, bad=False):
        d=clock(9);calls=[]
        def reader(data,model,bank,q,frames,*,max_views):
            calls.append((q,frames))
            inputs='+--++---+' if len(calls)==1 else '.....+--.'
            return dict(events=answer(d,inputs),request='q',index=w.signature(d),question=q,
                        budget=w.s.quote(d,frames),total_prefills=2*max_views,visual_encoder_calls=0)
        def query(*a,**kw):
            result=w.ask(*a,**kw,_ask=reader)
            if bad:result['questions']=['foo','bar']
            return result
        y=app.ask(text,d,Fake(),None,max_views=views,_ask=query,_generate=fake(reply))
        return y,calls

    def test_matched(self):
        y,calls=self.exercise(S,call('phone','ge',2))
        self.assertEqual([r[0] for r in calls],[bp.GRIP,bp.TARGETS['phone']])
        self.assertEqual(calls[1][1],[157,187,217])
        self.assertEqual(y['candidate']['witness']['frame'],157)
        self.assertEqual(y['used_views'],26)
        self.assertEqual(y['result']['budget']['query_prefills'],52)
        self.assertNotIn('answer',y['interpretation'])
        with self.assertRaises(ValueError):self.exercise(S,call('phone','ge',2),bad=True)

    def test_first_only(self):
        y,calls=self.exercise(S,call('phone','ge',2),25)
        self.assertEqual((y['reason'],len(calls),y['used_views']),('insufficient_budget',1,18))
        v,asked=self.exercise(S.replace('至少','超过'),call('phone','gt',2))
        self.assertEqual((v['reason'],len(asked),v['used_views']),('duration_review',1,18))

    def test_no_inference(self):
        for raw in [N, 'bad',call('phone','le',2),call('head','ge',2),call()*2]:
            y,calls=self.exercise(S,raw)
            self.assertEqual((y['used_views'],y['decision'],y['candidate'],calls),(0,'review',None,[]))
        with self.assertRaises(ValueError):self.exercise(S,call(),0)
        for duration in [[],('lt',False),('ge',-1),('ne',2),('le',1.1)]:
            with self.assertRaises(ValueError):
                w.ask(clock(4),Fake(),None,'a','b',max_views=20,duration=duration,
                      _ask=lambda *a,**k:self.fail('preflight failed'))

    def test_cli(self):
        with TemporaryDirectory()as root:
            idx=Path(root)/'meta.json'
            _commit(idx,clock(9))
            args=['--query',S,'--model','model']
            with patch.object(app.bank_query,'local_reader',side_effect=AssertionError),redirect_stderr(StringIO()):
                for extras in [[],['--index',str(idx),'--bank','no','--max-views','16']]:
                    with self.assertRaises(SystemExit):app.main(args+extras)
            with patch.object(app.bank_query,'local_reader',return_value=Fake()),\
                 patch.object(app,'plan',return_value=(None,dict(status='declined'))),redirect_stdout(StringIO())as out:
                app.main(args+['--plan-only'])
                self.assertEqual(json.loads(out.getvalue()),{'status':'declined'})


if __name__ == '__main__':
    unittest.main()
