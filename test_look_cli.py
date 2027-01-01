from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest import TestCase
import json
import tempfile

import look_cli as cli
from test_look_session import example, FIND, SAME, DURATION, PREV, build
from request_journal import dumps


class LookCommands(TestCase):
    def setUp(self):
        self.x=example()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.x.timeline.write(self.root/'K.schedule.json')
        for s,v in [('reel',self.x.reel.record()),('areas',self.x.source._data.scores.record()),
                    ('checks',self.x.source._data.record()),('phone',build(self.x.reel))]:
            (self.root/('K.'+s+'.json')).write_text(dumps(v),encoding='utf8')

    def request(self,*args):
        buf=StringIO()
        with redirect_stdout(buf):
            cli.main([str(self.root),*args,'--clip','K'])
        return buf.getvalue()

    def test_roundtrip(self):
        q=[FIND,SAME,DURATION,PREV,DURATION]
        z=json.loads(self.request(*q,'--phones',str(self.root),'--json'))
        self.assertEqual('saved_readouts',z['source'])
        self.assertEqual(z['ledger'][0]['logical']['attempts'],4)
        self.assertEqual(z['ledger'][1]['logical']['attempts'],3)
        self.assertTrue(all(not v['logical'] for v in z['ledger'][2:]))
        self.assertFalse(any('compute'in v for v in z['ledger']))
        self.assertEqual(z['conversation']['history'][1]['observation']['relation'],'B')
        s=self.request(*q,'--phones',str(self.root))
        self.assertIn('手持手机',s)
        self.assertIn('耳朵或太阳穴',s)
        self.assertIn('局部取图 7 次',s)

    def test_budget(self):
        q=[FIND,FIND.replace('耳朵或太阳穴','嘴、下巴或下颌')]
        self.assertIn('局部取图 4 次',self.request(*q,'--share'))
        r=json.loads(self.request(*q,'--json','--share','--budget','1','--no-feedback'))
        self.assertEqual(r['ledger'][0]['logical']['attempts'],1)
        self.assertEqual(r['shared']['answers']['D']['index'],8)
        self.assertIsNone(r['shared']['answers']['B']['index'])

    def test_rejection(self):
        z=self.request(PREV,FIND,'我是不是骨折了',SAME,DURATION)
        self.assertIn('暂不支持',z)
        for opts in (['--share'],['--share',SAME,'--phones','.'],['--mode','prefix'],
                     ['--model','.'],['--views','.'],['--model','.','--views','.','--saved','.'],
                     ['--budget','0'],['--review-previous'],['--media','.']):
            with self.subTest(opts=opts),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                self.request(FIND,*opts)

    def test_reel_id(self):
        with self.assertRaises(ValueError):
            cli.load_clock(self.root,'../K')
        (self.root/'Y.reel.json').write_bytes((self.root/'K.reel.json').read_bytes())
        with self.assertRaises(ValueError):
            cli.load_clock(self.root,'Y')
        with self.assertRaises(ValueError):
            cli.run(self.x,[])
        with self.assertRaises(ValueError):
            cli.run(self.x,[FIND],export=self.root)
        with self.assertRaises(ValueError):
            cli.run(self.x,[FIND,PREV],shared=True)

    def test_duration_and_previous_miss(self):
        result=cli.run(self.x,[FIND,DURATION,'那找前一次手碰过眉眼、鼻子或面颊的间歇。'])
        self.assertIn('保留原结果','\n'.join(cli.output(result)))
        self.assertEqual(result['conversation']['history'][0]['place'],
                         result['conversation']['history'][-1]['place'])
