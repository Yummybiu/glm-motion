import io
import json
from pathlib import Path
from contextlib import redirect_stdout
from hashlib import sha256
from tempfile import TemporaryDirectory
import unittest

from ask_instant import EXAMPLES, demo, locate, main, query, question, result
from request_journal import Journal, signature
from six_views import commit, Sheet, near, select, STRIDE, validate


def temporary(root, tag, person=None):
    view = bytes([tag])*STRIDE
    rows = [dict(frame=40*i, pts=3+1000*i, tick=2*i*1000, margin=1, boxes=[[0,0,50,50]]*2,
                 score=.5, reason='near' if i < 4 else 'other', rgb=sha256(view).hexdigest()) for i in range(6)]
    doc = dict(rows=rows, source=signature(['recording',tag]),
               person=signature(['person',tag if person is None else person]), pose={},
               size=[224,336], eligible=7, sampled=8, origin=3, clock=[2,2000])
    dest = root / (str(tag)+'.six')
    commit(dest,doc,view*6)
    return Sheet(dest)


def receipt(sheet, phrase, a, b=None, rev='model'):
    b = a if b is None else b
    return result(rev,sheet,phrase,[[[v,0.,32 if v>=0 else 33]for v in a],
                                    [[0.,v,33 if v>=0 else 32]for v in b]])


class Fake:
    engine = 'model'
    verify = False

    def __init__(self):
        self.calls = []

    def read(self, sheet, phrase):
        self.calls.append((sheet.key,phrase))
        assert phrase in EXAMPLES
        return receipt(sheet,phrase,[3 if i == EXAMPLES.index(phrase) else -1 for i in range(6)],rev=self.engine)


class Geometry(unittest.TestCase):
    def test_coco(self):
        body = [[0,0,1.0]for _ in range(17)]
        self.assertEqual(near(body),1.)
        body[10][0] += 80
        self.assertLess(near(body),.1)
        body[10][2] = .15
        self.assertIsNone(near(body))
        self.assertIsNone(near(None))
        with self.assertRaises(ValueError):
            near(body[:-1])

    def test_pick_and_shuffle(self):
        rows = [(10*i,.6)for i in range(25)]
        out = select('a',10,rows)
        self.assertEqual(out,select('a',10,rows))
        self.assertEqual(len(set(i for i,_,_ in out)),6)
        self.assertEqual(sum(label=='near'for _,label,_ in out),4)
        self.assertEqual(sum(label=='other'for _,label,_ in out),2)
        self.assertEqual(len(select('z',100,rows[:6])),6)
        for rows0 in (rows[:4],rows[::-1],rows+rows[:1],rows+[(400,float('nan'))]):
            with self.assertRaises(ValueError):
                select('x',10,rows0)

    def test_diverse(self):
        seq = [(j,1-j*.002)for j in range(50)]
        data = select(2,1,seq)
        self.assertEqual(sorted(i for i,label,_ in data if label=='near'),[0,3,6,9])

    def test_prompt(self):
        self.assertTrue(question(EXAMPLES[0]).endswith('手机？'))
        for clause in (' ', [], 'a？', '<|assistant|>', 'A=是', 'X'*100, 'x\u200bxx', 'x\ny'):
            with self.assertRaises(ValueError):
                question(clause)

    def test_demo(self):
        ans = demo()
        self.assertTrue(ans['synthetic'])
        self.assertEqual([z[1]for z in ans['examples']],['review','review','weak_or_disagree'])


class TestBinding(unittest.TestCase):
    def setUp(self):
        self.root = TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.dir = Path(self.root.name)
        self.s = temporary(self.dir,1)
        self.name = self.dir/'1.six'
        self.a = EXAMPLES[0]

    def test_roundtrip(self):
        pos = self.s.position(5)
        self.assertEqual(pos['pts'],5003)
        self.assertEqual(pos['seconds'],5.)
        self.assertAlmostEqual(pos['source_time'],5.003)
        with self.assertRaises(ValueError):
            self.s.position(-1)
        self.assertEqual(len(self.s.pictures()),6)
        self.assertEqual(self.s.pictures()[2].size,(336,224))
        with self.assertRaises(FileExistsError):
            temporary(self.dir,1)

    def test_corrupt(self):
        blob = self.name.read_bytes()
        for content in (b'',blob[:-1],blob+b'!',blob[:-1]+b'!',blob.replace(b'"pts":3,',b'"pts":4,')):
            self.name.write_bytes(content)
            with self.assertRaises(ValueError):
                Sheet(self.name)

    def test_metadata(self):
        for key,new in [('tick',-1),('pts',9),('boxes',[[1,1,2,4]]*2),('score',float('nan')),('reason','bad')]:
            info = json.loads(json.dumps(self.s.info))
            info['rows'][0][key] = new
            with self.assertRaises(ValueError):
                validate(info,self.s.rgb)

    def test_equal_or_disagree(self):
        a = [1,1,0,0,0,-1]
        for b, expected in [(a,'tie'),([-1,-1,-1,-1,-1,0],'tie'),([-1,2,0,0,0,0],'review')]:
            out = locate(self.s,self.a,receipt(self.s,self.a,a,b))
            self.assertEqual(out['decision'],expected)
        self.assertEqual(out['proposal']['frame'],40)
        out = locate(self.s,self.a,receipt(self.s,self.a,[1]+[-2]*5,[-1]*6))
        self.assertIsNone(out['proposal'])

    def test_reject_bad_scores(self):
        for scores in [[],[0]*5,[float('nan')]*6,[float('inf')]*6]:
            with self.assertRaises(ValueError):
                receipt(self.s,self.a,scores)

    def test_binding(self):
        data = receipt(self.s,self.a,[1]+[-1]*5)
        for sheet,clause in [(self.s,EXAMPLES[1]),(temporary(self.dir,2),self.a)]:
            with self.assertRaises(ValueError):
                locate(sheet,clause,data)
        data['scores'][-1] = 77
        with self.assertRaises(ValueError):
            locate(self.s,self.a,data)

    def test_rank(self):
        data = receipt(self.s,self.a,[-1]+[-2]*5)
        support = [temporary(self.dir,n)for n in range(2,6)]
        frames = [(z,receipt(z,self.a,[-2]*6))for z in support]
        out = locate(self.s,self.a,data,frames,policy='relative')
        self.assertEqual(out['relative'],[1,5])
        self.assertIsNotNone(out['proposal'])
        frames[0]=(support[0],receipt(support[0],self.a,[-1]*6))
        out = locate(self.s,self.a,data,frames,policy='relative')
        self.assertEqual(out['relative'],[2,5])
        self.assertIsNone(out['proposal'])
        for refs in (frames[:3],frames+frames,frames+[(self.s,data)]):
            with self.assertRaises(ValueError):
                locate(self.s,self.a,data,refs,policy='relative')

    def test_reader_change(self):
        d = receipt(self.s,self.a,list(range(6)))
        other = temporary(self.dir, 2)
        with self.assertRaises(ValueError):
            locate(self.s,self.a,d,[(other,receipt(other,self.a,list(range(6)),rev='wrong'))])

    def test_queue(self):
        reader = Fake()
        log = Journal(self.dir/'job.db')
        clips = [self.s,temporary(self.dir,3)]
        a = query(reader,clips,EXAMPLES,journal=log)
        self.assertEqual(len(reader.calls),6)
        self.assertEqual([q['proposal']['frame']for q in a['answers']],[0,40,80])
        b = query(reader,clips,EXAMPLES,journal=log)
        self.assertEqual(b['answers'],a['answers'])
        self.assertEqual(b['reuse'],6)
        self.assertEqual(len(reader.calls),6)
        reader.verify = True
        self.assertEqual(query(reader,clips,EXAMPLES,journal=log)['reuse'],0)
        reader.engine = 'second'
        self.assertEqual(query(reader,clips,EXAMPLES,journal=log)['reuse'],0)

    def test_before_model(self):
        reader=Fake()
        other=temporary(self.dir,2,person=1)
        for clips,phrases in (([],EXAMPLES),([self.s],[]),([self.s,other],EXAMPLES),([self.s],[self.a]*2)):
            with self.assertRaises(ValueError):
                query(reader,clips,phrases)
        self.assertEqual(reader.calls,[])

    def test_cli(self):
        f=io.StringIO()
        with redirect_stdout(f):
            main(['info',str(self.name)])
        self.assertEqual(json.loads(f.getvalue())['version'],self.s.key)
        path=self.dir/'current.png'
        args=['show',str(self.name),'--site','2','--png',str(path)]
        with redirect_stdout(f):
            main(args)
        self.assertTrue(path.read_bytes().startswith(b'\x89PNG'))
        with self.assertRaises(FileExistsError):
            main(args)


if __name__ == '__main__':
    unittest.main()
