"""Search audit with an adversarial order gap, ties and corrupted local state."""
import io
from contextlib import redirect_stdout
import itertools
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from ask_instant import EXAMPLES
from instant_search import build, main, price, receipt, search
from instant_store import BYTES, ROW_BYTES, Store
from request_journal import signature
from test_ask_instant import temporary


A, B, C = EXAMPLES


class Toy:
    revision = signature('tiny')
    fail = None

    def __init__(self):
        self.encoded = 0
        self.calls = []
        self.table = {}

    def extract(self, clip):
        self.encoded += 1
        val = clip.rgb[0]
        return b''.join(bytes([val+i])*ROW_BYTES for i in range(6))

    def read(self, clause, flip, rows):
        self.calls.append(len(rows))
        if self.fail == len(self.calls):
            raise OSError('stopped')
        seq = []
        for key,i,row in rows:
            tag = row[0]-i
            if len(row)!=ROW_BYTES or tag not in range(1,11):
                raise ValueError('wrong row')
            x = self.table.get((tag,clause,flip), [3 if j==tag%6 else -2 for j in range(6)])[i]
            seq.append([0.,x,33] if flip else [x,0.,32])
        return seq


def result(r):
    return [([v[k]for k in ('sheet','site','score','decision','proposal')])
            for a in r['answers']for v in a['records']]


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.f = self.root/'timing x.db'
        self.engine = Toy()
        self.a,self.b=[temporary(self.root,i) for i in (1,2)]
        self.db = Store(self.f,self.engine.revision)
        self.addCleanup(self.db.close)
        self.ensure()

    def ensure(self):
        build(self.db,[self.a,self.b],self.engine)

    def ask(self, mode='bounded', questions=(A,), **flags):
        return search(self.db, questions, mode=mode, runner=self.engine, **flags)

    def test_build_and_pin(self):
        self.ensure()
        self.assertEqual(self.engine.encoded,2)
        with self.assertRaises(ValueError):
            Store(self.f,signature('different'))
        self.assertEqual(self.db.clips()[self.b.key].position(2),self.b.position(2))
        with self.assertRaises(ValueError):
            self.db.register(self.a,b'x'*BYTES)
        with self.assertRaises(ValueError):
            self.db.register(self.a,b'')

    def test_cannot_mix(self):
        other = temporary(self.root,3)
        other.info['source'] = self.a.info['source']
        other.key = signature(other.info)
        with self.assertRaises(ValueError):
            build(self.db,[other],self.engine)
        self.assertEqual(self.engine.encoded,2)

    def test_input_validation(self):
        for query,kwargs in (((),{}),((A,' '+A),{}),((A,),{'top':True}),((A,),{'limit':-1})):
            with self.assertRaises(ValueError):
                self.ask(questions=query,**kwargs)
        self.assertEqual(self.engine.calls,[])
        with self.assertRaises(ValueError):
            self.ask('any')
        with self.assertRaises(ValueError):
            price(self.db,[B],'toy')
        with self.assertRaises(ValueError):
            receipt(self.engine.revision,A,True,self.a.key,True)

    def test_no_cache_miss_can_become_a_negative(self):
        with Store(self.f,readonly=True)as readonly:
            a = search(readonly,[A])
            self.assertEqual(a['status'],'incomplete')
            self.assertFalse(a['answers'])
            with self.assertRaises(ValueError):
                search(readonly,[A],runner=self.engine)
        with self.assertRaises(ValueError):
            build(self.db,[],self.engine)

    def test_topk_keeps_cross_video_tie(self):
        q=self.ask(top=1)
        self.assertEqual(q['cost']['batches'],3)
        self.assertEqual(q['cost']['second'],2)
        self.assertEqual(q['cost']['actual'],14)
        self.assertEqual(q['cost']['padded'],18)
        self.assertEqual(q['cost']['visual_blocks'],2)
        a=q['answers'][0]
        self.assertTrue(a['boundary_tie'])
        self.assertEqual(set(a['ranked']),{self.a.key,self.b.key})
        self.assertTrue(all(x['checked']==1 for x in a['records']))

    def test_exact_without_monotone_bias(self):
        self.engine.table[1,A,True]=[8,5,4,-1,-2,0]
        self.engine.table[1,A,False]=[-3,7,8,12,5,10]
        self.engine.table[2,A,True]=[-2]*6
        a=self.ask()
        self.assertEqual(a['cost']['second'],2)
        self.assertEqual(result(a),result(self.ask('all')))
        v={x['sheet']:x for x in a['answers'][0]['records']}
        self.assertEqual(v[self.a.key]['site'],1)
        self.assertEqual(v[self.b.key]['decision'],'below')
        self.assertEqual(v[self.b.key]['checked'],0)
        self.assertNotEqual(result(a),result(self.ask('yeslast')))
        self.assertNotEqual(result(a),result(self.ask('yesfirst')))

    def test_equality_requires_another_read(self):
        self.engine.table[1,A,True]=[5,3,1,0,-3,-3]
        self.engine.table[1,A,False]=[3,5,-4,-3,3,2]
        a=self.ask()
        v={x['sheet']:x for x in a['answers'][0]['records']}
        self.assertEqual((v[self.a.key]['decision'],v[self.a.key]['checked']),('tie',2))
        self.assertEqual(a['answers'][0]['ranked'],[self.b.key])
        self.assertEqual(result(a),result(self.ask('all')))

    def test_multi_question_replay(self):
        self.assertEqual(price(self.db,[A,B])['mandatory_padded'],24)
        r=self.ask(questions=[A,B])
        with Store(self.f,readonly=True)as db:
            other=search(db,[B,A],limit=0)
            self.assertEqual(other['cost']['actual'],0)
            self.assertEqual(other['cost']['visual_blocks'],0)
            self.assertEqual(other['answers'][::-1],r['answers'])
            self.assertEqual(price(db,[A,B])['mandatory_padded'],0)
            self.assertEqual(price(db,[C],'yeslast')['mandatory_padded'],12)
            self.assertEqual(price(db,[A],'all')['mandatory_padded'],12)

    def test_interrupted(self):
        self.engine.fail=2
        with self.assertRaises(OSError):
            self.ask()
        self.assertEqual(price(self.db,[A])['mandatory_padded'],6)
        r=self.ask()
        self.assertEqual(r['cost']['reused'],6)
        self.assertEqual(r['cost']['actual'],8)
        self.assertEqual(result(r),result(self.ask('all')))

    def test_wave_budget(self):
        r=self.ask(limit=11)
        self.assertEqual(r['cost']['actual'],0)
        self.assertFalse(r['answers'])
        self.assertEqual(self.ask(limit=12)['status'],'incomplete')
        s=self.ask(limit=6)
        self.assertEqual(s['status'],'complete')
        self.assertEqual(s['cost']['actual'],2)
        self.assertEqual(self.ask(limit=0)['status'],'complete')

    def test_reordered_three_asks(self):
        for perm in itertools.permutations(EXAMPLES):
            self.assertEqual(result(self.ask(questions=perm)),result(self.ask('all',questions=perm)))
        with self.assertRaises(ValueError):
            self.engine.revision=signature('changed')
            self.ask()

    def test_immutable(self):
        k=signature('x')
        self.db.put([(k,[2.,3.,99])])
        for row in ([1.,float('nan'),4],[1.,2.,True],[False,2.,4],[1.,2.,-7]):
            with self.assertRaises(ValueError):
                self.db.put([(signature(str(row)),row)])
        with self.assertRaises(ValueError):
            self.db.put([(signature('new'),[4.,7.,2]),(k,[3.,6.,99])])
        self.assertIsNone(self.db.fetch(signature('new')))
        self.db.db.execute("UPDATE receipts SET payload='[]'")
        self.db.db.commit()
        with self.assertRaises(ValueError):
            self.db.fetch(k)

    def test_digest_and_timeline(self):
        self.db.db.execute("UPDATE clips SET checksum='changed'")
        self.db.db.commit()
        with self.assertRaises(ValueError):
            self.ask()
        self.db.db.execute("UPDATE clips SET clock='{}'")
        self.db.db.commit()
        with self.assertRaises(ValueError):
            self.db.clips()

    def test_random_counterexamples(self):
        rng=random.Random(18)
        for i in range(80):
            q='测试'+str(i)
            for s in (1,2):
                for b in (False,True):
                    self.engine.table[s,q,b]=[rng.randint(-5,5)for j in range(6)]
            self.assertEqual(result(self.ask(questions=[q])),result(self.ask('all',questions=[q])))

    def test_cli_replay(self):
        cap=io.StringIO()
        with redirect_stdout(cap):
            self.assertEqual(main(['find',str(self.f),'-q',A]),3)
        self.assertEqual(json.loads(cap.getvalue())['status'],'incomplete')
        self.ask()
        with redirect_stdout(io.StringIO()):
            for cmd in ('price','find'):
                self.assertEqual(main([cmd,str(self.f),'-q',A]),0)
        with self.assertRaises(sqlite3.OperationalError):
            Store(self.root/'missing.db',readonly=True)
