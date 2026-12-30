import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock

from visual_bank import Layout, Block, VisualBank, store_bytes, tensor
from glm_visual_bank import layout_for, prompt_text

def sig(x):
    return hashlib.sha256(x.encode()).hexdigest()


class BankTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / 'bank #1.sqlite'
        self.db = VisualBank(self.file)
        self.key = Layout(sig('producer'), 112, (sig('a'), sig('b')))
        self.data = bytes(2 * 16 * 4096 * 2)
        self.obj = Block(self.key, 'bf16', self.data)

    def test_order(self):
        self.assertTrue(self.db.put(self.obj))
        other = Layout(self.key.producer, 112, self.key.pixels[::-1])
        self.assertIsNone(self.db.get(other))
        self.assertEqual(self.obj, self.db.get(self.key))
        self.assertEqual(self.key.shape, (2, 16, 4096))

    def test_model_and_side(self):
        self.db.put(self.obj)
        for k in [Layout(sig('new'), 112, self.key.pixels),
                  Layout(self.key.producer, 224, self.key.pixels),
                  Layout(self.key.producer, 112, self.key.pixels[:1])]:
            self.assertIsNone(self.db.get(k))

    def test_read_only(self):
        self.db.put(self.obj)
        r = VisualBank(self.file, read_only=True)
        self.assertEqual(self.obj, r.get(self.key))
        with self.assertRaises(PermissionError):
            r.put(self.obj)

    def test_missing_db(self):
        db = VisualBank(self.file.with_suffix('.missing'), read_only=True)
        with self.assertRaises(sqlite3.OperationalError):
            db.get(self.key)

    def test_replay(self):
        self.assertIsNone(self.db.get(self.key))
        self.assertTrue(self.db.put(self.obj))
        self.assertFalse(self.db.put(self.obj))
        self.assertEqual(self.db.stats(), {'bf16': {'batches': 1, 'payload_bytes': len(self.data)}})

    def test_competing_values(self):
        self.db.put(self.obj)
        with self.assertRaisesRegex(ValueError, 'different'):
            self.db.put(Block(self.key, 'bf16', b'1' + self.data[1:]))
        self.assertEqual(self.db.get(self.key), self.obj)

    def test_retroactive_damage(self):
        self.db.put(self.obj)
        for field, val in [('value', b'x' + self.data[1:]), ('checksum', sig('z')), ('layout', '[]')]:
            db = sqlite3.connect(self.file)
            try:
                db.execute('BEGIN')
                db.execute('UPDATE token_block SET ' + field + '=?', (val,))
                db.commit()
            finally:
                db.close()
            with self.assertRaises(ValueError):
                self.db.get(self.key)
            with self.assertRaises(ValueError):
                self.db.put(self.obj)
            db = sqlite3.connect(self.file)
            try:
                db.execute('DELETE FROM token_block')
                db.commit()
            finally:
                db.close()
            self.db.put(self.obj)

    def test_shape(self):
        for prod, dim, ids in [('na', 112, self.key.pixels), (self.key.producer, 225, self.key.pixels),
                               (self.key.producer, 112.0, self.key.pixels), (sig('m'), 224, ()),
                               (sig('x'), 112, ['id']), (sig('x'), 224, ('a',)),
                               (sig('z'), 112, self.key.pixels*9)]:
            with self.assertRaises(ValueError):
                Layout(prod, dim, ids)
        with self.assertRaises(ValueError):
            Block(self.key, 'bf16', self.data[:-1])
        with self.assertRaises(ValueError):
            Block(self.key, 'bf16', bytearray(self.data))
        with self.assertRaises(ValueError):
            self.db.get(self.key, 'fp16')

    def test_codecs_separate(self):
        self.db.put(self.obj)
        self.assertIsNone(self.db.get(self.key, 'int8'))
        other = Block(self.key, 'int8', bytes(2 * 16 * 4100))
        self.db.put(other)
        self.assertEqual(len(self.db.stats()), 2)
        self.assertEqual(self.db.get(self.key, 'int8'), other)
        self.assertEqual(self.db.get(self.key), self.obj)

    def test_image_keys(self):
        from PIL import Image
        x = Image.new('RGB', (224, 224), 'red')
        v = layout_for(self.key.producer, 224, [x])
        self.assertEqual(v.tokens, 64)
        self.assertEqual(v.pixels[0], hashlib.sha256(x.tobytes()).hexdigest())
        with self.assertRaises(ValueError):
            layout_for(self.key.producer, 112, [x])
        with self.assertRaises(ValueError):
            layout_for(self.key.producer, 224, [x.convert('L')])

    def test_prompt(self):
        p = Mock()
        p.apply_chat_template.return_value = 'ok'
        self.assertEqual(prompt_text(p, '碰到头了吗？', False), 'ok<|begin_of_box|>')
        m, = p.apply_chat_template.call_args.args
        self.assertEqual(m[0]['content'][0], {'type': 'image'})
        self.assertIn('A=是。B=否', m[0]['content'][1]['text'])
        prompt_text(p, '碰到头了吗？', True)
        self.assertIn('A=否。B=是', p.apply_chat_template.call_args.args[0][0]['content'][1]['text'])
        self.assertFalse(p.apply_chat_template.call_args.kwargs['enable_thinking'])
        for q in ['', ' ', 100, 'a'*257, '<|x|>']:
            with self.assertRaises(ValueError):
                prompt_text(p, q, False)


class Codecs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest('optional Torch package missing')
        cls.torch = torch

    def setUp(self):
        self.key = Layout(sig('model'), 112, (sig('a'),))
        self.x = self.torch.linspace(-1, 1, 16*4096).reshape(self.key.shape).to(self.torch.bfloat16)
        self.x[:, 3] = 0

    def test_identity(self):
        block = store_bytes(self.key, self.x)
        self.assertTrue(self.torch.equal(tensor(block), self.x))
        restored = tensor(block)
        restored.zero_()
        self.assertTrue(self.torch.equal(tensor(block), self.x))

    def test_approximate(self):
        block = store_bytes(self.key, self.x, 'int8')
        value = tensor(block)
        self.assertEqual(len(block.data), 16*4100)
        self.assertLessEqual(float((value.float()-self.x.float()).abs().max()), .008)
        self.assertTrue(self.torch.equal(value[:, 3], self.x[:, 3]))

    def test_nonfinite(self):
        a = self.x.clone()
        a[0, 0, 0] = float('inf')
        for codec in ('int8', 'bf16'):
            with self.assertRaises(ValueError):
                store_bytes(self.key, a, codec)
        with self.assertRaises(ValueError):
            store_bytes(self.key, self.x.float())
        with self.assertRaises(ValueError):
            store_bytes(self.key, self.x[:, :5])
        with self.assertRaises(ValueError):
            tensor(Block(self.key, 'int8', bytes(16 * 4100)))
        with self.assertRaises(ValueError):
            tensor(Block(self.key, 'bf16', bytes([255])*16*8192))


if __name__ == '__main__':
    unittest.main()
