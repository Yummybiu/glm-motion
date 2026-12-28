from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from glm_layer_hooks import exchange_after, pooled_states
from token_exchange import exchange


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class LayerHookTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        mock = lambda: torch.nn.Identity().eval()
        self.v = SimpleNamespace(blocks=[mock() for _ in range(24)], merger=mock())
        self.l = SimpleNamespace(layers=[mock() for _ in range(40)])
        self.model = SimpleNamespace(training=False, model=SimpleNamespace(
            visual=self.v, language_model=self.l))
        self.mask = torch.zeros((2, 200), dtype=torch.bool)
        for i in [1, 66, 131]:
            self.mask[:, i:i+64] = True

    def test_components(self):
        t = self.t
        vt = t.arange(2 * 3 * 256 * 2).reshape(1536, 2)
        mt = t.arange(2 * 3 * 64 * 4).reshape(384, 4)
        lt = t.arange(2 * 200 * 4).reshape(2, 200, 4)
        with pooled_states(self.model, self.mask) as result:
            for layer in self.v.blocks:
                layer(vt)
            self.v.merger(mt)
            for layer in self.l.layers:
                layer(lt)
        self.assertEqual(len(result), 17)
        t.testing.assert_close(result["v18"], vt.float().reshape(2, 3, 256, 2).mean(2))
        t.testing.assert_close(result["conv"], result["merge"])
        t.testing.assert_close(result["l10"], lt[self.mask].float().reshape(2, 3, 64, 4).mean(2))
        t.testing.assert_close(result["end20"], lt[:, -1].float())
        self.assertFalse(self.v.merger._forward_hooks)
        self.assertFalse(self.v.merger._forward_pre_hooks)

    def test_failure_also_removes_hooks(self):
        with self.assertRaises(RuntimeError):
            with pooled_states(self.model, self.mask):
                raise RuntimeError("interrupted")
        self.assertFalse(self.l.layers[9]._forward_hooks)
        self.mask[:, 1] = False
        self.mask[:, 195] = True
        with self.assertRaises(ValueError):
            with pooled_states(self.model, self.mask):
                pass

    def test_exchange_matches_numpy(self):
        t = self.t
        idx = t.tensor([[0, 1], [1, 3]])
        layer = self.l.layers[9]
        x = t.arange(80).reshape(4, 5, 4)
        with exchange_after(layer, idx):
            output = layer(x)
        np.testing.assert_equal(output.numpy(), exchange(x.numpy(), idx.numpy()))
        self.assertTrue(t.equal(layer(x), x))
        with self.assertRaises(ValueError):
            with exchange_after(layer, idx):
                layer(x[:2])
        self.assertFalse(layer._forward_hooks)
        with self.assertRaises(ValueError):
            with exchange_after(layer, t.tensor([[1, 1]])):
                pass


if __name__ == "__main__":
    unittest.main()
