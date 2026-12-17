"""Offline paired evaluation. The optional adapter checks use CPU only."""

import json
import unittest

from pose_eval import COUNTS, score

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class PairedTests(unittest.TestCase):
    def test_pairing_and_missing_answers(self):
        columns = ["count", "target", "base", "joint"]
        rows = [[3, "UD", "UU", "UD"], [2, "DD", "DD", "-D"]]
        result = score(dict(columns=columns, rows=rows))
        self.assertEqual(result["joint"], dict(n=5, both=3, opposite=3, opposite_both=3,
                                               missing=2, gained=3, lost=2, changed=0))
        self.assertEqual(result["base"]["changed"], 5)
        for bad in [[0, "UU", "UU", "UU"], [1, "--", "DD", "UD"], [1, "DU", "UD"]]:
            with self.assertRaises(ValueError):
                score(dict(columns=columns, rows=[bad]))

    def test_published_counts(self):
        tables = json.loads(COUNTS.read_bytes())
        self.assertEqual(len(tables), 4)
        for t in tables:
            s = score(t)
            self.assertEqual((s["base"]["n"], s["base"]["opposite"]), (32, 16))
            if t["view"] == "tool":
                self.assertEqual((s["base"]["both"], s["joint"]["both"]), (8, 8))
                continue
            self.assertEqual(s["base"]["both"], 9)
            self.assertEqual(s["pair_joint"]["missing"], 64)
            for method in ["geometry", "project", "joint"]:
                r = s[method]
                self.assertEqual((r["both"], r["opposite_both"], r["gained"], r["lost"]),
                                 (28, 13, 19, 0))
            for row in t["rows"]:
                p = dict(zip(t["columns"], row, strict=True))
                self.assertEqual(p["geometry"] == p["target"], p["joint"] == p["target"])
            self.assertEqual(s["rgb_swap"]["changed"], 0)
            self.assertEqual(s["reversed"]["both"], 0)
            self.assertEqual(s["reversed"]["changed"], {1217: 64, 1218: 61}[t["seed"]])


@unittest.skipIf(torch is None, "Install PyTorch for the optional adapter checks")
class AdapterTests(unittest.TestCase):
    def test_reference_and_mask(self):
        from pose_adapter import direction_track
        wrist, shoulder = torch.tensor([0.5, 0.8, 0.]), torch.tensor([0.1, 0.6, 0.])
        valid = torch.tensor([True, True, False])
        screen = direction_track(wrist, shoulder, valid, 0.5, relative=False)
        body = direction_track(wrist, shoulder, valid, 0.5, relative=True)
        torch.testing.assert_close(screen[:, 0], torch.tensor([-0.3, 0.3, 0.]))
        torch.testing.assert_close(body[:, 0], torch.tensor([0.2, -0.2, 0.]))
        self.assertEqual(body[-1].tolist(), [0., 0.])

    def test_order_and_frozen_encoder(self):
        from pose_adapter import Odd, SlotProject
        torch.manual_seed(1)
        net = Odd()
        x = torch.randn(3, 4, 2)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 1680)
        self.assertGreater(net(x).abs().max().item(), 0)
        torch.testing.assert_close(net(x), -net(x.flip(1)))
        steady = x[:, :1].expand_as(x)
        torch.testing.assert_close(net(steady), torch.zeros(3, 32))
        adapter = SlotProject(16, net.state_dict())
        slots = adapter(x)
        self.assertEqual(tuple(slots.shape), (3, 8, 16))
        self.assertEqual(slots.count_nonzero().item(), 0)
        slots.sum().backward()
        self.assertGreater(adapter.project.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(not p.requires_grad for p in adapter.encoder.parameters()))

    def test_response_shift_and_full_vocabulary(self):
        from pose_adapter import short_answer_batch, short_answer_loss
        ids, y = short_answer_batch(torch.tensor([[8, 9]]), torch.tensor([2]),
                                    begin=1, end=3, stop=4)
        self.assertEqual(ids.tolist(), [[8, 9, 1, 2, 3]])
        self.assertEqual(y.tolist(), [[1, 2, 3, 4]])
        hidden = torch.zeros(1, 5, 10, requires_grad=True)
        loss = short_answer_loss(hidden, torch.nn.Identity(), y)
        loss.backward()
        self.assertEqual(hidden.grad[:, 0].count_nonzero().item(), 0)
        self.assertEqual(hidden.grad[0, 1:].argmin(-1).tolist(), y[0].tolist())
        self.assertTrue((hidden.grad[0, 1:, 8] > 0).all())
