"""Invariants that tie the manuscript to the implementation."""
import unittest
import torch
from test_triurc import synthetic
from triurc.data.fold import Fold
from triurc.model import TriURCNet, CTHGLayer
from triurc.model.rucc import regional_confidence


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(81)
        cls.fold = Fold(synthetic(), 1, torch.device("cpu"), 16)
        cls.model = TriURCNet(**cls.fold.setup).eval()

    def test_region_gate(self):
        s = torch.tensor([-4., -1., 0., 3.], requires_grad=True)
        reliable = regional_confidence(torch.tensor([False, False, True, False]), s)
        self.assertFalse(reliable.requires_grad)
        torch.testing.assert_close(reliable, torch.tensor([.8, .53994352, 1., .16262786]))

    def test_complete_visits_preserve_measurements(self):
        f = self.fold
        compact = f.compact[[2, 3]]
        present = torch.ones(2, 2, dtype=torch.bool)
        gain = torch.ones(2, 4, 2, 90)
        q = torch.zeros(2, 4, 32)
        mean = torch.randn_like(gain)
        def pool(mu):
            return self.model.dmrr.pool(compact, present, mu, mu, gain, q)[1]
        torch.testing.assert_close(pool(mean), pool(mean + 5))
        present[0, 1] = False
        self.assertFalse(torch.equal(pool(mean)[0], pool(mean + 5)[0]))

    @torch.no_grad()
    def test_virtual_slots_change_between_passes(self):
        self.assertEqual(CTHGLayer.semantics, ("CHE", "IIHE", "CICHE"))
        f, model = self.fold, self.model
        rows = torch.arange(4)
        real = f.data.real[rows]
        args = f.args(rows, real, f.bank(model))
        records = []
        def capture(module, args):
            records.append(args)
        hooks = [layer.register_forward_pre_hook(capture)
                 for layer in (model.rpvc.observed, model.rpvc.augmented)]
        try:
            model(*args)
        finally:
            for hook in hooks:
                hook.remove()
        observed, augmented = records
        torch.testing.assert_close(observed[2][:, :2], real)
        self.assertTrue(augmented[2].all())
        for m in range(2):
            missing = ~real[:, m]
            torch.testing.assert_close(augmented[5][m][1][missing], observed[6][m][1][missing])
            self.assertTrue((augmented[3][missing, m] < 1).all())

    @torch.no_grad()
    def test_same_roi_query_gain_for_missing_side(self):
        f = self.fold
        rows = torch.arange(4)
        present = f.data.real[rows]
        *_, gain = self.model.dmrr(torch.zeros(4, 64), f.table[rows], present,
                                   f.compact[rows], f.fine[rows], self.model.context)
        self.assertTrue((gain.transpose(1,2)[~present] == 1).all())

