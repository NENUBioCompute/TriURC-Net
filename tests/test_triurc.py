"""Data-free tests for the research model. Run with unittest on CPU."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from triurc.data.cohort import Cohort, validate_split
from triurc.data.fold import Fold
from triurc.model import TriURCNet
from triurc.model.residual import propagate
from triurc.training.finetune import hidden_views, clip_order
from triurc.training.loss import nll, objective


def synthetic():
    rng = np.random.default_rng(3)
    n = 80
    mask = np.ones((n, 2), dtype=bool)
    mask[0::4, 0] = False
    mask[1::4, 1] = False
    subject = np.arange(n) // 2
    splits = {}
    for i in range(1, 6):
        test = (subject % 5) == i - 1
        val = (subject % 5) == i % 5
        splits[i] = tuple(np.where(m)[0] for m in (~(test | val), val, test))

    def rand(*shape):
        return rng.standard_normal((n, *shape), dtype=np.float32)

    return Cohort(
        rand(2, 90, 11),
        rand(2, 1620),
        rand(4),
        mask,
        subject,
        ((subject // 5 + np.arange(n) % 2) % 5),
        np.eye(7, dtype=np.float32)[np.arange(90) % 7],
        splits,
        "fixture",
    )


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        cls.data = synthetic()
        cls.data.validate()
        cls.fold = Fold(cls.data, 1, torch.device("cpu"), 16)
        cls.model = TriURCNet(**cls.fold.setup).eval()
        cls.bank = cls.fold.bank(cls.model)

    def test_subject_leakage(self):
        with self.assertRaises(ValueError):
            validate_split([np.array([0]), np.array([1]), np.array([2])], np.array([2, 2, 3]))

    def test_donor_isolation(self):
        f = self.fold
        groups = f.data.groups
        for idx, _, valid in f.local:
            subjects = groups[f.pairs[idx]]
            self.assertFalse(((subjects == groups[:, None, None, None]) & valid).any())
            ordered = subjects.masked_fill(~valid, -1).sort(dim=-1).values
            self.assertFalse(
                ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any()
            )

    def test_no_support(self):
        z = torch.zeros(2, 4, 7, 8)
        out = propagate(
            (z.long(), z, z.bool()),
            torch.randn(1, 90),
            torch.arange(90) % 7,
            z,
            torch.zeros(4, 7, 2),
        )
        for field in out:
            self.assertEqual(field.abs().sum().item(), 0)

    @torch.no_grad()
    def test_prompt_and_shapes(self):
        f = self.fold
        rows = torch.arange(4)
        present = f.data.real[rows]
        args = f.args(rows, present, self.bank)
        x, mask, c, fields, _, _, _, refs, bank, _ = args
        _, latent, rho = self.model.rpvc(x, mask, c, fields, bank, *refs, 3)
        self.assertEqual(latent.shape, (4, 2, 90, 32))
        self.assertEqual(latent[present].abs().sum().item(), 0)
        self.assertTrue((latent[~present].abs().sum((-1, -2)) > 0).all())
        self.assertTrue((rho[present] == 1).all())
        out = self.model(*args)
        self.assertEqual(out.logit.shape, (4, 4))
        self.assertEqual(out.mean.shape, (4, 4, 2, 90))
        self.assertTrue((out.trust[:, 0][present] == 1).all())
        self.assertTrue((out.trust[:, 0][~present] <= 0.8).all())
        torch.testing.assert_close(out.mix.sum(-1), torch.ones(4, 4))
        self.assertEqual(sum(p.numel() for p in clip_order(self.model)), 234362)

    @torch.no_grad()
    def test_masked_target_cannot_change_logits(self):
        f = self.fold
        r = torch.tensor([2, 3])
        visible = torch.tensor([[True, False], [False, True]])
        original = f.args(r, visible, self.bank)
        changed = list(original)
        for j in (0, 5, 6):
            changed[j] = changed[j].clone()
            changed[j][~visible] = 71
        torch.testing.assert_close(self.model(*original).logit, self.model(*changed).logit)

    def test_cndh(self):
        out = SimpleNamespace(
            mean=torch.ones(2, 4, 2, 90),
            logvar=torch.zeros(2, 4, 2, 90),
            logit=torch.zeros(2, 4),
            graph=torch.zeros(2, 4),
        )
        y = torch.zeros(2, 4)
        y[0, 0] = float("nan")
        h = torch.tensor([[True, False], [False, True]])
        target = torch.zeros(2, 2, 90)
        loss, c, g, n, d = objective(out, y, torch.ones(2, 4), h, target, torch.ones(2, 4))
        torch.testing.assert_close(n, torch.tensor(0.5))
        torch.testing.assert_close(d, torch.tensor(0.5))
        torch.testing.assert_close(loss, c + 0.18 * g + 0.2 * n + 0.2 * d)
        self.assertEqual(nll(out, target, torch.zeros_like(h), y).item(), 0)
        visible, h = hidden_views(self.fold.data.real, torch.Generator().manual_seed(1))
        self.assertTrue(visible.any(1).all())
        self.assertFalse((h.any(1) & ~self.fold.data.real.all(1)).any())


if __name__ == "__main__":
    unittest.main()
