"""Build query inputs with training-only references. Replay uses the checkpoint prior."""
import numpy as np
import torch
from ..compat import strict_zip
from ..model.cthg import Neighbors
from .graph import FoldData, encode_bank
from .features import normalized_views, standardize, table_view, importance
from .donors import candidates, fit_mapping


class Fold:
    def __init__(self, cohort, index, device, batch, setup=None):
        train, va, te = cohort.splits[index]
        self.index = index
        self.validation = torch.as_tensor(va, device=device)
        self.test = te
        subject = cohort.subject
        membership = cohort.membership
        image, clinical, real, fine = cohort.image, cohort.clinical, cohort.available, cohort.fine
        labels = cohort.labels
        group = membership.argmax(1)
        self.data = FoldData(image, clinical, real, cohort.diagnosis, subject, train, device, 4)
        self.labels = torch.as_tensor(labels, device=device, dtype=torch.float32)
        self.assignment = group.tolist()
        self.batch = batch

        compact = normalized_views(image, real, train)
        tab = table_view(clinical, train).astype(np.float32)
        fine = standardize(fine, real, train, 0.025)
        if setup is None:
            prior = importance([compact, fine], real, labels, train, membership)[0]
        else:
            prior = np.asarray(setup["prior"], dtype=np.float32)
            np.testing.assert_array_equal(setup["assignment"], group)
        refs = train[real[train].all(1)]
        if setup is None:
            self.ridge = [fit_mapping(compact, tab, subject, refs, m) for m in range(2)]
            self.risk = np.stack([r.mse for r in self.ridge])
            self.residual = [
                torch.as_tensor(r.residual, device=device, dtype=torch.float32) for r in self.ridge
            ]
        self.compact, self.table, self.fine = [
            torch.as_tensor(a, device=device, dtype=torch.float32)
            for a in (
                compact,
                tab,
                fine.reshape(len(fine), 2, 3, 3, 90, 2)
                .transpose(0, 1, 4, 2, 3, 5)
                .reshape(len(fine), 2, 90, 18),
            )
        ]

        self.pairs = torch.as_tensor(refs, device=device)
        self.local = candidates(
            self.compact,
            self.table,
            self.data.groups,
            self.pairs,
            torch.as_tensor(membership, device=device).bool(),
            torch.as_tensor(prior, device=device),
            k=24,
        )
        self.refs = self.prepare_backbone_references()
        if setup is None:
            self.setup = dict(
                assignment=self.assignment,
                prior=prior.tolist(),
                initial_mse=self.risk.tolist(),
                n_train=len(train),
                n_pairs=len(refs),
            )
            self.adjust = self.compact.new_zeros(len(subject), 2, 90)
        else:
            self.setup = setup

    def prepare_backbone_references(self):
        d = self.data
        groups = [[] for _ in range(5)]
        for rows in torch.arange(len(d.x), device=d.device).split(192):
            same, cross = d.lookup(
                rows, d.real[rows], d.mask[rows], d.real[d.train], d.mask[d.train], True
            )
            for elements, ref in strict_zip(groups, (*same, *cross)):
                elements.append(ref)
        return [Neighbors(*(torch.cat(a) for a in strict_zip(*ref))) for ref in groups]

    def bank(self, model):
        d = self.data
        return encode_bank(model.rpvc, d, d.real, d.mask, self.batch)

    def args(self, rows, present, bank):
        d = self.data
        refs = [Neighbors(r.index[rows], r.weight[rows]) for r in self.refs]
        same = [Neighbors(r.index, r.weight * present[:, m, None]) for m, r in enumerate(refs[:2])]
        local = [tuple(a[rows] for a in entries) for entries in self.local]
        return (
            d.x[rows] * present[:, :, None, None],
            present,
            d.c[rows],
            d.mask[rows],
            self.table[rows],
            self.compact[rows] * present[..., None],
            self.fine[rows] * present[:, :, None, None],
            (same, refs[2:]),
            bank,
            local,
        )

    @torch.no_grad()
    def encode(self, model, rows, present, bank):
        model.eval()
        out = []
        for r in rows.split(self.batch):
            x, mask, c, fields, _, _, _, refs, _, _ = self.args(r, present[r], bank)
            out.append(model.rpvc(x, mask, c, fields, bank, *refs, 3)[0])
        return torch.cat(out)

    @torch.no_grad()
    def teacher_views(self, model, va):
        """Only training and validation queries, never test scores. Cache frozen inputs."""
        d = self.data
        bank = self.bank(model)
        views = d.x.new_zeros(len(d.x), 3, 64)
        rows = torch.cat([d.train, va])
        views[rows, 0] = self.encode(model, rows, d.real, bank)
        for m in range(2):
            visible = d.real.clone()
            visible[self.pairs, m] = False
            views[self.pairs, m + 1] = self.encode(model, self.pairs, visible, bank)
        return views

    def support(self, r):
        i = self.which[r]
        if (i < 0).any():
            raise ValueError("Cross-fitted support is restricted to training rows")
        return self.duals[i], self.offsets[i]
