"""Four-stream support kernels, residual classifiers and task mixing."""
import torch
from torch import nn
import torch.nn.functional as F


def similarity(q, k, regional=False):
    """B x T x D queries, T x N x D supports. All query paths differentiable."""
    prod = q.transpose(0, 1) @ k.transpose(1, 2) / q.size(-1)
    d2 = (q.square().mean(-1).T[:, :, None] + k.square().mean(-1)[:, None] - 2 * prod).clamp_min(0)
    return (
        0.4 * prod + 0.6 * torch.exp(-d2 / 1.8)
        if regional
        else 0.45 * prod + 0.55 * torch.exp(-d2 / 2)
    ).transpose(0, 1)


class KernelHead(nn.Module):
    """Linear and radial evidence against learned prototypes."""

    def __init__(self, dim, prototypes=12):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(4, prototypes, dim) * 0.4)
        self.linear = nn.Parameter(torch.randn(4, dim) / dim**0.5)
        self.radial = nn.Parameter(torch.zeros(4, prototypes))

    def forward(self, x):
        similarity = (-(x[:, :, None] - self.centers).square().mean(-1) / 2).exp()
        return (x * self.linear).sum(-1) + (similarity * self.radial).sum(-1)


class EvidenceFusion(nn.Module):
    def __init__(self, n_train, dim=32, dropout=0.15):
        super().__init__()
        self.graph = nn.Sequential(nn.Linear(201, dim), nn.LayerNorm(dim), nn.GELU())
        self.readout = nn.ModuleList(KernelHead(dim) for _ in range(4))
        self.kernel_weight = nn.Parameter(
            torch.tensor([0.3264, 0.0816, 0.392, 0.20]).log().repeat(4, 1)
        )
        self.kernel_gate = nn.Linear(dim, 4, bias=False)
        nn.init.zeros_(self.kernel_gate.weight)
        self.task_mix = nn.Parameter(torch.eye(4) * 2.0)
        self.bias = nn.Parameter(torch.zeros(4))
        self.dropout = nn.Dropout(dropout)
        for name, shape in dict(
            anchor_deep=(4, n_train, 64),
            anchor_tab=(4, n_train, 8),
            anchor_roi=(2, 4, n_train, 405),
            anchor_graph=(4, n_train, 201),
            real=(n_train, 2),
            dual=(4, n_train),
            offset=(4,),
            center=(64,),
        ).items():
            self.register_buffer(name, torch.zeros(shape))
        self.register_buffer("std", torch.ones(64))
        self.stream_scale = nn.Parameter(torch.ones(4, 4))

    def kernel(self, z, table, roi, graph, present):
        m = (
            sum(
                similarity(roi[:, :, i], self.anchor_roi[i], True)
                * present[:, None, i, None]
                * self.real[:, i]
                for i in range(2)
            )
            / 2
        )
        return torch.stack(
            (
                similarity(z, self.anchor_deep),
                similarity(table, self.anchor_tab),
                m,
                similarity(graph, self.anchor_graph),
            ),
            -1,
        )

    def features(self, cached, table, roi, graph_x):
        z = ((cached - self.center) / self.std).clamp(-7, 7)[:, None].expand(-1, 4, -1)
        tab = table[:, None].expand(-1, 4, -1)

        return z, tab, roi, graph_x

    def evidence(self, views, present, support):
        """Use held-out coefficients during training and all training supports at inference."""
        z, tab, roi, graph_x = views
        dual, offset = (self.dual[None], self.offset) if support is None else support
        evidence = (self.kernel(z, tab, roi, graph_x, present) * dual[..., None]).sum(
            2
        ) * self.stream_scale
        return evidence, offset

    def forward(self, basis, graph_x, q, deep, clinical, measured, direct, graph_aux):
        evidence, offset = basis
        graph = self.graph(graph_x)
        streams = (
            deep[:, None].expand_as(graph),
            clinical[:, None].expand_as(graph),
            measured,
            graph,
        )
        correction = torch.stack(
            [head(self.dropout(t)) for head, t in zip(self.readout, streams)], -1
        )
        scores = evidence + 0.3 * (correction + F.pad(direct[..., None], (2, 1)))
        graph_logit = graph_aux(graph).squeeze(-1) + correction[..., 3]
        scores = scores + F.pad(0.12 * graph_logit[..., None], (3, 0))
        mixture = (self.kernel_weight[None] + 0.25 * self.kernel_gate(q).tanh()).softmax(-1)
        logits = (mixture * scores).sum(-1) + self.bias + offset

        return logits @ self.task_mix.softmax(-1).T, graph_logit, mixture
