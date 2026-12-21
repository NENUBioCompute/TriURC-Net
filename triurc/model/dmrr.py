"""Disease-aware multi-scale regional representation (DMRR)."""
import torch
from .rucc import regional_confidence
from torch import nn
import torch.nn.functional as F


class DMRR(nn.Module):
    def __init__(self, assignment, prior, dim=32):
        super().__init__()
        group = torch.as_tensor(assignment, dtype=torch.long)
        self.register_buffer("group", group)
        self.register_buffer("anatomy", F.one_hot(group, 7).float())
        self.register_buffer("roi_prior", torch.as_tensor(prior, dtype=torch.float32))

        self.deep = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, dim), nn.GELU())
        self.clinical = nn.Sequential(nn.Linear(8, dim), nn.GELU())
        self.task = nn.Parameter(torch.randn(4, dim) * 0.2)
        self.pattern = nn.Linear(2, dim)
        self.regional = nn.ModuleList(nn.Linear(22, dim) for _ in range(2))
        self.position = nn.Parameter(torch.randn(2, 90, dim) * 0.06)
        self.attention = nn.Linear(dim, dim, bias=False)
        self.scales = nn.Linear(dim, 3)
        self.measured = nn.ModuleList(
            nn.Sequential(nn.Linear(405, dim), nn.LayerNorm(dim)) for _ in range(2)
        )
        self.region_linear = nn.Parameter(torch.zeros(4, 2, 405))

        self.sqrt_dim = dim**0.5

    def forward(self, cached, table, present, compact, subregions, context):
        """Build task queries and [batch, modality, region, 32] measured tokens."""
        deep, clinical = self.deep(cached), self.clinical(table)
        q = (
            self.task[None]
            + self.pattern(present.float())[:, None]
            + clinical[:, None]
            + 0.25 * context(deep)[:, None]
        )
        raw = torch.cat(
            (compact[..., :360].reshape(-1, 2, 4, 90).transpose(-1, -2), subregions), -1
        )
        tokens = (
            torch.stack([layer(raw[:, m]) for m, layer in enumerate(self.regional)], 1)
            + self.position
        ) * present[:, :, None, None]
        att = torch.einsum("btd,bmrd->btmr", q, self.attention(tokens)) / self.sqrt_dim
        gain = (0.35 * att.tanh()).exp()

        return deep, clinical, q, tokens, gain

    def pool(self, compact, present, mean, risk, gain, q):
        """Keep measured values intact. Read out 180 ROI, 14 group and 7 shared features."""
        visible = present[:, None, :, None]
        values = torch.where(visible, compact[:, None, :, :90], mean)
        trust = regional_confidence(visible, risk)
        gate = gain * self.roi_prior[None, :, :, :90] * trust
        pooled = ((values * gate) @ self.anatomy) / (gate @ self.anatomy).clamp_min(1e-6)
        network = pooled * ((gate @ self.anatomy) / self.anatomy.sum(0))
        local_roi = (values + 0.2 * pooled[..., self.group]) * gate
        views = [
            local_roi.flatten(2) / 180**0.5,
            network.flatten(2) / 14**0.5,
            network.mean(2) / 7**0.5,
        ]
        scales = 3 * self.scales(q).softmax(-1)
        graph_x = (
            torch.cat([v * scales[:, :, i, None] for i, v in enumerate(views)], -1)
            * (201 / 3) ** 0.5
        )
        roi = compact[:, None] * self.roi_prior[None]
        roi = torch.cat((roi[..., :90] * gain, roi[..., 90:]), -1)

        return roi, graph_x, trust

    def measured_stream(self, roi, present):
        visible = present[:, None, :, None]
        measured = torch.stack([layer(roi[:, :, m]) for m, layer in enumerate(self.measured)], 2)
        measured = (measured * visible).sum(2) / present.sum(1)[:, None, None].clamp_min(1)
        direct = (roi * self.region_linear[None] * visible).sum((2, 3)) / 405**0.5
        return measured, direct
