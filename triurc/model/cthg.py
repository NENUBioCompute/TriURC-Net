"""Directed, visit-centered heterogeneous hypergraphs with training-only references."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Neighbors(NamedTuple):
    index: torch.Tensor
    weight: torch.Tensor


def neighbors(scores, available, k, groups, depth):
    values, index = scores.masked_fill(~available, -torch.inf).topk(depth)
    subjects = groups[index]
    repeated = (subjects[:, :, None] == subjects[:, None, :]).tril(diagonal=-1).any(dim=2)
    values, positions = values.masked_fill(repeated, -torch.inf).topk(k)
    index = index.gather(1, positions)
    valid = torch.isfinite(values) & (values > 0)
    weight = (values.masked_fill(~valid, -1e4) / 0.2).softmax(dim=1) * valid
    return Neighbors(index, weight)


def weighted_mean(values, refs):
    gathered = values[refs.index]
    weight = refs.weight.view(*refs.weight.shape, *([1] * (gathered.ndim - 2)))
    return (gathered * weight).sum(dim=1), refs.weight.any(dim=1)


def masked_softmax(scores, active, dim=-1):
    return scores.masked_fill(~active, -1e4).softmax(dim=dim) * active


class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, tokens, mask=None):
        score = self.score(tokens).squeeze(-1)
        weight = score.softmax(dim=-1) if mask is None else masked_softmax(score, mask)
        return (tokens * weight.unsqueeze(-1)).sum(dim=-2)


def token_encoder(dim, dropout):
    return nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout, batch_first=True, norm_first=True)


class RegionEncoder(nn.Module):
    def __init__(self, features, dim, dropout):
        super().__init__()
        self.project = nn.Linear(features, dim)
        self.region = nn.Parameter(torch.empty(90, dim).normal_(std=0.1))
        self.context = token_encoder(dim, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, features, available):
        result = features.new_zeros((len(features), 90, len(self.region[0])))
        if available.any():
            tokens = self.project(features[available]) + self.region
            result[available] = self.norm(self.context(tokens)).to(result.dtype)
        return result


class ClinicalEncoder(nn.Module):
    def __init__(self, fields, dim, dropout):
        super().__init__()
        self.identity = nn.Parameter(torch.empty(fields, dim).normal_(std=0.1))
        self.slope = nn.Parameter(torch.empty(fields, dim).normal_(std=0.3))
        self.missing = nn.Parameter(torch.empty(fields, dim).normal_(std=0.1))
        self.anchor = nn.Parameter(torch.zeros(1, 1, dim))
        self.context = token_encoder(dim, dropout)
        self.pool = AttentionPool(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, values, mask):
        tokens = self.identity + torch.where(
            mask[..., None], values[..., None] * self.slope, self.missing
        )
        tokens = self.context(torch.cat((self.anchor.expand(len(values), -1, -1), tokens), dim=1))
        active = F.pad(mask, (1, 0), value=True)
        return tokens, self.norm(self.pool(tokens, active)), active


class CTHGLayer(nn.Module):
    """Node→hyperedge→central node aggregation with read-only reference members."""

    # Message slots and attention columns share this order in both passes.
    semantics = ("CHE", "IIHE", "CICHE")

    def __init__(self, dim, cross_clinical=False):
        super().__init__()
        self.cross_clinical = cross_clinical
        self.node = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))
        self.summary = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))
        self.region = nn.ModuleList(
            nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(2)) for _ in range(3)
        )
        self.condition = nn.Linear(dim, dim, bias=False)
        self.semantic = nn.Linear(dim, dim, bias=False)
        self.score = nn.ModuleList(nn.Linear(dim, 1, bias=False) for _ in range(3))
        self.global_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.region_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(2))
        self.film = nn.Linear(dim, dim, bias=False)

    def forward(self, h, z, present, confidence, anchor, same, cross):
        dim_mask = present.unsqueeze(-1)
        x = torch.stack([project(h[:, m]) for m, project in enumerate(self.node)], dim=1)
        intra = (x * confidence[..., None]).sum(dim=1) / confidence.sum(dim=1, keepdim=True)
        new_h, new_z = [], []
        condition = self.condition(anchor)
        for m in range(3):
            same_h, same_z, same_ok = same[m]
            other = [n for n in range(3) if n != m and (self.cross_clinical or m == 2 or n < 2)]
            cross_h = torch.stack(
                [
                    (x[:, m] * confidence[:, m : m + 1] + self.node[n](cross[n][0]))
                    / (confidence[:, m : m + 1] + 1)
                    for n in other
                ],
                dim=1,
            )
            cross_active = torch.stack([cross[n][2] for n in other], dim=1)
            cross_count = cross_active.sum(dim=1, keepdim=True).clamp_min(1)
            cross_h = (cross_h * cross_active[..., None]).sum(dim=1) / cross_count
            same_h = (x[:, m] * confidence[:, m : m + 1] + self.node[m](same_h)) / (
                confidence[:, m : m + 1] + 1
            )
            # Within-visit pooling, same-modality reference and clinically matched
            # other-modality reference. Clinical nodes use field-based matching.
            messages = [
                F.gelu(transform(value))
                for transform, value in zip(self.summary, (intra, same_h, cross_h))
            ]
            active = torch.stack((present.sum(dim=1) > 1, same_ok, cross_active.any(dim=1)), dim=1)
            scores = torch.cat(
                [
                    score(torch.tanh(msg + condition + self.semantic(h[:, m])))
                    for score, msg in zip(self.score, messages)
                ],
                dim=1,
            )
            weights = masked_softmax(scores, active)
            updated = self.global_norm[m](
                h[:, m] + (torch.stack(messages, dim=1) * weights[..., None]).sum(dim=1)
            )
            new_h.append(updated * dim_mask[:, m])
            if m < 2:
                other_image = 1 - m
                same_roi = self.region[1][m](same_z)
                intra_roi = (
                    self.region[0][other_image](z[:, other_image])
                    * confidence[:, other_image, None, None]
                )
                cross_roi = self.region[2][other_image](cross[other_image][1])
                messages_roi = torch.stack((intra_roi, same_roi, cross_roi), dim=1)
                updated_roi = self.region_norm[m](
                    z[:, m]
                    + (messages_roi * weights[:, :, None, None]).sum(dim=1)
                    + self.film(anchor)[:, None]
                )
                new_z.append(updated_roi * present[:, m, None, None])
        return torch.stack(new_h, dim=1), torch.stack(new_z, dim=1)
