"""Local donor residual correction inside RUCC, separate from the CTHG relations."""
import torch
from torch import nn
import torch.nn.functional as F
from .cthg import masked_softmax


def propagate(refs, residuals, group, similarity_score, edge):
    """Choose 8 of the 24 subject-distinct candidates separately for every group."""
    ids, distance, valid = refs
    prior = -distance / 0.8
    strength, sharpness = edge.unbind(-1)
    score = prior * (0.5 + sharpness.sigmoid()[None, :, :, None])
    score = score + 1.25 * similarity_score
    count = min(8, score.size(-1))
    order = score.masked_fill(~valid, -torch.inf).topk(count).indices
    chosen = ids.gather(-1, order)
    active = valid.gather(-1, order)
    alpha = masked_softmax(score.gather(-1, order), active)
    # Keep absolute support even if only a single member is available.
    mass = (prior.gather(-1, order).exp() * active).sum(-1) / 8
    neff = alpha.square().sum(-1).clamp_min(1e-6).reciprocal()
    gate = mass * neff / (neff + 4.0) * (2 * strength.sigmoid()[None])
    r = torch.arange(len(group), device=group.device)
    e = residuals[chosen[:, :, group], r[None, None, :, None]]
    a = alpha[:, :, group]
    mu = (e * a).sum(-1)
    spread = ((e - mu[..., None]).square() * a).sum(-1)
    change = ((order >= count) & active).float().mean((-1, -2))
    return mu * gate[:, :, group], spread, mass[:, :, group], change


class DonorResidualGraph(nn.Module):
    def __init__(self, n_pairs):
        super().__init__()
        self.register_buffer("donor", torch.zeros(2, n_pairs, 405))
        self.register_buffer("errors", torch.zeros(2, n_pairs, 90))
        self.edge_logits = nn.Parameter(torch.zeros(2, 4, 7, 2))
        self.global_key = nn.ModuleList(nn.Linear(405, 16, bias=False) for _ in range(2))
        self.local_key = nn.ModuleList(nn.Linear(4, 16, bias=False) for _ in range(2))
        self.edge_query = nn.Linear(32, 16)
        self.edge_token = nn.Linear(32, 16, bias=False)

    def keys(self, x, m, anatomy):
        # Each donor and query is represented by global and group-specific features.
        pooled = x[:, :360].reshape(-1, 4, 90) @ anatomy / anatomy.sum(0)
        return self.global_key[m](x)[:, None] + self.local_key[m](pooled.transpose(1, 2))

    def forward(self, source, m, region, q, local, anatomy, group):
        """Rerank other subjects per task and anatomical group, using the source modality."""
        pool = (anatomy.T @ region) / anatomy.sum(0)[:, None]
        query = (
            self.keys(source, m, anatomy)[:, None]
            + self.edge_query(q)[:, :, None]
            + self.edge_token(pool)[:, None]
        )
        k = F.normalize(self.keys(self.donor[m], m, anatomy), dim=-1)
        group_id = torch.arange(7, device=source.device)[None, None, :, None]
        cosine = (F.normalize(query, dim=-1).unsqueeze(-2) * k[local[0], group_id]).sum(-1)
        return propagate(local, self.errors[m], group, cosine, self.edge_logits[m])
