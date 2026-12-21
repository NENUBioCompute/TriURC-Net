"""Regional uncertainty-aware cross-modal completion (RUCC)."""
import torch
from ..compat import strict_zip
from torch import nn


def regional_confidence(visible, risk):
    """Reliability for DMRR. Stop the classifier gradient only at the log-variance gate."""
    trust = (0.4 * torch.exp(-0.3 * risk.detach())).clamp(0.08, 0.8)
    return torch.where(visible, 1.0, trust)


class RUCC(nn.Module):
    def __init__(self, initial_mse, dim=32):
        super().__init__()
        self.register_buffer(
            "risk_prior", torch.as_tensor(initial_mse, dtype=torch.float32).clamp_min(0.01).log()
        )
        self.impute = nn.ModuleList(nn.Linear(413, 90) for _ in range(2))
        self.decode = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * dim + 3, dim), nn.GELU(), nn.Linear(dim, 2))
            for _ in range(2)
        )
        for decoder in self.decode:
            nn.init.zeros_(decoder[-1].weight)
            nn.init.zeros_(decoder[-1].bias)
        self.disagreement = nn.Parameter(torch.zeros(2, 4, 1))

    def set_ridge(self, mappings):
        with torch.no_grad():
            for layer, fitted in strict_zip(self.impute, mappings):
                layer.weight.copy_(torch.from_numpy(fitted.model.coef_))
                layer.bias.copy_(torch.from_numpy(fitted.model.intercept_))

    def forward(self, x, table, tokens, q, h, local, adjust, donor_graph, dmrr, pet_adapter):
        """Predict task-specific means and log variances in standardized ROI space."""
        means, risks, changes = [], [], []
        for m in range(2):
            source = x[:, 1 - m]
            base = self.impute[m](torch.cat((source, table), -1))
            if adjust is not None:
                base = base + adjust[:, m]
            region = tokens[:, 1 - m]

            msg, spread, support, change = donor_graph(
                source, m, region, q, local[m], dmrr.anatomy, dmrr.group
            )
            a = region[:, None].expand(-1, 4, -1, -1)
            b = q[:, :, None].expand_as(a)
            stats = torch.stack((msg, spread, support), -1)
            pred = self.decode[m](torch.cat((a, b, h[:, None, None].expand_as(a), stats), -1))
            if m == 1:
                pred = pred + pet_adapter(torch.cat((a, b, stats), -1))
            shrink = self.disagreement[m].sigmoid()
            # Trust remains a separate error estimate, not a free classification gate.
            means.append(base[:, None] + msg / (1 + shrink * spread) + pred[..., 0])
            risks.append(
                (self.risk_prior[m] + pred[..., 1] + shrink * spread.log1p()).clamp(-4.0, 3.0)
            )
            changes.append(change)
        return torch.stack(means, 2), torch.stack(risks, 2), torch.stack(changes, 2)
