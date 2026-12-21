"""Out-of-subject residual estimation and direction-specific donor shortlist."""
from dataclasses import dataclass
import numpy as np
import torch
from ..compat import strict_zip
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


@dataclass
class Mapping:
    refs: np.ndarray
    model: Ridge
    residual: np.ndarray
    mse: np.ndarray


def fit_mapping(x, table, subject, paired, m):
    # No true target image is used to construct the query.
    source = np.column_stack((x[:, 1 - m], table)).astype(np.float32)
    target = x[:, m, :90]
    residual = np.zeros_like(target[paired])
    reg = Ridge(alpha=160.0)
    for a, b in GroupKFold(4).split(paired, groups=subject[paired]):
        reg.fit(source[paired[a]], target[paired[a]])
        residual[b] = target[paired[b]] - reg.predict(source[paired[b]])
    reg.fit(source[paired], target[paired])
    return Mapping(paired, reg, residual, np.mean(residual**2, axis=0))


def candidates(x, table, subject, reference, groups, prior, k=24):
    """Fit-partition shortlist by direction and task, per predefined anatomical group."""
    k = min(k, len(reference))
    group_count = torch.unique(subject[reference], return_counts=True)[1].max().item()
    eligible = subject[:, None] != subject[reference]
    depth = min(k * group_count, len(reference))
    output = []
    for m in range(2):
        by_task = []
        for t in range(4):
            weights = prior[t, 1 - m]
            xw = x[:, 1 - m] * weights / weights.square().mean().sqrt()
            all_cost = 0.45 * torch.cdist(xw, xw[reference]).square() / xw.shape[-1]
            all_cost += 0.15 * torch.cdist(table, table[reference]).square() / table.shape[-1]
            by_group = []
            for col in groups.T:
                r = torch.where(col)[0]
                key = xw[:, torch.cat((r, r + 90, r + 180))]
                cost = all_cost + 0.40 * torch.cdist(key, key[reference]).square() / key.shape[-1]
                first, indices = cost.masked_fill(~eligible, torch.inf).topk(depth, largest=False)
                ids = subject[reference][indices]
                duplicate = (ids[:, :, None] == ids[:, None, :]).tril(-1).any(-1)
                value, take = first.masked_fill(duplicate, torch.inf).topk(k, largest=False)
                valid = value.isfinite()
                by_group.append(
                    (indices.gather(-1, take), value.masked_fill(~valid, 40).clamp(max=40), valid)
                )
            by_task.append(tuple(torch.stack(a, dim=1) for a in strict_zip(*by_group)))
        output.append(tuple(torch.stack(a, dim=1) for a in strict_zip(*by_task)))
    return output
