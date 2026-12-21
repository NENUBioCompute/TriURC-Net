import numpy as np
import torch
from torch.nn import functional as F
from ..model.cthg import neighbors

IMAGING = ("MRI", "PET")


def preprocess(images, clinical, observed, train):
    fit = clinical[train]
    lower = np.array([np.nanmin(v) if np.isfinite(v).any() else 0 for v in fit.T])
    upper = np.array([np.nanmax(v) if np.isfinite(v).any() else 1 for v in fit.T])
    scale = np.maximum(upper - lower, 1)
    c = np.clip((clinical - lower) / scale, 0, 1).astype(np.float32)
    c_mask = np.isfinite(c)
    values = np.zeros_like(images)
    centers, scales = [], []
    for m in range(2):
        available = images[train[observed[train, m]], m]
        if len(available) == 0:
            raise ValueError(f"Training split has no {IMAGING[m]}")
        center = available.mean(axis=0)
        spread = np.maximum(available.std(axis=0), 0.025)
        values[:, m] = ((images[:, m] - center) / spread).clip(-6, 6)
        values[:, m] *= observed[:, m, None, None]
        centers.append(center)
        scales.append(spread)
    fitted = dict(
        clinical_lower=lower.tolist(),
        clinical_scale=scale.tolist(),
        image_center=np.stack(centers).tolist(),
        image_scale=np.stack(scales).tolist(),
    )
    return values, np.nan_to_num(c), c_mask, fitted


class FoldData:
    def __init__(self, images, clinical, real, y, groups, train, device, k):
        values, c, c_mask, self.fitted = preprocess(images, clinical, real, train)
        self.x, self.c, self.mask, self.real, self.y, self.groups, self.train = [
            torch.as_tensor(a, device=device) for a in (values, c, c_mask, real, y, groups, train)
        ]
        self.device = device
        self.k = min(k, len(np.unique(groups[train])))
        self.depth = min(len(train), self.k * np.unique(groups[train], return_counts=True)[1].max())
        self.eligible = self.groups[:, None] != self.groups[self.train]
        self.bank_groups = self.groups[self.train]
        self.image_scores = []
        for m in range(2):
            roi = self.x[:, m]
            local = F.normalize(F.normalize(roi, dim=2).flatten(1), dim=1)
            glob = F.normalize(roi.mean(dim=1), dim=1)
            cosine = 0.5 * ((local @ local[self.train].T) + (glob @ glob[self.train].T))
            self.image_scores.append((cosine + 1) / 2)

    def lookup(self, rows, present, mask, bank_present, bank_mask, guided):
        common = mask[:, None] & bank_mask[None]
        distance = ((self.c[rows, None] - self.c[self.train]).abs() * common).sum(dim=-1)
        total = common.sum(dim=-1)
        clinical = (total / mask.shape[1]) * (-distance / total.clamp_min(1) / 0.35).exp()
        eligible = self.eligible[rows]
        same, cross = [], []
        prior = clinical if guided else torch.zeros_like(clinical)
        for m in range(2):
            candidates = eligible & bank_present[:, m]
            same.append(
                neighbors(
                    self.image_scores[m][rows],
                    candidates & present[:, m : m + 1],
                    self.k,
                    self.bank_groups,
                    self.depth,
                )
            )
            cross.append(neighbors(prior, candidates, self.k, self.bank_groups, self.depth))
        cross.append(neighbors(prior, eligible, self.k, self.bank_groups, self.depth))
        return same, cross


@torch.no_grad()
def encode_bank(model, data, present, mask, batch_size):
    model.eval()
    blocks = [
        model.encode_bank(data.x[rows], present[rows], data.c[rows], mask[rows])
        for rows in data.train.split(batch_size)
    ]
    return tuple(torch.cat(parts, dim=0) for parts in zip(*blocks))
