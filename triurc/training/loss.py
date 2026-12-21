"""Fixed CNDH objective for the four binary tasks."""
import torch
import torch.nn.functional as F


def supervised(logits, labels, balance):
    known = torch.isfinite(labels)
    y = labels.nan_to_num()
    weight = torch.where(y.bool(), balance[1], balance[0]) * known
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return ((ce * weight).sum(0) / known.sum(0).clamp_min(1)).mean()


def nll(out, target, h, labels):
    active = h[:, None, :, None] & labels.isfinite()[:, :, None, None]
    w = active * out.mean.new_tensor([1.0, 1.6])[None, None, :, None]
    err = out.mean - target[:, None]
    value = 0.5 * (err.square() * (-out.logvar).exp() + out.logvar)
    return (value.mean(-1, keepdim=True) * w).sum() / w.sum().clamp_min(1)


def objective(out, y, balance, h, target, teacher_logits):
    cls = supervised(out.logit, y, balance)
    rec = nll(out, target, h, y)
    loss = cls + 0.20 * rec
    graph = supervised(out.graph, y, balance)
    loss = loss + 0.18 * graph
    weight = y.isfinite() * (0.2 + 0.8 * h[:, 0:1] + 1.4 * h[:, 1:])
    kd = (
        F.smooth_l1_loss(out.logit, teacher_logits, reduction="none") * weight
    ).sum() / weight.sum().clamp_min(1)
    loss = loss + 0.20 * kd
    return loss, cls, graph, rec, kd
