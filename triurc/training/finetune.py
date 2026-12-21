"""Optimize regional layers, then fine-tune selected augmented encoder layers."""
import copy
import numpy as np
import pandas as pd
import torch
from ..compat import strict_zip
from sklearn.metrics import roc_curve, roc_auc_score
from ..data.cohort import TASKS
from .loss import objective


def calibration_grid(y, margin):
    _, _, thresholds = roc_curve(y, margin, drop_intermediate=False)
    scale = max(0.18, np.quantile(np.abs(margin), 0.65))
    finite = np.isfinite(thresholds) & (abs(thresholds) <= 2 * scale)
    candidates = np.r_[0, 0.65 * thresholds[finite]]
    pos = np.sort(margin[y == 1])
    neg = np.sort(margin[y == 0])
    scores = 0.5 * (
        1
        - np.searchsorted(pos, candidates) / len(pos)
        + np.searchsorted(neg, candidates) / len(neg)
    )
    penalty = 0.025 * np.abs(candidates) / scale
    i = (scores - penalty).argmax()
    return scores[i], candidates[i]


def hidden_views(real, rng):
    # Of all paired visits, hide PET in 42%, MRI in 18%, keep both in 40%.
    u = torch.rand(len(real), generator=rng, device=real.device)
    hidden = torch.stack(((u >= 0.42) & (u < 0.60), u < 0.42), -1) & real.all(1, keepdim=True)
    return real & ~hidden, hidden


def aucs(y, score):
    return {
        t: float(roc_auc_score(col[np.isfinite(col)], z[np.isfinite(col)]))
        for t, col, z in strict_zip(TASKS, y.T, score.T)
    }


@torch.no_grad()
def score(model, fold, rows, teacher=None, train=False):
    model.eval()
    d = fold.data
    bank = fold.bank(model) if teacher is None else None
    return torch.cat(
        [
            model(
                *fold.args(r, d.real[r], bank),
                support=fold.support(r) if train else None,
                cached=None if teacher is None else teacher[r, 0],
            ).logit
            for r in rows.split(fold.batch)
        ]
    )


def improves(new, old):
    return np.isfinite(new) and new > old + 1e-6


def clip_order(model):
    """Reproduce the V1 reduction order when computing the global gradient norm."""
    order = """task position region_linear edge_logits kernel_weight task_mix bias
    disagreement stream_scale rpvc deep clinical pattern regional attention scales
    measured impute decode graph readout kernel_gate global_key local_key edge_query
    edge_token context pet_adapter graph_aux""".split()

    def key(pair):
        parts = pair[0].split(".")
        root = parts[1] if parts[0] in {"dmrr", "rucc", "fusion", "donor_graph"} else parts[0]
        return order.index(root)

    return [p for _, p in sorted(model.named_parameters(), key=key)]


def train(model, fold, va, teacher, cfg, seed, folder):
    parameters = clip_order(model)
    d, y = fold.data, fold.labels
    rng = torch.Generator(device=d.device).manual_seed(seed)
    tr = d.train
    counts = torch.stack([(y[tr] == i).sum(0) for i in (0, 1)])
    balance = counts.sum(0) / (2 * counts)
    valid = y[va].cpu().numpy()
    history, selected, grads = [], {}, {}

    for stage, epochs in strict_zip(("regional", "joint"), cfg.epochs):
        joint = stage == "joint"
        teacher_z = torch.zeros_like(y)
        teacher_z[tr] = score(model, fold, tr, teacher, True)
        model.requires_grad_(True)
        model.rpvc.requires_grad_(False)
        if joint:
            for module in (
                model.rpvc.augmented,
                model.rpvc.reliability,
                model.rpvc.fusion_query,
                model.rpvc.fusion_key,
            ):
                module.requires_grad_(True)
        groups = [
            dict(
                params=[
                    p
                    for n, p in model.named_parameters()
                    if not n.startswith(("rpvc.", "rucc.impute."))
                ],
                lr=0.00035 if joint else 0.001,
            ),
            dict(params=model.rucc.impute.parameters(), lr=0.00002 if joint else 0.00005),
        ]
        if joint:
            groups.append(
                dict(params=[p for p in model.rpvc.parameters() if p.requires_grad], lr=0.00002)
            )
        optim = torch.optim.AdamW(groups, weight_decay=0.02)
        best = None
        for epoch in range(epochs + 1):
            losses = []
            if epoch:
                visible, hid = hidden_views(d.real, rng)
                bank = fold.bank(model) if joint else None
                model.train()
                model.rpvc.eval()
                for ix in torch.randperm(len(tr), device=d.device, generator=rng).split(cfg.batch):
                    r = tr[ix]
                    h = hid[r]
                    frozen = teacher[r, h[:, 0].long() + 2 * h[:, 1].long()]
                    out = model(
                        *fold.args(r, visible[r], bank),
                        cached=None if joint else frozen,
                        adjust=fold.adjust[r] * h[..., None],
                        support=fold.support(r),
                    )
                    loss, cls, graph, rec, kd = objective(
                        out, y[r], balance, h, fold.compact[r, :, :90], teacher_z[r]
                    )
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    if stage not in grads and h[:, 1].any():
                        parts = [
                            "dmrr.regional.",
                            "rucc.decode.",
                            "rucc.impute.",
                            "graph_aux.",
                            "fusion.kernel_gate.",
                            "pet_adapter.",
                        ]
                        parts.extend(["donor_graph.local_key.", "donor_graph.global_key.", "donor_graph.edge_query."])
                        if joint:
                            parts.append("rpvc.augmented.")
                        grads[stage] = {
                            prefix: sum(
                                p.grad.abs().sum().item()
                                for k, p in model.named_parameters()
                                if p.grad is not None and k.startswith(prefix)
                            )
                            for prefix in parts
                        }
                        if not min(grads[stage].values()) > 0:
                            raise RuntimeError(grads)
                    torch.nn.utils.clip_grad_norm_(parameters, 4, error_if_nonfinite=True)
                    optim.step()
                    losses.append(torch.stack((loss, cls, graph, rec, kd)).detach())
            z = score(model, fold, va, None if joint else teacher).cpu().numpy()
            row = aucs(valid, z)
            metric = float(np.mean(list(row.values())))
            if epoch == 0:
                initial = metric
            if losses:
                row.update(
                    zip(
                        ("loss", "cls", "graph", "rec", "distill"),
                        torch.stack(losses).mean(0).tolist(),
                    )
                )
            history.append(dict(stage=stage, epoch=epoch, auc=metric, **row))
            if best is None or improves(metric, best[0]):
                best = metric, epoch, copy.deepcopy(model.state_dict())
            if epoch - best[1] >= cfg.patience:
                break
        if stage not in grads:
            raise RuntimeError(f"No gradient audit for {stage}")
        model.load_state_dict(best[2])
        selected[stage] = dict(start=initial, epoch=best[1], best=best[0], last=metric)
        if not joint:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, folder / "pre_joint.pt")
        print(stage, selected[stage], flush=True)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    z = score(model, fold, va).cpu().numpy()
    cuts = [
        0.5 * calibration_grid(t[np.isfinite(t)], p[np.isfinite(t)])[1]
        for t, p in strict_zip(valid.T, z.T)
    ]
    return dict(stages=selected, gradients=grads, cutoff=np.array(cuts).tolist())
