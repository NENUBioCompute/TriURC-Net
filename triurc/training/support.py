"""Initialize the residual bank and four kernels with subject-held-out training supports."""
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
import torch
from ..compat import strict_zip
import numpy as np
from ..model import TriURCNet


def support_coefficients(kernel, y, rows):
    """Dual expansion of three class-balanced kernels, restricted to rows."""
    dual, offset = np.zeros(y.shape[::-1]), np.zeros(4)
    for j, col in enumerate(y.T):
        ix = rows[np.isfinite(col[rows])]
        k = kernel[:, j][np.ix_(ix, ix)]
        for c in (0.18, 0.6, 2.0):
            svm = SVC(C=c, kernel="precomputed", class_weight="balanced").fit(k, col[ix])
            normalizer = 3 * max(0.08, svm.decision_function(k).std())
            dual[j, ix[svm.support_]] += svm.dual_coef_[0] / normalizer
            offset[j] += svm.intercept_[0] / normalizer
    return dual, offset


@torch.no_grad()
def initialize(fold, original):
    va = fold.validation
    d = fold.data
    tr = d.train
    model = TriURCNet(**fold.setup).to(d.device)

    state = torch.load(original, map_location="cpu", weights_only=True)
    if state["best_stage"] != 3:
        raise ValueError("Expected a pretrained augmented graph")
    model.rpvc.load_state_dict(
        {k: v for k, v in state["state_dict"].items() if not k.startswith("classifier.")}
    )
    model.rucc.set_ridge(fold.ridge)
    for m in range(2):
        model.donor_graph.donor[m].copy_(fold.compact[fold.pairs, 1 - m])
        model.donor_graph.errors[m].copy_(fold.residual[m])
        # Adjust artificially hidden training pairs to their cross-fitted ridge prediction.
        source = torch.cat((model.donor_graph.donor[m], fold.table[fold.pairs]), -1)
        pred = fold.compact[fold.pairs, m, :90] - model.donor_graph.errors[m]
        fold.adjust[fold.pairs, m] = pred - model.rucc.impute[m](source)
    teacher = fold.teacher_views(model, va)
    model.fusion.center.copy_(teacher[tr, 0].mean(0))
    model.fusion.std.copy_(teacher[tr, 0].std(0, unbiased=False).clamp_min(0.01))
    model.fusion.real.copy_(d.real[tr])
    blocks = [
        model(*fold.args(r, d.real[r], None), cached=teacher[r, 0], features=True)
        for r in tr.split(fold.batch)
    ]
    a, b, c, h = [torch.cat(t) for t in strict_zip(*blocks)]
    for anchor, v in (
        (model.fusion.anchor_deep, a),
        (model.fusion.anchor_tab, b),
        (model.fusion.anchor_graph, h),
    ):
        anchor.copy_(v.transpose(0, 1))
    model.fusion.anchor_roi.copy_(c.permute(2, 1, 0, 3))
    weights = model.fusion.kernel_weight.softmax(-1)
    gram = (
        torch.cat(
            [
                (
                    model.fusion.kernel(a[ix], b[ix], c[ix], h[ix], d.real[tr[ix]])
                    * weights[None, :, None]
                ).sum(-1)
                for ix in torch.arange(len(tr), device=d.device).split(fold.batch)
            ]
        )
        .cpu()
        .numpy()
    )
    y = fold.labels[tr].cpu().numpy()
    du, off = support_coefficients(gram, y, np.arange(len(tr)))
    model.fusion.dual.copy_(torch.from_numpy(du))
    model.fusion.offset.copy_(torch.from_numpy(off))
    # Training queries use a subject-held-out expansion, including masked queries.
    fold.which = torch.full((len(d.real),), -1, device=d.device, dtype=torch.long)
    parts = []
    for j, (a, b) in enumerate(GroupKFold(4).split(y, groups=d.groups[tr].cpu().numpy())):
        fold.which[tr[b]] = j
        parts.append(support_coefficients(gram, y, a))
    fold.duals, fold.offsets = [
        torch.tensor(np.stack(p), device=d.device, dtype=torch.float32) for p in zip(*parts)
    ]
    return model, teacher
