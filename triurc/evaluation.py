"""Out-of-fold replay and matched paired masking experiments."""
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    matthews_corrcoef,
)
from .data.cohort import TASKS
from .data.fold import Fold
from .model import TriURCNet


def restore(cohort, index, device, batch, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["loss_code"] != "CNDH":
        raise ValueError("Expected CNDH")
    fold = Fold(cohort, index, device, batch, state["setup"])
    np.testing.assert_array_equal(state["train"], fold.data.train.cpu().numpy())
    np.testing.assert_array_equal(state["paired"], fold.pairs.cpu().numpy())
    model = TriURCNet(**state["setup"])
    if "format" in state:
        if (
            state["format"] not in {"prism-v1", "triurc-v1"}
            or state["cohort"] != cohort.fingerprint
            or state["fold"] != index
        ):
            raise ValueError("Incompatible checkpoint")
        if state["format"] == "prism-v1":
            model.load_legacy(state["state_dict"], flat=False)
        else:
            model.load_state_dict(state["state_dict"], strict=True)
    else:
        model.load_legacy(state["state_dict"], flat=True)
    if sum(p.numel() for p in model.parameters()) != 234362:
        raise ValueError("Architecture mismatch")
    return model.to(device).eval(), fold, state["cutoff"]


@torch.no_grad()
def predict(model, fold, rows, hidden=None):
    model.eval()
    bank = fold.bank(model)
    result = []
    for r in torch.as_tensor(rows, device=fold.data.device).split(fold.batch):
        visible = fold.data.real[r].clone()
        if hidden is not None:
            if not visible.all():
                raise ValueError("Masking needs paired queries")
            visible[:, hidden] = False
        result.append(model(*fold.args(r, visible, bank)).logit.cpu().numpy())
    return np.concatenate(result)


def evaluate(cohort, i, device, batch, path):
    model, fold, cuts = restore(cohort, i, device, batch, path)
    test = fold.test
    paired = test[cohort.available[test].all(1)]
    labels = cohort.labels
    results = []
    for scenario, idx, hidden in [
        ("natural", test, None),
        ("hide_PET", paired, 1),
        ("hide_MRI", paired, 0),
    ]:
        if not len(idx):
            continue
        margins = predict(model, fold, idx, hidden)
        for j, task in enumerate(TASKS):
            mask = np.isfinite(labels[idx, j])
            rows = idx[mask]
            z = margins[mask, j]
            results.append(
                pd.DataFrame(
                    dict(
                        fold=i,
                        row=rows,
                        subject=cohort.subject[rows],
                        task=task,
                        scenario=scenario,
                        target=labels[rows, j].astype(int),
                        score=expit(z),
                        prediction=(z >= cuts[j]).astype(int),
                    )
                )
            )
    return pd.concat(results, ignore_index=True)


def metrics(df):
    rows = []
    for (scenario, task), sub in df.groupby(["scenario", "task"], sort=False):
        y, p = sub.target, sub.prediction
        rows.append(
            dict(
                scenario=scenario,
                task=task,
                visits=len(sub),
                subjects=sub.subject.nunique(),
                ACC=accuracy_score(y, p),
                PRE=precision_score(y, p, zero_division=0),
                SEN=recall_score(y, p, zero_division=0),
                SPE=recall_score(y, p, pos_label=0, zero_division=0),
                BACC=balanced_accuracy_score(y, p),
                F1=f1_score(y, p, zero_division=0),
                AUC=roc_auc_score(y, sub.score) if y.nunique() == 2 else np.nan,
                MCC=matthews_corrcoef(y, p),
            )
        )
    return pd.DataFrame(rows)


def compare(pred, reference):
    fields = ["fold", "row", "task", "scenario", "target"]
    a, b = [x.sort_values(fields).reset_index(drop=True) for x in (pred, reference)]
    pd.testing.assert_frame_equal(a[fields], b[fields], check_dtype=False)
    return dict(
        predictions=len(a),
        max_abs_error=float((a.score - b.score).abs().max()),
        changed_decisions=int((a.prediction != b.prediction).sum()),
    )
