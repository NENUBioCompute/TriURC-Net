"""Frozen five-fold TriURC-Net inference with query-side modality restrictions."""
import argparse
from dataclasses import replace
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triurc.data.cohort import Cohort, TASKS, check, digest, read, write
from triurc.evaluation import restore, predict, compare
from triurc.runner import resolve

MODES = ("MPC", "MC", "PC", "MP", "M", "P", "C")


def restrict(c, test, mode):
    """Erase withheld query data BEFORE standardization, graph and donor lookup."""
    if mode not in MODES:
        raise ValueError(mode)
    x = replace(c, **{key: getattr(c, key).copy()
                      for key in ("image", "fine", "available", "clinical")})
    for j, key in enumerate("MP"):
        if key not in mode:
            x.available[test, j] = False
            x.image[test, j] = 0
            x.fine[test, j] = 0
    if "C" not in mode:
        x.clinical[test] = np.nan
    return x


def clinical_generate(self, present, h, z, cross, tokens, token_mask, guidance, coverage):
    """Exploratory no-image extension of RPVC.generate. No measured-image context."""
    if present.any() or not self.guided or (coverage <= 0).any():
        raise ValueError("Expected only clinical queries")
    context = torch.zeros_like(guidance)
    pattern = self.pattern(present.long().sum(1))
    query_context = self.prompt_context(torch.cat((guidance, context), 1)) + pattern
    rois, reliabilities = [], []
    for m in range(2):
        query = self.prompt[m] + query_context[:, None]
        keys = torch.cat((z[:, 1-m, :, None], cross[m][1][:, :, None],
                          tokens[:, None].expand(-1, 90, -1, -1)), 2)
        allowed = torch.cat((present[:, :1], cross[m][2][:, None], token_mask), 1)
        q = query.reshape(-1, 1, query.size(-1))
        k = keys.flatten(0, 1)
        prompt, _ = self.prompt_attention(q, k, k,
            key_padding_mask=(~allowed).repeat_interleave(90, 0), need_weights=False)
        roi = self.prompt_norm(query + prompt.reshape_as(query))
        rois.append(roi)
        inp = torch.cat((self.pool[m](roi), guidance, context, coverage), 1)
        reliabilities.append(self.reliability(inp).sigmoid().flatten())
    return torch.stack(rois, 1), torch.stack(reliabilities, 1)


def inference(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check driver and PyTorch wheel or use --device cpu.")
    c = Cohort.load(args.data)
    if not np.isfinite(c.clinical).any(1).all():
        raise ValueError("This protocol expects at least one clinical field per visit")
    labels = c.labels
    pattern = np.array(["", "M", "P", "MP"])[c.available @ np.array([1, 2])]
    complete = np.isfinite(c.clinical).all(1)
    frames, weights, sharing = [], {}, {}
    for i, (train, _, test) in c.splits.items():
        path = resolve(args.weights or args.data, "model", c, i)
        weights[i] = digest(path)
        for mode in MODES:
            query = restrict(c, test, mode)
            rows = test if mode == "C" else test[query.available[test].any(1)]
            model, fold, cuts = restore(query, i, torch.device(args.device), 96, path)
            if mode == "MPC":
                sharing[i] = dict(
                    train_visits=len(train),
                    paired_scans=int(c.available[train].all(1).sum()),
                    labeled=np.isfinite(labels[train]).sum(0).tolist(),
                    task_mix=model.fusion.task_mix.detach().cpu().softmax(-1).tolist(),
                )
            if mode == "C":
                model.rpvc.generate = clinical_generate.__get__(model.rpvc)
            # Match the original hide_PET / hide_MRI test batch shapes and order.
            if mode in ("MC", "PC", "M", "P"):
                paired = c.available[rows].all(1)
                groups = [r for r in (rows[paired], rows[~paired]) if len(r)]
                rows = np.concatenate(groups)
                z = np.concatenate([predict(model, fold, r) for r in groups])
            else:
                z = predict(model, fold, rows)
            if z.shape != (len(rows), len(TASKS)) or np.shape(cuts) != (len(TASKS),):
                raise ValueError("Each checkpoint must predict all four tasks with four cutoffs")
            if not np.isfinite(z).all() or not np.isfinite(cuts).all():
                raise ValueError("Non-finite prediction or cutoff")
            for j, task in enumerate(TASKS):
                mask = np.isfinite(labels[rows, j])
                r = rows[mask]
                margin = z[mask, j]
                frames.append(pd.DataFrame(dict(fold=i, row=r, subject=c.subject[r], task=task,
                    pattern=pattern[r], clinical_complete=complete[r], mode=mode,
                    target=labels[r, j].astype(int), logit=margin, cutoff=cuts[j],
                    score=expit(margin), prediction=(margin >= cuts[j]).astype(int))))
            del model, fold
            print("Fold", i, mode, len(rows), flush=True)
    df = pd.concat(frames, ignore_index=True)
    if df.duplicated(["row","task","mode"]).any():
        raise ValueError("Duplicate predictions")
    audit = dict(strategy="joint_cndh", tasks=list(TASKS), sharing=sharing,
                 cohort=c.fingerprint, weights=weights, device=args.device, torch=str(torch.__version__),
                 python=platform.python_version(), system=platform.system(), script=digest(Path(__file__)),
                 visits=len(pattern), subjects=len(np.unique(c.subject)),
                 pairing={p:int((pattern==p).sum()) for p in np.unique(pattern)},
                 strict=int(((pattern=="MP") & complete).sum()))
    with np.load(args.data / "cohort.npz", allow_pickle=False) as archive:
        if "synthetic_seed" in archive:
            if not args.weights:
                raise ValueError("Synthetic data requires separately trained weights")
            audit["synthetic"] = True
            audit["synthetic_seed"] = int(archive["synthetic_seed"])
            audit["quick"] = read(args.weights / "fold_1/model.json")["quick"]
            df["dataset"] = "synthetic"
    if not args.weights:
        ref = args.data / "reference.csv"
        check(ref, read(args.data / "manifest.json")[ref.name])
        control = pd.concat([df[(df["mode"]==m) & ((df.pattern=="MP") | (m=="MPC"))]
                    .assign(scenario=s) for m,s in zip(MODES[:3],["natural","hide_PET","hide_MRI"])])
        audit["control"] = compare(control, pd.read_csv(ref))
        print(audit["control"])
    args.out.mkdir(exist_ok=True, parents=True)
    df.to_csv(args.out / "predictions.csv.gz", index=False, float_format="%.17g")
    audit["prediction_sha256"] = digest(args.out / "predictions.csv.gz")
    write(args.out / "audit.json", audit)
    if "control" in audit and (audit["control"]["changed_decisions"] or audit["control"]["max_abs_error"]>1e-5):
        raise ValueError("Check replay tolerance before reporting")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("private"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/main"))
    p.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        inference(p.parse_args())
