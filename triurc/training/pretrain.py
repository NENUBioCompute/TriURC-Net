"""Three-stage five-class encoder pretraining, with an inner-validation macro F1 checkpoint."""
import copy
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
import torch.nn.functional as F
from ..model.rpvc import RPVCEncoder
from ..data.cohort import LABELS
from ..data.graph import encode_bank


def conceal(present, mask, image_rate, clinical_rate, generator):
    image_draw = torch.rand((len(present), 2), device=present.device, generator=generator)
    hidden = F.one_hot((image_draw[:, 0] >= 0.5).long(), 2).bool()
    hidden &= present.all(dim=1, keepdim=True) & (image_draw[:, 1:] < image_rate)
    clinical_draw = torch.rand(mask.shape, device=mask.device, generator=generator)
    keep = (clinical_draw >= clinical_rate) & mask
    restore = clinical_draw.masked_fill(~mask, -1).argmax(dim=1, keepdim=True)
    keep.scatter_(1, restore, keep.gather(1, restore) | mask.any(dim=1, keepdim=True))
    return present & ~hidden, keep, hidden


def forward(model, data, rows, present, mask, bank, bank_present, bank_mask, stage):
    refs = data.lookup(rows, present, mask, bank_present, bank_mask, model.guided)
    return model(data.x[rows], present, data.c[rows], mask, bank, *refs, stage)


@torch.no_grad()
def infer(model, data, rows, present, mask, bank, batch, stage):
    model.eval()
    results = []
    for r in rows.split(batch):
        logits, _, _ = forward(
            model,
            data,
            r,
            present[r],
            mask[r],
            bank,
            data.real[data.train],
            data.mask[data.train],
            stage,
        )
        results.append(logits.softmax(dim=1).cpu().numpy())
    return np.concatenate(results)


def fit(data, val, args, seed):
    torch.manual_seed(seed)
    rng = torch.Generator(device=data.device).manual_seed(seed)
    model = RPVCEncoder(4, 11)
    model = model.to(data.device)
    counts = torch.bincount(data.y[data.train], minlength=len(LABELS)).float()
    weights = counts.mean() / counts
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = list(enumerate(args.epochs, 1))
    best, best_value, best_stage, history = None, -1, None, []
    for stage, epochs in schedule:
        model.image.requires_grad_(stage != 2)
        stale = 0
        for epoch in range(1, epochs + 1):
            hide_image = args.image_dropout if stage >= 2 else 0
            present, mask, hidden = conceal(
                data.real, data.mask, hide_image, args.clinical_dropout, rng
            )
            bank = encode_bank(model, data, present, mask, args.batch)
            model.train()
            losses = []
            order = torch.randperm(len(data.train), device=data.device, generator=rng)
            for rows in data.train[order].split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                logits, generated, rho = forward(
                    model,
                    data,
                    rows,
                    present[rows],
                    mask[rows],
                    bank,
                    present[data.train],
                    mask[data.train],
                    stage,
                )
                loss = F.cross_entropy(logits, data.y[rows], weight=weights)
                synthetic = hidden[rows]
                if synthetic.any():
                    matched = synthetic.any(dim=1)
                    r = rows[matched]
                    model.eval()
                    with torch.no_grad():
                        teacher, _, _ = forward(
                            model,
                            data,
                            r,
                            data.real[r],
                            mask[r],
                            bank,
                            present[data.train],
                            mask[data.train],
                            1,
                        )
                        target = model.encode_images(data.x[r], data.real[r])[synthetic[matched]]
                    model.train()
                    error = (generated[synthetic] - target).square().mean(dim=(1, 2))
                    kd = (
                        F.kl_div(
                            F.log_softmax(logits[matched] / 2, dim=1),
                            F.softmax(teacher / 2, dim=1),
                            reduction="batchmean",
                        )
                        * 4
                    )
                    confidence = F.binary_cross_entropy(rho[synthetic], (-error.detach()).exp())
                    loss = loss + 0.5 * error.mean() + 0.2 * kd + 0.1 * confidence
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                losses.append(loss.detach())
            clean_bank = encode_bank(model, data, data.real, data.mask, args.batch)
            val_p = infer(model, data, val, data.real, data.mask, clean_bank, args.batch, stage)
            actual = data.y[val].cpu().numpy()
            metric = f1_score(actual, val_p.argmax(1), average="macro", zero_division=0)
            loss_number = torch.stack(losses).mean().item()
            history.append(dict(stage=stage, epoch=epoch, loss=loss_number, val_macro_f1=metric))
            if stage == 3:
                if metric > best_value:
                    best_value, best_stage = metric, (stage, epoch)
                    best = copy.deepcopy(model.state_dict())
                    stale = 0
                else:
                    stale += 1
                if stale >= args.patience:
                    break
        print(
            f"  encoder stage {stage}: {epoch} epochs, last validation F1={metric:.4f}", flush=True
        )
    model.load_state_dict(best)
    return model, best_stage, pd.DataFrame(history)
