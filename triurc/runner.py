"""Run one encoder or CNDH training fold. Never use the outer test set for selection."""
from types import SimpleNamespace
from pathlib import Path
import torch
from .data.cohort import digest, read, write, check
from .data.fold import Fold
from .data.graph import FoldData
from .training import pretrain, finetune
from .training.support import initialize


def resolve(folder, name, cohort, index):
    key = f"fold_{index}/{name}.pt"
    path = folder / key
    if (folder / "manifest.json").is_file():
        check(folder / "cohort.npz", cohort.fingerprint)
        check(path, read(folder / "manifest.json")[key])
    else:
        record = read(path.parent / f"{name}.json")
        if record["fold"] != index or record["cohort"] != cohort.fingerprint:
            raise ValueError("Checkpoint and data do not match")
        check(path, record["sha256"])
    return path


def fit_one(args, cohort, i, device):
    folder = args.out / f"fold_{i}"
    folder.mkdir(parents=True, exist_ok=True)
    encoder = args.command == "pretrain"
    name = "encoder" if encoder else "model"
    path = folder / f"{name}.pt"
    info = folder / f"{name}.json"
    source = None if encoder else resolve(args.weights or args.data, "encoder", cohort, i)
    cfg = (
        dict(
            seed=2026,
            epochs=[5, 4, 18],
            batch=64,
            patience=6,
            lr=0.001,
            image_dropout=0.5,
            clinical_dropout=0.2,
        )
        if encoder
        else dict(seed=2213, epochs=[7, 6], batch=96, patience=4)
    )
    if args.quick:
        cfg["epochs"] = [1] * len(cfg["epochs"])
    if args.batch:
        cfg["batch"] = args.batch
    if source and not (source.parent.parent / "manifest.json").exists():
        if read(source.with_suffix(".json"))["quick"] and not args.quick:
            raise ValueError("Quick encoder requires --quick")
    package = Path(__file__).resolve().parent
    sources = {p.relative_to(package).as_posix(): digest(p) for p in package.rglob("*.py")}
    settings = dict(
        cohort=cohort.fingerprint,
        fold=i,
        settings=cfg,
        quick=args.quick,
        sources=sources,
        torch=str(torch.__version__),
        device=str(device),
        encoder=digest(source) if source else None,
    )
    if info.exists():
        stored = read(info)
        if any(stored[k] != v for k, v in settings.items()):
            raise ValueError("Training settings changed. Use a new --out.")
        check(path, stored["sha256"])
        print("Skipping completed fold", i)
        return
    if path.exists():
        raise FileExistsError(f"Untracked checkpoint {path}. Use a new --out.")
    cfg = SimpleNamespace(**cfg)
    seed = cfg.seed + i
    torch.manual_seed(seed)
    tr, va, _ = cohort.splits[i]
    if encoder:
        data = FoldData(
            cohort.image,
            cohort.clinical,
            cohort.available,
            cohort.diagnosis,
            cohort.subject,
            tr,
            device,
            4,
        )
        model, (stage, epoch), history = pretrain.fit(
            data, torch.as_tensor(va, device=device), cfg, seed
        )
        history.to_csv(folder / "pretrain.csv", index=False)
        extra = dict(best_stage=stage, best_epoch=epoch)
    else:
        fold = Fold(cohort, i, device, cfg.batch)
        model, teacher = initialize(fold, source)
        results = finetune.train(model, fold, fold.validation, teacher, cfg, seed, folder)
        extra = dict(
            loss_code="CNDH",
            setup=fold.setup,
            train=tr.tolist(),
            paired=fold.pairs.cpu().tolist(),
            **results,
        )
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            format="triurc-v1",
            cohort=cohort.fingerprint,
            fold=i,
            state_dict={k: v.cpu() for k, v in model.state_dict().items()},
            **extra,
        ),
        tmp,
    )
    saved = torch.load(tmp, weights_only=True, map_location="cpu")
    model.load_state_dict(saved["state_dict"], strict=True)
    tmp.replace(path)
    write(info, dict(**settings, sha256=digest(path)))
