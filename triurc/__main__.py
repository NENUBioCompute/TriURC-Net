"""Linux and Windows entry point for TriURC-Net."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .data.cohort import Cohort, read, write, check
from .runner import fit_one, resolve
from .evaluation import evaluate, metrics, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "replay", "pretrain", "train", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("private"))
    parser.add_argument(
        "--weights", type=Path, help="Root containing fold_N/encoder.pt or fold_N/model.pt"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6))
    )
    parser.add_argument("--batch", type=int)
    parser.add_argument(
        "--quick", action="store_true", help="One epoch per stage, smoke testing only"
    )
    args = parser.parse_args()
    if args.command == "evaluate" and not args.weights:
        parser.error("evaluate needs --weights")
    if args.command in ["check", "pretrain", "replay"] and args.weights:
        parser.error("--weights only applies to train and evaluate")
    if args.quick and args.command not in ["pretrain", "train"]:
        parser.error("--quick only applies to training")
    if len(set(args.folds)) != len(args.folds) or (args.batch is not None and args.batch < 1):
        parser.error("Use distinct folds and a positive batch size")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Try --device cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    data = Cohort.load(args.data)
    print(
        "TriURC-Net",
        args.command,
        "device",
        device,
        "visits",
        len(data.subject),
        "subjects",
        len(set(data.subject)),
    )
    if args.command == "check":
        if (args.data / "manifest.json").exists():
            for name, value in read(args.data / "manifest.json").items():
                check(args.data / name, value)
        print("Cohort, split and available integrity checks passed")
        return
    if args.out is None:
        args.out = Path("runs") / (args.command + ("_quick" if args.quick else ""))
    if args.out.resolve() == args.data.resolve():
        parser.error("Keep outputs separate from the data directory")
    if args.command in ("train", "pretrain"):
        for i in args.folds:
            print("Fold", i, flush=True)
            fit_one(args, data, i, device)
        return
    frames = []
    for i in args.folds:
        print("Fold", i, flush=True)
        path = resolve(args.weights or args.data, "model", data, i)
        frames.append(evaluate(data, i, device, args.batch or 96, path))
    pred = pd.concat(frames, ignore_index=True)
    table = metrics(pred)
    args.out.mkdir(exist_ok=True, parents=True)
    pred.to_csv(args.out / "predictions.csv", index=False)
    table.to_csv(args.out / "metrics.csv", index=False)
    print(table.to_string(index=False))
    print(
        "Natural macro means", table[table.scenario == "natural"][["AUC", "BACC"]].mean().to_dict()
    )
    if args.command == "replay":
        ref = args.data / "reference.csv"
        check(ref, read(args.data / "manifest.json")[ref.name])
        report = compare(pred, pd.read_csv(ref).query("fold in @args.folds"))
        write(args.out / "comparison.json", report)
        print(report)
        if report["max_abs_error"] > 1e-5 or report["changed_decisions"]:
            raise SystemExit(
                "Replay outside strict tolerance. Review device, precision and versions."
            )


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
