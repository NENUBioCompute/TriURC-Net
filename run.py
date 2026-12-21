"""Run a self-contained synthetic demo or the five-fold ADNI reference experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"


def run(*args):
    command = [sys.executable, "-B", "-u", *map(str, args)]
    print("+", *command, flush=True)
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        print(f"{args[0]} exited with code {result.returncode}", file=sys.stderr)
        raise SystemExit(result.returncode)


def check_inputs(data, replay):
    from triurc.data.cohort import Cohort, check, read
    expected = read(REFERENCE / "inputs.json")
    names = ["cohort.npz"]
    if replay:
        names += ["manifest.json", "reference.csv", *(f"fold_{i}/model.pt" for i in range(1, 6))]
    missing = [name for name in names if not (data / name).is_file()]
    if missing:
        raise SystemExit(f"Missing in {data}: {', '.join(missing)}. Check --data and README.md.")
    if replay:
        manifest = read(data / "manifest.json")
        for name in names:
            if name != "manifest.json" and manifest.get(name) != expected[name]:
                raise SystemExit(f"Unexpected reference manifest entry: {name}")
    for name in names:
        if name != "manifest.json":
            check(data / name, expected[name])
    cohort = Cohort.load(data)
    print(f"Input checks passed: {len(cohort.subject)} visits, {len(set(cohort.subject))} subjects.")


def main():
    os.umask(0o077)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONUTF8"] = "1"
    os.environ.pop("PYTHONOPTIMIZE", None)
    if sys.version_info < (3, 9):
        raise SystemExit(
            f"Python {sys.version.split()[0]} at {sys.executable} is too old. "
            "Use Python 3.9, 3.10 or 3.11. Run bash setup.sh, then "
            ".venv/bin/python run.py check."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["test", "demo", "check", "smoke", "train", "replay",
                                           "infer", "report", "verify"])
    parser.add_argument("--data", type=Path, help="Study data directory (default DATA_DIR or private/)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=os.getenv("DEVICE"))
    parser.add_argument("--full", action="store_true", help="Use the full training schedule for demo")
    parser.add_argument("--output", type=Path, help="Experiment directory containing run/ and report/")
    parser.add_argument("--weights", type=Path, help="Existing retrained fold directories for infer")
    args = parser.parse_args()
    action = args.action
    demo = action == "demo"
    if args.full and not demo:
        parser.error("--full only applies to demo")
    if demo and args.data is not None:
        parser.error("demo generates its own data. Omit --data.")
    if not args.device:
        args.device = "cpu" if demo else "cuda"
    if args.weights and action != "infer":
        parser.error("--weights only applies to infer")
    if action == "test":
        run("-m", "unittest", "discover", "-s", "tests", "-v")
        return
    if action in ("report", "verify") and not args.output:
        parser.error("Pass --output with the experiment directory to reuse")
    name = "demo_full" if args.full else action
    root = (args.output or ROOT / "runs" / name).resolve()
    data = (root / "synthetic" if demo else
            (args.data or Path(os.getenv("DATA_DIR", ROOT / "private"))).resolve())
    if action not in ("demo", "report", "verify") and (root.is_relative_to(data) or data.is_relative_to(root)):
        parser.error("Keep experiment directories separate from the input data")
    work, out = root / "run", root / "report"
    weights = args.weights.resolve() if args.weights else None
    if action not in ("report", "verify"):
        replay = action == "replay" or (action == "infer" and weights is None)
        if not demo:
            check_inputs(data, replay)
        if action == "check":
            return
        # CUDA belongs to the child running each stage. Keep the launcher off the GPU.
        if weights and (weights / "manifest.json").exists():
            parser.error("For official weights use replay or infer without --weights.")
        # Keep repetitions of the same protocol resumable, never mix different protocols.
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "experiment.json"
        config = dict(action=name, device=args.device, weights=str(weights) if weights else None)
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf8")) != config:
                parser.error("Output belongs to another experiment. Choose a new --output.")
        elif work.exists() or out.exists() or (demo and data.exists()):
            parser.error("Untracked output. Choose a new --output.")
        else:
            with marker.open("x", encoding="utf8") as f:
                json.dump(config, f, indent=2)
        common = ["--data", data, "--device", args.device]
        if demo:
            from main_experiment.synthetic import generate
            generate(data)
        if action in ("train", "smoke", "demo"):
            quick = ["--quick", "--folds", "1"] if action == "smoke" else []
            if demo and not args.full:
                quick = ["--quick"]
            weights = work
            run("-m", "triurc", "pretrain", *common, "--out", work, *quick)
            run("-m", "triurc", "train", *common, "--out", work, "--weights", work, *quick)
            if action == "smoke":
                run("-m", "triurc", "evaluate", *common, "--folds", "1",
                    "--weights", work, "--out", work / "evaluation")
                return
        if weights:
            for i in range(1, 6):
                info = weights / f"fold_{i}" / "model.json"
                if (not info.is_file() or
                        json.loads(info.read_text(encoding="utf8"))["quick"] != (demo and not args.full)):
                    parser.error(f"Missing or incompatible training record: {info}")
            common += ["--weights", weights]
        run("main_experiment/infer.py", *common, "--out", work)
        if action == "infer":
            return
    locations = ["--run", work, "--out", out]
    if action != "verify":
        run("main_experiment/aggregate.py", *locations, "--bootstrap", "2000")
        run("main_experiment/figures.py", *locations)
        run("main_experiment/refresh.py", out)
    run("main_experiment/verify.py", *locations)
    print("Workbook:", out / "TriURC-Net.xlsx")
    print("Figures:", out / "figures")


if __name__ == "__main__":
    main()
