import argparse
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import summarize, METRICS, LABEL, SCENES, PATTERNS, TASKS, MODES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triurc.data.cohort import digest


def validate_joint(audit, df):
    folds = {str(i) for i in range(1, 6)}
    if (audit.get("strategy") != "joint_cndh" or audit.get("tasks") != TASKS
            or set(audit.get("weights", {})) != folds or set(audit.get("sharing", {})) != folds):
        raise ValueError("Expected five shared four-task CNDH checkpoints. Run python run.py infer first.")
    for record in audit["sharing"].values():
        mix = np.asarray(record["task_mix"])
        if mix.shape != (4, 4) or (mix < 0).any() or not np.allclose(mix.sum(1), 1):
            raise ValueError("Invalid task mixing matrix")
    expected = pd.MultiIndex.from_product([range(1, 6), TASKS, MODES])
    observed = df.groupby(["fold", "task", "mode"]).size().index
    if not expected.sort_values().equals(observed.sort_values()):
        raise ValueError("Expected all four tasks and seven input combinations in each fold")
    if df.duplicated(["row", "task", "mode"]).any() or (df.groupby(["fold","task"]).cutoff.nunique() != 1).any():
        raise ValueError("Duplicate prediction or inconsistent validation cutoff")


def load(folder):
    audit = json.loads((folder/"audit.json").read_text())
    if "control" in audit:
        ref = audit["control"]
        if ref["changed_decisions"] or ref["max_abs_error"]>1e-5:
            raise ValueError("Reference tolerance failed")
    path = folder/"predictions.csv.gz"
    if digest(path) != audit.get("prediction_sha256"):
        raise ValueError("Prediction hash missing or mismatched. Run python run.py infer first.")
    df = pd.read_csv(path,float_precision="round_trip")
    validate_joint(audit, df)
    return audit, df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=Path("runs/main"))
    p.add_argument("--out",type=Path,default=Path("results/main"))
    p.add_argument("--bootstrap",type=int,default=2000)
    a = p.parse_args()
    audit, df = load(a.run)
    tables, _ = summarize(df,a.bootstrap)
    a.out.mkdir(exist_ok=True,parents=True)
    audit.update(bootstrap=a.bootstrap, predictions=len(df))
    data = dict(audit=audit, labels=LABEL, scenes=SCENES, patterns=PATTERNS, fields=METRICS)
    for k,v in tables.items():
        if audit.get("synthetic"):
            v = v.assign(dataset="synthetic")
        v.to_csv(a.out/(k+".csv"), index=False)
        data[k] = json.loads(v.to_json(orient="records",double_precision=15))
    (a.out/"tables.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(tables["macro"].round(5).to_string(index=False))

if __name__ == "__main__":
    main()
