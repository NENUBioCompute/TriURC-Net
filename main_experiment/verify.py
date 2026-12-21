"""Independent checks for input coverage, metrics, workbook and deliverables."""
import argparse
from pathlib import Path
import json
import math
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, f1_score, recall_score
from analysis import TASKS, MODES, METRICS, subsets, bootstrap_auc
from aggregate import load
from tables import model

def check_macro(out, table, replay):
    keys = ["scene", "mode"]
    grouped = table.reset_index().groupby(keys)[METRICS]
    recomputed = grouped.mean().where(grouped.count() == len(TASKS))
    actual = pd.read_csv(out / "macro.csv").set_index(keys)[METRICS].sort_index()
    pd.testing.assert_frame_equal(actual, recomputed, atol=1e-12, rtol=0)
    if replay:
        path = Path(__file__).resolve().parents[1] / "reference" / "macro.csv"
        baseline = pd.read_csv(path).set_index(keys)[METRICS].sort_index()
        pd.testing.assert_frame_equal(actual.isna(), baseline.isna())
        delta = (actual - baseline).abs().max()
        print("Maximum absolute differences vs. original 34 macro rows:", delta.to_dict())
        if (delta > 1e-12).any():
            print("WARNING: aggregate values differ from the original. Review before reuse.")


def verify(run, out):
    audit,d=load(run)
    data=json.loads((out/"tables.json").read_text(encoding="utf8"))
    if any(data["audit"].get(k) != v for k,v in audit.items()):
        raise ValueError("Report does not match this joint run")
    assert data["audit"]["predictions"]==len(d)
    base=d[d["mode"].eq("MPC")]
    synthetic = audit.get("synthetic", False)
    if synthetic:
        assert "control" not in audit and d.dataset.eq("synthetic").all()
        assert (len(d), base.row.nunique(), base.subject.nunique()) == (1860, 125, 100)
        assert audit["strict"] == 50 and audit["pairing"] == {"M":25,"P":25,"MP":75}
        for name in ("metrics", "macro", "folds", "fold_stats", "thresholds", "differences"):
            assert pd.read_csv(out / (name + ".csv")).dataset.eq("synthetic").all()
    else:
        assert len(d)==25071 and base.row.nunique()==1958 and base.subject.nunique()==1763
    assert np.isfinite(d[["score","logit","cutoff"]].to_numpy()).all()
    np.testing.assert_array_equal(d.prediction,d.logit>=d.cutoff)
    if "control" in audit:
        assert audit["control"]["predictions"]==7611
    assert base.groupby("row").fold.nunique().max()==1
    assert d.groupby(["task","fold"]).cutoff.nunique().max()==1
    assert d.groupby("subject").fold.nunique().max()==1
    for m in MODES:
        rows=d[d["mode"].eq(m)]
        required=base if m in ["MPC","MP","C"] else base[base.pattern.str.contains(m[0])]
        keys=["row","task","subject","fold","pattern","clinical_complete","target","cutoff"]
        pd.testing.assert_frame_equal(*(x[keys].sort_values(keys[:2]).reset_index(drop=True)
                                        for x in (rows,required)))
    table=pd.read_csv(out/"metrics.csv").set_index(["scene","task","mode"])
    assert len(table)==136
    check_macro(out, table, "control" in audit)
    for s,m,sub in subsets(d):
        for t in TASKS:
            a=sub[sub.task.eq(t)]
            y,p=a.target,a.prediction
            pos,neg=y.sum(),len(y)-y.sum()
            sen=recall_score(y,p) if pos else np.nan
            spe=recall_score(y,p,pos_label=0) if neg else np.nan
            ranks=rankdata(a.score)
            auc=(ranks[y.eq(1)].sum()-pos*(pos+1)/2)/(pos*neg) if pos and neg else np.nan
            r=table.loc[s,t,m]
            np.testing.assert_allclose(r[METRICS].to_numpy(dtype=float),
                [accuracy_score(y,p),auc,(sen+spe)/2,sen,spe,f1_score(y,p)],atol=1e-12,rtol=0)
            assert (r.visits,r.subjects,r.negative,r.positive)==(len(y),a.subject.nunique(),neg,pos)
    # Synthetic ties, repeated subjects and one-class resamples.
    y=np.array([0,1,0,1,1])
    score=np.array([.1,.1,.3,.4,.6])
    ids=np.array([0,0,1,2,3])
    boot=bootstrap_auc(y,score,ids,80,42)
    for v,w in zip(boot,np.random.default_rng(42).multinomial(4,[.25]*4,size=80)):
        ind=np.repeat(np.arange(len(y)),w[ids])
        a,b=score[ind][y[ind]==1],score[ind][y[ind]==0]
        if len(a)*len(b):
            np.testing.assert_allclose(v,((a[:,None]>b)+.5*(a[:,None]==b)).mean())
        else:
            assert np.isnan(v)
    ns="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(out/"TriURC-Net.xlsx") as z:
        assert z.testzip() is None
        for i,tab in enumerate(model(out),1):
            root=ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
            cells={c.get("r"):c for c in root.iter(ns+"c")}
            if synthetic:
                assert cells["B2"].findtext(ns+"v").startswith("Synthetic")
            for k,row in enumerate(tab["rows"],7):
                for j,v in enumerate(row,66):
                    cell=cells[chr(j)+str(k)]
                    saved=cell.findtext(ns+"v")
                    if isinstance(v,str):
                        assert saved==v,(tab["tab"],cell.get("r"),v,saved)
                    else:
                        assert math.isclose(v,float(saved),abs_tol=1e-12,rel_tol=0)
                    if i==1 and j>=68:
                        assert "Results!" in cell.findtext(ns+"f")
    panels = sorted((out / "figures").glob("0[1-8]_*.pdf"))
    assert [p.name[:2] for p in panels] == [f"{i:02d}" for i in range(1, 9)]
    for panel in panels:
        assert panel.read_bytes().startswith(b"%PDF")
        assert panel.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print(f"Verified {len(d)} predictions, {len(table)} pooled rows, bootstrap ties, 8 sheets and 8 panels.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    verify(a.run,a.out)
