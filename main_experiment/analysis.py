"""Aggregate OOF visit predictions. Resample subjects within task and cohort."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TASKS = ["CN-AD","CN-MCI","MCI-AD","SMCI-PMCI"]
MODES = ["M","P","C","MP","MC","PC","MPC"]
LABEL = dict(M="MRI", P="PET", C="Clinical*", MP="MRI+PET", MC="MRI+Clinical",
             PC="PET+Clinical", MPC="MRI+PET+Clinical")
METRICS = ["ACC","AUC","BACC","SEN","SPE","F1"]
SCENES = dict(natural="自然队列", paired="严格完整", missing="自然缺项",
              native="实测分层", dual="双影像配对")
PATTERNS = {"all":"自然全体", "one":"缺一种影像", "M":"仅 MRI 影像",
            "P":"仅 PET 影像", "MP":"双影像", "partial":"临床有缺项"}
SEED = 20261213


def subsets(d):
    dual = d.pattern.eq("MP")
    paired = dual & d.clinical_complete
    for scene, mask in [("natural",np.ones(len(d),bool)), ("paired",paired),
                        ("missing",~paired), ("dual",dual)]:
        for m in MODES:
            yield scene, m, d[mask & d["mode"].eq(m)]
    for key, mask in [("all",np.ones(len(d),bool)), ("one",~dual), ("M",d.pattern.eq("M")),
                      ("P",d.pattern.eq("P")), ("MP",dual), ("partial",~d.clinical_complete)]:
        yield "native", key, d[mask & d["mode"].eq("MPC")]


def measure(d):
    y, p = d.target.to_numpy(), d.prediction.to_numpy()
    tn,fp,fn,tp = np.bincount(2*y+p,minlength=4).tolist()
    sen = tp/(tp+fn) if tp+fn else np.nan
    spe = tn/(tn+fp) if tn+fp else np.nan
    return dict(visits=len(y), subjects=d.subject.nunique(), negative=tn+fp, positive=tp+fn,
                ACC=(tn+tp)/len(y) if len(y) else np.nan,
                AUC=roc_auc_score(y,d.score) if (tn+fp)*(tp+fn) else np.nan,
                BACC=(sen+spe)/2, SEN=sen, SPE=spe,
                F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan, TN=tn, FP=fp, FN=fn, TP=tp)


def bootstrap_auc(y, scores, subjects, count, seed):
    """Weighted rank sum, half credit for ties. Chunk subject resampling."""
    _, ids = np.unique(subjects, return_inverse=True)
    n = ids.max()+1
    rng = np.random.default_rng(seed)
    order = scores.argsort(kind="stable")
    pos = y[order]
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order])!=0])
    result = []
    for start in range(0,count,128):
        b = min(128,count-start)
        weights = rng.multinomial(n,np.full(n,1/n),size=b)[:,ids[order]]
        a = np.add.reduceat(weights*pos, starts, axis=1)
        z = np.add.reduceat(weights*(1-pos), starts, axis=1)
        den = a.sum(1)*z.sum(1)
        numerator = (a*(z.cumsum(1)-0.5*z)).sum(1)
        result.append(np.divide(numerator,den,out=np.full(b,np.nan),where=den>0))
    return np.concatenate(result)


def summarize(df, count):
    if not set(df["mode"])==set(MODES) or df.duplicated(["row","task","mode"]).any():
        raise ValueError("Invalid input keys")
    if df.groupby("subject").fold.nunique().max()!=1:
        raise ValueError("Subject overlap")
    if not np.isfinite(df[["score","cutoff","logit"]]).all().all():
        raise ValueError("Non-finite prediction")
    if not np.array_equal(df.prediction,df.logit>=df.cutoff):
        raise ValueError("Cutoff mismatch")
    pooled, folds, contrast, samples, groups = [], [], [], {}, {}
    for scene, mode, sub in subsets(df):
        for t, task in enumerate(TASKS):
            d = sub[sub.task.eq(task)].sort_values("row")
            keys = dict(scene=scene, task=task, mode=mode)
            groups[scene,task,mode] = d
            row = dict(**keys, **measure(d))
            if scene in ("natural","paired"):
                samples[scene,task,mode] = b = bootstrap_auc(
                    d.target.values,d.score.values,d.subject.values,count,SEED+t)
                row["lo"],row["hi"] = np.nanquantile(b,[.025,.975])
            pooled.append(row)
            for i in range(1,6):
                part = d[d.fold.eq(i)]
                folds.append(dict(**keys,fold=i, **measure(part)))
    table = pd.DataFrame(pooled)
    byfold = pd.DataFrame(folds)
    for task in TASKS:
        ref = groups["paired",task,"MPC"]
        base = measure(ref)
        for m in MODES[:-1]:
            other = groups["paired",task,m]
            for key in ("row","subject","fold","target","cutoff"):
                np.testing.assert_array_equal(ref[key],other[key])
            delta = samples["paired",task,"MPC"] - samples["paired",task,m]
            lo, hi = np.nanquantile(delta,[.025,.975])
            scores = measure(other)
            contrast.append(dict(task=task, mode=m, visits=len(ref),
                              **{k:base[k]-scores[k] for k in METRICS}, lo=lo,hi=hi))
    grouped = table.groupby(["scene","mode"],sort=False)[METRICS]
    avg = grouped.mean().where(grouped.count()==len(TASKS)).reset_index()
    stats = byfold.groupby(["scene","task","mode"],sort=False)[METRICS].agg(["mean","std","count"])
    stats.columns = ["_".join(c) for c in stats.columns]
    return dict(metrics=table,macro=avg,folds=byfold,fold_stats=stats.reset_index(),
                differences=pd.DataFrame(contrast),
                thresholds=df.groupby(["task","fold"],sort=False).cutoff.first().reset_index()),groups
