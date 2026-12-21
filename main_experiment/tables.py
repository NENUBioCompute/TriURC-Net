"""Tabular data shared by the spreadsheet builder and Linux template refresh."""
import json
from pathlib import Path
import sys

def model(folder):
    data=json.loads((folder/"tables.json").read_text(encoding="utf8"))
    fields=data["fields"]
    def name(x):
        return (data["patterns"] if x.get("scene")=="native" else data["labels"])[x["mode"]]
    scenes={"natural":"Natural","paired":"Complete","missing":"Incomplete","dual":"Both scans","native":"Observed"}
    names={"all":"All visits","M":"MRI only","P":"PET only","MP":"Both scans","partial":"Partial clinical","one":"One scan"}
    def keys(x):
        return [scenes[x["scene"]],names[x["mode"]] if x["scene"]=="native" else name(x)]
    def vals(x,cols):
        return [x[c] if x[c] is not None else "n.a." for c in cols]
    tabs=[]
    synthetic = data["audit"].get("synthetic", False)
    def add(tab,title,note,head,rows,first,last,wide):
        if synthetic:
            title = "Synthetic demo | " + title
            if tab == "Methods":
                note = "Software demonstration using fictional records. Scores have no clinical interpretation."
                notes = {
                    "Clinical fields": "Simulated age, sex, years of education and APOE4 count.",
                    "SMCI-PMCI": "These are artificial labels. No longitudinal participant data were used.",
                    "Source": "Synthetic generator with seed " + str(data["audit"]["synthetic_seed"]) +
                              (". One epoch per stage." if data["audit"]["quick"] else ". Full training schedule."),
                }
                rows = [[key, notes.get(key, value)] for key, value in rows]
        tabs.append(dict(tab=tab,title=title,note=note,head=head,rows=rows,first=first,last=last,wide=wide))
    order=["natural","missing","paired","dual","native"]
    def sort(x):
        return order.index(x["scene"]),x["mode"]!="MPC"
    rows=sorted(data["metrics"],key=sort)
    idx=["Cohort","Input or group","Task"]
    info="* Clinical alone uses a zero-context extension. Observed groups keep all recorded clinical fields. See Methods for definitions."
    add("Overview","TriURC-Net classification across four tasks",info,
        idx[:2]+fields,[keys(x)+vals(x,fields) for x in sorted(data["macro"],key=sort)],2,7,[17,24])
    add("Results","Pooled test performance by task",
        "Source: metrics.csv. The second label is positive. AUC limits are 95% subject bootstrap bounds for Natural and Complete only.",
        idx+["Visits","People","Neg.","Pos."]+fields+["AUC low","AUC high"],
        [keys(x)+[x["task"]]+vals(x,["visits","subjects","negative","positive"]+fields)+
         (vals(x,["lo","hi"]) if x["scene"] in ("natural","paired") else ["n.a."]*2) for x in rows],
        7,14,[17,24,17])
    add("Differences","Complete cases with all inputs minus each subset",
        "Source: differences.csv. Positive values favor all inputs. AUC limits are paired 95% intervals without multiplicity adjustment.",
        ["Task","Subset","Visits"]+fields+["AUC low","AUC high"],
        [[x["task"],name(x),x["visits"]]+vals(x,fields+["lo","hi"]) for x in data["differences"]],3,10,[17,24])
    add("Counts","Confusion counts at fixed validation thresholds",
        "Source: metrics.csv. Counts are visits. TN and TP are correct decisions. FP and FN are errors.",
        idx+["TN","FP","FN","TP"],[keys(x)+[x["task"]]+vals(x,["TN","FP","FN","TP"]) for x in rows],7,6,[17,24,17,13,13,13,13])
    add("Folds","Test performance in individual folds",
        "Source: folds.csv. An empty fold or a missing class can leave a metric undefined (n.a.).",
        idx+["Fold","Visits","People","Neg.","Pos."]+fields,
        [keys(x)+[x["task"]]+vals(x,["fold","visits","subjects","negative","positive"]+fields) for x in data["folds"]],8,13,[17,24,17])
    pairs=[k+"_"+s for k in fields for s in ["mean","std"]]
    add("Variation","Fold means and sample standard deviations",
        "Source: fold_stats.csv. Means and SDs use defined folds only. See Folds for individual values. Pooled estimates are in Results.",
        idx+[k.replace("_std"," SD").replace("_mean"," avg") for k in pairs],
        [keys(x)+[x["task"]]+vals(x,pairs) for x in data["fold_stats"]],3,14,[17,24,17])
    add("Thresholds","Validation cutoffs in logit units","Source: thresholds.csv. Predict the positive class at or above the cutoff.",
        ["Task","Fold","Logit cutoff"],[vals(x,["task","fold","cutoff"]) for x in data["thresholds"]],2,2,[28,24,30])
    add("Methods","Reading the TriURC-Net results","ADNI internal validation. Each visit can contribute to multiple tasks.",
        ["Term","Definition"],[
        ["Natural","Use observed fields in each input set. Image rows require at least one of the requested scans."],
        ["Incomplete","Natural visits missing a scan or any of the four clinical fields. The same input rules apply."],
        ["Complete","Both scans and all clinical fields measured. Within each task all input sets use the same visits."],
        ["Both scans","Both scans measured. Some visits have incomplete clinical fields."],
        ["Observed","Use all real inputs. Group by actual scan availability or clinical missingness. Groups overlap."],
        ["Clinical*","No observed scan. The exploratory extension sets the image context to zero and uses training references."],
        ["Clinical fields","Age, sex, years of education and APOE4 count. Test-time availability of some APOE4 results is uncertain."],
        ["SMCI-PMCI","Near-baseline classification. Some scans were collected after the original baseline."],
        ["Overview","Arithmetic mean of four pooled task scores. A missing task makes the corresponding mean unavailable."],
        ["ACC and AUC","Fraction correctly classified and area under the ROC curve, respectively."],
        ["BACC","Average of sensitivity (SEN) and specificity (SPE). F1 refers to the positive class."],
        ["Uncertainty",f"{data['audit']['bootstrap']:,} subject bootstrap draws with fixed models. No adjustment for multiple comparisons."],
        ["Source","TriURC-Net five-fold predictions from cohort.npz and five CNDH checkpoints. See the Linux guide."]],
        2,1,[26,112])
    return tabs

if __name__=="__main__":
    folder=Path(sys.argv[1])
    (folder/"sheets.json").write_text(json.dumps(model(folder),ensure_ascii=False),encoding="utf8")
