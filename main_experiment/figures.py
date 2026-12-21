"""Export each panel as a vector PDF and a matching PNG."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve
from analysis import TASKS, MODES, METRICS, LABEL, subsets
from aggregate import load

NAVY, TEAL, GOLD, GRAY = "#16334b","#00796f","#bf592b","#536c80"
COLORS = ["#467ac6","#df7632","#8996a1","#9161a5","#b44665","#7b8526",TEAL]
CMAP = LinearSegmentedColormap.from_list("ocean",["#f3f7fa","#c1e6e2","#459d9c","#10446a"])
mpl.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","pdf.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.spines.bottom":False,"axes.titleweight":"bold","axes.titlecolor":NAVY,
    "axes.labelcolor":GRAY,"xtick.color":GRAY,"ytick.color":GRAY,"text.color":NAVY,
    "axes.axisbelow":True,"grid.color":"#e0e9ee","xtick.major.size":0,"ytick.major.size":0})

def page(number,title,subtitle,foot,shape=(2,2),*,synthetic=False):
    fig, axes = plt.subplots(*shape,figsize=(12,8),squeeze=False)
    fig.subplots_adjust(left=.10,right=.965,top=.805,bottom=.105,wspace=.29,hspace=.42)
    source = "SYNTHETIC DEMO" if synthetic else "ADNI"
    fig.text(.043,.943,f"TRIURC-NET    /    {source}     +     FIVE-FOLD EVALUATION",color=TEAL,
             weight="bold",fontsize=10)
    fig.text(.96,.943,f"FIG.  {number:02d}",ha="right",color=TEAL,weight="bold")
    fig.text(.04,.889,title,fontsize=21,weight="bold")
    fig.text(.042,.852,subtitle,color=GRAY,fontsize=11)
    fig.text(.042,.034,foot,color=GRAY,fontsize=9.5)
    return fig,axes

def matrix(ax,vals,xlabels,ylabels,low=0,high=1,fmt=".3f"):
    ax.imshow(vals,cmap=CMAP,vmin=low,vmax=high,aspect="auto")
    ax.set_xticks(range(len(xlabels)),xlabels)
    ax.set_yticks(range(len(ylabels)),ylabels)
    ax.tick_params(length=0,pad=6)
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,format(v,fmt),ha="center",va="center",fontsize=10,
                color="white" if (v-low)/(high-low)>.68 else NAVY,weight="bold" if i==6 else "normal")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("results/main"))
    p.add_argument("--run",type=Path,default=Path("runs/main"))
    a=p.parse_args()
    audit,df=load(a.run)
    demo = audit.get("synthetic", False)
    ref=json.loads((a.out/"tables.json").read_text(encoding="utf8"))["audit"]
    if not all(ref[k]==v for k,v in audit.items()):
        raise ValueError("Mismatched run")
    dest=a.out/"figures"
    dest.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(dest/(name+".pdf"))
        fig.savefig(dest/(name+".png"),dpi=150)
        plt.close(fig)
    metrics=pd.read_csv(a.out/"metrics.csv").set_index(["scene","task","mode"]).sort_index()
    groups={(s,m):d for s,m,d in subsets(df)}
    note="* Clinical alone uses an exploratory zero-context extension. All other inputs use the original network. Scores range from 0 to 1."
    names=[LABEL[m] for m in MODES]
    for i,(s,title,desc) in enumerate([
        ("natural","Natural cohort","Input sets retain available fields. Visits without a requested image are excluded from image-based rows."),
        ("paired","Complete cases","Both scans and all four clinical fields are observed. Each panel uses identical visits for all seven input sets.")]):
        fig,axes=page(i+1,title+" by input set",desc,note,synthetic=demo)
        fig.subplots_adjust(left=.155,wspace=.5,hspace=.38)
        for ax,t in zip(axes.flat,TASKS):
            d=metrics.loc[s,t].loc[MODES]
            matrix(ax,d[METRICS].values,METRICS,names)
            counts=d.visits
            n=str(counts.max()) if counts.min()==counts.max() else f"{counts.min()}-{counts.max()}"
            ax.set_title(t+f"     /     n = {n}",loc="left",pad=10)
        save(fig,f"0{i+1}_{s}_metrics")
        fig,axes=page(i+3,title+" ROC curves",desc,
                      "* Clinical alone is exploratory. The dotted diagonal marks chance discrimination. Curves pool out-of-fold scores.",synthetic=demo)
        fig.subplots_adjust(top=.766,hspace=.53,bottom=.13,wspace=.19,left=.08)
        for ax,t in zip(axes.flat,TASKS):
            ax.grid(True)
            ax.plot([0,1],[0,1],":",color=GRAY)
            for m,col in zip(MODES,COLORS):
                d=groups[s,m]
                d=d[d.task.eq(t)]
                fpr,tpr,_=roc_curve(d.target,d.score)
                ax.plot(fpr,tpr,color=col,label=LABEL[m],lw=2.2 if m=="MPC" else 1.3,
                        ls="--" if m=="C" else "-")
            ax.set(xlim=(-.01,1.01),ylim=(-.015,1.02),xlabel="False positive rate",ylabel="Sensitivity")
            ax.set_title(t,loc="left",pad=7)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",
                   bbox_to_anchor=(.5,.843),frameon=False,ncol=7,fontsize=9.5,columnspacing=1.4)
        save(fig,f"0{i+3}_{s}_roc")
    contrasts=pd.read_csv(a.out/"differences.csv")
    fig,axes=page(5,"AUC change when adding the omitted input",
        "Complete cases only. Each point is the AUC with all three inputs minus the AUC with the indicated pair.",
        f"Intervals use {ref['bootstrap']:,} paired subject bootstrap draws per task, without multiplicity adjustment or retraining.",synthetic=demo)
    fig.subplots_adjust(left=.17,wspace=.5,hspace=.44)
    for ax,t in zip(axes.flat,TASKS):
        x=contrasts[contrasts.task.eq(t)].set_index("mode").loc[["MP","MC","PC"]]
        ax.axvline(0,color="#8ba0ac",ls="--",lw=1)
        for j,r in enumerate(x.itertuples()):
            col=TEAL if r.AUC>=0 else GOLD
            ax.plot([r.lo,r.hi],[j,j],lw=2.4,c=col)
            ax.scatter(r.AUC,j,s=55,color=col,edgecolor="white",zorder=3)
            ax.text(r.AUC,j-.23,f"{r.AUC:+.4f}",ha="center",color=col,weight="bold",fontsize=10)
        ax.set_yticks(range(3),[LABEL[m] for m in x.index])
        ax.set_ylim(2.55,-.65)
        low,high = min(0,x.lo.min(),x.AUC.min()),max(0,x.hi.max(),x.AUC.max())
        pad = max(.03, .18*(high-low))
        ax.set_xlim((min(-.05, low-pad),max(.11, high+pad)) if demo else (-.05, .11))
        ax.grid(axis="x")
        ax.set_title(t+"     /     95% CI",loc="left",pad=8)
        ax.set_xlabel("AUC difference")
    save(fig,"05_paired_difference")
    fig,axes=page(6,"Observed imaging patterns",
        "Clinical fields are kept as recorded. Bar segments show diagnostic class counts. Points show pooled AUC.",
        "Groups differ in visit composition. Differences across rows cannot isolate the effect of adding a scan.",(4,2),synthetic=demo)
    fig.subplots_adjust(left=.2,hspace=.49,wspace=.13,top=.775)
    for (left,right),t in zip(axes,TASKS):
        d=metrics.loc["native",t].loc[["M","P","MP"]]
        y=np.arange(3)
        for ax in (left,right):
            ax.set_ylim(2.52,-.52)
            ax.set_xticks([])
            ax.set_yticks([])
        left.set_yticks(y,["MRI only","PET only","Both scans"])
        left.barh(y,d.negative,color="#8eb8d0",height=.72)
        left.barh(y,d.positive,left=d.negative,color=TEAL,height=.72)
        left.set_xlim(0,d.visits.max()*1.18)
        left.set_title(t,loc="left",pad=6)
        minimum = 0 if demo else .5
        right.set_xlim(minimum,1.15 if demo else 1.05)
        right.set_xticks(np.linspace(minimum,1,6))
        right.grid(axis="x")
        for j,r in enumerate(d.itertuples()):
            left.text(r.negative/2,j,str(r.negative),ha="center",va="center")
            left.text(r.negative+r.positive/2,j,str(r.positive),ha="center",va="center",color="white")
            left.text(r.visits+(d.visits.max()*.03 if demo else 7),j,str(r.visits),va="center",weight="bold")
            right.plot([.5,r.AUC],[j,j],color="#b3cecc",lw=3)
            right.scatter(r.AUC,j,color=NAVY,s=38)
            right.text(r.AUC+.015,j,f"{r.AUC:.3f}",va="center")
    fig.text(.2,.818,"Negative visits",color="#457493",weight="bold")
    fig.text(.35,.818,"Positive visits",color=TEAL,weight="bold")
    fig.text(.61,.818,"Area under the ROC curve",weight="bold")
    save(fig,"06_observed_patterns")
    fig,axes=page(7,"Classification at the validation thresholds",
        "All available inputs. Each cell gives the visit count and percentage within the true class.",
        "Rows show true labels. Columns show predicted labels. The second label in each task is positive.",(2,4),synthetic=demo)
    fig.subplots_adjust(top=.765,left=.105,right=.97,wspace=.4,hspace=.59,bottom=.125)
    for row,s in enumerate(["natural","paired"]):
        for ax,t in zip(axes[row],TASKS):
            r=metrics.loc[s,t,"MPC"]
            v=r[["TN","FP","FN","TP"]].to_numpy(dtype=float).reshape(2,2)
            rates=v/v.sum(1,keepdims=True)
            ax.imshow(rates,aspect="auto",cmap=CMAP,vmin=0,vmax=1)
            for (k,j),val in np.ndenumerate(rates):
                ax.text(j,k,f"{v[k,j]:.0f}\n{val:.1%}",ha="center",va="center",fontsize=12,
                        weight="bold",color="white" if val>.68 else NAVY)
            ax.set_xticks([0,1],t.split("-"))
            ax.set_yticks([0,1],t.split("-"))
            ax.set_title(f"{t}    n = {int(r.visits)}",fontsize=10.5,pad=9)
        fig.text(.046,.803-.397*row,["Natural cohort","Complete cases"][row],weight="bold",color=TEAL,fontsize=12)
    save(fig,"07_confusion")
    fig,axes=page(8,"Variation across held-out folds",
        "Each column is one test fold. Each cell shows AUC with all available inputs.",
        "The main tables pool predictions across the five folds before computing AUC. The unweighted fold average is a separate summary.",(2,1),synthetic=demo)
    fig.subplots_adjust(left=.17,right=.94,hspace=.48)
    folds=pd.read_csv(a.out/"folds.csv")
    for ax,s,title in zip(axes.flat,["natural","paired"],["Natural cohort","Complete cases"]):
        d=folds[folds.scene.eq(s)&folds["mode"].eq("MPC")].pivot(index="task",columns="fold",values="AUC")
        matrix(ax,d.loc[TASKS].values,[f"Fold {i}" for i in range(1,6)],TASKS,0 if demo else .5,1)
        ax.set_title(title,loc="left",pad=10)
    save(fig,"08_folds")

if __name__=="__main__":
    main()
