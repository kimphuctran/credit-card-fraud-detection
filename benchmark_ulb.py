"""Reproducible normal-only benchmark on the ULB/Worldline credit card dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_curve, precision_recall_curve
from fraud import FraudDetectors, evaluate, upper_limit

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATASET = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
ALPHAS = (0.01, 0.05, 0.085, 0.16)
SEED = 2026

def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with partial.open("wb") as stream, urllib.request.urlopen(URL, timeout=120) as response:
            shutil.copyfileobj(response, stream)
        if checksum(partial) != SHA256:
            raise ValueError("Downloaded file fails the reference SHA-256 check")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)

def read_ulb(path):
    if checksum(path) != SHA256:
        raise ValueError("Expected the verified ULB/Worldline CSV; use --download to obtain it")
    df = pd.read_csv(path)
    if df.shape != (284807, 31) or df.Class.value_counts().to_dict() != {0: 284315, 1: 492}:
        raise ValueError("Dataset dimensions or label counts differ from the reference")
    z = df[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(z).all() or np.any(z[:, -1] < 0):
        raise ValueError("Invalid input values")
    z[:, -1] = np.log1p(z[:, -1])
    y = df.Class.to_numpy(dtype=bool)
    # The split preserves identical model-feature vectors together for the
    # randomized evaluation (Time is excluded from all model inputs).
    keys = pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()
    return df.Time.to_numpy(dtype=float), z, y, keys

def split_indices(times, y, keys, seed=SEED):
    """Predetermined chronological and case-control protocols.

    The random protocol keeps complete groups of identical model input rows
    together. Two hundred real fraudulent records are reserved without
    consulting scores; all other fraud records are unused in that protocol.
    """
    a,b = np.quantile(times, [0.6, 0.8])
    chrono = dict(fit=np.flatnonzero((times < a) & ~y),
                  cal=np.flatnonzero((times >= a) & (times < b) & ~y),
                  test=np.flatnonzero(times >= b), balanced=None,
                  fit_end=float(a), test_start=float(b))
    rng = np.random.default_rng(seed)
    fraud = rng.permutation(np.flatnonzero(y))[:200]
    # Route any normal rows sharing a model input with the reserved fraud
    # records to the test set. Other duplicate groups remain intact.
    norm = np.flatnonzero(~y)
    forced = np.isin(keys[norm], keys[fraud])
    free = norm[~forced]
    groups, inverse, counts = np.unique(keys[free], return_inverse=True, return_counts=True)
    group_order = rng.permutation(len(groups))
    cum = np.cumsum(counts[group_order])
    nfit = np.searchsorted(cum, int(0.5 * len(norm)), side="left") + 1
    ncal = np.searchsorted(cum, int(0.6 * len(norm)), side="left") + 1
    membership = np.full(len(groups), 2)
    membership[group_order[:nfit]] = 0
    membership[group_order[nfit:ncal]] = 1
    fit = free[membership[inverse] == 0]
    cal = free[membership[inverse] == 1]
    normal_test = np.r_[free[membership[inverse] == 2], norm[forced]]
    normal_test = rng.permutation(normal_test)
    if len(normal_test) < 200 or len(fraud) != 200: raise ValueError("Insufficient held-out records")
    test = np.r_[normal_test, fraud]
    # Balanced indices refer to the full randomized holdout, never training.
    balanced = np.r_[np.arange(200), np.arange(len(normal_test), len(test))]
    randomized = dict(fit=fit, cal=cal, test=test, balanced=balanced)
    for p in (chrono, randomized):
        if y[p["fit"]].any() or y[p["cal"]].any(): raise AssertionError("Training must contain only known normal rows")
        if len(np.unique(np.r_[p["fit"],p["cal"],p["test"]])) != sum(len(p[k]) for k in ("fit","cal","test")):
            raise AssertionError("Partition overlap")
    if len(np.intersect1d(keys[fit], np.r_[keys[cal],keys[test]])) or len(np.intersect1d(keys[cal],keys[test])):
        raise AssertionError("Randomized split contains a duplicate input across partitions")
    return {"chronological": chrono, "randomized": randomized}

def record_metrics(y, scores, calibration, alpha):
    return {name: evaluate(y, s, upper_limit(calibration[name], alpha)) for name,s in scores.items()}

def build_view(labels, scores, calibration, alpha_values):
    return {"test_transactions":len(labels),"fraud":int(labels.sum()),"legitimate":int((~labels).sum()),
            "metrics":{str(a):record_metrics(labels,scores,calibration,a) for a in alpha_values}}

def plot_view(output, title, labels, scores, view):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(11.8,4.9),layout="constrained")
    colors = ("#087d79","#c17a3e")
    metrics=view["metrics"]["0.05"]
    for (name, s),col in zip(scores.items(), colors):
        r=metrics[name];fpr,tpr,_=roc_curve(labels,s);precision,recall,_=precision_recall_curve(labels,s)
        axes[0].plot(fpr,tpr,color=col,lw=2,label=f"{name} · AUC {r['roc_auc']:.3f}")
        axes[0].scatter(r["fpr"],r["recall"],color=col,s=42,zorder=3)
        axes[1].plot(recall,precision,color=col,lw=2,label=f"{name} · AP {r['average_precision']:.3f}")
        axes[1].scatter(r["recall"],r["precision"],color=col,s=42,zorder=3)
    axes[0].plot([0,1],[0,1],":",c="#8297a3")
    axes[0].set(xlabel="False-positive rate",ylabel="Recall",title="Receiver operating characteristic")
    axes[1].axhline(labels.mean(),ls=":",color="#8297a3",label="Fraud prevalence")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall curve")
    for a in axes:
        a.legend(frameon=False,fontsize=9);a.set(xlim=(0,1.02),ylim=(0,1.02))
        a.spines[["top","right"]].set_visible(False);a.grid(alpha=.15)
    fig.suptitle(title,fontsize=19,fontweight="bold",color="#142d42")
    fig.get_layout_engine().set(rect=(0,.06,1,.94))
    fig.text(.5,.015,f"{len(labels):,} transactions · {labels.sum():,} frauds · markers: normal-calibration level 5%",ha="center",fontsize=10,color="#50677b")
    fig.savefig(output,dpi=150,bbox_inches="tight")
    plt.close(fig)

def benchmark(path, output, seed=SEED):
    times,z,y,keys=read_ulb(path)
    protocols=split_indices(times,y,keys,seed)
    summary={"dataset":"ULB / Worldline, September 2013","source":DATASET,"download":URL,"sha256":SHA256,
             "transactions":len(y),"fraud":int(y.sum()),"legitimate":int((~y).sum()),
             "seed":seed,"ocsvm_fit_cap":12000,"nu":0.05,"calibration_levels":list(ALPHAS),
             "features":"V1–V28 and log1p(Amount), standardization fit on legitimate fit rows; Time used only for chronological partition",
             "versions":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__,"scikit-learn":sklearn.__version__},"protocols":{},"views":{}}
    output.mkdir(parents=True,exist_ok=True)
    for name,p in protocols.items():
        fit,cal,test=p["fit"],p["cal"],p["test"]
        model=FraudDetectors(alpha=.05,seed=seed,max_ocsvm=12000).fit(z[fit],z[cal])
        calibration=model.score(z[cal]);scores=model.score(z[test])
        summary["protocols"][name]={"normal_fit":len(fit),"normal_calibration":len(cal),"ocsvm_fit":min(12000,len(fit)),
                                            "gamma":model.gamma,"support_vectors":len(model.ocsvm.support_vectors_),
                                            "covariance_shrinkage":float(model.cov.shrinkage_),"test_transactions":len(test),
                                            "test_fraud":int(y[test].sum()),"calibration_test_identical_feature_groups":len(np.intersect1d(keys[cal],keys[test])),
                                            "fit_test_identical_feature_groups":len(np.intersect1d(keys[fit],keys[test]))}
        if name=="chronological":
            summary["protocols"][name].update(fit_end_time=p["fit_end"],test_start_time=p["test_start"])
        summary["views"][name]=build_view(y[test],scores,calibration,ALPHAS)
        title="ULB credit card fraud · chronological holdout" if name=="chronological" else "ULB credit card fraud · randomized holdout"
        plot_view(output/f"{name}.png",title,y[test],scores,summary["views"][name])
        if p["balanced"] is not None:
            b=p["balanced"];bs={k:s[b] for k,s in scores.items()}
            summary["views"]["balanced"]=build_view(y[test[b]],bs,calibration,ALPHAS)
            plot_view(output/"balanced.png","ULB credit card fraud · balanced 200 + 200",y[test[b]],bs,summary["views"]["balanced"])
        print(name,summary["protocols"][name],flush=True)

    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (output/"metrics.csv").open("w",newline="") as stream:
        fieldnames=["view","calibration_alpha","method","test_transactions","fraud","legitimate","threshold","tp","tn","fp","fn","recall","fpr","precision","accuracy","f1","roc_auc","average_precision"]
        writer=csv.DictWriter(stream,fieldnames=fieldnames);writer.writeheader()
        for name,view in summary["views"].items():
            for a,items in view["metrics"].items():
                for method,metrics in items.items():
                    writer.writerow(dict(view=name,calibration_alpha=a,method=method,test_transactions=view["test_transactions"],fraud=view["fraud"],legitimate=view["legitimate"],**metrics))
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,default=Path("data/creditcard.csv"))
    parser.add_argument("--download",action="store_true",help="Download the public reference file if absent")
    parser.add_argument("--output",type=Path,default=Path("results/ulb"))
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    if args.download and not args.csv.exists(): download(args.csv)
    s=benchmark(args.csv,args.output,args.seed)
    for name,v in s["views"].items():
        print(name,json.dumps(v["metrics"]["0.05"],indent=2))
