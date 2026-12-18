"""Normal-only credit-card fraud scoring with OCSVM and a Hotelling T² chart."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

def upper_limit(scores,alpha):
    scores=np.sort(np.asarray(scores,dtype=float))
    if scores.ndim!=1 or not np.isfinite(scores).all() or not 0<alpha<1:raise ValueError("Invalid scores or alpha")
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    if k>len(scores):raise ValueError("Calibration set too small for requested false-alarm level")
    return float(scores[k-1])

def select_gamma(X):
    """Normal-only near/far Gaussian contrast; deterministic bounded search."""
    U=np.unique(X,axis=0)
    if len(U)<3:raise ValueError("Need at least three distinct observations")
    D=cdist(U,U,"sqeuclidean")
    far=D.max(1);np.fill_diagonal(D,np.inf);near=D.min(1)
    scale=np.sqrt(np.median(far[far>0]))
    def fun(t):
        sigma2=np.exp(2*t);return np.mean(2*(np.exp(-far/(2*sigma2))-np.exp(-near/(2*sigma2))))
    g=np.linspace(np.log(scale)-8,np.log(scale)+3,101);i=int(np.argmin([fun(t) for t in g]))
    opt=minimize_scalar(fun,bounds=(g[max(i-1,0)],g[min(i+1,len(g)-1)]),method="bounded")
    return float(.5*np.exp(-2*opt.x))

class FraudDetectors:
    """Fit on known normal transactions; score one row or a batch after calibration."""
    def __init__(self, alpha=.01, nu=.05, seed=42, max_ocsvm=3000):
        if not 0<alpha<1 or not 0<nu<1 or max_ocsvm<10:raise ValueError("Invalid alpha, nu or fit cap")
        self.alpha=alpha;self.nu=nu;self.seed=seed;self.cap=max_ocsvm
    @staticmethod
    def validate(x):
        x=np.asarray(x,dtype=float)
        if x.ndim==1:x=x.reshape(1,-1)
        if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():raise ValueError("Expected a finite nonempty feature matrix")
        return x
    def fit(self, normal_fit, normal_calibration):
        X=self.validate(normal_fit);C=self.validate(normal_calibration)
        if len(X)<10 or X.shape[1]!=C.shape[1]:raise ValueError("Incompatible fit or calibration matrix")
        self.scaler=StandardScaler().fit(X);z=self.scaler.transform(X)
        rng=np.random.default_rng(self.seed);subset=z[rng.choice(len(z),min(len(z),self.cap),replace=False)]
        self.gamma=select_gamma(subset[:min(len(subset),1500)])
        self.ocsvm=OneClassSVM(gamma=self.gamma,nu=self.nu,tol=1e-6).fit(subset)
        # Shrinkage is an explicit numerical modernization of ordinary T².
        self.cov=LedoitWolf().fit(z)
        self.thresholds={key:upper_limit(value,self.alpha) for key,value in self.score(C).items()}
        return self
    def score(self,X):
        z=self.scaler.transform(self.validate(X));delta=z-self.cov.location_
        return {"OCSVM":-self.ocsvm.decision_function(z).ravel(),
                "Hotelling T2":np.einsum("ni,ij,nj->n",delta,self.cov.precision_,delta)}
    def predict(self,X):
        return {key:value>self.thresholds[key] for key,value in self.score(X).items()}

def synthetic(seed):
    rng=np.random.default_rng(seed); dim=8
    L=.35*np.ones((dim,dim))+.8*np.eye(dim)
    def normal(n):return rng.normal(size=(n,dim))@L
    train,cal=normal(6000),normal(3000);test=normal(6000)
    # Rare synthetic fraud occupies a mixture of overlapping shifted regimes.
    labels=np.zeros(len(test),dtype=bool);idx=np.sort(rng.choice(len(test),120,replace=False));labels[idx]=True
    shifts=np.array([[2.2,-1.7,1.3,0,0,0,0,0],[0,0,0,-2.5,2.4,0,0,0],[1.5,0,0,0,0,2.3,-1.5,0]])
    test[idx]+=shifts[rng.integers(0,len(shifts),len(idx))]
    return train,cal,test,labels

def read_csv(path):
    """Kaggle-style CSV: chronological 60/20/20 split; only normal fit/cal rows."""
    import pandas as pd
    df=pd.read_csv(path)
    required=["Time","Class","Amount"]+[f"V{i}" for i in range(1,29)]
    if not set(required).issubset(df.columns):raise ValueError("CSV requires Time, Class, Amount, V1..V28")
    if not df.Class.isin([0,1]).all():raise ValueError("Class must contain only 0 and 1")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():raise ValueError("Non-finite transaction values")
    df=df.sort_values("Time",kind="stable")
    # Keep equal timestamps in the same partition.
    a,b=np.quantile(df.Time,[.6,.8]);f=df[df.Time<a];c=df[(df.Time>=a)&(df.Time<b)];t=df[df.Time>=b]
    cols=[f"V{i}" for i in range(1,29)]+["Amount"]
    return f[f.Class==0][cols].to_numpy(),c[c.Class==0][cols].to_numpy(),t[cols].to_numpy(),t.Class.to_numpy(dtype=bool)

def evaluate(y,s,threshold):
    a=s>threshold;tp=int(np.sum(y&a));tn=int(np.sum(~y&~a));fp=int(np.sum(~y&a));fn=int(np.sum(y&~a))
    if not (tp+fn and tn+fp):raise ValueError("Evaluation needs both label classes")
    return dict(threshold=threshold,tp=tp,tn=tn,fp=fp,fn=fn,recall=tp/(tp+fn),fpr=fp/(fp+tn),precision=tp/max(tp+fp,1),accuracy=(tp+tn)/len(y),f1=2*tp/max(2*tp+fp+fn,1),roc_auc=float(roc_auc_score(y,s)),average_precision=float(average_precision_score(y,s)))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--csv",type=Path);parser.add_argument("--output",type=Path,default=Path("runs/example"));parser.add_argument("--seed",type=int,default=42);parser.add_argument("--alpha",type=float,default=.01);parser.add_argument("--max-ocsvm",type=int,default=3000)
    args=parser.parse_args()
    X,C,T,y=read_csv(args.csv) if args.csv else synthetic(args.seed)
    model=FraudDetectors(alpha=args.alpha,seed=args.seed,max_ocsvm=args.max_ocsvm).fit(X,C)
    s=model.score(T)
    summary=dict(dataset="user-provided chronological CSV" if args.csv else "synthetic",seed=args.seed,alpha=args.alpha,fit_count=len(X),calibration_count=len(C),test_count=len(T),fraud_count=int(y.sum()),gamma=model.gamma,methods={k:evaluate(y,v,model.thresholds[k]) for k,v in s.items()})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11.5,5),layout="constrained")
    colors=["#087d79","#c17a3e"]
    for (name,score),col in zip(s.items(),colors):
        r=summary["methods"][name];fpr,tpr,_=roc_curve(y,score);p,re,_=precision_recall_curve(y,score)
        ax[0].plot(fpr,tpr,lw=2,c=col,label=f"{name} · AUC {r['roc_auc']:.3f}");ax[0].scatter(r["fpr"],r["recall"],c=col)
        ax[1].plot(re,p,lw=2,c=col,label=f"{name} · AP {r['average_precision']:.3f}");ax[1].scatter(r["recall"],r["precision"],c=col)
    ax[0].plot([0,1],[0,1],":",c="#8297a3");ax[0].set(xlabel="False-positive rate",ylabel="Recall",title="ROC curve")
    ax[1].axhline(y.mean(),ls=":",color="#8297a3",label="Fraud prevalence");ax[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall curve")
    for a in ax:a.legend(frameon=False,fontsize=9);a.set(xlim=(0,1.02),ylim=(0,1.02));a.spines[["top","right"]].set_visible(False);a.grid(alpha=.15)
    fig.suptitle("Credit card fraud detection · calibrated one-class scores",fontsize=18,fontweight="bold")
    fig.get_layout_engine().set(rect=(0,.06,1,.94));fig.text(.5,.015,f"{summary['dataset']} · {len(T):,} test transactions · {y.sum()} fraud labels · dots: fixed calibration thresholds",ha="center",fontsize=10)
    fig.savefig(args.output/"benchmark.png",dpi=150)
    # Export scores only for the synthetic fixture; real transaction data stay local.
    if not args.csv:
        with (args.output/"scores.csv").open("w",newline="") as stream:
            w=csv.writer(stream);w.writerow(["transaction","fraud","ocsvm_score","t2_score"])
            w.writerows(zip(range(len(y)),y.astype(int),s["OCSVM"],s["Hotelling T2"]))
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
