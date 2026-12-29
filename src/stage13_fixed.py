#!/usr/bin/env python3
"""Stage 13 (corrected alignment) -- recompute the surrogate screen without the
row-expansion bug.

The original stage13 did fm.merge(pairs[[...]], on='protein_id'); protein_id is
non-unique in BOTH frames (113 designs recur), so the merge cartesian-expanded
some entities above the >=8-per-class floor and inflated the lab axis from 9 real
slices to 15. feature_matrix and pairs are in fact row-aligned on protein_id, so
we attach design_method/author POSITIONALLY and rebuild. This gives the correct
slice set (same construction as the official-model notebook) and lets us check
whether the canonical numbers survive.
"""
import os, warnings, hashlib; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
OUT = f"{ROOT}/dedup/stage13_fixed_slices.csv"
META = {"protein_id","target","binding_label","binding_strength","expressed","split"}
MINCLS = 8

def seed_of(n): return int(hashlib.md5(n.encode()).hexdigest()[:8],16)
def lgbm(rs=0):
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        n_jobs=4, verbose=-1, random_state=rs, bagging_seed=rs, feature_fraction_seed=rs)
def binent(p):
    p=np.clip(p,1e-6,1-1e-6); return float(np.mean(-p*np.log(p)-(1-p)*np.log(1-p)))

def main():
    fm=pd.read_parquet(FM); pairs=pd.read_parquet(PAIRS)
    assert (fm["protein_id"].values==pairs["protein_id"].values).all(), "not row-aligned"
    fm=fm.copy(); fm["design_method"]=pairs["design_method"].values; fm["author"]=pairs["author"].values
    feat=[c for c in fm.columns if c not in META and c not in ("design_method","author")]
    X=fm[feat].apply(pd.to_numeric,errors="coerce"); X=X.fillna(X.median()).values
    y=fm["binding_label"].astype(int).values
    tgt=fm["target"].values; meth=fm["design_method"].values; auth=fm["author"].values
    def ok(m): return (y[m]==1).sum()>=MINCLS and (y[m]==0).sum()>=MINCLS
    slices=[]
    for T in pd.unique(tgt):
        m=tgt==T; ok(m) and str(T)!="None" and slices.append(("target",f"T:{T}",m))
    for M in pd.unique(meth):
        m=meth==M; ok(m) and str(M)!="None" and slices.append(("generator",f"G:{M}",m))
    for A in pd.unique(auth):
        m=auth==A; ok(m) and str(A)!="None" and slices.append(("lab",f"L:{A}",m))
    rows=[]
    for axis,name,mask in slices:
        r=np.random.default_rng(seed_of(name)); tr=np.where(~mask)[0]
        perm=r.permutation(tr); ns=max(200,int(0.2*len(perm))); src,fit=perm[:ns],perm[ns:]
        members=[lgbm(s).fit(X[fit],y[fit]) for s in range(3)]
        P=np.stack([m.predict_proba(X[mask])[:,1] for m in members]); gl=P[0]
        au=roc_auc_score(y[mask],gl)
        rows.append(dict(axis=axis,slice=name,n=int(mask.sum()),base_auroc=float(au),
            std=float(gl.std()),iqr=float(np.subtract(*np.percentile(gl,[75,25]))),
            mean_score=float(gl.mean()),entropy=binent(gl),neg_disagree=float(-P.std(0).mean())))
    df=pd.DataFrame(rows).drop_duplicates("slice").reset_index(drop=True); df.to_csv(OUT,index=False)
    A=df.base_auroc.values; u=(A>=.6).astype(int)
    print(f"CORRECTED {len(df)} slices (t{sum(df.axis=='target')} g{sum(df.axis=='generator')} l{sum(df.axis=='lab')}), usable {u.sum()}/{len(df)}")
    for p in ["iqr","mean_score","std","entropy"]:
        rho,pv=spearmanr(df[p],A); ra=roc_auc_score(u,df[p].values)
        pa=' / '.join(f"{spearmanr(df[df.axis==a][p],df[df.axis==a].base_auroc)[0]:+.2f}" for a in ["target","generator","lab"])
        print(f"  {p:11s} rho={rho:+.3f} (p={pv:.3f}) rankAUROC={ra:.3f}  per-axis(t/g/l) {pa}")

if __name__=="__main__": main()
