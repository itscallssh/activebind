#!/usr/bin/env python3
"""Stage 16 -- leakage-filtered re-run of the usability screen.

MMseqs2 clusters all binder sequences at 90% identity. For every held-out slice,
any TRAINING sequence in the same 90%-identity cluster as a held-out sequence is
removed before fitting, so no near-duplicate can be memorized. We then recompute
the three surviving signals (std, iqr, mean) and realized AUROC per slice, and the
Spearman / ranking-AUROC of the screen -- pooled and per axis -- against the
original stage13 numbers.
"""
import os, warnings, hashlib; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
CLU = f"{ROOT}/dedup/clu_0.9_cluster.tsv"
OUT = f"{ROOT}/dedup/stage16_dedup_aligned.csv"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}
MINCLS = 8

def seed_of(n): return int(hashlib.md5(n.encode()).hexdigest()[:8], 16)
def lgbm(rs=0):
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        n_jobs=4, verbose=-1, random_state=rs, bagging_seed=rs, feature_fraction_seed=rs)

def main():
    fm = pd.read_parquet(FM)
    _pairs = pd.read_parquet(PAIRS)
    assert (fm["protein_id"].values == _pairs["protein_id"].values).all()
    fm = fm.copy(); fm["design_method"] = _pairs["design_method"].values; fm["author"] = _pairs["author"].values
    clu = pd.read_csv(CLU, sep="\t", header=None, names=["rep", "member"])
    m2r = dict(zip(clu.member, clu.rep))
    cluster = fm.protein_id.map(m2r).fillna(fm.protein_id).values
    feat = [c for c in fm.columns if c not in META and c not in ("design_method", "author")]
    Xdf = fm[feat].apply(pd.to_numeric, errors="coerce"); Xdf = Xdf.fillna(Xdf.median()); Xv = Xdf.values
    y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values; meth = fm["design_method"].values; auth = fm["author"].values

    def ok(m): return (y[m] == 1).sum() >= MINCLS and (y[m] == 0).sum() >= MINCLS
    slices = []
    for T in pd.unique(tgt):
        m = tgt == T;  (str(T)!="None") and ok(m) and slices.append(("target", f"T:{T}", m))
    for M in pd.unique(meth):
        m = meth == M; (str(M)!="None") and ok(m) and slices.append(("generator", f"G:{M}", m))
    for A in pd.unique(auth):
        m = auth == A; (str(A)!="None") and ok(m) and slices.append(("lab", f"L:{A}", m))

    rows = []
    for axis, name, mask in slices:
        slice_clusters = set(cluster[mask])
        tr = (~mask) & ~np.isin(cluster, list(slice_clusters))   # leakage-filtered training
        dropped = int((~mask).sum() - tr.sum())
        if (y[tr] == 1).sum() < MINCLS or (y[tr] == 0).sum() < MINCLS:
            continue
        members = [lgbm(s).fit(Xv[tr], y[tr]) for s in range(3)]
        gl = members[0].predict_proba(Xv[mask])[:, 1]
        au = roc_auc_score(y[mask], gl)
        rows.append(dict(axis=axis, slice=name, n=int(mask.sum()), dropped_train=dropped,
            auroc=float(au), std=float(gl.std()),
            iqr=float(np.subtract(*np.percentile(gl, [75, 25]))), mean=float(gl.mean())))
    df = pd.DataFrame(rows).drop_duplicates("slice").reset_index(drop=True)
    df.to_csv(OUT, index=False)
    A = df.auroc.values; u = (A >= .6).astype(int)
    print(f"LEAKAGE-FILTERED  {len(df)} slices  "
          f"(t{sum(df.axis=='target')} g{sum(df.axis=='generator')} l{sum(df.axis=='lab')})")
    print(f"mean training rows dropped per slice: {df.dropped_train.mean():.0f}  "
          f"(target slices: {df[df.axis=='target'].dropped_train.mean():.0f})\n")
    print(f"{'signal':6s}{'rho':>8s}{'rankAUROC':>11s}   per-axis rho (t/g/l)")
    for p in ["iqr", "std", "mean"]:
        rho = spearmanr(df[p].values, A)[0]
        ra = roc_auc_score(u, df[p].values) if u.min() != u.max() else float("nan")
        pa = []
        for a in ["target", "generator", "lab"]:
            s = df[df.axis == a]
            pa.append(f"{spearmanr(s[p].values, s.auroc.values)[0]:+.2f}")
        print(f"{p:6s}{rho:+8.3f}{ra:11.3f}   {' / '.join(pa)}")

if __name__ == "__main__":
    main()
