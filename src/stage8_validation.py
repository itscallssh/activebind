#!/usr/bin/env python3
"""
ActiveBind Stage 8 — INDEPENDENT VALIDATION of the a-priori applicability
detector (entropy of the oracle score distribution predicts transfer AUROC).

Addresses the N=10 weakness honestly, in three ways:
  (1) Expand to many more held-out slices on independent partitions:
      targets (4), generators (6), target x generator cells (leave-one-cell-out),
      and LABS/authors (leave-one-author-out) -- a partition the detector never
      saw. Only slices with >=8 of each class are kept (AUROC stability).
  (2) Cross-partition generalization: fit the 'usable (AUROC>=0.6)' threshold on
      ONE partition and test it on a DISJOINT partition (targets->generators,
      and labs->targets+generators). This is the out-of-sample test.
  (3) Report pooled Spearman on the large slice set with a bootstrap CI.

Every number comes from this seeded script.
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
OUT = f"{ROOT}/activebind/results/stage8_validation.csv"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}
MINCLS = 8
rng0 = np.random.default_rng(0)


def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                              reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0)


def binent(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-p * np.log(p) - (1 - p) * np.log(1 - p)))


def main():
    fm = pd.read_parquet(FM)
    meta = pd.read_parquet(PAIRS)[["protein_id", "design_method", "author"]]
    fm = fm.merge(meta, on="protein_id", how="left")
    feat = [c for c in fm.columns if c not in META and c not in ("design_method", "author")]
    X = fm[feat].apply(pd.to_numeric, errors="coerce").fillna(fm[feat].apply(pd.to_numeric, errors="coerce").median())
    Xv = X.values
    y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values; meth = fm["design_method"].values; auth = fm["author"].values

    def qualifies(mask):
        return (y[mask] == 1).sum() >= MINCLS and (y[mask] == 0).sum() >= MINCLS

    slices = []
    for T in pd.unique(tgt):
        m = tgt == T
        if qualifies(m): slices.append(("target", f"T:{T}", m))
    for M in pd.unique(meth):
        m = meth == M
        if qualifies(m): slices.append(("generator", f"G:{M}", m))
    for (T, M), sub in fm.groupby(["target", "design_method"]):
        m = (tgt == T) & (meth == M)
        if qualifies(m): slices.append(("cell", f"C:{T}|{M}", m))
    for A in pd.unique(auth):
        m = auth == A
        if qualifies(m): slices.append(("lab", f"L:{A}", m))

    rows = []
    for axis, name, mask in slices:
        tr = ~mask
        o = lgbm(); o.fit(Xv[tr], y[tr])
        gl = o.predict_proba(Xv[mask])[:, 1]
        auroc = roc_auc_score(y[mask], gl)
        rows.append(dict(axis=axis, slice=name, n=int(mask.sum()),
                         pos=int(y[mask].sum()), entropy=binent(gl),
                         score_std=float(np.std(gl)), base_auroc=auroc))
    df = pd.DataFrame(rows).drop_duplicates("slice").reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print(f"TOTAL held-out slices: {len(df)}  by axis:")
    print(df.axis.value_counts().to_string()); print()

    rho, p = spearmanr(df.entropy, df.base_auroc)
    # bootstrap CI of rho
    boot = []
    for _ in range(5000):
        idx = rng0.integers(0, len(df), len(df))
        if df.base_auroc.values[idx].std() < 1e-9: continue
        boot.append(spearmanr(df.entropy.values[idx], df.base_auroc.values[idx])[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"Pooled Spearman(entropy, base AUROC)  N={len(df)}: rho={rho:+.3f} "
          f"p={p:.1e}  95%CI[{lo:+.2f},{hi:+.2f}]")
    rho2, p2 = spearmanr(df.score_std, df.base_auroc)
    print(f"Pooled Spearman(score_std, base AUROC): rho={rho2:+.3f} p={p2:.1e}\n")

    # ---- cross-partition generalization of the usability threshold ----
    thr = 0.6
    df["usable"] = (df.base_auroc >= thr).astype(int)

    def fit_thresh(sub):
        x = sub.entropy.values; u = sub.usable.values
        if u.min() == u.max():  # one class only -> fall back to midpoint of x
            return np.median(x)
        m1 = x[u == 1].mean(); m0 = x[u == 0].mean()
        return (m1 + m0) / 2

    def eval_thresh(sub, t):
        pred = (sub.entropy.values >= t).astype(int)
        return (pred == sub.usable.values).mean(), len(sub)

    pairs = [
        ("targets -> generators", df.axis == "target", df.axis == "generator"),
        ("generators -> targets", df.axis == "generator", df.axis == "target"),
        ("labs -> targets+generators", df.axis == "lab",
         df.axis.isin(["target", "generator"])),
        ("targets+generators -> cells", df.axis.isin(["target", "generator"]),
         df.axis == "cell"),
    ]
    print("=== cross-partition usability-threshold transfer (fit on A, test on disjoint B) ===")
    for lab, A, B in pairs:
        t = fit_thresh(df[A]); acc, nB = eval_thresh(df[B], t)
        try:
            auc = roc_auc_score(df[B].usable, df[B].entropy)
        except Exception:
            auc = float("nan")
        print(f"  {lab:32s} thr={t:.3f}  test acc {acc*100:4.0f}%  (n={nB})  rankAUROC={auc:.3f}")

    # overall leave-one-slice-out accuracy on the full pool
    x = df.entropy.values; u = df.usable.values
    cor = 0
    for i in range(len(df)):
        j = [k for k in range(len(df)) if k != i]
        xi, ui = x[j], u[j]
        if ui.min() == ui.max():
            t = np.median(xi)
        else:
            t = (xi[ui == 1].mean() + xi[ui == 0].mean()) / 2
        cor += int((x[i] >= t) == u[i])
    print(f"\nFull-pool LOO usability accuracy: {cor}/{len(df)} = {100*cor/len(df):.0f}%")
    print(f"Full-pool usability ranking AUROC: {roc_auc_score(u, x):.3f}")
    print("\nWROTE", OUT)


if __name__ == "__main__":
    main()
