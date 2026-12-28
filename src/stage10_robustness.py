#!/usr/bin/env python3
"""
ActiveBind Stage 10 -- robustness revisions demanded by review.

Addresses, from the per-slice data:
 (R1) Design/slice non-independence: a PERMUTATION TEST for each predictor's
      Spearman rho (shuffle realized AUROC across slices, 10k perms), which does
      not assume the independence the analytic p-value does. We also report a
      block permutation that shuffles only within axis.
 (R2) Selection across 9 predictors: Benjamini-Hochberg correction of the nine
      p-values, and a NESTED leave-one-slice-out that re-selects the best
      predictor inside each training fold and predicts the held-out slice -- so
      the reported accuracy pays for choosing among predictors.
 (R3) Threshold sensitivity: usability LOO accuracy and ranking AUROC at
      AUROC>=0.55, 0.60, 0.65.
 (R4) ATC/DoC fairness: these estimate ACCURACY, not ranking. We correlate every
      predictor with realized slice ACCURACY (their intended target) as well as
      AUROC, so the comparison is on their home ground.
 (R6) Second, oracle-agnostic model: a logistic-regression oracle re-run through
      the identical slice loop; does the score-distribution screen still hold?

Reuses Stage 8/9 slice construction and the frozen LightGBM oracle; adds the
logistic oracle. Seeded.
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
OUT = f"{ROOT}/activebind/results/stage10_robustness.csv"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}
MINCLS = 8
rng = np.random.default_rng(0)


def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                              reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0)


def binent(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-p*np.log(p)-(1-p)*np.log(1-p)))


def atc(src_conf, src_correct, tgt_conf):
    err = 1.0 - src_correct.mean()
    t = np.quantile(src_conf, np.clip(err, 0, 1))
    return float((tgt_conf >= t).mean())


def doc(src_acc, src_conf, tgt_conf):
    return float(src_acc - (src_conf.mean() - tgt_conf.mean()))


def perm_p(x, y, obs, nperm=10000, axis=None):
    x = np.asarray(x); y = np.asarray(y); c = 0
    for _ in range(nperm):
        if axis is None:
            yp = rng.permutation(y)
        else:
            yp = y.copy()
            for a in np.unique(axis):
                m = axis == a; yp[m] = rng.permutation(y[m])
        r = spearmanr(x, yp)[0]
        if abs(r) >= abs(obs) - 1e-12: c += 1
    return (c + 1) / (nperm + 1)


def main():
    fm = pd.read_parquet(FM)
    meta = pd.read_parquet(PAIRS)[["protein_id", "design_method", "author"]]
    fm = fm.merge(meta, on="protein_id", how="left")
    feat = [c for c in fm.columns if c not in META and c not in ("design_method", "author")]
    Xdf = fm[feat].apply(pd.to_numeric, errors="coerce"); Xdf = Xdf.fillna(Xdf.median())
    Xv = Xdf.values
    y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values; meth = fm["design_method"].values; auth = fm["author"].values

    def ok(m): return (y[m] == 1).sum() >= MINCLS and (y[m] == 0).sum() >= MINCLS
    slices = []
    for T in pd.unique(tgt):
        m = tgt == T
        if ok(m): slices.append(("target", f"T:{T}", m))
    for M in pd.unique(meth):
        m = meth == M
        if ok(m): slices.append(("generator", f"G:{M}", m))
    for (T, M), _ in fm.groupby(["target", "design_method"]):
        m = (tgt == T) & (meth == M)
        if ok(m): slices.append(("cell", f"C:{T}|{M}", m))
    for A in pd.unique(auth):
        m = auth == A
        if ok(m): slices.append(("lab", f"L:{A}", m))

    rows = []
    for axis, name, mask in slices:
        tr = np.where(~mask)[0]
        perm = rng.permutation(tr); ns = max(200, int(0.2*len(perm)))
        src_idx, fit_idx = perm[:ns], perm[ns:]
        o = lgbm(); o.fit(Xv[fit_idx], y[fit_idx])
        gl = o.predict_proba(Xv[mask])[:, 1]; src = o.predict_proba(Xv[src_idx])[:, 1]
        au = roc_auc_score(y[mask], gl); acc = ((gl >= 0.5).astype(int) == y[mask]).mean()
        tc = np.maximum(gl, 1-gl); sc = np.maximum(src, 1-src)
        scor = ((src >= 0.5).astype(int) == y[src_idx]).astype(int)
        # logistic second oracle
        sca = StandardScaler().fit(Xv[fit_idx])
        lr = LogisticRegression(max_iter=300, C=1.0)
        lr.fit(sca.transform(Xv[fit_idx]), y[fit_idx])
        gl2 = lr.predict_proba(sca.transform(Xv[mask]))[:, 1]
        au2 = roc_auc_score(y[mask], gl2); acc2 = ((gl2 >= 0.5).astype(int) == y[mask]).mean()
        rows.append(dict(
            axis=axis, slice=name, n=int(mask.sum()), pos=int(y[mask].sum()),
            pos_frac=float(y[mask].mean()),
            base_auroc=float(au), base_acc=float(acc),
            std=float(np.std(gl)), mean_score=float(np.mean(gl)),
            iqr=float(np.subtract(*np.percentile(gl, [75, 25]))), entropy=binent(gl),
            ATC=atc(sc, scor, tc), DoC=doc(scor.mean(), sc, tc),
            lr_auroc=float(au2), lr_acc=float(acc2),
            lr_std=float(np.std(gl2)), lr_mean=float(np.mean(gl2)),
            lr_iqr=float(np.subtract(*np.percentile(gl2, [75, 25]))),
        ))
    df = pd.DataFrame(rows).drop_duplicates("slice").reset_index(drop=True)
    df.to_csv(OUT, index=False)
    clean = df[df.axis != "cell"].reset_index(drop=True)
    print(f"CLEAN slices {len(clean)}\n")

    preds = ["iqr", "std", "mean_score", "entropy", "ATC", "DoC"]
    ax = clean.axis.values
    A = clean.base_auroc.values; ACC = clean.base_acc.values

    # ---- R1 permutation + R2 BH ----
    print("=== R1/R2: predictor vs AUROC, permutation p (10k), BH-adjusted ===")
    ps = []
    recs = []
    for p in preds:
        x = clean[p].values; rho = spearmanr(x, A)[0]
        pperm = perm_p(x, A, rho, 10000, axis=None)
        pblock = perm_p(x, A, rho, 10000, axis=ax)
        recs.append((p, rho, pperm, pblock)); ps.append(pperm)
    # BH
    order = np.argsort(ps); m = len(ps); bh = np.empty(m)
    prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        k = m - rank
        prev = min(prev, ps[idx]*m/k); bh[idx] = prev
    print(f"{'pred':12s}{'rho':>8s}{'p_perm':>10s}{'p_block':>10s}{'p_BH':>10s}")
    for (p, rho, pp, pb), q in zip(recs, bh):
        print(f"{p:12s}{rho:+8.3f}{pp:10.4f}{pb:10.4f}{q:10.4f}")

    # ---- R2 nested LOO selection ----
    def thr_mid(xi, ui):
        if ui.min() == ui.max(): return np.median(xi)
        return (xi[ui == 1].mean()+xi[ui == 0].mean())/2
    u = (A >= 0.6).astype(int); cor = 0; chosen = {}
    for i in range(len(clean)):
        j = [k for k in range(len(clean)) if k != i]
        best, bestr = None, -1
        for p in preds:
            r = abs(spearmanr(clean[p].values[j], A[j])[0])
            if r > bestr: bestr, best = r, p
        chosen[best] = chosen.get(best, 0)+1
        xi = clean[best].values; t = thr_mid(xi[j], u[j])
        cor += int((xi[i] >= t) == u[i])
    print(f"\n=== R2 nested LOO (re-selects predictor each fold): {cor}/{len(clean)} = {100*cor/len(clean):.0f}% ===")
    print("  selected:", chosen)

    # ---- R3 threshold sensitivity ----
    print("\n=== R3 threshold sensitivity (LOO acc / rank AUROC) ===")
    for thr in (0.55, 0.60, 0.65):
        uu = (A >= thr).astype(int)
        print(f" thr={thr}: usable {uu.sum()}/{len(uu)}")
        for p in ["iqr", "std", "mean_score"]:
            x = clean[p].values; c = 0
            for i in range(len(clean)):
                j = [k for k in range(len(clean)) if k != i]
                t = thr_mid(x[j], uu[j]); c += int((x[i] >= t) == uu[i])
            ra = roc_auc_score(uu, x) if uu.min() != uu.max() else float("nan")
            print(f"    {p:11s} LOO {100*c/len(clean):3.0f}%  rankAUROC {ra:.3f}")

    # ---- R4 ATC/DoC vs ACCURACY (home ground) ----
    print("\n=== R4 predictor vs realized ACCURACY (ATC/DoC's intended target) ===")
    for p in preds + []:
        print(f"  {p:12s} vs acc: rho={spearmanr(clean[p].values, ACC)[0]:+.3f}"
              f"   vs auroc: rho={spearmanr(clean[p].values, A)[0]:+.3f}")

    # ---- R6 second oracle ----
    print("\n=== R6 second oracle (logistic regression): does the screen hold? ===")
    A2 = clean.lr_auroc.values
    print(f"  logistic mean held-out AUROC range {A2.min():.2f}-{A2.max():.2f}, usable(>=0.6) {int((A2>=0.6).sum())}/{len(A2)}")
    for p in ["lr_iqr", "lr_std", "lr_mean"]:
        rho = spearmanr(clean[p].values, A2)[0]
        ra = roc_auc_score((A2 >= 0.6).astype(int), clean[p].values) if (A2>=0.6).sum() not in (0, len(A2)) else float("nan")
        print(f"    {p:9s} vs lr AUROC: rho={rho:+.3f}  usability rankAUROC={ra:.3f}")
    # cross-oracle: does LightGBM-dispersion predict logistic usability?
    rho_cross = spearmanr(clean['std'].values, A2)[0]
    print(f"    [cross] LightGBM std vs logistic AUROC rho={rho_cross:+.3f}")
    print("\nWROTE", OUT)


if __name__ == "__main__":
    main()
