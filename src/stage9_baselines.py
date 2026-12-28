#!/usr/bin/env python3
"""
ActiveBind Stage 9 -- the DECISIVE test for the a-priori usability screen.

Question: is the oracle score's standard deviation (std) actually a better
label-free predictor of realized transfer AUROC than (a) established
unsupervised accuracy-estimation baselines and (b) trivially-correlated
confounds (mean score, slice size, class balance)?

We reuse Stage 8's exact slice construction (leave-one-entity-out on targets,
generators, labs; cells kept separate and excluded from the clean analysis)
and frozen LightGBM oracle. For each held-out slice we compute, using NO labels
from that slice, a panel of label-free predictors on the unlabelled pool:

  std            std of oracle scores g            (ours)
  entropy        mean binary entropy of g          (ours, exploratory)
  neg_meanconf   -mean(max(g,1-g))  (so higher = more usable, like std)   (Hendrycks max-softmax, sign-flipped)
  score_range    IQR of g                          (dispersion control)
  ATC            Average Thresholded Confidence predicted accuracy (Garg et al. 2022)
  DoC            Difference of Confidences predicted accuracy       (Guillory et al. 2021)
  disagree       -mean ensemble disagreement (5 seeds)  (higher = more usable)  (Jiang/Baek family)
  domainAUC      -(train-vs-slice domain-classifier AUC)  (covariate-shift; higher = less shift = more usable)
  mean_score     mean(g)                           (confound)

Then:
  * Spearman(each predictor, realized AUROC) with bootstrap 95% CI, on the 31
    CLEAN slices (targets+generators+labs; cells excluded) and on all 41.
  * Usability (AUROC>=0.6) ranking AUROC for each predictor.
  * PARTIAL Spearman of std vs realized AUROC controlling for
    {mean_score, n, pos_frac} -- does std add anything beyond the confounds?
  * Same partial control applied to every predictor, head to head.

Every number comes from this seeded script.
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
OUT = f"{ROOT}/activebind/results/stage9_baselines.csv"
OUT2 = f"{ROOT}/activebind/results/stage9_predictor_ranking.csv"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}
MINCLS = 8
SEED = 0
rng0 = np.random.default_rng(SEED)


def lgbm(seed=0, **kw):
    p = dict(n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=20,
             subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=4,
             verbose=-1, random_state=seed)
    p.update(kw)
    return lgb.LGBMClassifier(**p)


def binent(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-p * np.log(p) - (1 - p) * np.log(1 - p)))


def atc_predacc(src_conf, src_correct, tgt_conf):
    """Garg et al. 2022 ATC: pick threshold t so that the fraction of SOURCE
    points below t equals the source ERROR rate; predicted target accuracy is
    the fraction of TARGET points with confidence >= t."""
    err = 1.0 - src_correct.mean()
    # threshold = err-quantile of source confidences
    t = np.quantile(src_conf, np.clip(err, 0, 1))
    return float((tgt_conf >= t).mean())


def doc_predacc(src_acc, src_conf, tgt_conf):
    """Guillory et al. 2021 Difference of Confidences: predicted target accuracy
    = source accuracy - (mean source confidence - mean target confidence)."""
    return float(src_acc - (src_conf.mean() - tgt_conf.mean()))


def partial_spearman(a, b, controls):
    """Spearman partial correlation of a and b given control matrix (list of
    arrays), computed on ranks via linear residualization."""
    ra = rankdata(a).reshape(-1, 1)
    rb = rankdata(b).reshape(-1, 1)
    C = np.column_stack([rankdata(c) for c in controls]) if controls else None
    if C is None:
        return spearmanr(a, b)[0]
    ra_res = ra.ravel() - LinearRegression().fit(C, ra).predict(C).ravel()
    rb_res = rb.ravel() - LinearRegression().fit(C, rb).predict(C).ravel()
    # Pearson on residual ranks == partial Spearman
    if ra_res.std() < 1e-12 or rb_res.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra_res, rb_res)[0, 1])


def main():
    fm = pd.read_parquet(FM)
    meta = pd.read_parquet(PAIRS)[["protein_id", "design_method", "author"]]
    fm = fm.merge(meta, on="protein_id", how="left")
    feat = [c for c in fm.columns if c not in META and c not in ("design_method", "author")]
    Xdf = fm[feat].apply(pd.to_numeric, errors="coerce")
    Xdf = Xdf.fillna(Xdf.median())
    Xv = Xdf.values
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
        tr_full = np.where(~mask)[0]
        # source split of the training pool for ATC/DoC (20% held back)
        perm = rng0.permutation(tr_full)
        n_src = max(200, int(0.2 * len(perm)))
        src_idx = perm[:n_src]; fit_idx = perm[n_src:]

        o = lgbm(seed=0); o.fit(Xv[fit_idx], y[fit_idx])
        gl = o.predict_proba(Xv[mask])[:, 1]               # target (held-out) scores
        src = o.predict_proba(Xv[src_idx])[:, 1]           # source scores
        auroc = roc_auc_score(y[mask], gl)

        # confidences = max(p, 1-p); correctness at 0.5 threshold
        tgt_conf = np.maximum(gl, 1 - gl)
        src_conf = np.maximum(src, 1 - src)
        src_pred = (src >= 0.5).astype(int)
        src_correct = (src_pred == y[src_idx]).astype(int)
        src_acc = src_correct.mean()

        atc = atc_predacc(src_conf, src_correct, tgt_conf)
        doc = doc_predacc(src_acc, src_conf, tgt_conf)

        # ensemble disagreement (5 seeds, subsampled trees) on target pool
        preds = []
        for s in range(5):
            oe = lgbm(seed=s, subsample=0.7, colsample_bytree=0.7)
            oe.fit(Xv[fit_idx], y[fit_idx])
            preds.append((oe.predict_proba(Xv[mask])[:, 1] >= 0.5).astype(int))
        P = np.array(preds)
        # mean pairwise disagreement
        dis = np.mean([(P[i] != P[j]).mean() for i in range(5) for j in range(i + 1, 5)])

        # domain-classifier AUC: train vs this slice in feature space
        # balance: sample equal n from train
        k = int(mask.sum())
        tr_samp = rng0.choice(tr_full, size=min(k, len(tr_full)), replace=False)
        Xd = np.vstack([Xv[tr_samp], Xv[mask]])
        yd = np.r_[np.zeros(len(tr_samp)), np.ones(k)]
        dperm = rng0.permutation(len(yd)); cut = int(0.7 * len(yd))
        dc = lgbm(seed=0, n_estimators=120)
        dc.fit(Xd[dperm[:cut]], yd[dperm[:cut]])
        try:
            domauc = roc_auc_score(yd[dperm[cut:]], dc.predict_proba(Xd[dperm[cut:]])[:, 1])
        except Exception:
            domauc = 0.5

        rows.append(dict(
            axis=axis, slice=name, n=int(mask.sum()), pos=int(y[mask].sum()),
            pos_frac=float(y[mask].mean()), base_auroc=float(auroc),
            std=float(np.std(gl)), entropy=binent(gl),
            neg_meanconf=float(-tgt_conf.mean()),
            score_iqr=float(np.subtract(*np.percentile(gl, [75, 25]))),
            ATC=atc, DoC=doc, neg_disagree=float(-dis),
            neg_domainAUC=float(-domauc), mean_score=float(np.mean(gl)),
        ))

    df = pd.DataFrame(rows).drop_duplicates("slice").reset_index(drop=True)
    df.to_csv(OUT, index=False)

    clean = df[df.axis != "cell"].reset_index(drop=True)
    print(f"TOTAL slices {len(df)} | CLEAN (no cells) {len(clean)} | by axis:")
    print(clean.axis.value_counts().to_string()); print()

    predictors = ["std", "entropy", "neg_meanconf", "score_iqr", "ATC", "DoC",
                  "neg_disagree", "neg_domainAUC", "mean_score"]

    def boot_ci(xv, yv, n=5000):
        b = []
        for _ in range(n):
            idx = rng0.integers(0, len(xv), len(xv))
            if yv[idx].std() < 1e-9 or np.asarray(xv)[idx].std() < 1e-9: continue
            b.append(spearmanr(np.asarray(xv)[idx], yv[idx])[0])
        return np.percentile(b, [2.5, 97.5])

    print("=== CLEAN 31: predictor vs realized AUROC ===")
    print(f"{'predictor':14s} {'rho':>7s} {'p':>9s} {'95% CI':>18s} {'rankAUROC':>10s} {'partial_rho*':>12s}")
    rank_rows = []
    u = (clean.base_auroc.values >= 0.6).astype(int)
    for pr in predictors:
        xv = clean[pr].values; yv = clean.base_auroc.values
        rho, p = spearmanr(xv, yv)
        lo, hi = boot_ci(xv, yv)
        try:
            rauc = roc_auc_score(u, xv) if u.min() != u.max() else float("nan")
        except Exception:
            rauc = float("nan")
        # partial Spearman controlling for the confounds (exclude the control itself)
        controls = [clean.mean_score.values, clean.n.values.astype(float),
                    clean.pos_frac.values]
        if pr == "mean_score":
            controls = [clean.n.values.astype(float), clean.pos_frac.values]
        pr_rho = partial_spearman(xv, yv, controls)
        print(f"{pr:14s} {rho:+7.3f} {p:9.1e} [{lo:+.2f},{hi:+.2f}]   {rauc:10.3f} {pr_rho:+12.3f}")
        rank_rows.append(dict(predictor=pr, rho=rho, p=p, ci_lo=lo, ci_hi=hi,
                              rank_auroc=rauc, partial_rho=pr_rho))

    pd.DataFrame(rank_rows).to_csv(OUT2, index=False)

    print("\n* partial_rho = Spearman(predictor, AUROC) controlling for "
          "{mean_score, n, pos_frac} (mean_score controls for {n, pos_frac}).")

    print("\n=== ALL 41 (incl. leaky cells): headline predictors ===")
    for pr in ["std", "entropy", "ATC", "DoC", "mean_score"]:
        rho, p = spearmanr(df[pr].values, df.base_auroc.values)
        print(f"  {pr:14s} rho={rho:+.3f} p={p:.1e}")

    # egfr fact check
    print("\n=== fact check: target slices std vs usability ===")
    ts = clean[clean.slice.str.startswith("T:")][["slice", "n", "pos", "std", "base_auroc"]]
    print(ts.sort_values("std").to_string(index=False))
    print("\nWROTE", OUT, "and", OUT2)


if __name__ == "__main__":
    main()
