#!/usr/bin/env python3
"""
ActiveBind Stage 5 — A-PRIORI APPLICABILITY DOMAIN (the novel core).

Open problem: prior work (RATAN-PBind / Overath / WillItBind) MEASURES that a
transferred binder oracle collapses on a new slice, but offers no way to know
this BEFORE spending any experimental labels. We ask: from the unlabelled
held-out pool and the frozen oracle ALONE (zero labels), can we predict
  (a) whether the oracle is usable on this slice (realized AUROC >= 0.6), and
  (b) how much a small label budget will recover it?
Validated leave-one-slice-out over all 10 held-out slices (4 targets + 6
generators). Honest about N=10.
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
EMB = f"{ROOT}/activebind/features/esm2_emb.npy"
EMB_ORDER = f"{ROOT}/activebind/features/esm2_order.csv"
OUT = f"{ROOT}/activebind/results/stage5_applicability.csv"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}

TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]
GENS = ["boltzgen", "bindcraft", "rfdiffusion", "protrl", "dsm-synteract", "mosaic"]


def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                              reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0)


def cos(A, B):
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return An @ Bn.T


def binent(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-p * np.log(p) - (1 - p) * np.log(1 - p)))


def bimodality(x):
    x = np.asarray(x, float); n = len(x)
    if n < 4 or x.std() < 1e-9:
        return np.nan
    from scipy.stats import skew, kurtosis
    g = skew(x); k = kurtosis(x, fisher=True)
    return (g**2 + 1) / (k + 3 * (n - 1)**2 / ((n - 2) * (n - 3)))


def recovery_tables():
    d2 = pd.read_csv(f"{ROOT}/activebind/results/stage2_results.csv")
    dg = pd.read_csv(f"{ROOT}/activebind/results/stage3_crossgen.csv")
    rec = {}
    for T in TARGETS:
        b = d2[(d2.target == T) & (d2.strategy == "base")].auroc.mean()
        a = d2[(d2.target == T) & (d2.strategy == "balanced") & (d2.k == 16)].auroc.mean()
        rec[T] = (b, a)
    for M in GENS:
        b = dg[(dg.method == M) & (dg.strategy == "base")].auroc.mean()
        a = dg[(dg.method == M) & (dg.strategy == "balanced") & (dg.k == 16)].auroc.mean()
        rec[M] = (b, a)
    return rec


def main():
    fm = pd.read_parquet(FM)
    pairs = pd.read_parquet(PAIRS)[["protein_id", "design_method"]]
    fm = fm.merge(pairs, on="protein_id", how="left")
    feat_cols = [c for c in fm.columns if c not in META and c != "design_method"]
    X = fm[feat_cols].apply(pd.to_numeric, errors="coerce")
    Xi = X.fillna(X.median())
    mu, sd = Xi.mean().values, (Xi.std().values + 1e-9)
    y = fm["binding_label"].astype(int).values
    pid = fm["protein_id"].values

    E = np.load(EMB)
    order = pd.read_csv(EMB_ORDER)["protein_id"].tolist()
    emap = {p: i for i, p in enumerate(order)}
    Emat = np.array([E[emap[p]] if p in emap else np.zeros(E.shape[1]) for p in pid])

    slices = [("target", T, (fm["target"] == T).values) for T in TARGETS] + \
             [("generator", M, (fm["design_method"] == M).values) for M in GENS]
    rec = recovery_tables()
    Xv = Xi.values
    rows = []
    for axis, name, mask in slices:
        tr = ~mask
        oracle = lgbm(); oracle.fit(Xv[tr], y[tr])
        gl = oracle.predict_proba(Xv[mask])[:, 1]
        yh = y[mask]
        base_auroc = roc_auc_score(yh, gl) if len(np.unique(yh)) == 2 else np.nan
        # ---- a-priori signals (ZERO labels) ----
        score_std = float(np.std(gl))
        uncertain_mass = float(np.mean((gl >= 0.4) & (gl <= 0.6)))
        ent = binent(gl)
        bimod = bimodality(gl)
        # embedding OOD: novelty = 1 - max cosine to any training design
        S = cos(Emat[mask], Emat[tr])
        maxsim = S.max(1)
        novelty = float(np.mean(1 - maxsim))
        top5 = float(np.mean(np.sort(S, 1)[:, -5:].mean(1)))
        # covariate shift in feature space (standardized mean shift magnitude)
        shift = float(np.mean(np.abs(Xv[mask].mean(0) - mu) / sd))
        b, a = rec.get(name, (np.nan, np.nan))
        rows.append(dict(axis=axis, slice=name, n=int(mask.sum()), pos=int(yh.sum()),
                         base_auroc=base_auroc, bal_k16=a, delta=a - b,
                         score_std=score_std, uncertain_mass=uncertain_mass,
                         entropy=ent, bimodality=bimod, novelty=novelty,
                         top5_sim=top5, cov_shift=shift))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(df.round(3).to_string(index=False)); print()

    sig = ["score_std", "uncertain_mass", "entropy", "bimodality", "novelty", "top5_sim", "cov_shift"]
    print("=== Spearman(signal, realized base AUROC)  [N=%d] ===" % len(df))
    cors = {}
    for s in sig:
        rho, p = spearmanr(df[s], df.base_auroc, nan_policy="omit")
        cors[s] = rho
        print(f"  {s:16s} rho={rho:+.3f}  p={p:.3f}")
    best = max(cors, key=lambda k: abs(cors[k]))
    print(f"\nBest single a-priori predictor of transfer: {best} (|rho|={abs(cors[best]):.3f})")

    # ---- leave-one-slice-out: predict 'usable' (base>=0.6) from best signal ----
    thr = 0.6
    usable = (df.base_auroc >= thr).astype(int).values
    x = df[best].values
    # orient so higher x -> higher base; LOO threshold classifier
    sign = np.sign(cors[best]) or 1
    xs = sign * x
    loo_correct = 0
    for i in range(len(df)):
        tr_idx = [j for j in range(len(df)) if j != i]
        # midpoint threshold between class means on training
        m1 = xs[tr_idx][usable[tr_idx] == 1].mean() if (usable[tr_idx] == 1).any() else xs[tr_idx].mean()
        m0 = xs[tr_idx][usable[tr_idx] == 0].mean() if (usable[tr_idx] == 0).any() else xs[tr_idx].mean()
        t = (m1 + m0) / 2
        pred = int(xs[i] >= t)
        loo_correct += int(pred == usable[i])
    print(f"\nLOO 'oracle usable (AUROC>=0.6)' prediction from {best}: "
          f"{loo_correct}/{len(df)} correct ({100*loo_correct/len(df):.0f}%)")
    try:
        auc = roc_auc_score(usable, xs)
        print(f"Ranking AUROC of {best} for usability: {auc:.3f}")
    except Exception:
        pass

    # ---- does 'labels help' relate to novelty/shift? ----
    helped = (df.delta >= 0.03).astype(int)
    for s in ["novelty", "cov_shift", "base_auroc"]:
        rho, p = spearmanr(df[s], df.delta, nan_policy="omit")
        print(f"Spearman({s}, recovery delta) rho={rho:+.3f} p={p:.3f}")
    print("\nWROTE", OUT)


if __name__ == "__main__":
    main()
