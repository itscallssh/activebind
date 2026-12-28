#!/usr/bin/env python3
"""
ActiveBind — Experiment 1: active-learning label selection for a new (held-out) target.

Question: when a binder-success oracle is transferred to a brand-new target and
sits near chance, WHICH few experimental labels should we acquire to recover
performance with the HIGHEST mean and the LOWEST variance?

Protocol (strict, leakage-controlled):
  - Leave-one-target-out: base training set = all pairs of the other 23 targets.
  - The held-out target T is split 50/50 (stratified) into an acquisition POOL
    and a fixed EVAL set, re-drawn each seed.
  - Budget k in {0,2,4,8,16}: a strategy picks k candidates from POOL, their true
    labels are revealed, added to the base training set; LightGBM is refit; we
    score AUROC/AUPRC on the untouched EVAL set.
  - Strategies: random (baseline), uncertainty (|p-0.5| smallest from the base
    model), diversity (k-center greedy in standardized feature space),
    representative (highest-density / smallest mean distance to POOL).
  - SEEDS repetitions -> report mean AND std (variance is the headline).

Output: results/al_results.csv  (one row per target x strategy x k x seed)
"""
import os, sys, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cdist
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = os.path.join(ROOT, "RATAN-PBind/features/feature_matrix.parquet")
OUT = os.path.join(ROOT, "activebind/results/al_results.csv")

SEEDS = 20
BUDGETS = [0, 2, 4, 8, 16]
CKPT_DIR = os.path.join(ROOT, "activebind/results/ckpt")
STRATEGIES = ["random", "uncertainty", "diversity", "representative"]
# strong held-out targets (enough of both classes for a stable 50/50 eval)
TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]

META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}


def lgbm():
    return lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0,
    )


def kcenter_greedy(Xs, k, rng):
    """Greedy k-center: pick points that maximise min-distance to chosen set."""
    n = len(Xs)
    first = rng.integers(n)
    chosen = [first]
    dmin = cdist(Xs, Xs[[first]]).ravel()
    while len(chosen) < k:
        nxt = int(np.argmax(dmin))
        if nxt in chosen:
            remaining = [i for i in range(n) if i not in chosen]
            nxt = remaining[0]
        chosen.append(nxt)
        dmin = np.minimum(dmin, cdist(Xs, Xs[[nxt]]).ravel())
    return chosen[:k]


def select(strategy, pool_idx, Xpool, Xpool_std, base_model, k, rng):
    if k <= 0:
        return []
    k = min(k, len(pool_idx))
    if strategy == "random":
        sel = rng.choice(len(pool_idx), size=k, replace=False)
    elif strategy == "uncertainty":
        p = base_model.predict_proba(Xpool)[:, 1]
        sel = np.argsort(np.abs(p - 0.5))[:k]
    elif strategy == "diversity":
        sel = kcenter_greedy(Xpool_std, k, rng)
    elif strategy == "representative":
        # smallest mean distance to all pool points = densest/most central
        D = cdist(Xpool_std, Xpool_std).mean(axis=1)
        sel = np.argsort(D)[:k]
    else:
        raise ValueError(strategy)
    return [pool_idx[i] for i in sel]


def main():
    fm = pd.read_parquet(FM)
    feat_cols = [c for c in fm.columns if c not in META]
    X_all = fm[feat_cols].apply(pd.to_numeric, errors="coerce")
    y_all = fm["binding_label"].astype(int).values
    tgt_all = fm["target"].values

    os.makedirs(CKPT_DIR, exist_ok=True)
    all_rows = []
    for T in TARGETS:
        ckpt = os.path.join(CKPT_DIR, T.replace("/", "_") + ".csv")
        if os.path.exists(ckpt):
            prev = pd.read_csv(ckpt)
            all_rows.append(prev)
            print(f"[{T}] loaded checkpoint ({len(prev)} rows), skipping", flush=True)
            continue
        rows = []
        is_T = tgt_all == T
        base_X = X_all[~is_T].values
        base_y = y_all[~is_T]
        TX = X_all[is_T].values
        Ty = y_all[is_T]
        n_pos, n_neg = int(Ty.sum()), int((Ty == 0).sum())
        print(f"[{T}] n={len(Ty)} pos={n_pos} neg={n_neg}", flush=True)

        # standardize target features for distance-based strategies (median impute)
        med = np.nanmedian(TX, axis=0)
        TXi = np.where(np.isnan(TX), med, TX)
        mu, sd = TXi.mean(0), TXi.std(0) + 1e-9
        TX_std_all = (TXi - mu) / sd

        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            idx = np.arange(len(Ty))
            try:
                pool_i, eval_i = train_test_split(
                    idx, test_size=0.5, stratify=Ty, random_state=seed)
            except ValueError:
                continue
            if Ty[eval_i].sum() == 0 or Ty[eval_i].sum() == len(eval_i):
                continue
            Xeval, yeval = TX[eval_i], Ty[eval_i]

            # base model (k=0): trained on the other 23 targets only
            base = lgbm(); base.fit(base_X, base_y)
            p0 = base.predict_proba(Xeval)[:, 1]
            auroc0 = roc_auc_score(yeval, p0); auprc0 = average_precision_score(yeval, p0)
            rows.append(dict(target=T, strategy="base", k=0, seed=seed,
                             auroc=auroc0, auprc=auprc0, n_pos_added=0))

            Xpool = TX[pool_i]; Xpool_std = TX_std_all[pool_i]
            for strat in STRATEGIES:
                for k in [b for b in BUDGETS if b > 0]:
                    sel = select(strat, list(range(len(pool_i))), Xpool, Xpool_std,
                                 base, k, np.random.default_rng(seed * 1000 + k))
                    sel_global = pool_i[sel]
                    addX, addY = TX[sel_global], Ty[sel_global]
                    m = lgbm(); m.fit(np.vstack([base_X, addX]),
                                      np.concatenate([base_y, addY]))
                    p = m.predict_proba(Xeval)[:, 1]
                    rows.append(dict(target=T, strategy=strat, k=k, seed=seed,
                                     auroc=roc_auc_score(yeval, p),
                                     auprc=average_precision_score(yeval, p),
                                     n_pos_added=int(addY.sum())))
        tdf = pd.DataFrame(rows)
        tdf.to_csv(ckpt, index=False)
        all_rows.append(tdf)
        print(f"  done {T} -> checkpoint", flush=True)

    df = pd.concat(all_rows, ignore_index=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print("WROTE", OUT, df.shape, flush=True)

    # quick summary: mean & std AUROC by strategy,k (pooled over targets+seeds)
    g = (df[df.k > 0].groupby(["strategy", "k"])["auroc"]
         .agg(["mean", "std", "count"]).round(4))
    print(g.to_string())
    base_mean = df[df.strategy == "base"]["auroc"].mean()
    print("BASE k=0 mean AUROC:", round(base_mean, 4))


if __name__ == "__main__":
    main()
