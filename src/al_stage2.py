#!/usr/bin/env python3
"""
ActiveBind Stage 2 — TARGET-CONDITIONED few-shot active learning.

Change vs Stage 1: the k acquired labels no longer just join a global refit.
They build a target-local signal that is blended with the frozen global oracle:

  prototype score  s_proto(x) = mean ESM2-cosine to acquired binders
                              - mean ESM2-cosine to acquired non-binders
  local kNN score  s_knn(x)   = label-weighted kNN over the acquired set (ESM2 space)
  final score      = sigmoid( a*z(global) + b*z(s_proto) + c*z(s_knn) )
  blend weights fit by quick logistic regression on the acquired set itself
  (leave-one-out within the acquired set to avoid trivial overfit); falls back
  to global-only when k is too small.

Acquisition strategies choose which k of the POOL to label:
  random | uncertainty(global) | diversity(k-center, ESM2) | representative(density)
  | hybrid(uncertainty x diversity) .

Protocol: leave-one-target-out, 50/50 pool/eval stratified per seed, SEEDS seeds,
budgets k in {2,4,8,16}. Report AUROC/AUPRC mean + std + ECE (calibration).

Needs activebind/features/esm2_emb.npy (+ esm2_order.csv). Falls back to the
numeric feature matrix (standardized) as the embedding space if ESM2 is absent.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.spatial.distance import cdist
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = os.path.join(ROOT, "RATAN-PBind/features/feature_matrix.parquet")
EMB = os.path.join(ROOT, "activebind/features/esm2_emb.npy")
EMB_ORDER = os.path.join(ROOT, "activebind/features/esm2_order.csv")
OUT = os.path.join(ROOT, "activebind/results/stage2_results.csv")
CKPT = os.path.join(ROOT, "activebind/results/ckpt2")

SEEDS = 20
BUDGETS = [2, 4, 8, 16]
STRATEGIES = ["random", "uncertainty", "diversity", "representative", "hybrid", "balanced"]
TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}


def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                              reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0)


def z(a):
    a = np.asarray(a, float); s = a.std()
    return (a - a.mean()) / (s + 1e-9)


def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p); e = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        e += abs(p[m].mean() - y[m].mean()) * m.sum() / len(y)
    return e


def kcenter(Xs, k, rng):
    n = len(Xs); first = int(rng.integers(n)); chosen = [first]
    dmin = cdist(Xs, Xs[[first]]).ravel()
    while len(chosen) < k:
        nxt = int(np.argmax(dmin))
        if nxt in chosen:
            nxt = [i for i in range(n) if i not in chosen][0]
        chosen.append(nxt); dmin = np.minimum(dmin, cdist(Xs, Xs[[nxt]]).ravel())
    return chosen[:k]


def cos(A, B):
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return An @ Bn.T


def _minmax(a):
    return (a - a.min()) / ((a.max() - a.min()) + 1e-9)


def _local_feats(Equery, Eacq, yacq, use_proto, use_knn):
    """Fixed-width proto/kNN features; missing proto (a class absent) -> 0."""
    cols = []
    if use_proto:
        pos, neg = Eacq[yacq == 1], Eacq[yacq == 0]
        if len(pos) and len(neg):
            cols.append(cos(Equery, pos).mean(1) - cos(Equery, neg).mean(1))
        else:
            cols.append(np.zeros(len(Equery)))
    if use_knn and len(Eacq) >= 1:
        S = cos(Equery, Eacq)
        kk = min(5, len(Eacq))
        idx = np.argsort(-S, axis=1)[:, :kk]
        cols.append(np.array([yacq[row].mean() for row in idx]))
    return np.column_stack(cols) if cols else None


def target_conditioned_scores(Eacq, yacq, Eeval, gl_eval):
    """Adaptive blend of the frozen global oracle with a target-local model.

    The local model (logistic on proto + kNN scores) is trusted only as far as it
    proves itself by leave-one-out on the acquired set, so a useless local signal
    collapses the blend to the global oracle and never hurts a strong target.
    """
    g_mm = _minmax(gl_eval)
    npos, nneg = int((yacq == 1).sum()), int((yacq == 0).sum())
    if len(np.unique(yacq)) < 2 or len(Eacq) < 3:
        return g_mm
    use_proto = npos >= 2 and nneg >= 2   # LOO never empties a class
    use_knn = True
    cols = []
    for i in range(len(Eacq)):
        m = np.ones(len(Eacq), bool); m[i] = False
        f = _local_feats(Eacq[[i]], Eacq[m], yacq[m], use_proto, use_knn)
        cols.append(f[0])
    Xa = np.vstack(cols)
    try:
        lr = LogisticRegression(max_iter=500, C=1.0).fit(Xa, yacq)
        loo_pred = lr.predict_proba(Xa)[:, 1]
        loc_auc = roc_auc_score(yacq, loo_pred) if len(np.unique(yacq)) == 2 else 0.5
    except Exception:
        return g_mm
    Fe = _local_feats(Eeval, Eacq, yacq, use_proto, use_knn)
    if Fe is None or Fe.shape[1] != Xa.shape[1]:
        return g_mm
    p_local = lr.predict_proba(Fe)[:, 1]
    # trust: earned by LOO skill, capped and scaled by budget
    wmax = min(0.6, len(Eacq) / 16.0 * 0.6)
    w = float(np.clip(2 * (loc_auc - 0.5), 0, 1) * wmax)
    return (1 - w) * g_mm + w * _minmax(p_local)


def main():
    fm = pd.read_parquet(FM)
    feat_cols = [c for c in fm.columns if c not in META]
    X = fm[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values
    pid = fm["protein_id"].values

    if os.path.exists(EMB):
        E = np.load(EMB)
        order = pd.read_csv(EMB_ORDER)["protein_id"].tolist()
        emap = {p: i for i, p in enumerate(order)}
        Emat = np.array([E[emap[p]] if p in emap else np.zeros(E.shape[1]) for p in pid])
        print("Using ESM2 embeddings", Emat.shape, flush=True)
    else:
        Xi = X.fillna(X.median())
        Emat = ((Xi - Xi.mean()) / (Xi.std() + 1e-9)).values
        print("ESM2 missing -> using standardized feature matrix as embedding", Emat.shape, flush=True)

    os.makedirs(CKPT, exist_ok=True)
    allr = []
    for T in TARGETS:
        ck = os.path.join(CKPT, T.replace("/", "_") + ".csv")
        if os.path.exists(ck):
            allr.append(pd.read_csv(ck)); print(f"[{T}] ckpt loaded", flush=True); continue
        isT = tgt == T
        bX, bY = X[~isT].values, y[~isT]
        TX, TY, TE = X[isT].values, y[isT], Emat[isT]
        print(f"[{T}] n={len(TY)} pos={int(TY.sum())}", flush=True)
        base = lgbm(); base.fit(bX, bY)
        rows = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            idx = np.arange(len(TY))
            try:
                pool, ev = train_test_split(idx, test_size=0.5, stratify=TY, random_state=seed)
            except ValueError:
                continue
            if TY[ev].sum() in (0, len(ev)):
                continue
            gl_ev = base.predict_proba(TX[ev])[:, 1]
            Eev = TE[ev]
            # base record (global only)
            rows.append(dict(target=T, strategy="base", k=0, seed=seed,
                             auroc=roc_auc_score(TY[ev], gl_ev),
                             auprc=average_precision_score(TY[ev], gl_ev),
                             ece=ece(TY[ev], (gl_ev - gl_ev.min()) / ((gl_ev.max()-gl_ev.min()) + 1e-9))))
            gl_pool = base.predict_proba(TX[pool])[:, 1]
            Epool = TE[pool]
            for strat in STRATEGIES:
                for k in BUDGETS:
                    kk = min(k, len(pool))
                    r2 = np.random.default_rng(seed * 1000 + k)
                    if strat == "random":
                        sel = r2.choice(len(pool), kk, replace=False)
                    elif strat == "uncertainty":
                        sel = np.argsort(np.abs(gl_pool - 0.5))[:kk]
                    elif strat == "diversity":
                        sel = kcenter(Epool, kk, r2)
                    elif strat == "representative":
                        sel = np.argsort(cdist(Epool, Epool).mean(1))[:kk]
                    elif strat == "hybrid":
                        cand = np.argsort(np.abs(gl_pool - 0.5))[:max(kk * 3, kk)]
                        sel = [cand[i] for i in kcenter(Epool[cand], kk, r2)]
                    elif strat == "balanced":
                        # global-oracle-guided class coverage: pick the most
                        # likely-negative and most likely-positive candidates so
                        # the local prototype always sees both classes.
                        order = np.argsort(gl_pool)
                        nneg = kk - kk // 2; npos = kk // 2
                        sel = np.concatenate([order[:nneg], order[::-1][:npos]])
                    sel = np.array(sel)
                    yac = TY[pool][sel]
                    if len(np.unique(yac)) < 2:
                        p = (gl_ev - gl_ev.min()) / ((gl_ev.max()-gl_ev.min()) + 1e-9)
                    else:
                        p = target_conditioned_scores(Epool[sel], yac, Eev, gl_ev)
                    rows.append(dict(target=T, strategy=strat, k=k, seed=seed,
                                     auroc=roc_auc_score(TY[ev], p),
                                     auprc=average_precision_score(TY[ev], p),
                                     ece=ece(TY[ev], p)))
        tdf = pd.DataFrame(rows); tdf.to_csv(ck, index=False); allr.append(tdf)
        print(f"  done {T}", flush=True)

    df = pd.concat(allr, ignore_index=True)
    df.to_csv(OUT, index=False)
    print("WROTE", OUT, df.shape, flush=True)
    g = df[df.k > 0].groupby(["strategy", "k"])["auroc"].agg(["mean", "std"]).round(3)
    print(g.to_string())
    print("BASE:", round(df[df.strategy == "base"]["auroc"].mean(), 3))


if __name__ == "__main__":
    main()
