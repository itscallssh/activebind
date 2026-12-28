#!/usr/bin/env python3
"""
ActiveBind Stage 3:
 (A) CALIBRATION — does cross-target isotonic calibration cut ECE of the
     transferred oracle on a held-out target?  (isotonic fit on the training
     targets' validation rows, applied to the held-out target.)
 (B) CROSS-GENERATOR generalization — the feasible, well-powered stand-in for a
     cross-modality test: leave-one-DESIGN-METHOD-out. Does representative
     acquisition still beat random (mean + variance) when the oracle must
     generalize to a held-out generator/modality?

Reuses the target-conditioned machinery from al_stage2.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from scipy.spatial.distance import cdist
import importlib.util, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("al2", os.path.join(HERE, "al_stage2.py"))
al2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(al2)

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = os.path.join(ROOT, "RATAN-PBind/features/feature_matrix.parquet")
EMB = os.path.join(ROOT, "activebind/features/esm2_emb.npy")
EMB_ORDER = os.path.join(ROOT, "activebind/features/esm2_order.csv")
OUT_CAL = os.path.join(ROOT, "activebind/results/stage3_calibration.csv")
OUT_XG = os.path.join(ROOT, "activebind/results/stage3_crossgen.csv")
META = al2.META

TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]
METHODS = ["boltzgen", "bindcraft", "rfdiffusion", "protrl", "dsm-synteract", "mosaic"]
SEEDS = 15
BUDGETS = [2, 8, 16]
STRATS = ["random", "uncertainty", "diversity", "representative", "balanced"]


def load():
    fm = pd.read_parquet(FM)
    feat = [c for c in fm.columns if c not in META]
    X = fm[feat].apply(pd.to_numeric, errors="coerce")
    y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values
    pid = fm["protein_id"].values
    split = fm["split"].values
    E = np.load(EMB); order = pd.read_csv(EMB_ORDER)["protein_id"].tolist()
    emap = {p: i for i, p in enumerate(order)}
    Emat = np.array([E[emap[p]] if p in emap else np.zeros(E.shape[1]) for p in pid])
    dm = pd.read_parquet(os.path.join(ROOT, "RATAN-PBind/data/pairs_with_splits.parquet"))
    dm = dm.set_index("protein_id")["design_method"].reindex(pid).fillna("NA").values
    return X.values, y, tgt, Emat, split, dm


def calibration_experiment(X, y, tgt, Emat, split):
    rows = []
    for T in TARGETS:
        isT = tgt == T
        base = al2.lgbm(); base.fit(X[~isT], y[~isT])
        # isotonic fit on training-target VALIDATION rows (labels we are allowed to use)
        val = (~isT) & (split == "val")
        pv = base.predict_proba(X[val])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(pv, y[val])
        pe = base.predict_proba(X[isT])[:, 1]
        ye = y[isT]
        ece_raw = al2.ece(ye, al2._minmax(pe))
        ece_cal = al2.ece(ye, iso.predict(pe))
        auroc = roc_auc_score(ye, pe)
        rows.append(dict(target=T, auroc=round(auroc, 3),
                         ece_uncalibrated=round(ece_raw, 3),
                         ece_calibrated=round(ece_cal, 3)))
        print(f"[CAL {T}] AUROC {auroc:.3f}  ECE {ece_raw:.3f} -> {ece_cal:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT_CAL, index=False)
    print("WROTE", OUT_CAL, flush=True)


def crossgen_experiment(X, y, tgt, Emat, dm):
    rows = []
    for M in METHODS:
        isM = dm == M
        if isM.sum() < 20:
            continue
        base = al2.lgbm(); base.fit(X[~isM], y[~isM])
        MX, MY, ME = X[isM], y[isM], Emat[isM]
        print(f"[XG {M}] n={len(MY)} pos={int(MY.sum())}", flush=True)
        for seed in range(SEEDS):
            idx = np.arange(len(MY))
            try:
                pool, ev = train_test_split(idx, test_size=0.5, stratify=MY, random_state=seed)
            except ValueError:
                continue
            if MY[ev].sum() in (0, len(ev)):
                continue
            gl_ev = base.predict_proba(MX[ev])[:, 1]
            rows.append(dict(method=M, strategy="base", k=0, seed=seed,
                             auroc=roc_auc_score(MY[ev], gl_ev)))
            gl_pool = base.predict_proba(MX[pool])[:, 1]
            Epool, Eev = ME[pool], ME[ev]
            for strat in STRATS:
                for k in BUDGETS:
                    kk = min(k, len(pool))
                    r2 = np.random.default_rng(seed * 1000 + k)
                    if strat == "random":
                        sel = r2.choice(len(pool), kk, replace=False)
                    elif strat == "uncertainty":
                        sel = np.argsort(np.abs(gl_pool - 0.5))[:kk]
                    elif strat == "diversity":
                        sel = al2.kcenter(Epool, kk, r2)
                    elif strat == "representative":
                        sel = np.argsort(cdist(Epool, Epool).mean(1))[:kk]
                    elif strat == "balanced":
                        order = np.argsort(gl_pool)
                        nneg = kk - kk // 2; npos = kk // 2
                        sel = np.concatenate([order[:nneg], order[::-1][:npos]])
                    sel = np.array(sel)
                    yac = MY[pool][sel]
                    if len(np.unique(yac)) < 2:
                        p = al2._minmax(gl_ev)
                    else:
                        p = al2.target_conditioned_scores(Epool[sel], yac, Eev, gl_ev)
                    rows.append(dict(method=M, strategy=strat, k=k, seed=seed,
                                     auroc=roc_auc_score(MY[ev], p)))
        print(f"  done {M}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT_XG, index=False)
    print("WROTE", OUT_XG, df.shape, flush=True)
    g = df[df.k == 16].groupby("strategy")["auroc"].agg(["mean", "std"]).round(3)
    print(g.to_string())
    print("BASE:", round(df[df.strategy == "base"]["auroc"].mean(), 3))


def main():
    X, y, tgt, Emat, split, dm = load()
    print("loaded", X.shape, flush=True)
    calibration_experiment(X, y, tgt, Emat, split)
    crossgen_experiment(X, y, tgt, Emat, dm)


if __name__ == "__main__":
    main()
