#!/usr/bin/env python3
"""
ActiveBind Stage 11 -- stronger calibration baselines (review R8).

The paper beat only cross-target isotonic (a strawman). Here we add, on the SAME
k=16 balanced acquired labels of each held-out target, held-out ECE for:
  - uncalibrated (min-max)
  - per-target Platt (ours)
  - temperature scaling  [Guo et al. 2017]   (1 scalar on the logits)
  - prior-shift correction [Saerens et al. 2002] (adjust by acquired class prior)
Everything evaluated on the untouched eval half. Seeded (20 seeds/target).
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, importlib.util
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("al2", os.path.join(HERE, "al_stage2.py"))
al2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(al2)
ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = os.path.join(ROOT, "RATAN-PBind/features/feature_matrix.parquet")
OUT = os.path.join(ROOT, "activebind/results/stage11_calib_baselines.csv")
TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]; SEEDS = 20; K = 16
EPS = 1e-6


def logit(p): p = np.clip(p, EPS, 1-EPS); return np.log(p/(1-p))
def sig(z): return 1/(1+np.exp(-z))


def temp_scale(za, ya, ze):
    def nll(T):
        p = np.clip(sig(za/max(T, 1e-3)), EPS, 1-EPS)
        return -np.mean(ya*np.log(p)+(1-ya)*np.log(1-p))
    T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
    return sig(ze/T)


def prior_shift(pe, src_prior, tgt_prior):
    # Saerens: p'(y=1) ∝ p(y=1) * (pi_t/pi_s); normalise over 2 classes
    a1 = pe*(tgt_prior/max(src_prior, EPS))
    a0 = (1-pe)*((1-tgt_prior)/max(1-src_prior, EPS))
    return a1/(a1+a0+EPS)


def main():
    fm = pd.read_parquet(FM)
    feat = [c for c in fm.columns if c not in al2.META]
    X = fm[feat].apply(pd.to_numeric, errors="coerce").values
    y = fm["binding_label"].astype(int).values; tgt = fm["target"].values
    rows = []
    for T in TARGETS:
        isT = tgt == T; base = al2.lgbm(); base.fit(X[~isT], y[~isT])
        src_prior = float(y[~isT].mean())
        TX, TY = X[isT], y[isT]
        for s in range(SEEDS):
            idx = np.arange(len(TY))
            try:
                pool, ev = train_test_split(idx, test_size=0.5, stratify=TY, random_state=s)
            except ValueError:
                continue
            if TY[ev].sum() in (0, len(ev)): continue
            glp = base.predict_proba(TX[pool])[:, 1]; gle = base.predict_proba(TX[ev])[:, 1]
            ye = TY[ev]
            o = np.argsort(glp); kk = min(K, len(pool)); nn = kk-kk//2
            sel = np.concatenate([o[:nn], o[::-1][:kk//2]])
            ya = TY[pool][sel]; pa = glp[sel]
            ece_u = al2.ece(ye, al2._minmax(gle))
            # per-target Platt
            if len(np.unique(ya)) == 2:
                pl = LogisticRegression(max_iter=500).fit(pa.reshape(-1, 1), ya)
                ece_platt = al2.ece(ye, pl.predict_proba(gle.reshape(-1, 1))[:, 1])
                ece_temp = al2.ece(ye, temp_scale(logit(pa), ya, logit(gle)))
            else:
                ece_platt = ece_u; ece_temp = ece_u
            ece_prior = al2.ece(ye, prior_shift(gle, src_prior, float(ya.mean())))
            rows.append(dict(target=T, seed=s, ece_uncal=ece_u, ece_platt=ece_platt,
                             ece_temp=ece_temp, ece_prior=ece_prior))
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
    cols = ["ece_uncal", "ece_platt", "ece_temp", "ece_prior"]
    print(d.groupby("target")[cols].mean().round(3).to_string())
    print("\nPOOLED:", {c: round(d[c].mean(), 3) for c in cols})
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
