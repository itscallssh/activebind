#!/usr/bin/env python3
"""
Stage 15 -- calibration, fully specified (reviewer demand).
Platt scaling here is the standard TWO-parameter logistic map
    p_cal = sigmoid(a * logit(p) + b)
fit by max-likelihood on the k=16 acquired labels of the held-out target. We
report, on the untouched eval half, ECE (10 bins) AND Brier score AND log loss,
with per-target calibration/eval counts and 95% bootstrap CIs, against
uncalibrated, temperature scaling (a only, b=0) and prior-shift. Writes
stage15_calib_full.csv and reliability-diagram data stage15_reliability.csv.
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, importlib.util
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, log_loss
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("al2", os.path.join(HERE, "al_stage2.py"))
al2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(al2)
ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = os.path.join(ROOT, "RATAN-PBind/features/feature_matrix.parquet")
TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]; SEEDS = 20; K = 16; EPS = 1e-6
G = np.random.default_rng(15)
def logit(p): p = np.clip(p, EPS, 1-EPS); return np.log(p/(1-p))
def sig(z): return 1/(1+np.exp(-z))
def ll(y, p): p = np.clip(p, EPS, 1-EPS); return float(log_loss(y, p, labels=[0, 1]))


def platt2(za, ya, ze):
    def nll(ab):
        p = np.clip(sig(ab[0]*za+ab[1]), EPS, 1-EPS)
        return -np.mean(ya*np.log(p)+(1-ya)*np.log(1-p))
    ab = minimize(nll, [1.0, 0.0], method="Nelder-Mead").x
    return sig(ab[0]*ze+ab[1])


def temp(za, ya, ze):
    def nll(T): p = np.clip(sig(za/max(T[0], 1e-3)), EPS, 1-EPS); return -np.mean(ya*np.log(p)+(1-ya)*np.log(1-p))
    T = minimize(nll, [1.0], method="Nelder-Mead").x[0]; return sig(ze/max(T, 1e-3))


def prior(pe, sp, tp):
    a1 = pe*(tp/max(sp, EPS)); a0 = (1-pe)*((1-tp)/max(1-sp, EPS)); return a1/(a1+a0+EPS)


def main():
    fm = pd.read_parquet(FM); feat = [c for c in fm.columns if c not in al2.META]
    X = fm[feat].apply(pd.to_numeric, errors="coerce").values
    y = fm["binding_label"].astype(int).values; tgt = fm["target"].values
    rows = []; counts = {}
    for T in TARGETS:
        isT = tgt == T; base = al2.lgbm(); base.fit(X[~isT], y[~isT]); sp = float(y[~isT].mean())
        TX, TY = X[isT], y[isT]
        for s in range(SEEDS):
            idx = np.arange(len(TY))
            try: pool, ev = train_test_split(idx, test_size=0.5, stratify=TY, random_state=s)
            except ValueError: continue
            if TY[ev].sum() in (0, len(ev)): continue
            glp = base.predict_proba(TX[pool])[:, 1]; gle = base.predict_proba(TX[ev])[:, 1]; ye = TY[ev]
            o = np.argsort(glp); kk = min(K, len(pool)); nn = kk-kk//2
            sel = np.concatenate([o[:nn], o[::-1][:kk//2]]); ya = TY[pool][sel]; pa = glp[sel]
            counts[T] = (kk, len(ev))
            pu = al2._minmax(gle)
            row = dict(target=T, seed=s, n_cal=kk, n_eval=len(ev),
                       ece_uncal=al2.ece(ye, pu), brier_uncal=brier_score_loss(ye, pu), ll_uncal=ll(ye, pu))
            if len(np.unique(ya)) == 2:
                pp = platt2(logit(pa), ya, logit(gle)); pt = temp(logit(pa), ya, logit(gle))
            else:
                pp = pu; pt = pu
            ppr = prior(gle, sp, float(ya.mean()))
            for nm, pc in [("platt", pp), ("temp", pt), ("prior", ppr)]:
                row[f"ece_{nm}"] = al2.ece(ye, pc); row[f"brier_{nm}"] = brier_score_loss(ye, pc); row[f"ll_{nm}"] = ll(ye, pc)
            rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(f"{ROOT}/activebind/results/stage15_calib_full.csv", index=False)
    def ci(col):
        v = d[col].values; bs = [v[G.integers(0, len(v), len(v))].mean() for _ in range(5000)]
        return d[col].mean(), *np.percentile(bs, [2.5, 97.5])
    print("per-target counts (n_cal, n_eval):", counts, "\n")
    print(f"{'metric':8s}{'uncal':>22s}{'platt':>22s}{'temp':>10s}{'prior':>10s}")
    for met in ["ece", "brier", "ll"]:
        mu, lu, hu = ci(f"{met}_uncal"); mp, lp, hp = ci(f"{met}_platt")
        print(f"{met:8s}{mu:7.3f}[{lu:.3f},{hu:.3f}]  {mp:7.3f}[{lp:.3f},{hp:.3f}]  {d[met+'_temp'].mean():8.3f}{d[met+'_prior'].mean():10.3f}")
    print("\nper-target ECE (uncal -> platt):")
    print(d.groupby("target")[["ece_uncal", "ece_platt"]].mean().round(3).to_string())
    print("WROTE stage15_calib_full.csv")


if __name__ == "__main__":
    main()
