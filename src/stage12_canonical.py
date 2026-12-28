#!/usr/bin/env python3
"""
ActiveBind Stage 12 -- CANONICAL, fully deterministic screen analysis.

Consolidates stages 8/9/10 into ONE reproducible protocol so every number in the
paper comes from a single source and does not drift with call order. For each
leave-one-entity-out slice we use a per-slice deterministic RNG (seeded from the
slice name) to hold out 20% of the complement as a source split; the oracle is
fit on the other 80%; the screen statistics, ATC/DoC, and a logistic second
oracle are all computed in this one pass. Then: Spearman + bootstrap CI +
permutation p (10k) + Benjamini-Hochberg; usability ranking AUROC with threshold
sensitivity; nested leave-one-slice-out predictor selection; correlation with
realized accuracy (ATC/DoC's home ground); cross-partition transfer; and the
second-oracle replication. Outputs stage12_screen.csv.
"""
import os, warnings, hashlib; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM = f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
OUT = f"{ROOT}/activebind/results/stage12_screen.csv"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}
MINCLS = 8
GRNG = np.random.default_rng(12)  # only for permutation/bootstrap (order-independent of slices)


def seed_of(name): return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                              reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0)
def binent(p):
    p = np.clip(p, 1e-6, 1-1e-6); return float(np.mean(-p*np.log(p)-(1-p)*np.log(1-p)))
def atc(sc, scor, tc):
    t = np.quantile(sc, np.clip(1-scor.mean(), 0, 1)); return float((tc >= t).mean())
def doc(sacc, sc, tc): return float(sacc-(sc.mean()-tc.mean()))


def main():
    fm = pd.read_parquet(FM)
    meta = pd.read_parquet(PAIRS)[["protein_id", "design_method", "author"]]
    fm = fm.merge(meta, on="protein_id", how="left")
    feat = [c for c in fm.columns if c not in META and c not in ("design_method", "author")]
    Xdf = fm[feat].apply(pd.to_numeric, errors="coerce"); Xdf = Xdf.fillna(Xdf.median())
    Xv = Xdf.values; y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values; meth = fm["design_method"].values; auth = fm["author"].values

    def ok(m): return (y[m] == 1).sum() >= MINCLS and (y[m] == 0).sum() >= MINCLS
    slices = []
    for T in pd.unique(tgt):
        m = tgt == T;  ok(m) and slices.append(("target", f"T:{T}", m))
    for M in pd.unique(meth):
        m = meth == M; ok(m) and slices.append(("generator", f"G:{M}", m))
    for (T, M), _ in fm.groupby(["target", "design_method"]):
        m = (tgt == T) & (meth == M); ok(m) and slices.append(("cell", f"C:{T}|{M}", m))
    for A in pd.unique(auth):
        m = auth == A; ok(m) and slices.append(("lab", f"L:{A}", m))

    rows = []
    for axis, name, mask in slices:
        r = np.random.default_rng(seed_of(name))
        tr = np.where(~mask)[0]; perm = r.permutation(tr); ns = max(200, int(0.2*len(perm)))
        src_idx, fit_idx = perm[:ns], perm[ns:]
        o = lgbm(); o.fit(Xv[fit_idx], y[fit_idx])
        gl = o.predict_proba(Xv[mask])[:, 1]; src = o.predict_proba(Xv[src_idx])[:, 1]
        au = roc_auc_score(y[mask], gl); acc = ((gl >= .5) == y[mask]).mean()
        tc = np.maximum(gl, 1-gl); sc = np.maximum(src, 1-src)
        scor = ((src >= .5).astype(int) == y[src_idx]).astype(int)
        sca = StandardScaler().fit(Xv[fit_idx])
        lr = LogisticRegression(max_iter=300).fit(sca.transform(Xv[fit_idx]), y[fit_idx])
        g2 = lr.predict_proba(sca.transform(Xv[mask]))[:, 1]
        rows.append(dict(axis=axis, slice=name, n=int(mask.sum()), pos=int(y[mask].sum()),
            pos_frac=float(y[mask].mean()), base_auroc=float(au), base_acc=float(acc),
            std=float(np.std(gl)), mean_score=float(np.mean(gl)),
            iqr=float(np.subtract(*np.percentile(gl, [75, 25]))), entropy=binent(gl),
            ATC=atc(sc, scor, tc), DoC=doc(scor.mean(), sc, tc),
            lr_auroc=float(roc_auc_score(y[mask], g2)),
            lr_std=float(np.std(g2)), lr_mean=float(np.mean(g2)),
            lr_iqr=float(np.subtract(*np.percentile(g2, [75, 25])))))
    df = pd.DataFrame(rows).drop_duplicates("slice").reset_index(drop=True)
    df.to_csv(OUT, index=False)
    cl = df[df.axis != "cell"].reset_index(drop=True)
    A = cl.base_auroc.values; ACC = cl.base_acc.values; ax = cl.axis.values
    print(f"CLEAN {len(cl)} slices (targets {sum(ax=='target')}, generators {sum(ax=='generator')}, labs {sum(ax=='lab')})\n")

    preds = ["iqr", "std", "mean_score", "entropy", "ATC", "DoC"]
    def bootci(x, yv):
        bs = []
        for _ in range(5000):
            idx = GRNG.integers(0, len(x), len(x))
            if yv[idx].std() < 1e-9 or np.asarray(x)[idx].std() < 1e-9: continue
            bs.append(spearmanr(np.asarray(x)[idx], yv[idx])[0])
        return np.percentile(bs, [2.5, 97.5])
    def permp(x, yv, obs, axis=None, nperm=10000):
        c = 0; x = np.asarray(x)
        for _ in range(nperm):
            if axis is None: yp = GRNG.permutation(yv)
            else:
                yp = yv.copy()
                for a in np.unique(axis): yp[axis == a] = GRNG.permutation(yv[axis == a])
            if abs(spearmanr(x, yp)[0]) >= abs(obs)-1e-12: c += 1
        return (c+1)/(nperm+1)

    print(f"{'pred':11s}{'rho':>8s}{'CI':>16s}{'rankAUC':>9s}{'p_perm':>9s}{'p_block':>9s}{'p_BH':>8s}")
    u = (A >= .6).astype(int); pvals = []; cache = []
    for p in preds:
        x = cl[p].values; rho = spearmanr(x, A)[0]; lo, hi = bootci(x, A)
        ra = roc_auc_score(u, x) if u.min() != u.max() else float("nan")
        pp = permp(x, A, rho); pb = permp(x, A, rho, axis=ax)
        pvals.append(pp); cache.append((p, rho, lo, hi, ra, pp, pb))
    order = np.argsort(pvals); m = len(pvals); bh = np.empty(m); prev = 1.0
    for k, idx in enumerate(order[::-1]): prev = min(prev, pvals[idx]*m/(m-k)); bh[idx] = prev
    for (p, rho, lo, hi, ra, pp, pb), q in zip(cache, bh):
        print(f"{p:11s}{rho:+8.3f}  [{lo:+.2f},{hi:+.2f}]{ra:9.3f}{pp:9.4f}{pb:9.4f}{q:8.4f}")

    def thrmid(xi, ui): return np.median(xi) if ui.min() == ui.max() else (xi[ui==1].mean()+xi[ui==0].mean())/2
    print("\nNested LOO (re-select predictor each fold):", end=" ")
    cor = 0; chosen = {}
    for i in range(len(cl)):
        j = [k for k in range(len(cl)) if k != i]
        best = max(preds, key=lambda p: abs(spearmanr(cl[p].values[j], A[j])[0]))
        chosen[best] = chosen.get(best, 0)+1; x = cl[best].values
        cor += int((x[i] >= thrmid(x[j], u[j])) == u[i])
    print(f"{cor}/{len(cl)} = {100*cor/len(cl):.0f}%  selected={chosen}")

    print("\nThreshold sensitivity:")
    for thr in (.55, .6, .65):
        uu = (A >= thr).astype(int)
        s = "  ".join(f"{p}:{roc_auc_score(uu, cl[p].values):.2f}" for p in ["iqr","std","mean_score"] if uu.min()!=uu.max())
        print(f"  thr={thr} usable {uu.sum()}/{len(uu)}  rankAUROC {s}")

    print("\nvs realized ACCURACY (ATC/DoC home ground):")
    for p in preds:
        print(f"  {p:11s} acc rho={spearmanr(cl[p].values, ACC)[0]:+.3f}   auroc rho={spearmanr(cl[p].values, A)[0]:+.3f}")

    print("\nSecond oracle (logistic):")
    A2 = cl.lr_auroc.values; u2 = (A2 >= .6).astype(int)
    print(f"  logistic AUROC {A2.min():.2f}-{A2.max():.2f}, usable {u2.sum()}/{len(u2)}")
    for p in ["lr_iqr", "lr_std", "lr_mean"]:
        ra = roc_auc_score(u2, cl[p].values) if u2.min()!=u2.max() else float("nan")
        print(f"  {p:8s} rho={spearmanr(cl[p].values, A2)[0]:+.3f}  rankAUROC={ra:.3f}")

    print("\nCross-partition transfer (std):")
    cl2 = cl.copy(); cl2["usable"] = u
    for nm, Am, Bm in [("targets->generators", ax=="target", ax=="generator"),
                        ("generators->targets", ax=="generator", ax=="target"),
                        ("labs->tgt+gen", ax=="lab", np.isin(ax, ["target","generator"]))]:
        a = cl2[Am]; b = cl2[Bm]; t = thrmid(a["std"].values, a.usable.values)
        acc = ((b["std"].values >= t).astype(int) == b.usable.values).mean()
        print(f"  {nm:22s} acc {100*acc:3.0f}%  (n={len(b)})")
    print("\nWROTE", OUT)


if __name__ == "__main__":
    main()
