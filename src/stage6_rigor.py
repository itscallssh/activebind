#!/usr/bin/env python3
"""
ActiveBind Stage 6 — RIGOR upgrades reviewers asked for:
  (A) Paired significance: bootstrap CI + Wilcoxon on (strategy@k16 - base),
      paired per (slice, seed), on BOTH axes.
  (B) AUPRC as the headline metric (binders are ~18% -> AUROC is optimistic).
  (C) labels-only baseline: does the oracle+blend beat a model trained on the
      acquired labels ALONE? (target axis, balanced, k=16).
"""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
R = f"{ROOT}/activebind/results"
META = {"protein_id", "target", "binding_label", "binding_strength", "expressed", "split"}
TARGETS = ["nipah-glycoprotein-g", "egfr", "il7r", "pd-l1"]
rng0 = np.random.default_rng(0)


def boot_ci(x, n=10000):
    x = np.asarray(x, float); idx = rng0.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired(df, slice_col, metric="auroc"):
    print(f"\n==== {slice_col} axis — paired {metric} (strategy@k16 - base) ====")
    base = df[df.strategy == "base"][[slice_col, "seed", metric]].rename(columns={metric: "b"})
    for strat in ["random", "uncertainty", "diversity", "representative", "balanced"]:
        s = df[(df.strategy == strat) & (df.k == 16)][[slice_col, "seed", metric]].rename(columns={metric: "s"})
        m = s.merge(base, on=[slice_col, "seed"])
        d = (m.s - m.b).values
        mean, lo, hi = boot_ci(d)
        try:
            w = wilcoxon(m.s, m.b).pvalue
        except Exception:
            w = float("nan")
        star = "*" if lo > 0 else (" " if hi > 0 else "-")
        print(f"  {strat:15s} dmean={mean:+.3f}  95%CI[{lo:+.3f},{hi:+.3f}]  "
              f"Wilcoxon p={w:.1e}  {star}")


def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                              reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=0)


def labels_only():
    """Train logistic on ESM features of the 16 balanced labels ALONE; compare to
    the oracle (base) and the blend (balanced k16)."""
    fm = pd.read_parquet(f"{ROOT}/RATAN-PBind/features/feature_matrix.parquet")
    feat = [c for c in fm.columns if c not in META]
    X = fm[feat].apply(pd.to_numeric, errors="coerce"); y = fm["binding_label"].astype(int).values
    tgt = fm["target"].values; pid = fm["protein_id"].values
    E = np.load(f"{ROOT}/activebind/features/esm2_emb.npy")
    order = pd.read_csv(f"{ROOT}/activebind/features/esm2_order.csv")["protein_id"].tolist()
    emap = {p: i for i, p in enumerate(order)}
    Emat = np.array([E[emap[p]] if p in emap else np.zeros(E.shape[1]) for p in pid])
    rows = []
    for T in TARGETS:
        isT = tgt == T
        base = lgbm(); base.fit(X[~isT].values, y[~isT])
        TX, TY, TE = X[isT].values, y[isT], Emat[isT]
        for seed in range(20):
            try:
                pool, ev = train_test_split(np.arange(len(TY)), test_size=0.5,
                                            stratify=TY, random_state=seed)
            except ValueError:
                continue
            if TY[ev].sum() in (0, len(ev)):
                continue
            gl_pool = base.predict_proba(TX[pool])[:, 1]
            o = np.argsort(gl_pool); sel = np.concatenate([o[:8], o[::-1][:8]])
            yac = TY[pool][sel]
            if len(np.unique(yac)) < 2:
                continue
            lo = LogisticRegression(max_iter=500).fit(TE[pool][sel], yac)
            p_lo = lo.predict_proba(TE[ev])[:, 1]
            rows.append(dict(target=T, seed=seed,
                             labels_only_auroc=roc_auc_score(TY[ev], p_lo),
                             labels_only_auprc=average_precision_score(TY[ev], p_lo)))
    return pd.DataFrame(rows)


def main():
    d2 = pd.read_csv(f"{R}/stage2_results.csv")
    dg = pd.read_csv(f"{R}/stage3_crossgen.csv")
    # (A) significance both axes, AUROC
    paired(d2, "target", "auroc")
    paired(dg, "method", "auroc")
    # (B) AUPRC headline (target axis has it)
    paired(d2, "target", "auprc")
    print("\nPooled AUPRC @k16 (target axis):")
    for s in ["random", "representative", "balanced"]:
        v = d2[(d2.strategy == s) & (d2.k == 16)].auprc
        print(f"  {s:15s} {v.mean():.3f} ± {v.std():.3f}")
    print(f"  base            {d2[d2.strategy=='base'].auprc.mean():.3f}")
    base_rate = 205/1133  # nipah example; report corpus-level context separately
    # (C) labels-only baseline
    lo = labels_only()
    lo.to_csv(f"{R}/stage6_labels_only.csv", index=False)
    print("\n==== labels-only vs blend (target axis, balanced, k=16) ====")
    for T in TARGETS:
        bl = d2[(d2.target == T) & (d2.strategy == "balanced") & (d2.k == 16)]
        lot = lo[lo.target == T]
        print(f"  {T:22s} blend AUROC {bl.auroc.mean():.3f} | labels-only {lot.labels_only_auroc.mean():.3f} "
              f"|| blend AUPRC {bl.auprc.mean():.3f} | labels-only {lot.labels_only_auprc.mean():.3f}")
    print(f"\n  POOLED blend AUROC {d2[(d2.strategy=='balanced')&(d2.k==16)].auroc.mean():.3f} | "
          f"labels-only {lo.labels_only_auroc.mean():.3f}")
    print(f"  POOLED blend AUPRC {d2[(d2.strategy=='balanced')&(d2.k==16)].auprc.mean():.3f} | "
          f"labels-only {lo.labels_only_auprc.mean():.3f}")
    # paired blend vs labels-only
    m = d2[(d2.strategy=='balanced')&(d2.k==16)][["target","seed","auroc","auprc"]].merge(
        lo, on=["target","seed"])
    dmean,lo2,hi2 = boot_ci((m.auroc - m.labels_only_auroc).values)
    print(f"  blend - labels_only AUROC: {dmean:+.3f} 95%CI[{lo2:+.3f},{hi2:+.3f}]")


if __name__ == "__main__":
    main()
