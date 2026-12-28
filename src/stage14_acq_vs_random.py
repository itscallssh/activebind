#!/usr/bin/env python3
"""
Stage 14 -- reviewer demand: each acquisition policy vs RANDOM (not vs zero-shot),
paired by (entity, seed) at k=16, with bootstrap CI and BH correction, on both
axes. Uses the already-seeded per-seed runs (stage2 = target axis,
stage3_crossgen = generator axis).
"""
import numpy as np, pandas as pd
ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
G = np.random.default_rng(14)
POL = ["uncertainty", "diversity", "representative", "balanced", "hybrid"]
K = 16


def paired(df, ent):
    piv = df[df.k == K].pivot_table(index=[ent, "seed"], columns="strategy", values="auroc")
    if "random" not in piv: return None
    out = {}
    for p in POL:
        if p not in piv: continue
        d = (piv[p]-piv["random"]).dropna().values
        if len(d) < 3: continue
        bs = [np.mean(d[G.integers(0, len(d), len(d))]) for _ in range(5000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        # two-sided bootstrap p (fraction on far side of 0)
        pb = 2*min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0))
        out[p] = (d.mean(), lo, hi, min(pb, 1.0), len(d))
    return out


def bh(pvals):
    idx = np.argsort(pvals); m = len(pvals); adj = np.empty(m); prev = 1.0
    for r, i in enumerate(idx[::-1]): prev = min(prev, pvals[i]*m/(m-r)); adj[i] = prev
    return adj


def show(name, res):
    print(f"\n=== {name}: policy minus RANDOM at k={K} (paired) ===")
    ps = [res[p][3] for p in res]; adj = bh(ps)
    print(f"{'policy':14s}{'dAUROC':>9s}{'95% CI':>18s}{'p':>8s}{'p_BH':>8s}{'n':>4s}")
    for (p, (m, lo, hi, pv, n)), q in zip(res.items(), adj):
        star = " *" if (lo > 0 or hi < 0) else ""
        print(f"{p:14s}{m:+9.3f}   [{lo:+.3f},{hi:+.3f}]{pv:8.3f}{q:8.3f}{n:4d}{star}")


t = pd.read_csv(f"{ROOT}/activebind/results/stage2_results.csv")
g = pd.read_csv(f"{ROOT}/activebind/results/stage3_crossgen.csv")
rt = paired(t, "target"); rg = paired(g, "method")
show("TARGET axis", rt); show("GENERATOR axis", rg)

# save tidy
rows = []
for axis, res in [("target", rt), ("generator", rg)]:
    for p, (m, lo, hi, pv, n) in res.items():
        rows.append(dict(axis=axis, policy=p, d_vs_random=m, lo=lo, hi=hi, p=pv, n=n))
pd.DataFrame(rows).to_csv(f"{ROOT}/activebind/results/stage14_vs_random.csv", index=False)
print("\nWROTE stage14_vs_random.csv")
