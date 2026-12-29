#!/usr/bin/env python3
"""Stage 17 -- external-corpus replication on the Overath et al. dataset.

Independent corpus: 913 binders on 5 targets (egfr, insulin-receptor, il7r, mdm2,
pd-l1) with their own sequences and labels (Overath et al., CC BY 4.0), none of
them RATAN-PBind rows. We embed them with ESM-2-150M, train a transfer oracle on
RATAN-PBind binders with the Overath target left out (genuine LOTO transfer to an
external corpus), score each Overath target slice, and test whether the
score-dispersion screen still ranks realized transfer AUROC out of corpus.
"""
import os, warnings, hashlib, time; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, esm
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
EXT = f"{ROOT}/RATAN-PBind/data/external/overath_clean.csv"
PAIRS = f"{ROOT}/RATAN-PBind/data/pairs_with_splits.parquet"
EMB = f"{ROOT}/activebind/features/esm2_emb.npy"
ORD = f"{ROOT}/activebind/features/esm2_order.csv"
CACHE = f"{ROOT}/dedup/overath_esm150.npz"
OUT = f"{ROOT}/dedup/stage17_external_slices.csv"

def lgbm(rs=0):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        n_jobs=4, verbose=-1, random_state=rs)

def embed(seqs, ids):
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True); return z["emb"], list(z["ids"])
    model, alph = esm.pretrained.esm2_t30_150M_UR50D()
    model = model.eval(); bc = alph.get_batch_converter()
    out = np.zeros((len(seqs), 640), np.float32); t0 = time.time()
    for i in range(0, len(seqs), 8):
        data = [(ids[j], seqs[j][:1022]) for j in range(i, min(i+8, len(seqs)))]
        _, _, toks = bc(data)
        with torch.no_grad():
            rep = model(toks, repr_layers=[30])["representations"][30]
        for j,(pid,s) in enumerate(data):
            L = min(len(s), 1022); out[i+j] = rep[j,1:L+1].mean(0).numpy()
        if i % 160 == 0: print(f"  embed {i}/{len(seqs)}  {time.time()-t0:.0f}s", flush=True)
    np.savez(CACHE, emb=out, ids=np.array(ids, dtype=object)); return out, ids

def main():
    ext = pd.read_csv(EXT)
    Eo, oids = embed(ext.binder_seq.tolist(), ext.binder_id.tolist())
    ext = ext.set_index("binder_id").loc[oids].reset_index()
    yo = ext.label.astype(int).values; to = ext.target.values

    # RATAN training pool: ESM-2-150M embeddings + target labels
    pairs = pd.read_parquet(PAIRS)
    E = np.load(EMB); order = pd.read_csv(ORD)["protein_id"].tolist(); em = {p:i for i,p in enumerate(order)}
    pairs = pairs[pairs.protein_id.isin(em)].reset_index(drop=True)
    Er = np.array([E[em[p]] for p in pairs.protein_id])
    yr = pairs.binding_label.astype(int).values; tr_tgt = pairs.target.values

    rows = []
    for T in pd.unique(to):
        m = to == T
        if (yo[m]==1).sum() < 8 or (yo[m]==0).sum() < 8: continue
        keep = tr_tgt != T                      # leave this target out of RATAN training
        members = [lgbm(s).fit(Er[keep], yr[keep]) for s in range(3)]
        s = members[0].predict_proba(Eo[m])[:,1]
        rows.append(dict(target=T, n=int(m.sum()), pos=int(yo[m].sum()),
            auroc=float(roc_auc_score(yo[m], s)), std=float(s.std()),
            iqr=float(np.subtract(*np.percentile(s,[75,25]))), mean=float(s.mean())))
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print("\n=== EXTERNAL (Overath) per-target transfer ===")
    print(df.round(3).to_string(index=False))
    A = df.auroc.values
    print(f"\nmean external AUROC {A.mean():.3f}  (range {A.min():.3f}-{A.max():.3f})")
    if len(df) >= 3:
        for p in ["iqr","std","mean"]:
            rho = spearmanr(df[p], A)[0]
            order_ok = (df.sort_values(p).auroc.values)
            print(f"  {p:5s} rho={rho:+.3f}  (ranks AUROC: {[round(x,2) for x in order_ok]})")

if __name__ == "__main__":
    main()
