#!/usr/bin/env python3
"""Generate ESM-2 mean-pooled embeddings for every design sequence.
Saves features/esm2_emb.npy (N x D) aligned to features/esm2_order.csv (protein_id)."""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel

ROOT = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
PAIRS = os.path.join(ROOT, "RATAN-PBind/data/pairs_with_splits.parquet")
OUTDIR = os.path.join(ROOT, "activebind/features")
MODEL = "facebook/esm2_t30_150M_UR50D"

def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_parquet(PAIRS)[["protein_id", "sequence"]].drop_duplicates("protein_id")
    df = df[df.sequence.notna() & (df.sequence.str.len() > 0)].reset_index(drop=True)
    print(f"{len(df)} unique sequences", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    torch.set_num_threads(4)
    embs = []
    B = 16
    with torch.no_grad():
        for i in range(0, len(df), B):
            seqs = df.sequence.iloc[i:i+B].tolist()
            seqs = [s[:1022] for s in seqs]
            enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            out = model(**enc).last_hidden_state  # B x L x D
            mask = enc["attention_mask"].unsqueeze(-1)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(pooled.cpu().numpy().astype("float32"))
            if (i // B) % 10 == 0:
                print(f"  {i+len(seqs)}/{len(df)}", flush=True)
    E = np.vstack(embs)
    np.save(os.path.join(OUTDIR, "esm2_emb.npy"), E)
    df[["protein_id"]].to_csv(os.path.join(OUTDIR, "esm2_order.csv"), index=False)
    print("WROTE", E.shape, flush=True)

if __name__ == "__main__":
    main()
