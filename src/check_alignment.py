#!/usr/bin/env python3
"""Assertion that feature_matrix.parquet and pairs_with_splits.parquet are row-aligned.

protein_id is NON-unique (113 designs recur), so an identifier-keyed merge
cartesian-expands rows and inflates the slice set. The two tables are in fact in
the same row order, so labels must be attached positionally. This script fails
loudly if that invariant ever breaks, and writes results/alignment_audit.csv.
"""
import sys, hashlib, pandas as pd

FM = "RATAN-PBind/features/feature_matrix.parquet"
PAIRS = "RATAN-PBind/data/pairs_with_splits.parquet"

def main():
    fm = pd.read_parquet(FM); pa = pd.read_parquet(PAIRS)
    assert len(fm) == len(pa), f"row count differs: fm {len(fm)} vs pairs {len(pa)}"
    assert (fm["protein_id"].values == pa["protein_id"].values).all(), \
        "protein_id order differs: attach features POSITIONALLY, never merge on protein_id"
    dups = int(pa["protein_id"].duplicated().sum())
    aud = pd.DataFrame({
        "source_row_index": range(len(pa)),
        "protein_id": pa.protein_id.values,
        "seq_sha1": [hashlib.sha1(str(s).encode()).hexdigest()[:16] for s in pa.sequence],
        "target": pa.target.values,
        "binding_label": pa.binding_label.astype(int).values,
        "design_method": pa.design_method.values,
        "author": pa.author.values,
    })
    aud.to_csv("results/alignment_audit.csv", index=False)
    print(f"OK: {len(pa)} rows row-aligned; {pa.protein_id.nunique()} unique protein_ids, "
          f"{dups} recurring; wrote results/alignment_audit.csv")

if __name__ == "__main__":
    sys.exit(main())
