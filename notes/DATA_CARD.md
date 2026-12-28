# Data card — ActiveBind testbed (built 2026-12-27)

## Source (public, reproducible)
- RATAN-PBind repo (github.com/kartic03/RATAN-PBind) — cloned to work/RATAN-PBind
  - data/pairs_with_splits.parquet — 2,630 labelled pairs, 24 targets, binding_label 0/1, design_method, author, per-pair scores, split(train/val/test)
  - features/feature_matrix.parquet — 2,630 × 469 features (aac_*, physchem, structure/confidence; + prototype block in 470-model)
  - models/lgb_proto_470.pkl — SOTA LightGBM baseline; outputs/* reproduce every reported number
- WillItBind repo (github.com/sermare/willitbind) — code+figs only; raw CSV (proteinbase) gitignored
- data/external/overath_clean.csv (in RATAN repo) — Overath 2025 meta-analysis cleaned
- User zip (4 Nature-family 2025 datasets) — reserved for the cross-modality side-test

## Key numbers (verified locally)
- 17.8% binders overall. Splits: train 1846 / val 392 / test 392.
- Targets usable as held-out (binders ≥ ~8): nipah(1030/103), egfr(826/128), il7r(97/62), pd-l1(75/39), human-insulin-receptor(35/21), human-pdgfr-beta(30/18), human-mzb1-perp1(30/15), spcas9(20/14), human-pmvk(30/10), ifnar2(20/8), mdm2(27/8).
- 4 all-negative targets (0 binders): human-serum-albumin, human-tnfa, human-gm2a, human-orm2 — excluded from per-target AUROC.
- Boltz2 features ~60% missing; ESMFold pLDDT / ProteinMPNN ~0% missing.

## SOTA baseline we must beat/extend (RATAN-PBind, their outputs/)
- Few-shot recovery (RANDOM support draws), r10_fewshot_auprc.csv: k=0 AUROC 0.574 → k=1 0.648 → k=2 0.700 → k=5 0.704. Paper: 100 draws, spread 0.302–0.994.
- LOTO per-target (phase6c): AUROC 0.39–0.85; prototype feature sometimes HURTS (pd-l1 0.50 vs 0.71 no-proto; insulin-R 0.46 vs 0.79). Rich sub-finding.
- They have src/r14_fewshot_variability.py = study random support variability, but NO active-learning label selection. ← our gap is clean.

## Our contribution (direction 1)
Active-learning acquisition: choose WHICH few labels to obtain for a new/held-out target to maximise mean AUROC/AUPRC AND minimise variance vs random support draws; with calibration + honest applicability domain. Cross-modality side-test on the 4 zip datasets.
