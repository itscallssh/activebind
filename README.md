# ActiveBind: screening a transferred protein-binder oracle before you label

Code and figures for the paper **"Screening a Transferred Protein-Binder Oracle
Before You Label: An A-Priori Usability Signal, the Honest Limits of Few-Shot
Recovery, and Per-Target Calibration"** (`paper/activebind.pdf`).

Supervised oracles that predict experimental binder success are accurate in
distribution but collapse to chance on an unseen target, with a parallel failure
under design-method (generator) shift. This repository studies the **decision
around** such an oracle rather than another oracle:

1. **An a-priori usability screen, honestly validated.** A label-free dispersion
   statistic of the oracle's own scores screens whether the oracle is usable on a
   new slice. A tight ten-slice fit using score *entropy* (Spearman rho = 0.92)
   **did not replicate** on 31 independent leave-one-entity-out slices
   (rho = 0.35, n.s.). The signal that survives is the score **standard
   deviation**: rho = 0.69 (p = 2e-5), usability (AUROC >= 0.6) ranking AUROC
   0.86, 74% leave-one-slice-out accuracy, cross-partition transfer 0.84-0.88. It
   is reported as a screen for the worst collapses, not a precise predictor.
2. **The honest limits of few-shot recovery.** With paired bootstrap + Wilcoxon
   tests, no label-acquisition policy reliably beats random reranking on both
   shift axes (a reported negative). `balanced` is kept only as the low-regret,
   never-significantly-worse default.
3. **A screen-gated trust rule.** An oracle+local blend beats a labels-only model
   by +0.085 AUROC (95% CI [0.053, 0.117]) *where the screen says healthy*, and
   loses on the flagged collapse (nipah).
4. **Per-target calibration that works where cross-target fails.** Held-out ECE
   drops from 0.238 to 0.088 (~63%, robust to 8/10/15 bins); cross-target
   isotonic transfer makes ECE worse.

> **Honesty note.** This repository deliberately keeps the superseded ten-slice
> result (`stage5`, figure f7) alongside the independent validation (`stage8`,
> figure f9) that downgrades it, so the full arc is auditable.

## Repository layout

```
src/        analysis scripts, one per stage (seeded)
results/    the CSV outputs each script produces + results/figures/*.png
paper/      manuscript (Markdown source + compiled PDF)
notes/      data card and per-stage findings
```

### Scripts (`src/`)

| Script | What it produces |
|---|---|
| `al_experiment.py`      | Stage 1: global-refit oracle baseline |
| `al_stage2.py`          | Stage 2: target-conditioned few-shot recovery (`results/stage2_results.csv`) |
| `stage3.py`             | Stage 3: generator axis + cross-target calibration (`results/stage3_*.csv`) |
| `stage4_calib.py`       | Stage 4: per-target Platt calibration (`results/stage4_calib.csv`) |
| `stage5_applicability.py` | Stage 5 (exploratory): ten-slice entropy screen (`results/stage5_applicability.csv`, figure f7) |
| `stage6_rigor.py`       | Stage 6: paired significance, AUPRC, labels-only baseline (`results/stage6_labels_only.csv`, figure f8) |
| `stage8_validation.py`  | Stage 8: 31-slice independent validation + cross-partition transfer (`results/stage8_validation.csv`, figure f9) |
| `make_embeddings.py`    | ESM-2 (150M, t30) mean-pooled embeddings |
| `make_figures.py`       | Figures f1-f9 from the result CSVs |

Held-out ECE (stage 7) is reported in `results/stage7_heldout_ece.csv`.

### Figures (`results/figures/`)

`f1` transfer gap · `f3` acquisition robustness · `f5` per-target calibration ·
`f7` exploratory ten-slice screen (superseded) · `f8` blend vs labels-only ·
`f9` 31-slice independent validation (the validated screen). `f2/f4/f6` are
earlier recovery/variance diagnostics.

## Data

The labelled corpus is the public RATAN-PBind release (extending Overath et al.
2025 and WillItBind): 2,630 design-target pairs over 24 targets, 17.8% positive,
with sequences, `design_method`, originating `author`/lab, and computational
features. See `notes/DATA_CARD.md` for fields and provenance.

Raw data and derived artifacts (`data/`, `features/`, `*.parquet`, `*.npy`) are
**not** versioned here (see `.gitignore`); they are regenerated from the public
corpus. Place `pairs_with_splits.parquet` and `feature_matrix.parquet` under
`data/` / `features/`, then run `make_embeddings.py` to produce `esm2_emb.npy`.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (optional) regenerate embeddings; needs fair-esm + torch
python src/make_embeddings.py

python src/al_stage2.py          # target-axis recovery
python src/stage3.py             # generator axis + cross-target calibration
python src/stage4_calib.py       # per-target Platt
python src/stage5_applicability.py   # exploratory ten-slice screen
python src/stage6_rigor.py       # significance + labels-only baseline
python src/stage8_validation.py  # 31-slice independent validation
python src/make_figures.py       # figures f1-f9
```

Every script sets a fixed seed; the environment is pinned in `requirements.txt`
(Python 3.12.16, CPU is sufficient). Numbers in the paper come directly from the
CSVs these scripts emit.

## Limitations

- The screen is a coarse **usability filter, not an accuracy estimate**; the
  middle of its range is noisy (lowest-dispersion third ~70% unusable, highest
  third ~80% usable).
- Validation is on **31 in-corpus leave-one-entity-out slices**, not a second
  external corpus; the generator/lab axis stands in for modality shift.
- The oracle is a **LightGBM re-implementation**, a faithful stand-in for the
  published oracles, not the exact released models; thresholds would be re-fit
  per oracle.
- Evaluation is **retrospective** on fixed labels; no wet-lab validation. A
  prospective closed-loop campaign is the decisive test.
- ESM-2 150M (`t30`) embeddings; the ten target x method "cells" are excluded
  from the clean screen analysis because they leak (same target and method
  remain in training).

## Citation

```bibtex
@misc{shirdel2026activebind,
  title  = {Screening a Transferred Protein-Binder Oracle Before You Label:
            An A-Priori Usability Signal, the Honest Limits of Few-Shot
            Recovery, and Per-Target Calibration},
  author = {Shirdel, Saman},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT (see `LICENSE`).
