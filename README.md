# ActiveBind: label-free usability signals for transferred protein-binder oracles

Code and figures for the paper **"Label-Free Usability Signals for Transferred
Protein-Binder Oracles: A Systematic Evaluation, the Failure of Off-the-Shelf
Accuracy Estimators, the Honest Limits of Few-Shot Recovery, and Per-Target
Calibration"** (`paper/activebind.pdf`, references in `paper/references.bib`).

Supervised oracles that predict experimental binder success are accurate in
distribution but collapse toward chance on an unseen target, with a parallel
failure under design-method (generator) shift. This repository studies the
**decision around** such an oracle rather than another oracle:

1. **A systematic evaluation of label-free usability signals (core).** On 31
   independent leave-one-entity-out slices (targets, generators, labs) we compare
   nine label-free predictors of realized transfer AUROC with correlation,
   usability ranking AUROC, and a partial-rank confound control. The oracle's own
   score distribution -- dispersion (IQR rho=0.71, std rho=0.66) and location
   (mean rho=0.64) -- screens usability at ranking AUROC 0.88-0.90 and 84%
   leave-one-slice-out accuracy. Under confound control no single statistic is
   uniquely best (mean score is the most robust, partial rho=+0.57). A promising
   ten-slice pilot using score *entropy* (rho=0.92) **did not replicate** and is
   fully confounded.
2. **A negative on off-the-shelf accuracy estimators.** ATC (Garg et al. 2022)
   and DoC (Guillory et al. 2021) are *inverted* on this task (ranking AUROC 0.15
   and 0.18). Methods built for classification covariate shift do not transfer to
   binder-oracle usability.
3. **The honest limits of few-shot recovery.** With paired bootstrap + Wilcoxon
   tests, no label-acquisition policy reliably beats random reranking on both
   shift axes. `balanced` is kept only as the low-regret default.
4. **Per-target calibration that works where cross-target fails.** Held-out ECE
   drops from 0.238 to 0.088 (~63%, robust to 8/10/15 bins); cross-target
   isotonic transfer makes ECE worse.

> **Honesty note.** This repository keeps the superseded ten-slice pilot
> (`stage5`, figure f7) alongside the systematic evaluation (`stage9`, figure
> f10) and validation scatter (`stage8`, figure f9) that downgrade it, so the
> full arc is auditable. No per-slice tuning; every number is from a seeded
> script.

## Repository layout

```
src/        analysis scripts, one per stage (seeded)
results/    the CSV outputs each script produces + results/figures/*.png
paper/      manuscript (Markdown source + compiled PDF) + references.bib
notes/      data card and per-stage findings
```

### Scripts (`src/`)

| Script | What it produces |
|---|---|
| `al_experiment.py`      | Stage 1: global-refit oracle baseline |
| `al_stage2.py`          | Stage 2: target-conditioned few-shot recovery |
| `stage3.py`             | Stage 3: generator axis + cross-target calibration |
| `stage4_calib.py`       | Stage 4: per-target Platt calibration |
| `stage5_applicability.py` | Stage 5 (pilot): ten-slice entropy screen (figure f7) |
| `stage6_rigor.py`       | Stage 6: paired significance, AUPRC, labels-only baseline (figure f8) |
| `stage8_validation.py`  | Stage 8: 31-slice construction + cross-partition transfer (figure f9) |
| `stage9_baselines.py`   | Stage 9: nine-predictor systematic evaluation, ATC/DoC/disagreement/domain baselines, partial-Spearman confound control (figure f10) |
| `make_embeddings.py`    | ESM-2 (150M, t30) mean-pooled embeddings |
| `make_figures.py`       | Figures from the result CSVs |

Held-out ECE (stage 7) is in `results/stage7_heldout_ece.csv`.

### Figures (`results/figures/`)

`f1` transfer gap · `f3` acquisition robustness · `f5` per-target calibration ·
`f7` ten-slice pilot (superseded) · `f8` blend vs labels-only · `f9` std
validation scatter (31 slices) · `f10` nine-predictor comparison (the systematic
evaluation).

## Data

The labelled corpus is the public RATAN-PBind release (Kartic, Choi & Park,
*J. Cheminformatics* 2026; extending Overath et al. 2025 and WillItBind): 2,630
design-target pairs over 24 targets, 17.9% positive. See `notes/DATA_CARD.md`.
Raw data and derived artifacts (`data/`, `features/`, `*.parquet`, `*.npy`) are
not versioned (see `.gitignore`); they are regenerated from the public corpus.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/make_embeddings.py        # optional; needs fair-esm + torch
python src/al_stage2.py              # target-axis recovery
python src/stage3.py                 # generator axis + cross-target calibration
python src/stage4_calib.py           # per-target Platt
python src/stage5_applicability.py   # ten-slice pilot
python src/stage6_rigor.py           # significance + labels-only baseline
python src/stage8_validation.py      # 31-slice slices + cross-partition transfer
python src/stage9_baselines.py       # nine-predictor systematic evaluation
python src/make_figures.py           # figures
```

Every script sets a fixed seed; the environment is pinned in `requirements.txt`
(Python 3.12.16, CPU is sufficient). The paper is built with
`pandoc paper/activebind.md --citeproc --bibliography paper/references.bib --pdf-engine=pdflatex -o paper/activebind.pdf`.

## Limitations

- The screen is a coarse **usability filter, not an accuracy estimate**; no single
  statistic dominates, and honest exceptions exist (low-dispersion slices that are
  nonetheless usable).
- Validation is on **31 in-corpus leave-one-entity-out slices**, not a second
  external corpus; the generator/lab axis proxies modality shift.
- The calibration baseline beaten is cross-target isotonic; stronger baselines
  (temperature scaling, prior-shift correction) remain to be run.
- The oracle is a **LightGBM re-implementation**, a faithful stand-in for the
  published oracles, not the exact released models.
- Evaluation is **retrospective** on fixed labels; no wet-lab validation.

## Citation

```bibtex
@misc{shirdel2026activebind,
  title  = {Label-Free Usability Signals for Transferred Protein-Binder Oracles:
            A Systematic Evaluation, the Failure of Off-the-Shelf Accuracy
            Estimators, the Honest Limits of Few-Shot Recovery, and Per-Target
            Calibration},
  author = {Shirdel, Saman},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT (see `LICENSE`).
