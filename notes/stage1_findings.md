# Stage 1 findings — global-refit active learning (2026-12-27)

Mechanism tested: base LightGBM on the other 23 targets; reveal k labels of the
held-out target, ADD them to the global training set, refit, score on a fixed
50% eval split of the target. 20 seeds. Strategies: random / uncertainty /
diversity(k-center) / representative(density).

## Results (per target, AUROC mean±std)
- **egfr** (base 0.563): k=16 representative 0.611±0.025 > random 0.592±0.043
  (higher mean AND ~half the variance). uncertainty HURTS (0.544). diversity flat.
  → supports the thesis in the clean case: density/representative acquisition
  beats random with lower variance.
- **nipah** (base 0.282, transfer is broken / anti-correlated): best any strategy
  at k=16 ≈ 0.37, still below chance. A few labels added to a GLOBAL model cannot
  repair a broken transfer. (cross-target wall.)
- il7r, pd-l1: still computing at time of writing.

## Honest read / design decision
Global-refit AL gives only a weak, target-dependent gain: it helps where transfer
already half-works (egfr) and does nothing where it is broken (nipah). The regime
where "which labels" truly bites — and where RATAN-PBind's huge 0.30–0.99 spread
lives — is the TARGET-CONDITIONED few-shot mechanism (a local/prototype model the
k labels directly drive), not a global refit.

## Recommended Stage 2
Rebuild the few-shot step as target-conditioned: a per-target local model (kNN /
logistic on the k labels) or a prototype-similarity feature, blended with the
global oracle; then run the same acquisition strategies. This is where variance
reduction is the real contribution. May need ESM-2 embeddings (regenerate locally,
since Zenodo is IP-blocked).
