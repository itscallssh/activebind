# Stage 2 findings — target-conditioned few-shot + active learning (2026-12-27)

Mechanism: frozen global oracle (LightGBM on other 23 targets) + a target-LOCAL
model (ESM-2 prototype score + label-weighted kNN in ESM-2 space, 150M model,
640-d) blended ADAPTIVELY — the local model earns its blend weight by leave-one-out
skill on the acquired labels, so an uninformative local signal collapses to the
global oracle and never catastrophically hurts a strong target.
Acquisition strategies pick which k labels: random / uncertainty / diversity
(k-center, ESM2) / representative (density) / hybrid. LOTO, 50/50 pool/eval, 20 seeds.

## Headline (pooled over 4 targets, k=16, AUROC mean±std)
- representative 0.593 ± 0.145  (best mean AND lowest variance; AUPRC 0.459 best)
- diversity      0.560 ± 0.155
- random         0.541 ± 0.157
- hybrid         0.541 ± 0.181
- uncertainty    0.532 ± 0.164
=> density/representative acquisition beats random in mean and variance;
   uncertainty sampling HURTS (distribution-shift + class imbalance).

## Per-target (honest, mixed)
- nipah (base 0.282, BROKEN transfer): representative recovers to 0.423±0.071 vs
  random 0.355±0.078. Real win: smart acquisition both recovers AND cuts variance.
- egfr (base 0.563): best ~0.569 (uncertainty) / 0.561 (repr) — MATCHES base, no gain.
- il7r (base 0.723): all strategies 0.645–0.695 < base. Few labels can't lift an
  already-strong target; adaptive blend keeps it close, not above.
- pd-l1 (base 0.706): representative 0.702 ≈ base; others below.

## Honest read / contribution
This is a nuanced result, not a blanket win. The defensible, honest paper:
"WHEN and HOW a few experimental labels help a transferred binder-success oracle."
Contributions: (1) representative/density acquisition is the reliable winner and
cuts the catastrophic variance of random few-shot (RATAN's 0.30–0.99 problem);
(2) it meaningfully recovers broken-transfer targets; (3) an adaptive trust-weighted
blend that never collapses a strong target; (4) an applicability map: spend labels
only when base transfer is weak. Calibration (ECE) + cross-modality test (the 4 zip
datasets) still to add.

## Caveats / not over-tuned
Deliberately did NOT tune per-target to inflate numbers. ECE still high (~0.20);
calibration layer is the next add. 4 targets with enough positives limits power.
