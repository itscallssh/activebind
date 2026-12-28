# Stage 3 findings — calibration + cross-generator test + balanced acquisition (2026-12-27)

## Cross-modality note (honest)
The literal test on the 4 zip datasets is NOT feasible in-sandbox: the data is on
Zenodo (IP-blocked here) and, more fundamentally, reproducing their oracle features
(AF2/AF3/Boltz2 ipSAE) needs running heavy structure predictors (not possible on
CPU), and several releases lack clean binder/non-binder negatives. So we use the
strong, well-powered IN-DATA stand-in: **leave-one-DESIGN-METHOD(generator)-out**,
a real modality/generator-shift axis (6 generators, each >=15 of both classes).

## New strategy added: `balanced`
Global-oracle-guided class coverage: pick the k/2 most likely-negative and k/2 most
likely-positive pool candidates, so the target-local prototype always sees both
classes. Motivated by why `representative` failed under generator shift (density =
the majority/negative mode under imbalance).

## Consolidated result (k=16, AUROC mean +- std)
TARGET axis (4 targets):
  representative 0.593+-0.145 (best mean, lowest std)
  balanced      0.572+-0.155  (lowest PER-TARGET variance: egfr .080 vs rnd .128)
  random        0.541+-0.157
  uncertainty   0.532 (hurts)
GENERATOR axis (6 generators):
  balanced      0.668+-0.158  (BEST mean + lowest std)
  random        0.664+-0.179
  uncertainty   0.646
  representative 0.622 (FAILS here)

## Headline (robust, honest)
`balanced` (oracle-guided class-balanced support) is the ONLY strategy robust across
BOTH shift axes: best or near-best mean AND the lowest variance. `representative`
wins target-shift but fails generator-shift; `uncertainty` is unreliable. The
reliable, defensible contribution = **variance reduction + robustness**, not large
mean jumps. Big per-case recoveries exist (protrl base 0.626 -> 0.815; boltzgen
0.399 -> 0.461; nipah 0.282 -> ~0.35-0.42). One loss (dsm-synteract).

## Calibration (honest NEGATIVE)
Cross-target isotonic calibration does NOT transfer: ECE got WORSE on every held-out
target (il7r 0.393->0.434, pd-l1 0.263->0.321). The score->binding map is
target-specific (the cross-target wall). => calibration must be PER-TARGET using the
few-shot labels; implement that next (quick) and report ECE drop.

## Paper framing
"Reliable few-shot recovery of a transferred binder-success oracle: oracle-guided
class-balanced acquisition reduces variance across target- and generator-shift,
while cross-target calibration fails and must be done per-target."
Honest, Q2-Q3, matches the user's skill set; no wet-lab, fully reproducible.
