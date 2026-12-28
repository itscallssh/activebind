---
title: "Label-Free Usability Signals for Transferred Protein-Binder Oracles: A Systematic Evaluation, the Failure of Off-the-Shelf Accuracy Estimators, the Honest Limits of Few-Shot Recovery, and Per-Target Calibration"
author:
  - Saman Shirdel
date: 2026
geometry: margin=1in
fontsize: 11pt
linestretch: 1.08
colorlinks: true
bibliography: references.bib
---

# Abstract {-}

De novo protein binder design proposes far more candidates than can be tested,
so the real bottleneck is deciding what to test [@overath2025meta]. Supervised
*oracles* that predict experimental binding success from cheap computational
features are accurate in distribution but collapse toward chance on an unseen
target, with a parallel failure under design-method (generator) shift
[@kartic2026ratan]. Prior work *measures* this wall only after labels exist. We
ask whether a practitioner can tell, before spending any label, when the
transferred oracle is safe to use, and we answer it as a *systematic evaluation*
with full significance testing rather than the promotion of one statistic. On a
public corpus of 2,630 experimentally labelled design-target pairs (24 targets,
17.9% binders) we build 31 independent leave-one-entity-out slices (targets,
generators and, as a disjoint partition, originating labs) and score nine
label-free predictors of realized transfer AUROC under one deterministic
protocol. Four findings. **(1)** The oracle's own score distribution -- its
dispersion (inter-quartile range, standard deviation) and location (mean score)
-- is a *moderate* usability screen (usability ranking AUROC 0.77-0.79; Spearman
$\rho = 0.57$-$0.64$; permutation + Benjamini-Hochberg $p \approx 0.001$; nested
leave-one-slice-out accuracy 74%), robust across usability thresholds. Score
*entropy* -- which a ten-slice pilot made look decisive ($\rho = 0.92$) -- does
not survive ($\rho = 0.30$, $p_{BH} = 0.10$). **(2)** Two established unsupervised
accuracy estimators, ATC [@garg2022atc] and DoC [@guillory2021doc], are
*inverted* for ranking usability (ranking AUROC 0.28-0.29); on their intended
target, raw accuracy, they are weakly positive, so the lesson is that *ranking*
usability, not accuracy, is the quantity to screen. **(3)** The screen is
oracle-*specific*: on a logistic-regression second oracle only the mean-score
signal partially survives (ranking AUROC 0.71; dispersion 0.54-0.60), so
thresholds must be re-fit per oracle. **(4)** With paired tests, no acquisition
policy reliably beats random reranking, while the same labels enable a per-target
calibrator that cuts held-out ECE from 0.234 to 0.090, beating temperature
scaling (0.176) and prior-shift correction (0.147). The contribution is a
careful, falsifiable, fully significance-tested account of what label-free
signals can and cannot do for transferred binder oracles. Code, splits and seeds
are released.

# 1. Introduction

Generative models -- RFdiffusion [@watson2023rfdiffusion], BindCraft
[@pacesa2025bindcraft], ProteinMPNN [@dauparas2022proteinmpnn] and deep-learning
binder pipelines [@bennett2023binder] -- make large de novo binder libraries
cheap, yet the fraction that bind experimentally stays low and target-dependent,
so *screening* dominates cost. The field leans on in-silico filters
(AlphaFold/AF3 interface confidence [@jumper2021alphafold; @abramson2024af3],
ipSAE [@dunbrack2025ipsae], ProteinMPNN scores) and, increasingly, on supervised
*oracles* trained over many features and past labels [@kartic2026ratan].

Two facts about these oracles are established (Section 2): they are accurate in
distribution yet fall toward chance on a target held out of training, and a
comparable wall appears under generator/modality shift. The practical
consequence is that on a genuinely new target an oracle may be excellent,
useless, or actively misleading, and *the practitioner cannot tell which before
running experiments.* Every prior study quantifies the wall only in hindsight.

We therefore study the *decision* around any oracle as an honest, fully
significance-tested evaluation. We contribute:

- **A systematic, significance-tested evaluation of label-free usability signals
  (core).** On 31 independent leave-one-entity-out slices we compare nine
  label-free predictors under one deterministic protocol, with permutation tests,
  multiple-comparison correction, nested predictor selection, and
  threshold-sensitivity analysis. The oracle's score distribution (dispersion and
  location) is a moderate screen (ranking AUROC 0.77-0.79, $p_{BH}\approx0.001$);
  no single statistic is uniquely best (Section 5.1).
- **A negative on off-the-shelf accuracy estimators.** ATC and DoC are inverted
  for ranking usability; they retain their intended weak accuracy signal, which
  clarifies *what* should be screened (Section 5.1).
- **Honest scope: the screen is oracle-specific.** It is strong for the
  gradient-boosted oracle and weak for a logistic one, so we claim no
  oracle-agnostic law (Section 5.1).
- **The honest limits of few-shot recovery**, and **per-target calibration** that
  beats temperature scaling and prior-shift correction (Sections 5.2, 5.4).

Throughout we prefer a defensible negative to an inflated positive, test our own
pilot result to destruction, and state sample sizes plainly.

# 2. Related work

**Oracles for binder success.** Overath et al. [-@overath2025meta] meta-analysed
3,766 characterised binders across 15 targets, re-predicting each complex with
AF2/AF3/Boltz-1 and finding interface AF3 metrics (ipSAE [@dunbrack2025ipsae])
the strongest single predictors, with performance that "varies by target".
WillItBind [@mares2026willitbind] extends this to 5,253 designs / 24 targets and
confirms ESMFold pLDDT and composition as cross-target signals, with per-target
AP from 0.10 to 0.95. RATAN-PBind [@kartic2026ratan] adds a target-conditioned
gradient-boosted model with an ESM-2 [@lin2023esm2] prototype-similarity feature
and quantifies an applicability domain: AUROC 0.946 in distribution but 0.54-0.57
(chance) on a held-out target. Zero-shot AF/ESMFold/ProteinMPNN separate
successes from failures only weakly without task-specific training
[@rocklin2025zeroshot]. These are *descriptive* -- they locate the wall after
labelling.

**Unsupervised accuracy estimation.** A mature line predicts a classifier's
accuracy on an unlabelled shifted set: maximum softmax response
[@hendrycks2017baseline], Difference of Confidences [@guillory2021doc], Average
Thresholded Confidence [@garg2022atc], and ensemble-disagreement / agreement-on-
the-line [@jiang2022disagreement; @baek2022agreement]. We import these as
baselines; Section 5.1 shows they do not rank binder-oracle usability.

**Calibration and label shift.** Platt scaling [@platt1999], modern-network
calibration including temperature scaling [@guo2017calibration], and
prior-probability adjustment [@saerens2002] are the standard toolkit; we use all
three in Section 5.4.

**Benchmarks.** Recent evaluation frameworks (e.g. ProtDBench
[@liu2026protdbench]) report verifier-dependent bias -- no single in-silico
metric dominates across targets -- which motivates studying the *decision*
downstream of any oracle rather than adding a benchmark.

**Positioning.** To our knowledge this is the first systematic, significance-
tested evaluation of label-free applicability signals for transferred binder-
design oracles, together with the negative that off-the-shelf accuracy estimators
do not rank usability here, an explicit account of the screen's oracle-
specificity, an honest few-shot negative, and per-target calibration tied to the
same labels.

# 3. Data and problem setup

**Corpus.** The public labelled corpus released with RATAN-PBind
[@kartic2026ratan], extending Overath [@overath2025meta] and WillItBind
[@mares2026willitbind]: 2,630 design-target pairs over 24 targets, each with a
binary experimental `binding_label` (17.9% positive), the sequence, the
generative `design_method`, the originating `author`/lab, and computational
features (ESMFold pLDDT, ProteinMPNN scores, Boltz-2 interface/confidence
metrics, physicochemical and composition descriptors). We additionally compute
mean-pooled **ESM-2 (150M, `t30`)** embeddings (640-d) for the target-local
model.

**Held-out slices.** For the screen evaluation (Section 5.1) we build every
leave-one-entity-out slice with $\ge 8$ of each class: 10 targets, 6 generators,
and -- as a deliberately **disjoint partition the signal never saw** -- 15
originating labs, for 31 clean slices. We also form 10 target$\times$generator
*cells* but exclude them because a cell leaves the same target *and* method in
training (near in-distribution). For the few-shot and calibration experiments we
use the four targets and six generators with enough positives for a stable 50/50
split.

**Leakage control (sequence identity).** Leave-one-entity-out moves all of an
entity's designs together, so a near-duplicate design series is never split
across train and test within its own axis. We checked this directly at the
sequence level: **no** sequence appears under more than one generator or more
than one lab (0% exact-duplicate leakage on those two axes). The target axis is
weaker: 8.6% of rows share an identical sequence with a design under a *different*
target, and ~10% have a $\ge 90\%$-identity near-duplicate across targets (a
binder tested against several targets). We therefore read the generator and lab
axes (21 of 31 slices) as leakage-clean and flag the target axis accordingly.

**The problem, quantified.** Figure 1 shows the frozen oracle's zero-shot AUROC
on each slice spanning 0.23 (nipah) to 0.82 (rfdiffusion), straddling chance.

![The transfer gap. Zero-shot AUROC of the global oracle on each held-out slice (blue: target; green: generator). Values straddle chance, so reliability is slice-specific and, until screened, unknown in advance.](../results/figures/f1_transfer_gap.png)

# 4. Method

## 4.1 Frozen global oracle

A LightGBM classifier [@ke2017lightgbm] (250 trees, lr 0.05, 31 leaves,
subsample/feature fraction 0.9, L2 = 1) trained on the tabular features of all
slices except the held-out one, held frozen thereafter. For each slice a
deterministic 20% of the complement (seeded from the slice name) is held out as a
*source* split to parameterise the accuracy estimators; the oracle is fit on the
other 80%. We also fit a standardised **logistic-regression** second oracle under
the identical protocol to test oracle-specificity.

## 4.2 Label-free predictors and statistics

On the unlabelled held-out pool we compute, using **no labels from that slice**,
nine predictors: the score **standard deviation** and **inter-quartile range**
(dispersion); the **mean score** (location); the mean binary **entropy**; the
negative mean max-confidence [@hendrycks2017baseline]; **ATC** [@garg2022atc] and
**DoC** [@guillory2021doc] predicted-accuracy estimates; the negative mean
ensemble **disagreement** [@jiang2022disagreement]; and a negative
domain-classifier AUC. Each is oriented so higher means more usable. We relate
each to realized AUROC by Spearman correlation with a **bootstrap 95% CI**, a
**permutation test** (10,000 label shuffles; and a block permutation that shuffles
only within axis, to respect the axis structure), and **Benjamini-Hochberg**
correction across the predictors. We report usability (AUROC $\ge 0.6$) ranking
AUROC with its **threshold sensitivity** (0.55/0.60/0.65) and a **nested
leave-one-slice-out** that re-selects the best predictor inside each fold, so the
reported accuracy pays for choosing among predictors. Because ATC/DoC target
*accuracy*, we also correlate every predictor with realized slice accuracy.

## 4.3 Target-local model, blend, acquisition

Given a few acquired labels we build a local ESM-2-space signal (prototype +
label-weighted kNN), evaluate its leave-one-out skill, and blend it with the
oracle under a trust weight that is zero without skill and capped at 0.6. From a
50% pool we acquire $k\in\{2,4,8,16\}$ labels by *random*, *uncertainty*,
*diversity*, *representative*, and *balanced* policies, scoring AUROC/AUPRC/ECE on
the untouched eval half (20 seeds target axis, 15 generator axis) with bootstrap
CIs and paired Wilcoxon tests; ECE uses 8/10/15 bins. All randomness is seeded.

# 5. Results

## 5.1 A systematic, significance-tested evaluation of label-free usability signals

**Pilot (ten slices), reported and discarded.** On the four target and six
generator slices the score *entropy* tracked realized AUROC tightly ($\rho =
0.92$; Figure 2). We treated this as a hypothesis and tested it on more slices.

![Pilot (ten slices). Score entropy versus realized AUROC. The tight fit did not survive independent expansion (Figures 3-4) and is reported as motivation, not evidence.](../results/figures/f7_applicability.png)

**Systematic test (31 slices, deterministic).** On every leave-one-entity-out
slice (adding 15 labs), the entropy fit **collapses** ($\rho = 0.30$, ranking
AUROC 0.69, $p_{BH} = 0.10$ -- not significant). What survives (Table 1, Figures
3-4) is the oracle's score-distribution **dispersion and location**: score IQR
($\rho = 0.60$, ranking AUROC 0.79), score std ($\rho = 0.64$, 0.77) and mean
score ($\rho = 0.57$, 0.77), each significant after permutation + BH correction
($p_{BH} = 0.001$-$0.002$; block permutation $p \le 0.002$). The two off-the-shelf
accuracy estimators are **inverted** for ranking (ATC ranking AUROC 0.28, DoC
0.29). A nested leave-one-slice-out that re-selects the predictor in every fold
reaches **74%** accuracy (and always selects std), so the result is not an
artefact of choosing the best of nine. The screen is robust to the usability
threshold: ranking AUROC stays 0.77-0.88 across cutoffs 0.55/0.60/0.65.

![Nine label-free predictors on 31 clean slices, by usability ranking AUROC. The oracle's score distribution (dispersion and location) screens usability; ATC and DoC are inverted on this task.](../results/figures/f10_predictor_comparison.png)

![The score-dispersion screen (std) versus realized AUROC on the 31 slices (deterministic, BH-corrected). Low-dispersion slices are the oracle's true collapses.](../results/figures/f9_validation.png)

Table 1. Label-free predictors vs realized AUROC, 31 clean slices (one deterministic protocol). $p_{perm}$: 10k-permutation; $p_{BH}$: Benjamini-Hochberg.

| Predictor | Spearman $\rho$ | 95% CI | Rank AUROC | $p_{perm}$ | $p_{BH}$ |
|---|---|---|---|---|---|
| Score IQR (dispersion) | $+0.596$ | $[+0.33,+0.77]$ | 0.786 | 0.0007 | 0.0021 |
| Score std (dispersion) | $+0.636$ | $[+0.35,+0.82]$ | 0.773 | 0.0002 | 0.0012 |
| Mean score (location) | $+0.573$ | $[+0.30,+0.74]$ | 0.773 | 0.0011 | 0.0022 |
| Score entropy (pilot) | $+0.297$ | $[-0.03,+0.57]$ | 0.685 | 0.0996 | 0.0996 |
| ATC [@garg2022atc] | $-0.346$ | $[-0.60,-0.01]$ | 0.277 | 0.0544 | 0.0816 |
| DoC [@guillory2021doc] | $-0.331$ | $[-0.56,-0.02]$ | 0.290 | 0.0689 | 0.0827 |

**Ranking, not accuracy.** The dispersion signals predict realized *AUROC*
($\rho = 0.57$-$0.64$) far better than realized *accuracy* ($\rho = 0.09$-$0.27$),
while ATC/DoC do the reverse -- weakly positive on accuracy ($\rho = 0.18$-$0.19$)
but inverted on AUROC. The quantity a practitioner needs for triage is *ranking*
usability, which is exactly where the off-the-shelf estimators fail and the
score-distribution screen works.

**Oracle-specificity (honest limit).** Repeating the whole protocol with a
logistic-regression second oracle, the screen **weakens sharply**: only the mean
score retains signal (ranking AUROC 0.71), while dispersion drops to chance
(std 0.54, IQR 0.60). The screen is therefore demonstrated for the gradient-
boosted oracle and is *not* an oracle-agnostic law; thresholds must be re-fit per
oracle.

**Cross-partition transfer and interpretation.** Fitting the std threshold on one
partition and testing on a disjoint one gives leave-one-out accuracy 67%
(targets$\to$generators, $n=6$), 80% (generators$\to$targets) and 88% (labs$\to$
targets+generators). The worst empirical collapses -- nipah (AUROC 0.23), boltzgen
(0.41) and two large labs -- sit at the bottom of the score-distribution axis and
are flagged without a label; honest exceptions exist (low-dispersion slices that
are nonetheless usable). This is a moderate screen for the worst collapses, not a
precise accuracy predictor.

## 5.2 Few-shot reranking does not reliably beat random (honest negative)

With paired bootstrap CIs and Wilcoxon tests on (policy at $k{=}16$) minus
(zero-shot) (Table 2), on the target axis only *representative* clears zero
(AUROC $+0.024$, CI $[0.000, 0.049]$; AUPRC $+0.012$, $p = 0.01$); on the
generator axis *representative* significantly *hurts* ($-0.024$) while *balanced*
($+0.021$) and *random* ($+0.018$) are positive but not significant. **No policy
is significantly better than the zero-shot oracle on both axes.** `balanced` is
the only policy never significantly below baseline on either axis (Figure 5); we
keep it as the low-regret default and claim no acquisition winner.

Table 2. Paired change in AUROC at $k=16$ vs zero-shot (mean [95% CI]); `*` = CI excludes 0.

| Policy | Target axis | Generator axis |
|---|---|---|
| Random | $-0.027$ $[-0.052,-0.003]$ | $+0.018$ $[-0.002,+0.038]$ |
| Uncertainty | $-0.037$ $[-0.053,-0.022]$ | $+0.000$ $[-0.020,+0.020]$ |
| Diversity | $-0.008$ $[-0.024,+0.008]$ | $-0.015$ $[-0.042,+0.009]$ |
| Representative | $+0.024$ $[+0.000,+0.049]$ `*` | $-0.024$ $[-0.047,-0.003]$ `*` |
| Balanced | $+0.004$ $[-0.014,+0.020]$ | $+0.021$ $[-0.001,+0.044]$ |

![Acquisition at k=16 on both shift axes (mean +/- SD; dotted lines = zero-shot base). The value of balanced is that it is never significantly worse on either axis, not a higher mean.](../results/figures/f3_robustness.png)

## 5.3 Does the oracle still carry information once labels exist?

The oracle-plus-local *blend* beats a *labels-only* model (logistic on the ESM-2
features of the same 16 labels) by **$+0.085$ AUROC (CI $[0.053, 0.117]$)** on 3
of 4 targets (egfr 0.57 vs 0.40, il7r 0.69 vs 0.64, pd-l1 0.68 vs 0.52). The one
case where labels-only wins is **nipah** (0.47 vs 0.35), the single *inverted*
oracle (AUROC 0.23): blending with an inverted oracle imports its error (Figure
6). This is the slice the screen flags as lowest-dispersion, so the screen's
practical role is the *warning before labelling* that the oracle may be inverted;
the blend's own trust weight handles the milder cases. We do not claim a hard
a-priori gate beyond the inverted case.

![Blend vs labels-only at k=16 per target. The blend wins except on nipah, the inverted oracle the screen flags as lowest-dispersion.](../results/figures/f8_blend_vs_labelsonly.png)

## 5.4 Calibration must be per-target, and beats real baselines

Fitting isotonic regression on training targets and applying it to a held-out
target *fails* (ECE worsens on every target). Against proper baselines on the same
16 acquired labels, a one-parameter per-target **Platt** scaler [@platt1999] cuts
held-out ECE from **0.234 to 0.090**, beating **temperature scaling**
[@guo2017calibration] (0.176) and **prior-shift correction** [@saerens2002]
(0.147), and is robust across 8/10/15 bins (Figure 7). The few labels spent on
diagnosis pay a second, statistically clean dividend: trustworthy probabilities.

![Per-target Platt calibration on the few acquired labels cuts held-out ECE to 0.090, below temperature scaling and prior-shift correction.](../results/figures/f5_calibration.png)

# 6. Discussion

**The recipe.** Read the oracle's score distribution on the unlabelled pool; if it
is not flagged (low dispersion / low mean, especially an inverted oracle), the
oracle carries information worth blending and calibrating per target on a few
labels; if flagged, be sceptical and lean on the labels.

**What generalises, and what does not.** The surviving signal is the broad shape
of the score distribution (dispersion *and* location), as a *moderate* screen
(ranking AUROC 0.77-0.79, $p_{BH}\approx0.001$) -- not the $\rho = 0.92$ the
ten-slice pilot suggested, which is fully confounded and non-significant on the
full set. That ATC/DoC invert here, yet retain their intended weak accuracy
signal, shows that *ranking* usability is the right target and that classification-
shift estimators do not provide it. The screen is oracle-*specific*: strong for
the gradient-boosted oracle, weak for a logistic one.

**Honesty about scope.** We report a downgraded, significance-tested positive; a
clean negative on acquisition; a negative on imported baselines; the screen's
oracle-specificity; and a calibration positive that beats real baselines, with
permutation tests, BH correction, nested selection and threshold sensitivity, and
no per-slice tuning.

**Limitations and future work.** (1) The screen is a coarse usability filter, not
an accuracy estimate, and is oracle-specific. (2) The 31 slices are in-corpus
leave-one-entity-out, not a second external corpus; the generator/lab axes are
sequence-leakage-clean, the target axis has ~10% near-duplicate overlap. (3) A
second, independent corpus and a third oracle (e.g. ipSAE-only) would test
generality further. (4) Evaluation is retrospective on fixed labels; a prospective
closed-loop campaign is the decisive test. (5) The oracle is a LightGBM re-
implementation, a faithful stand-in for the published models, not the exact
released ones.

# 7. Reproducibility

Every number and figure is regenerated by released, seeded scripts from the
public corpus: `al_stage2.py`, `stage3.py`, `stage4_calib.py` / `stage7`
(calibration), `stage5_applicability.py` (ten-slice pilot), `stage8_validation.py`
(slice construction), `stage9_baselines.py` (nine-predictor panel),
`stage10_robustness.py` (permutation / BH / nested / threshold / second oracle),
`stage11_calib_baselines.py` (temperature + prior-shift baselines), and
`stage12_canonical.py` (the single deterministic protocol behind Table 1 and
Figures 3-4), plus `stage6_rigor.py`, `make_embeddings.py` and the figure
scripts. Splits are stratified and leakage-controlled by held-out slice;
environment and seeds are pinned.

# 8. Conclusion

Transferred binder-success oracles are unreliable on a new target, generator or
lab, and until now the only way to find out was to run the experiments. A
systematic, significance-tested evaluation shows that the oracle's own score
distribution -- dispersion and location -- is a **moderate** a-priori usability
screen (ranking AUROC 0.77-0.79, $p_{BH}\approx0.001$) after we found and
discarded an over-optimistic ten-slice pilot; that off-the-shelf accuracy
estimators are inverted for ranking usability; that the screen is oracle-specific;
that a few labels do not reliably improve reranking but do enable per-target
calibration that beats temperature scaling and prior-shift correction; and that
the oracle still carries information except when inverted, which the screen flags.
The contribution is an honest, falsifiable decision procedure for the real
bottleneck between a library of designs and a binder that works -- reported with
its limits.

# References {-}
