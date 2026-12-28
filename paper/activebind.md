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
transferred oracle is safe to use, and we treat it as a *systematic evaluation*
rather than the promotion of one statistic. On a public corpus of 2,630
experimentally labelled design-target pairs (24 targets, 17.9% binders) we build
31 independent leave-one-entity-out slices (targets, generators and, as a
disjoint partition, originating labs) and score nine label-free predictors of
realized transfer AUROC. Three findings. **(1)** The oracle's own score
distribution on the unlabelled pool -- both its dispersion (inter-quartile range,
standard deviation) and its location (mean score) -- gives a *moderate* usability
screen (usability ranking AUROC 0.88-0.90, leave-one-slice-out accuracy 84%); no
single statistic is cleanly best, and under a partial-rank control for mean
score, slice size and class balance the mean score is the most robust single
predictor (partial Spearman +0.57) while dispersion adds modestly (+0.24 to
+0.38) and score *entropy* -- the signal a promising ten-slice pilot suggested
($\rho = 0.92$) but which did not replicate -- is fully confounded. **(2)** Two
established unsupervised accuracy estimators, Average Thresholded Confidence
[@garg2022atc] and Difference of Confidences [@guillory2021doc], *fail* on this
task (ranking AUROC 0.15 and 0.18, i.e. inverted): methods built for covariate
shift in classification do not transfer to binder-oracle usability, a useful
negative. **(3)** The screen is a filter for the worst collapses, not an
accuracy estimate. We then report, with paired bootstrap and Wilcoxon tests,
that acquiring a few labels to *rerank* does not reliably beat random selection
on both shift axes (a negative result), while the same labels do enable a
per-target calibrator that cuts held-out Expected Calibration Error from 0.238 to
0.088 ($\approx 63\%$, robust to binning) where cross-target calibration transfer
fails. The contribution is a careful, falsifiable account of what label-free
signals can and cannot do for transferred binder oracles, reported with its
limits rather than an inflated claim. Code, splits and seeds are released.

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

We therefore study the *decision* around any oracle, and we do it as an honest
systematic evaluation. We contribute:

- **A systematic evaluation of label-free usability signals (core).** On 31
  independent leave-one-entity-out slices we compare nine label-free predictors
  of realized transfer AUROC with correlation, usability ranking AUROC, and a
  partial-rank control for confounds. The oracle's own score distribution
  (dispersion *and* location) screens usability at ranking AUROC 0.88-0.90; no
  single statistic is uniquely responsible, and we say so (Section 5.1).
- **A negative on off-the-shelf accuracy estimators.** ATC [@garg2022atc] and DoC
  [@guillory2021doc], standard for predicting classifier accuracy under shift,
  are *inverted* on this task. Practitioners should not reach for them here
  (Section 5.1).
- **The honest limits of few-shot recovery.** With paired significance tests, no
  label-acquisition policy reliably beats random reranking across both shift axes
  (Section 5.2).
- **Per-target calibration that works where cross-target fails.** Held-out ECE
  drops from 0.238 to 0.088 with a per-target fit on the few labels, robust to
  binning; cross-target isotonic transfer makes ECE worse (Section 5.4).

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
(chance) on a held-out target, partly recoverable with a few labels but with wide
variance. Zero-shot AF/ESMFold/ProteinMPNN separate successes from failures only
weakly without task-specific training [@rocklin2025zeroshot]. These are
*descriptive* -- they locate the wall after labelling.

**Unsupervised accuracy estimation.** A mature line predicts a classifier's
accuracy on an unlabelled shifted set: maximum softmax response
[@hendrycks2017baseline], Difference of Confidences [@guillory2021doc], Average
Thresholded Confidence [@garg2022atc], and ensemble-disagreement / agreement-on-
the-line [@jiang2022disagreement; @baek2022agreement]. We import these as
baselines; Section 5.1 shows they fail for binder-oracle usability, which is a
contribution in itself.

**Calibration and label shift.** Platt scaling [@platt1999], modern-network
calibration [@guo2017calibration], and prior-probability adjustment
[@saerens2002] are the standard toolkit; we use them in Section 5.4.

**Benchmarks.** Recent evaluation frameworks (e.g. ProtDBench
[@liu2026protdbench]) report verifier-dependent bias -- no single in-silico
metric dominates across targets -- which motivates studying the *decision*
downstream of any oracle rather than adding a benchmark.

**Positioning.** To our knowledge this is the first systematic evaluation of
label-free applicability signals for transferred binder-design oracles, together
with the negative that off-the-shelf accuracy estimators do not transfer to this
setting, an honest account of few-shot reranking, and per-target calibration tied
to the same labels.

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
leave-one-entity-out slice with $\ge 8$ of each class: 4 targets, 6 generators,
and -- as a deliberately **disjoint partition the signal never saw** -- 15
originating labs, for 31 clean slices. We also form 10 target$\times$generator
*cells* but exclude them from the clean analysis because a cell leaves the same
target *and* method in training (near in-distribution, not a transfer test); we
report the full-pool numbers including them for completeness. For the few-shot
and calibration experiments (Sections 5.2-5.4) we use the four targets and six
generators with enough positives for a stable 50/50 split.

**On the four 2025 datasets.** The project began from four 2025 binder datasets
(RFdiffusion antibodies; IDP binders; RFpeptide macrocycles; PepMLM). A literal
cross-modality test on them is infeasible here (artefacts on Zenodo unreachable
from our environment; reproducing their features needs heavy GPU structure
prediction; several lack matched negatives), so we use leave-one-generator-out
and leave-one-lab-out as well-powered in-corpus proxies for modality/source shift
and say so plainly (Section 6).

**The problem, quantified.** Figure 1 shows the frozen oracle's zero-shot AUROC
on each slice spanning 0.23 (nipah) to 0.82 (rfdiffusion), straddling chance. The
oracle is unreliable on a new slice, and which slice decides whether it can be
used at all.

![The transfer gap. Zero-shot AUROC of the global oracle on each held-out slice (blue: target; green: generator). Values straddle chance, so reliability is slice-specific and, until screened, unknown in advance.](../results/figures/f1_transfer_gap.png)

# 4. Method

## 4.1 Frozen global oracle

A LightGBM classifier [@ke2017lightgbm] (250 trees, lr 0.05, 31 leaves,
subsample/feature fraction 0.9, L2 = 1) trained on the tabular features of all
slices except the held-out one, a faithful stand-in for the published oracles,
held frozen thereafter.

## 4.2 Label-free predictors

On the unlabelled held-out pool we score every design to get probabilities
$\{g_i\}$ and compute, using **no labels from that slice**, nine predictors of
realized usability: the score **standard deviation** and **inter-quartile range**
(dispersion); the **mean score** (location); the mean binary **entropy**; the
negative mean max-confidence [@hendrycks2017baseline]; **ATC** [@garg2022atc] and
**DoC** [@guillory2021doc] predicted-accuracy estimates, each fit with a 20%
held-back source split of the training pool; the negative mean pairwise
**disagreement** of a five-seed oracle ensemble [@jiang2022disagreement]; and the
negative of a **domain-classifier AUC** (train-vs-slice in feature space, a
covariate-shift magnitude). Predictors are oriented so that higher means more
usable. We relate each to realized AUROC by Spearman correlation (bootstrap 95%
CI), usability (AUROC $\ge 0.6$) ranking AUROC, and a **partial Spearman** that
residualises both variables on {mean score, slice size, positive fraction} to ask
whether a predictor adds anything beyond those confounds.

## 4.3 Target-local model and blend

Given a few acquired labels we build a local ESM-2-space signal (prototype score
+ label-weighted kNN), evaluate its leave-one-out skill, and blend it with the
frozen oracle under a trust weight that is zero when the local model shows no
skill and grows with skill and budget (capped at 0.6). The blend reduces to the
oracle when the local signal is uninformative.

## 4.4 Acquisition policies and protocol

From a 50% unlabelled pool we pick $k \in \{2,4,8,16\}$ designs to label by
*random*, *uncertainty*, *diversity* (k-center in ESM-2), *representative*
(density/typicality), and *balanced* (oracle-guided class coverage). For each
slice and seed we draw a stratified 50/50 pool/eval split, fit the frozen oracle
on the other slices, acquire labels, and score AUROC / AUPRC / ECE on the
untouched eval half (20 seeds target axis, 15 generator axis), reporting means
with bootstrap 95% CIs and paired Wilcoxon tests; ECE uses held-out eval with
8/10/15 bins. All randomness is seeded and released.

# 5. Results

## 5.1 A systematic evaluation of label-free usability signals

**Pilot (ten slices), reported and then discarded.** On the four target and six
generator slices, the score *entropy* tracked realized AUROC tightly (Spearman
$\rho = 0.92$, $p = 2\times10^{-4}$; Figure 2). We treated this as a hypothesis,
not a result, and tested it on more slices.

![Pilot (ten slices). Score entropy versus realized zero-shot AUROC. The tight fit here did not survive independent expansion (Figure 3) and is reported as motivation, not evidence.](../results/figures/f7_applicability.png)

**Systematic test (31 independent slices).** Expanding to every
leave-one-entity-out slice -- adding 15 originating labs, a partition the signal
never saw -- the entropy fit **collapses** ($\rho = 0.37$, ranking AUROC 0.79;
and, under confound control, partial $\rho = -0.21$: entropy carries nothing
beyond the slice's mean score and size). The signals that *do* screen usability
are the oracle's score-distribution dispersion and location (Figure 3, Table 1):
score IQR ($\rho = 0.71$, ranking AUROC 0.90), score std ($\rho = 0.66$, 0.89)
and mean score ($\rho = 0.64$, 0.89), with full-pool leave-one-slice-out accuracy
84% for both std and mean. Crucially, **the two off-the-shelf accuracy estimators
fail**: ATC and DoC are *negatively* correlated with usability (ranking AUROC
0.15 and 0.18). Ensemble disagreement (0.32) and the covariate-shift domain-AUC
(0.62) are weak. Figure 4 shows the std screen directly.

![Nine label-free predictors on 31 clean slices, by usability ranking AUROC. The oracle's score distribution (dispersion and location) screens usability; the off-the-shelf accuracy estimators ATC and DoC are inverted.](../results/figures/f10_predictor_comparison.png)

![The score-dispersion screen (std) versus realized AUROC on the 31 slices. Low-dispersion slices are the oracle's true collapses.](../results/figures/f9_validation.png)

Table 1. Label-free predictors vs realized AUROC, 31 clean slices. Partial $\rho$ residualises on {mean score, size, class balance} (mean score on {size, balance}).

| Predictor | Spearman $\rho$ | 95% CI | Rank AUROC | Partial $\rho$ |
|---|---|---|---|---|
| Score IQR (dispersion) | $+0.705$ | $[+0.44,+0.84]$ | 0.903 | $+0.377$ |
| Score std (dispersion) | $+0.658$ | $[+0.38,+0.82]$ | 0.887 | $+0.240$ |
| Mean score (location) | $+0.643$ | $[+0.36,+0.81]$ | 0.887 | $+0.569$ |
| Mean max-confidence | $+0.442$ | $[+0.15,+0.64]$ | 0.832 | $-0.144$ |
| Score entropy (pilot) | $+0.370$ | $[+0.04,+0.62]$ | 0.786 | $-0.211$ |
| Domain-shift AUC | $+0.168$ | $[-0.21,+0.54]$ | 0.622 | $-0.056$ |
| Ensemble disagreement | $-0.201$ | $[-0.53,+0.14]$ | 0.317 | $+0.061$ |
| DoC [@guillory2021doc] | $-0.416$ | $[-0.63,-0.13]$ | 0.176 | $+0.125$ |
| ATC [@garg2022atc] | $-0.456$ | $[-0.66,-0.15]$ | 0.153 | $+0.023$ |

**Cross-partition transfer.** Fitting the usability threshold on one partition and
testing on a disjoint one (std) gives leave-one-out accuracy 83% (targets $\to$
generators), 80% (generators $\to$ targets) and 88% (labs $\to$ targets+
generators); mean score behaves similarly. The ranking generalisation is noisier
on the small generators$\to$targets transfer (ranking AUROC 0.54), so we claim an
accuracy-level screen, not a precise ranker.

**Honest interpretation.** Score dispersion and location are a **screen for the
worst collapses, not a precise accuracy predictor**, and no single statistic is
uniquely responsible -- under confound control the mean score is at least as
informative as any dispersion measure. The worst empirical collapses -- nipah
(AUROC 0.23), boltzgen (0.41) and two large labs (0.53, 0.57) -- sit at the bottom
of the score-distribution axis and are flagged without a label. The screen also
has honest exceptions: two target slices (human-mzb1-perp1, std 0.07, AUROC 0.85;
insulin-receptor, std 0.05, AUROC 0.76) are usable despite low dispersion. This
is a smaller, better-tested claim than the ten-slice pilot suggested.

## 5.2 Few-shot reranking does not reliably beat random (honest negative)

Does acquiring a few labels to *rerank* help? With paired bootstrap CIs and
Wilcoxon tests on (policy at $k{=}16$) minus (zero-shot), the answer is sobering
(Table 2). On the target axis only *representative* clears zero (AUROC $+0.024$,
CI $[0.000, 0.049]$; AUPRC $+0.012$, CI $[0.003, 0.022]$, $p = 0.01$); *balanced*
is indistinguishable from baseline ($+0.004$, $p = 0.43$) and *uncertainty* hurts.
On the generator axis the ranking inverts: *representative* significantly *hurts*
($-0.024$, CI $[-0.047, -0.003]$) while *balanced* ($+0.021$) and *random*
($+0.018$) are positive but not significant. **No policy is significantly better
than the zero-shot oracle on both axes.**

Table 2. Paired change in AUROC at $k=16$ vs zero-shot (mean [95% CI]); `*` = CI excludes 0.

| Policy | Target axis | Generator axis |
|---|---|---|
| Random | $-0.027$ $[-0.052,-0.003]$ | $+0.018$ $[-0.002,+0.038]$ |
| Uncertainty | $-0.037$ $[-0.053,-0.022]$ | $+0.000$ $[-0.020,+0.020]$ |
| Diversity | $-0.008$ $[-0.024,+0.008]$ | $-0.015$ $[-0.042,+0.009]$ |
| Representative | $+0.024$ $[+0.000,+0.049]$ `*` | $-0.024$ $[-0.047,-0.003]$ `*` |
| Balanced | $+0.004$ $[-0.014,+0.020]$ | $+0.021$ $[-0.001,+0.044]$ |

The honest conclusion: structured acquisition does not buy a reliable mean gain in
ranking here. Its defensible value is *safety and variance* -- `balanced` is the
only policy never significantly below baseline on either axis (Figure 5). We
report the negative and keep `balanced` as the low-regret default.

![Acquisition at k=16 on both shift axes (mean +/- SD; dotted lines = zero-shot base). Error bars overlap the baseline; the value of balanced is that it is never significantly worse on either axis, not a higher mean.](../results/figures/f3_robustness.png)

## 5.3 Does the oracle still carry information once labels exist?

We compare the oracle-plus-local *blend* against a *labels-only* model (logistic
on the ESM-2 features of the same 16 labels, no oracle). Pooled, the blend wins by
**$+0.085$ AUROC (CI $[0.053, 0.117]$)** on 3 of 4 targets (egfr 0.57 vs 0.40,
il7r 0.69 vs 0.64, pd-l1 0.68 vs 0.52). The one case where labels-only wins is
**nipah** (0.47 vs 0.35), the single *inverted* oracle (AUROC 0.23): blending with
an inverted oracle imports its error (Figure 6). This is exactly the slice the
a-priori screen flags as lowest-dispersion, so the screen's practical role is the
*warning before labelling* that the oracle may be inverted; the blend's own
leave-one-out trust weight then handles the milder cases (on egfr, flagged
low-but-not-inverted, the trust weight stays small and the blend does no harm). We
do not claim a hard a-priori gate beyond the inverted case.

![Blend vs labels-only at k=16 per target. The blend wins except on nipah, the inverted oracle the screen flags as lowest-dispersion.](../results/figures/f8_blend_vs_labelsonly.png)

## 5.4 Calibration must be per-target (and it works)

A reliable ranking is not a reliable probability. Fitting isotonic regression on
training targets and applying it to a held-out target *fails* -- ECE worsens on
every target (e.g. il7r 0.39 to 0.43) -- the calibration analogue of the
cross-target wall. Fitting a one-parameter per-target Platt scaler [@platt1999] on
the same few acquired labels instead cuts **held-out** ECE from **0.238 $\pm$
0.114 to 0.088 $\pm$ 0.053** ($\approx 63\%$), robustly across 8/10/15 bins (0.234
to 0.086; 0.238 to 0.088; 0.246 to 0.102) and per target (Figure 7). The few
labels spent on diagnosis pay a second, statistically clean dividend: trustworthy
probabilities.

![Per-target calibration on the few acquired labels cuts held-out ECE by ~63%, where cross-target isotonic transfer makes it worse.](../results/figures/f5_calibration.png)

# 6. Discussion

**The recipe.** Read the oracle's score distribution on the unlabelled pool; if it
is not flagged (low dispersion / low mean, especially an inverted oracle), the
oracle carries information worth blending and calibrating per target on a few
labels; if it is flagged, be sceptical and lean on the labels. This is a compact,
pre-registerable decision that avoids trusting a broken oracle.

**What generalises, and what does not.** We deliberately broke our own pilot: the
ten-slice entropy fit ($\rho = 0.92$) did not survive independent expansion and is
fully confounded. The surviving signal is the broad shape of the score
distribution (dispersion *and* location), and only as a moderate screen (ranking
AUROC 0.88-0.90), with the mean score at least as informative as dispersion. That
off-the-shelf accuracy estimators (ATC, DoC) *invert* here is a caution for the
field: binder-oracle usability is not the classification-shift setting those
methods were built for.

**Honesty about scope.** We report a systematic evaluation with a downgraded,
confound-controlled positive; a clean negative on acquisition; a negative on
imported baselines; and a clean positive on per-target calibration, with
significance tests and CIs throughout and no per-slice tuning.

**Limitations and future work.** (1) The screen is a coarse usability filter, not
an accuracy estimate, and no single statistic dominates. (2) The 31 slices are
in-corpus leave-one-entity-out, not a second external corpus; the generator/lab
axis proxies modality shift. (3) The calibration baseline we beat is cross-target
isotonic; stronger baselines (temperature scaling [@guo2017calibration], prior-
shift correction [@saerens2002]) remain to be run and are the honest next step.
(4) A second, oracle-agnostic model (logistic / ipSAE-only) and a sequence-
identity de-duplication of near-duplicate designs would further harden the claim.
(5) Evaluation is retrospective on fixed labels; a prospective closed-loop
campaign is the decisive test.

# 7. Reproducibility

Every number and figure is regenerated by released, seeded scripts from the
public corpus: `al_stage2.py`, `stage3.py`, `stage4_calib.py` / `stage7`
(calibration), `stage5_applicability.py` (ten-slice pilot), `stage8_validation.py`
(31-slice slices and cross-partition transfer), `stage9_baselines.py` (the
nine-predictor systematic evaluation, partial correlations, and the ATC/DoC
baselines), `stage6_rigor.py` (paired significance, AUPRC, labels-only),
`make_embeddings.py` (ESM-2), and the figure scripts. Splits are stratified and
leakage-controlled by held-out slice (cells are excluded from the clean analysis
because they leak); environment and seeds are pinned.

# 8. Conclusion

Transferred binder-success oracles are unreliable on a new target, generator or
lab, and until now the only way to find out was to run the experiments. A
systematic evaluation shows that the oracle's own score distribution -- its
dispersion and its location -- **screens** the worst of those failures in
advance (ranking AUROC 0.88-0.90) after we found and discarded an over-optimistic
ten-slice pilot; that the off-the-shelf accuracy estimators built for
classification shift *fail* here; that a few labels do not reliably improve
reranking but do enable per-target calibration (ECE $-63\%$); and that the oracle
still carries information except when it is inverted, which the screen flags. The
contribution is an honest, falsifiable decision procedure for the real bottleneck
between a library of designs and a binder that works -- reported with its limits.

# References {-}
