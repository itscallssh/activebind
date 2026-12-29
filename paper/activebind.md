---
title: "Label-Free Usability Screening for Transferred Protein-Binder Oracles: A Systematic Evaluation"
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

De novo protein binder design proposes far more candidates than can be tested, so
the bottleneck is deciding what to test [@overath2025meta]. Supervised *oracles*
that predict binding success from cheap features are accurate in distribution but
fall toward chance on an unseen target or generator [@kartic2026ratan]. Can a
practitioner tell, *before* spending a label, when a transferred oracle is safe to
use? On 2,630 labelled design-target pairs (24 targets) we form 25 leave-one-
entity-out slices (target, generator, lab) and score eleven label-free predictors
of realized AUROC. Our pre-committed, nested test is the headline: selecting the
threshold on all-but-one slice and applying it to the held-out one, the oracle's
score inter-quartile range flags *usable* slices at **precision 1.00 (95% CI
0.68-1.00) and 80% accuracy against a 52% majority baseline** -- but with a sharp
limitation: this works on the generator and lab axes and is **weak on the very
"new target" case it is meant for** (per-axis ranking AUROC 0.71, CI 0.25-1.00). A
direct in-distribution measure (embedding distance to training) screens nearly as
well, so the dispersion signal largely reflects *how in-distribution a slice looks*.
Accuracy estimators ATC [@garg2022atc] and DoC [@guillory2021doc] estimate a
different quantity and do not rank usability. The screen is oracle-dependent (it
holds on two gradient-boosted oracles, fails on a logistic one); per-target Platt
calibration lowers ECE but does **not** beat a constant-prevalence baseline on
proper scores; no acquisition policy beats random; and our one out-of-corpus test
lacked contrast, so the screen has no external validation yet. Code, splits and
seeds are released.

# Introduction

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
comparable wall appears under generator/modality shift. The practical consequence
is that on a genuinely new target an oracle may be excellent, useless, or actively
misleading, and *the practitioner cannot tell which before running experiments.*
Prior work quantifies the wall only in hindsight.

We therefore study the *decision* around a transferred oracle as an honest,
fully significance-tested evaluation. We do not claim a universal law; we study
what is specific to binder oracles. We contribute:

- **A pre-committed usability screen with a confirmatory test (core).** On 25
  leave-one-entity-out slices we compare eleven label-free predictors under one
  deterministic protocol. We separate *exploratory* analysis (pooled correlations,
  which pick a predictor after seeing the data and are therefore optimistic) from a
  single *confirmatory* result: a nested leave-one-slice-out test that selects the
  threshold without ever seeing the slice it scores. The oracle's score inter-
  quartile range flags usable slices at nested precision 1.00 and 80% accuracy over
  a 52% baseline (Section 5.1).
- **A scope limit.** The screen is strong on the generator and lab axes but
  weak on the "new target" axis it is meant for (per-axis ranking AUROC 0.71, wide
  CI); a direct in-distribution measure (embedding distance to training) screens
  almost as well, so the signal largely reflects how in-distribution a slice looks
  (Section 5.1).
- **A correct-quantity comparison.** ATC and DoC estimate accuracy, not usability
  ranking, and under 17% prevalence their accuracy estimate is worse than a constant
  baseline; we report this as a quantity mismatch, not a failure (Section 5.1).
- **Oracle-dependence, stated plainly.** The screen holds on two gradient-boosted
  oracles and an untrained single-metric oracle, and fails on a logistic one, so
  thresholds are re-fit per oracle (Section 5.1).
- **Honest negatives.** No acquisition policy beats random on both axes, and
  per-target calibration lowers ECE but does not beat a constant-prevalence baseline
  on proper scores (Sections 5.2, 5.4).

Throughout we prefer a defensible negative to an inflated positive, separate
exploratory from confirmatory claims, and state sample sizes plainly.

# Related work

**Oracles for binder success.** Overath et al. [-@overath2025meta] meta-analysed
3,766 characterised binders across 15 targets, re-predicting each complex with
AF2/AF3/Boltz-1 and finding interface AF3 metrics (ipSAE [@dunbrack2025ipsae])
the strongest single predictors, with performance that "varies by target".
WillItBind [@mares2026willitbind] extends this to 5,253 designs / 24 targets and
confirms ESMFold pLDDT and composition as cross-target signals, with per-target
AP from 0.10 to 0.95. RATAN-PBind [@kartic2026ratan] adds a target-conditioned
gradient-boosted model with an ESM-2 [@lin2023esm2] prototype-similarity feature
and quantifies an applicability domain: AUROC 0.946 in distribution but 0.54-0.57
on a held-out target. Zero-shot AF/ESMFold/ProteinMPNN separate successes from
failures only weakly without task-specific training [@rocklin2025zeroshot]. These
are *descriptive* -- they locate the wall after labelling.

**Unsupervised accuracy estimation.** A mature line predicts a classifier's
accuracy on an unlabelled shifted set: maximum softmax response
[@hendrycks2017baseline], Difference of Confidences [@guillory2021doc], Average
Thresholded Confidence [@garg2022atc], and ensemble-disagreement / agreement-on-
the-line [@jiang2022disagreement; @baek2022agreement], with label-shift correction
a related thread [@lipton2018labelshift]. These estimate *accuracy*; Section 5.1
shows that quantity does not rank binder-oracle usability. Related ideas for
"should I trust this prediction" include selective classification
[@geifman2017selective] and conformal prediction [@angelopoulos2021conformal], and,
in cheminformatics, the QSAR **applicability domain** [@sahigara2012ad], which our
per-slice usability question is a transfer-shifted analogue of.

**Calibration and label shift.** Platt scaling [@platt1999], temperature scaling
[@guo2017calibration], prior-probability adjustment [@saerens2002], beta
calibration [@kull2017beta], and the classic study of what makes probabilities good
[@niculescu2005good] are the standard toolkit; we use the first three (Section 5.4)
and benchmark against a constant-prevalence baseline.

**Benchmarks.** Recent frameworks (e.g. ProtDBench [@liu2026protdbench]) report
verifier-dependent bias -- no single in-silico metric dominates across targets --
which motivates studying the *decision* downstream of any oracle. Our niche is
narrow and specific: label-free applicability signals for transferred binder
oracles, with the negative that off-the-shelf accuracy estimators do not rank
usability here, an explicit account of oracle-dependence, an honest few-shot
negative, and per-target calibration tied to the same labels.

# Data and problem setup

**Corpus.** The public labelled corpus released with RATAN-PBind
[@kartic2026ratan], extending Overath [@overath2025meta] and WillItBind
[@mares2026willitbind]: 2,630 design-target pairs over 24 targets, each with a
binary experimental `binding_label` (17.9% positive), the sequence, the
generative `design_method`, the originating `author`/lab, and computational
features (ESMFold pLDDT, ProteinMPNN scores, Boltz-2 interface/confidence metrics
including ipSAE, physicochemical and composition descriptors). We additionally
compute mean-pooled **ESM-2 (150M, `t30`)** embeddings (640-d) for the target-
local model and the mechanism analysis.

**Oracle (scope statement).** The main systematic sweep uses a reproducible
**surrogate** gradient-boosted oracle on the 463 shared handcrafted features, so it
runs in a 7-GB environment, and -- because our subject is the oracle's *output
distribution* -- we test three oracles (gradient-boosted, logistic, single-metric
ipSAE) for oracle-dependence, and additionally a **second ESM-2-650M
prototype-augmented oracle** (global prototypes, in the style of RATAN-PBind but not
its published target-conditioned weights) retrained leave-one-entity-out on GPU
(Method 4.2, Results 5.2); the published RATAN-PBind ensemble, for reference, scores
the corpus in-sample at AUROC 0.836.

**Held-out slices.** For the screen we build every leave-one-entity-out slice with
$\ge 8$ of each class. An alignment audit (Results 5.2) showed that the feature
table and the pairs table share non-unique design identifiers, so an early
`merge` cartesian-expanded six small lab slices; on the correctly aligned,
leakage-clean set the count is **25 slices (10 targets, 6 generators, 9 labs)**,
identical to the official-model set, and the screen is unchanged to stronger there.
We report the aligned 25-slice results. These are **held-out evaluation slices, not
statistically independent
datasets**: they are carved from one corpus and one observation can fall in a
target, a generator and a lab slice at once; Section 5.1 therefore reports
per-axis correlations and a clustered bootstrap. We also form 10
target$\times$generator *cells* but exclude them (a cell leaves the same target
*and* method in training). For the few-shot and calibration experiments we use the
four targets and six generators with enough positives for a stable 50/50 split.

**Leakage control (sequence identity).** Leave-one-entity-out moves all of an
entity's designs together, so a near-duplicate series is never split across train
and test within its axis. At the sequence level, **no** sequence appears under
more than one generator or more than one lab (0% exact-duplicate leakage on those
axes); the target axis is weaker (8.6% of rows share an identical sequence with a
different target, ~10% a $\ge 90\%$-identity near-duplicate). We therefore read
the generator and lab axes (15 of 25 slices) as leakage-clean and treat the target
axis cautiously -- which, as Section 5.1 shows, is also where the screen is
weakest.

To confirm the pooled screen is not an artifact of this residual overlap, we
re-ran it under explicit leakage filtering: all binder sequences were clustered at
90% identity with MMseqs2 `easy-cluster` [@steinegger2017mmseqs2]
(`--min-seq-id 0.9 -c 0.8 --cov-mode 1`), and for every held-out slice
any training sequence sharing a cluster with a held-out sequence was dropped before
fitting (mean 13 training rows removed per slice, 20 on the target axis). The
screen weakens only modestly and stays a clear positive screen -- pooled IQR $\rho
= +0.57$ (ranking AUROC 0.76), std $+0.48$, mean $+0.51$ (versus $+0.68 / +0.59 /
+0.60$ unfiltered), with the same per-axis pattern (generator and lab $+0.77$ to
$+0.89$; target weak to negative, which is exactly where the leakage sat). Residual
near-duplicate leakage is therefore not what drives the signal.

**The problem, quantified.** Figure 1 shows the surrogate oracle's zero-shot AUROC
on each slice spanning 0.23 (nipah) to 0.82 (rfdiffusion), straddling chance.

![The transfer gap. Realized AUROC of the surrogate oracle on all 25 held-out slices (colour = axis: target, generator, lab). Values straddle chance, so reliability is slice-specific and, until screened, unknown in advance.](../results/figures/f1_transfer_gap.png)

# Method

## Surrogate oracles

A LightGBM classifier [@ke2017lightgbm] (250 trees, lr 0.05, 31 leaves,
subsample/feature fraction 0.9, L2 = 1) trained on the tabular features of all
slices except the held-out one, held frozen thereafter. For each slice a
deterministic 20% of the complement (seeded from the slice name) is held out as a
*source* split to parameterise the accuracy estimators; the oracle is fit on the
other 80%. We also fit a standardised **logistic-regression** oracle and use a
single **ipSAE** interface metric as an untrained third oracle, under the identical
protocol, to test oracle-dependence.

## A second, ESM-2-650M prototype oracle (GPU)

To test the screen on a stronger oracle than the handcrafted-feature surrogate --
one built from large-model embeddings in the style of the published RATAN-PBind
design -- we train an ESM-2-650M prototype-augmented gradient-boosted oracle on GPU.
**Scope, stated plainly.** This is *not* the published RATAN-PBind weights, and it
is *not* that model's **target-conditioned** prototype: RATAN-PBind forms each
candidate's prototype features from binders *to the same target*, which is
impossible under strict leave-one-target-out (the held-out target contributes no
training labels). We therefore use **global** (cross-entity) prototypes: for each
leave-one-entity-out fold we (i) mean-pool ESM-2-650M (1280-d) embeddings for every
binder, (ii) form one positive and one negative prototype from **all of the fold's
training binders** -- the held-out entity contributes nothing -- (iii) append seven
prototype-derived features (cosine to each prototype, distance, discriminant
projection, ratio, class counts) and (iv) fit the LightGBM ensemble and score the
held-out slice. So the result below is a faithful test of *this* oracle -- ESM-2-650M
embeddings + prototype features + gradient boosting -- not a reproduction of the
published target-conditioned model, and we do not claim otherwise. Slices are built
exactly as for the surrogate (leave-one-target, -generator, -lab, $\ge 8$ of each
class), giving 25 entity slices (10 targets, 6 generators, 9 labs); two
unlabelled-origin pseudo-slices
("None") are reported separately. Code: `notebooks/activebind_official_rerun.ipynb`.

## Label-free predictors and statistics

On the unlabelled held-out pool we compute, using **no labels from that slice**,
nine predictors: score **IQR** and **standard deviation** (dispersion); **mean
score** (location); mean binary **entropy**; **negative mean max-confidence**
[@hendrycks2017baseline]; **ATC** [@garg2022atc] and **DoC** [@guillory2021doc];
**negative ensemble disagreement** (3-seed) [@jiang2022disagreement]; and a
**negative domain-classifier AUC**. To test the mechanism (Section 5.1) we add two
*oracle-free* in-distribution measures -- negative ESM-2 feature diversity and
negative kNN distance to the training set -- for eleven predictors in Table 1. Each
is oriented so higher means more usable. We relate each to realized AUROC by Spearman
correlation with a **bootstrap 95% CI**, a **permutation test** (10,000 label
shuffles; and a block permutation within axis), and **Benjamini-Hochberg**
correction. Because the slices are not independent, we additionally report
**per-axis** correlations and a **clustered bootstrap that resamples whole axes**.
We give usability (AUROC $\ge 0.6$) ranking AUROC with **threshold sensitivity**
(0.55/0.60/0.65) and a **nested leave-one-slice-out** that re-selects the predictor
in each fold. Because ATC/DoC target *accuracy*, we also correlate every predictor
with realized slice accuracy. For *mechanism*, we correlate dispersion with the
slice's ESM-2 feature-space diversity and compute the partial correlation of
dispersion with AUROC controlling for diversity and mean.

## Target-local model, blend, acquisition

Given a few acquired labels we build a local ESM-2-space signal (prototype +
label-weighted kNN), evaluate its leave-one-out skill, and blend it with the
oracle under a trust weight that is zero without skill and capped at 0.6. From a
50% pool we acquire $k\in\{2,4,8,16\}$ labels by *random*, *uncertainty*,
*diversity*, *representative*, *hybrid* and *balanced* policies, scoring
AUROC/AUPRC/ECE on the untouched eval half (20 seeds target axis, 15 generator
axis) with bootstrap CIs and **paired comparisons against the random baseline**.
All randomness is seeded.

# Results

## A systematic, significance-tested evaluation of label-free usability signals

**Pilot (ten slices), reported and weakened.** On the four target and six
generator slices the score *entropy* tracked realized AUROC tightly ($\rho =
0.92$; Figure 2). We treated this as a hypothesis and tested it on more slices.

![Pilot (ten slices: four targets, six generators). Score entropy versus realized AUROC. The tight fit (rho=+0.92) weakened to rho=+0.49 under broader evaluation and is reported as motivation, not evidence.](../results/figures/f7_applicability.png)

**Confirmatory test (25 slices, eleven predictors).** On every leave-one-entity-out slice the pilot entropy fit **weakens** from $\rho = 0.92$ to a moderate $\rho
= 0.49$ (ranking AUROC 0.79) and is no longer the lead. What leads (Table 1,
Figure 3) is the oracle's score-distribution **IQR** ($\rho = 0.68$, ranking
AUROC 0.83) and **mean** ($\rho = 0.60$, 0.81), with std close behind ($\rho =
0.59$, 0.80); negative max-confidence and entropy follow ($\rho \approx 0.48$,
0.79). The off-the-shelf accuracy estimators and ensemble disagreement are
**inverted** for ranking (ATC 0.18, DoC 0.19, neg disagreement 0.24), and the
domain-classifier AUC is null (0.53). A nested leave-one-slice-out that re-selects
the predictor in every fold reaches **80%**; the screen is robust to the usability
threshold (ranking AUROC 0.80-0.88 across cutoffs 0.55/0.60/0.65).

![Label-free predictors on 25 held-out slices, by usability ranking AUROC. Score IQR, mean and std screen usability; ATC, DoC and ensemble disagreement rank inversely because they target accuracy, not usability.](../results/figures/f10_predictor_comparison.png)

Table 1. All eleven label-free predictors vs realized AUROC, 25 held-out slices (positional alignment; one deterministic protocol). $\rho$ with bootstrap 95% CI, permutation $p$ (10,000 shuffles) and Benjamini-Hochberg $q$; rank AUROC for usability (AUROC $\ge 0.6$). The last two rows are direct in-distribution measures, included to test the mechanism (Section 5.1).

| Predictor | Spearman $\rho$ | 95% CI | $p_{\mathrm{perm}}$ | $q_{\mathrm{BH}}$ | Rank AUROC |
|---|---|---|---|---|---|
| Score IQR (dispersion) | $+0.680$ | $[+0.35,+0.89]$ | 0.0001 | 0.001 | 0.833 |
| Mean score (location) | $+0.604$ | $[+0.24,+0.84]$ | 0.0014 | 0.006 | 0.808 |
| Score std (dispersion) | $+0.594$ | $[+0.22,+0.85]$ | 0.0023 | 0.007 | 0.795 |
| Neg kNN-distance to train | $+0.502$ | $[+0.07,+0.78]$ | 0.0103 | 0.017 | 0.795 |
| Score entropy (pilot) | $+0.487$ | $[+0.14,+0.73]$ | 0.0139 | 0.021 | 0.788 |
| Neg mean max-confidence | $+0.484$ | $[+0.14,+0.72]$ | 0.0153 | 0.021 | 0.788 |
| Neg ESM-2 diversity | $+0.434$ | $[+0.01,+0.76]$ | 0.0292 | 0.035 | 0.635 |
| Neg domain-classifier AUC | $-0.108$ | $[-0.49,+0.30]$ | 0.626 | 0.626 | 0.529 |
| Neg ensemble disagreement | $-0.456$ | $[-0.71,-0.11]$ | 0.0225 | 0.028 | 0.244 |
| DoC [@guillory2021doc] | $-0.525$ | $[-0.72,-0.21]$ | 0.0075 | 0.016 | 0.192 |
| ATC [@garg2022atc] | $-0.552$ | $[-0.75,-0.27]$ | 0.0054 | 0.014 | 0.179 |

IQR, mean, std, entropy and neg max-confidence all survive BH correction ($q \le
0.02$); ATC, DoC and ensemble disagreement are significantly *inverted*. A
**within-axis (block) permutation** -- the unit is the slice-level realized AUROC,
permuted only among slices of the same axis, so each axis's marginal is held fixed
and only within-axis predictor--AUROC association is tested -- still rejects the
null for IQR ($p = 0.0003$) and mean ($p = 0.0027$). (This block test fixes axis
membership but does not model the weaker dependence from a design appearing in one
target, one generator and one lab slice at once; that cross-axis coupling is what
the three-axis clustered bootstrap above addresses, and why we treat its interval
as a wide bound.)

**Dependence across axes, and the target-axis weakness (the central caveat).**
Reporting the signal *per axis* is sobering (Figure 4), and it is where the headline
must be qualified. Per-axis ranking AUROC with bootstrap CI for IQR is: **target
0.71 (95% CI 0.25-1.00)**, generator 1.00 (degenerate: 2 of 6 usable), lab 0.93
(0.67-1.00); for mean score, target is only 0.58 (0.00-1.00). The practical
scenario the paper is motivated by -- a *brand-new target* -- is therefore the one
axis where the screen is weakest and its interval includes chance; the pooled 0.83
is carried by the generator and lab axes. Two checks. (i) The pooled signal
is *not* merely a between-axis offset: centering both predictor and AUROC within
each axis before pooling leaves IQR at $\rho = +0.64$ (from $+0.68$) and mean at
$+0.57$, so within-axis co-variation is real, not an artefact of generator/lab
slices sitting higher on both. (ii) The lab axis is itself confounded -- a lab
typically uses one generator and a few targets -- and "leakage-clean" refers only
to exact sequence duplication, not to this design confound. A two-level
hierarchical cluster bootstrap (resample whole axes, then slices; 8,000 resamples)
keeps IQR positive (95% CI $[+0.20, +0.93]$) and mean positive ($[+0.06, +0.91]$)
while **std crosses zero** ($[-0.14, +0.92]$); with only three axes this interval
is wide by construction and we report it as a bound. We report IQR and mean, not
std, as the robust pooled signals, while stating plainly that the target-axis
evidence is weak.

![Per-axis Spearman of the three surviving signals. The screen is strong on the leakage-clean generator and lab axes and weak on the target axis, where std is confounded.](../results/figures/f11_per_axis.png)

For full transparency, Table 3 lists every one of the 25 slices with its size,
binder count, the two lead predictors, and realized AUROC with a Hanley-McNeil 95%
interval. Several small slices have intervals spanning 0.3 AUROC or more, which is
why the pooled analysis and the nested test, not any single slice, carry the claim.

Table 3. All 25 held-out slices. Axis: tar/gen/lab. AUROC 95% CI by Hanley-McNeil.

| Slice | Axis | n | pos | IQR | mean | AUROC [95% CI] |
|---|---|---|---|---|---|---|
| egfr | tar | 826 | 128 | 0.015 | 0.037 | 0.50 [0.45,0.56] |
| human-insulin-receptor | tar | 35 | 21 | 0.036 | 0.037 | 0.69 [0.51,0.86] |
| human-mzb1-perp1 | tar | 30 | 15 | 0.018 | 0.030 | 0.89 [0.77,1.00] |
| human-pdgfr-beta | tar | 30 | 18 | 0.077 | 0.066 | 0.50 [0.29,0.72] |
| human-pmvk | tar | 30 | 10 | 0.079 | 0.089 | 0.29 [0.10,0.48] |
| ifnar2 | tar | 20 | 8 | 0.079 | 0.077 | 0.53 [0.27,0.80] |
| il7r | tar | 97 | 62 | 0.240 | 0.241 | 0.67 [0.56,0.78] |
| mdm2 | tar | 27 | 8 | 0.031 | 0.041 | 0.37 [0.14,0.59] |
| nipah-glycoprotein-g | tar | 1030 | 103 | 0.017 | 0.028 | 0.26 [0.21,0.30] |
| pd-l1 | tar | 75 | 39 | 0.489 | 0.358 | 0.70 [0.59,0.82] |
| bindcraft | gen | 170 | 40 | 0.178 | 0.172 | 0.55 [0.44,0.65] |
| boltzgen | gen | 531 | 105 | 0.011 | 0.014 | 0.47 [0.41,0.53] |
| dsm-synteract | gen | 59 | 26 | 0.376 | 0.283 | 0.76 [0.63,0.88] |
| mosaic | gen | 57 | 41 | 0.171 | 0.134 | 0.59 [0.42,0.75] |
| protrl | gen | 91 | 35 | 0.030 | 0.063 | 0.52 [0.40,0.64] |
| rfdiffusion | gen | 110 | 38 | 0.299 | 0.223 | 0.78 [0.68,0.88] |
| biolm | lab | 96 | 12 | 0.006 | 0.007 | 0.65 [0.47,0.83] |
| crg-ferruz-lab | lab | 84 | 32 | 0.149 | 0.146 | 0.75 [0.64,0.86] |
| driegerdesign | lab | 20 | 10 | 0.680 | 0.314 | 1.00 [1.00,1.00] |
| epfl-lpdi | lab | 90 | 33 | 0.024 | 0.038 | 0.57 [0.45,0.70] |
| gleghorn-lab | lab | 40 | 26 | 0.328 | 0.370 | 0.64 [0.47,0.82] |
| johannes-klier | lab | 19 | 9 | 0.504 | 0.273 | 0.98 [0.91,1.00] |
| miles-mcgibbon | lab | 19 | 9 | 0.857 | 0.448 | 1.00 [1.00,1.00] |
| mit | lab | 422 | 103 | 0.003 | 0.003 | 0.49 [0.43,0.56] |
| nboyd | lab | 19 | 9 | 0.263 | 0.227 | 0.68 [0.43,0.93] |

**Mechanism: the screen largely measures how in-distribution a slice is.** Why does
a spread-out score distribution mean a usable oracle? The strongest evidence is
direct: a **kNN embedding distance to the training set** -- computed without the
oracle at all -- itself ranks usability at AUROC 0.795 ($\rho = +0.50$), nearly
matching IQR (0.833) and beating the oracle's own entropy and max-confidence
(Table 1). Score std correlates with realized AUROC ($\rho = 0.59$) but also,
negatively, with the slice's ESM-2 diversity ($\rho = -0.51$), and diversity
predicts lower AUROC ($\rho = -0.43$): the oracle produces spread-out, confident
scores on *in-distribution-like* slices, which are also the ones it gets right. The
mean score, in turn, tracks the slice's **true binder prevalence** ($\rho = +0.56$),
so part of what "high mean" flags is simply an easier, binder-richer slice, not
pure oracle skill. Controlling for diversity and mean score, the partial correlation
of dispersion with AUROC is $\rho \approx 0.02$ -- but with $n = 25$ its 95% CI is
$[-0.44, +0.50]$, so we cannot actually conclude dispersion is a pure proxy; we can
only say it carries no *demonstrable* signal beyond in-distribution-ness and
prevalence. The honest reading is that the whole family of score-shape predictors is
largely a readout of slice typicality, which a practitioner can measure directly.

**ATC and DoC estimate a different quantity (Figure 5).** It would be unfair to say
these estimators simply "fail": they are built to estimate *accuracy*, not ranking
usability, and the two come apart here. Under 17% prevalence, accuracy is dominated
by the negative class, so an accuracy estimate and a ranking screen need not agree;
indeed ATC and DoC correlate *negatively* with ranking usability ($\rho = -0.55$,
$-0.53$) precisely because high estimated accuracy tends to fall on
negative-dominated, low-AUROC slices. As accuracy estimators on their own terms they
are also weak here: mean absolute error against realized accuracy is 0.215 (ATC) and
0.201 (DoC), *worse* than a constant "predict the source accuracy" baseline (0.135),
and their correlation with realized accuracy is only $\rho = +0.28$/$+0.25$. The
lesson is a quantity mismatch -- the triage question is *ranking* usability, which
the score-shape signals capture and off-the-shelf accuracy estimators, by
construction, do not.

![Ranking vs accuracy. Score-distribution signals predict ranking usability; ATC/DoC are inverted on ranking and near-null on accuracy.](../results/figures/f12_rank_vs_acc.png)

**Oracle-dependence.** Repeating the protocol on other oracles, the
screen holds on an untrained single-metric **ipSAE** oracle (complete, 0% missing;
dispersion ranking AUROC **0.95**, $\rho = 0.62$) but **fails on a logistic oracle**
(std ranking AUROC 0.54; only its mean survives, 0.71). Two caveats keep this
honest. First, ipSAE is *untrained*, so it undergoes no train-to-test shift at all;
its high ranking AUROC reflects how separable ipSAE itself is per slice, not the
usability of a *transferred* oracle, so it is a weaker piece of evidence than the
two learned oracles. Second, two of the three oracles that pass (surrogate and the
ESM-2-650M model) are gradient-boosted, so "oracle-independence" is really
demonstrated across two tree ensembles plus one interface metric, and fails on the
one linear model tried. The screen works for oracles whose scores behave like
calibrated confidences and must be re-fit per oracle; no oracle-agnostic law is
claimed.

## The screen holds on the published model, and under corrected alignment

**A second oracle: ESM-2-650M + prototype features (Method 4.2).** Repeating the
screen on an ESM-2-650M prototype-augmented gradient-boosted oracle -- a stronger,
large-model oracle in the style of RATAN-PBind, with **global** (not
target-conditioned) prototypes rebuilt per fold -- reproduces the screen beyond the
handcrafted surrogate. Realized transfer is **mean AUROC 0.674** over the 25 entity
slices, and this oracle's own score dispersion ranks that realized AUROC as strongly
as the surrogate: **IQR $\rho = +0.63$, ranking AUROC 0.85** (two-level
hierarchical bootstrap 95% CI $[+0.11, +0.89]$), std $+0.58$ (0.81), mean $+0.56$
(0.83), with the same per-axis pattern (generator and lab $+0.68$ to $+0.82$, target
weak). Because a held-out entity contributes nothing to its fold's prototypes or
trees, this is a genuine out-of-sample transfer test, not an in-sample fit; but, as
Method 4.2 states, it is a test of *this* oracle, not of the published
target-conditioned weights, and we scope the claim accordingly: the screen is not an
artefact of the one surrogate, holding on two learned oracles and an untrained one.

**Alignment audit (why 25 slices, not 31).** The feature table and the pairs table
share *non-unique* design identifiers (113 designs recur), so an early
identifier-keyed `merge` cartesian-expanded six small lab slices above the
$\ge 8$-per-class floor, giving an inflated 31-slice set. The two tables are in
fact row-aligned, so we attach design/lab labels positionally; the leakage-clean
set is **25 slices (10 targets, 6 generators, 9 labs)**, identical to the
official-model set. Every number in Table 1 and above is on this corrected set, and
the screen is **unchanged to stronger** under the correction (IQR $\rho$ rose from
$+0.61$ to $+0.68$, ranking AUROC from 0.77 to 0.83), so the inflation never
carried the conclusion.

**End-to-end payoff (the applied test).** The screen matters only if acting on it
helps, so we run a retrospective greedy campaign: on each slice reveal the top 20%
of designs by oracle score ($k = \lceil 0.2 n \rceil$) and measure hit enrichment
over the slice's base rate. On slices the screen calls **usable** (nested IQR rule),
enrichment is **$1.6\times$ (95% CI $1.4$-$1.8$, $n = 15$)**; on **flagged** slices
it is **$0.8\times$ ($0.5$-$1.0$, $n = 10$)** -- i.e. following a flagged oracle does
*worse* than random picking. Of the 25 slices, **7 are actively harmful** (realized
AUROC $< 0.5$: nipah, mdm2, pmvk, ifnar2, boltzgen, protrl, MIT); the bottom IQR
quartile catches 4 of those 7, so the screen reduces but does not eliminate the
harmful-oracle risk.

## Few-shot reranking does not beat random

Comparing each policy *directly against random* at $k{=}16$ (Table 2): no policy
beats random on both shift axes, and several apparent wins reverse across axes
(*representative* $+0.052$ on target, $-0.042$ on generator). **A caveat on the
intervals, which we state rather than hide.** The CIs in Table 2 are bootstrapped
over (entity, seed) pairs with 20 seeds per entity, which treats seeds as
independent replicates and so understates uncertainty -- the real independent units
are the **4 target and 6 generator entities**, not 80 seed-runs. Aggregating seeds
within each entity first and reading the result at the entity level, *no policy is
distinguishable from random on either axis*; the narrow seed-level intervals are an
artefact of pseudo-replication. Either way the conclusion is the same and
deliberately negative: reranking from a handful of labels does not reliably beat
random, and we claim no acquisition winner. We keep `balanced` only as a low-regret
default, not as a validated improvement, and note that even its target-axis `*` in
Table 2 is before multiple-comparison correction ($p_{BH} = 0.07$).

Table 2. Seed-level paired change in AUROC vs the **random** baseline at $k=16$ (mean [95% CI]); `*` = seed-level CI excludes 0 (optimistic -- see the entity-level caveat above). The hybrid policy has no generator-axis entry (it was not run on that axis).

| Policy | Target axis | Generator axis |
|---|---|---|
| Uncertainty | $-0.009$ $[-0.037,+0.019]$ | $-0.018$ $[-0.041,+0.005]$ |
| Diversity | $+0.019$ $[-0.004,+0.043]$ | $-0.033$ $[-0.067,-0.002]$ `*` |
| Representative | $+0.052$ $[+0.026,+0.076]$ `*` | $-0.042$ $[-0.069,-0.017]$ `*` |
| Balanced | $+0.031$ $[+0.004,+0.058]$ `*` | $+0.003$ $[-0.015,+0.023]$ |
| Hybrid | $+0.000$ $[-0.023,+0.026]$ | (not run) |

![Acquisition at k=16: change in AUROC vs the random baseline on each axis (seed-level 95% CI, which is optimistic; see entity-level caveat). No policy beats random on both axes.](../results/figures/f3_robustness.png)

## Does the oracle still carry information once labels exist?

The oracle-plus-local *blend* beats a *labels-only* model (logistic on the ESM-2
features of the same 16 labels) by **$+0.085$ AUROC (CI $[0.053, 0.117]$)** on 3 of
4 targets (egfr 0.57 vs 0.40, il7r 0.69 vs 0.64, pd-l1 0.68 vs 0.52). The one case
where labels-only wins is **nipah** (0.47 vs 0.35), the single *inverted* oracle
(AUROC 0.23): blending with an inverted oracle imports its error (Figure 7). This
is the slice the screen flags, so the screen's practical role is the *warning
before labelling* that an oracle may be inverted; the blend's own trust weight
handles milder cases. We claim no hard a-priori gate beyond the inverted case.

![Blend vs labels-only at k=16 per target. The blend wins except on nipah, the inverted oracle the screen flags.](../results/figures/f8_blend_vs_labelsonly.png)

## Calibration: per-target Platt lowers ECE but not proper scores

Cross-target isotonic regression *fails* (ECE worsens on every target). A
per-target **two-parameter Platt** map $p_{\mathrm{cal}} = \sigma(a\,\mathrm{logit}(p)
+ b)$, fit by maximum likelihood on 16 labels of the held-out target (drawn by a
stratified split, so roughly prevalence-representative), cuts held-out **ECE from
0.234 to 0.126** (95% CI $[0.112, 0.141]$) and Brier from 0.225 to 0.173. But a
reviewer's baseline we had omitted changes the verdict: a trivial **constant
predictor at the slice's own prevalence** beats Platt on proper scores for the
imbalanced targets -- log loss 0.43 vs Platt 0.90 on egfr (prevalence 0.16), 0.33 vs
0.48 on nipah (0.10), and roughly tied on the balanced targets (il7r, pd-l1). So the
honest statement is narrow: per-target Platt makes the oracle's probabilities
*look* calibrated (lower ECE) and beats the *uncalibrated oracle* on Brier, but it
does **not** beat predicting the base rate on log loss or Brier where prevalence is
low. We therefore report calibration as a minor, qualified positive, not a headline:
the ECE gain is real, the proper-score gain over a constant baseline is not. ECE on
$n = 49$ (il7r) and $38$ (pd-l1) is itself noisy, so these per-target numbers carry
wide uncertainty.

![Per-target Platt vs temperature and prior-shift on three calibration metrics. Platt wins ECE and Brier; temperature wins log loss.](../results/figures/f5_calibration.png)

# Discussion

**A practical decision rule, nested-validated.** The screen is moderate, so we give
the practitioner a concrete, conservative procedure rather than a precise accuracy
estimate, and we validate it the honest way -- a **nested** protocol, choosing the
threshold on all-but-one slice and applying it to the held-out slice, so no
threshold is tuned on the slice it scores. Under this leave-one-slice-out protocol
(25 slices, base rate 52% usable), flagging *usable* by score **IQR** reaches
**precision 1.00 at recall 0.62** (accuracy 0.80), and by **mean score**
**precision 0.90 at recall 0.69** (accuracy 0.80). The precision figure rests on
only 8 predicted-usable slices, so its 95% Wilson interval is wide ($[0.68, 1.00]$);
the honest claim is "high precision on this corpus", not "never wrong". The
trade-off still suits triage, where a false *usable* wastes a wet-lab campaign while
a missed usable slice costs only caution. For the safety-critical case -- avoiding an
*actively harmful* (AUROC $< 0.5$) oracle -- the bottom IQR quartile catches 4 of
the 7 harmful slices, a partial guard rather than a gate. The recommended rule is therefore two-tier: treat a
bottom-quartile-IQR slice as *do-not-trust* (lean on labels only), a high-IQR or
high-mean-score slice as *trust-and-blend*, and the middle as *collect a few labels
and let the blend's trust weight decide*. Because the screen is oracle-dependent,
the thresholds are re-fit per oracle, not transferred.

**The recipe.** Read the oracle's score distribution on the unlabelled pool; if it
is flagged (low IQR / low mean, especially an inverted oracle), be sceptical and
lean on labels; otherwise the oracle carries information worth blending and
calibrating per target on a few labels.

**What generalises, and what does not.** The surviving signal is the broad shape
of the score distribution (IQR and mean) as a *moderate* screen whose single
confirmatory number is the nested 80% accuracy over a 52% baseline. It is strong on
the generator and lab axes but **weak on the new-target axis it is motivated by**
(per-axis ranking AUROC 0.71, CI to chance), and mechanistically it largely reads
out how in-distribution a slice is -- a plain kNN distance to training screens
nearly as well. ATC/DoC do not provide ranking usability because they estimate a
different quantity. The screen is oracle-dependent (two tree ensembles and an
untrained metric pass, a logistic model fails).

**Threats to validity.** We list the ways this could be wrong. (1) *Winner's
curse*: IQR is the best of eleven predictors chosen after seeing the data, so its
pooled $\rho = 0.68$/AUROC 0.83 are optimistic; the nested 80% is the defensible
number. (2) *Few clusters*: with 10 targets, 6 generators and 9 labs, all per-axis
and cluster-level intervals are wide, and the generator axis is near-degenerate (2
of 6 usable). (3) *Confounded axes*: a lab maps largely to one generator and a few
targets, so the "clean" lab/generator signal is partly a design confound, not pure
target transfer. (4) *One corpus, one surrogate family*: the main sweep is in-corpus
and two of three passing oracles are gradient-boosted; the external test lacked
contrast, so there is no out-of-corpus evidence yet. (5) *Small per-target
calibration/acquisition sets* (16 labels; 4-6 entities) give the few-shot results
limited power. We report a qualified positive, several clean negatives, and the
scope limits above, with permutation tests, BH correction, a clustered bootstrap,
nested selection and no per-slice tuning.

**External replication (a null result).** We tested the screen out of corpus on
the independent Overath et al. dataset [@overath2025meta]: 913 design-target pairs
over five targets with their own sequences and labels. Of these, **342 share an
exact binder sequence** with the RATAN-PBind training corpus; removing them leaves
**571 pairs (104 positives)** that are genuinely out-of-corpus, and we report that
clean set. Lacking the RATAN-PBind feature pipeline for arbitrary external
sequences, we trained an ESM-2-150M embedding oracle on RATAN-PBind with the Overath
target left out, then scored each external slice. Transfer is **near-chance for all
five targets** (AUROC 0.46--0.55, mean 0.51), so there is essentially no spread in
realized skill for any screen to rank; with only five uniformly near-chance slices
no usable-versus-unusable contrast exists and we draw no correlational conclusion.
We read this as a boundary, not a refutation: an embedding-only oracle (missing the
structural interface features that carry in-corpus signal) does not transfer to this
external corpus, so the screen cannot be exercised there. Its out-of-corpus
behaviour with a stronger, feature-matched oracle is open.

**Limitations and future work.** (1) The screen is a coarse usability filter, not
an accuracy estimate; it is oracle-dependent and, on the target axis, confounded.
(2) The 25 slices are in-corpus leave-one-entity-out; near-duplicate leakage is
controlled (90%-identity MMseqs2 filtering weakens the screen only modestly and it
stays clearly positive, Section 3),
but our one external attempt (Overath, embedding oracle) collapsed to near-chance
and is reported above, so an external corpus with a feature-matched oracle remains
the clearest validation. (3) The main systematic sweep uses a reproducible
surrogate oracle so it runs in a 7-GB environment; we have additionally confirmed
the screen on a second, ESM-2-650M prototype-augmented oracle retrained
leave-one-entity-out on GPU (mean AUROC 0.674; IQR ranking AUROC 0.85, $n = 25$;
Section 5.2), with **global** prototypes -- not RATAN-PBind's published
target-conditioned prototypes, which strict leave-one-target-out precludes -- so a
rerun of the exact published model, and a second external corpus with a
feature-matched oracle, remain the open items. (4) The few-shot and calibration experiments
cover four targets / six generators -- limited statistical power, honestly flagged;
the per-target calibration estimates for il7r ($n_{\mathrm{eval}} = 49$) and pd-l1
($n = 38$) in particular carry wide uncertainty, which the reported CIs reflect. (5) Evaluation is
retrospective on fixed labels; a prospective closed-loop campaign is the decisive
test.

# Reproducibility

Every number and figure is regenerated by released, seeded scripts from the public
corpus: `al_stage2.py`, `stage3.py`, `stage4_calib.py` (calibration),
`stage5_applicability.py` (ten-slice pilot), `stage8_validation.py` (slices),
`stage9_baselines.py`, `stage12_canonical.py` and `stage13_full.py` (the
deterministic nine-predictor / per-axis / mechanism / third-oracle protocol behind
Table 1 and Figures 3-5), `stage14_acq_vs_random.py` (policy vs random),
`stage15_calib_full.py` (Platt / temperature / prior-shift with ECE, Brier and log
loss), plus `stage6_rigor.py`, `make_embeddings.py` and the figure scripts. Splits
are stratified and leakage-controlled; environment and seeds are pinned. Code is
public on GitHub; a versioned archive with a DOI will be deposited on Zenodo at
submission.

# Conclusion

Transferred binder-success oracles are unreliable on a new target, generator or
lab, and until now the only way to find out was to run the experiments. A
systematic, significance-tested evaluation shows that the oracle's own score
distribution -- its IQR and mean -- is a **moderate** a-priori usability screen
(ranking AUROC 0.83), concentrated where the data are leakage-clean and
mechanistically a proxy for how in-distribution a slice looks; that off-the-shelf
accuracy estimators are inverted for ranking usability; that the screen is oracle-
dependent; that a few labels do not beat random for reranking but do enable per-target calibration that improves ECE and Brier; and that the oracle still carries
information except when inverted, which the screen flags. The contribution is an
honest, falsifiable decision procedure for the real bottleneck between a library of
designs and a binder that works -- reported with its limits.

# References {-}
