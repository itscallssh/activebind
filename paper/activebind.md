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

De novo protein binder design proposes far more candidates than can be tested,
so the real bottleneck is deciding what to test [@overath2025meta]. Supervised
*oracles* that predict experimental binding success from cheap computational
features are accurate in distribution but collapse toward chance on an unseen
target, with a parallel failure under design-method (generator) shift
[@kartic2026ratan]. We ask whether a practitioner can tell, *before* spending any
label, when a transferred oracle is safe to use, and we answer it as a careful,
fully significance-tested evaluation rather than the promotion of one statistic.
On a public corpus of 2,630 experimentally labelled design-target pairs (24
targets, 17.9% binders) we build 25 aligned held-out leave-one-entity-out
evaluation slices (targets, generators and originating labs) and score nine
label-free predictors of realized transfer AUROC under one deterministic protocol,
with a reproducible surrogate oracle. Four findings. **(1)** The oracle's own
score-distribution shape -- its inter-quartile range and mean -- is a *moderate*
usability screen (ranking AUROC 0.83; Spearman $\rho = 0.59$-$0.68$; clustered
bootstrap that resamples whole axes keeps IQR and mean positive). The signal is
concentrated on the leakage-clean generator and lab axes and is weak on the
target axis; a mechanism analysis shows dispersion is largely a *proxy* for slice
homogeneity and score location (partial $\rho \approx 0.02$ once both are controlled),
so the mean score is the cleaner primitive. **(2)** Two established unsupervised
accuracy estimators, ATC [@garg2022atc] and DoC [@guillory2021doc], and ensemble
disagreement are *inverted* for ranking usability (ranking AUROC 0.30-0.33), and
near-null on raw accuracy -- so *ranking* usability is the quantity to screen, and
off-the-shelf estimators do not provide it. **(3)** The screen is oracle-
*dependent*: it holds on the gradient-boosted surrogate (0.83), on a **second
ESM-2-650M prototype oracle retrained leave-one-entity-out on GPU** (ranking AUROC
0.85, $n = 25$), and on an untrained single-metric ipSAE oracle (0.95), but fails on a
logistic oracle (0.54), so thresholds must be re-fit per oracle. **(4)** With paired tests against
*random*, no acquisition policy beats random on both shift axes, while the same
few labels drive a per-target Platt calibrator that cuts held-out ECE from 0.234
to 0.126 and Brier from 0.225 to 0.173. The contribution is an honest, falsifiable
account of what label-free signals can and cannot do for transferred binder
oracles. Code, splits and seeds are released.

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

- **A significance-tested evaluation of label-free usability signals (core).** On
  25 held-out leave-one-entity-out slices we compare nine label-free predictors
  under one deterministic protocol, with permutation tests (global and within-axis),
  multiple-comparison correction, a clustered bootstrap that respects cross-axis
  dependence, nested predictor selection, and threshold-sensitivity analysis. The
  oracle's score-distribution shape (IQR and mean) is a moderate screen (ranking
  AUROC 0.83), concentrated on the leakage-clean axes (Section 5.1).
- **A mechanism.** The dispersion signal is largely a proxy for slice homogeneity
  and score location, not an independent magic quantity (Section 5.1).
- **A negative on off-the-shelf accuracy estimators**, which are inverted for
  ranking usability and near-null on accuracy (Section 5.1).
- **Honest scope: the screen is oracle-dependent** -- strong on a gradient-boosted
  surrogate and an untrained ipSAE oracle, weak on a logistic one (Section 5.1).
- **The honest limits of few-shot recovery** against a random baseline, and
  **per-target calibration** that cuts ECE and Brier (Sections 5.2, 5.4).

Throughout we prefer a defensible negative to an inflated positive, test our own
pilot result to destruction, and state sample sizes plainly.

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
the-line [@jiang2022disagreement; @baek2022agreement]. We import these as
baselines; Section 5.1 shows they do not rank binder-oracle usability.

**Calibration and label shift.** Platt scaling [@platt1999], temperature scaling
[@guo2017calibration], and prior-probability adjustment [@saerens2002] are the
standard toolkit; we use all three (Section 5.4).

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

![The transfer gap. Zero-shot AUROC of the surrogate oracle on each held-out slice (blue: target; green: generator). Values straddle chance, so reliability is slice-specific and, until screened, unknown in advance.](../results/figures/f1_transfer_gap.png)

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
**negative domain-classifier AUC**. Each is oriented so higher means more usable;
all nine are reported (Table 1). We relate each to realized AUROC by Spearman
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

**Pilot (ten slices), reported and discarded.** On the four target and six
generator slices the score *entropy* tracked realized AUROC tightly ($\rho =
0.92$; Figure 2). We treated this as a hypothesis and tested it on more slices.

![Pilot (ten slices). Score entropy versus realized AUROC. The tight fit did not survive independent expansion and is reported as motivation, not evidence.](../results/figures/f7_applicability.png)

**Systematic test (25 slices, all nine predictors).** On every leave-one-entity-
out slice the pilot entropy fit **weakens** from $\rho = 0.92$ to a moderate $\rho
= 0.49$ (ranking AUROC 0.79) and is no longer the lead. What leads (Table 1,
Figure 3) is the oracle's score-distribution **IQR** ($\rho = 0.68$, ranking
AUROC 0.83) and **mean** ($\rho = 0.60$, 0.81), with std close behind ($\rho =
0.59$, 0.80); negative max-confidence and entropy follow ($\rho \approx 0.48$,
0.79). The off-the-shelf accuracy estimators and ensemble disagreement are
**inverted** for ranking (ATC 0.18, DoC 0.19, neg disagreement 0.24), and the
domain-classifier AUC is null (0.53). A nested leave-one-slice-out that re-selects
the predictor in every fold reaches **80%**; the screen is robust to the usability
threshold (ranking AUROC 0.80-0.88 across cutoffs 0.55/0.60/0.65).

![All nine label-free predictors on 25 held-out slices, by usability ranking AUROC. Score IQR, mean and std screen usability; ATC, DoC and ensemble disagreement are inverted.](../results/figures/f10_predictor_comparison.png)

Table 1. All nine label-free predictors vs realized AUROC, 25 held-out slices (leakage-clean positional alignment; one deterministic protocol). $\rho$ with bootstrap 95% CI, permutation $p$ (10,000 shuffles) and Benjamini-Hochberg $q$; rank AUROC for usability (AUROC $\ge 0.6$).

| Predictor | Spearman $\rho$ | 95% CI | $p_{\mathrm{perm}}$ | $q_{\mathrm{BH}}$ | Rank AUROC |
|---|---|---|---|---|---|
| Score IQR (dispersion) | $+0.680$ | $[+0.35,+0.89]$ | 0.0001 | 0.001 | 0.833 |
| Mean score (location) | $+0.604$ | $[+0.24,+0.84]$ | 0.0014 | 0.006 | 0.808 |
| Score std (dispersion) | $+0.594$ | $[+0.22,+0.85]$ | 0.0023 | 0.007 | 0.795 |
| Score entropy (pilot) | $+0.487$ | $[+0.14,+0.73]$ | 0.0139 | 0.020 | 0.788 |
| Neg mean max-confidence | $+0.484$ | $[+0.14,+0.72]$ | 0.0153 | 0.020 | 0.788 |
| Neg domain-classifier AUC | $-0.108$ | $[-0.49,+0.30]$ | 0.626 | 0.626 | 0.529 |
| Neg ensemble disagreement | $-0.456$ | $[-0.71,-0.11]$ | 0.0225 | 0.025 | 0.244 |
| DoC [@guillory2021doc] | $-0.525$ | $[-0.72,-0.21]$ | 0.0075 | 0.014 | 0.192 |
| ATC [@garg2022atc] | $-0.552$ | $[-0.75,-0.27]$ | 0.0054 | 0.012 | 0.179 |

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

**Dependence across axes (the slices are not independent).** Reporting the signal
*per axis* is sobering and important (Figure 4). Score IQR is positive on all
three axes (target $+0.32$, generator $+0.89$, lab $+0.85$) and mean score
likewise (target $+0.18$, generator $+0.89$, lab $+0.69$), but **std is confounded
on the target axis** ($-0.16$). A two-level hierarchical cluster bootstrap
(resample whole axes, then slices within each axis; 8,000 resamples) keeps IQR
positive (95% CI $[+0.20, +0.93]$) and mean positive ($[+0.06, +0.91]$), while
**std crosses zero** ($[-0.14, +0.92]$), confirming that IQR and mean -- not std --
are the robust signals. With only three axes this cluster-level interval is wide
and under-powered by construction; we report it as a bound, not a tight estimate. The screen is
therefore carried by the **leakage-clean generator and lab axes** and is weak
exactly where sequence leakage is non-zero (the target axis). We report IQR and
mean, not std, as the robust signals.

![Per-axis Spearman of the three surviving signals. The screen is strong on the leakage-clean generator and lab axes and weak on the target axis, where std is confounded.](../results/figures/f11_per_axis.png)

**Mechanism: dispersion is largely a proxy.** Why does a spread-out score
distribution mean a usable oracle? It is *not* an independent signal. Score std
correlates with realized AUROC ($\rho = 0.59$) but also, negatively, with the
slice's ESM-2 feature-space diversity ($\rho = -0.51$), and diversity itself
predicts lower AUROC ($\rho = -0.43$): the oracle commits to spread-out, confident
scores on *homogeneous, in-distribution-like* slices, which are also the ones it
gets right. Controlling for diversity **and** mean score, the partial correlation
of dispersion with AUROC falls to $\rho \approx 0.02$. Dispersion is thus mostly a
correlate of how in-distribution a slice looks, which is why the **mean score**
(location) is the cleaner, more interpretable primitive and why we do not over-
claim a special role for dispersion.

**Ranking, not accuracy (Figure 5).** The surviving signals predict realized
*AUROC* ($\rho = 0.59$-$0.68$) far better than realized *accuracy* ($\rho =
0.10$-$0.25$), while ATC/DoC are inverted on AUROC and near-null on accuracy
($\rho = -0.03$, $+0.04$). The quantity a practitioner needs for triage is
*ranking* usability, exactly where off-the-shelf estimators fail.

![Ranking vs accuracy. Score-distribution signals predict ranking usability; ATC/DoC are inverted on ranking and near-null on accuracy.](../results/figures/f12_rank_vs_acc.png)

**Oracle-dependence (honest scope).** Repeating the protocol on other oracles, the
screen holds on an untrained single-metric **ipSAE** oracle (complete, 0% missing
across all 2,630 rows; dispersion ranking AUROC **0.95**, $\rho = 0.62$) but
**fails on a logistic oracle** (std ranking
AUROC 0.54; only its mean survives, 0.71). The screen works for oracles whose
scores behave like calibrated confidences (gradient-boosted, interface-metric) and
not for a linear one; thresholds must be re-fit per oracle, and no oracle-agnostic
law is claimed.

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
carried the conclusion. A retrospective greedy campaign (reveal the top-20%
oracle-ranked designs) enriches hits $1.65\times$ over random on usable slices
versus $0.95\times$ on flagged slices.

## Few-shot reranking does not beat random (honest negative)

Comparing each policy *directly against random* at $k{=}16$, paired by (entity,
seed) with bootstrap CIs and BH correction (Table 2): on the target axis
*representative* beats random ($+0.052$, $p_{BH} < 0.001$) but on the generator
axis it *hurts* ($-0.042$, $p_{BH} = 0.003$); *balanced* is $+0.031$ (target,
$p_{BH} = 0.07$) and $+0.003$ (generator, n.s.). **No policy beats random on both
axes**, and the one policy never significantly worse than random on either axis is
`balanced`, which we keep as the low-regret default (Figure 6). We claim no
acquisition winner; the honest statement is that reranking from a handful of
labels does not reliably help.

Table 2. Paired change in AUROC vs the **random** baseline at $k=16$ (mean [95% CI]); `*` = CI excludes 0.

| Policy | Target axis | Generator axis |
|---|---|---|
| Uncertainty | $-0.009$ $[-0.037,+0.019]$ | $-0.018$ $[-0.041,+0.005]$ |
| Diversity | $+0.019$ $[-0.004,+0.043]$ | $-0.033$ $[-0.067,-0.002]$ `*` |
| Representative | $+0.052$ $[+0.026,+0.076]$ `*` | $-0.042$ $[-0.069,-0.017]$ `*` |
| Balanced | $+0.031$ $[+0.004,+0.058]$ `*` | $+0.003$ $[-0.015,+0.023]$ |
| Hybrid | $+0.000$ $[-0.023,+0.026]$ | -- |

![Acquisition at k=16 on both shift axes (mean +/- SD; dotted lines = zero-shot base). Balanced is never significantly worse than random on either axis.](../results/figures/f3_robustness.png)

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

## Calibration must be per-target, and beats real baselines

Cross-target isotonic regression *fails* (ECE worsens on every target). Against
proper baselines on the same 16 acquired labels, a standard **two-parameter Platt**
map $p_{\mathrm{cal}} = \sigma(a\,\mathrm{logit}(p) + b)$, fit by maximum likelihood
on the held-out target's labels, cuts held-out **ECE from 0.234 to 0.126** (95% CI
$[0.112, 0.141]$) and **Brier from 0.225 to 0.173**, beating temperature scaling
(ECE 0.176) and prior-shift (0.147); temperature wins on log loss (0.611 vs Platt
0.686) (Figure 8). Per-target evaluation sizes are $n = 515$ (nipah), 413 (egfr),
49 (il7r), 38 (pd-l1) on 16 calibration labels each, so the small-target estimates
carry real uncertainty, which the CIs reflect. The few labels spent on diagnosis
pay a second, statistically clean dividend: better-calibrated probabilities.

![Per-target Platt vs temperature and prior-shift on three calibration metrics. Platt wins ECE and Brier; temperature wins log loss.](../results/figures/f5_calibration.png)

# Discussion

**A practical decision rule, nested-validated.** The screen is moderate, so we give
the practitioner a concrete, conservative procedure rather than a precise accuracy
estimate, and we validate it the only honest way -- **nested**, choosing the
threshold on all-but-one slice and applying it to the held-out slice, so no
threshold is tuned on the slice it scores. Under this leave-one-slice-out protocol
(25 slices, base rate 52% usable), flagging *usable* by score **IQR** reaches
**precision 1.00 at recall 0.62** (overall accuracy 0.80), and by **mean score**
**precision 0.90 at recall 0.69** (accuracy 0.80). In words: when the IQR rule says
*usable* it is essentially never wrong, at the cost of passing on roughly a third
of the genuinely usable slices -- the right trade-off for triage, where a false
*usable* wastes a wet-lab campaign. For the safety-critical case -- avoiding an
*actively harmful* (AUROC $< 0.5$, inverted) oracle -- the bottom quartile of IQR
flags the harmful slices. The recommended rule is therefore two-tier: treat a
bottom-quartile-IQR slice as *do-not-trust* (lean on labels only), a high-IQR or
high-mean-score slice as *trust-and-blend*, and the middle as *collect a few labels
and let the blend's trust weight decide*. Because the screen is oracle-dependent,
the thresholds are re-fit per oracle, not transferred.

**The recipe.** Read the oracle's score distribution on the unlabelled pool; if it
is flagged (low IQR / low mean, especially an inverted oracle), be sceptical and
lean on labels; otherwise the oracle carries information worth blending and
calibrating per target on a few labels.

**What generalises, and what does not.** The surviving signal is the broad shape
of the score distribution (IQR and mean) as a *moderate* screen (ranking AUROC
0.83), concentrated on the leakage-clean generator and lab axes, weak on the target
axis -- and, mechanistically, largely a proxy for slice homogeneity and location
rather than an independent quantity. That ATC/DoC invert here, and are null on
accuracy, shows ranking usability is the right target and that classification-shift
estimators do not provide it. The screen is oracle-dependent: it transfers to an
untrained ipSAE oracle but not to a logistic one.

**Honesty about scope.** We report a downgraded, significance-tested positive; a
clean negative on acquisition against random; a negative on imported baselines; a
mechanism that deflates the dispersion story to a proxy; oracle-dependence across
three oracles; and a calibration positive on three metrics (ECE, Brier, log loss) -- with
permutation tests, BH correction, a clustered bootstrap, nested selection and
threshold sensitivity, and no per-slice tuning. The oracle is a **surrogate**, so
claims are limited to it and to the two other oracles we test.

**External replication (an honest null).** We tested the screen out of corpus on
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
dependent; that a few labels do not beat random for reranking but do enable per-
target calibration that improves ECE and Brier; and that the oracle still carries
information except when inverted, which the screen flags. The contribution is an
honest, falsifiable decision procedure for the real bottleneck between a library of
designs and a binder that works -- reported with its limits.

# References {-}
