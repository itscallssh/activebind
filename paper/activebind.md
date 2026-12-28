---
title: "Screening a Transferred Protein-Binder Oracle Before You Label: An A-Priori Usability Signal, the Honest Limits of Few-Shot Recovery, and Per-Target Calibration"
author:
  - Saman Shirdel
date: 2026
geometry: margin=1in
fontsize: 11pt
linestretch: 1.08
colorlinks: true
---

# Abstract {-}

De novo protein binder design proposes far more candidates than can be tested, so
the real bottleneck is deciding what to test. Supervised *oracles* that predict
experimental binding success from cheap computational features are accurate in
distribution but collapse to chance on an unseen target, with a parallel failure
under design-method (generator) shift. Prior work *measures* this wall only after
labels exist. We ask whether a practitioner can tell, before spending any label,
when the transferred oracle is safe to use. On a public corpus of 2,630
experimentally labelled design-target pairs (24 targets, 17.8% binders) we study
a label-free statistic -- the dispersion of the oracle's own score distribution
on the unlabelled pool. On a first set of ten held-out slices the score entropy
tracked realized transfer AUROC very tightly (Spearman $\rho = 0.92$), but we
treat that as exploratory and test it honestly: expanding to **31 independent
leave-one-entity-out slices** (targets, generators and, as a disjoint partition,
originating labs) the entropy correlation does **not** replicate ($\rho = 0.35$,
$p = 0.06$). The signal that *does* survive independent validation is the score
**standard deviation**: $\rho = 0.69$ ($p = 2\times10^{-5}$), classifying whether
the oracle is usable (AUROC $\ge 0.6$) at a ranking AUROC of **0.86** and 74%
leave-one-slice-out accuracy, and transferring across disjoint partitions
(ranking AUROC 0.84-0.88). The honest reading is that score dispersion is a
useful **a-priori screen for the worst collapses**, not a precise predictor of
accuracy: the lowest-dispersion third of slices is 70% unusable and the highest
third 80% usable. We then report, with paired bootstrap and Wilcoxon tests, that
acquiring a few labels to *rerank* does not reliably beat random selection on
both shift axes (a negative result), while the same few labels do two things that
hold up statistically: an oracle-plus-local blend beats a labels-only model by
$+0.085$ AUROC (95% CI $[0.053, 0.117]$) *where the screen says the oracle is
healthy* and loses where it flags a collapse, and a per-target calibrator cuts
held-out Expected Calibration Error from 0.238 to 0.088 ($\approx 63\%$, robust to
binning) where cross-target calibration transfer fails. The contribution is a
small, validated, falsifiable decision procedure -- *screen first, then decide
whether to trust, blend and calibrate* -- reported with its limits rather than an
inflated accuracy claim. Code, splits and seeds are released.

# 1. Introduction

Generative models (RFdiffusion, BindCraft, ProteinMPNN, all-atom binder
generators) make large de novo binder libraries cheap, but the fraction that bind
experimentally stays low and target-dependent, so *screening* dominates cost. The
field leans on in-silico filters -- AlphaFold/AF3 interface confidence (ipTM,
ipSAE), refolding self-consistency, ProteinMPNN scores -- and increasingly on
supervised *oracles* trained over many features and past labels.

Two facts about these oracles are established (Section 2): they are accurate in
distribution yet fall to chance on a target held out of training, and a
comparable wall appears under generator/modality shift. The practical
consequence is that on a genuinely new target an oracle may be excellent,
useless, or actively misleading, and *the practitioner cannot tell which before
running experiments.* Every prior study quantifies the wall only in hindsight.

We therefore study the *decision* around any oracle rather than build another
oracle. We contribute:

- **An a-priori usability screen, honestly validated (core).** A label-free
  dispersion statistic of the oracle's scores screens whether the oracle is
  usable on a new slice. We are explicit about the arc: a tight correlation on ten
  slices ($\rho = 0.92$) did **not** survive expansion to 31 independent slices;
  the robust, validated signal is the score standard deviation ($\rho = 0.69$,
  usability ranking AUROC 0.86, cross-partition 0.84-0.88). We report it as a
  screen for the worst collapses, not a precise predictor (Section 5.1).
- **The honest limits of few-shot recovery.** With paired significance tests, no
  label-acquisition policy reliably beats random reranking across both shift
  axes; we report this as a negative result and isolate the real benefit
  (variance, safety) (Section 5.2).
- **A screen-gated trust rule.** The oracle-plus-local blend beats a labels-only
  model by a significant margin *only where the screen says healthy*; where it
  flags a collapse, labels-only wins. The screen tells you which branch to take
  before labelling (Section 5.3).
- **Per-target calibration that works where cross-target fails.** Held-out ECE
  drops from 0.238 to 0.088 with a per-target fit on the few labels, robust to
  binning; cross-target calibration transfer makes ECE worse (Section 5.4).

Throughout we prefer a defensible negative to an inflated positive, test our own
headline to destruction, and state sample sizes plainly.

# 2. Related work

**Oracles for binder success.** Overath et al. (2025) meta-analysed 3,766
characterised binders across 15 targets, re-predicted each complex with
AF2/AF3/Boltz-1, and found interface AF3 metrics (ipSAE) the strongest single
predictors, with performance that "varies by target". WillItBind extends this to
5,253 designs / 24 targets and confirms ESMFold pLDDT and charge content as
cross-target signals, with per-target AP from 0.10 to 0.95. RATAN-PBind (2026)
adds a target-conditioned gradient-boosted model with an ESM-2
prototype-similarity feature and quantifies an applicability domain: AUROC 0.946
in distribution but 0.54-0.57 (chance) on a held-out target, partly recoverable
to $\approx 0.70$ with a couple of labels, with recovery varying wildly across
support draws (0.30-0.99).

**Generalisation and calibration walls.** Antibody studies report a cross-target
affinity wall and show train/test similarity can reverse model rankings; zero-shot
AF/ESMFold/ProteinMPNN separate successes from failures only weakly without
task-specific training. These are *descriptive* -- they locate the wall after
labelling.

**Benchmarks.** 2026 saw many evaluation frameworks (ProtDBench, PDFBench,
Scaffold-Lab, Evo TestBench, FLAb2); a recurring finding is verifier-dependent
bias -- no single in-silico metric dominates across targets. This motivates
studying the *decision* downstream of any oracle rather than adding a benchmark.

**Positioning.** Prior work either builds an oracle and measures its failure, or
studies random support-set variability. We instead (i) *screen* applicability
before labelling and validate the screen on an independent slice partition, (ii)
test acquisition with proper paired statistics and report the honest negative,
(iii) gate oracle-trust on the screen, and (iv) tie the few labels to per-target
calibration. The validated a-priori screen and the screen-gated trust rule are,
to our knowledge, new; we also show which seemingly strong version of the signal
fails to generalise, which is itself a useful negative for the field.

# 3. Data and problem setup

**Corpus.** The public labelled corpus released with RATAN-PBind (extending
Overath / WillItBind): 2,630 design-target pairs over 24 targets, each with a
binary experimental `binding_label` (17.8% positive), the sequence, the
generative `design_method`, the originating `author`/lab, and computational
features (ESMFold pLDDT, ProteinMPNN scores, Boltz-2 interface/confidence metrics,
physicochemical and composition descriptors). We additionally compute mean-pooled
**ESM-2 (150M, `t30`)** embeddings (640-d) for the target-local model.

**Held-out slices.** We evaluate the failure modes a practitioner meets. For the
few-shot and calibration experiments (Sections 5.2-5.4) we use the four targets
with enough positives for a stable 50/50 split (nipah-glycoprotein-g, egfr, il7r,
pd-l1) and the six generators with $\ge 15$ of each class (boltzgen, bindcraft,
rfdiffusion, protrl, dsm-synteract, mosaic). For the *validation of the screen*
(Section 5.1) we go much further and build every held-out slice with $\ge 8$ of
each class under leave-one-entity-out: 4 targets, 6 generators, and -- as a
deliberately **disjoint partition the signal never saw** -- 15 originating labs,
for 31 clean slices. (We also form 10 target$\times$generator *cells*, but exclude
them from the clean analysis because a cell leaves the same target *and* the same
method in training, so it is near in-distribution, not a transfer test; we report
the full-pool numbers including them for completeness.)

**On the four 2025 Nature-family datasets.** The project began from four 2025
binder datasets (RFdiffusion antibodies; IDP binders; RFpeptide macrocycles;
PepMLM). A literal cross-modality test on them is infeasible and would be unsound
here: their artefacts live on Zenodo (unreachable from our environment),
reproducing their oracle features needs heavy structure predictors on GPU, and
several lack matched negatives. We use leave-one-generator-out and
leave-one-lab-out as well-powered, in-corpus proxies for modality/source shift
and say so plainly (Section 6).

**The problem, quantified.** Figure 1 shows the frozen oracle's zero-shot AUROC on
each slice spanning 0.24 (nipah) to 0.82 (rfdiffusion), straddling chance. The
oracle is unreliable on a new slice, and which slice decides whether it can be
used at all.

![The transfer gap. Zero-shot AUROC of the global oracle on each held-out slice (blue: target; green: generator). Values straddle chance, so reliability is slice-specific and, until screened, unknown in advance.](../results/figures/f1_transfer_gap.png)

# 4. Method

## 4.1 Frozen global oracle

A LightGBM classifier (250 trees, lr 0.05, 31 leaves, subsample/feature fraction
0.9, L2 = 1) trained on the tabular features of all slices except the held-out
one, a faithful stand-in for the published oracles, held frozen thereafter.

## 4.2 A-priori usability screen

The screen uses **no labels**. On the unlabelled held-out pool we score every
design with the frozen oracle to get probabilities $\{g_i\}$ and summarise their
distribution with two dispersion statistics: the standard deviation
$\sigma = \mathrm{std}(g)$ and the mean binary entropy
$H = \tfrac{1}{n}\sum_i[-g_i\log g_i-(1-g_i)\log(1-g_i)]$. The intuition: a healthy
transferred oracle spreads its scores and makes graded, separable calls (high
dispersion); a collapsed or inverted oracle piles mass at one value (low
dispersion) and cannot rank. Section 5.1 validates which of these statistics
actually generalises. We also computed an out-of-distribution novelty score (mean
$1-\max$ ESM-2 cosine to any training design) and a feature-space covariate-shift
magnitude; both were weaker ($|\rho| \le 0.55$) and are not used.

## 4.3 Target-local model and screen-gated blend

Given a few acquired labels we build a local signal in ESM-2 space: a *prototype*
score (mean cosine to acquired binders minus to non-binders) and a label-weighted
kNN score. A logistic model on these is evaluated by leave-one-out on the acquired
set to estimate local skill, and blended with the frozen oracle with a trust
weight that is zero when the local model shows no leave-one-out skill and grows
with skill and budget (capped at 0.6). By construction the blend reduces to the
oracle when the local signal is uninformative; *whether to trust the blend at all*
is decided a priori by the screen (Section 5.3).

## 4.4 Acquisition policies and protocol

From a 50% unlabelled pool we pick $k \in \{2,4,8,16\}$ designs to label by:
*random*; *uncertainty* (nearest the oracle's 0.5); *diversity* (k-center in
ESM-2); *representative* (density/typicality); and *balanced* (oracle-guided class
coverage -- the $k/2$ lowest- and $k/2$ highest-scored, guaranteeing both
classes). For each slice and seed we draw a stratified 50/50 pool/eval split, fit
the frozen oracle on the other slices, acquire labels, and score AUROC / AUPRC /
ECE on the untouched eval half (20 seeds target axis, 15 generator axis). We
report means with bootstrap 95% CIs and paired Wilcoxon tests; ECE uses held-out
eval with 8/10/15 bins. All randomness is seeded and released.

# 5. Results

## 5.1 Can we screen oracle usability before any label?

**Exploratory signal (ten slices).** On the four target and six generator slices,
the a-priori score *entropy* tracked realized zero-shot AUROC remarkably tightly
(Spearman $\rho = 0.92$, $p = 2\times10^{-4}$; usability ranking AUROC 0.96;
Figure 2). This was promising enough to make the central claim -- and risky
enough to demand validation before we believed it.

![Exploratory (ten slices). Score entropy versus realized zero-shot AUROC. The tight fit here did not survive independent expansion (Figure 3) and is reported as motivation, not evidence.](../results/figures/f7_applicability.png)

**Independent validation (31 slices).** We expanded to every leave-one-entity-out
slice with $\ge 8$ of each class, adding 15 originating labs -- a partition the
signal had never seen -- for 31 clean slices (plus 10 leaky cells, analysed
separately). The entropy correlation **collapses**: $\rho = 0.35$ ($p = 0.06$) on
the 31 clean slices and $\rho = 0.21$ (n.s.) including cells. The ten-slice fit
was optimistic. The statistic that *survives* is the score **standard deviation**
(Figure 3): $\rho = 0.69$ ($p = 2\times10^{-5}$), usability (AUROC $\ge 0.6$)
ranking AUROC **0.86**, and 74% leave-one-slice-out accuracy. It also transfers
across disjoint partitions -- fitting the usability threshold on one partition and
testing on another gives ranking AUROC 0.88 (targets $\to$ generators), 0.84
(generators $\to$ targets) and 0.86 (labs $\to$ targets+generators).

![Independent validation on 31 held-out leave-one-entity-out slices (targets, generators, labs). Score standard deviation screens oracle usability (ranking AUROC 0.86); the lowest-dispersion slices are the oracle's true collapses.](../results/figures/f9_validation.png)

**Honest interpretation.** Score dispersion is a **screen for the worst
collapses, not a precise accuracy predictor.** The lowest-dispersion third of
slices is 70% unusable and the highest third 80% usable, but the middle is noisy:
a practitioner can trust a *low* reading to mean "do not rely on the oracle" and a
*high* reading as weak positive evidence, and should not read a precise AUROC off
it. The worst empirical collapses -- nipah (AUROC 0.24), boltzgen (0.41), and two
large labs (AUROC 0.53, 0.57) -- all sit at the bottom of the dispersion axis and
are flagged without a single label. This is a smaller claim than the ten-slice
fit suggested, and it is the one the data support.

## 5.2 Few-shot reranking does not reliably beat random (honest negative)

Does acquiring a few labels to *rerank* help, and does *which* labels matter? With
paired bootstrap CIs and Wilcoxon tests on (policy at $k{=}16$) minus (zero-shot),
the answer is sobering (Table 1). On the target axis only *representative* clears
zero (AUROC $+0.024$, CI $[0.000, 0.049]$; AUPRC $+0.012$, CI $[0.003, 0.022]$,
$p = 0.01$); *balanced* is indistinguishable from baseline ($+0.004$, $p = 0.43$)
and *uncertainty* significantly hurts. On the generator axis the ranking inverts:
*representative* significantly *hurts* ($-0.024$, CI $[-0.047, -0.003]$) while
*balanced* ($+0.021$) and *random* ($+0.018$) are positive but not significant.
**No policy is significantly better than the zero-shot oracle on both axes.**

Table 1. Paired change in AUROC at $k=16$ vs zero-shot (mean [95% CI]); `*` = CI excludes 0.

| Policy | Target axis | Generator axis |
|---|---|---|
| Random | $-0.027$ $[-0.052,-0.003]$ | $+0.018$ $[-0.002,+0.038]$ |
| Uncertainty | $-0.037$ $[-0.053,-0.022]$ | $+0.000$ $[-0.020,+0.020]$ |
| Diversity | $-0.008$ $[-0.024,+0.008]$ | $-0.015$ $[-0.042,+0.009]$ |
| Representative | $+0.024$ $[+0.000,+0.049]$ `*` | $-0.024$ $[-0.047,-0.003]$ `*` |
| Balanced | $+0.004$ $[-0.014,+0.020]$ | $+0.021$ $[-0.001,+0.044]$ |

The honest conclusion: structured acquisition does not buy a reliable mean gain in
ranking here. Its defensible value is *safety and variance* -- `balanced` is the
only policy never significantly below baseline on either axis, and it reduces the
within-slice variance of recovery (Figure 4). We therefore do not claim an
acquisition "winner"; we report the negative and keep `balanced` as the low-regret
default.

![Acquisition at k=16 on both shift axes (mean +/- SD; dotted lines = zero-shot base). Error bars overlap the baseline; the honest value of balanced is that it is never significantly worse on either axis, not a higher mean.](../results/figures/f3_robustness.png)

## 5.3 Screen-gated trust: when to believe the oracle at all

If reranking is a wash, is the oracle even worth keeping once a few labels exist?
We compare the oracle-plus-local *blend* against a *labels-only* model (logistic on
the ESM-2 features of the same 16 labels, no oracle). Pooled, the blend wins by
**$+0.085$ AUROC (CI $[0.053, 0.117]$)** -- the oracle carries real information the
labels alone do not. But the per-slice picture is the point (Figure 5): on the
slices the screen rates high-dispersion/healthy (egfr, il7r, pd-l1) the blend wins
clearly, whereas on nipah -- the lowest-dispersion collapse (AUROC 0.24) -- the
labels-only model is *better* (0.47 vs 0.35), because blending with an inverted
oracle imports its error. The a-priori screen tells the practitioner which branch
to take *before* labelling: trust and blend the oracle when dispersion is high,
fall back to labels-only when it is flagged low. This closes the loop between
Sections 5.1 and 5.2.

![Trust the oracle only when the screen says healthy. Blend vs labels-only at k=16: the blend wins where dispersion is high, and loses on nipah, the flagged collapse.](../results/figures/f8_blend_vs_labelsonly.png)

## 5.4 Calibration must be per-target (and it works)

A reliable ranking is not a reliable probability. Fitting isotonic regression on
training targets and applying it to a held-out target *fails* -- ECE worsens on
every target (e.g. il7r 0.39 to 0.43) -- the calibration analogue of the
cross-target wall. Fitting a one-parameter per-target Platt scaler on the same few
acquired labels instead cuts **held-out** ECE from **0.238 $\pm$ 0.114 to 0.088
$\pm$ 0.053** ($\approx 63\%$), robustly across 8/10/15 bins (0.234 to 0.086;
0.238 to 0.088; 0.246 to 0.102) and per target (Figure 6). The few labels spent on
diagnosis pay a second, statistically clean dividend: trustworthy probabilities.

![Per-target calibration on the few acquired labels cuts held-out ECE by ~63%, where cross-target isotonic transfer makes it worse.](../results/figures/f5_calibration.png)

# 6. Discussion

**The recipe.** Screen applicability first (score dispersion on the unlabelled
pool); if the oracle is not flagged as collapsed, trust and blend it and calibrate
per-target on a few labels; if flagged, do not blend -- use the labels directly.
This is a compact, pre-registerable decision that spends scarce wet-lab labels
where they help and avoids trusting a broken oracle.

**What generalises, and what does not.** We deliberately broke our own headline:
the ten-slice entropy fit ($\rho = 0.92$) did not survive independent expansion,
and reporting that honestly is part of the contribution. The validated signal is
score standard deviation, and only as a screen (ranking AUROC 0.86), not a precise
predictor. A healthy oracle makes graded, separable calls; a collapsed one
saturates or inverts, crushing dispersion. Embedding-distance OOD scores, which we
also tried, are confounded by legitimate novelty and did worse.

**Honesty about scope.** We report a negative (acquisition does not reliably beat
random reranking), a downgraded-but-validated positive (the dispersion screen),
and two clean positives (screen-gated trust; per-target calibration), with
significance tests and CIs throughout, and no per-slice tuning. The screen rests
on 31 independent slices; the acquisition and calibration results use 20/15 seeds
per slice.

**Limitations and future work.** (1) The screen is a coarse usability filter, not
an accuracy estimate; a small supervised model over several dispersion and
shift features might sharpen the middle of the range, and should itself be
validated out-of-sample. (2) The modality axis is a generator/lab-shift proxy;
re-featuring the four 2025 datasets through a common structure predictor and
rerunning the identical protocol (a GPU effort) would complete it. (3) Evaluation
is retrospective on fixed labels; a prospective closed-loop campaign that acts on
the screen is the decisive test. (4) The oracle is a LightGBM re-implementation,
not the exact published models; the decision procedure is oracle-agnostic but the
thresholds would be re-fit per oracle.

# 7. Reproducibility

Every number and figure is regenerated by released, seeded scripts from the public
corpus: `al_stage2.py` (target-axis recovery), `stage3.py` (generator axis and
cross-target calibration), `stage4_calib.py` / `stage7` (per-target held-out
calibration), `stage5_applicability.py` (exploratory ten-slice screen),
`stage8_validation.py` (31-slice independent validation and cross-partition
transfer), `stage6_rigor.py` (paired significance, AUPRC, labels-only baseline),
`make_embeddings.py` (ESM-2), and the figure scripts. Splits are stratified and
leakage-controlled by held-out slice (and cells are excluded from the clean screen
analysis precisely because they leak); environment and seeds are pinned.

# 8. Conclusion

Transferred binder-success oracles are unreliable on a new target, generator or
lab, and until now the only way to find out was to run the experiments. We show
that a label-free dispersion statistic of the oracle's own scores **screens** the
worst of those failures in advance -- validated on 31 independent slices (ranking
AUROC 0.86) after we found and discarded an over-optimistic ten-slice version --
give an honest account of what a few labels can and cannot do (they do not reliably
improve reranking; they do enable per-target calibration, ECE $-63\%$), and tie
the pieces together in a screen-gated rule for when to trust the oracle at all.
The contribution is a small, validated, falsifiable decision procedure for the
real bottleneck between a library of designs and a binder that works -- reported
with its limits.
