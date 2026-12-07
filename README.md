# Unsupervised Human Activity Segmentation with Gaussian HMMs

CS275P course project. **Team:** Shikha Patel, Sakshi Nikte, Thomas Evans-Barton, Rohan Ganesh.

We fit a diagonal-covariance Gaussian hidden Markov model to the UCI HAR smartphone data
without labels, decode each held-out subject's state sequence with Viterbi, and compare the
states to the six labeled activities. Forward–backward, Viterbi and Baum–Welch EM are
implemented from scratch in NumPy/SciPy ([`src/har_hmm/hmm.py`](src/har_hmm/hmm.py)). The
approved proposal is [`proposal.pdf`](proposal.pdf).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -e ".[dev]"
```

**Data.** Download the *Human Activity Recognition Using Smartphones* dataset from
<https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones> and
unzip it (the download contains a second zip) so that `UCI HAR Dataset/train` and
`UCI HAR Dataset/test` sit in the repository root. The folder is git-ignored.

## Reproduce everything

```bash
python -m har_hmm.experiments --data-dir "UCI HAR Dataset" --seed 0
```

This regenerates every PDF in `figures/` and every file in `results/` in about 8.5 minutes
on a laptop (Apple Silicon, single process). `--pca-dim` overrides the feature dimension.
Tests and lint (also run by CI on every push):

```bash
pytest && ruff check . && ruff format --check .
```

The tests need no dataset. They check forward and Viterbi against brute-force
enumeration of all state paths, posteriors against brute-force marginals, EM monotonicity
with an active variance floor, multi-sequence handling, synthetic parameter recovery,
Hungarian matching, and the data loader on a fake dataset.

## Layout

```
src/har_hmm/
  hmm.py           GaussianHMM: fit (Baum–Welch), score, predict (Viterbi), predict_proba
  data.py          dataset loading, per-subject sequences, temporal-order check, PCA preprocessing
  evaluation.py    Hungarian state matching, matched accuracy, BIC
  experiments.py   CLI that produces every figure and table
tests/             pytest suite (runs without the dataset)
notebooks/         preliminary EDA from the proposal (k-means / GMM baselines, PCA figure)
figures/           generated PDFs
results/           generated tables: metrics.md, metrics_per_seed.csv, k_selection.csv, summary.json
```

## Method

**Model.** Hidden states z_t ∈ {1..K} follow a first-order Markov chain with initial
distribution π and transition matrix A. Emissions are diagonal Gaussians,
x_t | z_t = k ~ N(μ_k, diag(σ²_k)).

**Inference.** Forward–backward and Viterbi run in log space, so sequences of several hundred
windows do not underflow. Each forward/backward step is a log-sum-exp with the maximum
shifted out, written as a matrix–vector product (about 10× faster than calling
`scipy.special.logsumexp` per step; the brute-force tests confirm it is exact).

**Learning.** Baum–Welch EM. Expected transition counts are accumulated only within a
sequence. EM stops when the log-likelihood gain per window falls below 1e-4, and raises an
error if the log-likelihood ever decreases by more than 1e-8 relative, since that can only be
a bug.

**Initialization and restarts.** Each fit runs 5 restarts and keeps the one with the highest
final training log-likelihood. Restart 0 starts from k-means: cluster means and variances,
with π and A from the k-means labels' start and transition counts plus one (add-one
smoothing). The other 4 restarts use K random observations as means, the data variance, and
Dirichlet(1) rows for A.

**Variance floor.** Every variance is clamped to at least 1e-3 × that dimension's training
variance. For each state and dimension, the M-step objective in σ² rises below the weighted
sample variance and falls above it. So clamping to the floor is the exact constrained
maximizer, and EM stays monotone.

**Choosing K.** For K = 2..12 we compute the held-out log-likelihood per window with
5-fold `GroupKFold` over training subjects (standardization and PCA refit in each fold), and
BIC on all training subjects with (K−1) + K(K−1) + 2Kd free parameters. The selected K is the
held-out log-likelihood maximizer. The headline comparison uses K = 6, the number of
activities.

**Label permutation.** States are matched one-to-one to activities with the Hungarian
algorithm (`scipy.optimize.linear_sum_assignment`).

## Design decisions

- **Subject-disjoint split.** We use the official train (21 subjects, 7352 windows) / test
  (9 subjects, 2947 windows) split. The pipeline asserts that no subject appears in both.
- **One sequence per subject.** Each subject's rows are contiguous and become one sequence.
  `lengths` is passed everywhere, so no transition is counted between two people.
- **Temporal order is verified from the raw signals.** Windows overlap by 50%, so the last 64
  samples of window t should equal the first 64 of window t+1. That holds for most
  consecutive pairs. There are **579 within-subject discontinuities in train (of 7331 pairs)
  and 248 in test (of 2938)**, which are gaps where the dataset omits a stretch of recording.
  We keep one sequence per subject anyway; the chain treats each gap as one ordinary step.
  No rows were reordered.
- **Features.** The 561 engineered features are strongly correlated, which a diagonal
  Gaussian models poorly. We standardize and project onto principal components, fitting both
  on training subjects only. d is the smallest dimension whose components explain ≥ 90% of
  the training variance, a label-free rule: **d = 63** (90.1%). Neither d nor K was tuned
  on test labels.
- **Fair comparison.** k-means (10 inits), a diagonal-covariance GMM (`sklearn`, 5 inits) and
  the HMM (5 restarts) all see the same 63-dimensional features and the same K. The diagonal
  GMM has the same emission model as this HMM without the Markov chain (equivalently, every
  row of A equal to the mixture weights), so the GMM-vs-HMM gap isolates what temporal
  structure contributes. The GMM uses scikit-learn's small additive covariance
  regularization instead of our relative variance floor. The baseline
  numbers differ from the proposal's preliminary ones (ARI 0.42 / 0.25), which used all 561
  standardized features on the training subjects.
- **Matching protocol.** For all three models, the state → activity matching is fit on
  *training* predictions and applied unchanged to the test subjects. Test labels are used only
  to score.
- **Variability.** The comparison runs for seeds 0–4. The table reports mean ± sample std. Figures
  show seed 0.

## Results

Selected K: **10** by held-out log-likelihood, **11** by BIC. The held-out curve is nearly
flat beyond K ≈ 8 compared with its fold-to-fold spread (`figures/k_selection.pdf`). For
K ≠ 6, one-to-one accuracy is undefined, so only ARI is reported.

| Model | Accuracy (K=6) | ARI (K=6) | ARI (selected K=10) |
|---|---|---|---|
| k-means | 0.547 ± 0.018 | 0.425 ± 0.032 | 0.444 ± 0.022 |
| GMM (diag) | 0.503 ± 0.027 | 0.331 ± 0.036 | 0.383 ± 0.023 |
| HMM | 0.503 ± 0.036 | 0.345 ± 0.015 | 0.384 ± 0.049 |

Test subjects only; mean ± sample std over 5 seeds (`results/metrics.md`).

**The HMM does not meet the proposal's main success criterion.** Its ARI is slightly above the
diagonal GMM's at K = 6 (higher in 4 of 5 seeds) but clearly below k-means. The other two
criteria hold: the training log-likelihood is monotone for every restart
(`figures/em_loglik.pdf`, also enforced in code), and synthetic parameters are recovered
(max |ΔA| = 0.014, max |Δμ| = 0.033; `figures/synthetic_recovery.pdf`).

The confusion matrices (`figures/confusion_matrices.pdf`) show where it falls short. With
six states, none of the three models gives *Walking* its own state. Walking windows split
between the two states matched to Upstairs and Downstairs, and the state that Hungarian
matching assigns to Walking is a small catch-all spread over every activity. Sitting and
Standing are mixed in all models. The HMM and GMM also put roughly a third of *Laying* into
the Standing state; k-means keeps 82% of Laying in its own state. The Markov chain does smooth the
decoded sequence. Over the test subjects at K = 6, the HMM switches state 481 ± 3 times
against 736 ± 67 for the GMM, but k-means also switches only 466 ± 18 times, and the true
labels change 111 times (`results/metrics_per_seed.csv`, `figures/test_subject_sequence.pdf`).
Smoothing does not fix states that merge or split activities in the first place. The
learned transition matrix (`figures/transition_matrix.pdf`) has a strongly diagonal A, except
for that catch-all state.

| Figure | Content |
|---|---|
| `em_loglik.pdf` | Training log-likelihood per EM iteration, all restarts, kept restart highlighted |
| `synthetic_recovery.pdf` | True vs. learned means and transition matrix on a known 3-state HMM |
| `k_selection.pdf` | Held-out log-likelihood and BIC vs. K |
| `confusion_matrices.pdf` | Test activities × matched states for k-means, GMM, HMM (K=6) |
| `test_subject_sequence.pdf` | Test subject 2: acceleration magnitude with true and decoded activity bands |
| `transition_matrix.pdf` | Learned A, rows and columns labeled by matched activity |

## References

- L. R. Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech
  recognition. *Proceedings of the IEEE* 77(2).
- Z. Ghahramani (2001). An introduction to hidden Markov models and Bayesian networks.
  *International Journal of Pattern Recognition and Artificial Intelligence* 15(1).
- D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz (2013). A public domain dataset
  for human activity recognition using smartphones. *ESANN*.
- K. P. Murphy (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
