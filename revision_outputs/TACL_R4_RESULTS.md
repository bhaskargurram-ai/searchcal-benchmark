# SEARCHCAL - TACL revision, Round 4: results

Produced by `revision_scripts/r4_cpu_tacl.py` (CPU experiments, run) and the RunPod kit `searchcal_runpod_gpu_kit_r4.zip` (GPU experiments, to run). All numbers below are read from `revision_outputs/tables/r4_*` by `revision_scripts/r4_write_results.py`. Accuracy is cover match, macro over the six datasets; differences are in accuracy points with 95% dataset-stratified bootstrap intervals (2,000 resamples) unless stated; 'fresh' means the 3,000 held-out questions, with every gate fitted on the 3,000 main questions and frozen.

## Status of the nine experiments

| # | Experiment (plan item) | Status | Where the results are |
|---|---|---|---|
| 1 | Repeated retrieval answers for the gain label (A1) | **GPU, kit job 05** | `r4g_a1_*` after ingestion |
| 2 | Whole-word and judged gain labels (A2) | **Whole-word part done here**; judged 600-question subsample: kit job 06 | `r4_a2_*`; `r4g_a2_*` after ingestion |
| 3 | Gain labels on the exact index, Table 4 re-run (A3) | **GPU, kit job 05**; the re-run of Table 4 is scripted and self-tested | `r4g_a3_*` after ingestion |
| 4 | No-call accuracy of all seven agents on 3,000 questions (A4) | **Plain-prompt closed book done here** (archived runs); agent-protocol B = 0: kit job 07 | `r4_a4_*`; `r4g_a4_*` after ingestion |
| 5 | Native retrievers for R1-Searcher / StepSearch (A5, optional) | **GPU, optional kit job 09** (R1-Searcher); StepSearch needs no run | `r4g_a5_*` after ingestion |
| 6 | Tuned FLARE / DRAGIN-lite with a frozen held-out test (A6) | **GPU, kit job 08** | `r4g_a6_*` after ingestion |
| 7 | D-feature ablation (A7) | **Done** | `r4_a7_feature_ablation` |
| 8 | QPP gates vs dataset-ID and matched random gates (A8) | **Done** | `r4_a8_qpp_vs_dsid_random` |
| 9 | Learned gates refitted with five seeds (A9) | **Done** | `r4_a9_seed_refits` |

Experiments 1, 3, 5 and 6, and the judged and agent-protocol parts of 2 and 4, need new generations and were not run here (this workspace has no GPU). The kit runs them in about 7-11 A100-hours (job 09 adds 4-8); `revision_scripts/r4_gpu_ingest.py` turns the returned `runpod_gpu_outputs_r4.zip` into the tables named above. The kit and the ingestion script were dry-run end to end on CPU with a mock model, and the Table 4 code path reproduces all 14 fresh-question rows of the published Table 4 exactly when fed the archived labels.

## 7. D-feature ablation (done)

Each learned gate was refitted on the main questions without one feature group, frozen, and applied once to the fresh questions; a last variant keeps every feature but standardises it within dataset (main-run per-dataset mean and SD), which removes dataset-level shifts. 'Main AUROC' is the out-of-fold gain AUROC on the main run, the quantity the p0-only ceiling (0.58 Qwen, 0.54 Llama) refers to.

| Reader | Gain gate | Variant | Main AUROC (pooled / within) | Fresh calls | Fresh Δ vs always | Fresh Δ vs full D [95% CI] |
|---|---|---|---|---|---|---|
| Qwen | Gain, GBT (pre-specified) | full D | 0.681 / 0.607 | 0.38 | -5.0 | - |
| Qwen | Gain, GBT (pre-specified) | without token statistics (mean log-prob, min prob, entropy) | 0.676 / 0.594 | 0.51 | -3.6 | +1.4 [+0.5, +2.3] |
| Qwen | Gain, GBT (pre-specified) | without question-surface features (dataset proxy) | 0.620 / 0.599 | 0.72 | -0.7 | +4.3 [+3.3, +5.4] |
| Qwen | Gain, GBT (pre-specified) | full D, standardised within dataset | 0.720 / 0.615 | 0.50 | -2.1 | +2.9 [+2.0, +3.9] |
| Qwen | Gain, LR | full D | 0.659 / 0.576 | 0.61 | -1.0 | - |
| Qwen | Gain, LR | without token statistics (mean log-prob, min prob, entropy) | 0.651 / 0.568 | 0.55 | -2.8 | -1.8 [-2.5, -1.1] |
| Qwen | Gain, LR | without question-surface features (dataset proxy) | 0.601 / 0.575 | 0.64 | -1.6 | -0.5 [-1.2, +0.2] |
| Qwen | Gain, LR | full D, standardised within dataset | 0.627 / 0.601 | 0.50 | -3.7 | -2.7 [-3.6, -1.8] |
| Llama | Gain, GBT (pre-specified) | full D | 0.624 / 0.581 | 0.44 | -3.7 | - |
| Llama | Gain, GBT (pre-specified) | without token statistics (mean log-prob, min prob, entropy) | 0.607 / 0.560 | 0.40 | -5.1 | -1.3 [-2.2, -0.5] |
| Llama | Gain, GBT (pre-specified) | without question-surface features (dataset proxy) | 0.565 / 0.546 | 0.57 | -2.4 | +1.4 [+0.5, +2.2] |
| Llama | Gain, GBT (pre-specified) | full D, standardised within dataset | 0.641 / 0.585 | 0.50 | -2.5 | +1.2 [+0.3, +2.2] |
| Llama | Gain, LR | full D | 0.651 / 0.607 | 0.35 | -5.0 | - |
| Llama | Gain, LR | without token statistics (mean log-prob, min prob, entropy) | 0.626 / 0.578 | 0.43 | -4.7 | +0.3 [-0.4, +1.0] |
| Llama | Gain, LR | without question-surface features (dataset proxy) | 0.596 / 0.585 | 0.55 | -3.1 | +1.9 [+1.0, +2.8] |
| Llama | Gain, LR | full D, standardised within dataset | 0.606 / 0.596 | 0.40 | -4.8 | +0.1 [-0.7, +1.1] |

* **Dataset-level information.** Without the question-surface features (the group that encodes the dataset), the gain gates' pooled main-run AUROC falls from 0.62-0.68 to 0.57-0.62: Qwen 0.60-0.62 against its p0-only ceiling 0.58 (from 0.66-0.68), Llama 0.57-0.60 against 0.54 (from 0.62-0.65). So about half (Llama) to three quarters (Qwen) of the margin above the ceiling came from dataset-level information; 0.02-0.06 remains. The within-dataset AUROC falls much less (from 0.58-0.61 to 0.55-0.60), as expected if those features mainly carried dataset identity. Standardising every feature within dataset is not a clean test of this: it leaves the pooled AUROC at 0.61-0.72, so the gates can still tell the datasets apart after it.
* **Token statistics** (mean log-probability, minimum token probability, entropy) are the group that matters: removing them lowers every gate's fresh necessity AUROC by 0.04-0.10 and its gain AUROC by 0.01-0.06. Removing verbal confidence, the need-search probability, the probe or the draft-shape features changes any AUROC by at most 0.019 (necessity) and 0.025 (gain).
* **No variant exceeds always-retrieve on fresh questions** (largest difference +0.13 points). Several ablations raise fresh accuracy against the full-D gate because they raise its call rate (for the Qwen GBT gain gate, dropping the question-surface features moves calls from 0.38 to 0.72), not because they rank better.

## 8. QPP gates against dataset-ID and matched random gates (done)

For every Table 4 gate on fresh questions: the matched random gate searches each dataset at the gate's own per-dataset call rate (exact expectation); the best dataset-ID gate at the same overall call rate searches whole datasets in order of their main-run gain and the next one partly (exact expectation). The natural dataset-ID gates (gain and necessity, Table 9) are in the CSV.

| Reader | Gate | Calls | Δ vs always | Δ vs matched random | Δ vs best dataset-ID gate at the same rate |
|---|---|---|---|---|---|
| Qwen | top-1 score | 0.73 | -0.2 [-1.0, +0.6] | +1.9 [+1.3, +2.5] | +0.2 [-0.4, +0.9] |
| Qwen | SD of top-100 | 0.68 | -1.3 [-2.2, -0.5] | +2.5 [+1.8, +3.2] | -0.6 [-1.5, +0.3] |
| Qwen | SD of top-10 | 0.52 | -3.2 [-4.3, -2.1] | +4.3 [+3.4, +5.2] | +0.0 [-1.2, +1.2] |
| Qwen | NQC | 0.62 | -2.2 [-3.2, -1.2] | +2.7 [+1.9, +3.5] | -0.6 [-1.6, +0.5] |
| Qwen | WIG top-5 | 0.71 | -1.8 [-2.7, -0.9] | +1.6 [+0.8, +2.4] | -1.2 [-2.1, -0.3] |
| Qwen | Learned gain LR, D only | 0.61 | -1.0 [-2.0, +0.0] | +3.5 [+2.8, +4.3] | +0.7 [-0.1, +1.5] |
| Qwen | Learned gain LR, D + QPP | 0.60 | -0.2 [-1.2, +0.8] | +4.2 [+3.5, +5.0] | +1.6 [+0.8, +2.4] |
| Qwen | Learned gain GBT, D only | 0.38 | -5.0 [-6.3, -3.6] | +3.5 [+2.6, +4.4] | +1.1 [+0.1, +2.2] |
| Qwen | Learned gain GBT, D + QPP | 0.44 | -2.1 [-3.3, -1.0] | +5.4 [+4.6, +6.2] | +2.7 [+1.7, +3.7] |
| Qwen | Upper bound: gold in top 5 (uses the answer) | 0.58 | +1.9 [+1.2, +2.6] | +7.0 [+6.3, +7.7] | +4.1 [+3.2, +5.0] |
| Llama | top-1 score | 0.56 | -3.1 [-4.3, -2.0] | +1.2 [+0.5, +2.0] | -1.0 [-2.0, -0.0] |
| Llama | SD of top-100 | 0.57 | -2.3 [-3.4, -1.2] | +2.1 [+1.2, +2.9] | -0.2 [-1.3, +0.8] |
| Llama | SD of top-10 | 0.52 | -2.3 [-3.4, -1.2] | +3.2 [+2.4, +4.1] | +0.1 [-1.0, +1.3] |
| Llama | NQC | 0.54 | -2.4 [-3.6, -1.3] | +2.4 [+1.5, +3.2] | -0.1 [-1.2, +1.0] |
| Llama | WIG top-5 | 0.51 | -4.2 [-5.5, -3.0] | +0.8 [-0.1, +1.7] | -1.7 [-2.8, -0.6] |
| Llama | Learned gain LR, D only | 0.35 | -5.0 [-6.5, -3.5] | +1.9 [+1.1, +2.7] | +0.4 [-0.5, +1.3] |
| Llama | Learned gain LR, D + QPP | 0.37 | -3.6 [-4.9, -2.1] | +3.2 [+2.4, +4.1] | +1.4 [+0.5, +2.4] |
| Llama | Learned gain GBT, D only | 0.44 | -3.7 [-5.1, -2.4] | +2.4 [+1.4, +3.2] | -0.0 [-1.1, +1.1] |
| Llama | Learned gain GBT, D + QPP | 0.46 | -2.7 [-3.9, -1.5] | +3.2 [+2.3, +4.0] | +0.7 [-0.4, +1.8] |
| Llama | Upper bound: gold in top 5 (uses the answer) | 0.58 | +2.1 [+1.3, +2.8] | +6.2 [+5.5, +7.0] | +4.0 [+3.1, +4.9] |

* Every single-score QPP gate beats its matched random gate (Qwen +0.7 to +4.3, all 8 intervals above zero; Llama +0.5 to +3.2, 5 of 8 above zero).
* None is shown to beat the best dataset-ID gate at the same call rate: -1.7 to +0.2, no interval above zero, 8 of 16 below. At the same budget a single retrieval score does no better than a dataset prior.
* The learned gain gates with QPP features do beat it: Qwen LR, D + QPP +1.6 [+0.8, +2.4]; Qwen GBT, D + QPP +2.7 [+1.7, +3.7]; Llama LR, D + QPP +1.4 [+0.5, +2.4]; Llama GBT, D + QPP +0.7 [-0.4, +1.8]. They still do not beat always-retrieve (column 4).

## 9. Five seeds (done)

Seeds 0-4 change the cross-fitting fold assignment (and would change GBT subsampling, but scikit-learn's histogram GBT without early stopping uses none, so its fitted model is identical across seeds; only the out-of-fold threshold moves). Seed 0 reproduces the published frozen gates exactly.

| Reader | Gate | Fresh acc, mean ± SD (points) | Calls, mean ± SD | Δ vs always, range over seeds |
|---|---|---|---|---|
| Llama | Gain, GBT (pre-spec.), D | 38.8 ± 0.16 | 0.47 ± 0.022 | -3.7 to -3.3 |
| Llama | Gain, GBT (pre-spec.), D + QPP | 38.9 ± 0.79 | 0.42 ± 0.055 | -4.4 to -2.4 |
| Llama | Gain, LR, D | 38.1 ± 0.87 | 0.41 ± 0.060 | -5.0 to -2.8 |
| Llama | Gain, LR, D + QPP | 38.4 ± 0.22 | 0.32 ± 0.029 | -4.1 to -3.6 |
| Llama | Necessity, GBT, D | 40.2 ± 0.95 | 0.63 ± 0.054 | -3.6 to -1.3 |
| Llama | Necessity, LR, D | 40.9 ± 0.15 | 0.65 ± 0.012 | -1.7 to -1.3 |
| Qwen | Gain, GBT (pre-spec.), D | 36.0 ± 0.55 | 0.42 ± 0.031 | -5.0 to -3.8 |
| Qwen | Gain, GBT (pre-spec.), D + QPP | 38.4 ± 0.65 | 0.45 ± 0.061 | -2.7 to -0.9 |
| Qwen | Gain, LR, D | 39.5 ± 0.48 | 0.63 ± 0.039 | -1.6 to -0.3 |
| Qwen | Gain, LR, D + QPP | 39.9 ± 0.34 | 0.56 ± 0.037 | -0.9 to -0.2 |
| Qwen | Necessity, GBT, D | 39.9 ± 0.04 | 0.77 ± 0.019 | -0.6 to -0.5 |
| Qwen | Necessity, LR, D | 40.5 ± 0.06 | 0.81 ± 0.015 | +0.0 to +0.1 |

The SD of fresh accuracy across seeds is 0.04-0.95 points and of the call rate 0.012-0.061. No seed puts any gate more than 0.13 points above always-retrieve.

## 2 (whole-word part, done). Gain side and every signal under whole-word scoring

a0 (the greedy closed-book answer of the label run) and a1 (the single-retrieval answer) were rescored with whole-word alias matching; necessity labels under whole-word come from the 8 closed-book samples re-drawn in Round 3 (set A), the only saved sample texts, so whole-word necessity exists for the main questions only.

| Reader | Signal | Necessity AUROC: cover / whole-word (set A) | Gain AUROC: cover / whole-word (main) | Gain AUROC: cover / whole-word (fresh) |
|---|---|---|---|---|
| Qwen | Verbal confidence | 0.780 / 0.784 | 0.549 / 0.552 | 0.550 / 0.549 |
| Qwen | Need-search prompt | 0.492 / 0.486 | 0.491 / 0.486 | 0.493 / 0.492 |
| Qwen | Mean log-probability | 0.867 / 0.877 | 0.605 / 0.610 | 0.616 / 0.618 |
| Qwen | Minimum token probability | 0.860 / 0.870 | 0.611 / 0.618 | 0.618 / 0.620 |
| Qwen | Entropy | 0.869 / 0.880 | 0.591 / 0.596 | 0.609 / 0.610 |
| Qwen | Self-consistency (8 samples) | 0.843 / 0.853 | 0.603 / 0.610 | 0.616 / 0.617 |
| Qwen | Linear probe | 0.845 / 0.851 | 0.503 / 0.505 | 0.512 / 0.509 |
| Qwen | Learned gain GBT (pre-specified) | 0.747 / 0.752 | 0.688 / 0.688 | 0.678 / 0.678 |
| Qwen | Learned gain LR | 0.779 / 0.785 | 0.659 / 0.667 | 0.673 / 0.675 |
| Qwen | Learned necessity GBT | 0.909 / 0.918 | 0.587 / 0.591 | 0.598 / 0.598 |
| Qwen | Learned necessity LR | 0.908 / 0.917 | 0.572 / 0.576 | 0.588 / 0.588 |
| Llama | Verbal confidence | 0.725 / 0.732 | 0.534 / 0.530 | 0.549 / 0.545 |
| Llama | Need-search prompt | 0.787 / 0.793 | 0.502 / 0.501 | 0.503 / 0.501 |
| Llama | Mean log-probability | 0.883 / 0.888 | 0.573 / 0.567 | 0.564 / 0.557 |
| Llama | Minimum token probability | 0.897 / 0.900 | 0.577 / 0.572 | 0.558 / 0.553 |
| Llama | Entropy | 0.851 / 0.859 | 0.558 / 0.553 | 0.558 / 0.554 |
| Llama | Self-consistency (8 samples) | 0.873 / 0.876 | 0.546 / 0.544 | 0.537 / 0.533 |
| Llama | Linear probe | 0.857 / 0.856 | 0.499 / 0.500 | 0.487 / 0.484 |
| Llama | Learned gain GBT (pre-specified) | 0.745 / 0.745 | 0.614 / 0.613 | 0.605 / 0.604 |
| Llama | Learned gain LR | 0.799 / 0.800 | 0.643 / 0.642 | 0.619 / 0.619 |
| Llama | Learned necessity GBT | 0.925 / 0.926 | 0.550 / 0.547 | 0.524 / 0.520 |
| Llama | Learned necessity LR | 0.925 / 0.929 | 0.566 / 0.562 | 0.538 / 0.534 |

* g+ agrees between cover and whole-word scoring on 99.3-99.6% of questions; the g+ rate moves from 0.170-0.225 to 0.169-0.223.
* No AUROC moves by more than 0.011 (necessity) or 0.007 (gain, pooled). **The contrast survives whole-word scoring:** necessity AUROC of the five main signals 0.85-0.90, gain AUROC of every signal 0.49-0.69 (main) and 0.48-0.68 (fresh).
* The judged 600-question subsample (necessity and gain under cover, whole-word and judge labels) is kit job 06.

## 4 (archived part, done). Closed-book accuracy of all seven agents on the 3,000 main questions

Every agent checkpoint was run closed-book in E1 with the plain reader prompt (no search tags) on all 3,000 main questions; this gives all seven, including ASearcher and ZeroSearch. Accuracy with the agent's own protocol and a zero-call budget (plan A4 proper) is kit job 07.

| Agent | Closed book, plain prompt [95% CI] | Whole-word | With search (E1) | Search minus closed book |
|---|---|---|---|---|
| asearcher-7b | 0.217 [0.204, 0.231] | 0.212 | 0.451 | +23.4 |
| hiprag-7b | 0.222 [0.209, 0.236] | 0.215 | 0.538 | +31.5 |
| r1searcher-7b | 0.211 [0.196, 0.225] | 0.203 | 0.437 | +22.6 |
| research-7b | 0.217 [0.204, 0.231] | 0.211 | 0.445 | +22.8 |
| searchr1-7b | 0.219 [0.205, 0.233] | 0.214 | 0.436 | +21.7 |
| stepsearch-7b | 0.225 [0.211, 0.239] | 0.219 | 0.408 | +18.3 |
| zerosearch-7b | 0.233 [0.220, 0.248] | 0.229 | 0.373 | +14.0 |

All seven checkpoints answer 0.21-0.23 of the main questions correctly without search, close to the 0.22 of the Qwen2.5-7B-Instruct reader's greedy closed-book answer (all seven are Qwen2.5-7B fine-tunes), and search adds 14-32 points.

## GPU experiments: what kit r4 runs and what the ingestion reports

| Job | Plan item | Run | Reported by `r4_gpu_ingest.py` |
|---|---|---|---|
| 05 | A1, A3 | Both readers, 6,000 questions: on the archived top-5 passages 1 greedy + 8 answers at T = 1 (same decoding as the closed-book label samples); on the exact-index top 5, 1 greedy answer | Test-retest κ of g+ (draws 1-4 vs 5-8); gain AUROC of every Table 2 signal against greedy g+, majority-of-8 g+ and p1 - p0 > 0.25 (plus Spearman); ceiling AUROC of p0 alone and of a half-sample oracle; g+ agreement archived vs exact index; Table 4 re-run with exact-index labels |
| 06 | A2 | Open-weights judge (`Qwen/Qwen2.5-72B-Instruct-AWQ`, fixed rubric) on 529 human-labelled audit answers and on the 600-question subsample (a0, a1, 8 closed-book samples, a1 on the exact index), both readers | Judge vs humans (agreement, κ); necessity and gain AUROC of every signal on the 600 under cover, whole-word and judge labels |
| 07 | A4 | All seven agents, own protocol, budget 0, 3,000 main questions | Accuracy per dataset and macro, share that asked to search, against plain-prompt closed book and E1 |
| 08 | A6 | FLARE θ 0.1-0.9, DRAGIN-lite θ 0.5-2.5, both readers, main; θ frozen by U = acc - 0.1 calls; fresh once | Main sweep, 5-fold cross-fitted selection estimate, fresh accuracy, calls, OSR, Δ vs always-retrieve and vs a random gate matched on calls |
| 09 (optional) | A5 | R1-Searcher on BGE-large + KILT-2019 (built on the pod), 600 subset questions | Accuracy, calls, OSR (own and reader labels) against the shared-E5 run |

Decisions taken where the plan left a choice:
* **Majority-vote g+** = 1[more than 4 of the 8 retrieval answers correct and the greedy closed-book answer wrong]; the half-sample labels use ≥ 2 of 4.
* **Judge.** An open-weights model rather than the paper's original audit judge, so the labels can be reproduced; it is validated against the 529 audit answers on which the two human annotators agree. UNSURE counts as not correct.
* **Sweep utility** charges 0.1 per call (FLARE and DRAGIN-lite can call several times), the gates' λ.
* **Human second pass (optional, no GPU).** `revision_outputs/r4_human200_annotation_sheet.xlsx` holds 539 blind rows (the distinct a0/a1 answers of 200 of the 600 questions, shuffled, system hidden); its key is kept out of git (`r4_human200_key_private.csv`), as for the first audit.
* **StepSearch native run (A5)** is not needed: StepSearch was evaluated on E5 + Wikipedia-2018, the shared stack.

## Reproduce

```bash
python revision_scripts/r4_cpu_tacl.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout   # items 2, 4, 7, 8, 9 (CPU)
python revision_scripts/r4_build_kit_data.py revision_outputs .repro_work/runs runpod_gpu_kit && python revision_scripts/r4_build_runpod_kit.py .
# on the pod: bash setup_pod.sh && bash run_all_gpu.sh   -> runpod_gpu_outputs_r4.zip
unzip runpod_gpu_outputs_r4.zip -d revision_outputs/runpod_r4
python revision_scripts/r4_gpu_ingest.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout revision_outputs/runpod_r4/outputs
```
