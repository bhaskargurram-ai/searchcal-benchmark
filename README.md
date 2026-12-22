# SEARCHCAL: Know When to Search

Code, per-question outputs, analysis scripts, audit labels and screening records for
**"Know When to Search: Formalizing and Benchmarking Search Calibration in Language Models"**
(Bhaskar Gurram), submitted to *Information Processing & Management*.

When should an LLM search, how often, and when should it stop? This repository holds the
benchmark that runs adaptive-RAG methods, step-level triggers and seven released RL search agents
under one retriever, corpus and cost accounting, and the literature map that places them.

* `src/wts/` + `notebooks/` + `gpu_bundle/`: the inference-only benchmark (GPU runs).
* `revision_scripts/` + `revision_outputs/`: the CPU chain that recomputes every number, table and check.
* `survey/`: review protocol, search and screening records and tools, the 179-paper coded corpus,
  and a LaTeX version of the paper (`survey/paper/`).
* `manuscript/SEARCHCAL_manuscript_IPM_v5.docx`: the current manuscript (revision 5, with the GPU follow-up of
  Section 6.9 and Tables 17-19); `manuscript/SEARCHCAL_manuscript_IPM_v5_tracked_changes.docx`: the same with every
  change from revision 4 as a tracked change; `manuscript/SEARCHCAL_manuscript_IPM_v4.docx`: revision 4, to which the
  revision manifests refer; `manuscript/IPM_Cover_Letter_and_Highlights.docx`: cover letter and highlights.
* `archive/`: model-generated screening output, kept for provenance only (see `archive/README.md`).

## Reproduce the paper's numbers

```bash
pip install numpy pandas scipy scikit-learn matplotlib
./reproduce.sh            # full CPU chain from the raw per-question runs, about 10 minutes on 2 cores
./reproduce.sh --frames   # shorter chain from the tracked analysis frames only
```

The chain recomputes the literature-screening counts and the PRISMA flow diagram, rebuilds the
analysis frames, reruns every CPU analysis, recomputes the GPU-study tables from their raw outputs,
rewrites the LaTeX tables and ends with `verify_claims.py`, which checks the numbers quoted in the
LaTeX manuscript against the outputs. It is deterministic: afterwards
`git status --short revision_outputs survey` should show only log files. The GPU experiments
themselves are rerun with `gpu_bundle/` (see its README).

The raw per-question outputs of E1, E3, E4 and the gold-removed part of E5 are in
`revision_outputs/raw_runs/`; the raw outputs of the GPU studies are in `revision_outputs/gpu_v5/raw/`.
The first E5 run on OverSearchQA is not included (licence, see `DATA_LICENSE.md`).

| Folder | Contents |
|---|---|
| `revision_scripts/` | CPU analysis chain; `verify_claims.py` checks the numbers quoted in the LaTeX against the outputs |
| `revision_outputs/` | All CSV/JSON outputs; `audits_judged/` holds the correctness-audit labels of the LLM judge (Claude Opus 5.5); `audits_human/` holds the two blind human annotators' labels for the same 440 rows; `audits/` holds the sampling templates; `pending_gpu_or_human_tasks.md` lists what is still to do |
| `gpu_bundle/` | GPU experiments G1-G7. G1, G3, G4, G5 and G6 were run by the author on 18 December 2026 (results in `revision_outputs/gpu_v5/`); G2 and G7 were not run |
| `survey/` | Protocol, screening records, corpus, LaTeX paper |

## IP&M revision: CPU-only analyses (Major Comments M1-M8, M12)

Run after `./reproduce.sh` (which writes the frames and the out-of-fold learned-gate file they read):

```bash
bash revision_scripts/ipm_cpu_revision.sh [manuscript/SEARCHCAL_manuscript_IPM_v4.docx] [B=1000]
```

Everything comes from the released per-question runs; no model is run. The reference audit needs network access
to api.crossref.org and arxiv.org. Outputs: CSV and Markdown tables in `revision_outputs/tables/`, 300-dpi PNG
and PDF figures in `revision_outputs/figures/`, `revision_outputs/cpu_revision_summary.json`, and
`revision_outputs/MANIFEST.md`, which maps every file to the table or section it updates. The last step writes
`searchcal_cpu_revision_bundle.zip` in the repository root (not tracked).

| Script | Comment | What it computes |
|---|---|---|
| `ipm_m1_strict_metrics.py` | M1 | Leaderboard, HR/RH and fresh-question deltas under cover, word-boundary, EM and F1; blind annotation workbook |
| `ipm_m2_m3_agents.py` | M2, M3 | RL agents vs IRCoT, prompted agent and Adaptive-RAG at matched calls; in-domain vs out-of-domain; K under the reader prompt |
| `ipm_m3_osr_vs_hiprag.py` | M3 | Our over-search rate against HiPRAG's step-level definition |
| `ipm_m4_m5_utility.py` | M4, M5 | (lambda, mu) utility grid with confident error; token cost; exact Remark 1 waterfall |
| `ipm_m6_noise.py` | M6 | Label/self-consistency sample overlap; F-vs-H AUROC within U; reliability ceiling of g+ |
| `ipm_m7_m8_fresh.py` | M7, M8 | Dataset-ID-only gate; rate-targeting thresholds; full-pipeline, question and dataset-cluster bootstraps; harmonised Holm families |
| `ipm_m12_docx_numbers.py`, `ipm_m12_reference_audit.py` | M12 | Manuscript table numbers against outputs; DOI/arXiv resolution and metadata of every reference |
| `ipm_human_audit_check.py` | M1 | Recomputes every count and kappa in `tables/human_audit_validation_summary.csv` from the two annotated sheets and the public judge labels |
| `ipm_build_summary.py`, `ipm_make_bundle.py` | all | Summary JSON, manifest, ZIP bundle |

## IP&M Round 2: CPU-only analyses

`bash revision_scripts/r2_cpu_round2.sh` (about 5 minutes on 2 cores; no GPU, no model call) writes `revision_outputs/tables/r2_*`,
`revision_outputs/figures/r2_refreshed/` (Figures 2, 3, 6 and 8 in the Okabe-Ito palette, 300-dpi PNG and PDF),
`revision_outputs/r2_cpu_summary.json` and `revision_outputs/R2_MANIFEST.md`, and builds `searchcal_cpu_round2_bundle.zip` (not tracked).

| Script | Comment | What it computes |
|---|---|---|
| `r2_m3_qpp_rules.py` | M3 | Retrieval-side features in the logs (no retrieval scores are saved; a passage-ID proxy is used), retrieve-iff-multi-hop rule, PopQA popularity gate |
| `r2_m4_per_dataset.py` | M4 | Per-dataset accuracy, calls and difference from always-retrieve for each gate, main and fresh, cover and whole-word |
| `r2_m2_noise.py` | M2 | AUROC against g+ after correcting the audited cover-match errors in a0 and a1 |
| `r2_m11_degradation.py` | M11 | Per-question call changes when the retriever is swapped or degraded |
| `r2_m13_tests_compute.py` | M13, minor, Q8 | McNemar and paired-bootstrap p next to t-tests (Tables 8, 9); logged tokens; FLARE and DRAGIN-lite settings |
| `r2_m1_wb_vs_cover.py` | M1 | Tables 6, 9 and 11 under whole-word vs cover match |
| `r2_figures.py`, `r2_build.py` | presentation | Refreshed figures; summary, manifest, ZIP |

## IP&M Round 3: CPU controls and the RunPod GPU kit

Part A (CPU, no model call; outputs `revision_outputs/tables/r3_*`, `revision_outputs/r3_cpu_summary.json`):

| Script | Comment | What it computes |
|---|---|---|
| `r3_m2_within_dataset_auroc.py` | M2 / Q1 | Pooled vs macro within-dataset AUROC for positive gain, 7 raw signals and 4 learned gates, main and fresh |
| `r3_m3_learned_vs_datasetid.py` | M3 / Q2 | Learned gates minus dataset-ID-only gates on fresh questions, paired bootstrap CI and McNemar, natural and matched call rates |
| `r3_m7_threshold_stability.py` | M7 / Q4 | 200 bootstrap refits per reader of the four frozen gates: spread of threshold, CV and fresh call rates |
| `r3_m1_m11_availability.py` | M1 / Q6, M11 | Whole-word-primary Tables 6, 9, 11; which inputs are archived (no label sample texts, no E3 passage texts) |
| `r3_summary.py` | all | `r3_cpu_summary.json` |

Part B: `runpod_gpu_kit/` holds four GPU jobs (QPP retrieval scores and E3 gold-in-top-k; disjoint 8+8 closed-book
samples with texts; agent direct-answer and BM25 controls; per-question latency) with `run_all_gpu.sh`,
`package_outputs.sh` and a CPU dry run (`SC_MOCK=1`). `python revision_scripts/r3_build_runpod_kit.py .` fills its
`data/`, copies `src/wts` in and writes `searchcal_runpod_gpu_kit.zip` (not tracked). See `runpod_gpu_kit/RUNPOD_README.md`.

### TACL revision, Round 4 (CPU results and GPU kit r4)

`revision_outputs/TACL_R4_RESULTS.md` reports the nine experiments of the TACL revision plan.
`revision_scripts/r4_cpu_tacl.py` ran the CPU ones (D-feature ablation, QPP gates against dataset-ID and matched
random gates, five-seed refits, whole-word gain labels for every signal, closed-book accuracy of all seven agents) into
`revision_outputs/tables/r4_*` and `revision_outputs/r4_cpu_summary.json`. The GPU ones (repeated retrieval answers,
exact-index gain labels, a judged 600-question subsample, agents with no call allowed, a tuned FLARE / DRAGIN-lite
sweep, and optionally R1-Searcher on its own stack) are jobs 05-09 of `runpod_gpu_kit/` (kit `r4-1`, built by
`revision_scripts/r4_build_kit_data.py` and `r4_build_runpod_kit.py`); `revision_scripts/r4_gpu_ingest.py` turns the
returned `runpod_gpu_outputs_r4.zip` into `revision_outputs/tables/r4g_*`. `revision_outputs/r4_human200_annotation_sheet.xlsx`
is an optional blind sheet for a second human pass on 200 of the 600 judged questions.
The GPU jobs 05-08 have run (one A100, 7.5 GPU-hours logged; job 09 not run): their outputs are in
`revision_outputs/runpod_r4/` (every file matches `runpod_manifest.json`), read by `r4_gpu_ingest.py` and
`r4_sweep_followup.py` into `revision_outputs/tables/r4g_*` and `revision_outputs/r4_gpu_summary.json`.

### Round 3 GPU results (RunPod, 1 x A100-SXM4-80GB, 0.91 GPU-hours logged)

`revision_outputs/runpod_r3/` holds the unpacked `runpod_gpu_outputs.zip` (kit r3-1, built from commit 4863314; every
file matches `runpod_manifest.json`, which was rebuilt off-pod from the pod's final backup). 
`python revision_scripts/r3_gpu_ingest.py revision_outputs .repro_work/runs .repro_work/gpu/raw_g6_heldout/heldout`
writes `revision_outputs/tables/r3g_*` and `revision_outputs/r3_gpu_summary.json`:
provenance checks, retrieval-score (QPP) gates, gold-in-top-k for the retriever runs, disjoint self-consistency,
whole-word-rebuilt K/A/U labels with HR(theta) and OSR/USR/RH, agent direct-answer and BM25 controls, latency, compute.

## Correctness audit: LLM judge and two blind human annotators

The 440 audited rows (S1: 180 harmful flips; S2: 200 string-match disagreements; S3: 60 gold-removed answers) were
first labelled by an LLM judge (Claude Opus 5.5, `revision_outputs/audits_judged/`). The author then had two human
annotators, A and B, label all 440 rows in copies of the blind workbook
`revision_outputs/SEARCHCAL_Human_Annotation_Sheet_FILLED_BLIND.xlsx`, which has no judge column; their sheets
are in `revision_outputs/audits_human/`. Agreement (`revision_outputs/tables/human_audit_validation_summary.csv`):

| Sample | A vs B | Human vs LLM judge |
|---|---|---|
| S1 harmful flips (5 classes) | 174/180, kappa 0.914 [0.833, 0.971] | A 0.732, B 0.752 (binary true harm: 0.836, 0.883) |
| S2 match disagreements (YES/NO/UNSURE) | 197/200, kappa 0.960 [0.908, 1.000] | A 0.836, B 0.825 |
| S3 gold in retrieved passages (YES/NO) | 60/60, kappa 1.000 | not compared (the judge also used ABSTAIN/UNSURE) |

`python revision_scripts/ipm_human_audit_check.py` checks that both sheets hold the same rows and item cells as the
blind workbook and recomputes all 14 counts and kappas (14/14 reproduce; bootstrap CI ends within 0.01). It also
reports that the two annotators' free-text notes are word-for-word identical on 62 of 440 rows (6 of the 258 notes
of eight or more words). The judge key `revision_outputs/audit_key_private.csv` is local and gitignored; the same
labels are public in `audits_judged/`.

## Literature screening, as executed

| Screener | Who | Records | Where |
|---|---|---|---|
| 1 | Automation tool: Qwen2.5-32B-Instruct-AWQ | 3,032 | `archive/llm_screening_raw/` (never relabelled as human) |
| 2 | The author, the only human screener | 1,329 | `survey/data/screen/human_screener_2.csv` |

Of 4,973 records identified, 3,136 remained after deduplication; 38 fell outside the date window, so 3,098 were
screened in the window (1,313 by the author, the other 1,785 by the automation tool alone, which excluded them
without human review); 676 were retained (358 by the author) and the coded corpus is 179 papers; human-tool agreement on the blind sample is binary
kappa 0.43 (95% CI 0.33-0.52, n = 607); 519 new candidates await full-text assessment. There is no
second human screener. An earlier third screener and everything that depended on it were withdrawn
(`survey/protocol/PROTOCOL.md`, amendment A10). Details: `survey/README.md`.

## Licences and citation

Code: MIT (`LICENSE`). Data: CC BY 4.0, except records derived from OverSearchQA, which keep their
CC BY-NC-ND 4.0 terms (`DATA_LICENSE.md`). To cite the code and data, see `CITATION.cff`.

## The core idea: necessity labels

For every reader model and question we sample 8 closed-book answers. A question is *known* if at
least 6 are correct and *unknown* if at most 2 are. Questions with 3-5 correct samples are *ambiguous* (label `uncertain`) and are left out of the
over-search and under-search denominators. Samples use temperature 1.0 and cover match. That turns search behaviour into measurable errors:

| metric | definition |
|---|---|
| over-search | share of *known* questions on which the method searched |
| under-search | share of *unknown* questions answered without searching |
| harm rate (`harm_rate`) | among questions whose *greedy* closed-book answer is correct **and** on which the method searched, the share answered wrongly; the paper reports HR(theta) and RH(pi) separately |
| calls/q, tokens per correct | cost |
| frontier AUC | area under the accuracy-vs-calls Pareto frontier (gates contribute whole curves) |
| abstention P/R/F1 | on OverSearchQA questions that should be abstained on |

## Methods

| family (taxonomy) | methods | source |
|---|---|---|
| floors / ceilings | closed-book, single-shot RAG, IRCoT | prompted |
| query-level gates (A1, B1-B4) | mean log-prob, min-prob, entropy, verbalized confidence, SKR-style "need to search?", self-consistency, hidden-state probe, PopQA popularity, oracle, random | derived post hoc from cached runs, thresholds cross-fitted |
| router (A1, B1) | Adaptive-RAG-style complexity classifier (A: no retrieval, B: single, C: IRCoT) | cross-fitted |
| step-level triggers (A2) | FLARE, DRAGIN-lite | prompted |
| SFT (C2) | Self-RAG 7B (threshold swept post hoc) | `selfrag/selfrag_llama2_7b` |
| RL search agents (A3, C4) | Search-R1, ZeroSearch, StepSearch, HiPRAG, R1-Searcher, ReSearch, ASearcher | released 7B checkpoints, each with its own prompt/tags/top-k |
| untrained control | Search-R1 prompt on the base instruct model | isolates what RL changed |

Prompts, stop strings and doc formats for every agent were copied from the official repos
(file paths are listed at the top of `src/wts/methods/agents.py`). Deliberate deviations, the same for
every method: greedy decoding, one shared retriever (Search-R1's own e5-base-v2 vectors over Wikipedia-2018, served
by an IVF-PQ index whose candidates are re-scored with the exact vectors),
and ASearcher's URL-access tool returning no results. The ZeroSearch prompt is unverified; notebook 04
checks it before the full run.

## Experiments and notebooks

| notebook | experiment | GPU | rough cost |
|---|---|---|---|
| 00 | setup + smoke test (mock model, then a 0.5B model) | T4 | 10 min |
| 01 | e5 index built from Search-R1's released e5 vectors (no encoding) + exact re-ranking + BM25 | A100 / L4 (needs ~100 GB disk) | ~1 h once |
| 02 | necessity labels for every reader, probe scores | A100 / L4 | 5-10 min per model |
| 03 | E1: prompted and training-free methods, Self-RAG | A100 / L4 | 1-2 h per reader |
| 04 | E1: seven RL search agents | A100 / L4 | 0.5-1.5 h per agent |
| 05 | E1 leaderboard, Pareto frontiers, E2 over/under-search, PopQA buckets, bootstrap tests, judge validation | T4 / CPU | minutes |
| 06 | E3: retriever robustness (BM25, hybrid, e5, noisy e5) | A100 / L4 | ~6 h |
| 07 | E4: hard search budgets 0/1/2/4 | A100 / L4 | ~5 h |
| 08 | E5: OverSearchQA + evidence removal | A100 / L4 | ~3 h |
| 09 | E6: transfer to tool calling (When2Call, BFCL irrelevance) | L4 | ~1 h |
| 10 | E7 (optional): small GRPO run, EM reward vs efficiency reward | A100 | 3-6 h per run |
| 11 | LaTeX tables and figures, pushed back to the repo | T4 / CPU | minutes |

Total for E1-E6 is roughly 80-150 GPU-hours, mostly A100/L4. All runs write to Google Drive and resume after
a disconnect. On a T4, 7-8B models do not fit in fp16 with vLLM; use `configs/e1_small_t4.yaml` (3B checkpoints)
and report it as a separate table.

### Before the first run (Colab secrets)
* `GH_TOKEN`: only if you want notebook 11 to push results back (the repository is public, so cloning needs no token).
* `HF_TOKEN`: needed for `meta-llama/Llama-3.1-8B-Instruct` (accept its license on Hugging Face first).

## Layout
```
src/wts/            data.py retrieval.py llm.py labels.py metrics.py routers.py analysis.py runner.py
                    tools_eval.py judge.py methods/{baselines,active,selfrag,agents}.py rl/grpo_mini.py
configs/            e1_main, e1_small_t4, e3_retrievers, e4_budget, e5_missing, smoke
notebooks/          00-11 (generated by scripts/make_notebooks.py; edit the script, not the .ipynb)
tests/              mock-model tests for every method, the runner and the analysis
survey/             review protocol, screening records and tools, corpus (179 coded papers), LaTeX paper
archive/            model-generated screening output, provenance only
manuscript/         the submitted IP&M manuscript (.docx)
```

## Local development
```
pip install -e ".[dev]"
pytest -q
python scripts/make_notebooks.py   # regenerate notebooks after editing the script
```
