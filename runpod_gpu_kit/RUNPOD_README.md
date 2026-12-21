# SEARCHCAL RunPod GPU kit (r4: TACL revision)

**Round 4 (this kit, `r4-1`)** adds five jobs for the TACL revision. Run them with `bash run_all_gpu.sh` (jobs 05-08;
job 09 is optional) and bring back **`runpod_gpu_outputs_r4.zip`**. Setup is the same as Round 3 (section 2 below):
the same pod, volume and data. If you kept the Round 3 volume, skip straight to `bash run_all_gpu.sh`.

| Job | Script | TACL item | What it produces | Est. A100 time |
|---|---|---|---|---|
| 05 | `05_rag_draws.py` | A1, A3 | Both readers, 3,000 main + 3,000 fresh questions, single-retrieval prompt: on the archived top-5 passages one greedy answer (drift check) and **8 answers at T = 1** (p1); on the **exact-index** top-5 one greedy answer (`--exact-draws` adds 8 samples). Every text saved with cover and whole-word scores. | 0.5-1 h |
| 06 | `06_judge_subsample.py` | A2 | Fixed-rubric judge (open weights, default `Qwen/Qwen2.5-72B-Instruct-AWQ`, `SC_JUDGE` to change) on (i) 529 human-labelled audit answers, to validate it, and (ii) the 600-question subsample: a0, a1, the 8 closed-book samples of set A and (after job 05) a1 on the exact index, both readers. | 0.5-1 h (incl. a ~40 GB download) |
| 07 | `07_agents_budget0.py` | A4 | All seven RL checkpoints with their own protocol and **no search call allowed** (B = 0, the E4 cap mechanism) on the 3,000 main questions. | 1-1.5 h (mostly downloads) |
| 08 | `08_flare_dragin_sweep.py` | A6 | FLARE theta 0.1-0.9 and DRAGIN-lite theta 0.5-2.5 (nine each) on the 3,000 main questions, both readers; theta frozen by U = acc - 0.1 calls; the frozen theta once on the 3,000 fresh questions. | 4-8 h |
| 09 | `09_build_r1searcher_native_index.py` | A5 (optional) | Builds R1-Searcher's own stack (BGE-large-en-v1.5 over the 2019 KILT Wikipedia, 100-word passages, IVF-PQ) and runs R1-Searcher on it and on the shared E5 stack for the 600 subset questions (via job 03). Needs ~250 GB free in `SC_DATA`. | 4-8 h |

Default run (05-08): about **7-11 A100-hours**. Order matters only for 06, which picks up job 05's exact-index
answers if they exist. Every job is resumable; a finished job leaves `outputs/.done_<job>`.

Notes on Round 4:
* **Judge.** The judge is an open-weights model so the labels can be reproduced. Its agreement with the two human
  annotators on the 529 audit answers they agree on is reported first, so a reader can weigh the judged AUROCs.
  The rubric is in `06_judge_subsample.py`.
* **Human annotation (optional).** `data/r4/human200_ids.json` lists 200 of the 600 questions, stratified by
  dataset, for a second human pass; the blind sheet is `revision_outputs/r4_human200_annotation_sheet.xlsx` in the
  repository (no pod needed).
* **R1-Searcher native stack (job 09).** The KILT knowledge source is split into passages of at most 100 words with
  the page title; R1-Searcher's exact passage splitting may differ, so the result is "R1-Searcher on a BGE-large +
  KILT-2019 stack", reported as such. StepSearch needs no native run: it was trained on a MuSiQue-derived corpus but
  evaluated on E5 + Wikipedia-2018, which is the shared stack already used.
* **Mock dry run.** `SC_MOCK=1 bash run_all_gpu.sh 05 06 07 08 09` runs every code path on CPU in about 3 minutes
  (numbers meaningless). The repository's `revision_scripts/r4_gpu_ingest.py` reads the returned ZIP.

---

# Round 3 jobs (01-04, already run; kept for reference)

Four GPU jobs answer the review points the CPU analyses cannot. The kit is self-contained: it carries the paper's
question sets, the `wts` package that produced the original runs (same prompts, retriever and agent wrappers), and
a packager. You bring back one file, `runpod_gpu_outputs.zip` (a few MB to tens of MB).

| Job | Script | Review point | What it produces |
|---|---|---|---|
| 01 | `01_qpp_retrieval_scores.py` | M3 / Q5, M11 | Exact e5 scores and QPP features (top-1, margin, NQC, WIG, gold-in-top-k) for the 3,000 main + 3,000 fresh questions; gold-in-top-k for every saved E3 search call. No reader LLM. |
| 02 | `02_disjoint_self_consistency.py` | M2 / Q3, M1 / Q6 | 16 closed-book samples per question at T = 1 for both readers on the 3,000 main questions, saved as text in two disjoint sets of 8 (set A: K/A/U labels under cover and whole-word match; set B: self-consistency). |
| 03 | `03_native_retriever_and_direct_prompt.py` | M5 / Q8 | ReSearch, R1-Searcher, StepSearch on 600 main questions (100 per dataset): E1 setting re-run, direct-answer-permitting prompt, BM25 stack (and R1-Searcher's native stack if you build it). |
| 04 | `04_latency_benchmark.py` | M4 / M13 | Wall-clock ms per question (draft / retrieval / generation) on 200 questions for closed book, always retrieve, mean-logprob gate, learned necessity gate, IRCoT, FLARE and Search-R1. |

Every job appends exact wall-clock time, GPU model and GPU-hours to `timing_log.json`.

## 1. Pod

* **GPU:** 1 x A100 80 GB recommended. L40S 48 GB or RTX A6000 48 GB also work; on a 24 GB card job 01 needs `--qbatch 512 --chunk 250000`, and the 7-8B models run but with less KV cache.
* **Image:** a RunPod PyTorch image with CUDA 12.x and Python 3.10-3.12.
* **Disk:** a network volume of **300 GB** mounted at `/workspace`:
  * e5 vectors `e5_Flat.index`: 64.6 GB (about 100 GB while its two parts are joined);
  * corpus `wiki-18.jsonl`: about 14 GB;
  * IVF-PQ index: about 1.5 GB;
  * Pyserini BM25 index (`wikipedia-dpr-100w`, downloaded on first use);
  * six 7-8B checkpoints, about 15 GB each. The scripts delete a finished model's weights when free disk falls below 80 GB.
* **RAM and CPU:** 64 GB RAM or more and 16 vCPUs or more. Building the IVF-PQ index and BM25 run on CPU.

## 2. Setup (once; resumable)

```bash
cd /workspace && unzip searchcal_runpod_gpu_kit.zip && cd runpod_gpu_kit
export SC_DATA=/workspace/sc_data HF_HOME=/workspace/hf HF_TOKEN=hf_xxx   # Llama-3.1-8B-Instruct is gated: accept its licence on Hugging Face first
bash setup_pod.sh
```

`setup_pod.sh` does six things:

1. Installs Java 21 (needed by Pyserini) and `requirements_gpu.txt`.
2. Downloads Search-R1's exact e5-base-v2 vectors (`PeterJinGo/wiki-18-e5-index`, `part_aa` + `part_ab` joined into `e5_Flat.index`).
3. Downloads the Wikipedia-2018 corpus (`PeterJinGo/wiki-18-corpus`, `wiki-18.jsonl.gz`, unzipped).
4. Builds the byte offsets for the corpus.
5. Builds the IVF-PQ index the paper's runs used (`IVF16384,PQ64x8` from the exact vectors, same function and seed: `wts.retrieval.build_ivfpq_from_flat`, about 30-60 min on CPU).
6. Fetches Pyserini's prebuilt BM25 index, then runs `preflight.py`.

Re-running it skips finished steps.

**Check the code first, without a GPU (30 seconds):**

```bash
SC_MOCK=1 bash run_all_gpu.sh      # tiny fake corpus + mock LLM; writes outputs_mock/ and runpod_gpu_outputs_mock.zip
```

## 3. Run

```bash
bash run_all_gpu.sh            # jobs 01-04 in order, then package_outputs.sh
bash run_all_gpu.sh 02 04      # only some jobs (packages at the end)
python 03_native_retriever_and_direct_prompt.py --agents research --arms e5_direct   # one piece by hand
```

* **Resume:** finished jobs leave `outputs/.done_<job>`. Job 01's GPU scan checkpoints to `work/qpp_scan.pt`. Jobs 02-03 append finished questions to `work/` and skip them on restart. Finished output files are never redone. After a crash or a pod restart, run the same command again.
* **Isolation:** each model runs in its own process, because vLLM does not return GPU memory within one process.
* **Logs:** `logs/<job>.log`.

Rough GPU time (estimates, not measurements; job 01 is bounded by disk read speed):

| Job | Estimate |
|---|---|
| 01 | 15-40 min, plus 10-20 min for the E3 lookups |
| 02 | 10-30 min per reader |
| 03 | 1-3 h for three agents x three arms x 600 questions |
| 04 | 30-90 min |

## 4. What each job does exactly

**01 (no reader LLM).**
* **Encoding:** e5-base-v2 with the `"query: "` prefix and normalised embeddings (inner product = cosine), exactly as the paper.
* **Search:** the GPU scans all 21,015,324 vectors once in fp16 chunks and keeps the top 100 per question; these are re-scored exactly in fp32.
* **QPP features:**
  * top-1 and top-2 scores, and the top-1 minus top-2 margin;
  * mean and SD of the top-10 and top-100 scores;
  * corpus score (question vector · mean passage vector);
  * NQC = SD(top-100) / |corpus score|;
  * WIG-style mean(top-k) − corpus score, for k = 5 and 10.
* **Gold-in-top-k** (k = 1, 3, 5, 10): whether a normalised gold answer is a substring of a passage's title + text (the gold-removed retriever's test).
* **Drift check:** the top-5 overlap with the IDs the original IVF-PQ run retrieved.
* **E3 part:** looks up all 119,252 saved E3 search calls; E5 IDs in `wiki-18.jsonl` (the row offset is verified first), BM25 IDs in Pyserini.

**02.**
* **Prompt and sampling:** the prompt of `wts.labels.necessity_labels` (system prompt + closed-book prompt), 32 tokens, stop at newline, T = 1, top-p 1, n = 16, a seed different from the original labels.
* **Sets A and B:** samples 1-8 form set A and 9-16 set B; every sample's text is saved with its cover and whole-word correctness.
* **Greedy:** one greedy answer per question checks drift against the archived greedy answers.
* **Why 16 rather than 8:** with 8 new samples, the labels and the self-consistency signal could only be disjoint under cover match (old labels vs new samples). With 8 + 8, both cover-match and whole-word labels have a disjoint self-consistency signal. Each output row holds both sets.

**03.** Agents run with their released checkpoints and the paper's protocol (`wts/methods/agents.py`: prompt, stop strings, top-k, max turns, greedy decoding).

| Arm | Retrieval | Prompt |
|---|---|---|
| `e5_baseline` | E5 over Wikipedia-2018, IVF-PQ nprobe 256 + exact re-rank of the top k x 50 (the E1 setting) | original |
| `e5_direct` | same | original + "(You may answer directly, without searching, if you are confident you already know the answer.)" appended to the question |
| `bm25` | BM25 over the same DPR Wikipedia passages, Pyserini prebuilt `wikipedia-dpr-100w` | original |
| `native` (R1-Searcher only) | its training stack; you must build it, see below | original |

Each agent's native stack, as published:

| Agent | Native stack | Status here |
|---|---|---|
| ReSearch | E5-base-v2, Wikipedia Dec. 2018, top 5 (ReSearch paper, arXiv 2503.19470) | `e5_baseline` is its native stack |
| StepSearch | Search-R1's E5 stack | `e5_baseline` is its native stack |
| R1-Searcher | KILT Wikipedia (2019, 29M 100-word passages) with BGE-large-en-v1.5 | No public prebuilt index exists. To include it, build a faiss index over the KILT passages with BGE-large-en-v1.5 (several GPU-hours), write the corpus as `{"id", "contents": "\"Title\"\ntext"}` lines, and pass `--r1-native-index IDX --r1-native-corpus CORPUS` (or set `R1_NATIVE_INDEX` / `R1_NATIVE_CORPUS`). The BGE query instruction replaces e5's prefix automatically. Without it, the `native` arm is skipped and BM25 is the alternative stack. |

**04.** Each question runs alone (batch size 1) after 3 untimed warm-up questions.
* **Timing buckets:** every LLM call is timed as "draft" (the closed-book pass a gate makes before deciding) or "generation"; every search call (query encoding + IVF-PQ search + exact re-rank + passage fetch) as "retrieval"; the rest is "other".
* **Mean-logprob gate:** decides live with the paper's frozen threshold (`data/gate_params.json`).
* **Learned necessity gate:** pays for its real feature calls (draft + verbal-confidence prompt + need-search prompt), plus one prefill pass standing in for the hidden-state probe. Its retrieve/skip decision is the released cross-validated decision for that question (`data/latency200_decisions.json`). The sklearn model itself takes microseconds on CPU.

## 5. Bring back exactly this file: `runpod_gpu_outputs.zip` (Round 4: `runpod_gpu_outputs_r4.zip`)

`package_outputs.sh` (run automatically at the end) zips only these. With the `native` arm, `outputs/agent_controls/r1searcher__native.jsonl.gz` is added.

```
outputs/qpp_scores/main_e5_scores.jsonl.gz        3,000 rows
outputs/qpp_scores/fresh_e5_scores.jsonl.gz       3,000 rows
outputs/qpp_scores/e3_gold_in_topk.jsonl.gz       56,000 rows (one per system x retriever x question)
outputs/disjoint_sc/qwen_main_8samples.jsonl.gz   3,000 rows (set A + set B, 8 samples each)
outputs/disjoint_sc/llama_main_8samples.jsonl.gz  3,000 rows
outputs/agent_controls/research__e5_baseline.jsonl.gz     600 rows each
outputs/agent_controls/research__e5_direct.jsonl.gz
outputs/agent_controls/research__bm25.jsonl.gz
outputs/agent_controls/r1searcher__e5_baseline.jsonl.gz
outputs/agent_controls/r1searcher__e5_direct.jsonl.gz
outputs/agent_controls/r1searcher__bm25.jsonl.gz
outputs/agent_controls/stepsearch__e5_baseline.jsonl.gz
outputs/agent_controls/stepsearch__e5_direct.jsonl.gz
outputs/agent_controls/stepsearch__bm25.jsonl.gz
outputs/latency/latency_summary.csv               one row per policy
outputs/latency/latency_per_question.csv          1,400 rows (7 policies x 200)
outputs/latency/_per_question_qwen.csv            partial files the summary is built from
outputs/latency/_per_question_searchr1.csv
timing_log.json                                   wall clock, GPU model and GPU-hours per job
runpod_manifest.json                              every file's size, rows and SHA-256; jobs done; library versions
```

No model weights, index, corpus or scratch files are included.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `preflight` FAIL: HF_TOKEN | Export a token whose account has accepted the Llama-3.1 licence. |
| Pyserini / Java error | `java -version` must show 21; rerun `setup_pod.sh`. |
| CUDA out of memory in 01 | `python 01_qpp_retrieval_scores.py --qbatch 512 --chunk 250000`. |
| vLLM out of memory in 03/04 | lower `gpu_mem` in `load_llm(...)` calls (0.75 default) or use the 80 GB card. |
| A job failed midway | rerun the same command; finished work is kept. |
