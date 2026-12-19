# Survey: Know When to Search

Systematic review + paper sources for **"Know When to Search: A Survey and Benchmark of
Search Calibration in Language Models"** (benchmark: SEARCHCAL)
(author: Bhaskar Gurram, ORCID 0009-0005-2947-102X).

This folder holds the *survey* half of the project: the protocol, the literature
pipeline, the corpus and the LaTeX paper. The benchmark code (`src/`), Colab
notebooks (`notebooks/`) and tests (`tests/`) live at the repository root.

```
survey/
  protocol/
    PROTOCOL.md          # PRISMA-2020 review protocol (RQs, criteria, sources, queries,
                         #   dedupe, snowballing stop rule, kappa, extraction, quality checklist)
    queries.json         # machine-readable query blocks + anchors (read by the tools)
  corpus/
    corpus_seed.csv      # 179-paper starter corpus (categories T1..T7)
    extraction_schema.yaml   # per-paper extraction fields (axes A-D, failure modes, setup, ...)
    awesome_seed.md      # paper list generated from the seed (category grouping)
  tools/                 # Python 3.10+, stdlib + requests + pandas (+ matplotlib for figures)
    search_arxiv.py      # arXiv API search with protocol blocks, 3 s politeness, date filter
    search_s2.py         # Semantic Scholar bulk search + citation/reference snowballing
    merge_dedupe.py      # merge sources; dedupe by arXiv id / DOI / normalized title; in_seed flag
    kappa.py             # blind 20% sample for human labels; Cohen's kappa + bootstrap CI
    screening_summary.py # reconciles the screening records, recomputes PRISMA counts and kappa, draws the flow
    prisma_counts.py     # PRISMA 2020 counts (JSON) + flow diagram (PDF/PNG)
    corpus_stats.py      # papers/year x category; taxonomy coverage heatmaps (gaps hatched)
    make_awesome_list.py # README-style awesome list grouped by taxonomy
    _common.py           # shared schema, normalisers, taxonomy codes, boolean query matcher
  data/screen/
    human_screener_2.csv     # title/abstract labels of the only human screener (the author), 1,349 rows
    blind_sample_v2.csv      # the 615-record blind sample (seed 13), as drawn
    merged_v2.csv            # deduplicated record pool (+ .counts.json)
    corrections.csv          # 40 residual duplicates and code fixes found in audit
    new_published_records.csv  # 104 records from the ACL Anthology and OpenAlex
    derived/                 # written by tools/screening_summary.py (status per record, summary, kappa)
  figures/
    seed_provisional/    # figures from the seed corpus with keyword-INFERRED axes (not data)
  paper/                 # LaTeX (see paper/README.md)
```

Install: `pip install requests pandas matplotlib` (all are preinstalled on Colab).
Every tool has `--help`. Run commands from `survey/`.

## Screening records (title and abstract)

| Screener | Who | Records | File |
|---|---|---|---|
| 1 | Automation tool: Qwen2.5-32B-Instruct-AWQ, temperature 0, prompt `screen-v1.0` | 3,032 | quarantined in `../archive/llm_screening_raw/` (see its README) |
| 2 | The author (human) | 1,329 | `data/screen/human_screener_2.csv` |

There is no separate human export for a Screener 1 pass, so the human screening is
single-human and unverified: no second human screened and no inter-human agreement exists.
1,785 records were excluded by the automation tool without human review; the flow diagram
shows them as such. The author's agreement with the automation tool on the blind sample is
binary kappa 0.43 (95% CI 0.33-0.52, n = 607). Model output is never copied into the human file.

Recompute every count, the kappa and the flow diagram:

```bash
python tools/screening_summary.py --figure paper/figures/search_flow
```

The 519 retained records outside the curated corpus have not been assessed in full text
(PROTOCOL.md, A5 and A10). An earlier third screener, its update search and an LLM full-text
check were withdrawn (A10); the full-text check output is kept in `../archive/llm_fulltext_check/`.

## Corpus note

Two coded-corpus papers were withdrawn from arXiv after the corpus was frozen:
Lu et al. 2025, CCSK (arXiv 2504.10498, withdrawn by its authors), and Mishra et al. 2026,
a survey (arXiv 2603.07379, withdrawn by arXiv's moderators for not meeting its research
content quality standards). Both stay in the frozen 179-paper corpus, so the taxonomy counts
are unchanged. The IP&M manuscript no longer cites the survey; the LaTeX preprint marks CCSK
as withdrawn where it is cited.

## Licence

Code: MIT (`/LICENSE`). Derived data and annotations: CC BY 4.0 (`/DATA_LICENSE.md`).
Source datasets keep their own licences (see the datasheet appendix).

## End-to-end workflow

### 0. Freeze the protocol
Fill `FREEZE_DATE` in `protocol/PROTOCOL.md` and `protocol/queries.json`, commit, and
record the commit hash (this is the registration record). Later changes go into the
amendment table in PROTOCOL.md section 12.

### 1. Identification (searches)
```bash
F=2026-12-15   # freeze date
python tools/search_arxiv.py --date-to $F -o data/raw/arxiv_$F.csv
python tools/search_arxiv.py --dry-run          # just print the exact queries
export S2_API_KEY=...                            # optional, recommended
python tools/search_s2.py search --year 2022-2026 -o data/raw/s2_$F.csv
python tools/search_s2.py snowball --direction both --prefilter \
       --known data/raw/arxiv_$F.csv data/raw/s2_$F.csv corpus/corpus_seed.csv \
       -o data/raw/snowball_r1_$F.csv
```
ACL Anthology / OpenReview / DBLP exports (PROTOCOL.md sections 4.3-4.5) only need to be
saved as CSVs with at least `id,title,abstract,date,url` to join the merge step.
`_common.protocol_filter()` applies exactly the protocol's boolean blocks to such dumps.

### 2. Merge and dedupe
```bash
python tools/merge_dedupe.py arxiv=data/raw/arxiv_$F.csv s2=data/raw/s2_$F.csv \
       snowball_r1=data/raw/snowball_r1_$F.csv --add-seed -o data/merged.csv
# -> data/merged.csv + data/merged.csv.counts.json (per-source counts, duplicates)
```
Name sources `seed`, `snowball*` or `manual*` so PRISMA puts them under "other methods".

### 3. Kappa sample first (blind), then LLM screening
```bash
python tools/kappa.py sample data/merged.csv -o data/kappa_sample_human.csv --stratify sources
#   -> label human_label (include/maybe/exclude) BEFORE looking at LLM output
# LLM second screener, e.g. local vLLM on Colab:
#   python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --port 8000 &
export LLM_BASE_URL=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct LLM_API_KEY=EMPTY
python ../archive/llm_screening_raw/screen_llm.py data/merged.csv -o data/screen_llm.csv --workers 16 --json-mode
python tools/kappa.py score data/kappa_sample_human.csv data/screen_llm.csv -o data/kappa.json
```
The screener script is kept with its output in `../archive/llm_screening_raw/`. It caches every response in `data/screen_llm.csv.cache.jsonl`. Re-running
resumes and retries failures. Changing the prompt or model re-screens only what changed.
`--print-prompt` shows the exact prompt and its hash, which the paper should cite.

### 4. Human screening and reconciliation
The human screens all records (title/abstract). Create `data/screening_final.csv` with
`id, final_label, final_exclusion_code` (LLM `include` vs human `exclude` disagreements are
re-read; the LLM never decides alone). Snowball again from the included set
(`search_s2.py snowball --seeds-csv data/included_r1.csv --known data/merged.csv ...`) until a
round adds < 5% new included papers.

### 5. Full text and extraction
Fill `corpus/corpus_extracted.csv` following `corpus/extraction_schema.yaml`
(`decision`, `exclusion_reason`, `axis_A..axis_D`, failure modes, setup, cost metrics,
quality items). Every cell must be human-verified.

### 6. Figures, counts, paper list
```bash
python tools/prisma_counts.py --counts data/merged.csv.counts.json --merged data/merged.csv \
       --screening data/screening_final.csv --fulltext corpus/corpus_extracted.csv \
       --date-from 2022-01-01 --date-to $F -o figures/prisma
python tools/corpus_stats.py corpus/corpus_extracted.csv --only-included --pairs A:C A:B A:D --outdir figures
python tools/make_awesome_list.py corpus/corpus_extracted.csv --only-included -o ../AWESOME.md
```
Then build the paper (`paper/README.md`).

## What has been tested

- All tools: `--help` works and the files compile (`python -m py_compile tools/*.py`).
- Offline end-to-end run on synthetic search results derived from the seed corpus:
  merge/dedupe (arXiv id, DOI and case/punctuation title variants collapse correctly;
  445 raw -> 225 unique), `screen_llm.py --backend mock` plus a real HTTP run against a fake
  OpenAI-compatible server (JSON in code fences, list-or-string fields, caching and resume),
  `kappa.py sample/score`, `prisma_counts.py` (JSON + diagram), `corpus_stats.py`
  and `make_awesome_list.py` on the 179-paper seed corpus.
- arXiv and Semantic Scholar parsers were tested on fixture responses. **Live API calls
  were not tested**: the build sandbox's proxy blocks export.arxiv.org and
  api.semanticscholar.org (HTTP 403). Run step 1 on Colab or locally.

## Caveats

- `figures/seed_provisional/` uses **keyword-inferred** axis codes (`corpus_stats.py
  --infer-axes`). They show what the figures look like and must not be reported as data.
- Anchor BibTeX entries have TODO authors (see `paper/README.md`).
