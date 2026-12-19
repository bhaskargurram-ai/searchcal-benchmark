# archive/

These files are kept for provenance only. Nothing here counts as human screening, and the
primary screening tables in `survey/data/screen/` never copy rows from here.

## `llm_screening_raw/`: Screener 1, an automation tool

| | |
|---|---|
| What | Title-and-abstract labels (`llm_label`, `llm_exclusion_code`, `llm_reason`, suggested taxonomy codes) produced by a language model |
| Model | `Qwen/Qwen2.5-32B-Instruct-AWQ`, served by vLLM, temperature 0 (column `llm_model`) |
| Prompt | `screen-v1.0/abebade36085` (column `prompt_version`), fixed in `screen_llm.py` in this folder |
| When | 10 December 2026 (`stage1_first_pool/`, 1,636 records) and 11 December 2026 (`stage1_v2/`, 3,072 records); see the `log.txt` in each folder |
| Who | No human. No human edited these labels. |
| Used for | `survey/tools/screening_summary.py` reads `stage1_v2/screen_llm.csv` to report (a) the 1,785 records that this tool excluded and no human reviewed and (b) its agreement with the human screener on the blind sample (binary kappa 0.43, n = 607) |

`stage1_first_pool/` also holds the first merged record pool (`merged.csv`, superseded by
`survey/data/screen/merged_v2.csv`) and the first blind-sample draw (`kappa_sample_human.csv`);
the `human_*` columns of that draw were never filled in.

`*.cache.jsonl` files are the raw model responses keyed by record, as written by `screen_llm.py`.

## `llm_fulltext_check/`: withdrawn full-text check (amendment A10)

| | |
|---|---|
| What | Include/exclude decisions on arXiv full texts with an evidence passage, made by a language model |
| Model | Not recorded |
| Input set | Chosen by the majority and single-screener tiers of a third screener that has been removed (PROTOCOL.md, A10). The `tier`, `l1`, `l2` and `score3` columns refer to that withdrawn rule. |
| Status | Withdrawn. Not used for any count in the manuscript. The 519 retained candidates outside the curated corpus are pending full-text assessment (`survey/data/screen/derived/screening_status.csv`). |
| `human_audit_sample.csv` | A blank template (210 rows) for a human audit of this check; no labels were entered |

## Checksums (SHA-256, first 16 hex digits)

```
56ae11e425d0bd9e  llm_screening_raw/stage1_v2/screen_llm.csv
63995a81ff665a54  llm_screening_raw/stage1_v2/screen_llm.csv.cache.jsonl
7b2bf2fbef2f4625  llm_screening_raw/stage1_first_pool/screen_llm.csv
651c95e6285369f2  llm_screening_raw/stage1_first_pool/screen_llm.csv.cache.jsonl
```
