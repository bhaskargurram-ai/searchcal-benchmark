#!/usr/bin/env python3
"""M3: compare our over-search rate with HiPRAG's published definition.

Ours (question level)   OSR = P[S = 1 | K]: share of known questions (>= 6 of 8 closed-book samples correct,
                        the checkpoint's own labels under the reader prompt) on which the policy searches at all.
HiPRAG (step level)     Wu et al., HiPRAG (arXiv 2510.07794, ICLR 2026), Sec. 3.2 and Eq. 2: a search step is an
                        over-search if the policy, given the step's sub-query alone as a standalone question and no
                        retrieval, produces an answer an external judge (gpt-4.1-mini) rates as equivalent to the step's
                        retrieval-backed output; OSR = over-search steps / all search steps over the test set.

HiPRAG's quantity needs the policy re-run on every sub-query and an LLM judge, which the released files do not
contain. This script computes, from the released runs, the quantities that bracket the two definitions:
  osr_question           ours;
  calls_on_K_share       step-weighted analogue of ours: search calls issued on known questions / all calls;
  redundant_q            question-level analogue of HiPRAG's test: among searched questions, the final answer equals
                         (after SQuAD normalisation) the checkpoint's own greedy closed-book answer;
  redundant_calls_share  the same, weighted by the number of calls (step-level denominator as in HiPRAG's Eq. 2).
Differences to keep in mind: HiPRAG judges each sub-query, we judge the whole question; HiPRAG uses a semantic
judge, we use exact normalised equality (so redundant_* is a lower bound of semantic equivalence; *_contains counts
the closed-book answer appearing as whole words inside the final answer, which matters for agents that answer in
sentences, such as HiPRAG); HiPRAG's
denominator counts steps, ours counts known questions.

usage: python ipm_m3_osr_vs_hiprag.py RUNS OUT_DIR
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

RUNS, OUT = sys.argv[1:3]
rows = []
for a in C.AGENTS + ["selfrag-7b"]:
    pol = C.AGENT_POLICY[a]
    per_ds = []
    for ds in C.DATASETS:
        run = {r["id"]: r for r in C.jl(os.path.join(RUNS, "e1", a, "e5", ds, pol + ".jsonl"))}
        lab = {r["id"]: r for r in C.jl(os.path.join(RUNS, "labels", a, ds + ".jsonl"))}
        ids = sorted(run)
        calls = np.array([float(run[i]["n_calls"]) for i in ids])
        K = np.array([lab[i]["n_correct"] >= 6 for i in ids])
        S = calls > 0
        same = np.array([C.norm(run[i].get("answer", "")) == C.norm(lab[i]["cb_greedy"]) and C.norm(lab[i]["cb_greedy"]) != ""
                         for i in ids])
        cont = np.array([C.norm(lab[i]["cb_greedy"]) != "" and (" " + C.norm(lab[i]["cb_greedy"]) + " ") in (" " + C.norm(run[i].get("answer", "")) + " ")
                         for i in ids])
        per_ds.append({"dataset": ds, "redundant_q_contains": cont[S].mean() if S.any() else np.nan,
                       "redundant_calls_share_contains": calls[S & cont].sum() / calls[S].sum() if calls[S].sum() else np.nan, "osr_question": S[K].mean() if K.any() else np.nan,
                       "calls_on_K_share": calls[K].sum() / calls.sum() if calls.sum() else np.nan,
                       "redundant_q": same[S].mean() if S.any() else np.nan,
                       "redundant_calls_share": calls[S & same].sum() / calls[S].sum() if calls[S].sum() else np.nan,
                       "redundant_q_on_K": same[S & K].mean() if (S & K).any() else np.nan,
                       "p_K": K.mean(), "calls_mean": calls.mean()})
    d = pd.DataFrame(per_ds)
    rows.append({"agent": C.AGENT_NAME[a], **{c: float(d[c].mean()) for c in d.columns if c != "dataset"}})
T = pd.DataFrame(rows)
T["note"] = ""
T.loc[T.agent == "HiPRAG", "note"] = ("HiPRAG reports a step-level over-search rate of 2.3% for its own 7B model on its "
                                      "own benchmarks (abstract of arXiv 2510.07794); not computable from these files")
C.save_table(T, os.path.join(OUT, "tables"), "m3_osr_vs_hiprag_definition")
defs = pd.DataFrame([
    {"quantity": "OSR (this paper)", "unit": "question", "numerator": "known questions with >= 1 search call",
     "denominator": "known questions (own checkpoint, 8 samples, reader prompt)", "judge": "string match of the 8 samples"},
    {"quantity": "OSR (HiPRAG, Eq. 2)", "unit": "search step", "numerator": "search steps whose sub-query, answered alone "
     "without retrieval, gives an equivalent answer", "denominator": "all search steps", "judge": "gpt-4.1-mini"},
    {"quantity": "calls_on_K_share (here)", "unit": "search call", "numerator": "calls on known questions",
     "denominator": "all calls", "judge": "string match"},
    {"quantity": "redundant_calls_share (here)", "unit": "search call", "numerator": "calls on searched questions whose final "
     "answer equals the greedy closed-book answer", "denominator": "all calls", "judge": "normalised exact equality"}])
C.save_table(defs, os.path.join(OUT, "tables"), "m3_osr_definitions")
C.jdump({"osr_comparison": T.round(4).to_dict("records")}, os.path.join(OUT, "m3_osr_summary.json"))
print(T.round(3).to_string())
