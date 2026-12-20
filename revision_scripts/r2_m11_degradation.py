#!/usr/bin/env python3
"""R2-M11: per-question effect of the retriever on search calls (E3 runs, CPU only).

For every system (Qwen reader with single retrieval, IRCoT, FLARE@0.5 and the prompted agent; HiPRAG, R1-Searcher
and Search-R1) and every alternative retriever (BM25, BM25 + E5 rerank, E5 with half of the top passages replaced
by passages from E5 ranks 20-50, "E5-degraded"), each question is paired with the same question under E5 (NQ, HotpotQA, MuSiQue,
PopQA; 500 each). Reported per system x retriever (and per dataset):
  * mean paired change in calls (alternative minus E5) with a dataset-stratified bootstrap 95% CI (10,000);
  * share of questions whose calls increased, decreased, stayed identical;
  * accuracy change (alternative minus E5, cover match) and Spearman correlation between the per-question
    accuracy drop (E5 minus alternative: -1, 0, 1) and the call change, with a bootstrap CI;
  * mean call change among questions that turned from correct to wrong.
Single retrieval always makes one call, so its call changes are zero by construction (kept as a check).

usage: python r2_m11_degradation.py OUT_DIR RUNS
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

OUT, RUNS = sys.argv[1:3]
TAB = os.path.join(OUT, "tables")
E3 = os.path.join(RUNS, "e3")
B = 10000
SYSTEMS = [("qwen2.5-7b-it", "single_rag", "Qwen, single retrieval"), ("qwen2.5-7b-it", "ircot", "Qwen, IRCoT"),
           ("qwen2.5-7b-it", "flare_at_0.5", "Qwen, FLARE@0.5"), ("qwen2.5-7b-it", "prompted_searchr1", "Qwen, prompted agent"),
           ("hiprag-7b", "hiprag", "HiPRAG"), ("r1searcher-7b", "r1searcher", "R1-Searcher"), ("searchr1-7b", "searchr1", "Search-R1")]
ALT = {"bm25": "BM25", "bm25_e5rerank": "BM25 + E5 rerank", "e5+deg0.5": "E5-degraded (each slot replaced w.p. 0.5 by a rank 20-50 passage)"}
DS = ["nq", "hotpotqa", "musique", "popqa"]


def load(model, retr, method):
    rows = []
    for d in DS:
        for r in C.jl(os.path.join(E3, model, retr, d, method + ".jsonl")):
            rows.append({"dataset": d, "id": r["id"], "calls": float(r.get("n_calls", 0)), "acc": float(r["acc"])})
    return pd.DataFrame(rows).set_index("id")


def strat_idx(ds, rng):
    out = np.empty((B, len(ds)), dtype=np.int32)
    for d in np.unique(ds):
        idx = np.where(ds == d)[0]
        out[:, idx] = idx[rng.integers(0, len(idx), (B, len(idx)))]
    return out


def summarise(sub, I, rng):
    dc = sub.calls_alt.values - sub.calls_e5.values
    da = sub.acc_alt.values - sub.acc_e5.values
    drop = -da
    r = {"n": len(sub), "calls_e5": sub.calls_e5.mean(), "calls_alt": sub.calls_alt.mean(), "d_calls": dc.mean(),
         "share_calls_up": (dc > 0).mean(), "share_calls_down": (dc < 0).mean(), "share_calls_same": (dc == 0).mean(),
         "acc_e5": sub.acc_e5.mean(), "acc_alt": sub.acc_alt.mean(), "d_acc_pts": 100 * da.mean(),
         "d_calls_among_correct_to_wrong": dc[drop == 1].mean() if (drop == 1).any() else np.nan,
         "d_calls_among_unchanged": dc[drop == 0].mean()}
    bc = dc[I].mean(1)
    ba = da[I].mean(1)
    r["d_calls_lo"], r["d_calls_hi"] = np.quantile(bc, [.025, .975])
    r["d_acc_lo"], r["d_acc_hi"] = 100 * np.quantile(ba, [.025, .975])
    if np.std(dc) > 0 and np.std(drop) > 0:
        r["spearman_accdrop_vs_dcalls"] = spearmanr(drop, dc).correlation
        bs = [spearmanr(drop[i], dc[i]).correlation for i in I[:1000]]
        r["spearman_lo"], r["spearman_hi"] = np.nanquantile(bs, [.025, .975])
    else:
        r["spearman_accdrop_vs_dcalls"] = r["spearman_lo"] = r["spearman_hi"] = np.nan
    return r


rng = np.random.default_rng(61)
rows = []
for model, method, name in SYSTEMS:
    e5 = load(model, "e5", method)
    for alt, an in ALT.items():
        x = load(model, alt, method)
        sub = e5.join(x[["calls", "acc"]], lsuffix="_e5", rsuffix="_alt", how="inner")
        assert len(sub) == len(e5) == len(x), (model, alt)
        I = strat_idx(sub.dataset.values, rng)
        rows.append({"system": name, "retriever": an, "dataset": "all four", **summarise(sub, I, rng)})
        for d in DS:
            s = sub[sub.dataset == d]
            Id = strat_idx(s.dataset.values, rng)
            rows.append({"system": name, "retriever": an, "dataset": d, **summarise(s, Id, rng)})
    print(name, flush=True)
T = pd.DataFrame(rows)
C.save_table(T, TAB, "r2_m11_per_question_degradation")
A = T[T.dataset == "all four"]
C.jdump({"all_datasets": A.round(4).to_dict("records")}, os.path.join(OUT, "r2_m11_summary.json"))
print(A[["system", "retriever", "calls_e5", "d_calls", "d_calls_lo", "d_calls_hi", "share_calls_up", "share_calls_down",
         "share_calls_same", "d_acc_pts", "spearman_accdrop_vs_dcalls", "spearman_lo", "spearman_hi"]].round(3).to_string())
