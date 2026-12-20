#!/usr/bin/env python3
"""R2-M4: per-dataset accuracy, calls and difference from always-retrieve for each gate (CPU only).

Policies: closed book, always retrieve (one call), the four learned D gates, the mean-logprob gate and the two
dataset-ID-only gates (see r2_common for how each is fitted on main and frozen for fresh questions).
Splits: the 3,000 main questions (cross-validated decisions) and the 3,000 fresh questions (frozen gates), both
readers; metrics: cover match and whole-word match (wb). Accuracy CIs and paired CIs for the difference from
always-retrieve: percentile bootstrap over questions within the dataset (10,000).
Datasets are grouped by closed-book accuracy of the reader: TriviaQA is the high-closed-book dataset, PopQA and
MuSiQue the low ones (the grouping column gives each dataset's closed-book accuracy, so it can be checked).

usage: python r2_m4_per_dataset.py OUT_DIR RUNS HELDOUT
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import r2_common as R  # noqa: E402

OUT, RUNS, HELD = sys.argv[1:4]
TAB = os.path.join(OUT, "tables")
B = 10000
POL = ["closed_book", "always"] + R.LEARNED + ["gate:mean_logprob", "dsid:g", "dsid:n"]
GROUP = {"triviaqa": "high closed-book", "popqa": "low closed-book", "musique": "low closed-book"}

fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
rng = np.random.default_rng(41)
rows = []
for model in C.READERS:
    for split in ("main", "fresh"):
        df = fr[(split, model)]
        for d in C.DATASETS:
            x = df[df.dataset == d].reset_index(drop=True)
            I = rng.integers(0, len(x), (B, len(x)))
            for metric in ("cover", "wb"):
                cb, rag = x[f"cb_{metric}"].values, x[f"rag_{metric}"].values
                for p in POL:
                    dec = np.zeros(len(x), bool) if p == "closed_book" else np.ones(len(x), bool) if p == "always" else x["dec:" + p].values
                    acc = np.where(dec, rag, cb)
                    diff = acc - rag
                    rows.append({"split": split, "reader": C.READER_NAME[model], "metric": metric, "dataset": d,
                                 "closed_book_acc_dataset": x.cb_cover.mean(), "group": GROUP.get(d, ""),
                                 "policy": R.GATE_LABEL[p], "calls": dec.mean(), "acc": acc.mean(),
                                 "acc_lo": np.quantile(acc[I].mean(1), .025), "acc_hi": np.quantile(acc[I].mean(1), .975),
                                 "d_vs_always_pts": 100 * diff.mean(),
                                 "d_vs_always_lo": 100 * np.quantile(diff[I].mean(1), .025),
                                 "d_vs_always_hi": 100 * np.quantile(diff[I].mean(1), .975)})
        print(model, split, flush=True)
T = pd.DataFrame(rows)
C.save_table(T, TAB, "r2_m4_per_dataset_gates")

# compact answer to M4: where do gates beat always-retrieve?
G = T[~T.policy.isin(["Closed book", "Always retrieve"])].copy()
G["beats_always_ci"] = G.d_vs_always_lo > 0
G["loses_to_always_ci"] = G.d_vs_always_hi < 0
S = (G.groupby(["split", "reader", "metric", "dataset", "group"])
       .agg(closed_book_acc=("closed_book_acc_dataset", "mean"), gates=("policy", "size"),
            mean_d_vs_always_pts=("d_vs_always_pts", "mean"), best_d_vs_always_pts=("d_vs_always_pts", "max"),
            gates_beating_always_ci=("beats_always_ci", "sum"), gates_losing_to_always_ci=("loses_to_always_ci", "sum"))
       .reset_index())
C.save_table(S, TAB, "r2_m4_per_dataset_summary")
C.jdump({"per_dataset_summary": S.round(3).to_dict("records")}, os.path.join(OUT, "r2_m4_summary.json"))
print(S[S.metric == "cover"].round(2).to_string())
