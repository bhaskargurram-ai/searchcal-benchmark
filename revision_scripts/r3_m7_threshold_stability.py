#!/usr/bin/env python3
"""R3-M7 / Q4: how stable are the frozen gates' thresholds and call rates across refits? (CPU only)

For each reader, B bootstrap resamples of the 3,000 main questions (within dataset) are drawn; in each, the four
learned D gates are refitted exactly as the frozen Table 9 gates (5-fold out-of-fold scores, threshold maximising
U = acc - 0.1 calls on a 41-quantile grid, final fit on the resample) and applied to the unchanged 3,000 fresh
questions. Recorded per refit: threshold, out-of-fold (CV) call rate on the resample, fresh call rate, fresh
accuracy and difference from always-retrieve (cover match). The table reports the spread (SD, 2.5/97.5%
quantiles, range) and the full-data values.

usage: python r3_m7_threshold_stability.py OUT_DIR HELDOUT [B=200] [n_jobs=2]
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402

OUT, HELD = sys.argv[1:3]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
NJ = int(sys.argv[4]) if len(sys.argv) > 4 else 2
GATES = [("g", "hgb"), ("g", "lr"), ("n", "hgb"), ("n", "lr")]


def one(tr, te, t, k):
    oof, tau, s = FR.fit_frozen(tr, te, t, k)
    ds_tr, ds_te = tr.dataset.values, te.dataset.values
    r = s > tau
    acc = np.where(r, te.rag_acc.values, te.cb_acc.values)
    return {"tau": float(tau), "calls_cv": C.macro((oof > tau).astype(float), ds_tr), "calls_fresh": C.macro(r.astype(float), ds_te),
            "acc_fresh": C.macro(acc, ds_te), "d_vs_always_pts": 100 * C.macro(acc - te.rag_acc.values, ds_te)}


def run(model):
    FE = FR.load_main_features(os.path.join(OUT, "frames"))
    tr0 = FE[FE.model == model].reset_index(drop=True)
    te = FR.fresh_frame(HELD, model)
    rows = [{"reader": model, "refit": "full data", "target": t, "learner": k, **one(tr0, te, t, k)} for t, k in GATES]
    rng = np.random.default_rng(9000 + C.READERS.index(model))
    ds = tr0.dataset.values
    for b in range(B):
        idx = np.concatenate([rng.choice(np.where(ds == d)[0], (ds == d).sum()) for d in C.DATASETS])
        tr = tr0.iloc[idx].reset_index(drop=True)
        for t, k in GATES:
            rows.append({"reader": model, "refit": b, "target": t, "learner": k, **one(tr, te, t, k)})
        if (b + 1) % 20 == 0:
            print(model, b + 1, "/", B, flush=True)
    return rows


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(min(NJ, 2)) as pool:
        allrows = sum(pool.map(run, C.READERS), [])
    R = pd.DataFrame(allrows)
    R.to_csv(os.path.join(OUT, "tables", "r3_m7_threshold_stability_refits.csv.gz"), index=False)
    out = []
    for (m, t, k), g in R.groupby(["reader", "target", "learner"]):
        full = g[g.refit == "full data"].iloc[0]
        bb = g[g.refit != "full data"]
        row = {"reader": C.READER_NAME[m], "gate": FR.GATE_NAME[(t, k)], "refits": len(bb)}
        for c in ["tau", "calls_cv", "calls_fresh", "acc_fresh", "d_vs_always_pts"]:
            v = bb[c].astype(float)
            row[f"{c}_full"] = full[c]
            row[f"{c}_sd"] = v.std()
            row[f"{c}_q025"], row[f"{c}_q975"] = v.quantile(.025), v.quantile(.975)
            row[f"{c}_min"], row[f"{c}_max"] = v.min(), v.max()
        out.append(row)
    T = pd.DataFrame(out)
    C.save_table(T, os.path.join(OUT, "tables"), "r3_m7_threshold_stability")
    print(T[["reader", "gate", "calls_cv_full", "calls_cv_q025", "calls_cv_q975", "calls_fresh_full", "calls_fresh_q025",
             "calls_fresh_q975", "calls_fresh_sd", "d_vs_always_pts_q025", "d_vs_always_pts_q975"]].round(3).to_string())
