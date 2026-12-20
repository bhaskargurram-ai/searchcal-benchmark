#!/usr/bin/env python3
"""R3-M3 / Q2: learned gates against dataset-ID-only gates, paired, on the 3,000 fresh questions (CPU only).

Both kinds of gate are fitted once on the 3,000 main questions with the same procedure (5-fold out-of-fold
threshold at lambda = 0.1, final fit, frozen; see r2_common.fresh_frame) and applied once to the fresh questions.
For each reader, metric (cover, whole-word) and pair (each learned D gate against each dataset-ID gate):
  * natural call rates: per-question accuracy difference learned minus dataset-ID, its macro mean with a
    dataset-stratified bootstrap 95% CI (10,000) and an exact McNemar test;
  * matched call rate: the learned gate's threshold is moved to the (1 - r) quantile of its own fresh scores,
    r = the dataset-ID gate's overall fresh call rate (uses no fresh label), and the same comparison is made.
A dataset-ID gate searches all or none of a dataset's questions, so a positive difference means the learned
gate ranks questions within datasets better than the dataset prior does.

usage: python r3_m3_learned_vs_datasetid.py OUT_DIR RUNS HELDOUT
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402
import r2_common as R  # noqa: E402

OUT, RUNS, HELD = sys.argv[1:4]
TAB = os.path.join(OUT, "tables")
B = 10000


def mcnemar(x, y):
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return (stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0), b, c


fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
rows = []
for model in C.READERS:
    FE = FR.load_main_features(os.path.join(OUT, "frames"))
    tr = FE[FE.model == model].reset_index(drop=True)
    te = fr[("fresh", model)]
    ds = te.dataset.values
    I = C.boot_idx(ds, B, seed=91)
    scores = {}
    for p in R.LEARNED:
        _, t, k, _ = p.split(":")
        _, tau, s = FR.fit_frozen(tr, te, t, k)
        assert ((s > tau) == te["dec:" + p].values).all()
        scores[p] = s
    for metric in ("cover", "wb"):
        cb, rag = te[f"cb_{metric}"].values, te[f"rag_{metric}"].values
        for dsid in ("dsid:g", "dsid:n"):
            dd = te["dec:" + dsid].values
            acc_d = np.where(dd, rag, cb)
            rate_d = C.macro(dd.astype(float), ds)
            for p in R.LEARNED:
                for mode in ("natural rates", "learned at dataset-ID rate"):
                    dl = te["dec:" + p].values if mode == "natural rates" else scores[p] > np.quantile(scores[p], 1 - rate_d)
                    acc_l = np.where(dl, rag, cb)
                    d = acc_l - acc_d
                    lo, hi = C.q(C.boot_macro(d, ds, I))
                    pm, b, c = mcnemar(acc_l, acc_d)
                    rows.append({"reader": C.READER_NAME[model], "metric": metric, "learned_gate": R.GATE_LABEL[p],
                                 "dataset_id_gate": R.GATE_LABEL[dsid], "comparison": mode,
                                 "calls_learned": C.macro(dl.astype(float), ds), "calls_dataset_id": rate_d,
                                 "acc_learned": C.macro(acc_l, ds), "acc_dataset_id": C.macro(acc_d, ds),
                                 "d_pts": 100 * C.macro(d, ds), "d_lo": 100 * lo, "d_hi": 100 * hi,
                                 "p_mcnemar": pm, "discordant": f"{b} learned-only / {c} dataset-ID-only",
                                 "datasets_learned_better": int(sum(d[ds == x].mean() > 0 for x in C.DATASETS))})
    print(model, flush=True)
T = pd.DataFrame(rows)
C.save_table(T, TAB, "r3_m3_learned_vs_datasetid")
C.jdump({"rows": T.round(5).to_dict("records")}, os.path.join(OUT, "r3_m3_summary.json"))
x = T[T.metric == "cover"]
print(x[["reader", "learned_gate", "dataset_id_gate", "comparison", "calls_learned", "calls_dataset_id", "d_pts", "d_lo", "d_hi", "p_mcnemar"]].round(4).to_string())
