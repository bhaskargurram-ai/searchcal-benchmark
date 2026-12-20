#!/usr/bin/env python3
"""R3-M2 / Q1: within-dataset AUROC for positive gain g+ (CPU only).

g+(x) = 1[single-retrieval answer correct and greedy closed-book answer wrong] (cover match). Pooled AUROC mixes
datasets whose g+ base rates differ (TriviaQA vs MuSiQue), so a signal that only tracks the dataset can look
informative. The macro within-dataset AUROC computes the AUROC inside each of the six datasets and averages them,
so between-dataset base-rate differences cannot raise it. Reported for the seven raw signals and the four learned
D gates, on the 3,000 main questions (learned gates: nested-CV out-of-fold scores) and the 3,000 fresh questions
(learned gates: the frozen Table 9 fits), both readers, with dataset-stratified bootstrap 95% CIs (1,000).
Necessity AUROC is given beside it for reference.

usage: python r3_m2_within_dataset_auroc.py OUT_DIR RUNS HELDOUT
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402
import r2_common as R  # noqa: E402

OUT, RUNS, HELD = sys.argv[1:4]
TAB = os.path.join(OUT, "tables")
BB = 1000
SIG = {"Verbal confidence": lambda f: -f.verbal_conf, "Need-search prompt": lambda f: f.p_need,
       "Mean log-probability": lambda f: -f.mean_logprob, "Minimum token probability": lambda f: -f.min_prob,
       "Entropy": lambda f: f.mean_entropy, "Self-consistency (8 samples)": lambda f: -f.consistency,
       "Linear probe": lambda f: -f.probe}


def macro_auc(s, y, ds):
    v = [C.auroc(s[ds == d], y[ds == d]) for d in C.DATASETS]
    return float(np.nanmean(v)), v


fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
_, _, LG = C.load_main_frames(OUT)
rng = np.random.default_rng(81)
rows = []
for model in C.READERS:
    FE = FR.load_main_features(os.path.join(OUT, "frames"))
    fe_tr = FE[FE.model == model].reset_index(drop=True)
    for split in ("main", "fresh"):
        df = fr[(split, model)]
        assert list(df.id) == list(df.sort_values(["dataset", "id"]).id)
        ds = df.dataset.values
        g, n = R.gplus(df), R.necessity(df)
        scores = {k: np.asarray(f(df), float) for k, f in SIG.items()}
        for p in R.LEARNED:
            if split == "main":
                scores[R.GATE_LABEL[p]] = np.asarray(LG["store"][(model, p)]["score"], float)   # (dataset, id) order
            else:
                _, t, k, _ = p.split(":")
                _, _, s = FR.fit_frozen(fe_tr, df, t, k)
                scores[R.GATE_LABEL[p]] = np.asarray(s, float)
        I = C.boot_idx(ds, BB, seed=82)
        for name, s in scores.items():
            mac, per = macro_auc(s, g, ds)
            pooled = C.auroc(s, g)
            bm = [macro_auc(s[i], g[i], ds[i])[0] for i in I]
            bp = [C.auroc(s[i], g[i]) for i in I]
            row = {"split": split, "reader": C.READER_NAME[model], "signal": name,
                   "kind": "learned gate" if name in R.GATE_LABEL.values() else "raw signal",
                   "gain_auroc_pooled": pooled, "pooled_lo": C.q(bp)[0], "pooled_hi": C.q(bp)[1],
                   "gain_auroc_macro_within": mac, "macro_lo": C.q(bm)[0], "macro_hi": C.q(bm)[1],
                   "pooled_minus_macro": pooled - mac,
                   "necessity_auroc_pooled": C.auroc(s, n), "necessity_auroc_macro_within": macro_auc(s, n, ds)[0]}
            row.update({f"gain_auroc_{d}": v for d, v in zip(C.DATASETS, per)})
            rows.append(row)
        print(model, split, flush=True)
T = pd.DataFrame(rows)
C.save_table(T, TAB, "r3_m2_within_dataset_gain_auroc")
C.jdump({"rows": T.round(4).to_dict("records")}, os.path.join(OUT, "r3_m2_summary.json"))
print(T[["split", "reader", "signal", "gain_auroc_pooled", "gain_auroc_macro_within", "macro_lo", "macro_hi", "pooled_minus_macro"]].round(3).to_string())
