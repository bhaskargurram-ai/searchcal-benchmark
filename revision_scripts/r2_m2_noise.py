#!/usr/bin/env python3
"""R2-M2: how much of the low AUROC for positive gain g+ is metric noise? (CPU only)

g+(x) = 1[a1 = 1 and a0 = 0], with a0 the greedy closed-book answer and a1 the single-retrieval answer, both scored
by cover match. The correctness audit (Section 6.8) shows that cover match over-credits answers that cover-match
without exact match (cover-1/EM-0) and under-credits some that fail both (cover-0/EM-0). Each draw corrects the
observed labels with the audited rates, independently for a0 and a1: a cover-1/EM-0 label becomes 0 with
probability p_fp and a cover-0/EM-0 label becomes 1 with probability p_fn. The draws are plausible noise-free
labels; the AUROC of each signal against them, compared with the AUROC against the observed labels, is the part of
the gap that metric noise explains. Scenarios:
  * pooled audit rate: p_fp = 0.152 (20 of 132 decided cover-1/EM-0 answers wrong), p_fn = 0;
  * reader answers, human consensus: p_fp and p_fn from the S2 rows produced by the two readers on which both
    human annotators agree (cover-1/EM-0: 37 of 51 correct; cover-0/EM-0: 3 of 16 correct);
  * the same reader rates applied to a0 only and to a1 only.
The unobserved retrieval outcome is bounded separately by the M6 ceiling (AUROC of the exact p0 against g+).
Signals: the seven raw signals of Table 7 and the four learned D gates (out-of-fold scores). Draws: 500.

usage: python r2_m2_noise.py OUT_DIR RUNS HELDOUT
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
DRAWS = 500


def reader_rates():
    j = pd.read_csv(os.path.join(OUT, "audits_judged", "audit_match_disagreements_llm_judge.csv")).set_index("audit_id")
    col = "human_judgement_correct_YES_NO_UNSURE"
    hum = {a: pd.read_excel(os.path.join(OUT, "audits_human", f"SEARCHCAL_Annotation_Sheet_Human_Annotator_{a}.xlsx"),
                            sheet_name="S2_Match_Disagreements", header=1).set_index("audit_id")[col] for a in "AB"}
    j["h"] = hum["A"].where(hum["A"] == hum["B"])
    j = j[j.model.isin(C.READERS) & j.h.isin(["YES", "NO"])]
    s10 = j[j.stratum == "cover1_em0"]
    s00 = j[j.stratum == "cover0_em0"]
    return {"p_fp": float((s10.h == "NO").mean()), "n_fp": len(s10), "p_fn": float((s00.h == "YES").mean()), "n_fn": len(s00)}


SIG = {"Verbal confidence": lambda f: -f.verbal_conf, "Need-search prompt": lambda f: f.p_need,
       "Mean log-probability": lambda f: -f.mean_logprob, "Minimum token probability": lambda f: -f.min_prob,
       "Entropy": lambda f: f.mean_entropy, "Self-consistency (8 samples)": lambda f: -f.consistency,
       "Linear probe": lambda f: -f.probe}

fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
_, _, LG = C.load_main_frames(OUT)
rr = reader_rates()
SCEN = [("pooled audit rate (FP 0.152), a0 and a1", 0.152, 0.0, True, True),
        (f"reader answers, human consensus (FP {rr['p_fp']:.3f}, FN {rr['p_fn']:.3f}), a0 and a1", rr["p_fp"], rr["p_fn"], True, True),
        ("reader rates, a0 only", rr["p_fp"], rr["p_fn"], True, False),
        ("reader rates, a1 only", rr["p_fp"], rr["p_fn"], False, True)]
M6 = pd.read_csv(os.path.join(TAB, "m6_gplus_reliability_ceiling.csv"))
rows = []
for model in C.READERS:
    tr = fr[("main", model)]
    lab = {}
    for d in C.DATASETS:
        for r in C.jl(os.path.join(RUNS, "labels", model, d + ".jsonl")):
            lab[r["id"]] = r
    g = C.rescore([lab[i]["cb_greedy"] for i in tr.id], tr.gold.values)
    assert (g["cover"] == tr.a0g.values).all()
    a0, a0em = g["cover"].astype(int), g["em"].astype(int)
    a1, a1em = tr.rag_cover.values.astype(int), tr.rag_em.values.astype(int)
    scores = {k: np.asarray(f(tr), float) for k, f in SIG.items()}
    # store scores follow the (dataset, id)-sorted order, which is the order of tr
    assert list(tr.id) == list(tr.sort_values(["dataset", "id"]).id)
    for (m, p), st in LG["store"].items():
        if m == model and p.endswith(":D") and not p.endswith("LODO"):
            scores[f"Learned gate {p}"] = np.asarray(st["score"], float)
    gobs = a1 * (1 - a0)
    rng = np.random.default_rng(51 + C.READERS.index(model))
    for scen, pfp, pfn, do0, do1 in SCEN:
        aucs = {k: [] for k in scores}
        prev = []
        for _ in range(DRAWS):
            def fix(a, em, on):
                if not on:
                    return a
                u = rng.random(len(a))
                out = a.copy()
                out[(a == 1) & (em == 0) & (u < pfp)] = 0
                out[(a == 0) & (em == 0) & (u < pfn)] = 1
                return out
            gt = fix(a1, a1em, do1) * (1 - fix(a0, a0em, do0))
            prev.append(gt.mean())
            for k, s in scores.items():
                aucs[k].append(C.auroc(s, gt))
        for k, s in scores.items():
            obs = C.auroc(s, gobs)
            v = np.array(aucs[k])
            rows.append({"reader": C.READER_NAME[model], "scenario": scen, "signal": k, "auroc_gplus_observed": obs,
                         "auroc_gplus_corrected_mean": v.mean(), "corrected_lo": np.quantile(v, .025),
                         "corrected_hi": np.quantile(v, .975), "change": v.mean() - obs,
                         "gplus_rate_observed": gobs.mean(), "gplus_rate_corrected": float(np.mean(prev)),
                         "p_fp": pfp, "p_fn": pfn})
    print(model, flush=True)
T = pd.DataFrame(rows)
ceil = {r.reader: r for r in M6.itertuples()} if "reader" in M6.columns else {}
C.save_table(T, TAB, "r2_m2_gain_noise_simulation")
S = (T.groupby(["reader", "scenario"]).agg(signals=("signal", "size"), mean_change=("change", "mean"),
                                           max_abs_change=("change", lambda x: x.abs().max()),
                                           best_observed=("auroc_gplus_observed", "max"),
                                           best_corrected=("auroc_gplus_corrected_mean", "max")).reset_index())
C.save_table(S, TAB, "r2_m2_gain_noise_summary")
C.jdump({"reader_rates": rr, "summary": S.round(4).to_dict("records"), "draws": DRAWS}, os.path.join(OUT, "r2_m2_summary.json"))
print(rr)
print(S.round(4).to_string())
print(M6.round(3).to_string())
