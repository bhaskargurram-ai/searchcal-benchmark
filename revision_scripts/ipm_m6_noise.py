#!/usr/bin/env python3
"""M6: label/signal sample overlap, F-vs-H ranking within U, and the reliability ceiling of the gain label.

1. Disjointness. The K/A/U labels (n_correct of 8 closed-book samples at T = 1) and the self-consistency signal
   (share of the most frequent answer among the samples) come from the same generate() call in
   src/wts/labels.py and are stored in the same record; the check below confirms this from the code and the
   records. The per-sample answer texts were not saved, so a disjoint 4 + 4 re-evaluation needs new samples
   (GPU) and is reported as pending; the D-feature learned gate (no self-consistency) is given beside the DSC gate.
2. AUROC for F = {U, a1 = 1} against H = {U, a1 = 0}, within U only, for the seven raw signals of Table 7 and all
   learned gates (out-of-fold scores), oriented as retrieval scores (higher = retrieve); 95% bootstrap intervals.
3. Reliability ceiling of g+ = 1[a1 > a0]:
   (a) bootstrap model: a1 (greedy single call) is held fixed and the greedy closed-book outcome a0 is redrawn
       as Bernoulli(p0), p0 ~ Beta(c + 1/2, 8 - c + 1/2) given c of 8 samples correct. The best possible score knowing
       p0 and a1 is E[g+] = a1 (1 - p0); its AUROC against a redrawn g+ is the ceiling, and the agreement (kappa)
       of two independent redraws is the label's test-retest reliability. Only a0's noise is modelled, so this is an
       optimistic ceiling. A second ceiling knows only p0 (closed-book knowledge, all that a signal computed
       before retrieval can see): AUROC of 1 - p0 against the redrawn g+.
   (b) split-half: each question's 8 samples are split 4 + 4 by a hypergeometric draw of the correct ones; the
       half-labels (K: >= 3 of 4, U: <= 1 of 4) give split-half agreement of n(x) and of K/A/U, with the
       Spearman-Brown estimate for the full 8-sample label.

usage: python ipm_m6_noise.py OUT_DIR
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

OUT = sys.argv[1]
TAB = os.path.join(OUT, "tables")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(606)
BB = 1000

FE = pd.read_csv(os.path.join(OUT, "frames", "e1_reader_features.csv.gz"), keep_default_na=False, na_values=[""])
FE = FE.sort_values(["model", "dataset", "id"]).reset_index(drop=True)
LG = pd.read_pickle(os.path.join(OUT, "s2_learned_gate_oof.pkl"))

# ------------------------------------------------------------------ 1. disjointness
src = open(os.path.join(REPO, "src", "wts", "labels.py")).read()
one_call = len(re.findall(r"llm\.generate\(ps, max_tokens=32, temperature=temperature", src)) == 1
same_list = '"consistency": (top[0][1] / n)' in src and "c = sum(score(a, e.answers) for a in answers)" in src \
    and "top = Counter(a.lower() for a in answers)" in src
cons = FE.consistency.values
nc = FE.n_correct.values
# consistency is a multiple of 1/8 and every all-correct question has a dominant answer share > 0 (same 8 samples)
multiple_of_eighth = bool(np.allclose(cons * 8, np.round(cons * 8)))
disjoint = {"labels_and_self_consistency_share_samples": bool(one_call and same_list), "samples_per_question": 8,
            "overlap_samples": 8 if (one_call and same_list) else None, "consistency_is_multiple_of_1_8": multiple_of_eighth,
            "evidence": "src/wts/labels.py: one llm.generate(..., n=8) call; n_correct and consistency are computed from the same "
                        "list of 8 answers and written to the same record (runs/labels/<model>/<dataset>.jsonl)",
            "disjoint_4_plus_4_reevaluation": "pending: per-sample answers were not saved; requires regenerating 8 samples per "
                                              "question with the texts kept (GPU)"}

# ------------------------------------------------------------------ 2. AUROC F vs H within U
SIG = {"Verbal confidence": lambda f: -f.verbal_conf, "Need-search prompt": lambda f: f.p_need,
       "Mean log-probability": lambda f: -f.mean_logprob, "Minimum token probability": lambda f: -f.min_prob,
       "Entropy": lambda f: f.mean_entropy, "Self-consistency (8 samples)": lambda f: -f.consistency,
       "Linear probe": lambda f: -f.probe}
LNAME = {"g": "gain", "n": "necessity"}
au_rows, nec_rows = [], []
for model in C.READERS:
    fm = FE[FE.model == model].reset_index(drop=True)
    U = (fm.n_correct <= 2).values
    F = U & (fm.rag_acc.values == 1)
    y = F[U].astype(int)
    scores = {k: np.asarray(f(fm), float) for k, f in SIG.items()}
    for (m, p), st in LG["store"].items():
        if m != model or p.endswith("LODO"):
            continue
        _, t, kind, fs = p.split(":")
        scores[f"Learned gate, {LNAME[t]}, {'GBT' if kind == 'hgb' else 'LR'}, {fs}"] = np.asarray(st["score"], float)
    idxU = np.where(U)[0]
    boots = [rng.integers(0, len(idxU), len(idxU)) for _ in range(BB)]
    for name, s in scores.items():
        su = s[U]
        a = C.auroc(su, y)
        reps = np.array([C.auroc(su[b], y[b]) for b in boots])
        au_rows.append({"reader": C.READER_NAME[model], "signal": name, "auroc_F_vs_H_within_U": a, "ci_lo": C.q(reps)[0],
                        "ci_hi": C.q(reps)[1], "n_U": int(U.sum()), "n_F": int(F.sum()), "share_F_in_U": float(F.sum() / U.sum()),
                        "auroc_necessity": C.auroc(s, (fm.n_correct.values < 6).astype(int)),
                        "auroc_gplus": C.auroc(s, ((fm.rag_acc.values == 1) & (fm.a0g.values == 0)).astype(int))})
AU = pd.DataFrame(au_rows)
C.save_table(AU, TAB, "m6_auroc_F_vs_H_within_U")

# ------------------------------------------------------------------ 3. reliability ceiling of g+
ceil_rows, split_rows = [], []
for model in C.READERS:
    fm = FE[FE.model == model].reset_index(drop=True)
    c = fm.n_correct.values.astype(int)
    a1 = fm.rag_acc.values.astype(int)
    gplus = ((a1 == 1) & (fm.a0g.values == 0)).astype(int)
    auc_c, auc_p0, kap, agree, prev = [], [], [], [], []
    for b in range(BB):
        p0 = rng.beta(c + 0.5, 8 - c + 0.5)
        g1 = a1 * (rng.random(len(c)) >= p0)
        g2 = a1 * (rng.random(len(c)) >= p0)
        auc_c.append(C.auroc(a1 * (1 - p0), g1))
        auc_p0.append(C.auroc(1 - p0, g1))
        po = (g1 == g2).mean()
        pe = g1.mean() * g2.mean() + (1 - g1.mean()) * (1 - g2.mean())
        kap.append((po - pe) / (1 - pe))
        agree.append(po)
        prev.append(g1.mean())
    p0hat = c / 8
    auc_plugin = C.auroc(a1 * (1 - p0hat), gplus)
    best_obs = AU[(AU.reader == C.READER_NAME[model])].auroc_gplus.max()
    ceil_rows.append({"reader": C.READER_NAME[model], "observed_gplus_rate": gplus.mean(),
                      "simulated_gplus_rate": float(np.mean(prev)),
                      "ceiling_auroc_gplus": float(np.mean(auc_c)), "ceiling_lo": C.q(auc_c)[0], "ceiling_hi": C.q(auc_c)[1],
                      "plugin_auroc_a1(1-c/8)_vs_observed_gplus": auc_plugin,
                      "ceiling_auroc_gplus_knowing_p0_only": float(np.mean(auc_p0)), "p0only_lo": C.q(auc_p0)[0],
                      "p0only_hi": C.q(auc_p0)[1],
                      "test_retest_kappa_gplus": float(np.mean(kap)), "kappa_lo": C.q(kap)[0], "kappa_hi": C.q(kap)[1],
                      "test_retest_agreement": float(np.mean(agree)),
                      "best_signal_auroc_gplus": best_obs,
                      "best_signal_share_of_ceiling_above_chance": (best_obs - 0.5) / (np.mean(auc_c) - 0.5)})
    # split-half of the 8 samples
    kn, kk = [], []
    for b in range(BB):
        h1 = rng.hypergeometric(c, 8 - c, 4)
        h2 = c - h1
        L1 = np.where(h1 >= 3, "K", np.where(h1 <= 1, "U", "A"))
        L2 = np.where(h2 >= 3, "K", np.where(h2 <= 1, "U", "A"))
        n1, n2 = (L1 != "K").astype(int), (L2 != "K").astype(int)
        po = (n1 == n2).mean()
        pe = n1.mean() * n2.mean() + (1 - n1.mean()) * (1 - n2.mean())
        kn.append((po - pe) / (1 - pe))
        cats = ["K", "A", "U"]
        po3 = (L1 == L2).mean()
        pe3 = sum((L1 == k).mean() * (L2 == k).mean() for k in cats)
        kk.append((po3 - pe3) / (1 - pe3))
    kn, kk = np.array(kn), np.array(kk)
    split_rows.append({"reader": C.READER_NAME[model], "split_half_kappa_necessity": kn.mean(), "kn_lo": C.q(kn)[0], "kn_hi": C.q(kn)[1],
                       "spearman_brown_8_samples_necessity": 2 * kn.mean() / (1 + kn.mean()),
                       "split_half_kappa_KAU": kk.mean(), "kk_lo": C.q(kk)[0], "kk_hi": C.q(kk)[1],
                       "spearman_brown_8_samples_KAU": 2 * kk.mean() / (1 + kk.mean())})
CE = pd.DataFrame(ceil_rows)
SP = pd.DataFrame(split_rows)
C.save_table(CE, TAB, "m6_gplus_reliability_ceiling")
C.save_table(SP, TAB, "m6_label_split_half_reliability")
C.jdump({"disjointness": disjoint, "auroc_F_vs_H": AU.round(4).to_dict("records"), "gplus_ceiling": CE.round(4).to_dict("records"),
         "label_split_half": SP.round(4).to_dict("records")}, os.path.join(OUT, "m6_summary.json"))
print(disjoint)
print(AU[["reader", "signal", "auroc_F_vs_H_within_U", "ci_lo", "ci_hi", "auroc_necessity", "auroc_gplus"]].round(3).to_string())
print(CE.round(3).T.to_string())
print(SP.round(3).T.to_string())
