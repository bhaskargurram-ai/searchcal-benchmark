#!/usr/bin/env python3
"""TACL revision, Round 4, CPU-only experiments (no model is run).

  A2 (CPU part)  Whole-word rescoring of the gain side. a0 = the greedy closed-book answer of the label run
                 (cb_greedy), a1 = the single-retrieval answer; both rescored with whole-word alias matching. The
                 necessity side uses the re-drawn sample set A of the Round 3 GPU job (8 samples, texts saved), the only
                 sample texts that exist, so whole-word necessity is available for the main questions only. For every
                 Table 2 signal (seven raw signals, four learned D gates): necessity and gain AUROC under cover and
                 whole-word labels, pooled and within dataset, plus the K/A/U and F/H partition under both rules.
                 -> r4_a2_wb_signal_auroc, r4_a2_wb_partition
  A4 (CPU part)  Closed-book accuracy of every agent checkpoint on the 3,000 main questions, from the archived E1
                 closed_book runs (plain reader prompt, no search tags). The agent-protocol B = 0 run is GPU job 05.
                 -> r4_a4_agent_closed_book
  A7             D-feature ablation: the four learned gates refitted without one feature group at a time, and with
                 every feature standardised within dataset (main-run per-dataset mean and SD, applied to both splits),
                 frozen and applied once to the fresh questions.  -> r4_a7_feature_ablation
  A8             QPP gates (Table 4 of the TACL draft) against the matched random gate (exact expectation at the gate's
                 per-dataset call rates), the two natural dataset-ID gates, and the best dataset-ID gate at the same
                 overall call rate (datasets searched in order of their fitted gain, the last one partly, by exact
                 expectation).  -> r4_a8_qpp_vs_dsid_random
  A9             The four learned D gates (and the two D + QPP gain gates) refitted with five seeds (fold assignment
                 and GBT subsampling), frozen, applied to the fresh questions.  -> r4_a9_seed_refits

usage: python r4_cpu_tacl.py OUT_DIR RUNS HELDOUT
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402
import r2_common as R  # noqa: E402
from an_learned import build_X, pick_tau  # noqa: E402

OUT, RUNS, HELD = sys.argv[1:4]
TAB = os.path.join(OUT, "tables")
RP = os.path.join(OUT, "runpod_r3", "outputs")
B = 2000
jlz = lambda p: [json.loads(l) for l in gzip.open(p, "rt")]
fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
FE = FR.load_main_features(os.path.join(OUT, "frames"))
LG = C.load_main_frames(OUT)[2]["store"]          # nested-CV out-of-fold scores, (dataset, id) order
SUMMARY = {}

SIG = {"Verbal confidence": lambda f: -f.verbal_conf, "Need-search prompt": lambda f: f.p_need,
       "Mean log-probability": lambda f: -f.mean_logprob, "Minimum token probability": lambda f: -f.min_prob,
       "Entropy": lambda f: f.mean_entropy, "Self-consistency (8 samples)": lambda f: -f.consistency,
       "Linear probe": lambda f: -f.probe}


def macro_auc(s, y, ds):
    return float(np.nanmean([C.auroc(s[ds == d], y[ds == d]) for d in C.DATASETS if (ds == d).any()]))


def labels(root, model):
    return {r["id"]: r for ds in C.DATASETS for r in C.jl(os.path.join(root, "labels", model, ds + ".jsonl"))}


def train_frame(model):
    return FE[FE.model == model].reset_index(drop=True)          # file order, as the frozen Table 9 fits


# ====================================================================== A2: whole-word gain side
SC = {m: {r["id"]: r for r in jlz(os.path.join(RP, "disjoint_sc", f"{k}_main_8samples.jsonl.gz"))}
      for k, m in (("qwen", "qwen2.5-7b-it"), ("llama", "llama3.1-8b-it"))}
a2, part = [], []
for model in C.READERS:
    for split in ("main", "fresh"):
        df = fr[(split, model)]
        lab = labels(RUNS if split == "main" else HELD, model)
        ds = df.dataset.values
        a0_cov = np.array([float(lab[i]["cb_greedy_correct"]) for i in df.id])
        a0_wb = np.array([C.score_wb(lab[i]["cb_greedy"], g) for i, g in zip(df.id, df.gold)])
        assert np.array_equal(a0_cov, df.a0g.values.astype(float))
        tg = {"cover": ((df.rag_cover.values == 1) & (a0_cov == 0)).astype(int),
              "wb": ((df.rag_wb.values == 1) & (a0_wb == 0)).astype(int)}
        tn = {"cover (archived samples)": (df.n_correct.values < 6).astype(int)}
        if split == "main":
            s = SC[model]
            tn["cover (re-drawn set A)"] = np.array([int(s[i]["n_correct_a_cover"] < 6) for i in df.id])
            tn["wb (re-drawn set A)"] = np.array([int(s[i]["n_correct_a_wb"] < 6) for i in df.id])
        scores = {nm: np.asarray(f(df), float) for nm, f in SIG.items()}
        for p in R.LEARNED:
            if split == "main":
                scores[R.GATE_LABEL[p]] = np.asarray(LG[(model, p)]["score"], float)
            else:
                _, t, k, _ = p.split(":")
                scores[R.GATE_LABEL[p]] = FR.fit_frozen(train_frame(model), df, t, k)[2]
        for nm, s in scores.items():
            row = {"split": split, "reader": C.READER_NAME[model], "signal": nm}
            for lb, y in tn.items():
                row[f"necessity_auroc__{lb}"] = C.auroc(s, y)
            for lb, y in tg.items():
                row[f"gain_auroc__{lb}"] = C.auroc(s, y)
                row[f"gain_auroc_within__{lb}"] = macro_auc(s, y, ds)
            a2.append(row)
        # partition
        for lb_g in ("cover", "wb"):
            a1 = df.rag_cover.values if lb_g == "cover" else df.rag_wb.values
            a0 = a0_cov if lb_g == "cover" else a0_wb
            nlab = {"cover": tn["cover (archived samples)"]}
            if split == "main":
                nlab = {"cover": tn["cover (archived samples)"], "wb": tn["wb (re-drawn set A)"]}
            K = (df.n_correct.values >= 6) if lb_g == "cover" or split != "main" else np.array([SC[model][i]["n_correct_a_wb"] >= 6 for i in df.id])
            U = (df.n_correct.values <= 2) if lb_g == "cover" or split != "main" else np.array([SC[model][i]["n_correct_a_wb"] <= 2 for i in df.id])
            part.append({"split": split, "reader": C.READER_NAME[model], "scoring": lb_g,
                         "K_share": C.macro(K.astype(float), ds), "U_share": C.macro(U.astype(float), ds),
                         "gplus_share": C.macro(((a1 == 1) & (a0 == 0)).astype(float), ds),
                         "F_share_of_U": C.macro_cond(((a1 == 1) & U).astype(float), U, ds) if hasattr(C, "macro_cond") else np.nan,
                         "a0_acc": C.macro(a0, ds), "a1_acc": C.macro(a1.astype(float), ds),
                         "gplus_agreement_cover_vs_wb": float(np.mean(tg["cover"] == tg["wb"]))})
    print("A2", model, flush=True)
A2 = pd.DataFrame(a2)
C.save_table(A2, TAB, "r4_a2_wb_signal_auroc")
C.save_table(pd.DataFrame(part), TAB, "r4_a2_wb_partition")
raw = A2[~A2.signal.str.startswith("Learned")]
SUMMARY["A2"] = {
    "necessity_auroc_range_main": {lb: [round(raw[raw.split == "main"][f"necessity_auroc__{lb}"].min(), 3), round(raw[raw.split == "main"][f"necessity_auroc__{lb}"].max(), 3)]
                                   for lb in ("cover (archived samples)", "cover (re-drawn set A)", "wb (re-drawn set A)")},
    "gain_auroc_range_all_signals": {f"{sp} {lb}": [round(A2[A2.split == sp][f"gain_auroc__{lb}"].min(), 3), round(A2[A2.split == sp][f"gain_auroc__{lb}"].max(), 3)]
                                     for sp in ("main", "fresh") for lb in ("cover", "wb")},
    "gplus_agreement_cover_vs_wb": pd.DataFrame(part)[["split", "reader", "gplus_agreement_cover_vs_wb"]].drop_duplicates().round(4).to_dict("records")}

# ====================================================================== A4: agent closed-book accuracy (archived)
a4 = []
agents = sorted(d for d in os.listdir(os.path.join(RUNS, "e1")) if d not in C.READERS)
for ag in agents:
    gold = None
    for ds in C.DATASETS:
        fcb = os.path.join(RUNS, "e1", ag, "none", ds, "closed_book.jsonl")
        cb = C.jl(fcb) if os.path.exists(fcb) else []
        meth = [f for f in os.listdir(os.path.join(RUNS, "e1", ag, "e5", ds))] if os.path.isdir(os.path.join(RUNS, "e1", ag, "e5", ds)) else []
        sr = C.jl(os.path.join(RUNS, "e1", ag, "e5", ds, meth[0])) if meth else []
        if not cb:
            continue
        srm = {r["id"]: r for r in sr}
        for r in cb:
            s = srm.get(r["id"], {})
            a4.append({"agent": ag, "dataset": ds, "id": r["id"],
                       "cb_cover": C.score_cover(r["answer"], r["_answers"]), "cb_wb": C.score_wb(r["answer"], r["_answers"]),
                       "search_cover": C.score_cover(s.get("answer", ""), r["_answers"]) if s else np.nan,
                       "search_calls": s.get("n_calls", np.nan) if s else np.nan})
A4 = pd.DataFrame(a4)
rows = []
for ag, g in A4.groupby("agent"):
    ds = g.dataset.values
    I = C.boot_idx(ds, B, seed=44)
    r = {"agent": ag, "n": len(g)}
    for c in ("cb_cover", "cb_wb", "search_cover"):
        v = g[c].values.astype(float)
        r[c] = C.macro(v, ds)
        r[c + "_lo"], r[c + "_hi"] = C.q(C.boot_macro(v, ds, I))
        for d in C.DATASETS:
            r[f"{c}__{d}"] = float(np.nanmean(v[ds == d]))
    r["search_minus_cb_pts"] = 100 * (r["search_cover"] - r["cb_cover"])
    r["mean_calls_e1"] = float(np.nanmean(g.search_calls))
    rows.append(r)
A4T = pd.DataFrame(rows)
C.save_table(A4T, TAB, "r4_a4_agent_closed_book")
SUMMARY["A4_archived_closed_book"] = A4T[["agent", "n", "cb_cover", "cb_cover_lo", "cb_cover_hi", "cb_wb", "search_cover", "search_minus_cb_pts"]].round(4).to_dict("records")
print("A4 done", flush=True)

# ====================================================================== A7: D-feature ablation
GROUPS = {"token statistics (mean log-prob, min prob, entropy)": ["mean_logprob", "min_prob", "mean_entropy"],
          "verbal confidence": ["verbal_conf"], "need-search probability": ["p_need"], "linear probe": ["probe"],
          "question-surface features (dataset proxy)": None,          # all q_* and wh_* columns
          "draft shape (tokens, words, digit, abstained)": ["draft_gen_tokens", "draft_words", "draft_digit", "draft_abstained"]}


def within_std(Xtr, Xte, ds_tr, ds_te):
    Xtr, Xte = Xtr.copy().astype(float), Xte.copy().astype(float)
    for d in C.DATASETS:
        mt, mte = ds_tr == d, ds_te == d
        mu, sd = Xtr[mt].mean(), Xtr[mt].std().replace(0, 1).fillna(1)
        Xtr.loc[mt] = (Xtr[mt] - mu) / sd
        Xte.loc[mte] = (Xte[mte] - mu) / sd
    return Xtr, Xte


def gate_eval(df, dec, score, I, ref_acc=None):
    ds = df.dataset.values
    ev = R.evaluate(dec, df)
    r = {"calls": C.macro(np.asarray(dec, float), ds), "acc": C.macro(ev["acc"], ds),
         "d_vs_always_pts": 100 * C.macro(ev["d_always"], ds), "d_vs_matched_random_pts": 100 * C.macro(ev["d_rand_ds"], ds),
         "auroc_gain": C.auroc(score, R.gplus(df)), "auroc_gain_within": macro_auc(score, R.gplus(df), ds),
         "auroc_necessity": C.auroc(score, R.necessity(df)), "auroc_necessity_within": macro_auc(score, R.necessity(df), ds)}
    r["d_vs_always_lo"], r["d_vs_always_hi"] = [100 * x for x in C.q(C.boot_macro(ev["d_always"], ds, I))]
    if ref_acc is not None:
        d = ev["acc"] - ref_acc
        r["d_vs_full_D_pts"] = 100 * C.macro(d, ds)
        r["d_vs_full_D_lo"], r["d_vs_full_D_hi"] = [100 * x for x in C.q(C.boot_macro(d, ds, I))]
    return r, ev["acc"]


a7 = []
for model in C.READERS:
    tr, te = train_frame(model), fr[("fresh", model)]
    I = C.boot_idx(te.dataset.values, B, seed=77)
    Xtr0, Xte0 = build_X(tr)["D"], build_X(te)["D"]
    Xte0 = Xte0[Xtr0.columns]
    qcols = [c for c in Xtr0.columns if c.startswith("q_") or c.startswith("wh_")]
    variants = {"full D": list(Xtr0.columns)}
    for g, cols in GROUPS.items():
        drop = qcols if cols is None else cols
        variants["without " + g] = [c for c in Xtr0.columns if c not in drop]
    variants["full D, standardised within dataset"] = list(Xtr0.columns)
    for t, k in [("g", "hgb"), ("g", "lr"), ("n", "hgb"), ("n", "lr")]:
        ref = None
        for vn, cols in variants.items():
            Xtr, Xte = Xtr0[cols], Xte0[cols]
            if "within dataset" in vn:
                Xtr, Xte = within_std(Xtr, Xte, tr.dataset.values, te.dataset.values)
            oof, tau, s = FR.fit_frozen(tr, te, t, k, X_tr=Xtr.reset_index(drop=True), X_te=Xte.reset_index(drop=True))
            r, acc = gate_eval(te, s > tau, s, I, ref)
            if vn == "full D":
                ref = acc
                assert np.array_equal(s > tau, te[f"dec:learned:{t}:{k}:D"].values), (model, t, k)
            r.update({"reader": C.READER_NAME[model], "gate": FR.GATE_NAME[(t, k)], "variant": vn, "n_features": len(cols),
                      "main_oof_auroc_gain": C.auroc(oof, R.gplus(tr.assign(rag_cover=tr.rag_acc))),
                      "main_oof_auroc_gain_within": macro_auc(oof, R.gplus(tr.assign(rag_cover=tr.rag_acc)), tr.dataset.values),
                      "main_oof_auroc_necessity": C.auroc(oof, R.necessity(tr))})
            a7.append(r)
    print("A7", model, flush=True)
A7 = pd.DataFrame(a7)
C.save_table(A7, TAB, "r4_a7_feature_ablation")
ceil = {"Qwen2.5-7B-Instruct": 0.5765, "Llama-3.1-8B-Instruct": 0.541}
g = A7[A7.gate.str.startswith("Gain")]
SUMMARY["A7"] = {"p0_only_ceiling_gain_auroc": ceil,
                 "gain_gates_within_std_main_oof_auroc": g[g.variant.str.contains("within dataset")][["reader", "gate", "main_oof_auroc_gain", "main_oof_auroc_gain_within"]].round(3).to_dict("records"),
                 "gain_gates_without_question_surface_main_oof_auroc": g[g.variant.str.contains("question-surface")][["reader", "gate", "main_oof_auroc_gain", "main_oof_auroc_gain_within"]].round(3).to_dict("records"),
                 "largest_fresh_drop_vs_full_D_pts": A7.loc[A7.d_vs_full_D_pts.idxmin(), ["reader", "gate", "variant", "d_vs_full_D_pts", "d_vs_full_D_lo", "d_vs_full_D_hi"]].to_dict()}

# ====================================================================== A8: QPP gates vs dataset-ID and matched random
QPP = {s: pd.DataFrame(jlz(os.path.join(RP, "qpp_scores", f"{s}_e5_scores.jsonl.gz"))).set_index("id") for s in ("main", "fresh")}
FEATS = {"top-1 score": "top1", "top-1 minus top-2 margin": "margin12", "mean of top-10": "mean_top10",
         "SD of top-10": "std_top10", "SD of top-100": "std_top100", "NQC": "nqc_top100", "WIG top-5": "wig_top5", "WIG top-10": "wig_top10"}


def orient_tau(x, df):
    g = df.rag_cover.values - df.a0g.values
    sg = 1.0 if np.corrcoef(x, g)[0, 1] >= 0 else -1.0
    return sg, pick_tau(sg * x, df.cb_cover.values, df.rag_cover.values, R.LAM)


def single_gate(x_tr, tr, x_te=None):           # identical to r3_gpu_ingest.single_gate
    if x_te is not None:
        sg, tau = orient_tau(x_tr, tr)
        return sg * x_te > tau, sg * x_te
    dec, sc = np.zeros(len(tr), bool), np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(x_tr.reshape(-1, 1), tr.dataset.values):
        sg, tau = orient_tau(x_tr[a], tr.iloc[a])
        sc[b] = sg * x_tr[b]
        dec[b] = sc[b] > tau
    return dec, sc


def dsid_at_rate(df, rate, order):
    """Expected per-question accuracy of a dataset-ID gate with macro call rate `rate`: datasets searched fully in
    `order` (highest fitted gain first), the next one partly (exact expectation)."""
    ds, cb, rag = df.dataset.values, df.cb_cover.values, df.rag_cover.values
    budget, rd = rate * len(C.DATASETS), {}
    for d in order:
        rd[d] = float(min(1.0, max(0.0, budget)))
        budget -= rd[d]
    r = np.array([rd[d] for d in ds])
    return r * rag + (1 - r) * cb


a8 = []
for model in C.READERS:
    tr_main = fr[("main", model)]
    trF = train_frame(model)
    fe_tr = FE[FE.model == model].set_index("id").loc[tr_main.id].reset_index()
    # dataset order by fitted gain on the main run (dataset-ID gain gate = per-dataset mean gain)
    g_main = tr_main.rag_cover.values - tr_main.a0g.values
    order = sorted(C.DATASETS, key=lambda d: -g_main[tr_main.dataset.values == d].mean())
    for split in ("main", "fresh"):
        df = fr[(split, model)]
        ds = df.dataset.values
        q, qt = QPP[split].loc[df.id], QPP["main"].loc[tr_main.id]
        I = C.boot_idx(ds, B, seed=88)
        gates = {}
        for nm, col in FEATS.items():
            x = q[col].values.astype(float)
            gates[nm] = single_gate(x, df)[0] if split == "main" else single_gate(qt[col].values.astype(float), tr_main, x)[0]
        Xq_tr = pd.concat([build_X(fe_tr)["D"].reset_index(drop=True), qt[list(FEATS.values())].reset_index(drop=True)], axis=1)
        Xq = pd.concat([build_X(fe_tr if split == "main" else df)["D"].reset_index(drop=True), q[list(FEATS.values())].reset_index(drop=True)], axis=1)
        for k in ("lr", "hgb"):
            if split == "main":
                gates[f"Learned gain {k.upper()}, D + QPP"] = R.cross_fit_gate(tr_main, Xq_tr, "g", k)
            else:
                _, tau, sc = FR.fit_frozen(tr_main, df, "g", k, X_tr=Xq_tr, X_te=Xq[Xq_tr.columns])
                gates[f"Learned gain {k.upper()}, D + QPP"] = sc > tau
            gates[f"Learned gain {k.upper()}, D only"] = df[f"dec:learned:g:{k}:D"].values
        gates["Upper bound: gold in top 5"] = q.gold_in_top5.values > 0
        accd = {t: np.where(df[f"dec:dsid:{t}"].values, df.rag_cover.values, df.cb_cover.values) for t in ("g", "n")}
        for nm, dec in gates.items():
            dec = np.asarray(dec, bool)
            ev = R.evaluate(dec, df)
            rate = C.macro(dec.astype(float), ds)
            comp = {"matched random (per-dataset rates)": -ev["d_rand_ds"] + ev["acc"],
                    "matched random (overall rate)": -ev["d_rand_all"] + ev["acc"],
                    "dataset-ID gate (gain), natural rate": accd["g"], "dataset-ID gate (necessity), natural rate": accd["n"],
                    "best dataset-ID gate at the same overall rate": dsid_at_rate(df, rate, order),
                    "always retrieve": df.rag_cover.values.astype(float)}
            for cn, ref in comp.items():
                d = ev["acc"] - ref
                lo, hi = C.q(C.boot_macro(d, ds, I))
                a8.append({"split": split, "reader": C.READER_NAME[model], "gate": nm, "calls": rate, "acc": C.macro(ev["acc"], ds),
                           "comparison": cn, "ref_acc": C.macro(ref, ds), "d_pts": 100 * C.macro(d, ds), "d_lo": 100 * lo, "d_hi": 100 * hi})
        print("A8", model, split, flush=True)
A8 = pd.DataFrame(a8)
C.save_table(A8, TAB, "r4_a8_qpp_vs_dsid_random")
f8 = A8[(A8.split == "fresh") & ~A8.gate.str.startswith("Upper")]
SUMMARY["A8_fresh"] = {cn: [round(f8[f8.comparison == cn].d_pts.min(), 2), round(f8[f8.comparison == cn].d_pts.max(), 2)] for cn in f8.comparison.unique()}
SUMMARY["A8_fresh_any_ci_above_zero"] = {cn: f8[(f8.comparison == cn) & (f8.d_lo > 0)][["reader", "gate", "d_pts", "d_lo", "d_hi"]].round(2).to_dict("records") for cn in f8.comparison.unique()}

# ====================================================================== A9: five seeds
a9 = []
for model in C.READERS:
    tr, te = train_frame(model), fr[("fresh", model)]
    ds = te.dataset.values
    tr_main = fr[("main", model)]
    fe_tr = FE[FE.model == model].set_index("id").loc[tr_main.id].reset_index()
    Xq_tr = pd.concat([build_X(fe_tr)["D"].reset_index(drop=True), QPP["main"].loc[tr_main.id][list(FEATS.values())].reset_index(drop=True)], axis=1)
    Xq_te = pd.concat([build_X(te)["D"].reset_index(drop=True), QPP["fresh"].loc[te.id][list(FEATS.values())].reset_index(drop=True)], axis=1)[Xq_tr.columns]
    for seed in range(5):
        for t, k in [("g", "hgb"), ("g", "lr"), ("n", "hgb"), ("n", "lr")]:
            oof, tau, s = FR.fit_frozen(tr, te, t, k, seed=seed)
            ev = R.evaluate(s > tau, te)
            a9.append({"reader": C.READER_NAME[model], "gate": FR.GATE_NAME[(t, k)] + ", D", "seed": seed,
                       "calls": C.macro((s > tau).astype(float), ds), "acc": C.macro(ev["acc"], ds),
                       "d_vs_always_pts": 100 * C.macro(ev["d_always"], ds), "auroc_gain": C.auroc(s, R.gplus(te)),
                       "auroc_necessity": C.auroc(s, R.necessity(te))})
        for k in ("hgb", "lr"):
            _, tau, s = FR.fit_frozen(tr_main, te, "g", k, X_tr=Xq_tr, X_te=Xq_te, seed=seed)
            ev = R.evaluate(s > tau, te)
            a9.append({"reader": C.READER_NAME[model], "gate": FR.GATE_NAME[("g", k)] + ", D + QPP", "seed": seed,
                       "calls": C.macro((s > tau).astype(float), ds), "acc": C.macro(ev["acc"], ds),
                       "d_vs_always_pts": 100 * C.macro(ev["d_always"], ds), "auroc_gain": C.auroc(s, R.gplus(te)),
                       "auroc_necessity": C.auroc(s, R.necessity(te))})
    print("A9", model, flush=True)
A9 = pd.DataFrame(a9)
A9.to_csv(os.path.join(TAB, "r4_a9_seed_refits_all.csv"), index=False)
agg = A9.groupby(["reader", "gate"]).agg(seeds=("seed", "count"), acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                                          calls_mean=("calls", "mean"), calls_sd=("calls", "std"),
                                          d_vs_always_mean=("d_vs_always_pts", "mean"), d_vs_always_sd=("d_vs_always_pts", "std"),
                                          d_vs_always_min=("d_vs_always_pts", "min"), d_vs_always_max=("d_vs_always_pts", "max"),
                                          auroc_gain_mean=("auroc_gain", "mean"), auroc_gain_sd=("auroc_gain", "std")).reset_index()
C.save_table(agg, TAB, "r4_a9_seed_refits")
SUMMARY["A9"] = {"acc_sd_pts_range": [round(100 * agg.acc_sd.min(), 2), round(100 * agg.acc_sd.max(), 2)],
                 "calls_sd_range": [round(agg.calls_sd.min(), 3), round(agg.calls_sd.max(), 3)],
                 "max_d_vs_always_over_seeds": round(agg.d_vs_always_max.max(), 2)}
C.jdump(SUMMARY, os.path.join(OUT, "r4_cpu_summary.json"))
print(json.dumps(SUMMARY, indent=1, default=str)[:6000])
