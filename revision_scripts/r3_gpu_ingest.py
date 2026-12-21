#!/usr/bin/env python3
"""R3 Part B ingestion: analyses of the RunPod GPU outputs (runpod_gpu_kit, kit r3-1), on CPU.

Inputs: revision_outputs/runpod_r3/ (the unpacked runpod_gpu_outputs.zip) plus the released runs and frames.
Outputs (revision_outputs/tables/r3g_*):
  provenance        greedy-answer drift, archived vs new label agreement, exact vs original retrieval, agent re-run vs E1
  m3_qpp_gates      retrieval-score (QPP) gates: single-feature gates (cross-fitted on main, frozen on fresh) and the
                    learned gain gates with QPP features added to D; AUROCs, accuracy, calls, differences; gold-in-top-5
                    as a non-deployable upper bound
  m11_gold_in_topk  per system x retriever: loss of gold in the retrieved passages vs E5, call change, their correlation
  m2_disjoint_sc    self-consistency AUROC with labels from the same samples vs disjoint samples; disjoint SC gate
  m1_wb_labels      K/A/U rebuilt from saved texts under cover and whole-word match; HR(theta); OSR/USR of reader policies
  m5_agent_controls direct-answer prompt and BM25 vs the E5 re-run, per agent
  latency, compute  per-question wall clock; logged GPU time
usage: python r3_gpu_ingest.py OUT_DIR RUNS HELDOUT
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score as kappa
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import ipm_fresh as FR  # noqa: E402
import r2_common as R  # noqa: E402
from an_learned import build_X, pick_tau  # noqa: E402

OUT, RUNS, HELD = sys.argv[1:4]
RP = os.path.join(OUT, "runpod_r3", "outputs")
TAB = os.path.join(OUT, "tables")
B = 2000
LABMAP = {"known": "K", "uncertain": "A", "unknown": "U"}
jlz = lambda p: [json.loads(l) for l in gzip.open(p, "rt")]
fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
S = {}


def mcnemar(x, y):
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return (stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def labels_of(model):
    return {r["id"]: r for ds in C.DATASETS for r in C.jl(os.path.join(RUNS, "labels", model, ds + ".jsonl"))}


SC = {m: {r["id"]: r for r in jlz(os.path.join(RP, "disjoint_sc", f"{k}_main_8samples.jsonl.gz"))}
      for k, m in (("qwen", "qwen2.5-7b-it"), ("llama", "llama3.1-8b-it"))}
QPP = {s: pd.DataFrame(jlz(os.path.join(RP, "qpp_scores", f"{s}_e5_scores.jsonl.gz"))).set_index("id") for s in ("main", "fresh")}

# ====================================================================== provenance
prov = []
for m in C.READERS:
    d, lab = SC[m], labels_of(m)
    ids = sorted(d)
    lo = [LABMAP[lab[i]["label"]] for i in ids]
    prov += [{"check": "greedy closed-book answer identical to archived", "who": C.READER_NAME[m], "value": np.mean([C.norm(d[i]["greedy"]) == C.norm(lab[i]["cb_greedy"]) for i in ids])},
             {"check": "greedy closed-book correctness same as archived", "who": C.READER_NAME[m], "value": np.mean([d[i]["greedy_cover"] == lab[i]["cb_greedy_correct"] for i in ids])},
             {"check": "kappa: archived K/A/U vs new set A (cover)", "who": C.READER_NAME[m], "value": kappa(lo, [d[i]["label_a_cover"] for i in ids])},
             {"check": "kappa: new set A vs new set B (cover)", "who": C.READER_NAME[m], "value": kappa([d[i]["label_a_cover"] for i in ids], [d[i]["label_b_cover"] for i in ids])},
             {"check": "correlation of correct-sample counts: archived vs set A", "who": C.READER_NAME[m], "value": np.corrcoef([lab[i]["n_correct"] for i in ids], [d[i]["n_correct_a_cover"] for i in ids])[0, 1]},
             {"check": "correlation of correct-sample counts: set A vs set B", "who": C.READER_NAME[m], "value": np.corrcoef([d[i]["n_correct_a_cover"] for i in ids], [d[i]["n_correct_b_cover"] for i in ids])[0, 1]}]
for s in ("main", "fresh"):
    q = QPP[s]
    prov += [{"check": f"exact e5 top-5 overlap with the original IVF-PQ top 5 ({s})", "who": "retriever", "value": q.e1_top5_overlap.mean()},
             {"check": f"exact e5 top-1 same as original ({s})", "who": "retriever", "value": q.e1_top1_same.astype(float).mean()}]

# ====================================================================== M3: QPP gates
FEATS = {"top-1 score": "top1", "top-1 minus top-2 margin": "margin12", "mean of top-10": "mean_top10",
         "SD of top-10": "std_top10", "SD of top-100": "std_top100", "NQC (SD top-100 / corpus score)": "nqc_top100",
         "WIG top-5 (mean minus corpus score)": "wig_top5", "WIG top-10": "wig_top10"}


def orient_tau(x, df):
    g = df.rag_cover.values - df.a0g.values
    sg = 1.0 if np.corrcoef(x, g)[0, 1] >= 0 else -1.0
    return sg, pick_tau(sg * x, df.cb_cover.values, df.rag_cover.values, R.LAM)


def single_gate(x_tr, tr, x_te=None):
    if x_te is not None:
        sg, tau = orient_tau(x_tr, tr)
        return sg * x_te > tau, sg * x_te
    dec, sc = np.zeros(len(tr), bool), np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(x_tr.reshape(-1, 1), tr.dataset.values):
        sg, tau = orient_tau(x_tr[a], tr.iloc[a])
        sc[b] = sg * x_tr[b]
        dec[b] = sc[b] > tau
    return dec, sc


def macro_auc(s, y, ds):
    return float(np.nanmean([C.auroc(s[ds == d], y[ds == d]) for d in C.DATASETS]))


def gate_row(split, model, name, kind, df, dec, score, I):
    ds = df.dataset.values
    ev = R.evaluate(dec, df)
    U = df.n_correct.values <= 2
    F = (U & (df.rag_cover.values == 1)).astype(int)
    g = R.gplus(df)
    r = {"split": split, "reader": C.READER_NAME[model], "gate": name, "kind": kind,
         "auroc_necessity": C.auroc(score, R.necessity(df)), "auroc_gain": C.auroc(score, g),
         "auroc_gain_within_dataset": macro_auc(np.asarray(score, float), g, ds),
         "auroc_F_vs_H_within_U": C.auroc(np.asarray(score)[U], F[U]), "calls": C.macro(np.asarray(dec, float), ds),
         "acc": C.macro(ev["acc"], ds)}
    r["acc_lo"], r["acc_hi"] = C.q(C.boot_macro(ev["acc"], ds, I))
    for k, nm in (("d_always", "d_vs_always"), ("d_rand_ds", "d_vs_random_same_dataset_rates"), ("d_rand_all", "d_vs_random_same_overall_rate")):
        r[nm + "_pts"] = 100 * C.macro(ev[k], ds)
        lo, hi = C.q(C.boot_macro(ev[k], ds, I))
        r[nm + "_lo"], r[nm + "_hi"] = 100 * lo, 100 * hi
    return r


qrows = []
LGS = {key: v["score"] for key, v in C.load_main_frames(OUT)[2]["store"].items()}    # (dataset, id) order = tr order
for model in C.READERS:
    tr = fr[("main", model)]
    FE = FR.load_main_features(os.path.join(OUT, "frames"))
    fe_tr = FE[FE.model == model].set_index("id").loc[tr.id].reset_index()
    for split in ("main", "fresh"):
        df = fr[(split, model)]
        q = QPP[split].loc[df.id]
        qt = QPP["main"].loc[tr.id]
        I = C.boot_idx(df.dataset.values, B, seed=101)
        for nm, col in FEATS.items():
            x = q[col].values.astype(float)
            dec, sc = single_gate(x, df) if split == "main" else single_gate(qt[col].values.astype(float), tr, x)
            qrows.append(gate_row(split, model, nm, "retrieval score (QPP)", df, dec, sc, I))
        # learned gain gates, D features + all QPP features
        fe = fe_tr if split == "main" else df
        Xd = build_X(fe)["D"]
        Xq = pd.concat([Xd.reset_index(drop=True), q[list(FEATS.values())].reset_index(drop=True)], axis=1)
        Xd_tr = build_X(fe_tr)["D"]
        Xq_tr = pd.concat([Xd_tr.reset_index(drop=True), qt[list(FEATS.values())].reset_index(drop=True)], axis=1)
        for k in ("hgb", "lr"):
            if split == "main":
                dec = R.cross_fit_gate(tr, Xq_tr, "g", k)                       # nested: decisions
                sc, _, _ = FR.fit_frozen(tr, tr, "g", k, X_tr=Xq_tr, X_te=Xq_tr)  # out-of-fold scores for the AUROCs
            else:
                _, tau, sc = FR.fit_frozen(tr, df, "g", k, X_tr=Xq_tr, X_te=Xq[Xq_tr.columns])
                dec = sc > tau
            qrows.append(gate_row(split, model, f"Learned gain {k.upper()}, D + QPP", "learned, D + QPP", df, dec, sc, I))
            p = f"learned:g:{k}:D"
            sc0 = np.asarray(LGS[(model, p)], float) if split == "main" else FR.fit_frozen(FE[FE.model == model].reset_index(drop=True), df, "g", k)[2]
            qrows.append(gate_row(split, model, f"Learned gain {k.upper()}, D only", "learned, D (reference)", df, df["dec:" + p].values, sc0, I))
        for nm, dec, sc in (("Always retrieve", np.ones(len(df), bool), np.ones(len(df))),
                            ("Upper bound: retrieve iff gold in top 5 (uses the answer)", q.gold_in_top5.values > 0, q.gold_in_top5.values)):
            qrows.append(gate_row(split, model, nm, "reference", df, dec, sc, I))
        print("qpp", model, split, flush=True)
QG = pd.DataFrame(qrows)
C.save_table(QG, TAB, "r3g_m3_qpp_gates")

# ====================================================================== M11: gold in top k vs call change
SYS = [("qwen2.5-7b-it", "single_rag", "Qwen, single retrieval"), ("qwen2.5-7b-it", "ircot", "Qwen, IRCoT"),
       ("qwen2.5-7b-it", "flare_at_0.5", "Qwen, FLARE@0.5"), ("qwen2.5-7b-it", "prompted_searchr1", "Qwen, prompted agent"),
       ("hiprag-7b", "hiprag", "HiPRAG"), ("r1searcher-7b", "r1searcher", "R1-Searcher"), ("searchr1-7b", "searchr1", "Search-R1")]
ALT = {"bm25": "BM25", "bm25_e5rerank": "BM25 + E5 rerank", "e5+deg0.5": "E5-degraded"}
G = pd.DataFrame(jlz(os.path.join(RP, "qpp_scores", "e3_gold_in_topk.jsonl.gz")))
acc = {}
for model, meth, _ in SYS:
    for rt in ["e5"] + list(ALT):
        for d in ("nq", "hotpotqa", "musique", "popqa"):
            for r in C.jl(os.path.join(RUNS, "e3", model, rt, d, meth + ".jsonl")):
                acc[(model, meth, rt, r["id"])] = (float(r["acc"]), float(r.get("n_calls", 0)))
grow = []
rng = np.random.default_rng(111)
for model, meth, name in SYS:
    e5 = G[(G.system == model) & (G.method == meth) & (G.retriever == "e5")].set_index("id")
    for rt, rn in ALT.items():
        al = G[(G.system == model) & (G.method == meth) & (G.retriever == rt)].set_index("id").loc[e5.index]
        assert all(acc[(model, meth, rt, i)][1] == al.loc[i, "n_calls"] for i in al.index[:50])
        gl = e5.gold_any_call.values - al.gold_any_call.values           # 1: lost gold, -1: gained
        dc = al.n_calls.values - e5.n_calls.values
        da = np.array([acc[(model, meth, "e5", i)][0] - acc[(model, meth, rt, i)][0] for i in e5.index])
        I = rng.integers(0, len(gl), (1000, len(gl)))
        rho = spearmanr(gl, dc).correlation if np.std(dc) > 0 else np.nan
        rb = [spearmanr(gl[i], dc[i]).correlation for i in I] if np.std(dc) > 0 else [np.nan]
        grow.append({"system": name, "retriever": rn, "n": len(gl), "gold_any_e5": e5.gold_any_call.mean(), "gold_any_alt": al.gold_any_call.mean(),
                     "gold_first_call_e5": e5.gold_first_call.mean(), "gold_first_call_alt": al.gold_first_call.mean(),
                     "share_lost_gold": (gl == 1).mean(), "share_gained_gold": (gl == -1).mean(), "d_calls": dc.mean(),
                     "d_calls_if_lost_gold": dc[gl == 1].mean() if (gl == 1).any() else np.nan,
                     "d_calls_if_kept_or_gained": dc[gl <= 0].mean(), "spearman_goldloss_vs_dcalls": rho,
                     "spearman_lo": np.nanquantile(rb, .025), "spearman_hi": np.nanquantile(rb, .975),
                     "spearman_goldloss_vs_accdrop": spearmanr(gl, da).correlation, "d_acc_pts": -100 * da.mean()})
GT = pd.DataFrame(grow)
C.save_table(GT, TAB, "r3g_m11_gold_in_topk")

# ====================================================================== M2: disjoint self-consistency; M1: wb labels
srows, lrows, hrows, orows = [], [], [], []
s3 = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
Fp = pd.read_csv(os.path.join(OUT, "frames", "e1_policy_frames.csv.gz"), keep_default_na=False, na_values=[""])
for model in C.READERS:
    tr = fr[("main", model)]
    ds = tr.dataset.values
    d, lab = SC[model], labels_of(model)
    L = {"archived (cover)": np.array([LABMAP[lab[i]["label"]] for i in tr.id]),
         "set A, cover": np.array([d[i]["label_a_cover"] for i in tr.id]), "set A, whole-word": np.array([d[i]["label_a_wb"] for i in tr.id])}
    cons = {"archived (same 8 samples as archived labels)": tr.consistency.values,
            "set A (same 8 samples as set-A labels)": np.array([d[i]["consistency_a"] for i in tr.id]),
            "set B (disjoint from set-A labels)": np.array([d[i]["consistency_b"] for i in tr.id])}
    I = C.boot_idx(ds, B, seed=121)
    g = R.gplus(tr)
    for lname, lv in L.items():
        n = (lv != "K").astype(int)
        U = lv == "U"
        F = (U & (tr.rag_cover.values == 1)).astype(int)
        for cname, cv in cons.items():
            s = -cv
            shared = (lname.startswith("archived") and cname.startswith("archived")) or (lname.startswith("set A") and cname.startswith("set A"))
            bb = [C.auroc(s[i], n[i]) for i in I[:1000]]
            srows.append({"reader": C.READER_NAME[model], "labels": lname, "consistency_from": cname,
                          "samples_shared_with_labels": shared, "auroc_necessity": C.auroc(s, n), "auroc_nec_lo": C.q(bb)[0], "auroc_nec_hi": C.q(bb)[1],
                          "auroc_gain": C.auroc(s, g), "auroc_F_vs_H_within_U": C.auroc(s[U], F[U])})
    # paired difference: set A (shared) minus set B (disjoint), same set-A cover labels
    n = (L["set A, cover"] != "K").astype(int)
    sa, sb = -cons["set A (same 8 samples as set-A labels)"], -cons["set B (disjoint from set-A labels)"]
    diff = [C.auroc(sa[i], n[i]) - C.auroc(sb[i], n[i]) for i in I[:1000]]
    S[f"sc_shared_minus_disjoint_{model}"] = {"point": C.auroc(sa, n) - C.auroc(sb, n), "ci": C.q(diff)}
    # disjoint consistency gate vs the released (shared-sample) gate
    cb_ = cons["set B (disjoint from set-A labels)"]
    for nm, x in (("Consistency gate, set B samples (disjoint)", -cb_), ("Consistency gate, archived samples", -tr.consistency.values)):
        dec, sc = single_gate(x, tr)
        srows.append({"reader": C.READER_NAME[model], "labels": "-", "consistency_from": nm, "samples_shared_with_labels": None,
                      **{k: v for k, v in gate_row("main", model, nm, "gate", tr, dec, sc, I).items() if k in ("calls", "acc", "d_vs_always_pts", "d_vs_random_same_dataset_rates_pts", "d_vs_random_same_dataset_rates_lo", "d_vs_random_same_dataset_rates_hi")}})
    # ---- M1: label distributions and HR(theta)
    for lname, lv in L.items():
        lrows.append({"reader": C.READER_NAME[model], "labels": lname, **{f"share_{k}": (lv == k).mean() for k in "KAU"}})
    lrows.append({"reader": C.READER_NAME[model], "labels": "kappa set A cover vs set A whole-word", "share_K": kappa(L["set A, cover"], L["set A, whole-word"])})
    lrows.append({"reader": C.READER_NAME[model], "labels": "kappa archived vs set A cover", "share_K": kappa(L["archived (cover)"], L["set A, cover"])})
    for lname, met in (("archived (cover)", "cover"), ("set A, cover", "cover"), ("archived (cover)", "wb"), ("set A, whole-word", "wb")):
        K = L[lname] == "K"
        a1 = tr[f"rag_{met}"].values
        num, den = (K & (a1 == 0)).astype(float), K.astype(float)
        reps = [C.macro_cond(num[i], den[i], ds[i]) for i in I[:2000]]
        hrows.append({"reader": C.READER_NAME[model], "known_set_from": lname, "answers_scored_by": met,
                      "HR_theta": C.macro_cond(num, den, ds), "ci_lo": C.q(reps)[0], "ci_hi": C.q(reps)[1], "n_known": int(K.sum())})
    # ---- OSR / USR of the reader policies under each label set
    Fm = Fp[Fp.model == model]
    for pol in C.READER_POLICIES:
        f = Fm[Fm.policy == pol].set_index("id")
        if not len(f):
            continue
        f = f.loc[tr.id]
        sr, ab = f.searched.values > 0, f.abstained.values > 0
        a_cov = f.acc.values
        a_wb = C.rescore(f.answer.fillna("").values, tr.gold.values)["wb"]
        row = {"reader": C.READER_NAME[model], "policy": pol}
        for lname, lv in L.items():                       # definitions of an_stats.py: OSR, USR (not searched, not abstained), RH
            Kx, Ux = (lv == "K"), (lv == "U")
            acc_l = a_wb if "whole-word" in lname else a_cov
            row[f"OSR {lname}"] = C.macro_cond((sr & Kx).astype(float), Kx.astype(float), ds)
            row[f"USR {lname}"] = C.macro_cond((~sr & ~ab & Ux).astype(float), Ux.astype(float), ds)
            row[f"RH {lname}"] = C.macro_cond((sr & (acc_l == 0) & Kx).astype(float), Kx.astype(float), ds)
        ref = s3[(s3.model == model) & (s3.policy == pol)]
        if len(ref):
            for c in ("osr", "usr", "rh"):
                assert abs(ref[c].iloc[0] - row[f"{c.upper()} archived (cover)"]) < 1e-9, (pol, c)
        orows.append(row)
C.save_table(pd.DataFrame(srows), TAB, "r3g_m2_disjoint_sc")
C.save_table(pd.DataFrame(lrows), TAB, "r3g_m1_wb_label_distribution")
C.save_table(pd.DataFrame(hrows), TAB, "r3g_m1_wb_harm_rates")
C.save_table(pd.DataFrame(orows), TAB, "r3g_m1_osr_usr_by_labels")

# ====================================================================== M5: agent controls
arows = []
AG = {"research": ("research-7b", "research"), "r1searcher": ("r1searcher-7b", "r1searcher"), "stepsearch": ("stepsearch-7b", "stepsearch")}
for key, (model, meth) in AG.items():
    arm = {a: pd.DataFrame(jlz(os.path.join(RP, "agent_controls", f"{key}__{a}.jsonl.gz"))).set_index("id") for a in ("e5_baseline", "e5_direct", "bm25")}
    ids = arm["e5_baseline"].index
    lab = labels_of(model)
    K = np.array([LABMAP[lab[i]["label"]] == "K" for i in ids])
    Uq = np.array([LABMAP[lab[i]["label"]] == "U" for i in ids])
    e1 = {r["id"]: r for d in C.DATASETS for r in C.jl(os.path.join(RUNS, "e1", model, "e5", d, meth + ".jsonl")) if r["id"] in set(ids)}
    dsmap = dict(zip(fr[("main", C.READERS[0])].id, fr[("main", C.READERS[0])].dataset))
    ds = np.array([dsmap[i] for i in ids])
    I = C.boot_idx(ds, B, seed=131)
    base = arm["e5_baseline"].loc[ids]
    for a, x in arm.items():
        x = x.loc[ids]
        calls = x.n_calls.values.astype(float)
        r = {"agent": C.AGENT_NAME.get(model, model), "arm": a, "n": len(ids), "acc_cover": C.macro(x.cover.values, ds), "acc_wb": C.macro(x.wb.values, ds),
             "calls": C.macro(calls, ds), "share_no_search": C.macro((calls == 0).astype(float), ds),
             "OSR_own_labels": C.macro_cond(((calls > 0) & K).astype(float), K.astype(float), ds),
             "USR_own_labels": C.macro_cond(((calls == 0) & Uq).astype(float), Uq.astype(float), ds)}
        r["acc_lo"], r["acc_hi"] = C.q(C.boot_macro(x.cover.values.astype(float), ds, I))
        if a != "e5_baseline":
            dd = x.cover.values.astype(float) - base.cover.values.astype(float)
            dcl = calls - base.n_calls.values.astype(float)
            r["d_acc_vs_e5_baseline_pts"] = 100 * C.macro(dd, ds)
            r["d_acc_lo"], r["d_acc_hi"] = [100 * v for v in C.q(C.boot_macro(dd, ds, I))]
            r["p_mcnemar"] = mcnemar(x.cover.values, base.cover.values)
            r["d_calls_vs_e5_baseline"] = C.macro(dcl, ds)
            r["d_calls_lo"], r["d_calls_hi"] = C.q(C.boot_macro(dcl, ds, I))
        else:
            r["agree_answer_with_E1"] = np.mean([C.norm(x.loc[i, "answer"]) == C.norm(e1[i]["answer"]) for i in ids])
            r["agree_calls_with_E1"] = np.mean([x.loc[i, "n_calls"] == e1[i]["n_calls"] for i in ids])
            r["acc_E1_same_questions"] = C.macro(np.array([float(e1[i]["acc"]) for i in ids]), ds)
            r["calls_E1_same_questions"] = C.macro(np.array([float(e1[i]["n_calls"]) for i in ids]), ds)
        arows.append(r)
AGT = pd.DataFrame(arows)
C.save_table(AGT, TAB, "r3g_m5_agent_controls")
for r in AGT[AGT.arm == "e5_baseline"].itertuples():
    prov.append({"check": "agent E5 re-run: answer identical to released E1 row", "who": r.agent, "value": r.agree_answer_with_E1})
    prov.append({"check": "agent E5 re-run: number of calls identical to released E1 row", "who": r.agent, "value": r.agree_calls_with_E1})
C.save_table(pd.DataFrame(prov), TAB, "r3g_provenance")

# ====================================================================== latency and compute
LP = pd.read_csv(os.path.join(RP, "latency", "latency_per_question.csv"))
lat = []
for (pol, mdl), g in LP.groupby(["policy", "model"]):
    bm = [g.total_ms.values[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    lat.append({"policy": pol, "model": mdl, "gpu": g.gpu.iloc[0], "n": len(g), "mean_ms": g.total_ms.mean(), "mean_lo": C.q(bm)[0], "mean_hi": C.q(bm)[1],
                "median_ms": g.total_ms.median(), "p90_ms": g.total_ms.quantile(.9), "draft_ms": g.draft_ms.mean(), "retrieval_ms": g.retrieval_ms.mean(),
                "generation_ms": g.generation_ms.mean(), "other_ms": g.other_ms.mean(), "calls": g.calls.mean(), "search_rate": g.retrieved.mean(),
                "acc_cover": g.cover.mean(), "ms_per_correct": g.total_ms.sum() / max(g.cover.sum(), 1)})
LT = pd.DataFrame(lat)
ar = LT[LT.policy == "always_retrieve"].mean_ms.iloc[0]
LT["mean_ms_relative_to_always_retrieve"] = LT.mean_ms / ar
C.save_table(LT.sort_values("mean_ms"), TAB, "r3g_latency")
TL = json.load(open(os.path.join(OUT, "runpod_r3", "timing_log.json")))
CT = pd.DataFrame([{"script": t["script"], "job": t["job"], "wall_s": t["wall_s"], "gpu_hours": t["gpu_hours"],
                    "gpu": ", ".join(g["name"] for g in t["gpu"]["gpus"]), "n_questions": t.get("n_questions")} for t in TL])
CT = pd.concat([CT, pd.DataFrame([{"script": "all", "job": "total", "wall_s": CT.wall_s.sum(), "gpu_hours": CT.gpu_hours.sum(), "gpu": CT.gpu.iloc[0]}])])
C.save_table(CT, TAB, "r3g_compute")

# ====================================================================== summary
pick = lambda df, **kw: df.loc[np.logical_and.reduce([df[k] == v for k, v in kw.items()])]
S.update({
    "provenance": pd.DataFrame(prov).round(4).to_dict("records"),
    "qpp_best_F_vs_H_within_U": QG[QG.kind.str.startswith("retrieval")].groupby(["split", "reader"]).auroc_F_vs_H_within_U.max().round(3).reset_index().to_dict("records"),
    "qpp_gates_d_vs_always_range_pts": [round(QG[QG.kind.str.startswith("retrieval")].d_vs_always_pts.min(), 2), round(QG[QG.kind.str.startswith("retrieval")].d_vs_always_pts.max(), 2)],
    "learned_D_plus_QPP_vs_D": QG[QG.kind.str.startswith("learned")][["split", "reader", "gate", "auroc_gain", "auroc_gain_within_dataset", "calls", "acc", "d_vs_always_pts", "d_vs_random_same_dataset_rates_pts"]].round(4).to_dict("records"),
    "gold_in_top5_upper_bound": QG[QG.gate.str.startswith("Upper bound")][["split", "reader", "auroc_F_vs_H_within_U", "calls", "acc", "d_vs_always_pts"]].round(4).to_dict("records"),
    "m11": GT[["system", "retriever", "share_lost_gold", "d_calls", "d_calls_if_lost_gold", "d_calls_if_kept_or_gained", "spearman_goldloss_vs_dcalls", "spearman_lo", "spearman_hi"]].round(4).to_dict("records"),
    "harm_rates": pd.DataFrame(hrows).round(4).to_dict("records"),
    "agents": AGT.round(4).to_dict("records"),
    "latency": LT[["policy", "model", "mean_ms", "median_ms", "draft_ms", "retrieval_ms", "generation_ms", "search_rate", "acc_cover"]].round(1).to_dict("records"),
    "gpu_hours_logged": round(float(CT.gpu_hours.iloc[-1]), 3),
})
json.dump(S, open(os.path.join(OUT, "r3_gpu_summary.json"), "w"), indent=1, default=float)
print("done")
