#!/usr/bin/env python3
"""M2/M3: RL agents against multi-call baselines at matched call counts, in-domain vs out-of-domain
accuracy, and K defined with the reader's prompt format for every agent.

Matched calls (on the 1,500 questions of E4: NQ, HotpotQA, MuSiQue, 500 each, identical to E1's):
  operating points of a policy = its hard-cap runs (E4 caps 0, 1, 2, 4) plus its uncapped E1 run;
  agents without E4 runs (ASearcher, ZeroSearch) have two points: their own closed-book run and the uncapped run.
  A randomised mixture of two operating points is itself a policy, so the accuracy a policy can reach at c
  calls is the upper concave envelope of its points at c. We compare
    (a) cap-matched: agent vs IRCoT / prompted agent at the same hard cap (paired, same questions);
    (b) call-matched: each agent's uncapped run vs the baseline's envelope at the agent's mean calls;
    (c) Adaptive-RAG (one operating point) vs each agent's envelope at Adaptive-RAG's mean calls.
In-domain = NQ, HotpotQA (training sets of Search-R1-style agents); out-of-domain = TriviaQA, PopQA,
2WikiMultihopQA, MuSiQue.
K for agents: every checkpoint's necessity labels were produced by wts.labels.necessity_labels with the
reader's system prompt and closed-book prompt (prompts.SYSTEM, prompts.closed_book), applied through the
checkpoint's own chat template; the table also gives rates with K taken from the Qwen2.5-7B-Instruct reader.

usage: python ipm_m2_m3_agents.py RUNS OUT_DIR
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

RUNS, OUT = sys.argv[1:3]
TAB = os.path.join(OUT, "tables")
E4DS = ["nq", "hotpotqa", "musique"]
CAPS = [0, 1, 2, 4]
B = 2000
METRICS = ["cover", "wb", "em"]
gold = C.gold_map(RUNS)
rng = np.random.default_rng(2024)


def load(path):
    rows = C.jl(path)
    return {r["id"]: r for r in rows}


def frame(paths_by_ds, ids_by_ds):
    """Per-question frame (aligned to ids_by_ds) with metrics, calls, tokens."""
    out = []
    for ds in ids_by_ds:
        R = load(paths_by_ds[ds])
        for i in ids_by_ds[ds]:
            r = R[i]
            out.append({"dataset": ds, "id": i, "answer": r.get("answer", ""), "calls": float(r.get("n_calls", 0)),
                        "abstained": float(bool(r.get("abstained"))), "acc": float(r["acc"]),
                        "tokens": float(r.get("prompt_tokens", 0) + r.get("gen_tokens", 0))})
    df = pd.DataFrame(out)
    s = C.rescore(df.answer.values, [gold[i] for i in df.id])
    for m in METRICS:
        df[m] = s[m]
    assert (df.cover == df.acc).all()
    return df


PF = pd.read_csv(os.path.join(OUT, "frames", "e1_policy_frames.csv.gz"), keep_default_na=False, na_values=[""])
PF = PF[(PF.model == "qwen2.5-7b-it") & (PF.policy == "adaptive_rag(router)")].set_index("id")


def router_frame(ids_by_ds):
    """Adaptive-RAG router rows (composed from E1 runs by build_frames.py) aligned to ids_by_ds."""
    out = []
    for ds in ids_by_ds:
        for i in ids_by_ds[ds]:
            r = PF.loc[i]
            out.append({"dataset": ds, "id": i, "answer": str(r.answer), "calls": float(r.calls), "abstained": float(r.abstained),
                        "acc": float(r.acc), "tokens": float(r.tokens)})
    df = pd.DataFrame(out)
    sc = C.rescore(df.answer.values, [gold[i] for i in df.id])
    for m in METRICS:
        df[m] = sc[m]
    assert (df.cover == df.acc).all()
    return df


ids4 = {ds: [r["id"] for r in C.jl(os.path.join(RUNS, "e1", "qwen2.5-7b-it", "none", ds, "closed_book.jsonl"))] for ds in E4DS}
ids6 = {ds: [r["id"] for r in C.jl(os.path.join(RUNS, "e1", "qwen2.5-7b-it", "none", ds, "closed_book.jsonl"))] for ds in C.DATASETS}

AG = {a: C.AGENT_POLICY[a] for a in C.AGENTS}
E4AG = [a for a in C.AGENTS if os.path.isdir(os.path.join(RUNS, "e4", a))]


def e1_path(model, pol, ds):
    sub = "none" if pol == "closed_book" else "e5"
    return os.path.join(RUNS, "e1", model, sub, ds, pol.replace("@", "_at_") + ".jsonl")


def e4_path(model, pol, cap, ds):
    return os.path.join(RUNS, "e4", model, "e5", ds, f"{pol}_cap{cap}.jsonl")


# ------------------------------------------------------------------ operating points on the E4 questions
points = {}   # name -> list of (label, frame)
for a in C.AGENTS:
    p = AG[a]
    pts = []
    if a in E4AG:
        for cap in CAPS:
            pts.append((f"cap{cap}", frame({ds: e4_path(a, p, cap, ds) for ds in E4DS}, ids4)))
    else:
        pts.append(("closed_book", frame({ds: e1_path(a, "closed_book", ds) for ds in E4DS}, ids4)))
    pts.append(("uncapped", frame({ds: e1_path(a, p, ds) for ds in E4DS}, ids4)))
    points[C.AGENT_NAME[a]] = pts
for pol, nm in [("ircot", "IRCoT (Qwen reader)"), ("prompted_searchr1", "Prompted agent (Qwen reader)")]:
    pts = [(f"cap{cap}", frame({ds: e4_path("qwen2.5-7b-it", pol, cap, ds) for ds in E4DS}, ids4)) for cap in CAPS]
    pts.append(("uncapped", frame({ds: e1_path("qwen2.5-7b-it", pol, ds) for ds in E4DS}, ids4)))
    points[nm] = pts
points["Adaptive-RAG (Qwen reader)"] = [("uncapped", router_frame(ids4))]
DSV = points["IRCoT (Qwen reader)"][0][1].dataset.values
I = C.boot_idx(DSV, B, seed=31)


def mmacro(v, idx=None):
    v = np.asarray(v, float)
    if idx is None:
        return C.macro(v, DSV)
    return C.boot_macro(v, DSV, idx)


def envelope(cs, accs, c):
    """Upper concave envelope of points (cs, accs) evaluated at c (vectorised over replicates)."""
    cs, accs = np.asarray(cs, float), np.asarray(accs, float)
    o = np.argsort(cs)
    cs, accs = cs[o], accs[o]
    if c <= cs[0]:
        return accs[0] if c == cs[0] else np.nan
    if c >= cs[-1]:
        # a budget above the policy's largest operating point: the policy simply uses fewer calls
        return float(np.max(accs))
    best = -np.inf
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            if cs[i] <= c <= cs[j]:
                w = (c - cs[i]) / (cs[j] - cs[i]) if cs[j] > cs[i] else 0
                best = max(best, (1 - w) * accs[i] + w * accs[j])
    return best


curve_rows = []
for nm, pts in points.items():
    for lab, df in pts:
        row = {"policy": nm, "operating_point": lab, "calls": mmacro(df.calls)}
        for m in METRICS:
            row[f"acc_{m}"] = mmacro(df[m])
        curve_rows.append(row)
CURVES = pd.DataFrame(curve_rows)
C.save_table(CURVES, TAB, "m2_operating_points_e4_questions")

# (a) cap-matched paired differences
cap_rows = []
for a in E4AG:
    an = C.AGENT_NAME[a]
    for bn in ["IRCoT (Qwen reader)", "Prompted agent (Qwen reader)"]:
        for k, cap in enumerate(CAPS):
            fa, fb = points[an][k][1], points[bn][k][1]
            assert (fa.id.values == fb.id.values).all()
            for m in METRICS:
                d = fa[m].values - fb[m].values
                lo, hi = C.q(mmacro(d, I))
                cap_rows.append({"agent": an, "baseline": bn, "cap": cap, "metric": m, "agent_calls": mmacro(fa.calls),
                                 "baseline_calls": mmacro(fb.calls), "agent_acc": mmacro(fa[m]), "baseline_acc": mmacro(fb[m]),
                                 "diff_pts": 100 * mmacro(d), "diff_lo": 100 * lo, "diff_hi": 100 * hi})
CAP = pd.DataFrame(cap_rows)
C.save_table(CAP, TAB, "m2_cap_matched_agents_vs_baselines")


# (b)+(c) call-matched via envelopes, with paired bootstrap over questions
def boot_points(pts, m):
    """(B, n_points) replicates of calls and accuracy for each operating point."""
    Cs = np.column_stack([mmacro(df.calls, I) for _, df in pts])
    As = np.column_stack([mmacro(df[m], I) for _, df in pts])
    return Cs, As


match_rows = []
for m in METRICS:
    bp = {nm: boot_points(pts, m) for nm, pts in points.items()}
    for a in C.AGENTS:
        an = C.AGENT_NAME[a]
        unc = points[an][-1][1]
        ca, aa = mmacro(unc.calls), mmacro(unc[m])
        Ca_b, Aa_b = bp[an][0][:, -1], bp[an][1][:, -1]
        for bn in ["IRCoT (Qwen reader)", "Prompted agent (Qwen reader)"]:
            pts = points[bn]
            cs = [mmacro(df.calls) for _, df in pts]
            ac = [mmacro(df[m]) for _, df in pts]
            base = envelope(cs, ac, ca)
            reps = np.array([aa_b - envelope(bp[bn][0][b], bp[bn][1][b], ca_b)
                             for b, (aa_b, ca_b) in enumerate(zip(Aa_b, Ca_b))])
            lo, hi = C.q(reps)
            match_rows.append({"comparison": "agent (uncapped) vs baseline envelope at the agent's calls", "agent": an,
                               "baseline": bn, "metric": m, "matched_calls": ca, "agent_acc": aa, "baseline_acc_at_calls": base,
                               "diff_pts": 100 * (aa - base) if np.isfinite(base) else np.nan, "diff_lo": 100 * lo, "diff_hi": 100 * hi,
                               "note": ("baseline already at its largest operating point (it uses fewer calls than the agent)"
                                        if ca > max(cs) else "")})
        # Adaptive-RAG at its own calls vs this agent's envelope
        ar = points["Adaptive-RAG (Qwen reader)"][0][1]
        car, aar = mmacro(ar.calls), mmacro(ar[m])
        cs = [mmacro(df.calls) for _, df in points[an]]
        ac = [mmacro(df[m]) for _, df in points[an]]
        aenv = envelope(cs, ac, car)
        Car_b, Aar_b = bp["Adaptive-RAG (Qwen reader)"][0][:, 0], bp["Adaptive-RAG (Qwen reader)"][1][:, 0]
        reps = np.array([envelope(bp[an][0][b], bp[an][1][b], Car_b[b]) - Aar_b[b] for b in range(B)])
        lo, hi = C.q(reps)
        match_rows.append({"comparison": "agent envelope vs Adaptive-RAG at Adaptive-RAG's calls", "agent": an,
                           "baseline": "Adaptive-RAG (Qwen reader)", "metric": m, "matched_calls": car, "agent_acc": aenv,
                           "baseline_acc_at_calls": aar, "diff_pts": 100 * (aenv - aar) if np.isfinite(aenv) else np.nan,
                           "diff_lo": 100 * lo, "diff_hi": 100 * hi,
                           "note": "; ".join(x for x in [
                               "" if a in E4AG else "two-point envelope (own closed book, uncapped run)",
                               "agent already at its largest operating point (it uses fewer calls than Adaptive-RAG)" if car > max(cs) else ""] if x)})
MATCH = pd.DataFrame(match_rows)
C.save_table(MATCH, TAB, "m2_call_matched_agents_vs_baselines")

# ------------------------------------------------------------------ in-domain vs out-of-domain (E1, 3,000 questions)
split_rows = []
ref = {}
for pol, nm in [("closed_book", "Closed book"), ("single_rag", "Always retrieve (1 call)"), ("ircot", "IRCoT"),
                ("prompted_searchr1", "Prompted agent")]:
    ref[nm] = frame({ds: e1_path("qwen2.5-7b-it", pol, ds) for ds in C.DATASETS}, ids6)
ref["Adaptive-RAG router"] = router_frame(ids6)
pol_frames = dict(("Qwen reader: " + k, v) for k, v in ref.items())
for a in C.AGENTS:
    pol_frames[C.AGENT_NAME[a]] = frame({ds: e1_path(a, AG[a], ds) for ds in C.DATASETS}, ids6)
ds6 = ref["Closed book"].dataset.values
I6 = C.boot_idx(ds6, B, seed=41)
ID, OD = np.isin(ds6, C.IN_DOMAIN), np.isin(ds6, C.OOD)


def split_macro(v, mask, idx=None):
    v = np.asarray(v, float)
    dss = C.IN_DOMAIN if mask is ID else C.OOD
    if idx is None:
        return float(np.mean([v[ds6 == d].mean() for d in dss]))
    reps = np.zeros(idx.shape[0])
    dsv = ds6[idx[0]]
    for d in dss:
        cols = np.where(dsv == d)[0]
        reps += v[idx[:, cols]].mean(1) / len(dss)
    return reps


always = ref["Always retrieve (1 call)"]
for nm, df in pol_frames.items():
    for m in METRICS:
        v = df[m].values
        dv = v - always[m].values
        did = split_macro(dv, ID, I6) - split_macro(dv, OD, I6)
        row = {"policy": nm, "metric": m, "calls_id": split_macro(df.calls.values, ID), "calls_ood": split_macro(df.calls.values, OD),
               "acc_id": split_macro(v, ID), "acc_ood": split_macro(v, OD),
               "acc_id_lo": C.q(split_macro(v, ID, I6))[0], "acc_id_hi": C.q(split_macro(v, ID, I6))[1],
               "acc_ood_lo": C.q(split_macro(v, OD, I6))[0], "acc_ood_hi": C.q(split_macro(v, OD, I6))[1],
               "d_vs_always_id_pts": 100 * split_macro(dv, ID), "d_vs_always_ood_pts": 100 * split_macro(dv, OD),
               "gap_id_minus_ood_vs_always_pts": 100 * (split_macro(dv, ID) - split_macro(dv, OD)),
               "gap_lo": 100 * C.q(did)[0], "gap_hi": 100 * C.q(did)[1]}
        split_rows.append(row)
SPLIT = pd.DataFrame(split_rows)
C.save_table(SPLIT, TAB, "m3_in_domain_vs_ood")

# ------------------------------------------------------------------ K under the reader prompt format
qlab = {}
for ds in C.DATASETS:
    for r in C.jl(os.path.join(RUNS, "labels", "qwen2.5-7b-it", ds + ".jsonl")):
        qlab[r["id"]] = r
k_rows = []
for a in C.AGENTS + ["selfrag-7b"]:
    an = C.AGENT_NAME[a]
    df = frame({ds: e1_path(a, C.AGENT_POLICY[a], ds) for ds in C.DATASETS}, ids6)
    own = {}
    for ds in C.DATASETS:
        for r in C.jl(os.path.join(RUNS, "labels", a, ds + ".jsonl")):
            own[r["id"]] = r
    ds = df.dataset.values
    s = (df.calls.values > 0).astype(float)
    ab = df.abstained.values
    for kname, L in [("own checkpoint, reader prompt format", own), ("Qwen2.5-7B-Instruct reader", qlab)]:
        nc = np.array([L[i]["n_correct"] for i in df.id])
        K, U = nc >= 6, nc <= 2
        row = {"agent": an, "K_definition": kname, "P_K": C.macro(K.astype(float), ds), "P_U": C.macro(U.astype(float), ds),
               "osr": C.macro_cond(s * K, K, ds), "usr": C.macro_cond(((s == 0) & (ab == 0)) * U, U, ds)}
        for m in METRICS:
            row[f"rh_{m}"] = C.macro_cond(((s == 1) & (df[m].values == 0)) * K, K, ds)
        k_rows.append(row)
    ko = np.array([own[i]["n_correct"] >= 6 for i in df.id])
    kq = np.array([qlab[i]["n_correct"] >= 6 for i in df.id])
    po = (ko == kq).mean()
    pe = ko.mean() * kq.mean() + (1 - ko.mean()) * (1 - kq.mean())
    k_rows[-1]["agreement_K_own_vs_reader"] = po
    k_rows[-1]["kappa_K_own_vs_reader"] = (po - pe) / (1 - pe)
KT = pd.DataFrame(k_rows)
C.save_table(KT, TAB, "m3_agent_K_under_reader_prompt")

# ------------------------------------------------------------------ summary
summ = {
    "e4_questions": int(len(DSV)), "agents_with_cap_runs": [C.AGENT_NAME[a] for a in E4AG],
    "cap_matched_cover": CAP[CAP.metric == "cover"][["agent", "baseline", "cap", "agent_acc", "baseline_acc", "diff_pts", "diff_lo", "diff_hi"]].round(4).to_dict("records"),
    "call_matched_cover": MATCH[MATCH.metric == "cover"][["comparison", "agent", "baseline", "matched_calls", "agent_acc",
                                                          "baseline_acc_at_calls", "diff_pts", "diff_lo", "diff_hi", "note"]].round(4).to_dict("records"),
    "in_domain_vs_ood_cover": SPLIT[SPLIT.metric == "cover"].round(4).to_dict("records"),
    "agent_K_table": KT.round(4).to_dict("records"),
    "label_prompt_check": "wts.runner -> wts.labels.necessity_labels(llm, ...) for every model tag in the label config: "
                          "messages = [system: prompts.SYSTEM, user: prompts.closed_book(question)], 8 samples at T=1, 32 tokens.",
}
C.jdump(summ, os.path.join(OUT, "m2_m3_summary.json"))
print(CAP[(CAP.metric == "cover")][["agent", "baseline", "cap", "agent_acc", "baseline_acc", "diff_pts", "diff_lo", "diff_hi"]].round(3).to_string())
print(MATCH[MATCH.metric == "cover"][["agent", "baseline", "matched_calls", "agent_acc", "baseline_acc_at_calls", "diff_pts", "diff_lo", "diff_hi", "note"]].round(3).to_string())
print(SPLIT[SPLIT.metric == "cover"][["policy", "acc_id", "acc_ood", "d_vs_always_id_pts", "d_vs_always_ood_pts", "gap_id_minus_ood_vs_always_pts", "gap_lo", "gap_hi"]].round(3).to_string())
print(KT.round(3).to_string())
