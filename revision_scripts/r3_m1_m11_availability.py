#!/usr/bin/env python3
"""R3-M1 / Q6 and R3-M11: what can be rebuilt from the archived runs, and the whole-word-primary tables (CPU only).

M1: K/A/U labels come from 8 closed-book samples at T = 1 scored by cover match. The label files keep, per
question, only the count of correct samples, the greedy answer and the consistency score; the eight sample texts
were not saved (checked below over every label file). So whole-word K/A/U labels cannot be rebuilt on CPU. The
whole-word-primary versions of Tables 6, 9 and 11 below score every answer by whole-word match while K/A/U (and
therefore OSR, USR, HR and RH's known set) stay the archived cover-match labels, until the RunPod disjoint-sample
rerun (runpod_gpu_kit/02_disjoint_self_consistency.py) saves the sample texts.

M11: the E3 retriever runs keep each call's passage IDs but not the passage texts, and the agents' transcripts do
not contain the injected passages (checked below), so whether a gold answer was in the top k cannot be computed on
CPU. The RunPod retrieval script (01_qpp_retrieval_scores.py) looks the saved IDs up in the corpus and writes
per-call gold-in-top-k flags; this script writes the inventory of saved IDs it will use.

usage: python r3_m1_m11_availability.py OUT_DIR RUNS
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402

OUT, RUNS = sys.argv[1:3]
TAB = os.path.join(OUT, "tables")
INJECT = ["<information>", "<context>", "<result>", "<|begin_of_documents|>", "Retrieved:", "Document"]

# ------------------------------------------------------------------ M1: label sample texts?
lab_keys, n_lab = set(), 0
for f in glob.glob(os.path.join(RUNS, "labels", "*", "*.jsonl")):
    for r in C.jl(f):
        lab_keys |= set(r)
        n_lab += 1
has_samples = any(k in lab_keys for k in ("samples", "sample_texts", "answers", "texts"))

L = pd.read_csv(os.path.join(TAB, "m1_leaderboard_by_metric.csv"))
t6 = L[["block", "method", "acc_wb", "acc_wb_lo", "acc_wb_hi", "single_wb", "multi_wb", "calls", "osr", "usr", "rh_wb",
        "tokens_per_correct_wb", "acc_cover"]].copy()
t6["rank_wb"] = t6.groupby("block").acc_wb.rank(ascending=False, method="min")
t6["rank_cover"] = t6.groupby("block").acc_cover.rank(ascending=False, method="min")
t6.insert(0, "table", "Table 6 (whole-word primary)")
T9 = pd.read_csv(os.path.join(TAB, "m1_table9_fresh_gates_by_metric.csv"))
t9 = T9[T9.metric == "wb"][["reader", "gate", "pre_specified", "calls_cv_oof", "calls_fresh", "acc", "acc_lo", "acc_hi",
                            "d_vs_always_pts", "d_vs_always_lo", "d_vs_always_hi", "d_vs_random_pts", "d_vs_random_lo",
                            "d_vs_random_hi"]].copy()
t9.insert(0, "table", "Table 9 (whole-word primary)")
H = pd.read_csv(os.path.join(TAB, "m1_table11_harm_rates_by_metric.csv"))
t11 = H[H.metric == "wb"][["quantity", "who", "point", "ci_lo", "ci_hi", "point_given_greedy_cb_correct_same_metric",
                           "ci2_lo", "ci2_hi", "n_known", "n_known_cb_correct_metric"]].copy()
t11.insert(0, "table", "Table 11 (whole-word primary)")
NOTE = ("wb scores every answer; K/A/U labels (and so OSR, USR and the known set behind HR/RH) remain the archived "
        "8-sample cover-match counts until the RunPod disjoint-sample rerun saves the sample texts")
ALL = pd.concat([t6, t9, t11], ignore_index=True)
ALL["note"] = NOTE
ALL.to_csv(os.path.join(TAB, "r3_m1_wb_primary_tables.csv"), index=False)
md = [f"# Whole-word-primary Tables 6, 9 and 11\n\nLabel sample texts archived: **{has_samples}** "
      f"(fields in {n_lab:,} label records: {', '.join(sorted(lab_keys))}). {NOTE}.\n"]
for name, df in [("Table 6", t6), ("Table 9", t9), ("Table 11", t11)]:
    md.append(f"\n## {name}\n\n" + df.drop(columns="table").to_markdown(index=False, floatfmt=".4f"))
open(os.path.join(TAB, "r3_m1_wb_primary_tables.md"), "w").write("\n".join(md) + "\n")

# ------------------------------------------------------------------ M11: gold-in-top-k inputs
inv = []
for f in sorted(glob.glob(os.path.join(RUNS, "e3", "*", "*", "*", "*.jsonl"))):
    parts = f.split(os.sep)
    model, retr, ds, meth = parts[-4], parts[-3], parts[-2], parts[-1][:-6]
    rs = C.jl(f)
    keys = set().union(*[set(r) for r in rs])
    text_in_record = any(k in keys for k in ("docs", "passages", "doc_texts", "contexts"))
    inj = np.mean([any(m in (r.get("transcript") or "") for m in INJECT) for r in rs])
    inv.append({"system": model, "method": meth, "retriever": retr, "dataset": ds, "questions": len(rs),
                "calls": int(sum(r.get("n_calls", 0) for r in rs)),
                "doc_ids_saved": int(sum(len(x) for r in rs for x in (r.get("doc_ids") or []))),
                "passage_text_saved": bool(text_in_record), "share_transcripts_with_injected_passages": float(inj)})
INV = pd.DataFrame(inv)
G = (INV.groupby(["system", "method", "retriever"]).agg(questions=("questions", "sum"), calls=("calls", "sum"),
                                                        doc_ids_saved=("doc_ids_saved", "sum"),
                                                        passage_text_saved=("passage_text_saved", "any"),
                                                        share_transcripts_with_injected_passages=("share_transcripts_with_injected_passages", "max"))
       .reset_index())
G["gold_in_topk_computable_on_cpu"] = False
G["where_computed"] = "runpod_gpu_kit/01_qpp_retrieval_scores.py -> outputs/qpp_scores/e3_gold_in_topk.jsonl.gz"
C.save_table(G, TAB, "r3_m11_gold_in_topk")
C.jdump({"label_sample_texts_archived": has_samples, "label_fields": sorted(lab_keys), "label_records": n_lab,
         "e3_passage_text_saved": bool(G.passage_text_saved.any()),
         "e3_transcripts_with_injected_passages_max_share": float(G.share_transcripts_with_injected_passages.max()),
         "e3_doc_ids_saved": int(G.doc_ids_saved.sum())}, os.path.join(OUT, "r3_m1_m11_summary.json"))
print("label sample texts archived:", has_samples, sorted(lab_keys))
print(G.to_string())
