#!/usr/bin/env python3
"""Builds runpod_gpu_kit/data/r4/ for the Round 4 (TACL) GPU jobs, from archived outputs only (CPU).

  rag_doc_ids.json.gz     per split and question: the top-5 passage IDs of the archived single-retrieval call
                          (IVF-PQ + exact re-rank; identical for both readers) and of the exact flat search (Round 3)
  judge600_ids.json       600 main questions for the judged subsample: per dataset 50 with Qwen label K (A, then U,
                          fill any shortfall) and the rest with label U, seed 0
  judge_items.jsonl.gz    what the judge reads for those 600 questions and both readers: the greedy closed-book
                          answer of the label run (a0), the archived single-retrieval answer (a1) and the 8 re-drawn
                          closed-book samples of set A (Round 3), with question and gold answers
  judge_calibration.jsonl.gz  human-labelled rows of the correctness audit, where both annotators agree: 200
                          match-disagreement rows (answer correct YES/NO) and the 180 harmful-flip rows turned into
                          answer-level labels (T: closed book correct, search wrong; S: both correct; C: both wrong)
  human200_ids.json       200 of the 600 (stratified by dataset) for an optional second human annotation
usage: python r4_build_kit_data.py OUT_DIR RUNS KIT_DIR
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipm_common as C  # noqa: E402
import r2_common as R  # noqa: E402

OUT, RUNS, KIT = sys.argv[1:4]
HELD = os.path.join(os.path.dirname(RUNS), "gpu", "raw_g6_heldout", "heldout")
D = os.path.join(KIT, "data", "r4")
os.makedirs(D, exist_ok=True)
fr = R.frames_cached(OUT, RUNS, HELD, os.path.join(os.path.dirname(RUNS), "r2_frames.pkl"))
jlz = lambda p: [json.loads(l) for l in gzip.open(p, "rt")]


def wjz(path, rows):
    with gzip.GzipFile(path, "wb", mtime=0) as g:
        g.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())


# ---- passage IDs
RP = os.path.join(OUT, "runpod_r3", "outputs", "qpp_scores")
ids = {}
for s in ("main", "fresh"):
    q = {r["id"]: r for r in jlz(os.path.join(RP, f"{s}_e5_scores.jsonl.gz"))}
    df = fr[(s, C.READERS[0])]
    ids[s] = {i: {"ivf": [int(x) for x in d], "exact": [int(x) for x in q[i]["top10_ids"][:5]]} for i, d in zip(df.id, df.doc_ids)}
with gzip.GzipFile(os.path.join(D, "rag_doc_ids.json.gz"), "wb", mtime=0) as g:
    g.write(json.dumps(ids, sort_keys=True).encode())

# ---- judged subsample
m = fr[("main", C.READERS[0])]
rng = np.random.default_rng(0)
pick = []
for d in C.DATASETS:
    x = m[m.dataset == d]
    k = x[x.n_correct >= 6].id.values
    a = x[(x.n_correct > 2) & (x.n_correct < 6)].id.values
    u = x[x.n_correct <= 2].id.values
    kk = list(rng.choice(k, min(50, len(k)), replace=False))
    if len(kk) < 50:                                   # MuSiQue has few known questions: A, then U, fill the gap
        kk += list(rng.choice(a, min(len(a), 50 - len(kk)), replace=False))
    uu = list(rng.choice(u, 100 - len(kk), replace=False))
    pick += kk + uu
pick = sorted(pick)
assert len(pick) == 600 and len(set(pick)) == 600
json.dump(pick, open(os.path.join(D, "judge600_ids.json"), "w"))
h200 = []
for d in C.DATASETS:
    xs = [i for i in pick if i.startswith(d + ":")]
    h200 += list(rng.choice(xs, 34 if d in ("nq", "triviaqa") else 33, replace=False))
json.dump(sorted(h200), open(os.path.join(D, "human200_ids.json"), "w"))

SC = {m_: {r["id"]: r for r in jlz(os.path.join(OUT, "runpod_r3", "outputs", "disjoint_sc", f"{k}_main_8samples.jsonl.gz"))}
      for k, m_ in (("qwen", "qwen2.5-7b-it"), ("llama", "llama3.1-8b-it"))}
items = []
for model in C.READERS:
    df = fr[("main", model)].set_index("id")
    lab = {r["id"]: r for ds in C.DATASETS for r in C.jl(os.path.join(RUNS, "labels", model, ds + ".jsonl"))}
    for i in pick:
        base = {"qid": i, "dataset": df.loc[i, "dataset"], "reader": model, "question": df.loc[i, "question"],
                "answers": list(df.loc[i, "gold"])}
        items.append({**base, "item": "a0", "answer": lab[i]["cb_greedy"]})
        items.append({**base, "item": "a1", "answer": df.loc[i, "rag_answer"]})
        for j, s in enumerate(SC[model][i]["samples_a"]):
            items.append({**base, "item": f"cb_sample_a{j}", "answer": s["text"]})
wjz(os.path.join(D, "judge_items.jsonl.gz"), items)

# ---- calibration rows with human labels (both annotators agree)
AUD = os.path.join(OUT, "audits")
H = pd.read_csv(os.path.join(OUT, "audits_human", "human_annotators_A_vs_B.csv"))
md = pd.read_csv(os.path.join(AUD, "audit_match_disagreements_sample.csv")).set_index("audit_id")
hr = pd.read_csv(os.path.join(AUD, "audit_hr_flips_sample.csv")).set_index("audit_id")
cal = []
for _, r in H[(H.column == "correct") & H.agree & H.annotator_A.isin(["YES", "NO"])].iterrows():
    x = md.loc[r.audit_id]
    cal.append({"cal_id": r.audit_id, "question": x.question, "answers": str(x.gold_answers).split("|"), "answer": str(x.answer),
                "human": "CORRECT" if r.annotator_A == "YES" else "INCORRECT"})
for _, r in H[(H.column == "label_class") & H.agree & H.annotator_A.isin(["T", "S", "C"])].iterrows():
    x = hr.loc[r.audit_id]
    cb_ok, s_ok = {"T": (1, 0), "S": (1, 1), "C": (0, 0)}[r.annotator_A]
    for side, ans, ok in (("cb", x.closed_book_answer, cb_ok), ("search", x.search_answer, s_ok)):
        cal.append({"cal_id": f"{r.audit_id}_{side}", "question": x.question, "answers": str(x.gold_answers).split("|"),
                    "answer": str(ans), "human": "CORRECT" if ok else "INCORRECT"})
wjz(os.path.join(D, "judge_calibration.jsonl.gz"), cal)
print(f"rag_doc_ids: {sum(len(v) for v in ids.values())} questions; judge items {len(items)}; calibration {len(cal)} "
      f"({sum(c['human'] == 'CORRECT' for c in cal)} correct); human200 {len(h200)}")
