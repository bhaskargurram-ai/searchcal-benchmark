#!/usr/bin/env python3
"""08 - Tuned step-level baselines (TACL A6): threshold sweep on the main questions, one frozen threshold on fresh.

FLARE (theta in 0.1, 0.2, ..., 0.9) and DRAGIN-lite (theta in 0.5, 0.75, ..., 2.5), both readers, the paper's
implementation (wts.methods.active) and retriever (E5-base-v2 over Wikipedia-2018, IVF-PQ + exact re-rank, as E1).
  phase 1  every theta on the 3,000 main questions;
  phase 2  for each method, the theta maximising U = acc - 0.1 x calls (macro over datasets, cover match) on all main
           questions is frozen (the ingestion script also reports a 5-fold cross-fitted main-run estimate);
  phase 3  the frozen theta, once, on the 3,000 fresh questions.
-> outputs/sweep/{qwen,llama}_main.jsonl.gz, {qwen,llama}_fresh.jsonl.gz, outputs/sweep/selected_theta.json

usage: python 08_flare_dragin_sweep.py [--flare 0.1,...,0.9] [--dragin 0.5,...,2.5] [--batch 256]
"""
import argparse
import json
import os
import sys

import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--flare", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
ap.add_argument("--dragin", default="0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5")
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--only", default=None)
a = ap.parse_args()
key = K.per_model(sys.argv, list(K.READERS))
tag, hf = K.READERS[key]
GRID = {"flare": [float(x) for x in a.flare.split(",")], "dragin_lite": [float(x) for x in a.dragin.split(",")]}
OUTD = os.path.join(K.OUT, "sweep")
P_MAIN, P_FRESH = os.path.join(OUTD, f"{key}_main.jsonl.gz"), os.path.join(OUTD, f"{key}_fresh.jsonl.gz")
P_SEL = os.path.join(OUTD, f"{key}_selected_theta.json")
if os.path.exists(P_MAIN) and os.path.exists(P_FRESH):
    print(f"[skip] {key}: done")
    sys.exit(0)

from wts.methods import Ctx  # noqa: E402
from wts.runner import build_retriever, run_method  # noqa: E402

RCFG = {"kind": "e5", "name": "e5", "index": K.IVF, "corpus": K.WIKI, "flat_index": K.FLAT, "nprobe": 256, "refine": 50}
llm = K.load_llm(hf, gpu_mem=0.70)
retr = build_retriever(RCFG)


def run(split, methods):
    exs = K.questions(split)
    by_ds = {}
    for e in exs:
        by_ds.setdefault(e.dataset, []).append(e)
    rows = []
    for m in methods:
        T = K.Timer("08_flare_dragin_sweep", f"{key} {split} {m}")
        for ds, xs in by_ds.items():
            ctx = Ctx(llm=llm, retriever=retr, k=None, max_calls=None, abstain_prompt=False, seed=0)
            run_method(m, xs, ctx, os.path.join(K.WORK, "sweep", key, split, ds, m.replace("@", "_at_") + ".jsonl"), batch=a.batch)
        got = []
        for ds, xs in by_ds.items():
            g = {r["id"]: r for r in K.jl_read(os.path.join(K.WORK, "sweep", key, split, ds, m.replace("@", "_at_") + ".jsonl"))}
            for e in xs:
                r = g[e.id]
                got.append({"id": e.id, "dataset": ds, "reader": tag, "split": split, "method": m.split("@")[0],
                            "theta": float(m.split("@")[1]), "answer": r.get("answer", ""), "n_calls": r.get("n_calls", 0),
                            "cover": K.score_cover(r.get("answer", ""), e.answers), "wb": K.score_wb(r.get("answer", ""), e.answers),
                            "gen_tokens": r.get("gen_tokens"), "prompt_tokens": r.get("prompt_tokens")})
        T.log(n_questions=len(got), extra={"reader": tag, "method": m, "mean_calls": sum(x["n_calls"] for x in got) / len(got),
                                           "acc_cover": sum(x["cover"] for x in got) / len(got)})
        rows += got
    return rows


def macro(rows, f):
    ds = sorted({r["dataset"] for r in rows})
    return sum(sum(f(r) for r in rows if r["dataset"] == d) / sum(1 for r in rows if r["dataset"] == d) for d in ds) / len(ds)


if not os.path.exists(P_MAIN):
    K.jl_write(P_MAIN, run("main", [f"{m}@{t}" for m, ts in GRID.items() for t in ts]))
main = K.jl_read(P_MAIN)
sel = {}
for m, ts in GRID.items():
    u = {t: macro([r for r in main if r["method"] == m and r["theta"] == t], lambda r: r["cover"] - a.lam * r["n_calls"]) for t in ts}
    sel[m] = {"theta": max(u, key=lambda t: (u[t], -t)), "utility_by_theta": u, "lambda": a.lam}
json.dump({"reader": tag, **sel}, open(P_SEL, "w"), indent=1)
print(f"{key}: selected", {m: v["theta"] for m, v in sel.items()}, flush=True)
K.jl_write(P_FRESH, run("fresh", [f"{m}@{v['theta']}" for m, v in sel.items()]))
K.drop_model_cache(hf)
