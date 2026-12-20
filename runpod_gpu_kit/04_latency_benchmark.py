#!/usr/bin/env python3
"""04 - Wall-clock latency per question (M4 / M13).

200 stratified main questions (data/latency200_ids.json), one question at a time (batch size 1, so each latency is
that question's own wall clock), after 3 untimed warm-up questions per policy, on the same GPU:
  Qwen2.5-7B-Instruct reader: closed book; always retrieve (one call, top 5); mean-logprob gate (closed-book draft,
  retrieve if -mean log-prob > tau, tau as frozen in the paper); learned necessity gate (LR, D features: the draft plus
  the verbal-confidence and need-search prompts, plus one prefill pass standing in for the hidden-state probe;
  retrieve per the gate's released cross-validated decision for that question); IRCoT; FLARE (theta 0.5).
  Search-R1 checkpoint: Search-R1.
Retrieval is the paper's E5 stack (IVF-PQ, nprobe 256, exact re-rank of the top k x 50). Every LLM call is timed as
"draft" (closed-book pass a gate makes before deciding) or "generation" (all other LLM calls); every search call
(query encoding + index search + passage fetch) as "retrieval"; the rest of the wall clock is "other".
-> outputs/latency/latency_per_question.csv, outputs/latency/latency_summary.csv

usage: python 04_latency_benchmark.py [--warmup 3]
"""
import argparse
import json
import os
import sys
import time

import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--only", default=None)
a = ap.parse_args()
GROUPS = {"qwen": ["closed_book", "always_retrieve", "gate_mean_logprob", "gate_learned_necessity", "ircot", "flare@0.5"],
          "searchr1": ["searchr1"]}
key = K.per_model(sys.argv, list(GROUPS))
tag, hf = K.READERS["qwen"] if key == "qwen" else K.AGENTS["searchr1"]
OUTD = os.path.join(K.OUT, "latency")
part = os.path.join(OUTD, f"_per_question_{key}.csv")
if os.path.exists(part):
    print(f"[skip] {part} exists")
    sys.exit(0)

import pandas as pd  # noqa: E402
from wts.methods import Ctx, build_method  # noqa: E402
from wts.methods.baselines import ClosedBook, SingleRAG  # noqa: E402
from wts.runner import build_retriever  # noqa: E402

exs = K.questions("latency200")
params = json.load(open(os.path.join(K.DATA, "gate_params.json")))
dec_learned = json.load(open(os.path.join(K.DATA, "latency200_decisions.json")))


class Meter:
    def __init__(self):
        self.phase, self.b = None, {}

    def add(self, k, dt):
        self.b[k] = self.b.get(k, 0.0) + dt


M = Meter()
llm = K.load_llm(hf, gpu_mem=0.75)
retr = build_retriever({"kind": "e5", "name": "e5", "index": K.IVF, "corpus": K.WIKI, "flat_index": K.FLAT, "nprobe": 256, "refine": 50})
_gen, _search = llm.generate, retr.search


def gen(*args, **kw):
    t = time.perf_counter()
    r = _gen(*args, **kw)
    M.add(M.phase or "generation", time.perf_counter() - t)
    return r


def search(*args, **kw):
    t = time.perf_counter()
    r = _search(*args, **kw)
    M.add("retrieval", time.perf_counter() - t)
    return r


llm.generate, retr.search = gen, search
ctx = Ctx(llm=llm, retriever=retr, k=None, max_calls=None, abstain_prompt=False, seed=0)
cb_plain, cb_sig, rag = ClosedBook(signals=False), ClosedBook(signals=True), SingleRAG()
tau = params["qwen2.5-7b-it"]["mean_logprob_tau"]


def run_one(pol, e):
    """Returns (answer, calls, retrieved)."""
    if pol == "closed_book":
        t = cb_plain.run([e], ctx)[0]
        return t.answer, 0, False
    if pol == "always_retrieve":
        t = rag.run([e], ctx)[0]
        return t.answer, 1, True
    if pol in ("gate_mean_logprob", "gate_learned_necessity"):
        M.phase = "draft"
        if pol == "gate_mean_logprob":
            d = cb_plain.run([e], ctx)[0]
            go = -d.extra["mean_logprob"] > tau
        else:
            d = cb_sig.run([e], ctx)[0]
            from wts import prompts as Pm
            p = llm.chat([{"role": "system", "content": Pm.SYSTEM}, {"role": "user", "content": Pm.closed_book(e.question)}])
            llm.generate([p], max_tokens=1, temperature=0.0)            # stands in for the probe's forward pass
            go = bool(dec_learned[e.id])
        M.phase = None
        if not go:
            return d.answer, 0, False
        t = rag.run([e], ctx)[0]
        return t.answer, 1, True
    t = build_method(pol).run([e], ctx)[0]
    return t.answer, t.n_calls, t.n_calls > 0


rows = []
T = K.Timer("04_latency_benchmark", f"{key}: {', '.join(GROUPS[key])}")
gpu = K.gpu_info()
for pol in GROUPS[key]:
    for e in exs[: a.warmup]:
        run_one(pol, e)
    for e in exs:
        M.b, M.phase = {}, None
        t0 = time.perf_counter()
        ans, calls, retrieved = run_one(pol, e)
        tot = time.perf_counter() - t0
        b = {k: 1000 * v for k, v in M.b.items()}
        rows.append({"policy": pol, "model": tag, "id": e.id, "dataset": e.dataset, "total_ms": 1000 * tot,
                     "draft_ms": b.get("draft", 0.0), "retrieval_ms": b.get("retrieval", 0.0), "generation_ms": b.get("generation", 0.0),
                     "other_ms": 1000 * tot - sum(b.values()), "calls": calls, "retrieved": retrieved,
                     "cover": K.score_cover(ans, e.answers), "wb": K.score_wb(ans, e.answers),
                     "gpu": gpu["gpus"][0]["name"] if gpu["gpus"] else "unknown"})
    print(f"{pol}: done", flush=True)
os.makedirs(OUTD, exist_ok=True)
pd.DataFrame(rows).to_csv(part, index=False)
T.log(n_questions=len(rows), per_question_ms=[r["total_ms"] for r in rows], extra={"policies": GROUPS[key]})

# summary over every finished group
allp = [os.path.join(OUTD, f) for f in os.listdir(OUTD) if f.startswith("_per_question_")]
D = pd.concat([pd.read_csv(p) for p in allp], ignore_index=True)
D.to_csv(os.path.join(OUTD, "latency_per_question.csv"), index=False)
S = D.groupby(["policy", "model", "gpu"]).agg(
    n=("total_ms", "size"), mean_ms=("total_ms", "mean"), median_ms=("total_ms", "median"),
    p90_ms=("total_ms", lambda x: x.quantile(.9)), draft_ms=("draft_ms", "mean"), retrieval_ms=("retrieval_ms", "mean"),
    generation_ms=("generation_ms", "mean"), other_ms=("other_ms", "mean"), calls=("calls", "mean"),
    search_rate=("retrieved", "mean"), acc_cover=("cover", "mean"), acc_wb=("wb", "mean")).reset_index()
S.to_csv(os.path.join(OUTD, "latency_summary.csv"), index=False)
print(S.round(1).to_string())
K.drop_model_cache(hf)
