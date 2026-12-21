#!/usr/bin/env python3
"""03 - Agent controls (M5 / Q8): direct-answer prompt and retriever stack, for ReSearch, R1-Searcher, StepSearch.

Questions: 600 main questions, 100 per dataset (seed 0; data/subset600_ids.json). Each agent runs with its released
checkpoint and the paper's inference protocol (wts.methods.agents: prompt, stop strings, top-k, max turns, greedy).
Arms (each -> outputs/agent_controls/<agent>__<arm>.jsonl.gz, with cover and whole-word scores added):
  e5_baseline  the E1 setting re-run on this pod (E5-base-v2 over Wikipedia-2018, IVF-PQ + exact re-rank): checks
               drift against the released E1 rows for the same questions;
  e5_direct    the same, with one sentence appended to the question that explicitly allows answering without
               searching (DIRECT_HINT below);
  bm25         the original prompt with BM25 over the same DPR Wikipedia passages (Pyserini prebuilt index
               wikipedia-dpr-100w), the publicly reproducible alternative stack;
  native       R1-Searcher only, if you built its training stack (KILT-2019 Wikipedia, BGE-large-en-v1.5) and pass
               --r1-native-index/--r1-native-corpus; skipped otherwise.
ReSearch (E5-base-v2, Wikipedia Dec. 2018, top 5) and StepSearch (Search-R1's E5 stack, top 3) were trained with the
E5 stack, so for them e5_baseline IS the native stack (see RUNPOD_README.md).

usage: python 03_native_retriever_and_direct_prompt.py [--agents research,r1searcher,stepsearch] [--arms ...]
"""
import argparse
import dataclasses
import os
import sys

import common as K

DIRECT_HINT = ("\n(You may answer directly, without searching, if you are confident you already know the answer.)")
ap = argparse.ArgumentParser()
ap.add_argument("--agents", default="research,r1searcher,stepsearch")
ap.add_argument("--arms", default="e5_baseline,e5_direct,bm25,native")
ap.add_argument("--r1-native-index", default=os.environ.get("R1_NATIVE_INDEX"))
ap.add_argument("--r1-native-corpus", default=os.environ.get("R1_NATIVE_CORPUS"))
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--only", default=None)
a = ap.parse_args()
agents = a.agents.split(",")
key = K.per_model(sys.argv, agents)
tag, hf = K.AGENTS[key]
arms = [x for x in a.arms.split(",") if x != "native" or (key == "r1searcher" and a.r1_native_index)]
exs = K.questions("subset600")
by_ds = {}
for e in exs:
    by_ds.setdefault(e.dataset, []).append(e)


def final(arm):
    return os.path.join(K.OUT, "agent_controls", f"{key}__{arm}.jsonl.gz")


todo_arms = [arm for arm in arms if not os.path.exists(final(arm))]
if not todo_arms:
    print(f"[skip] {key}: all arms done")
    sys.exit(0)

from wts.methods import Ctx  # noqa: E402
from wts.methods import agents as AG  # noqa: E402
from wts.runner import build_retriever, run_method  # noqa: E402

AG.SPECS[f"{key}_direct"] = dataclasses.replace(
    AG.SPECS[key], name=f"{key}_direct",
    build=(lambda b: (lambda ctx, q: b(ctx, q.rstrip() + DIRECT_HINT)))(AG.SPECS[key].build))

RCFG = {"e5": {"kind": "e5", "name": "e5", "index": K.IVF, "corpus": K.WIKI, "flat_index": K.FLAT, "nprobe": 256, "refine": 50},
        "bm25": {"kind": "bm25", "name": "bm25", "prebuilt": "wikipedia-dpr-100w"},
        "native": {"kind": "e5", "name": "native", "encoder": "BAAI/bge-large-en-v1.5", "index": a.r1_native_index,
                   "corpus": a.r1_native_corpus}}
llm = K.load_llm(hf, gpu_mem=0.75)
retr = {}
for arm in todo_arms:
    rk = "e5" if arm.startswith("e5") else arm
    if rk not in retr:
        if rk == "native" and not K.MOCK:   # BGE query instruction instead of e5's "query: " prefix (as gpu_bundle/g2_native_retriever.py)
            import numpy as np
            from wts import retrieval as R
            def _q(self, qs, bs=256):
                return self.model.encode(["Represent this sentence for searching relevant passages: " + q for q in qs],
                                         batch_size=bs, normalize_embeddings=True, convert_to_numpy=True,
                                         show_progress_bar=False).astype(np.float32)
            R.E5Encoder.queries = _q
        retr[rk] = build_retriever(RCFG[rk])
    method = f"{key}_direct" if arm == "e5_direct" else key
    T = K.Timer("03_native_retriever_and_direct_prompt", f"{key} {arm}")
    for ds, xs in by_ds.items():
        path = os.path.join(K.WORK, "agent_controls", key, arm, ds, f"{method}.jsonl")
        ctx = Ctx(llm=llm, retriever=retr[rk], k=None, max_calls=None, abstain_prompt=False, seed=0)
        run_method(method, xs, ctx, path, batch=a.batch)
    rows = []
    for ds, xs in by_ds.items():
        got = {r["id"]: r for r in K.jl_read(os.path.join(K.WORK, "agent_controls", key, arm, ds, f"{method}.jsonl"))}
        for e in xs:
            r = got[e.id]
            r.update(arm=arm, agent=tag, retriever=rk, wb=K.score_wb(r.get("answer", ""), e.answers),
                     cover=K.score_cover(r.get("answer", ""), e.answers))
            rows.append(r)
    K.jl_write(final(arm), rows)
    T.log(n_questions=len(rows), extra={"agent": tag, "arm": arm, "mean_calls": sum(r.get("n_calls", 0) for r in rows) / len(rows),
                                        "acc_cover": sum(r["cover"] for r in rows) / len(rows)})
K.drop_model_cache(hf)
