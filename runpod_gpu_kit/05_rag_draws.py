#!/usr/bin/env python3
"""05 - Repeated single-retrieval answers (TACL A1) and single-retrieval answers on the exact index (TACL A3).

For each reader (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct) and each of the 3,000 main and 3,000 fresh questions,
with the paper's single-retrieval prompt (wts.methods.baselines.SingleRAG: system prompt, prompts.rag, top 5 passages,
32 tokens, stop at newline, no abstention instruction):
  ivf    the top-5 passages of the archived single-retrieval call (IVF-PQ + exact re-rank, data/r4/rag_doc_ids):
         one greedy answer (drift check against the archived a1) and 8 answers at temperature 1, top-p 1 - the same
         decoding as the closed-book label samples - so p1 can be estimated as the share of correct draws;
  exact  the top-5 passages of the exact flat search of Round 3: one greedy answer (the a1 of TACL A3), and with
         --exact-draws also 8 sampled answers.
Every text is saved with its cover and whole-word correctness.
-> outputs/rag_draws/{qwen,llama}_{main,fresh}.jsonl.gz

usage: python 05_rag_draws.py [--seed 20261221] [--batch 256] [--exact-draws]
"""
import argparse
import gzip
import json
import os
import sys

import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=20261221)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--draws", type=int, default=8)
ap.add_argument("--exact-draws", action="store_true")
ap.add_argument("--only", default=None)
a = ap.parse_args()
key = K.per_model(sys.argv, list(K.READERS))
tag, hf = K.READERS[key]
IDS = json.load(gzip.open(os.path.join(K.R4, "rag_doc_ids.json.gz"), "rt"))
todo_splits = [s for s in ("main", "fresh") if not os.path.exists(os.path.join(K.OUT, "rag_draws", f"{key}_{s}.jsonl.gz"))]
if not todo_splits:
    print(f"[skip] {key}: done")
    sys.exit(0)

from wts import prompts as Pm  # noqa: E402
from wts.methods.base import fmt_docs_plain  # noqa: E402
from wts.methods.baselines import clean_short  # noqa: E402
from wts.retrieval import DocStore  # noqa: E402

store = DocStore(K.WIKI)
llm = None


def docs(ids):
    return [store.get(int(i) % len(store) if K.MOCK else int(i)) for i in ids]


def scored(text, golds):
    t = clean_short(text)
    return {"text": t, "cover": K.score_cover(t, golds), "wb": K.score_wb(t, golds)}


for split in todo_splits:
    exs = K.questions(split)
    part = os.path.join(K.WORK, "rag_draws", f"{key}_{split}.jsonl")
    done = {r["id"] for r in K.jl_read(part)}
    todo = [e for e in exs if e.id not in done]
    T = K.Timer("05_rag_draws", f"{key} {split}: {len(todo)} questions")
    if todo and llm is None:
        llm = K.load_llm(hf)
    os.makedirs(os.path.dirname(part), exist_ok=True)
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        out = {e.id: {"id": e.id, "dataset": e.dataset, "reader": tag, "split": split, "seed": a.seed + i} for e in chunk}
        for arm in ("ivf", "exact"):
            ps = [llm.chat([{"role": "system", "content": Pm.SYSTEM},
                            {"role": "user", "content": Pm.rag(e.question, fmt_docs_plain(docs(IDS[split][e.id][arm])), False)}])
                  for e in chunk]
            greedy = llm.generate(ps, max_tokens=32, temperature=0.0, stop=["\n"])
            for e, g in zip(chunk, greedy):
                out[e.id][f"doc_ids_{arm}"] = IDS[split][e.id][arm]
                out[e.id][f"greedy_{arm}"] = scored(g[0].text, e.answers)
            if arm == "ivf" or a.exact_draws:
                samp = llm.generate(ps, max_tokens=32, temperature=1.0, top_p=1.0, n=a.draws, stop=["\n"], seed=a.seed + i)
                for e, gs in zip(chunk, samp):
                    d = [scored(g.text, e.answers) for g in gs]
                    out[e.id][f"draws_{arm}"] = d
                    out[e.id][f"n_correct_{arm}_cover"] = int(sum(x["cover"] for x in d))
                    out[e.id][f"n_correct_{arm}_wb"] = int(sum(x["wb"] for x in d))
        with open(part, "a") as f:
            for e in chunk:
                f.write(json.dumps(out[e.id]) + "\n")
        print(f"{key} {split}: {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)
    rows = {r["id"]: r for r in K.jl_read(part)}
    assert all(e.id in rows for e in exs), "incomplete; re-run to resume"
    K.jl_write(os.path.join(K.OUT, "rag_draws", f"{key}_{split}.jsonl.gz"), [rows[e.id] for e in exs])
    T.log(n_questions=len(todo), extra={"reader": tag, "split": split, "draws": a.draws, "exact_draws": a.exact_draws})
if llm is not None:
    K.drop_model_cache(hf)
