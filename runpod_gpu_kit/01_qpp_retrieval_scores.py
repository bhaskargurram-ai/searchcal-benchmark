#!/usr/bin/env python3
"""01 - Retrieval-side scores for QPP gates (M3 / Q5) and gold-in-top-k for the E3 runs (M11). No reader LLM.

A. Exact e5-base-v2 search ("query: " prefix, normalised, inner product = cosine) over Search-R1's Wikipedia-2018
   e5_Flat.index for the 3,000 main and 3,000 fresh questions. The GPU scans the 21M vectors once in fp16 chunks
   and keeps the top 100 per question; those 100 are then re-scored exactly in fp32 from the memory-mapped index.
   Per question: top-10 passage IDs and exact scores, top-1, top-2, top-1 minus top-2 margin, mean and SD of the
   top-10 and top-100 scores, the corpus score (question . mean passage vector), NQC (SD of top-100 / |corpus
   score|), WIG-style mean(top-k) minus corpus score (k = 5, 10), gold-in-top-k flags (k = 1, 3, 5, 10; normalised
   gold substring of title + text, the same test as the gold-removed retriever), and agreement with the top-5 IDs the
   original run retrieved through IVF-PQ + exact re-ranking.
   -> outputs/qpp_scores/{main,fresh}_e5_scores.jsonl.gz
B. For every saved E3 search call (system x retriever x question), whether any retrieved passage contains a gold
   answer: E5 and E5-degraded IDs are looked up in wiki-18.jsonl; BM25 and BM25 + E5-rerank IDs in Pyserini's
   prebuilt wikipedia-dpr-100w index.  -> outputs/qpp_scores/e3_gold_in_topk.jsonl.gz

Resumable: the GPU scan checkpoints to $SC_WORK/qpp_scan.pt; finished output files are skipped.
usage: python 01_qpp_retrieval_scores.py [--chunk 1000000] [--qbatch 2048] [--deep 100] [--skip-e3]
"""
import argparse
import os
import time

import numpy as np

import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--chunk", type=int, default=1_000_000)
ap.add_argument("--qbatch", type=int, default=2048)
ap.add_argument("--deep", type=int, default=100)
ap.add_argument("--skip-e3", action="store_true")
a = ap.parse_args()
OUTD = os.path.join(K.OUT, "qpp_scores")
os.makedirs(OUTD, exist_ok=True)
os.makedirs(K.WORK, exist_ok=True)
P_MAIN, P_FRESH = os.path.join(OUTD, "main_e5_scores.jsonl.gz"), os.path.join(OUTD, "fresh_e5_scores.jsonl.gz")


def docstore():
    from wts.retrieval import DocStore
    return DocStore(K.WIKI)


# ------------------------------------------------------------------ A. exact search + QPP features
def part_a():
    import torch
    from wts.retrieval import E5Encoder, flat_vectors

    exs = {s: K.questions(s) for s in ("main", "fresh")}
    meta = {r["id"]: r for s in ("main", "fresh") for r in K.jl_read(os.path.join(K.DATA, f"questions_{s}.jsonl.gz"))}
    allq = exs["main"] + exs["fresh"]
    T = K.Timer("01_qpp_retrieval_scores", "exact e5 search, main + fresh")
    t_enc = time.time()
    enc = E5Encoder("intfloat/e5-base-v2", device=K.device())
    Q = enc.queries([e.question for e in allq])
    enc_ms = 1000 * (time.time() - t_enc) / len(allq)
    xb = flat_vectors(K.FLAT)
    n, d = xb.shape
    dev = torch.device(K.device())
    half = torch.float32 if K.MOCK else torch.float16
    ck = os.path.join(K.WORK, "qpp_scan.pt")
    if os.path.exists(ck):
        st = torch.load(ck)                                # tensors only, so the safe weights_only load works
        best_s, best_i, sumv, lo0 = st["s"].to(dev), st["i"].to(dev), st["sum"].numpy(), int(st["next"])
        print(f"resuming scan at {lo0:,}/{n:,}", flush=True)
    else:
        best_s = torch.full((len(Q), a.deep), -float("inf"), device=dev)
        best_i = torch.full((len(Q), a.deep), -1, dtype=torch.long, device=dev)
        sumv, lo0 = np.zeros(d, np.float64), 0
    Qt = torch.from_numpy(Q).to(dev, half)
    t_scan = time.time()
    for k, lo in enumerate(range(lo0, n, a.chunk)):
        hi = min(lo + a.chunk, n)
        chunk = np.array(xb[lo:hi], dtype=np.float32)          # a writable copy of the memory-mapped block
        sumv += chunk.sum(0, dtype=np.float64)
        Ct = torch.from_numpy(chunk).to(dev, half)
        for q0 in range(0, len(Q), a.qbatch):
            q1 = min(q0 + a.qbatch, len(Q))
            s = (Qt[q0:q1] @ Ct.T).float()
            v, i = torch.topk(s, min(a.deep, s.shape[1]), dim=1)
            cs = torch.cat([best_s[q0:q1], v], 1)
            ci = torch.cat([best_i[q0:q1], i + lo], 1)
            v2, j = torch.topk(cs, a.deep, dim=1)
            best_s[q0:q1], best_i[q0:q1] = v2, torch.gather(ci, 1, j)
        del Ct
        if k % 5 == 4 or hi == n:
            torch.save({"s": best_s.cpu(), "i": best_i.cpu(), "sum": torch.from_numpy(sumv), "next": torch.tensor(hi)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        print(f"scan {hi:,}/{n:,} ({time.time() - t_scan:.0f}s)", flush=True)
    mu = (sumv / n).astype(np.float32)
    cand = best_i.cpu().numpy()
    ds = docstore()
    rows = {"main": [], "fresh": []}
    for qi, e in enumerate(allq):
        idx = np.sort(cand[qi][cand[qi] >= 0])
        sc = np.asarray(xb[idx], dtype=np.float32) @ Q[qi]                  # exact fp32 re-scoring
        order = np.argsort(-sc)
        idx, sc = idx[order], sc[order]
        docs = [ds.get(int(i)) for i in idx[:10]]
        ids10 = [dd["id"] for dd in docs]
        gold = [K.gold_in_text(f"{dd['title']} {dd['text']}", e.answers) for dd in docs]
        corpus = float(Q[qi] @ mu)
        e1 = meta[e.id].get("e1_top5_doc_ids") or []
        r = {"split": "main" if qi < len(exs["main"]) else "fresh", "id": e.id, "dataset": e.dataset,
             "top10_ids": ids10, "top10_rows": [int(i) for i in idx[:10]], "top10_scores": [float(x) for x in sc[:10]],
             "top1": float(sc[0]), "top2": float(sc[1]), "margin12": float(sc[0] - sc[1]),
             "mean_top10": float(sc[:10].mean()), "std_top10": float(sc[:10].std()),
             "mean_top100": float(sc.mean()), "std_top100": float(sc.std()), "corpus_score": corpus,
             "nqc_top100": float(sc.std() / abs(corpus)) if corpus else None,
             "wig_top5": float(sc[:5].mean() - corpus), "wig_top10": float(sc[:10].mean() - corpus),
             **{f"gold_in_top{k}": float(max(gold[:k])) for k in (1, 3, 5, 10)},
             "e1_top5_overlap": (len(set(ids10[:5]) & set(map(str, e1))) / 5) if e1 else None,
             "e1_top1_same": (ids10[0] == str(e1[0])) if e1 else None}
        rows[r["split"]].append(r)
    K.jl_write(P_MAIN, rows["main"])
    K.jl_write(P_FRESH, rows["fresh"])
    T.log(n_questions=len(allq), extra={"query_encoding_ms_per_question": round(enc_ms, 3), "corpus_vectors": int(n),
                                        "scan_s": round(time.time() - t_scan, 1), "chunk": a.chunk})


# ------------------------------------------------------------------ B. gold-in-top-k for saved E3 calls
def part_b():
    from wts.retrieval import parse_contents

    P = os.path.join(OUTD, "e3_gold_in_topk.jsonl.gz")
    if os.path.exists(P):
        print("[skip] e3_gold_in_topk exists")
        return
    T = K.Timer("01_qpp_retrieval_scores", "e3 gold-in-top-k lookup")
    rows = K.jl_read(os.path.join(K.DATA, "e3_doc_ids.jsonl.gz"))
    rows = rows[:3000] if K.MOCK else rows
    ds = docstore()
    # wiki-18 row index vs the saved "id" field: detect the offset on saved E5 IDs before trusting it
    sample = [x for r in rows if r["retriever"].startswith("e5") for c in r["calls"] for x in c][:200]
    off = 0 if K.MOCK else next((o for o in (0, -1, 1) if all(ds.get(int(x) + o)["id"] == str(x) for x in sample)), None)
    if off is None:
        raise SystemExit("cannot map saved E5 passage IDs to wiki-18.jsonl rows; check SC_DATA/wiki-18.jsonl")
    try:
        from pyserini.search.lucene import LuceneSearcher
        bm = None if K.MOCK else LuceneSearcher.from_prebuilt_index("wikipedia-dpr-100w")
    except Exception as e:  # noqa: BLE001
        if not K.MOCK:
            raise SystemExit(f"Pyserini prebuilt index wikipedia-dpr-100w unavailable ({e!r}); see RUNPOD_README.md")
    cache = {}

    def text(retr, did):
        key = (retr.startswith("bm25"), did)
        if key not in cache:
            if K.MOCK:                                  # fake corpus: wrap the real IDs into it
                dd = ds.get(int(did) % len(ds))
                cache[key] = f"{dd['title']} {dd['text']}"
            elif key[0]:
                import json as _j
                raw = _j.loads(bm.doc(str(did)).raw())
                c = raw.get("contents") or raw.get("text", "")
                t, x = (raw["title"], raw.get("text", c)) if "title" in raw else parse_contents(c)
                cache[key] = f"{t} {x}"
            else:
                dd = ds.get(int(did) + off)
                cache[key] = f"{dd['title']} {dd['text']}"
        return cache[key]

    out = []
    for r in rows:
        per_call = [float(any(K.gold_in_text(text(r["retriever"], did), r["answers"]) for did in c)) for c in r["calls"]]
        first_doc = [K.gold_in_text(text(r["retriever"], c[0]), r["answers"]) if c else 0.0 for c in r["calls"]]
        out.append({k: r[k] for k in ("system", "method", "retriever", "dataset", "id")} |
                   {"n_calls": len(r["calls"]), "gold_in_call": per_call, "gold_top1_in_call": first_doc,
                    "gold_any_call": float(max(per_call)) if per_call else 0.0,
                    "gold_first_call": per_call[0] if per_call else 0.0})
    K.jl_write(P, out)
    T.log(n_questions=len(out), extra={"e5_row_offset": off, "distinct_passages_looked_up": len(cache)})


if __name__ == "__main__":
    if os.path.exists(P_MAIN) and os.path.exists(P_FRESH):
        print("[skip] main/fresh QPP scores exist")
    else:
        part_a()
    if not a.skip_e3:
        part_b()
