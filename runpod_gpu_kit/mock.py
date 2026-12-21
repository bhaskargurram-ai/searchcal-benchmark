"""CPU dry run (SC_MOCK=1): a tiny fake corpus and index, a hashed bag-of-words encoder in place of e5, BM25 (bm25s)
in place of Pyserini, and a scripted mock LLM. It exercises every code path of jobs 01-04 and the packager without
a GPU or downloads; its numbers mean nothing. Outputs go to outputs_mock/ and timing_log_mock.json."""
from __future__ import annotations

import json
import os
import re
import zlib

import numpy as np

import common as K

DIM, VOCAB = 768, 8192
_R = np.random.default_rng(0).standard_normal((VOCAB, DIM)).astype(np.float32)


def _emb(texts):
    out = np.zeros((len(texts), DIM), np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", str(t).lower()):
            out[i] += _R[zlib.crc32(w.encode()) % VOCAB]
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


class MockEncoder:
    def __init__(self, *a, **k):
        pass

    def queries(self, qs, bs=256):
        return _emb(qs)

    def passages(self, ps, bs=512):
        return _emb(ps)


def build_data():
    """~6,000 passages: one per main/fresh question (question words + first gold answer) plus noise passages."""
    import faiss

    d = K.SC_DATA
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(os.path.join(d, "e5_ivfpq"), exist_ok=True)
    rows = []
    for s in ("main", "fresh"):
        for r in K.jl_read(os.path.join(K.DATA, f"questions_{s}.jsonl.gz")):
            rows.append((r["answers"][0] if r["answers"] else "x", f"{r['question']} {r['answers'][0] if r['answers'] else ''}"))
    rng = np.random.default_rng(1)
    words = "alpha beta gamma delta river city film song war king queen team river born died".split()
    rows += [("noise", " ".join(rng.choice(words, 12))) for _ in range(500)]
    with open(K.WIKI, "w") as f:
        for i, (t, x) in enumerate(rows):
            f.write(json.dumps({"id": str(i), "contents": f'"{t}"\n{x}'}) + "\n")
    xb = _emb([f"{t} {x}" for t, x in rows])
    ix = faiss.IndexFlatIP(DIM)
    ix.add(xb)
    faiss.write_index(ix, K.FLAT)
    faiss.write_index(ix, K.IVF)
    open(os.path.join(d, "done"), "w").write("ok")


def _policy(p: str) -> str:
    tail = p[-300:]
    if "<search>" in p or "begin_of_query" in p:                       # agents: one search, then answer
        if any(m in tail for m in ("</information>", "</result>", "<|end_of_documents|>", "</context>", "<conclusion>")):
            return " <answer> Paris </answer>"
        return " <|begin_of_query|> capital city <|end_of_query|>" if "begin_of_query" in p else " <search> capital city </search>"
    if "CORRECT, INCORRECT or UNSURE" in p:
        return "CORRECT" if len(p) % 3 else "INCORRECT"
    if "Reply with only a number" in p:
        return "80"
    if "Reply with only Yes or No" in p:
        return "Yes"
    if "So the answer is" in p or "step by step" in p.lower():
        return "The documents say so. So the answer is: Paris."
    return "Paris"


def llm(hf_id):
    from wts.llm import MockBackend
    return MockBackend(_policy, conf=lambda p: -0.3 if len(p) % 2 else -2.0, name=f"mock:{hf_id}")


def install():
    from wts import retrieval as R
    R.E5Encoder = MockEncoder

    def _bm25(prebuilt="wikipedia-dpr-100w", threads=8, name="bm25"):
        return R.BM25sRetriever.from_jsonl(K.WIKI, name=name)
    R.PyseriniBM25 = _bm25
    os.makedirs(K.SC_DATA, exist_ok=True)
    build_data()
