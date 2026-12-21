#!/usr/bin/env python3
"""09 - OPTIONAL (TACL A5): R1-Searcher's own retrieval stack, then job 03's `native` arm.

R1-Searcher was trained with BGE-large-en-v1.5 over a 2019 KILT Wikipedia (see RUNPOD_README.md for the caveat on
passage splitting). This job
  1. downloads the KILT knowledge source (kilt_knowledgesource.json, ~35 GB; or pass --kilt PATH),
  2. splits every page into passages of at most 100 words (title kept with each passage), written as
     $SC_DATA/r1_native/kilt_passages.jsonl in the corpus format of wts.retrieval.DocStore,
  3. embeds them with BAAI/bge-large-en-v1.5 (fp16, normalised) and builds a FAISS IVF-PQ index
     (IVF16384, PQ64x8, trained on a 1M-passage sample) at $SC_DATA/r1_native/bge_ivfpq.index,
  4. runs job 03 for R1-Searcher with arms e5_baseline (if not done) and native on the 600 subset questions.
Resumable at every step. Takes several GPU-hours (embedding ~20-35M passages); not run by default.
StepSearch needs no native run: it was evaluated on E5 + Wikipedia-2018, the shared stack.

usage: python 09_build_r1searcher_native_index.py [--kilt PATH] [--max-pages N]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--kilt", default=os.environ.get("KILT_JSON"))
ap.add_argument("--max-pages", type=int, default=None)
ap.add_argument("--words", type=int, default=100)
ap.add_argument("--bs", type=int, default=1024)
a = ap.parse_args()
D = os.path.join(K.SC_DATA, "r1_native")
os.makedirs(D, exist_ok=True)
CORPUS, INDEX = os.path.join(D, "kilt_passages.jsonl"), os.path.join(D, "bge_ivfpq.index")
URL = "http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json"

# 1-2. passages
if not os.path.exists(CORPUS):
    src = a.kilt or os.path.join(D, "kilt_knowledgesource.json")
    if K.MOCK:
        src = os.path.join(D, "kilt_mock.json")
        with open(src, "w") as f:
            for r in K.jl_read(K.WIKI)[:800]:
                t, x = r["contents"].split("\n", 1)
                f.write(json.dumps({"wikipedia_title": t.strip('"'), "text": [x] * 3}) + "\n")
    elif not os.path.exists(src):
        subprocess.run(["wget", "-q", "-c", "-O", src, URL], check=True)
    T = K.Timer("09_build_r1searcher_native_index", "split KILT pages into passages")
    n = 0
    with open(src) as f, open(CORPUS + ".tmp", "w") as g:
        for k, line in enumerate(f):
            if a.max_pages and k >= a.max_pages:
                break
            p = json.loads(line)
            words = " ".join(s.strip() for s in p["text"][1:] if not s.startswith("Section::::")).split()   # text[0] is the title
            for j in range(0, len(words), a.words):
                g.write(json.dumps({"id": str(n), "contents": f'"{p["wikipedia_title"]}"\n' + " ".join(words[j:j + a.words])}) + "\n")
                n += 1
    os.replace(CORPUS + ".tmp", CORPUS)
    T.log(extra={"passages": n})

# 3. embeddings + IVF-PQ
if not os.path.exists(INDEX):
    import faiss
    from wts.retrieval import DocStore, E5Encoder

    store = DocStore(CORPUS)
    N = len(store)
    T = K.Timer("09_build_r1searcher_native_index", f"bge-large embeddings and IVF-PQ for {N} passages")
    enc = E5Encoder("BAAI/bge-large-en-v1.5", device=K.device())
    emb = np.lib.format.open_memmap(os.path.join(D, "emb.npy"), mode="r+" if os.path.exists(os.path.join(D, "emb.npy")) else "w+",
                                    dtype=np.float16, shape=(N, 768 if K.MOCK else 1024))
    prog = os.path.join(D, "emb.progress")
    start = int(open(prog).read()) if os.path.exists(prog) else 0
    for i in range(start, N, 100_000):
        ds = [store.get(j) for j in range(i, min(N, i + 100_000))]
        emb[i:i + len(ds)] = enc.model.encode([f"{d['title']} {d['text']}" for d in ds], batch_size=a.bs, normalize_embeddings=True,
                                              convert_to_numpy=True, show_progress_bar=False).astype(np.float16) \
            if not K.MOCK else enc.passages([f"{d['title']} {d['text']}" for d in ds]).astype(np.float16)
        emb.flush()
        open(prog, "w").write(str(i + len(ds)))
        print(f"embedded {i + len(ds)}/{N}", flush=True)
    dim = emb.shape[1]
    nlist = 16384 if N > 2_000_000 else max(4, int(np.sqrt(N)))
    ix = faiss.index_factory(dim, f"IVF{nlist},PQ{64 if dim % 64 == 0 else 32}x8" if N > 50_000 else "Flat", faiss.METRIC_INNER_PRODUCT)
    rs = np.random.default_rng(0).choice(N, min(N, 1_000_000), replace=False)
    ix.train(np.asarray(emb[np.sort(rs)], np.float32))
    for i in range(0, N, 1_000_000):
        ix.add(np.asarray(emb[i:i + 1_000_000], np.float32))
    faiss.write_index(ix, INDEX)
    T.log(extra={"passages": N, "index": ix.__class__.__name__})

# 4. R1-Searcher with its own stack on the 600 subset questions (job 03, arms e5_baseline + native)
r = subprocess.run([sys.executable, "-u", os.path.join(K.KIT, "03_native_retriever_and_direct_prompt.py"), "--agents", "r1searcher",
                    "--arms", "e5_baseline,native", "--r1-native-index", INDEX, "--r1-native-corpus", CORPUS, "--only", "r1searcher"],
                   env={**os.environ, "PYTHONPATH": K.KIT})
sys.exit(r.returncode)
