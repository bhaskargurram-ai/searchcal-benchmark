#!/usr/bin/env bash
# One-time pod setup (resumable): Java for Pyserini, Python packages, Search-R1's e5 index + Wikipedia-2018 corpus,
# the IVF-PQ index the paper's runs used (built from the exact vectors), and the Pyserini BM25 index.
#   export SC_DATA=/workspace/sc_data HF_HOME=/workspace/hf HF_TOKEN=hf_...   then   bash setup_pod.sh
set -euo pipefail
cd "$(dirname "$0")"
SC_DATA=${SC_DATA:-/workspace/sc_data}; export SC_DATA
mkdir -p "$SC_DATA"
if ! command -v java >/dev/null || ! java -version 2>&1 | grep -q '"21'; then
  apt-get update -y && apt-get install -y --no-install-recommends openjdk-21-jdk-headless
fi
pip install -r requirements_gpu.txt
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Search-R1's exact e5-base-v2 vectors (~65 GB) and corpus (~14 GB unzipped), as Search-R1's download_corpus.sh does
if [ ! -f "$SC_DATA/e5_Flat.index" ]; then
  python - <<PY
from huggingface_hub import hf_hub_download
for f in ["part_aa", "part_ab"]:
    hf_hub_download(repo_id="PeterJinGo/wiki-18-e5-index", filename=f, repo_type="dataset", local_dir="$SC_DATA")
PY
  mv "$SC_DATA/part_aa" "$SC_DATA/e5_Flat.index"
  cat "$SC_DATA/part_ab" >> "$SC_DATA/e5_Flat.index" && rm "$SC_DATA/part_ab"
fi
if [ ! -f "$SC_DATA/wiki-18.jsonl" ]; then
  python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='PeterJinGo/wiki-18-corpus', filename='wiki-18.jsonl.gz', repo_type='dataset', local_dir='$SC_DATA')"
  gzip -d "$SC_DATA/wiki-18.jsonl.gz"
fi
# byte offsets for random access, and the IVF-PQ index (IVF16384,PQ64x8, as in the paper; ~30-60 min CPU, resumable)
python -c "from wts.retrieval import DocStore; DocStore('$SC_DATA/wiki-18.jsonl')"
python -c "from wts.retrieval import build_ivfpq_from_flat as b; print(b('$SC_DATA/e5_Flat.index', '$SC_DATA/e5_ivfpq'))"
# Pyserini's prebuilt BM25 index over the DPR Wikipedia passages (downloaded once into ~/.cache/pyserini)
python -c "from pyserini.search.lucene import LuceneSearcher as L; s = L.from_prebuilt_index('wikipedia-dpr-100w'); print('bm25 docs', s.num_docs)"
python -u preflight.py
