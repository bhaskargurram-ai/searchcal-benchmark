#!/usr/bin/env python3
"""Checks the pod before any GPU job: GPU, data files, Java for Pyserini, Hugging Face token, free disk."""
import os
import shutil
import subprocess
import sys

import common as K

need = sys.argv[1:] or ["01", "02", "03", "04"]
ok = True


def check(cond, msg, fatal=True):
    global ok
    print(("  ok   " if cond else ("  FAIL " if fatal else "  warn ")) + msg)
    if not cond and fatal:
        ok = False


g = K.gpu_info()
check(bool(g["gpus"]) or K.MOCK, f"GPU visible: {g['gpus']}")
check(os.path.exists(K.FLAT), f"e5_Flat.index at {K.FLAT}")
check(os.path.exists(K.WIKI), f"wiki-18.jsonl at {K.WIKI}")
if {"03", "04"} & set(need):
    check(os.path.exists(K.IVF), f"IVF-PQ index at {K.IVF} (setup_pod.sh builds it)")
if {"01", "03"} & set(need):
    java = shutil.which("java")
    v = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[:1] if java else []
    check(bool(java) or K.MOCK, f"java for Pyserini: {v}")
if "02" in need:
    check(K.MOCK or bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
          "HF_TOKEN set (Llama-3.1-8B-Instruct is gated; accept its licence on Hugging Face first)")
free = shutil.disk_usage(os.environ.get("HF_HOME", K.KIT)).free / 1e9
check(free > 60, f"free disk for model downloads: {free:.0f} GB (want > 60 GB)", fatal=False)
for s in ("main", "fresh", "subset600", "latency200"):
    n = len(K.questions(s))
    check(n == {"main": 3000, "fresh": 3000, "subset600": 600, "latency200": 200}[s], f"question set {s}: {n}")
sys.exit(0 if ok else 1)
