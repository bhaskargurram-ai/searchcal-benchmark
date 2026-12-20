#!/usr/bin/env python3
"""Builds searchcal_cpu_revision_bundle.zip in the repository root (lightweight: no raw runs, indices or .git).

usage: python ipm_make_bundle.py REPO_ROOT
"""
import glob
import os
import sys
import zipfile

ROOT = os.path.abspath(sys.argv[1])
O = os.path.join(ROOT, "revision_outputs")
files = [os.path.join(O, f) for f in ["MANIFEST.md", "cpu_revision_summary.json", "reference_audit.csv",
                                       "SEARCHCAL_Human_Annotation_Sheet_FILLED_BLIND.xlsx", "audit_key_private.csv"]]
files += sorted(glob.glob(os.path.join(O, "tables", "*.csv")) + glob.glob(os.path.join(O, "tables", "*.md")))
files += sorted(glob.glob(os.path.join(O, "figures", "*.png")))
files += sorted(glob.glob(os.path.join(ROOT, "revision_scripts", "ipm_*")))
missing = [f for f in files if not os.path.exists(f)]
assert not missing, missing
zp = os.path.join(ROOT, "searchcal_cpu_revision_bundle.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, os.path.relpath(f, ROOT))
with zipfile.ZipFile(zp) as z:
    names = z.namelist()
    assert not any(n.startswith(".git") or "raw_runs" in n or n.endswith((".pkl", ".tgz", ".xz")) for n in names)
print(zp, f"{os.path.getsize(zp) / 1e6:.2f} MB", len(names), "files")
for n in names:
    print("  ", n)
