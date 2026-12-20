#!/usr/bin/env python3
"""M12: verify the manuscript's references: HTTP status / DOI resolution and registry metadata.

For every reference in the References list of the Word manuscript:
  * DOI: HTTP status of https://doi.org/<doi> (redirects not followed; 30x = registered) and Crossref metadata
    (title, first author, year, container title, update notices such as retractions); where doi.org cannot be
    reached from the machine running the audit, a Crossref record (HTTP 200) is taken as proof of registration;
  * arXiv ID: HTTP status of https://arxiv.org/abs/<id> and the arXiv API record (title, first author, year,
    comment, journal reference; a comment containing "withdrawn" marks a withdrawn preprint);
  * no identifier: listed as such.
The registry record is compared with the reference text: title (share of title words found in the reference),
first author's family name, year (within one), and venue (container title words found in the reference).
The audit covers all references and flags the subset asked for (2026-2027 IP&M articles and arXiv preprints).
Requests are sequential: one per second to Crossref, one per three seconds to arXiv, with retries on HTTP 429.

usage: python ipm_m12_reference_audit.py MANUSCRIPT.docx OUT_CSV
"""
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import docx
import pandas as pd

DOC, OUT_CSV = sys.argv[1:3]
UA = "searchcal-reference-audit/1.0 (+https://github.com/bhaskargurram-ai/searchcal-benchmark)"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def http_status(url):
    op = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    try:
        with op.open(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # network error
        return f"error: {type(e).__name__}"


def get(url, tries=3):
    """GET with up to two retries on HTTP 429, honouring Retry-After (default 20 s)."""
    for t in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or t == tries - 1:
                raise
            wait = e.headers.get("Retry-After")
            time.sleep(int(wait) if wait and wait.isdigit() else 20)


def n(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s)


def share_in(words_from, text):
    w = [x for x in n(words_from).split() if len(x) > 3]
    t = n(text)
    return sum(x in t for x in w) / max(1, len(w))


# ------------------------------------------------------------------ reference list
paras = [p.text.strip() for p in docx.Document(DOC).paragraphs]
start = max(i for i, t in enumerate(paras) if t == "References")
refs = [t for t in paras[start + 1:] if t]
rows = []
for k, ref in enumerate(refs, 1):
    doi = re.search(r"(?:doi\.org/|doi:\s*)(10\.\d{4,9}/[^\s,;]+)", ref, re.I)
    ax = re.search(r"(?:arXiv[: ]*|arxiv\.org/abs/)(\d{4}\.\d{4,5})", ref, re.I)
    yr = re.search(r"\b((?:19|20)\d{2})[a-z]?\b", ref)
    row = {"ref_no": k, "reference": ref, "year_in_ref": int(yr.group(1)) if yr else None,
           "is_ipm": "Information Processing" in ref and "Management" in ref, "is_arxiv": bool(ax),
           "id_type": "doi" if doi else ("arxiv" if ax else "none"),
           "identifier": doi.group(1).rstrip(".)") if doi else (ax.group(1) if ax else "")}
    row["in_requested_subset"] = bool(row["is_arxiv"] or (row["is_ipm"] and row["year_in_ref"] in (2026, 2027)))
    rows.append(row)

# ------------------------------------------------------------------ resolve
for row in rows:
    ref, ident = row["reference"], row["identifier"]
    fa = n(ref.split(",")[0]).split()
    fa = fa[0] if fa else ""
    try:
        if row["id_type"] == "doi":
            row["http_status"] = http_status("https://doi.org/" + urllib.parse.quote(ident, safe="/"))
            time.sleep(1)
            m = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(ident, safe="")))["message"]
            row["crossref_status"] = 200  # a Crossref record exists: the DOI is registered
            if not str(row["http_status"])[:1] in ("2", "3"):
                row["note"] = (f"doi.org not reachable from this machine ({row['http_status']}); "
                               "resolution taken from the Crossref registration record")
            title = " ".join(m.get("title", [""]) + m.get("subtitle", []))
            au = (m.get("author") or [{}])[0].get("family", "")
            y = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
            venue = " ".join(m.get("container-title", []))
            upd = [f'{u.get("type")}:{u.get("DOI")}' for u in m.get("updated-by", [])]
            row.update({"registry": "Crossref", "registry_title": title, "registry_first_author": au, "registry_year": y,
                        "registry_venue": venue, "notices": "; ".join(upd),
                        "withdrawn_or_retracted": any(t in " ".join(upd + [title]).lower() for t in ("retract", "withdraw", "removal"))})
        elif row["id_type"] == "arxiv":
            row["http_status"] = http_status(f"https://arxiv.org/abs/{ident}")
            time.sleep(3)  # arXiv asks for at least 3 s between API requests
            x = ET.fromstring(get(f"https://export.arxiv.org/api/query?id_list={ident}&max_results=1"))
            ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
            e = x.find("a:entry", ns)
            title = " ".join((e.findtext("a:title", "", ns) or "").split())
            au = (e.find("a:author/a:name", ns).text if e.find("a:author/a:name", ns) is not None else "").split()[-1:]
            pub = e.findtext("a:published", "", ns)[:4]
            comment = e.findtext("x:comment", "", ns) or ""
            summ = (e.findtext("a:summary", "", ns) or "")[:400]
            row.update({"registry": "arXiv", "registry_title": title, "registry_first_author": au[0] if au else "",
                        "registry_year": int(pub) if pub else None, "registry_venue": e.findtext("x:journal_ref", "", ns) or "arXiv",
                        "notices": comment, "withdrawn_or_retracted": "withdraw" in (comment + " " + summ).lower()})
        else:
            row.update({"http_status": "", "registry": "", "note": "no DOI or arXiv identifier in the reference"})
    except Exception as ex:  # keep going; record the failure
        row.update({"registry": "unreachable", "note": f"{type(ex).__name__}: {str(ex)[:120]}"})
    time.sleep(1)
    if row.get("registry_title"):
        row["title_match"] = round(share_in(row["registry_title"], ref), 3)
        row["first_author_match"] = n(row["registry_first_author"]).strip() in n(ref)[:200] if row["registry_first_author"] else None
        row["year_match"] = abs(int(row["registry_year"]) - int(row["year_in_ref"])) <= 1 if row["registry_year"] and row["year_in_ref"] else None
        row["venue_match"] = (round(share_in(row["registry_venue"], ref), 3) if row["registry"] == "Crossref" else
                              ("arxiv" in ref.lower()))
        ok = row["title_match"] >= 0.8 and row["first_author_match"] and row["year_match"]
        st = str(row["http_status"])
        resolves = st.startswith("2") or st.startswith("3") or row.get("crossref_status") == 200
        row["verdict"] = ("withdrawn/retracted" if row["withdrawn_or_retracted"] else
                          "matches" if ok and resolves else "check: " + ", ".join(
                              x for x, c in [("title", row["title_match"] < 0.8), ("first author", not row["first_author_match"]),
                                             ("year", not row["year_match"]), (f"HTTP {st}", not resolves)] if c))
    elif row["id_type"] != "none" and "verdict" not in row:
        row["verdict"] = "unverified (registry unreachable)"
    else:
        row["verdict"] = row.get("verdict", "no identifier")
    print(row["ref_no"], row["id_type"], row["identifier"], row.get("http_status"), row["verdict"], flush=True)

T = pd.DataFrame(rows)
cols = ["ref_no", "in_requested_subset", "is_ipm", "is_arxiv", "year_in_ref", "id_type", "identifier", "http_status", "crossref_status", "registry",
        "registry_title", "registry_first_author", "registry_year", "registry_venue", "title_match", "first_author_match",
        "year_match", "venue_match", "withdrawn_or_retracted", "notices", "verdict", "note", "reference"]
T = T[[c for c in cols if c in T.columns]]
T.to_csv(OUT_CSV, index=False)
print(T.verdict.value_counts().to_string())
