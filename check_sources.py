
"""
check_sources.py — pre-flight licence check. Run BEFORE enrichment.

Reads sources.csv (your record of where each guideline came from and under what
licence) and cross-checks it against the PDFs in data/guidelines_raw/. It flags:
  - any PDF with NO row in sources.csv (licence not recorded),
  - any guideline whose licence does NOT permit derivatives (No-Derivatives /
    unknown / all-rights-reserved),
  - rows in sources.csv whose PDF is missing.

sources.csv columns:
  filename,title,source_url,license,license_url,date_accessed,notes

RUN:  python check_sources.py
"""

import os
import csv

import config as C

SOURCES_PATH = os.path.join(C.ROOT_DIR, "sources.csv")


def license_ok(lic):
    """Return (status, message). status in: ok, bad, missing."""
    if not lic or not lic.strip():
        return "missing", "no licence recorded"
    l = lic.lower().replace("-", " ").replace("_", " ")
    if "verify" in l or "unknown" in l:
        return "missing", f"{lic} — licence not yet verified"
    if "public domain" in l or "cc0" in l:
        return "ok", lic
    if " nd" in f" {l} " or "no deriv" in l or "noderiv" in l:
        return "bad", f"{lic} — No-Derivatives licence forbids building a derived dataset"
    if "all rights reserved" in l or "copyright" in l:
        return "bad", f"{lic} — not an open licence"
    if "cc by" in l or "creative commons attribution" in l or l.startswith("by"):
        return "ok", lic
    return "missing", f"unrecognised licence '{lic}' — verify it permits derivatives"


def partition_of(row):
    """Which release partition this source belongs to: 'open' or 'nc'.

    Derived from the licence string, NOT trusted from the partition column,
    so a typo in one place cannot silently move an NC source into the openly
    licensed dataset. A mismatch between the two is reported.

    Why this matters: CC BY forbids adding restrictions, so CC BY sources
    cannot be released under an NC licence. CC BY-NC sources cannot be
    released as CC BY. A mixed corpus therefore cannot take one licence, and
    anything trained for non-research use must use the 'open' partition only.
    """
    lic = (row.get("license") or "").lower().replace("-", " ")
    if "verify" in lic or "unknown" in lic or not lic.strip():
        return "UNKNOWN"
    if " nc" in f" {lic} " or "noncommercial" in lic or "non commercial" in lic:
        return "nc"
    if "cc by" in lic or "cc0" in lic or "public domain" in lic:
        return "open"
    return "UNKNOWN"


def load_sources():
    if not os.path.exists(SOURCES_PATH):
        return {}
    with open(SOURCES_PATH, newline="", encoding="utf-8") as f:
        return {r["filename"].strip(): r for r in csv.DictReader(f) if r.get("filename")}


def list_pdfs(folder):
    if not os.path.isdir(folder):
        return []
    return [f for f in sorted(os.listdir(folder)) if f.lower().endswith(".pdf")]


if __name__ == "__main__":
    sources = load_sources()
    pdfs = list_pdfs(C.RAW_DIR)

    ok, problems = [], []
    for fn in pdfs:
        row = sources.get(fn)
        if row is None:
            problems.append((fn, "NO ENTRY in sources.csv — add a row with its licence"))
            continue
        status, msg = license_ok(row.get("license", ""))
        if status == "ok":
            ok.append((fn, msg))
        else:
            problems.append((fn, msg))

    orphan = [fn for fn in sources if fn not in set(pdfs)]

    print(f"Checked {len(pdfs)} PDF(s) in {C.RAW_DIR}\n")
    if ok:
        print(" OK to use:")
        for fn, lic in ok:
            print(f"   {fn}  [{lic}]")
    if problems:
        print("\n NEEDS ATTENTION (do NOT enrich these until fixed):")
        for fn, msg in problems:
            print(f"   {fn}  — {msg}")
    if orphan:
        print("\n In sources.csv but no matching PDF (fine — maybe not downloaded yet):")
        for fn in orphan:
            print(f"   {fn}")

    print()

    # ---- partition summary: which sources can go in which released dataset ----
    buckets = {"open": [], "nc": [], "UNKNOWN": []}
    mismatches = []
    for fn in pdfs:
        row = sources.get(fn)
        if row is None:
            continue
        derived = partition_of(row)
        declared = (row.get("partition") or "").strip()
        buckets[derived].append(fn)
        if declared and declared != derived:
            mismatches.append((fn, declared, derived))

    print("=" * 60)
    print("RELEASE PARTITIONS (from the licence of each downloaded PDF)")
    print("=" * 60)
    print(f"  open  (CC BY / CC0) : {len(buckets['open'])}")
    for fn in buckets["open"]:
        print(f"      {fn}")
    print(f"  nc    (CC BY-NC)    : {len(buckets['nc'])}")
    for fn in buckets["nc"]:
        print(f"      {fn}")
    if buckets["UNKNOWN"]:
        print(f"  UNKNOWN             : {len(buckets['UNKNOWN'])}  <-- resolve before enriching")
        for fn in buckets["UNKNOWN"]:
            print(f"      {fn}")

    if mismatches:
        print("\n  PARTITION COLUMN DISAGREES WITH LICENCE:")
        for fn, declared, derived in mismatches:
            print(f"      {fn}: column says '{declared}', licence implies '{derived}'")

    print("\n  Reminder: CC BY material cannot be re-released under an NC licence,")
    print("  and CC BY-NC material cannot be released as CC BY. Keep the two")
    print("  partitions separate, and train anything non-research on 'open' only.")

    print()
    if problems:
        print(f"RESULT: {len(problems)} guideline(s) need a licence entry or a "
              f"different source before enrichment.")
    else:
        print("RESULT: all guidelines have a valid, derivative-permitting licence. "
              "Safe to enrich.")
