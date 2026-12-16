"""
sample_for_review.py — draw a stratified sample of QA pairs and write a blinded
Word document for expert review.

QA pairs are banded by their highest pairwise answer similarity and sampled with
a fixed seed. The expert document shows no scores or stratum labels; the
researcher copy keeps both, so each reviewed item can be matched back.

    python sample_for_review.py --n 20 --seed 7
    python sample_for_review.py --show-scores    # unblinded
"""
import os
import sys
import json
import random
import config as C

try:
    from docx import Document
    from docx.shared import RGBColor, Inches
except ImportError:
    raise SystemExit("python-docx is not installed.\n  pip install python-docx")

SAMPLE_PATH = os.path.join(C.DATA_DIR, "review_sample.jsonl")
OUT_DOCX = os.path.join(C.DATA_DIR, "review_for_expert.docx")
# Bands on the highest pairwise similarity. High means the three answers came
# closest to being judged too similar, not that the answers are worse.
STRATA = [
    ("high", 0.85, 1.01),
    ("mid",  0.78, 0.85),
    ("low",  0.00, 0.78),
]

def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def max_sim(rec):
    sims = rec.get("metadata", {}).get("similarities", {})
    return max(sims.values()) if sims else 0.0

def stratum_of(value):
    for name, lo, hi in STRATA:
        if lo <= value < hi:
            return name
    return "low"

def select(records, n, seed):
    """Draw n QA pairs spread across the strata, deterministically."""
    rng = random.Random(seed)
    buckets = {name: [] for name, _, _ in STRATA}
    for rec in records:
        buckets[stratum_of(max_sim(rec))].append(rec)

    for b in buckets.values():
        b.sort(key=lambda r: r["id"])       # stable order before shuffling
        rng.shuffle(b)
    # Round-robin across strata so a small sample still spans the range.
    chosen, i = [], 0
    order = [name for name, _, _ in STRATA]
    while len(chosen) < n and any(buckets[k] for k in order):
        k = order[i % len(order)]
        if buckets[k]:
            chosen.append(buckets[k].pop())
        i += 1
    return chosen

def build_docx(items, show_scores=False):
    doc = Document()
    doc.add_heading("ICU Role-QA — Expert Review", level=0)

    doc.add_paragraph(
        "Thank you for reviewing these items. Each shows one clinical question drawn from a published ICU guideline, answered three times — for a "
        "physician, an ICU nurse, and a medical student."
    )
    doc.add_paragraph(
        "ONLY FILL IN THE SECTION FOR YOUR OWN ROLE. If you are a physician, complete the physician box and skip the others. Everything else is "
        "optional. Two ticks per item is a complete review."
    )
    doc.add_paragraph(
        "Please do flag anything that strikes you as clinically wrong or unsafe. You are not expected to verify every statement against the "
        "source guideline — but if something looks incorrect, that is exactly what we need to know."
    )
    doc.add_paragraph(
        "Items are in no particular order and include both straightforward and difficult cases."
    )

    def label(text, colour=(0x1F, 0x4E, 0x79)):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold = True
        r.font.color.rgb = RGBColor(*colour)
        return p

    def tickbox(text):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        p.paragraph_format.left_indent = Inches(0.3)
        return p

    # Two questions per role, placed under that role's answer.
    ROLE_BLOCKS = {
        "physician": [
            "Suitable for a physician?",
            "Does it commit to a clear management decision?",
        ],
        "nurse": [
            "Suitable for an ICU nurse?",
            "Stays within nursing scope — no prescribing, no diagnosing?",
        ],
        "student": [
            "Suitable for a medical student?",
            "Explains the reasoning rather than issuing instructions?",
        ],
    }

    for i, rec in enumerate(items):
        if i > 0:
            doc.add_page_break()
        doc.add_heading(f"Item {i + 1} of {len(items)}", level=1)
        doc.add_paragraph(f"Reference: {rec['id']}")

        if show_scores:                      # researcher copy only
            sims = rec.get("metadata", {}).get("similarities", {})
            doc.add_paragraph(f"[stratum {stratum_of(max_sim(rec))} | "
                              f"max similarity {max_sim(rec):.3f} | {sims}]")

        label("QUESTION")
        doc.add_paragraph(rec["question"])

        for role, reader in (("physician", "for a PHYSICIAN"),
                             ("nurse", "for an ICU NURSE"),
                             ("student", "for a MEDICAL STUDENT")):
            label(f"Answer {reader}")
            doc.add_paragraph(rec["answers"][role])
            for q in ROLE_BLOCKS[role]:
                tickbox(f"{q}   YES / PARTLY / NO : ______")

        label("ANY REVIEWER", (0xC0, 0x00, 0x00))
        tickbox("Anything clinically wrong or unsafe here?   "
                "NO / YES (please say what) : ______")
        tickbox("Include this item in a teaching dataset?   "
                "KEEP / REMOVE : ______")

        label("Comments (optional)")
        doc.add_paragraph(" ")

    doc.save(OUT_DOCX)

def main():
    args = sys.argv[1:]
    n = 6
    seed = 42
    show_scores = "--show-scores" in args
    append = "--append" in args
    # Rebuild the document from the current selection without adding to it.
    rebuild = "--rebuild" in args
    if "--n" in args:
        n = int(args[args.index("--n") + 1])
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])
    records = load_jsonl(C.MASTER_PATH)
    if not records:
        raise SystemExit(f"No triples in {C.MASTER_PATH}. Run the pipeline first.")

    by_id = {r["id"]: r for r in records}
    # review_sample.jsonl holds ids and scores only, so earlier picks are
    # looked up in the master file. Deduplicated because an interrupted run
    # can leave the same id recorded twice.
    seen_ids = set()
    previous_ids = []
    if append or rebuild:
        for row in load_jsonl(SAMPLE_PATH):
            if row["id"] not in seen_ids:
                seen_ids.add(row["id"])
                previous_ids.append(row["id"])

    missing = [i for i in previous_ids if i not in by_id]
    if missing:
        print(f"  !! {len(missing)} previously sampled triple(s) are no longer in")
        print("     the master file and will be dropped from the document:")
        for i in missing:
            print(f"       {i}")
        print("     This happens if the pipeline was re-run under different")
        print("     settings after sampling. Consider starting a fresh sample.")
    already = [by_id[i] for i in previous_ids if i in by_id]

    seen = {r["id"] for r in already}
    pool = [r for r in records if r["id"] not in seen]

    if rebuild:
        chosen = []
    else:
        chosen = select(pool, n, seed)
        if not chosen:
            raise SystemExit("Nothing left to sample.")

    print(f"  available QA pairs : {len(records)}")
    if append:
        print(f"  already sampled   : {len(already)}")
    print(f"  newly selected    : {len(chosen)}   (seed {seed})")
    print()

    by_stratum = {}
    for rec in chosen:
        by_stratum.setdefault(stratum_of(max_sim(rec)), []).append(rec)
    for name, lo, hi in STRATA:
        got = by_stratum.get(name, [])
        print(f"  {name:5} ({lo:.2f}-{hi:.2f}) : {len(got)}")
        for rec in got:
            doc_title = rec.get("doc_title", "?")[:26]
            print(f"      {rec['id']}  {max_sim(rec):.3f}  {doc_title}")

    combined = already + chosen
    with open(SAMPLE_PATH, "w", encoding="utf-8") as f:
        for rec in combined:
            f.write(json.dumps({
                "id": rec["id"],
                "doc_title": rec.get("doc_title"),
                "source_partition": rec.get("source_partition"),
                "question_type": rec.get("metadata", {}).get("question_type"),
                "stratum": stratum_of(max_sim(rec)),
                "max_similarity": round(max_sim(rec), 4),
                "similarities": rec.get("metadata", {}).get("similarities"),
                "seed": seed,
            }, ensure_ascii=False) + "\n")

    build_docx(combined, show_scores=show_scores)

    print()
    print(f"  selection (your records) -> {SAMPLE_PATH}   ({len(combined)} items)")
    print(f"  document (send this)     -> {OUT_DOCX}")
    if show_scores:
        print("\n  WARNING: --show-scores was used. This document contains the")
        print("  similarity scores and strata and is NOT suitable for review.")
        print("  Re-run without --show-scores before sending it to anyone.")


if __name__ == "__main__":
    main()
