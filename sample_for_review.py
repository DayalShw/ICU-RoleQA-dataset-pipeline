"""
sample_for_review.py — select a stratified sample of triples for expert review
and produce a blinded Word document.

WHY NOT JUST REVIEW THE BORDERLINE CASES
--------------------------------------------------------------------------
The obvious approach is to send an expert everything the pipeline was unsure
about. That is what review_queue.jsonl holds. But it produces a weak study:

  * No baseline. If the expert only sees uncertain cases, there is no evidence
    about how often the pipeline is right in general. "The expert rejected 30%
    of the cases we already knew were doubtful" says almost nothing.
  * No false-positive estimate. Triples the pipeline accepted confidently are
    never checked, so nothing is known about whether that confidence is
    justified.
  * Selection bias in the reported agreement rate.

A STRATIFIED sample - drawn across the full range of the pipeline's confidence
- supports a much stronger claim: expert agreement can be reported separately
for confident and borderline cases, and disagreement located where it actually
occurs.

WHY THE DOCUMENT IS BLINDED
--------------------------------------------------------------------------
The expert is NOT shown the similarity scores, the stratum, or the fact that
the pipeline was uncertain. Telling a reviewer "the automated check flagged
this one" tells them what answer is expected, and agreement measured that way
is not independent.

The selection and its scores are written to a separate file that stays with
the researcher, so every reviewed item can be matched back to its stratum when
the results are analysed.

STRATA
--------------------------------------------------------------------------
Triples are banded by their highest pairwise answer similarity, which is the
pipeline's own measure of how distinct the three role answers are:

  high    - closest to the rejection threshold; hardest cases
  mid     - typical
  low     - most clearly differentiated

Sampling is deterministic given the same seed, so the selection is
reproducible and can be stated in the thesis.

USAGE
    python sample_for_review.py                  # 6 triples, stratified
    python sample_for_review.py --n 20           # 20 triples
    python sample_for_review.py --n 6 --seed 7   # different draw
    python sample_for_review.py --append         # add to an existing sample
                                                 # (for a second guideline)
    python sample_for_review.py --show-scores    # UNBLINDED - your copy only

OUTPUT
    data/review_sample.jsonl      the selection + scores  (RESEARCHER COPY)
    data/review_for_expert.docx   blinded document        (SEND THIS)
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

# Band edges on the highest pairwise similarity. These describe the pipeline's
# confidence, not quality: a high value means the three answers were closest to
# being judged insufficiently distinct.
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
    """Draw n triples spread across the strata, deterministically."""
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
        "Thank you for reviewing these items. Each shows one clinical question "
        "drawn from a published ICU guideline, answered three times — for a "
        "physician, an ICU nurse, and a medical student."
    )
    doc.add_paragraph(
        "ONLY FILL IN THE SECTION FOR YOUR OWN ROLE. If you are a physician, "
        "complete the physician box and skip the others. Everything else is "
        "optional. Two ticks per item is a complete review."
    )
    doc.add_paragraph(
        "Please do flag anything that strikes you as clinically wrong or "
        "unsafe. You are not expected to verify every statement against the "
        "source guideline — but if something looks incorrect, that is exactly "
        "what we need to know."
    )
    doc.add_paragraph(
        "Items are in no particular order and include both straightforward and "
        "difficult cases."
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

    # Each role's questions sit directly under that role's answer, so a
    # reviewer reads one answer and ticks immediately rather than holding
    # three answers in mind and answering at the end.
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
    # Regenerate the document from the existing selection without adding
    # anything. Use this after changing the document layout, or to clean up
    # duplicates caused by an interrupted run.
    rebuild = "--rebuild" in args
    if "--n" in args:
        n = int(args[args.index("--n") + 1])
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])

    records = load_jsonl(C.MASTER_PATH)
    if not records:
        raise SystemExit(f"No triples in {C.MASTER_PATH}. Run the pipeline first.")

    by_id = {r["id"]: r for r in records}

    # review_sample.jsonl stores only the SELECTION and its scores, not the
    # question and answers. On --append the previously chosen ids must
    # therefore be looked up in the master file to rebuild the document;
    # reusing the summary rows directly fails, because they have no
    # "question" or "answers" field.
    # Deduplicate while preserving order. The selection file is written BEFORE
    # the document is built, so a crash during document generation leaves the
    # selection recorded; re-running --append then stacked the same ids again.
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
        print(f"     the master file and will be dropped from the document:")
        for i in missing:
            print(f"       {i}")
        print(f"     This happens if the pipeline was re-run under different")
        print(f"     settings after sampling. Consider starting a fresh sample.")
    already = [by_id[i] for i in previous_ids if i in by_id]

    seen = {r["id"] for r in already}
    pool = [r for r in records if r["id"] not in seen]

    if rebuild:
        chosen = []
    else:
        chosen = select(pool, n, seed)
        if not chosen:
            raise SystemExit("Nothing left to sample.")

    print("=" * 66)
    print("EXPERT REVIEW SAMPLE")
    print("=" * 66)
    print(f"  available triples : {len(records)}")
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
    else:
        print("\n  The document is blinded: it shows no similarity scores and no")
        print("  indication of which items the pipeline found difficult, so the")
        print("  expert's judgement stays independent. Match reviewed items back")
        print("  to their stratum using review_sample.jsonl.")
    print("\n  To add items from another guideline later:")
    print("      python sample_for_review.py --n 6 --append")


if __name__ == "__main__":
    main()
