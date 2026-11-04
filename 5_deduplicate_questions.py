"""
5_deduplicate_questions.py — find and flag near-duplicate questions.

WHY THIS EXISTS
--------------------------------------------------------------------------
Asking a model for 60 questions from one guideline produces some questions
that differ in wording but would draw the same answer. Those cost money to
generate, cost money again to answer three times over, and are then deleted by
the role-differentiation filter. Catching them here is far cheaper.

Measured on korean_crrt_2025 at 60 questions, roughly 5-6 overlapping pairs
appeared in the first 30 questions alone. At 25 questions they were rare. The
problem grows with the per-document count.

TWO KINDS OF SIMILARITY, HANDLED DIFFERENTLY
--------------------------------------------------------------------------
WITHIN a document -> genuine duplication.
    Both questions are answered from the same source text, so the three role
    answers will be near-identical too. One of the pair is redundant.
    ACTION: flag as duplicate; downstream stages skip it.

ACROSS documents -> usually NOT duplication.
    This corpus contains seven sepsis guidelines covering different
    populations (neonatal, pediatric, adult) and different national bodies.
    Two similarly-worded sepsis questions grounded in different guidelines
    produce different answers, and may even reveal genuine disagreement
    between guidelines - which is content worth keeping.
    ACTION: report only. Nothing is removed.

    Cross-document matches are still worth reading: a pair that matches
    closely often means one question failed to specify its population. A
    question that does not say "neonate" or "adult" is a weaker question,
    because the correct answer depends on which.

NOTHING IS DELETED
--------------------------------------------------------------------------
Records are marked, not removed:
    is_duplicate        true/false
    duplicate_of        question_id of the retained question
    duplicate_score     cosine similarity that triggered the flag
    cross_doc_similar   list of {question_id, doc, score} - informational only

The pool therefore remains a complete record of what generation produced,
which is what dataset-construction statistics need ("N generated, M unique").

REPRODUCIBILITY
--------------------------------------------------------------------------
The embedding model runs locally with fixed weights. Same questions in, same
similarity scores out, same decisions. No API call, no randomness, no seed
required. Re-running this script on the same pool gives an identical result.

RUN:
    python 5_deduplicate_questions.py            # dry run, changes nothing
    python 5_deduplicate_questions.py --apply    # write the flags to the pool
"""

import os
import sys
import json
import shutil
from datetime import datetime
from collections import defaultdict

import config as C
from pipeline_utils import atomic_write_text

# --- Settings -----------------------------------------------------------
# CALIBRATED 2026-08-26 by manual inspection, as the proposal requires.
#
# Method: thresholds were dropped to 0.65 so the dry run printed the most
# similar pairs in a 60-question pool regardless of score, and those pairs were
# read by hand to find where they stop being the same question.
#
# Finding: question similarity is a WEAK proxy for answer redundancy.
#   0.845  "phosphate dialysate not stocked, team wants to add manually" vs
#          "phosphate dialysate unavailable, team plans to add manually"
#          -> genuine duplicate
#   0.835  "AFTER catheter placed, what complications to assess" vs
#          "DURING insertion, what steps avoid injury"
#          -> NOT a duplicate; different answers entirely
# True duplicates and false positives OVERLAP in score, so no threshold
# separates them cleanly. Questions on the same topic share vocabulary even
# when they ask different things.
#
# Consequence: at 0.90 this corpus yields ZERO flagged pairs, and manual
# inspection confirms there are no true duplicates to find. Category-quota
# prompting already produces distinct questions. This script is therefore used
# as a DIAGNOSTIC (has the model started rephrasing?) rather than as a filter.
# The real gate on redundancy is the answer-level differentiation check in
# stage 4, which compares the generated answers rather than the questions.
DUPLICATE_THRESHOLD = 0.90

# Cross-document pairs are only reported, so this can be looser without risk.
CROSS_DOC_REPORT_THRESHOLD = 0.88

# Which question of a near-identical pair to keep.
#   "longer"  - keep the one with more characters. Longer questions in this
#               corpus carry more clinical detail (specific values, comorbid
#               conditions), which makes for better role-differentiated answers.
#   "first"   - keep the lower question_id. Simpler, but arbitrary.
KEEP_RULE = "longer"


def load_pool(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # tolerate a torn line from a past crash
    return records


def embed_questions(texts, model_name):
    """Encode questions into vectors. Local, deterministic, no API."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit(
            "sentence-transformers is not installed.\n"
            "  pip install sentence-transformers")
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"Encoding {len(texts)} questions...")
    # normalize_embeddings=True means the dot product IS the cosine similarity,
    # so the comparison below is a simple matrix multiply.
    return model.encode(texts, normalize_embeddings=True,
                        show_progress_bar=False, batch_size=64)


def find_pairs(embeddings, records, threshold, same_doc):
    """Return [(i, j, score)] for pairs above threshold.

    same_doc=True  -> only compare questions from the SAME source document
    same_doc=False -> only compare questions from DIFFERENT source documents
    """
    import numpy as np
    sims = np.dot(embeddings, embeddings.T)     # cosine, since normalized
    pairs = []
    n = len(records)
    for i in range(n):
        for j in range(i + 1, n):               # upper triangle only
            same = records[i].get("source_file") == records[j].get("source_file")
            if same != same_doc:
                continue
            score = float(sims[i][j])
            if score >= threshold:
                pairs.append((i, j, score))
    return sorted(pairs, key=lambda p: -p[2])


def choose_survivor(rec_a, rec_b):
    """Which of a near-identical pair to keep. Deterministic either way."""
    if KEEP_RULE == "longer":
        qa = rec_a.get("clinical_question", "")
        qb = rec_b.get("clinical_question", "")
        if len(qa) != len(qb):
            return (rec_a, rec_b) if len(qa) > len(qb) else (rec_b, rec_a)
    # Tie-break on question_id so the result never depends on file order.
    if rec_a["question_id"] <= rec_b["question_id"]:
        return rec_a, rec_b
    return rec_b, rec_a


def main():
    apply_changes = "--apply" in sys.argv

    if not os.path.exists(C.POOL_PATH):
        raise SystemExit(f"No question pool at {C.POOL_PATH}")

    records = load_pool(C.POOL_PATH)
    if not records:
        raise SystemExit("Question pool is empty.")

    texts = [r.get("clinical_question", "") for r in records]
    embeddings = embed_questions(texts, C.EMBED_MODEL_EN)

    by_doc = defaultdict(int)
    for r in records:
        by_doc[r.get("source_file", "?")] += 1

    print()
    print("=" * 70)
    print("QUESTION DE-DUPLICATION")
    print("=" * 70)
    print(f"  {len(records)} questions from {len(by_doc)} document(s)")
    print(f"  within-document threshold : {DUPLICATE_THRESHOLD}")
    print(f"  cross-document report at  : {CROSS_DOC_REPORT_THRESHOLD}")
    print(f"  keep rule                 : {KEEP_RULE}")
    print(f"  mode                      : {'APPLY' if apply_changes else 'DRY RUN'}")

    # ---------- within-document: real duplicates ----------
    within = find_pairs(embeddings, records, DUPLICATE_THRESHOLD, same_doc=True)

    dropped = {}          # question_id -> (kept_id, score)
    for i, j, score in within:
        a, b = records[i], records[j]
        # Skip if either is already marked, so a cluster of three collapses
        # to one survivor rather than removing everything.
        if a["question_id"] in dropped or b["question_id"] in dropped:
            continue
        keep, drop = choose_survivor(a, b)
        dropped[drop["question_id"]] = (keep["question_id"], score)

    print(f"\n--- WITHIN-DOCUMENT DUPLICATES: {len(dropped)} flagged ---")
    if within:
        for i, j, score in within[:25]:
            a, b = records[i], records[j]
            marker = ""
            if a["question_id"] in dropped:
                marker = f"  -> drop {a['question_id']}"
            elif b["question_id"] in dropped:
                marker = f"  -> drop {b['question_id']}"
            print(f"\n  {score:.3f}{marker}")
            print(f"    A [{a['question_id']}] {a['clinical_question'][:110]}")
            print(f"    B [{b['question_id']}] {b['clinical_question'][:110]}")
        if len(within) > 25:
            print(f"\n  ... and {len(within) - 25} more pairs above threshold")
    else:
        print("  none")

    # ---------- cross-document: report only ----------
    cross = find_pairs(embeddings, records, CROSS_DOC_REPORT_THRESHOLD,
                       same_doc=False)
    cross_map = defaultdict(list)
    for i, j, score in cross:
        a, b = records[i], records[j]
        cross_map[a["question_id"]].append(
            {"question_id": b["question_id"],
             "doc": b.get("doc_title"), "score": round(score, 4)})
        cross_map[b["question_id"]].append(
            {"question_id": a["question_id"],
             "doc": a.get("doc_title"), "score": round(score, 4)})

    print(f"\n--- CROSS-DOCUMENT SIMILAR: {len(cross)} pair(s) — KEPT, not removed ---")
    if cross:
        print("  These come from DIFFERENT guidelines, so their answers are")
        print("  grounded in different sources. Two similarly worded sepsis")
        print("  questions from a neonatal and an adult guideline are not")
        print("  duplicates. Read them: a close match often means one question")
        print("  failed to state its patient population.\n")
        for i, j, score in cross[:15]:
            a, b = records[i], records[j]
            print(f"  {score:.3f}")
            print(f"    A [{a.get('doc_title','?')[:28]:<28}] {a['clinical_question'][:95]}")
            print(f"    B [{b.get('doc_title','?')[:28]:<28}] {b['clinical_question'][:95]}")
            print()
        if len(cross) > 15:
            print(f"  ... and {len(cross) - 15} more")
    else:
        print("  none")

    # ---------- summary ----------
    kept = len(records) - len(dropped)
    print("=" * 70)
    print(f"  generated        : {len(records)}")
    print(f"  duplicates       : {len(dropped)}")
    print(f"  unique remaining : {kept}  ({100.0 * kept / len(records):.0f}%)")
    print(f"  cross-doc pairs  : {len(cross)} (informational)")
    print("=" * 70)

    if not apply_changes:
        print("\nDRY RUN — nothing was changed.")
        print("Re-run with --apply to write these flags into the pool.")
        return

    # ---------- write flags back ----------
    backup = C.POOL_PATH + f".backup.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(C.POOL_PATH, backup)
    print(f"\nBackup written: {os.path.basename(backup)}")

    for r in records:
        qid = r["question_id"]
        if qid in dropped:
            kept_id, score = dropped[qid]
            r["is_duplicate"] = True
            r["duplicate_of"] = kept_id
            r["duplicate_score"] = round(score, 4)
        else:
            r["is_duplicate"] = False
        if qid in cross_map:
            r["cross_doc_similar"] = cross_map[qid]

    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    atomic_write_text(C.POOL_PATH, "\n".join(lines) + "\n")
    print(f"Flags written to {C.POOL_PATH}")
    print("\nNOTE: no questions were deleted. Downstream stages should skip")
    print("records where is_duplicate is true. The full pool is retained so")
    print("that 'N generated, M unique' can be reported accurately.")


if __name__ == "__main__":
    main()
