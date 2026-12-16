"""Build the SQuAD-format release files from data/dataset_master.jsonl.

The master file is the source of truth; these files are a view of it and can
be regenerated at any time.
"""

import os
import json
import csv
from collections import defaultdict

import config as C

LICENCE = "CC BY 4.0"

PROVENANCE_KEEP = ("response_id", "system_fingerprint", "finish_reason",
                   "prompt_user_sha256")


def load_splits():
    """id -> train / dev / test. Returns {} when the split files are absent."""
    out = {}
    for name in ("train", "dev", "test"):
        path = os.path.join(C.ROOT_DIR, "phase2_v2", "data",
                            f"{name}_triples.jsonl")
        if not os.path.exists(path):
            print(f"  no split file at {path}; 'split' will be null")
            return {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out[json.loads(line)["id"]] = name
    return out


def load_ids(path, key="id"):
    """Question ids from a jsonl file. review_queue.jsonl keys them as 'qid'."""
    ids = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ids.add(json.loads(line)[key])
    return ids


def load_attribution():
    """doc_title -> attribution block, from sources.csv."""
    out = {}
    with open(C.SOURCES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[os.path.splitext(row["filename"])[0]] = {
                "citation": row["title"],
                "source_url": row["source_url"],
                "license": row["license"],
                "license_url": row["license_url"],
                "date_accessed": row["date_accessed"],
                "source_file": row["filename"],
            }
    return out


def trim_provenance(prov):
    """Keep only the identifiers that differ from one answer to the next."""
    if not prov:
        return None
    return {role: {k: v.get(k) for k in PROVENANCE_KEEP}
            for role, v in prov.items()}


def role_checksums(checksums):
    """Keep only the three answer prompt hashes; judge hashes are in README."""
    if not checksums:
        return None
    return {role: checksums[role] for role in C.ROLES if role in checksums}


def trim_verdicts(verdicts):
    """Drop comprehensiveness (PASS for every released answer) and reduce the
    conciseness note to a flag."""
    if not verdicts:
        return None
    out = {}
    for role, v in verdicts.items():
        kept = {k: val for k, val in v.items() if k != "comprehensiveness"}
        kept["conciseness_fluency"] = (
            "PASS_OVER_LIMIT" if v.get("over_word_limit") else "PASS")
        out[role] = kept
    return out


def build_qas(rec, split_for, flagged_ids, reviewed_ids):
    """One qas entry per question, answers keyed by role."""
    meta = rec.get("metadata", {})
    return {
        "id": rec["id"],
        "question": rec["question"],
        "answers": rec["answers"],
        "split": split_for.get(rec["id"]),
        "metadata": {
            "question_type": meta.get("question_type"),
            "construction_method": meta.get("construction_method"),
            "similarities": meta.get("similarities"),
            "word_counts": meta.get("word_counts"),
            "over_word_limit": meta.get("over_word_limit"),
            "readability_grade": meta.get("readability_grade"),
            "stage_verdicts": trim_verdicts(meta.get("stage_verdicts")),
            "flagged_for_review": rec["id"] in flagged_ids,
            "expert_validated": rec["id"] in reviewed_ids,
            "created_at": meta.get("created_at"),
            "prompt_checksums": role_checksums(meta.get("prompt_checksums")),
            "generation_provenance": trim_provenance(
                meta.get("generation_provenance")),
        },
    }


def check_record(rec, seen_ids):
    """Problems that should stop a release."""
    problems = []
    if rec["id"] in seen_ids:
        problems.append(f"{rec['id']}: duplicate id")
    seen_ids.add(rec["id"])
    for role in C.ROLES:
        if not (rec.get("answers", {}).get(role) or "").strip():
            problems.append(f"{rec['id']}: empty {role} answer")
    return problems


def main():
    if not os.path.exists(C.MASTER_PATH):
        raise SystemExit(f"No master file at {C.MASTER_PATH}. Run the pipeline first.")

    split_for = load_splits()
    flagged_ids = load_ids(C.REVIEW_PATH, key="qid")
    reviewed_ids = load_ids(os.path.join(C.DATA_DIR, "review_sample.jsonl"))
    attribution = load_attribution()

    # doc_title -> {"context": str, "qas": [...]}
    docs = defaultdict(lambda: {"context": None, "qas": []})
    seen_ids = set()
    problems = []
    total = skipped = 0

    with open(C.MASTER_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1
            if rec.get("source_partition") != "open":
                skipped += 1              # only CC BY material is released
                continue
            problems.extend(check_record(rec, seen_ids))

            title = rec.get("doc_title", "ICU_Clinical_Guidelines")
            entry = docs[title]
            if entry["context"] is None:
                entry["context"] = rec.get("context", "")
            entry["qas"].append(
                build_qas(rec, split_for, flagged_ids, reviewed_ids))

    for title in docs:
        attr = attribution.get(title)
        if not attr or attr["license"] != LICENCE:
            problems.append(f"{title}: not {LICENCE} in sources.csv")

    if problems:
        for line in problems[:20]:
            print(f"  {line}")
        raise SystemExit(f"{len(problems)} problem(s) found; nothing written.")

    articles = []
    for title, entry in docs.items():
        # One paragraph per document: the context once, then its questions.
        # "title" is the published title; "doc_id" is the filename stem,
        # which every question id is built from.
        attr = attribution[title]
        articles.append({
            "title": attr["citation"],
            "doc_id": title,
            "attribution": {k: v for k, v in attr.items() if k != "citation"},
            "paragraphs": [{"context": entry["context"], "qas": entry["qas"]}],
        })

    split_counts = defaultdict(int)
    for entry in docs.values():
        for q in entry["qas"]:
            split_counts[q.get("split")] += 1

    squad = {
        "version": "ICU-RoleQA-1.0",
        "source_license": LICENCE,
        "note": ("Answers are abstractive. A model wrote them from the "
                 "guideline, so they do not appear in the context verbatim "
                 "and there are no answer offsets. The file nests like "
                 "SQuAD, but 'answers' is keyed by role instead of being a "
                 "list of spans. Exact match and token F1 are not "
                 "meaningful here."),
        "splits": {k: split_counts[k] for k in ("train", "dev", "test")
                   if split_counts.get(k)},
        "data": articles,
    }

    base, ext = os.path.splitext(C.SQUAD_PATH)
    path = f"{base}_open{ext}"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(squad, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

    print(f"  {len(docs)} guidelines  {total - skipped} triples  "
          f"{skipped} skipped  -> {path}")

if __name__ == "__main__":
    main()
