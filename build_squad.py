"""
build_squad.py — derive the SQuAD-format release files from the master dataset.

Run this at the END, after filtering. data/dataset_master.jsonl is the source of
truth; the SQuAD files are a VIEW regenerated from it at any time. Never edit a
SQuAD file by hand and never treat it as the master.

WHY THIS SCRIPT WRITES SEPARATE FILES PER LICENCE
--------------------------------------------------------------------------
The source guidelines carry two different licences:
  CC BY 4.0     ("open" partition)  - commercial use permitted
  CC BY-NC 4.0  ("nc" partition)    - commercial use prohibited

CC BY forbids adding restrictions, so CC BY material cannot be re-released
under NonCommercial terms. CC BY-NC material cannot be released as CC BY.
A single mixed file therefore cannot carry a valid licence.

Each record already knows its own partition, recorded at question generation
and carried through filtering. This script uses that field to write:

    clinical_role_qa_squad_open.json   -> releasable as CC BY 4.0
    clinical_role_qa_squad_nc.json     -> releasable as CC BY-NC-SA 4.0
    clinical_role_qa_squad_UNKNOWN.json -> must be resolved before release

Anything intended for non-research use must be built from the OPEN file only.

WHY THERE IS NO answer_start
--------------------------------------------------------------------------
Real SQuAD is EXTRACTIVE: each answer is a literal span copied from the
context, identified by a character offset. The MIMIC-III clinical QA dataset
on PhysioNet follows that convention.

These answers are ABSTRACTIVE - written prose that does not appear verbatim in
the guideline - so no offset exists. Rather than carry a -1 sentinel in a slot
where SQuAD does not put one (a real offset lives inside the answer object, not
beside it), each question is marked is_abstractive and the file header carries
answer_format "abstractive". State this in the thesis: the SQuAD document
nesting convention is followed, but the answer schema is not, and standard
extractive SQuAD tooling will not work unmodified.

TWO OUTPUT SHAPES
--------------------------------------------------------------------------
SQUAD_ROLE_KEYED = True  (default) follows the study design's own example:
one qas entry per question, with an "answers" object keyed by role, plus a
metadata block carrying the filter scores.

SQUAD_ROLE_KEYED = False produces one qas entry per role-answer, which is
closer to standard SQuAD tooling but loses the link between the three answers
to the same question.

WHAT EACH QUESTION CARRIES BEYOND SQUAD
--------------------------------------------------------------------------
split              train / dev / test, read from phase2_v2/data/*_triples.jsonl
flagged_for_review the filter accepted the triple but recorded a reservation
expert_validated   the triple was in the 20-triple expert review sample
stage_verdicts     the filter verdicts per role. The comprehensiveness line is
                   omitted: it reads PASS for every released answer. The
                   conciseness note is reduced to PASS / PASS_OVER_LIMIT.
prompt_checksums   the three answer prompt hashes; judge hashes are in the README
generation_provenance
                   API response id, system fingerprint, finish reason and
                   user-prompt hash per answer; the fixed settings are in
                   the README

Each document's "title" is the published title of the guideline, taken from
sources.csv, and "doc_id" is the filename stem used as its identifier and as
the prefix of every question id drawn from it. An "attribution" block carries
the licence, the URL and the access date, so the licence travels with the text
instead of living only in the repository.

RUN:  python build_squad.py
"""

import os
import json
import csv
from collections import defaultdict

import config as C

# One qas entry per question with three role-keyed answers (matches the study
# design), rather than three separate entries. See the note above.
SQUAD_ROLE_KEYED = True

# Include the full guideline text in each paragraph's "context" field.
#
# TRUE reproduces the standard SQuAD shape but redistributes the entire source
# guideline inside the dataset, repeated once per paragraph entry. For CC BY-NC
# sources that is a redistribution of NonCommercial material; for CC BY sources
# it carries an attribution obligation. It also makes the file very large.
#
# FALSE replaces the context with a reference: document title, source file and
# a SHA-256 of the text, so the corpus can be reconstructed from sources.csv
# without the dataset itself carrying the guidelines.
INCLUDE_FULL_CONTEXT = True


def sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_splits():
    """id -> 'train' | 'dev' | 'test', from the Phase 2 split files.

    Those files are not part of this repository; the published split travels
    with the released dataset. When they are absent the split field is left
    null and the rest of the file is written as normal."""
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
    """The question ids listed in a jsonl file. review_queue.jsonl keys the
    question under 'qid'; its 'id' also carries the stage and the role, so
    matching on 'id' there silently finds nothing."""
    ids = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ids.add(json.loads(line)[key])
    return ids


def load_attribution():
    """doc_title -> attribution block, from sources.csv. doc_title is the
    source filename without its extension."""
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


# The generation settings (model, temperature, seed, token limit) and the
# judge prompt hashes are the same for every record, so they are documented in
# the README instead of being repeated 1,537 times. These two helpers keep only
# what differs from one triple to the next.
PROVENANCE_KEEP = ("response_id", "system_fingerprint", "finish_reason",
                   "prompt_user_sha256")
ROLES = ("physician", "nurse", "student")


def trim_provenance(prov):
    """Per-answer identifiers only. The system prompt hash is dropped because
    prompt_checksums already carries it."""
    if not prov:
        return None
    return {role: {k: v.get(k) for k in PROVENANCE_KEEP}
            for role, v in prov.items()}


def role_checksums(checksums):
    """Only the three answer prompts. The seven judge prompt hashes are
    identical for every record and are listed in the README."""
    if not checksums:
        return None
    return {role: checksums[role] for role in ROLES if role in checksums}


def trim_verdicts(verdicts):
    """The filter verdicts per role, with two reductions. comprehensiveness
    reads PASS for every released answer, so it carries no information and is
    documented once instead. The conciseness note repeated the word count and
    the limit, both already available, so it becomes a flag."""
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
    return [{
        "id": rec["id"],
        "question": rec["question"],
        "answers": rec["answers"],          # {physician, nurse, student}
        "split": split_for.get(rec["id"]),  # train / dev / test
        "is_impossible": False,
        "is_abstractive": True,
        "metadata": {
            "question_type": meta.get("question_type"),
            "construction_method": meta.get("construction_method"),
            # The licence, the partition and the source filename are not
            # repeated here: they are in the file header and in each
            # document's attribution block.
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
    }]


def build_qas_flat(rec):
    """One qas entry per role-answer. Closer to standard SQuAD tooling, but the
    three answers to a question are no longer linked."""
    meta = rec.get("metadata", {})
    out = []
    for role, answer in rec["answers"].items():
        out.append({
            "id": f"{rec['id']}_{role.upper()}",
            "question": rec["question"],
            "role": role,
            "answers": [{"text": answer,
                         "is_abstractive": True}],
            "is_impossible": False,
            "metadata": {
                "question_type": meta.get("question_type"),
                "source_license": rec.get("source_license"),
                "source_partition": rec.get("source_partition"),
            },
        })
    return out


def main():
    if not os.path.exists(C.MASTER_PATH):
        raise SystemExit(f"No master file at {C.MASTER_PATH}. Run the pipeline first.")

    split_for = load_splits()
    flagged_ids = load_ids(C.REVIEW_PATH, key="qid")
    reviewed_ids = load_ids(os.path.join(C.DATA_DIR, "review_sample.jsonl"))
    attribution = load_attribution()

    # partition -> doc_title -> {"context": str, "qas": [...]}
    #
    # SQuAD nests questions UNDER a shared context: one paragraph object holds
    # the passage once, and every question about that passage sits in its qas
    # array. An earlier version of this script created a separate paragraph
    # per question, so a guideline with 80 questions was written out 80 times -
    # producing a 10.7 MB file where ~2 MB was needed, and misrepresenting the
    # format. Questions are now grouped by document.
    by_partition = defaultdict(lambda: defaultdict(
        lambda: {"context": None, "qas": []}))
    counts = defaultdict(int)
    total = 0

    with open(C.MASTER_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1

            partition = rec.get("source_partition") or "UNKNOWN"
            counts[partition] += 1
            title = rec.get("doc_title", "ICU_Clinical_Guidelines")

            entry = by_partition[partition][title]
            if entry["context"] is None:
                entry["context"] = rec.get("context", "")
                entry["source_file"] = rec.get("source_file")
            entry["qas"].extend(
                build_qas(rec, split_for, flagged_ids, reviewed_ids)
                if SQUAD_ROLE_KEYED else build_qas_flat(rec))

    licence_for = {
        "open": "CC BY 4.0",
        "nc": "CC BY-NC 4.0 (release as CC BY-NC-SA 4.0 on PhysioNet)",
        "UNKNOWN": "UNRESOLVED - do not release",
    }

    base, ext = os.path.splitext(C.SQUAD_PATH)
    for partition, docs in by_partition.items():
        articles = []
        for title, entry in docs.items():
            # One paragraph per document: the context once, all its questions
            # in the qas array. This is the SQuAD convention.
            # The context goes first and its questions after it, which is the
            # order SQuAD uses and the order a person reads in. Built the other
            # way round, the context lands tens of thousands of lines below the
            # qas array and looks absent.
            paragraph = {}
            if INCLUDE_FULL_CONTEXT:
                paragraph["context"] = entry["context"]
            else:
                paragraph["context_reference"] = {
                    "doc_title": title,
                    "source_file": entry.get("source_file"),
                    "sha256": sha256_text(entry["context"]) if entry["context"] else None,
                    "note": "Full text not redistributed. Retrieve the source "
                            "guideline using sources.csv and verify with this hash.",
                }
            paragraph["qas"] = entry["qas"]
            # "title" is the guideline's published title; the filename stem
            # stays as "doc_id" because question ids are built from it.
            attr = attribution.get(title)
            article = {"title": attr["citation"] if attr else title,
                       "doc_id": title}
            if attr:
                article["attribution"] = {k: v for k, v in attr.items()
                                          if k != "citation"}
            article["paragraphs"] = [paragraph]
            articles.append(article)

        split_counts = defaultdict(int)
        n_flagged = n_reviewed = 0
        for entry in docs.values():
            for q in entry["qas"]:
                split_counts[q.get("split")] += 1
                md = q.get("metadata", {})
                n_flagged += bool(md.get("flagged_for_review"))
                n_reviewed += bool(md.get("expert_validated"))

        squad = {
            "version": "ICU-RoleQA-1.0",
            "partition": partition,
            "source_license": licence_for.get(partition, "UNKNOWN"),
            "answer_format": "abstractive",
            "note": ("Follows the SQuAD document nesting convention with one "
                     "documented extension: 'answers' is an object keyed by "
                     "clinical role rather than a list of extractive spans. "
                     "Answers are model-generated prose, not context spans, so "
                     "there are no answer offsets and span-based SQuAD metrics "
                     "(exact match, token F1) do not apply."),
            "splits": {k: split_counts[k] for k in ("train", "dev", "test")
                       if split_counts.get(k)},
            "data": articles,
        }
        path = f"{base}_{partition}{ext}"
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(squad, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        n_docs = len(docs)
        n_qas = sum(len(e["qas"]) for e in docs.values())
        n_attr = sum(1 for a in articles if "attribution" in a)
        splits_txt = "  ".join(f"{k} {split_counts[k]}"
                               for k in ("train", "dev", "test")
                               if split_counts.get(k)) or "none"
        print(f"  {partition:8} {counts[partition]:5} triples  {n_docs:3} doc(s)  "
              f"{n_qas:5} qas  {size_mb:7.1f} MB  -> {os.path.basename(path)}")
        print(f"           splits: {splits_txt}")
        print(f"           flagged_for_review {n_flagged}   "
              f"expert_validated {n_reviewed}   attribution {n_attr}/{n_docs}")

    print(f"\n{total} triples across {len(by_partition)} licence partition(s).")

    if counts.get("UNKNOWN"):
        print(f"\n  WARNING: {counts['UNKNOWN']} triple(s) have no licence "
              f"partition and CANNOT be released until resolved.")
        print(f"  Check sources.csv covers every source file, then re-run the "
              f"pipeline so the partition is recorded.")

    print("\n  The two partitions must be released SEPARATELY. CC BY material")
    print("  cannot be re-released under NonCommercial terms, and CC BY-NC")
    print("  material cannot be released as CC BY. Anything intended for")
    print("  non-research use must be built from the 'open' file only.")

    if INCLUDE_FULL_CONTEXT:
        print("\n  NOTE: full guideline text is embedded in every paragraph.")
        print("  For the NC partition this redistributes NonCommercial material.")
        print("  Set INCLUDE_FULL_CONTEXT = False to publish hashes and")
        print("  references instead, and reconstruct the corpus from sources.csv.")


if __name__ == "__main__":
    main()
