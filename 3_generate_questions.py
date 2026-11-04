"""
3_generate_questions.py - turn each enriched guideline into a pool of
role-differentiating clinical questions.

Reads the .txt files written by 2_multimodal_parser.py, asks the model for a
set of questions per document, and appends each one as a line to
data/question_pool.jsonl.

How many questions a document gets depends on its length, and that total is
split across the nine question categories defined in config.py. Without
per-category quotas the model produces whichever category is easiest to write,
which in practice means many near-identical treatment questions.

Each question carries its source licence and partition, looked up from
sources.csv. This has to happen here: matching thousands of questions back to
their sources afterwards is not practical.

A ledger (data/question_generation_ledger.csv) records every document already
processed, checked three ways - exact content, near-identical content, and same
filename with different content. Delete the ledger to force reprocessing.

Question IDs are built from a hash of the document text, so the same text always
produces the same IDs and a re-run cannot create duplicates. Note the
consequence: if the enriched text changes, every ID for that document changes
too, and any downstream reference to the old IDs is orphaned.

RUN:  python 3_generate_questions.py
"""

import os
import re
import csv
import json

from openai import OpenAI
from dotenv import load_dotenv

import config as C
from pipeline_utils import (
    chat_completion, load_prompt, atomic_write_text,
    ResponseCache, JsonlSink, sha256_text, utc_now,
)

load_dotenv(dotenv_path=os.path.join(C.ROOT_DIR, ".env"))

LEDGER_FIELDS = ["doc_title", "source_file", "language", "exact_hash",
                 "normalized_hash", "date_processed", "n_questions"]


def doc_language(filename):
    return "de" if filename.lower().endswith(".de.txt") else "en"


def doc_title_from(filename):
    base = os.path.basename(filename)
    for suf in (".de.txt", ".en.txt", ".txt"):
        if base.lower().endswith(suf):
            return base[: -len(suf)]
    return os.path.splitext(base)[0]


def normalize(text):
    """Collapse case, whitespace and punctuation so a re-downloaded or
    re-formatted copy of the same guideline hashes to the same value."""
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def parse_questions(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    data = json.loads(raw)
    if not isinstance(data, list):
        data = data.get("questions", []) if isinstance(data, dict) else []
    out = []
    for item in data:
        if isinstance(item, str):
            out.append({"question": item, "method": "unspecified",
                        "type": "unspecified"})
        elif isinstance(item, dict) and item.get("question"):
            qtype = item.get("type", "unspecified")
            # Never silently accept a label outside the documented taxonomy —
            # an unknown value would quietly break per-category yield analysis.
            if qtype not in C.QUESTION_TYPES and qtype != "unspecified":
                qtype = "unspecified"
            out.append({"question": item["question"],
                        "method": item.get("method", "unspecified"),
                        "type": qtype})
    return out


def load_source_partitions():
    """Map enriched-document stem -> (licence, partition) from sources.csv.

    Stamped onto every question so the dataset can later be split into the
    CC BY ('open') and CC BY-NC ('nc') releases. Doing this at generation time
    is the whole point: backfilling a licence field across thousands of
    questions after the fact means matching them up by hand.
    """
    mapping = {}
    if not os.path.exists(C.SOURCES_CSV):
        return mapping
    with open(C.SOURCES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn = (row.get("filename") or "").strip()
            if not fn:
                continue
            stem = os.path.splitext(fn)[0]
            lic = (row.get("license") or "").strip()
            low = lic.lower().replace("-", " ")
            if " nc" in f" {low} " or "noncommercial" in low:
                part = "nc"
            elif "cc by" in low or "cc0" in low or "public domain" in low:
                part = "open"
            else:
                part = "UNKNOWN"
            mapping[stem] = (lic, part)
    return mapping


class GuidelineLedger:
    """Human-readable CSV record of every guideline already processed."""

    def __init__(self, path):
        self.path = path
        self.rows = []
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))

    def check(self, text, source_file):
        """Has this document been turned into questions before?

        Returns (verdict, existing_row) where verdict is one of:
          "duplicate_content"   same or near-identical text already processed
          "same_name_changed"   same filename, different content - usually an
                                edited or newer version, which should be given
                                a distinct filename before processing
          "new"                 process it

        Rows are read with .get() so a ledger written by an older version, or
        one that has been hand-edited, cannot crash the run on a missing column.
        """
        exact = sha256_text(text)
        norm = sha256_text(normalize(text))
        for r in self.rows:
            if r.get("exact_hash") == exact or r.get("normalized_hash") == norm:
                return "duplicate_content", r
        for r in self.rows:
            if r.get("source_file") == source_file:
                return "same_name_changed", r
        return "new", None

    def add(self, doc_title, source_file, language, text, n_questions):
        self.rows.append({
            "doc_title": doc_title,
            "source_file": source_file,
            "language": language,
            "exact_hash": sha256_text(text),
            "normalized_hash": sha256_text(normalize(text)),
            "date_processed": utc_now(),
            "n_questions": n_questions,
        })
        self._save()

    def _save(self):
        import io
        s = io.StringIO()
        w = csv.DictWriter(s, fieldnames=LEDGER_FIELDS)
        w.writeheader()
        w.writerows(self.rows)
        atomic_write_text(self.path, s.getvalue())


class QuestionGenerator:
    def __init__(self):
        key = os.getenv(C.GEN_API_KEY_ENV)
        if not key or "paste-your" in key or "your_actual" in key:
            raise ValueError(f"{C.GEN_API_KEY_ENV} missing/placeholder in .env")
        self.client = OpenAI(api_key=key, base_url=C.GEN_BASE_URL)
        self.system, self.prompt_hash = load_prompt(
            os.path.join(C.ROOT_DIR, C.QUESTION_PROMPT_FILE))
        self.cache = ResponseCache(os.path.join(C.CACHE_DIR, "responses"))
        self.ledger = GuidelineLedger(C.QGEN_LEDGER_PATH)
        self.pool = JsonlSink(C.POOL_PATH, id_key="question_id")
        self.partitions = load_source_partitions()

    def generate_for_document(self, text, doc_title, source_file, language):
        verdict, existing = self.ledger.check(text, source_file)
        if verdict == "duplicate_content":
            return ("skipped_duplicate",
                    f"already processed as '{existing.get('doc_title')}' on "
                    f"{str(existing.get('date_processed'))[:10]} "
                    f"({existing.get('n_questions')} questions)", 0)
        if verdict == "same_name_changed":
            return ("skipped_name_clash",
                    f"a DIFFERENT document with the same filename was already "
                    f"processed on {str(existing.get('date_processed'))[:10]}. "
                    f"If this is a new version you want to include, rename the "
                    f"file (e.g. add the year) and run again.", 0)

        doc_hash = sha256_text(text)[:8].upper()
        # Licence partition for this document, looked up once per document.
        # Stamped onto every question so the pool can later be split into the
        # CC BY ('open') and CC BY-NC ('nc') releases. CC BY material cannot be
        # re-released under NC terms, and NC material cannot be released as
        # CC BY, so the two partitions must stay separable from the start.
        stem = doc_title_from(source_file)
        source_license, source_partition = self.partitions.get(
            stem, ("UNKNOWN", "UNKNOWN"))
        if source_partition == "UNKNOWN":
            # Loud, not silent. An UNKNOWN partition means these questions
            # cannot be assigned to either release, and the usual cause is an
            # enriched .txt whose name no longer matches its PDF in sources.csv.
            print(f"   !! no licence found for '{stem}' — check sources.csv. "
                  f"Questions will be marked UNKNOWN and cannot be released.")
        # Length-proportional total, then split across the nine categories.
        # A flat count makes short guidelines repeat themselves and leaves long
        # ones mostly unused; per-category quotas stop the model filling the
        # pool with whichever category is easiest to write.
        word_count = len(text.split())
        n_requested = C.questions_for_length(word_count)
        quotas = C.question_quotas(n_requested)
        quota_lines = "\n".join(f"  {cat:<14} {n}" for cat, n in quotas if n > 0)

        user = (f"Document title: {doc_title}\n"
                f"Total questions to generate: {n_requested}\n\n"
                f"QUOTA (target per category; return fewer if this document "
                f"cannot support a category):\n{quota_lines}\n\n"
                f"Full document:\n{text}")
        raw, prov = chat_completion(
            self.client, model=C.GEN_MODEL, system=self.system, user=user,
            temperature=C.TEMPERATURE, seed=C.SEED,
            max_tokens=C.MAX_TOKENS_QUESTIONS, cache=self.cache,
        )

        if prov.get("finish_reason") == "length":
            return ("truncated",
                    "hit max_tokens — raise MAX_TOKENS_QUESTIONS or lower "
                    "QUESTIONS_PER_DOC", 0)

        try:
            questions = parse_questions(raw)
        except json.JSONDecodeError:
            return ("parse_error",
                    "could not parse the model's JSON for this document", 0)

        saved = 0
        for i, q in enumerate(questions):
            qid = f"Q-{doc_hash}_{i:03d}"
            record = {
                "question_id": qid,
                "clinical_question": q["question"],
                "source_file": source_file,
                "doc_title": doc_title,
                "language": language,
                "source_license": source_license,     # e.g. "CC BY 4.0"
                "source_partition": source_partition, # "open" | "nc" | "UNKNOWN"
                "metadata": {
                    "method": q["method"],
                    "question_type": q["type"],   # taxonomy label, for per-category yield
                    "doc_words": word_count,      # so counts can be checked against length
                    "n_requested": n_requested,   # what was asked for vs what came back
                    "doc_hash": doc_hash,
                    "source_file": source_file,
                    "prompt_checksum": self.prompt_hash,
                    "generation_provenance": prov,
                    "created_at": utc_now(),
                },
            }
            if not self.pool.has(qid):
                self.pool.append(record)
                saved += 1

        if saved == 0:
            return ("no_questions",
                    "model returned no usable questions — not recorded, "
                    "will retry on next run", 0)

        # Record in the ledger only after the questions are safely written.
        self.ledger.add(doc_title, source_file, language, text, saved)
        return ("generated", f"{saved} questions", saved)


def load_documents(enriched_dir):
    for fn in sorted(os.listdir(enriched_dir)):
        if not fn.lower().endswith(".txt"):
            continue
        with open(os.path.join(enriched_dir, fn), "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            yield fn, text


if __name__ == "__main__":
    if not os.path.isdir(C.ENRICHED_DIR):
        raise SystemExit(f"No enriched folder at {C.ENRICHED_DIR}. "
                         f"Run 2_multimodal_parser.py first.")

    gen = QuestionGenerator()
    total, docs, failed = 0, 0, []

    for fn, text in load_documents(C.ENRICHED_DIR):
        docs += 1
        title = doc_title_from(fn)

        # One failing document must not end the run. Questions already written
        # are safe because the pool is append-only, but without this the
        # remaining documents would never be attempted.
        try:
            status, msg, n = gen.generate_for_document(
                text, title, fn, doc_language(fn))
        except Exception as e:
            failed.append(title)
            print(f"!!  failed               {title}  - {e}")
            continue

        marker = "OK " if status == "generated" else "-- "
        print(f"{marker} {status:20s} {title}  - {msg}")
        total += n

    if docs == 0:
        print(f"No .txt documents found in {C.ENRICHED_DIR}.")
    else:
        print(f"\n{total} new question(s) added to {C.POOL_PATH}")
        print(f"Ledger of processed guidelines: {C.QGEN_LEDGER_PATH}")
        if failed:
            print(f"\n{len(failed)} document(s) failed and were skipped:")
            for title in failed:
                print(f"    {title}")
            print("Re-run to retry them; documents already done will be skipped.")