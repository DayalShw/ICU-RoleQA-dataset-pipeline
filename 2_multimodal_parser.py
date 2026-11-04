"""
2_multimodal_parser.py — turn guideline PDFs into clean text.

For each PDF in data/guidelines_raw/, every page is handled in one of three
ways:

  noise   dropped (references, acknowledgements, author lists, boilerplate)
  text    the text layer is extracted directly by PyMuPDF and kept
  visual  the page is rendered as an image, a vision model converts the
          figure or table to structured text, and a model from a DIFFERENT
          vendor checks that conversion against the same image

A page can hold both prose and a table. Its text is always kept; only the
figure conversion is subject to verification, and a rejected figure does not
cost the page its text.

Verification applies to figure extraction only. Text pages are read mechanically
from the PDF's own text layer, so there is nothing for a second model to check.
The unverified risk is misclassification: a page holding an important table but
labelled "text" loses that table's layout, and no verifier would catch it.

A ledger (data/enrichment_ledger.csv) records every document processed, with
the models used, so re-running skips work already done. Delete the ledger to
force reprocessing.

RUN:  python 2_multimodal_parser.py
"""

import os
import re
import csv
import io
import json
import base64

import fitz  # PyMuPDF
from openai import OpenAI
from dotenv import load_dotenv
from collections import Counter

import config as C
from pipeline_utils import (
    load_prompt, atomic_write_text, ResponseCache, DropLog, sha256_text, utc_now,
    vision_completion,
)

load_dotenv(dotenv_path=os.path.join(C.ROOT_DIR, ".env"))

VECTOR_DRAWING_HINT_THRESHOLD = 8
LEDGER_FIELDS = ["doc_title", "source_file", "exact_hash", "normalized_hash",
                 "date_processed", "mode", "pages_kept", "visual_kept",
                 "visual_excluded", "visual_not_extracted", "noise_dropped",
                 "classify_model", "vision_model", "verify_model",
                 "provider"]

# Which inference provider served the models for this run.
#
# Serving PRECISION (FP8 / BF16 / etc) is deliberately NOT recorded here.
# A single value cannot describe three different models, and precision is a
# property of how a third party serves a model rather than anything this
# pipeline sets. It is recorded per model in VERIFICATION.md instead, under
# "Serving precision", alongside the commit IDs and licences.
PROVIDER = "deepinfra"


# ---------------- Stage A: PDF handling ----------------
def open_pdf(path):
    return fitz.open(path)


def page_has_visual(page):
    if page.get_images(full=True):
        return True
    try:
        return len(page.get_drawings()) > VECTOR_DRAWING_HINT_THRESHOLD
    except Exception:
        return False


def render_page_png(page, dpi=150):
    return page.get_pixmap(dpi=dpi).tobytes("png")


def list_pdfs(folder):
    if not os.path.isdir(folder):
        return []
    return [f for f in sorted(os.listdir(folder)) if f.lower().endswith(".pdf")]


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


# ---------------- Noise cleaning (headers/footers + journal metadata) ----------------
_BOILERPLATE_PATTERNS = [
    r'^\s*EDITED BY\b',
    r'^\s*REVIEWED BY\b',
    r'^\s*\*?\s*CORRESPONDENCE\b',

    # Journal date lines. A date must follow, otherwise these match ordinary
    # clinical sentences: "Accepted criteria included prior colonisation" was
    # being deleted by a bare ^ACCEPTED pattern.
    r'^\s*RECEIVED[:\s]+\d',
    r'^\s*REVISED[:\s]+\d',
    r'^\s*ACCEPTED[:\s]+\d',
    r'^\s*PUBLISHED[:\s]+\d',

    r'^\s*CITATION\b',
    r'^\s*COPYRIGHT\b',
    r'^\s*DOI[:\s]',
    r'^\s*https?://',
    r'\bfrontiersin\.org\b',
    r'^\s*10\.\d{4,9}/\S+\s*$',
    r'^\s*\d{1,4}\s*$',
    r'^\s*Frontiers in\b',
    r'not guaranteed\s+or\s+endorsed\s+by\s+the\s+publisher',

    # Page markers. These escape find_recurring_lines because the number
    # differs on every page, so no two lines are identical and nothing looks
    # like a repeating header. Each pattern is anchored to the whole line, so
    # it cannot match a page reference inside a sentence.
    r'^\s*page\s+\d+\s+of\s+\d+\s*$',      # Page 2 of 16
    r'^\s*\d+\s+of\s+\d+\s*$',              # 2 of 16
    r'^\s*[-–—]\s*\d{1,4}\s*[-–—]\s*$',       # - 2 -
    r'^\s*\[\s*\d{1,4}\s*\]\s*$',           # [2]
]
_BOILERPLATE_RE = re.compile('|'.join(_BOILERPLATE_PATTERNS), re.IGNORECASE)


def find_recurring_lines(page_texts, min_frac=0.3, min_len=4):
    """Lines that appear on >= min_frac of pages are running headers/footers."""
    n = len(page_texts)
    if n < 3:
        return set()
    counts = Counter()
    for t in page_texts:
        seen = {ln.strip() for ln in t.splitlines() if len(ln.strip()) >= min_len}
        counts.update(seen)
    threshold = max(2, int(min_frac * n))
    return {line for line, c in counts.items() if c >= threshold}


def clean_text(text, recurring_lines):
    """Drop recurring headers/footers and known metadata lines. Conservative."""
    kept = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s in recurring_lines:
            continue
        if _BOILERPLATE_RE.search(s):
            continue
        kept.append(s)
    return "\n".join(kept).strip()


def strip_front_matter(text, max_scan_lines=80):
    """Remove journal front matter sitting before the article body.

    Front matter means the editor and reviewer names, correspondence address,
    citation block and copyright notice that journals print before the article
    starts. It is not clinical content and should not reach question
    generation.

    The cut is made at the first real article heading - Abstract, Introduction,
    Background or Summary - found within the first `max_scan_lines` lines. The
    scan is limited because a guideline whose Introduction heading appears deep
    in the document would otherwise lose everything before it.

    If no heading is found the text is returned unchanged. An earlier version
    fell back to searching for markers such as CITATION, ACCEPTED or an @ sign
    and cutting at the last match, but this matched ordinary clinical prose:
    in one guideline the phrase "To strengthen methodological consistency, all
    members..." was matched at line 30, which would have deleted the opening of
    the document. Leaving front matter in place is harmless - it is a few lines
    in a document of tens of thousands of characters, and the page classifier
    already drops most of it as noise. Deleting clinical content is not.
    """
    lines = text.splitlines()
    body_headings = re.compile(
        r'^\s*(abstract|introduction|background|summary)\s*$', re.IGNORECASE)

    for i, line in enumerate(lines[:max_scan_lines]):
        if body_headings.match(line.strip()):
            return "\n".join(lines[i:]).strip()

    return text.strip()


# ---------------- Verdict parsing ----------------
def parse_verdict(raw):
    """Return (validated, reason).

    FAILS CLOSED. The old implementation was a substring test that accepted
    'NOT VALIDATED - ...' as validated, because that string contains
    'VALIDATED' and not 'DISAGREE'. Negations are now checked BEFORE the
    positive token, and anything unrecognised counts as a non-validation:
    silently trusting an unparseable verdict is exactly the failure the
    verification step exists to prevent."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    if not text:
        return False, "empty verdict"

    first = text.splitlines()[0].strip()
    upper = first.upper()

    # Negations FIRST — order matters.
    if upper.startswith(("DISAGREE", "NOT VALIDATED", "NOT-VALIDATED",
                         "INVALID", "FAIL")):
        return False, first[:300]
    if upper.startswith("VALIDATED"):
        return True, "validated"
    return False, f"unparseable verdict (failed closed): {first[:200]}"


# ---------------- Stage B: classify + vision ----------------
def _parse_label(raw):
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    try:
        label = json.loads(raw).get("label", "text")
        return label if label in ("noise", "text", "visual") else "text"
    except json.JSONDecodeError:
        # Fall back to a keyword read rather than defaulting everything to
        # "text", which would silently keep reference pages in the corpus.
        low = raw.lower()
        for candidate in ("noise", "visual", "text"):
            if f'"{candidate}"' in low or low.strip() == candidate:
                return candidate
        return "text"


def classify_page(client, cache, system, text, has_visual):
    user = (f"HAS_VISUAL: {has_visual}\n\n"
            f"PAGE TEXT (may be truncated):\n{text[:3500]}")
    raw, _ = vision_completion(
        client, model=C.CLASSIFY_MODEL, system=system, user_text=user,
        image_b64=None, temperature=C.TEMPERATURE, seed=C.SEED,
        max_tokens=C.MAX_TOKENS_CLASSIFY, cache=cache, kind="classify",
    )
    return _parse_label(raw)


def vision_extract(client, cache, system, png_bytes):
    """Convert the page's visual content to structured Markdown.

    Returns (text, truncated). A truncated extraction is a half-read table,
    not a badly-read one - the caller logs it separately so it is not confused
    with a genuine extraction error."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    text, finish_reason = vision_completion(
        client, model=C.VISION_MODEL, system=system,
        user_text="Convert the visual content on this page to structured Markdown.",
        image_b64=b64, temperature=C.TEMPERATURE, seed=C.SEED,
        max_tokens=C.MAX_TOKENS_VISION, cache=cache, kind="vision",
    )
    return text, finish_reason == "length"


def verify_extraction(client, cache, system, png_bytes, extraction):
    """INDEPENDENT cross-family check of the extraction against the image.

    Returns (validated, reason, truncated)."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    raw, finish_reason = vision_completion(
        client, model=C.VERIFY_MODEL, system=system,
        user_text="CANDIDATE EXTRACTION:\n" + extraction,
        image_b64=b64, temperature=C.TEMPERATURE, seed=C.SEED,
        max_tokens=C.MAX_TOKENS_VERIFY, cache=cache, kind="verify",
    )
    validated, reason = parse_verdict(raw)
    return validated, reason, finish_reason == "length"


# ---------------- Ledger ----------------
class EnrichmentLedger:
    def __init__(self, path):
        self.path = path
        self.rows = []
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))
            # Tolerate rows written by the old 8-column 2b_text_enrich schema.
            for r in self.rows:
                for k in LEDGER_FIELDS:
                    r.setdefault(k, "")

    def check(self, full_text, source_file):
        """Has this document been processed before?

        Returns one of:
          "duplicate"          same content already enriched - skip
          "same_name_changed"  same filename, different content - skip and warn,
                               since this is usually an edited or newer version
                               that should be given a distinct filename
          "new"                process it

        Rows from capped test runs (mode ending "_partial") are ignored by both
        checks. A three-page test run must never prevent the same PDF being
        processed in full later.
        """
        exact, norm = sha256_text(full_text), sha256_text(normalize(full_text))
        rows = [r for r in self.rows
                if not str(r.get("mode", "")).endswith("_partial")]

        for r in rows:
            if r.get("exact_hash") == exact or r.get("normalized_hash") == norm:
                return "duplicate", r
        for r in rows:
            if r.get("source_file") == source_file:
                return "same_name_changed", r
        return "new", None

    def add(self, doc_title, source_file, full_text, stats, partial=False):
        self.rows.append({
            "doc_title": doc_title, "source_file": source_file,
            "exact_hash": sha256_text(full_text),
            "normalized_hash": sha256_text(normalize(full_text)),
            "date_processed": utc_now(),
            "mode": "multimodal_partial" if partial else "multimodal",
            "pages_kept": stats["kept"], "visual_kept": stats["visual_kept"],
            "visual_excluded": stats["visual_excluded"],
            "visual_not_extracted": stats.get("visual_not_extracted", 0),
            "noise_dropped": stats["noise"],
            "classify_model": C.CLASSIFY_MODEL,
            "vision_model": C.VISION_MODEL,
            "verify_model": C.VERIFY_MODEL,
            "provider": PROVIDER,
        })
        s = io.StringIO()
        w = csv.DictWriter(s, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(self.rows)
        atomic_write_text(self.path, s.getvalue())


class Enricher:
    def __init__(self):
        key = os.getenv(C.ENRICH_API_KEY_ENV)
        if not key or "paste-your" in key:
            raise ValueError(f"{C.ENRICH_API_KEY_ENV} missing/placeholder in .env")
        if C.VISION_MODEL == C.VERIFY_MODEL:
            raise ValueError(
                "VISION_MODEL and VERIFY_MODEL must differ — the verification "
                "step is only meaningful if a different model family checks the "
                "extraction.")

        self.client = OpenAI(api_key=key, base_url=C.ENRICH_BASE_URL)
        self.cache = ResponseCache(os.path.join(C.CACHE_DIR, "responses"))
        self.log = DropLog(os.path.join(C.LOG_DIR, "enrichment_log.jsonl"))
        self.ledger = EnrichmentLedger(C.ENRICH_LEDGER_PATH)
        self.classify_system, _ = load_prompt(os.path.join(C.ROOT_DIR, C.CLASSIFY_PROMPT_FILE))
        self.vision_system, _ = load_prompt(os.path.join(C.ROOT_DIR, C.VISION_PROMPT_FILE))
        self.verify_system, _ = load_prompt(os.path.join(C.ROOT_DIR, C.VERIFY_PROMPT_FILE))
        os.makedirs(C.ENRICHED_DIR, exist_ok=True)

    def enrich_pdf(self, path):
        """Process one PDF. Returns (status, message_or_path, stats).

        status is one of: enriched, skipped_duplicate, skipped_name_clash,
        or failed.
        """
        fn = os.path.basename(path)
        stem = os.path.splitext(fn)[0]

        # A corrupt, encrypted or unreadable PDF must not stop the run. With
        # dozens of files queued, one bad document should cost that document
        # only.
        try:
            doc = open_pdf(path)
        except Exception as e:
            self.log.record(stem, "enrich_open_failed", None, str(e)[:300],
                            {"infrastructure": True})
            return "failed", f"could not open the PDF: {e}", None

        try:
            return self._enrich_open_pdf(doc, fn, stem)
        finally:
            # Always release the file handle, including when a model call
            # raises partway through the page loop.
            doc.close()

    def _enrich_open_pdf(self, doc, fn, stem):
        n = len(doc)
        cap = n if not C.MAX_PAGES else min(n, C.MAX_PAGES)
        partial = cap < n

        # Hash only the pages actually processed. Hashing the whole PDF during
        # a capped test run would record the full document as done, and the
        # later full run would be skipped as a duplicate.
        full_text = "\n".join(doc[i].get_text() for i in range(cap))

        # A PDF with no text layer - a scan, or one whose internal data is
        # damaged - yields an empty string here. Every such document produces
        # the SAME hash, so without this check the second one is reported as a
        # duplicate of the first and silently skipped.
        if len(normalize(full_text)) < 500:
            self.log.record(stem, "enrich_no_text", None,
                            "almost no extractable text",
                            {"characters_found": len(normalize(full_text)),
                             "infrastructure": True})
            return ("failed",
                    "almost no readable text in this PDF. It is probably a scan, "
                    "or its internal data is damaged. Try opening it in Preview "
                    "and using File > Export as PDF, or download it again from "
                    "PubMed Central.", None)

        verdict, existing = self.ledger.check(full_text, fn)
        if verdict == "duplicate":
            return ("skipped_duplicate",
                    f"already enriched as '{existing['doc_title']}' on "
                    f"{existing['date_processed'][:10]}", None)
        if verdict == "same_name_changed":
            return ("skipped_name_clash",
                    "same filename, different content — rename if it's a new version", None)

        raw_pages = [doc[i].get_text() for i in range(cap)]
        recurring = find_recurring_lines(raw_pages)

        blocks = []
        stats = {"kept": 0, "visual_kept": 0, "visual_excluded": 0,
                 "noise": 0, "visual_not_extracted": 0}

        for i in range(cap):
            page = doc[i]
            text = clean_text(raw_pages[i], recurring)
            has_visual = page_has_visual(page)

            if not text and not has_visual:
                self.log.record(stem, "enrich_noise_drop", None,
                                "boilerplate-only page", {"page": i + 1})
                stats["noise"] += 1
                continue

            label = classify_page(self.client, self.cache, self.classify_system,
                                  text, has_visual)

            # Silent-loss check. PyMuPDF found images or vector drawings on
            # this page, but the classifier decided it holds no clinically
            # important visual content. If that judgement is wrong, the page's
            # text is kept but the table's LAYOUT is lost - and no verifier
            # ever sees it, because no extraction was attempted.
            #
            # This is the one path where content can disappear without any
            # record. Logging it does not prevent the loss, but it makes the
            # rate measurable rather than assumed.
            if has_visual and label == "text":
                stats["visual_not_extracted"] += 1
                self.log.record(stem, "enrich_visual_not_extracted", None,
                                "page has images or vector drawings but was "
                                "classified as text; no extraction attempted",
                                {"page": i + 1})

            if label == "noise":
                self.log.record(stem, "enrich_noise_drop", None,
                                "non-clinical page", {"page": i + 1})
                stats["noise"] += 1
                continue

            if text:
                blocks.append(text)
            stats["kept"] += 1

            if label == "visual":
                png = render_page_png(page, C.VISION_DPI)
                extraction, extract_cut = vision_extract(
                    self.client, self.cache, self.vision_system, png)

                if extract_cut:
                    # The extraction stopped mid-table because it hit the token
                    # limit. That is a configuration problem, not a bad reading,
                    # and it must be logged as such - otherwise the verifier
                    # rejects the half-written table and it looks like an
                    # extraction failure. Raise MAX_TOKENS_VISION if this appears.
                    self.log.record(stem, "enrich_extract_truncated", None,
                                    f"extraction hit MAX_TOKENS_VISION "
                                    f"({C.MAX_TOKENS_VISION}); raise the limit",
                                    {"page": i + 1, "infrastructure": True,
                                     "extraction": extraction})
                    stats["visual_excluded"] += 1
                    continue

                ok, reason, verify_cut = verify_extraction(
                    self.client, self.cache, self.verify_system, png, extraction)

                if verify_cut:
                    # The verifier ran out of room before reaching a verdict.
                    # Also infrastructure, not a judgement about the extraction.
                    self.log.record(stem, "enrich_verify_truncated", None,
                                    f"verdict hit MAX_TOKENS_VERIFY "
                                    f"({C.MAX_TOKENS_VERIFY}); raise the limit",
                                    {"page": i + 1, "infrastructure": True,
                                     "extraction": extraction})
                    stats["visual_excluded"] += 1
                    continue

                if ok:
                    blocks.append(f"[Figure/table converted from page {i + 1}]\n{extraction}")
                    stats["visual_kept"] += 1
                else:
                    self.log.record(stem, "enrich_verify_fail", None, reason,
                                    {"page": i + 1,
                                     "extraction_sha": sha256_text(extraction),
                                     "extraction": extraction})
                    stats["visual_excluded"] += 1

        doc_text = "\n\n".join(b for b in blocks if b.strip())
        doc_text = strip_front_matter(doc_text)
        out_path = os.path.join(C.ENRICHED_DIR, stem + ".txt")
        atomic_write_text(out_path, doc_text)
        self.ledger.add(stem, fn, full_text, stats, partial=partial)
        return ("enriched", out_path, stats)


if __name__ == "__main__":
    enr = Enricher()
    pdfs = list_pdfs(C.RAW_DIR)
    if not pdfs:
        raise SystemExit(f"No PDF files in {C.RAW_DIR}.")

    failed = []
    for fn in pdfs:
        status, info, stats = enr.enrich_pdf(os.path.join(C.RAW_DIR, fn))
        if status == "enriched":
            print(f"OK  {fn}")
            print(f"    kept {stats['kept']} pages | {stats['visual_kept']} visual pages verified & kept "
                  f"| {stats['visual_excluded']} excluded | {stats['noise']} noise pages dropped")
            if stats.get("visual_not_extracted"):
                print(f"    note: {stats['visual_not_extracted']} page(s) had "
                      f"graphics but were classified as text - no extraction "
                      f"attempted, see the log")
            print(f"    -> {info}")
        elif status == "failed":
            failed.append(fn)
            print(f"!!  {fn}: {info}")
        else:
            print(f"--  {fn}: {info}")

    print(f"\nEnrichment ledger: {C.ENRICH_LEDGER_PATH}")
    print(f"Models: extract={C.VISION_MODEL} | verify={C.VERIFY_MODEL} "
          f"| provider={PROVIDER}")
    if failed:
        print(f"\n{len(failed)} PDF(s) could not be opened and were skipped:")
        for fn in failed:
            print(f"    {fn}")
        print("Check whether these are password-protected or damaged.")
