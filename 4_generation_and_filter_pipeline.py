"""Generate three role answers per question and filter them.

Reads data/question_pool.jsonl, writes accepted triples to
data/dataset_master.jsonl. Re-running skips questions already there, so an
interrupted run can be resumed.

Stages run 0, 1, 2, 3, 5, then 4: differentiation compares all three answers,
so it needs them all to exist first. See README.
"""

import os
import re
import json
import collections

from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
import textstat

import config as C
from pipeline_utils import (
    JsonlSink, ResponseCache, DropLog, chat_completion, load_prompt, utc_now,
)

load_dotenv(dotenv_path=os.path.join(C.ROOT_DIR, ".env"))


def leading_token(text):
    """First bare word of a judge reply, upper-cased and stripped of markdown.

    Verdicts must be read from the leading token, never by searching the whole reply:
    'The answer does not PASS' contains 'PASS'. An off-format reply is then rejected rather than
    misread, which loses a good answer to the drop log instead of letting a bad one into the dataset.
    """
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`").strip()
    t = t.lstrip("*_# \t")
    if not t:
        return ""
    first = t.splitlines()[0].strip()
    parts = first.split(":")[0].split()
    if not parts:
        return ""
    return parts[0].strip("*_.,;-").upper()


class FilterPipeline:
    """Generates the three role answers for a question and runs every check."""
    def __init__(self):
        key = os.getenv(C.GEN_API_KEY_ENV)
        if not key or "paste-your" in key or "your_actual" in key:
            raise ValueError(f"{C.GEN_API_KEY_ENV} missing/placeholder in .env")

        jkey = os.getenv(C.JUDGE_API_KEY_ENV)
        if not jkey or "paste-your" in jkey:
            raise ValueError(f"{C.JUDGE_API_KEY_ENV} missing/placeholder in .env")

        if C.GEN_MODEL == C.JUDGE_MODEL:
            raise ValueError("Generator and judge must differ (a model should "
                             "not grade its own work).")

        self.client = OpenAI(api_key=key, base_url=C.GEN_BASE_URL)           # generation
        self.judge_client = OpenAI(api_key=jkey, base_url=C.JUDGE_BASE_URL)  # judging
        self.cfg = C.RunConfig()

        self.master = JsonlSink(C.MASTER_PATH, id_key="id")
        self.cache = ResponseCache(os.path.join(C.CACHE_DIR, "responses"))
        self.drops = DropLog(os.path.join(C.LOG_DIR, "drops.jsonl"))
        self.review = JsonlSink(C.REVIEW_PATH, id_key="id")

        # One file per role: an answer that passed its own checks is still
        # usable even if another role's answer for the same question failed.
        os.makedirs(C.ROLE_PAIRS_DIR, exist_ok=True)
        self.role_pairs = {
            role: JsonlSink(C.role_pairs_path(role), id_key="id")
            for role in C.ROLES
        }

        self.prompts, self.prompt_hashes = {}, {}
        for name, rel in C.PROMPT_FILES.items():
            text, h = load_prompt(os.path.join(C.ROOT_DIR, rel))
            self.prompts[name] = text
            self.prompt_hashes[name] = h

        self._encoders = {}  # loaded on first use
        # Review notes, written only if the whole QA pair is accepted.
        self._pending_review = []
        self.finished = self._load_finished()

    def _load_finished(self):
        """Questions an earlier run rejected for good: the master file holds
        only accepted QA pairs, so without this every run would retry all of these from scratch.
        """
        finished = set()
        if C.RETRY_FAILED_QUESTIONS:
            return finished
        path = os.path.join(C.LOG_DIR, "drops.jsonl")
        if not os.path.exists(path):
            return finished
        final_stages = ("0_prefilter", "incomplete_triple", "4_differentiation")
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("stage") in final_stages:
                    finished.add(rec["id"])
        return finished

    # ---------- encoders (Stage 4) ----------
    def _encoder(self):
        name = C.EMBED_MODEL_EN
        if name not in self._encoders:
            self._encoders[name] = SentenceTransformer(name)
        return self._encoders[name]

    # ---------- generation (with optional corrective revision note) ----------
    def _generate_answer(self, role, question, context, revision_note=""):
        """Generate one role answer. The role prompt is the system message."""
        if C.ROLE_PROMPT_IN_SYSTEM:
            # Role instruction in SYSTEM - strongest role conditioning.
            system = self.prompts[role]
            user = f"Source document context:\n{context}\n\nQuestion:\n{question}"
        else:
            # Document in SYSTEM - cacheable across roles and questions.
            system = C.DOC_SYSTEM_PREAMBLE + context
            user = f"{self.prompts[role]}\n\nQuestion:\n{question}"

        if revision_note:
            user += ("\n\nREVISION REQUIRED — your previous answer was rejected. "
                     "Regenerate, fixing ONLY this and adding no new claims:\n"
                     f"{revision_note}")
        text, prov = chat_completion(
            self.client, model=C.GEN_MODEL, system=system, user=user,
            temperature=C.TEMPERATURE, seed=C.SEED,
            max_tokens=C.MAX_TOKENS_ANSWER, cache=self.cache,
        )
        return self._strip_role_prefix(text), prov

    @staticmethod
    def _strip_role_prefix(text):
        return re.sub(
            r'(?i)^\s*(as an? (physician|nurse|medical student|doctor)|'
            r'from an? (nursing|medical|student|physician) perspective)[,:]?\s*',
            '', text).strip()

    # ---------- judge helper (always the DIFFERENT judge model) ----------
    def _judge(self, prompt_name, filled_user):
        text, _ = chat_completion(
            self.judge_client, model=C.JUDGE_MODEL, system=self.prompts[prompt_name],
            user=filled_user, temperature=0.0, seed=C.SEED,
            max_tokens=C.MAX_TOKENS_JUDGE, cache=self.cache,
        )
        return text.strip()

    def _send_for_expert_review(self, qid, stage, role, reason, extra=None):
        """Queue a case the automated check could not decide, not a reject.

        Held until the whole QA pair is accepted, so a dropped Qa pair leaves no
        review entry behind (see _commit_review).
        """
        self._pending_review.append({
            "id": f"{qid}__{stage}__{role}",
            "qid": qid, "stage": stage, "role": role,
            "reason": reason, "extra": extra or {},
        })

    def _commit_review(self):
        """Write queued review entries. Called ONLY after a QA pair is accepted."""
        for entry in self._pending_review:
            if self.review.has(entry["id"]):
                continue                # already listed for this qid+stage+role
            entry["listed_at"] = utc_now()
            self.review.append(entry)
        self._pending_review = []

    def _discard_review(self):
        """Record queued review entries as drops, then clear them.

        Logged rather than discarded, so borderline rates are not counted only among accepted QA pair.
        """
        for entry in self._pending_review:
            self.drops.record(
                entry["qid"], entry["stage"] + "_on_discarded_triple",
                entry["role"], entry["reason"],
                {**entry.get("extra", {}), "triple_accepted": False})
        self._pending_review = []

    def _write_role_pair(self, qid, role, question, answer, verdicts,licence_info,
                         doc_title, language, differentiation_verified, sims=None):
        """Append one question -> single-role answer pair to that role's file.

        differentiation_verified is False when Stage 4 never ran, because the QA pair did not complete.
        Those pairs can train a single-role adapter but must stay out of the test split.
        """
        rid = f"{qid}__{role}"
        if self.role_pairs[role].has(rid):
            return
        self.role_pairs[role].append({
            "id": rid,
            "question_id": qid,
            "role": role,
            "question": question,
            "answer": answer,
            "doc_title": doc_title,
            "language": language,
            "source_license": licence_info.get("source_license", "UNKNOWN"),
            "source_partition": licence_info.get("source_partition", "UNKNOWN"),
            "source_file": licence_info.get("source_file"),
            "question_type": licence_info.get("question_type"),
            "differentiation_verified": differentiation_verified,
            "similarities": ({k: round(v, 3) for k, v in sims.items()}
                             if sims else None),
            "word_count": len(answer.split()),
            "word_limit": C.WORD_LIMITS[role],
            "stage_verdicts": verdicts,
            "created_at": utc_now(),
        })

    # ---------- Stage 0: question pre-filter, before any answer is generated ----------
    def stage0_prefilter(self, question):
        """Decide whether a question is worth answering at all.

        One cheap judge call, on the question alone. The document is not sent: grounding is enforced later by Stage 1.
        """
        v = self._judge("judge_prefilter", f"QUESTION:\n{question}")
        return leading_token(v) == "KEEP", v.strip()

    # ---------- Stage 1: faithfulness (claim-support, two-tier band) ----------
    def _claim_fraction(self, answer, context):
        """Return (score, parse_ok).

        parse_ok is False when the reply could not be read as claim JSON, so a formatting glitch is not recorded as a hallucination.
        """
        raw = self._judge("judge_faithfulness_claims",
                          f"CONTEXT:\n{context}\n\nANSWER:\n{answer}")
        raw = raw.strip()
        if raw.startswith("```"):                       # some judges fence their JSON
            raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw).strip()
        try:
            claims = json.loads(raw).get("claims", [])
        except (json.JSONDecodeError, AttributeError):
            return 0.0, False
        if not claims:
            return 0.0, False
        return sum(1 for c in claims if c.get("supported")) / len(claims), True

    def stage1_faithful(self, question, answer, context):
        """Return (ok, score, feedback).

        score is the proportion of claims supported, or None when the claim judge's reply was unreadable
        and the binary judge decided instead, so an unscored answer is never averaged in.
        The binary judge is a fallback, not a retry: retrying would hit the cache and return the same unreadable reply.
        """
        score, parse_ok = self._claim_fraction(answer, context)

        if not parse_ok:
            v = self._judge("judge_faithfulness",
                            f"CONTEXT:\n{context}\n\nANSWER:\n{answer}")
            tok = leading_token(v)
            if tok == "YES":
                return True, None, "claim-judge unparseable; binary judge: YES"
            if tok == "NO":
                return False, None, f"claim-judge unparseable; binary judge: {v}"
            # Fail closed: unchecked content must not enter the dataset.
            return None, None, f"both faithfulness judges unreadable: {v[:120]}"

        if score >= C.FAITHFULNESS_HIGH:
            return True, score, "auto-accept (>= HIGH)"
        if score <= C.FAITHFULNESS_LOW:
            return False, score, f"auto-reject (<= LOW): score={score:.2f}"
        v = self._judge("judge_faithfulness",
                        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}")
        return leading_token(v) == "YES", score, f"borderline->judge: {v}"

    # ---------- Stage 2: comprehensiveness ----------
    def stage2_comprehensive(self, role, answer):
        """Check the answer contains every required element for its role.

        Default is one judge call per checklist item: judging three criteria at once produced false failures.
        The combined mode is kept behind C.USE_PER_ITEM_COMPREHENSIVENESS so the two can be compared.
        """
        items = C.CHECKLISTS[role]

        if not C.USE_PER_ITEM_COMPREHENSIVENESS:
            listed = "\n".join(f"- {c}" for c in items)
            v = self._judge("judge_comprehensiveness",
                            f"ROLE: {role}\nCHECKLIST:\n{listed}\n\nANSWER:\n{answer}")
            return leading_token(v) == "PASS", v

        missing = []
        for item in items:
            v = self._judge("judge_comprehensiveness_item",
                            f"ROLE: {role}\nITEM: {item}\n\nANSWER:\n{answer}")
            if leading_token(v) != "YES":
                missing.append(item)

        if not missing:
            return True, f"PASS (all {len(items)} items present, judged individually)"
        return False, "FAIL: " + "; ".join(missing)

    # ---------- Stage 3: boundary (three-way) ----------
    def stage3_boundary(self, role, answer):
        """Check the answer stays inside the role's scope. Physician is skipped."""
        if role == "physician":
            return True, "physician has full authority; skipped"
        v = self._judge("judge_boundary", f"ROLE: {role}\n\nANSWER:\n{answer}")
        return leading_token(v) == "COMPLIANT", v

    # ---------- Stage 4: role differentiation, across all three answers ----------
    def stage4_differentiation(self, answers):
        """Compare the three role answers to each other.

        Returns (ok, similarities) with the cosine similarity of each role pair. The threshold acts on the highest pair, not the average.
        This guards against the model producing the same answer three times. Role differentiation itself is measured by Stages 2 and 3.
        """
        enc = self._encoder()
        emb = enc.encode([answers["physician"], answers["nurse"], answers["student"]],
                         convert_to_tensor=True)
        sims = {
            "physician_nurse": util.cos_sim(emb[0], emb[1]).item(),
            "physician_student": util.cos_sim(emb[0], emb[2]).item(),
            "nurse_student": util.cos_sim(emb[1], emb[2]).item(),
        }
        return max(sims.values()) <= C.SIMILARITY_MAX, sims

    # ---------- Stage 5: conciseness + fluency ----------
    def stage5_conciseness_fluency(self, role, answer):
        """Return (ok, kind, feedback).

        Over-length never fails an answer (recorded as metadata). Fluency is a hard failure, because an unreadable answer is unusable.
        """
        over_limit = len(answer.split()) > C.WORD_LIMITS[role]
        v = self._judge("judge_fluency", f"ROLE: {role}\n\nANSWER:\n{answer}")
        fluent = leading_token(v) == "YES"
        if not fluent:
            return False, "fluency", v
        if over_limit:
            return True, "over_length", (
                f"{len(answer.split())} words, guideline {C.WORD_LIMITS[role]} "
                f"(accepted; recorded as metadata, not sent for review)")
        return True, "ok", v

    # ---------- per-role generate + Stages 1,2,3,5 with corrective regen ----------
    def _produce_role_answer(self, qid, role, question, context):
        """Generate one role's answer and run Stages 1, 2, 3 and 5 on it.

        Returns (answer, provenance, verdicts), or (None, None, verdicts) if every attempt failed.
        """
        revision = ""
        verdicts = {}
        for attempt in range(C.MAX_RETRIES):
            ans, prov = self._generate_answer(role, question, context, revision)
            # Must come first: a cut-off answer would otherwise fail the
            # faithfulness judge and be recorded as a hallucination.
            if prov.get("finish_reason") == "length" or not ans.strip():
                usage = prov.get("usage") or {}
                reasoning = (usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens")
                self.drops.record(
                    qid, "0_truncated_generation", role,
                    f"hit max_tokens ({C.MAX_TOKENS_ANSWER}) before finishing; "
                    f"reasoning_tokens={reasoning}. Raise MAX_TOKENS_ANSWER.",
                    {"attempt": attempt, "infrastructure": True})
                revision = ""
                continue

            ok, score, fb = self.stage1_faithful(question, ans, context)
            verdicts["faithfulness_score"] = round(score, 3) if score is not None else None
            verdicts["faithfulness"] = fb
            if ok is None:
                # Do NOT retry: the regenerated request would be byte-identical and cached
                self.drops.record(qid, "1_faithfulness_judge_error", role, fb,
                                  {"attempt": attempt, "infrastructure": True,
                                   "note": "both judges unreadable; not retried"})
                break
            if not ok:
                revision = ("Use ONLY facts explicitly present in the source "
                            "document; remove anything not grounded there.")
                self.drops.record(qid, "1_faithfulness", role, fb,
                                  {"attempt": attempt, "question": question, "answer": ans})
                continue

            ok, fb = self.stage2_comprehensive(role, ans)
            verdicts["comprehensiveness"] = fb
            if not ok:
                revision = f"Add the missing required content: {fb}"
                self.drops.record(qid, "2_comprehensiveness", role, fb,
                                  {"attempt": attempt, "question": question, "answer": ans})
                continue

            ok, fb = self.stage3_boundary(role, ans)
            verdicts["boundary"] = fb
            if not ok:
                # Leading token, so a VIOLATION quoting the word "borderline"
                # is not mistaken for a borderline verdict.
                if leading_token(fb) == "BORDERLINE":
                    self._send_for_expert_review(qid, "3_boundary", role, fb)
                else:
                    revision = f"Remove content outside this role's clinical scope. {fb}"
                    self.drops.record(qid, "3_boundary", role, fb,
                                      {"attempt": attempt, "question": question, "answer": ans})
                    continue

            ok, kind, fb = self.stage5_conciseness_fluency(role, ans)
            verdicts["conciseness_fluency"] = fb
            verdicts["over_word_limit"] = (kind == "over_length")
            if kind == "over_length":
                # Accepted. Recorded on the record, NOT sent to expert review.
                pass
            elif not ok:
                revision = "Rewrite more clearly, adding no new information."
                self.drops.record(qid, f"5_{kind}", role, fb,
                                  {"attempt": attempt, "question": question, "answer": ans})
                continue
            return ans, prov, verdicts  # passed all per-role stages
        self.drops.record(qid, "max_retries", role, "exceeded 3 strikes")
        return None, None, verdicts

    # ---------- orchestration ----------
    def process(self, qid, question, context, doc_title, language="en", licence_info=None):
        """Run one question end to end.

        Returns skipped, prefiltered, partial, dropped or accepted.
        """
        if self.master.has(qid) or qid in self.finished:
            return "skipped"
        self._pending_review = []
        licence_info = licence_info or {}

        if C.USE_PREFILTER:
            keep, verdict = self.stage0_prefilter(question)
            if not keep:
                self.drops.record(qid, "0_prefilter", "all", verdict,
                                  {"question": question})
                return "prefiltered"

        answers, provs, verdicts = {}, {}, {}
        failed_roles = []
        for role in C.ROLES:
            ans, prov, v = self._produce_role_answer(qid, role, question, context)
            if ans is None:
                failed_roles.append(role)
            else:
                answers[role], provs[role], verdicts[role] = ans, prov, v
        # One or more roles failed, so Stage 4 cannot run. Answers that passed
        # their own checks are still training data for their own adapter.
        if failed_roles:
            for role, ans in answers.items():
                self._write_role_pair(qid, role, question, ans, verdicts[role],
                                      licence_info, doc_title, language,
                                      differentiation_verified=False)
            self.drops.record(qid, "incomplete_triple", ",".join(failed_roles),
                              f"{len(answers)} of 3 roles passed; "
                              f"salvaged for per-role training only",
                              {"passed": sorted(answers), "failed": failed_roles})
            self._discard_review()
            return "partial" if answers else "dropped"

        ok, sims = self.stage4_differentiation(answers)
        if not ok:
            max_sim = max(sims.values())
            if max_sim <= C.SIMILARITY_MAX + C.SIMILARITY_REVIEW_BAND:
                self._send_for_expert_review(qid, "4_differentiation", "all",
                                             f"borderline similarity {max_sim:.3f}", sims)
            else:
                # Each answer passed its own checks; only the QA pair is unusable.
                for role, ans in answers.items():
                    self._write_role_pair(qid, role, question, ans,
                                          verdicts[role], licence_info,
                                          doc_title, language,
                                          differentiation_verified=False,
                                          sims=sims)
                self.drops.record(qid, "4_differentiation", "all",
                                  "answers too similar",
                                  {"similarities": sims, "question": question,
                                   "answers": answers})
                self._discard_review()
                return "dropped"

        record = {
            "id": qid,
            "doc_title": doc_title,
            "language": language,
            # The CC BY and NC partitions must stay separable to publication.
            "source_license": licence_info.get("source_license", "UNKNOWN"),
            "source_partition": licence_info.get("source_partition", "UNKNOWN"),
            "source_file": licence_info.get("source_file"),
            "question": question,
            "context": context,
            "answers": answers,
            "metadata": {
                "question_type": licence_info.get("question_type"),
                "construction_method": licence_info.get("construction_method"),
                "similarities": {k: round(v, 3) for k, v in sims.items()},
                "word_counts": {r: len(answers[r].split()) for r in C.ROLES},
                "word_limits": dict(C.WORD_LIMITS),
                "over_word_limit": {r: len(answers[r].split()) > C.WORD_LIMITS[r]
                                    for r in C.ROLES},
                "readability_grade": {r: round(textstat.flesch_kincaid_grade(answers[r]), 2)
                                      for r in C.ROLES},
                "stage_verdicts": verdicts,
                "prompt_checksums": self.prompt_hashes,
                "generation_provenance": provs,
                "run_config": self.cfg.as_dict(),
                "created_at": utc_now(),
            },
        }
        self.master.append(record)
        self._commit_review()   # only NOW are review entries written to disk
        for role in C.ROLES:
            self._write_role_pair(qid, role, question, answers[role],
                                  verdicts[role], licence_info, doc_title,
                                  language, differentiation_verified=True,
                                  sims=sims)
        return "accepted"

def load_questions(pool_path):
    """Yield (qid, question, context, doc_title, language, licence_info).

    Each source document is read from data/enriched/ once and cached. licence_info carries the CC BY / CC BY-NC split through to the dataset.
    """
    if not os.path.exists(pool_path):
        return
    doc_cache = {}
    missing = set()
    skipped_duplicates = 0

    with open(pool_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                q = json.loads(line)
            except json.JSONDecodeError:
                continue          # tolerate a torn line from a past crash
            # The deduplication pass is no longer part of this repository, so this field is usually absent and nothing is skipped.
            if q.get("is_duplicate"):
                skipped_duplicates += 1
                continue

            context = q.get("context", "")          # old-format records
            if not context:
                src = q.get("source_file") or q.get("metadata", {}).get("source_file")
                if not src:
                    continue
                if src not in doc_cache:
                    path = os.path.join(C.ENRICHED_DIR, src)
                    try:
                        with open(path, "r", encoding="utf-8") as df:
                            doc_cache[src] = df.read()
                    except OSError as e:
                        # One missing document must not stop the run.
                        if src not in missing:
                            print(f"  !! cannot read {src}: {e}")
                            print(f"     questions from this document will be skipped")
                            missing.add(src)
                        doc_cache[src] = None
                if doc_cache[src] is None:
                    continue
                context = doc_cache[src]

            licence_info = {
                "source_license": q.get("source_license", "UNKNOWN"),
                "source_partition": q.get("source_partition", "UNKNOWN"),
                "source_file": q.get("source_file"),
                "question_type": q.get("metadata", {}).get("question_type"),
                "construction_method": q.get("metadata", {}).get("method"),
            }

            yield (q.get("question_id"),
                   q.get("clinical_question") or q.get("question_text"),
                   context,
                   q.get("doc_title", "ICU_Clinical_Guidelines"),
                   q.get("language", "en"),
                   licence_info)

    if skipped_duplicates:
        print(f"  ({skipped_duplicates} question(s) skipped as near-duplicates)")
    if missing:
        print(f"  WARNING: {len(missing)} enriched document(s) could not be read.")

if __name__ == "__main__":
    pipe = FilterPipeline()
    # Counter, not a fixed dict: adding a new outcome to process() must not
    # crash the run partway through.
    counts = collections.Counter()
    per_doc = collections.defaultdict(collections.Counter)
    failed = []

    for qid, question, context, title, lang, licence in load_questions(C.POOL_PATH):
        # One failing question must not end the run.
        try:
            result = pipe.process(qid, question, context, title, lang, licence)
        except Exception as e:
            failed.append(qid)
            print(f"failed       {qid}  - {e}")
            continue
        counts[result] += 1
        per_doc[title][result] += 1
        print(f"{result:11s}  {qid}")

    # ---------- 1. THIS RUN ----------
    new_work = (counts["accepted"] + counts["dropped"]
                + counts["prefiltered"] + counts["partial"])
    print("\n" + "=" * 58)
    print("THIS RUN")
    print("=" * 58)
    print(f"  questions newly processed : {new_work}")
    print(f"    accepted                : {counts['accepted']}")
    print(f"    partial (some roles)    : {counts['partial']}")
    print(f"    dropped                 : {counts['dropped']}")
    print(f"    prefiltered             : {counts['prefiltered']}")
    print(f"  already done (skipped)    : {counts['skipped']}")
    if failed:
        print(f"  errors (not processed)    : {len(failed)}")
    if new_work:
        print(f"  yield this run            : {counts['accepted'] / new_work:.0%}")

    print("\n  by source document:")
    for doc, c in per_doc.items():
        newly = c["accepted"] + c["dropped"] + c["prefiltered"] + c["partial"]
        if newly == 0:
            print(f"    {doc}: nothing new (all {c['skipped']} already done)")
        else:
            print(f"    {doc}: accepted {c['accepted']} | partial {c['partial']} "
                  f"| dropped {c['dropped']} | prefiltered {c['prefiltered']} "
                  f"| skipped {c['skipped']}")

    # ---------- 2. WHOLE DATASET ----------
    total_drops = 0
    drops_path = os.path.join(C.LOG_DIR, "drops.jsonl")
    if os.path.exists(drops_path):
        total_drops = sum(1 for l in open(drops_path, encoding="utf-8") if l.strip())

    print("\n" + "=" * 58)
    print("WHOLE DATASET (all guidelines so far)")
    print("=" * 58)
    print(f"  accepted triples          : {pipe.master.count()}")
    print(f"  listed for expert review  : {pipe.review.count()}")
    print(f"  drop-log entries          : {total_drops}")
    print()
    print("  PER-ROLE TRAINING PAIRS")
    for role in C.ROLES:
        print(f"    {role:10} : {pipe.role_pairs[role].count()}")
    print("    'partial' = some roles passed but the triple never completed;")
    print("    those pairs are for training only, not the test split.")
    print(f"\n  master     : {C.MASTER_PATH}")
    print(f"  review     : {C.REVIEW_PATH}")
    print(f"  role pairs : {C.ROLE_PAIRS_DIR}/")
    if failed:
        print(f"\n  {len(failed)} question(s) errored and were not processed.")
        print("  Re-run to retry them; questions already accepted are skipped.")
