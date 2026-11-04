"""
4_generation_and_filter_pipeline.py - generate three role answers per question
and filter them.

For each question in data/question_pool.jsonl:

  Stage 0   pre-filter: is this question worth answering at all? One cheap
            judge call, before any answer is generated.

  Then, for each of the three roles, an answer is generated and checked:

  preproc   any "As a nurse," style opener is stripped, so every check below
            sees clinical content rather than boilerplate
  Stage 1   faithfulness - are the answer's claims supported by the source?
  Stage 2   comprehensiveness - does it contain the required content for its role?
  Stage 3   role boundary - does it stay within that role's scope of practice?
  Stage 5   fluency, and a word count recorded as metadata

  Stage 4   role differentiation - runs last, comparing all three answers to
            each other, because it needs all three to exist

What happens on failure:
  Stage 1, 2 fail        regenerate with a note naming the problem
  Stage 3 violation      regenerate, quoting the offending sentence
  Stage 3 borderline     accepted, listed for expert review
  Stage 4 fail           the whole question is dropped; the problem is the
                         question, not the answers
  Stage 5 fluency fail   regenerate, asking for a clearer rewrite
  Stage 5 over-length    accepted, word count recorded

Three failed attempts and the answer is discarded. Where some roles pass and
others fail, the passing answers are still written to the per-role training
files - Phase 2 trains each adapter on its own role's answers alone.

Accepted triples go to data/dataset_master.jsonl. Re-running skips questions
already there, so an interrupted run can be resumed.

RUN:  python 4_generation_and_filter_pipeline.py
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
    """First bare word of a judge reply, upper-cased, stripped of markdown and
    punctuation.

    Judge verdicts MUST be read from the leading token, never by searching the
    whole reply for a keyword. 'The answer does not PASS' contains 'PASS';
    'NOT VALIDATED' contains 'VALIDATED'. A substring test on either one
    accepts content the judge actually rejected.

    Reading only the first word means an off-format reply is rejected rather
    than misread. That is the safe direction: a good answer is lost and shows
    up in the drop log, instead of a bad answer silently entering the dataset.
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
    def __init__(self):
        # Key names come from config.py, not from this file, so switching
        # provider is a one-line config edit rather than a hunt through code.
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

        # One file per role, for Phase 2 Paradigm A adapter training. An answer
        # that passed every per-role check is usable training data for that
        # role's adapter even if another role's answer for the same question
        # failed, because each adapter trains on question -> its own answer.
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

        self._encoders = {}  # lazily loaded, per language

        # Review notes are collected here during processing and written only
        # if the whole triple is accepted. Initialised here so the list always
        # exists, whatever order the methods are called in.
        self._pending_review = []

        # Questions that already reached a final outcome in an earlier run.
        self.finished = self._load_finished()

    def _load_finished(self):
        """Questions a previous run already finished without accepting them:
        prefiltered, partial, or dropped at Stage 4.

        Only accepted triples are in the master file, so without this every
        run would retry all of these from scratch.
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

    # ---------- encoders (Stage 4, EN/DE) ----------
    def _encoder(self, language):
        name = C.EMBED_MODEL_DE if language == "de" else C.EMBED_MODEL_EN
        if name not in self._encoders:
            self._encoders[name] = SentenceTransformer(name)
        return self._encoders[name]

    # ---------- generation (with optional corrective revision note) ----------
    def _generate_answer(self, role, question, context, revision_note=""):
        """Generate one role answer. Message layout is controlled by
        C.ROLE_PROMPT_IN_SYSTEM - see the long note in config.py.

        The two layouts trade role-instruction strength against cost: putting
        the document first makes it a cacheable shared prefix, but demotes the
        role prompt from the system message to the user message.
        """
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
        """Queue a case where automated judgement was UNCERTAIN, not wrong.

        These are not rejects. A borderline boundary verdict or a
        near-threshold similarity means the automated check could not decide,
        which is exactly where clinical expertise adds value.

        NOT WRITTEN IMMEDIATELY. Entries are held in _pending_review and
        committed only when the whole triple is accepted (see _commit_review).

        Why: conciseness is checked while generating an individual answer, but
        differentiation is checked afterwards across all three. Writing on the
        spot meant that a triple listed for an over-length student answer, and
        then dropped for insufficient role differentiation, left an entry
        behind pointing at a triple absent from the dataset. An expert would
        have reviewed discarded content, and the "listed for review" count
        would have been inflated.
        """
        self._pending_review.append({
            "id": f"{qid}__{stage}__{role}",
            "qid": qid, "stage": stage, "role": role,
            "reason": reason, "extra": extra or {},
        })

    def _commit_review(self):
        """Write queued review entries. Called ONLY after a triple is accepted."""
        for entry in self._pending_review:
            if self.review.has(entry["id"]):
                continue                # already listed for this qid+stage+role
            entry["listed_at"] = utc_now()
            self.review.append(entry)
        self._pending_review = []

    def _discard_review(self):
        """Record queued review entries as drops, then clear them.

        Called when the triple is NOT accepted. The entries are written to the
        drop log rather than thrown away: a borderline boundary verdict is a
        fact about the judge's uncertainty, and it happened whether or not the
        triple later survived.

        Without this, borderline rates could only be counted among ACCEPTED
        triples - a biased sample, since it excludes every case where the
        answer was borderline AND something else went wrong.
        """
        for entry in self._pending_review:
            self.drops.record(
                entry["qid"], entry["stage"] + "_on_discarded_triple",
                entry["role"], entry["reason"],
                {**entry.get("extra", {}), "triple_accepted": False})
        self._pending_review = []

    def _write_role_pair(self, qid, role, question, answer, verdicts,
                         licence_info, doc_title, language,
                         differentiation_verified, sims=None):
        """Append one question -> single-role answer pair to that role's file.

        differentiation_verified is False when the answer was salvaged from a
        triple that never completed, so Stage 4 could not run. Those pairs are
        valid for TRAINING a single-role adapter but must be excluded from the
        TEST split, because the 3x3 cross-target evaluation compares one role's
        output against all three gold standards for the same question.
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

        One cheap judge call. Discarding a weak question here costs a single
        call; discovering it after generating three answers costs roughly
        fifty times that.

        The judge sees the question only, not the source document. That keeps
        the call cheap, and grounding is enforced later by Stage 1 anyway.
        """
        v = self._judge("judge_prefilter", f"QUESTION:\n{question}")
        return leading_token(v) == "KEEP", v.strip()

    # ---------- Stage 1: faithfulness (claim-support, two-tier band) ----------
    def _claim_fraction(self, answer, context):
        """Return (score, parse_ok).

        parse_ok is False when the judge's reply could not be read as claim
        JSON. Previously BOTH an unreadable reply and a genuinely unsupported
        answer returned 0.0, so a judge formatting glitch was auto-rejected and
        written to the drop log as a hallucination. That inflates the reported
        hallucination rate with what is really a tooling failure, and it
        corrupts any threshold calibrated against those scores.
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

        score is a fraction between 0 and 1 - the proportion of the answer's
        claims supported by the source. It is None when no fraction could be
        computed, which happens if the claim judge's JSON was unreadable and
        the binary judge decided instead. None rather than a sentinel number,
        so an unscored answer cannot be averaged in with the real scores.

        Two judges are available:
          claim judge   decomposes the answer into atomic claims and returns
                        JSON, giving a graded score
          binary judge  answers YES or NO, far more reliable to parse

        The binary judge is a FALLBACK, not a retry. Regenerating after an
        unreadable reply reproduces the identical request, hits the response
        cache, and returns the identical broken reply - so a judge formatting
        glitch would cost a sound answer for no reason.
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
            # Neither judge produced a readable verdict. Fail closed rather
            # than admit unchecked content, and mark it as infrastructure so
            # it does not inflate the reported hallucination rate.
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

        Two modes, selected by C.USE_PER_ITEM_COMPREHENSIVENESS.

        PER-ITEM (default): each checklist item gets its own judge call
        returning a bare YES or NO. This follows the G-Eval single-dimension
        principle already cited in the study design and used by the boundary
        and fluency stages.

        Why it was needed: asking a 24B judge to evaluate three separate
        criteria against a ~350-word clinical answer in one call produced
        demonstrable false failures. Q-BB8C5D1A_030 was failed for a missing
        diagnosis when its physician answer opened with "Diagnostic
        assessment: ... The working diagnosis is AKI superimposed on
        neurocritical illness." The content was there; the judge missed it
        while tracking three criteria at once.

        A false failure is expensive: it discards a sound answer, triggers a
        full regeneration and four further judge calls, and after three
        consecutive failures the answer is lost entirely.

        COMBINED (legacy): one call judging all items together. Retained so
        the two can be compared, since the difference in failure rate is a
        reportable result.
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
        if role == "physician":
            return True, "physician has full authority; skipped"
        v = self._judge("judge_boundary", f"ROLE: {role}\n\nANSWER:\n{answer}")
        # Was: startswith("COMPLIANT") plus substring tests. A judge replying
        # "The answer is COMPLIANT" failed that check and was treated as a
        # VIOLATION — regenerated three times, then dropped. Good answers lost
        # and paid for. Read the leading token instead.
        return leading_token(v) == "COMPLIANT", v

    # ---------- Stage 4: role differentiation, across all three answers ----------
    def stage4_differentiation(self, answers, language):
        """Compare the three role answers to each other.

        Runs last of the five stages, because it needs all three answers to
        exist. Returns (ok, similarities) where similarities holds the cosine
        similarity of each role pair.

        The threshold acts on the HIGHEST of the three pairs, following the
        study design: every pair must be sufficiently distinct, not just the
        average of them.

        Note what this measures. Similarity between answers to the same
        clinical question is dominated by shared vocabulary, which is
        unavoidable. Role differentiation is measured directly by Stages 2 and
        3; this stage guards against the narrower failure of the model
        producing substantially the same answer three times.
        """
        enc = self._encoder(language)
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

        Conciseness NEVER excludes an answer and never goes to expert review.
        Word count is arithmetic: a clinician cannot tell you anything about a
        470-word answer that len(answer.split()) has not already established.
        Expert time is the scarcest resource in this project and belongs on
        judgements only a clinician can make. Over-length is therefore recorded
        as metadata on the accepted record (see word_counts / over_word_limit)
        and reported as a dataset characteristic.

        Fluency remains a hard failure, because an unreadable answer is
        unusable regardless of length.
        """
        over_limit = len(answer.split()) > C.WORD_LIMITS[role]
        v = self._judge("judge_fluency", f"ROLE: {role}\n\nANSWER:\n{answer}")
        fluent = leading_token(v) == "YES"
        if not fluent:
            return False, "fluency", v          # bad fluency stays a hard fail
        if over_limit:
            return True, "over_length", (
                f"{len(answer.split())} words, guideline {C.WORD_LIMITS[role]} "
                f"(accepted; recorded as metadata, not sent for review)")
        return True, "ok", v

    # ---------- per-role generate + Stages 1,2,3,5 with corrective regen ----------
    def _produce_role_answer(self, qid, role, question, context):
        revision = ""
        verdicts = {}
        for attempt in range(C.MAX_RETRIES):
            ans, prov = self._generate_answer(role, question, context, revision)

            # TRUNCATION CHECK - must come before any quality judgement.
            # DeepSeek V4 reasons before writing, so a low token budget can be
            # exhausted mid-thought, returning a cut-off or empty answer.
            # Without this check that answer would be sent to the faithfulness
            # judge, fail, be regenerated three times and be recorded as a
            # HALLUCINATION - corrupting the construction statistics with what
            # is really a configuration problem.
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
            # score is None when the claim judge's JSON was unreadable and the
            # binary judge decided instead. Store None rather than a number,
            # so an unscored answer is never averaged in with the real scores.
            verdicts["faithfulness_score"] = round(score, 3) if score is not None else None
            verdicts["faithfulness"] = fb
            if ok is None:
                # BOTH faithfulness judges returned something unreadable.
                # Do NOT retry: the regenerated request would be byte-identical
                # (same question, same context, same empty revision note), hit
                # the response cache, and produce the same unusable verdict.
                # That is what the earlier version did - three attempts
                # milliseconds apart, no new information, answer discarded.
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
                # Read the leading token here too, so a VIOLATION whose quoted
                # sentence happens to contain the word "borderline" is not
                # mistaken for a borderline verdict and quietly accepted.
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
    def process(self, qid, question, context, doc_title, language="en",
                licence_info=None):
        if self.master.has(qid) or qid in self.finished:
            return "skipped"

        # Review entries are queued here and written only if the triple is
        # accepted, so a discarded triple never leaves an orphan behind.
        self._pending_review = []
        licence_info = licence_info or {}

        # Stage 0. One cheap judge call decides whether the question is worth
        # answering. Discarding it here costs a single call; discovering the
        # same thing after generating three answers costs about fifty times as
        # much.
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

        # PARTIAL TRIPLE. One or more roles failed, so Stage 4 cannot run and
        # no complete triple exists. The answers that DID pass every per-role
        # check are still valid training data for their own adapter, since
        # Paradigm A trains each adapter on question -> its own answer alone.
        # They are written to the per-role files marked as NOT
        # differentiation-verified, and must not enter the test split.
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

        ok, sims = self.stage4_differentiation(answers, language)
        if not ok:
            max_sim = max(sims.values())
            if max_sim <= C.SIMILARITY_MAX + C.SIMILARITY_REVIEW_BAND:
                self._send_for_expert_review(qid, "4_differentiation", "all",
                                             f"borderline similarity {max_sim:.3f}", sims)
            else:
                # The triple is degenerate, but each individual answer still
                # passed every per-role check. Salvage them for single-role
                # training; only the TRIPLE is unusable.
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
                self._discard_review()   # triple dropped - no orphan entries
                return "dropped"

        record = {
            "id": qid,
            "doc_title": doc_title,
            "language": language,
            # Licence provenance, carried through from question generation.
            # CC BY material cannot be re-released under NC terms and NC
            # material cannot be released as CC BY, so the two partitions must
            # stay separable all the way to publication.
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

        # Also write each answer to its per-role training file, marked as
        # differentiation-verified since the complete triple passed Stage 4.
        for role in C.ROLES:
            self._write_role_pair(qid, role, question, answers[role],
                                  verdicts[role], licence_info, doc_title,
                                  language, differentiation_verified=True,
                                  sims=sims)
        return "accepted"


def load_questions(pool_path):
    """Yield one tuple per question, loading each source document from
    data/enriched/ once and caching it in memory.

    Yields: (qid, question, context, doc_title, language, licence_info)

    licence_info carries source_license and source_partition through to the
    final dataset. Without it the CC BY / CC BY-NC split recorded at question
    generation is lost, and separating the two releases later would mean
    joining thousands of records back to sources.csv by filename - a join that
    has already broken once in this project when a PDF was renamed after
    enrichment.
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

            # Skip anything 5_deduplicate_questions.py marked as a duplicate.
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
                        # Do NOT crash the whole run for one missing document.
                        # Report it once and continue with the rest.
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
        # One failing question must not end the run. Accepted triples are
        # already on disk because the master file is append-only, but without
        # this the remaining questions would never be attempted.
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
    print("  PER-ROLE TRAINING PAIRS (Phase 2 Paradigm A)")
    for role in C.ROLES:
        print(f"    {role:10} : {pipe.role_pairs[role].count()}")
    print("    'partial' = some roles passed but the triple never completed.")
    print("    Those pairs are marked differentiation_verified=false and are")
    print("    valid for TRAINING only - the test split needs complete triples,")
    print("    because the 3x3 cross-target matrix compares one role's output")
    print("    against all three gold standards for the same question.")
    print(f"\n  master     : {C.MASTER_PATH}")
    print(f"  review     : {C.REVIEW_PATH}")
    print(f"  role pairs : {C.ROLE_PAIRS_DIR}/")
    if failed:
        print(f"\n  {len(failed)} question(s) errored and were not processed.")
        print("  Re-run to retry them; questions already accepted are skipped.")
    print("\n  Run 'python sample_for_review.py' to draw a stratified sample")
    print("  for expert review.")